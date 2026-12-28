package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"

	"tolk/internal/recipe"
	"tolk/internal/testutil"
)

// timeout is how long a test waits for run before it fails.
const timeout = time.Minute

// lines is a writer that sends what each Write writes on the channel, so
// that a test reads what run prints while it runs: run prints a line a
// Write.
type lines chan string

func (l lines) Write(b []byte) (int, error) {
	l <- string(b)
	return len(b), nil
}

// TestParse: the flags' defaults, and their values.
func TestParse(t *testing.T) {
	for _, c := range []struct {
		args []string
		want config
	}{
		{nil, config{addr: "127.0.0.1:8080", data: "data", checkpoints: "checkpoints", open: true}},
		{[]string{"-addr", "[::1]:9000", "-data", "elsewhere", "-checkpoints", "saved", "-open=false"},
			config{addr: "[::1]:9000", data: "elsewhere", checkpoints: "saved"}},
	} {
		if got, err := parse(c.args); err != nil || got != c.want {
			t.Errorf("parse(%q) = %+v, %v, want %+v", c.args, got, err, c.want)
		}
	}
	if _, err := parse([]string{"-h"}); !errors.Is(err, flag.ErrHelp) {
		t.Errorf("parse(-h) = %v, want flag.ErrHelp", err)
	}
	if _, err := parse([]string{"-port", "8080"}); err == nil {
		t.Error("parse(-port 8080): no error")
	}
}

// TestBrowser: the command that opens a page on each system of D13, and
// none on another.
func TestBrowser(t *testing.T) {
	const url = "http://127.0.0.1:8080/"
	for _, c := range []struct {
		goos, name string
		args       []string
	}{
		{"darwin", "open", []string{url}},
		{"linux", "xdg-open", []string{url}},
		{"windows", "rundll32", []string{"url.dll,FileProtocolHandler", url}},
		{"plan9", "", nil},
	} {
		if name, args := browser(c.goos, url); name != c.name || !slices.Equal(args, c.args) {
			t.Errorf("browser(%s) = %s %q, want %s %q", c.goos, name, args, c.name, c.args)
		}
	}
}

// TestLoopback: -addr is host:port with a loopback host (D11); every other
// address is refused, the one of every interface first.
func TestLoopback(t *testing.T) {
	for _, c := range []struct {
		addr, err string // err: in the error, "" for none
	}{
		{"127.0.0.1:8080", ""}, {"localhost:0", ""}, {"[::1]:9000", ""}, {"127.0.0.2:80", ""},
		{":8080", "not a loopback address"}, {"0.0.0.0:8080", "not a loopback address"}, {"[::]:8080", "not a loopback address"},
		{"192.168.1.2:8080", "not a loopback address"}, {"example.com:80", "not a loopback address"},
		{"127.0.0.1", "-addr: address 127.0.0.1: missing port"},
	} {
		err := loopback(c.addr)
		if c.err == "" && err != nil || c.err != "" && (err == nil || !strings.Contains(err.Error(), c.err)) {
			t.Errorf("loopback(%q) = %v, want an error with %q", c.addr, err, c.err)
		}
	}
}

// long is a recipe of phase 4 small enough to build on the tests' corpus at
// once, and long enough to train until it is stopped.
func long() recipe.Recipe {
	r := recipe.Phase4()
	r.Context, r.Emb, r.Hidden, r.Batch, r.Steps, r.Every, r.Sched, r.Drop = 2, 2, 4, 8, 1_000_000, 1_000_000, "cosine", 0
	return r
}

// TestRun: run serves the studio on a free loopback port and prints its
// address, which it opens if -open, saying so if that fails and going on.
// The page answers, lists the checkpoints of -checkpoints, and a model builds
// and trains. When ctx ends, as on
// Ctrl+C, run stops the run, ends the stream of events still open, shuts the
// server down and returns nil.
func TestRun(t *testing.T) {
	dir, ckpt := testutil.CorpusDir(t, strings.Repeat("ąb\n", 4000)), t.TempDir()
	if err := os.WriteFile(filepath.Join(ckpt, "x.ckpt"), nil, 0o644); err != nil {
		t.Fatal(err)
	}
	build, err := json.Marshal(long())
	if err != nil {
		t.Fatal(err)
	}
	urlLine := regexp.MustCompile(`^studio: (http://127\.0\.0\.1:\d+/) \(Ctrl\+C stops it\)\n$`)
	for _, c := range []struct {
		name    string
		open    bool
		openErr error
	}{
		{"opening the page", true, nil},
		{"with no browser", true, errors.New("no browser here")},
		{"-open=false", false, nil},
	} {
		ctx, cancel := context.WithCancel(context.Background())
		out, opened, done := make(lines, 10), make(chan string, 1), make(chan error, 1)
		go func() {
			done <- run(ctx, out, config{addr: "127.0.0.1:0", data: dir, checkpoints: ckpt, open: c.open}, func(url string) error {
				opened <- url
				return c.openErr
			})
		}()
		read := func() string {
			select {
			case l := <-out:
				return l
			case err := <-done:
				t.Fatalf("%s: run returned %v", c.name, err)
			case <-time.After(timeout):
				t.Fatalf("%s: nothing printed", c.name)
			}
			return ""
		}
		m := urlLine.FindStringSubmatch(read())
		if m == nil {
			t.Fatalf("%s: no address printed", c.name)
		}
		url := m[1]
		if c.open {
			select {
			case got := <-opened:
				if got != url {
					t.Errorf("%s: opened %s, want %s", c.name, got, url)
				}
			case <-time.After(timeout):
				t.Fatalf("%s: %s not opened", c.name, url)
			}
		}
		if c.openErr != nil {
			if l := read(); l != "studio: cannot open a browser (no browser here); open the address above\n" {
				t.Errorf("%s: printed %q", c.name, l)
			}
		}

		for _, q := range []struct{ method, path, body, want string }{
			{"GET", "", "", "<title>tolk studio</title>"},
			{"GET", "api/checkpoints", "", `{"checkpoints":["x"]}`},
			{"POST", "api/build", string(build), `"state":"ready"`},
			{"POST", "api/train", "{}", `"state":"training"`},
		} {
			req, _ := http.NewRequest(q.method, url+q.path, strings.NewReader(q.body))
			req.Header.Set("Content-Type", "application/json")
			res, err := http.DefaultClient.Do(req)
			if err != nil {
				t.Fatalf("%s: %v", c.name, err)
			}
			b, err := io.ReadAll(res.Body)
			res.Body.Close()
			if err != nil || res.StatusCode != 200 || !strings.Contains(string(b), q.want) {
				t.Errorf("%s: %s /%s = %d %.200s %v, want 200 with %s", c.name, q.method, q.path, res.StatusCode, b, err, q.want)
			}
		}
		res, err := http.Get(url + "api/events")
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		events := bufio.NewScanner(res.Body)
		if !events.Scan() || events.Text() != "event: status" {
			t.Errorf("%s: the stream begins %q, want an event", c.name, events.Text())
		}

		cancel()
		select {
		case err := <-done:
			if err != nil {
				t.Errorf("%s: run = %v, want nil", c.name, err)
			}
		case <-time.After(timeout):
			t.Fatalf("%s: run still serving %v after ctx ended", c.name, timeout)
		}
		for events.Scan() {
		}
		res.Body.Close()
		if l := read(); l != "studio: stopping\n" {
			t.Errorf("%s: printed %q at the end, want that it is stopping", c.name, l)
		}
		if len(opened) > 0 { // once run has returned, so that a late open shows
			t.Errorf("%s: opened %s, without -open or twice", c.name, <-opened)
		}
		if _, err := http.Get(url); err == nil {
			t.Errorf("%s: the server answers after run has returned", c.name)
		}
	}
}

// TestRunErrors: run refuses an address off loopback, or without a port,
// before it listens, and returns the error of one it cannot listen on; it
// opens nothing. Its context ends after 10 s, so that a run that serves
// instead of refusing returns, and fails the test, rather than hanging it.
func TestRunErrors(t *testing.T) {
	taken, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer taken.Close()
	for _, c := range []struct{ addr, want string }{
		{"0.0.0.0:0", "not a loopback address"},
		{":0", "not a loopback address"},
		{"127.0.0.1", "missing port"},
		{taken.Addr().String(), "listen tcp " + taken.Addr().String() + ": bind: "}, // then the system's own words
	} {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		err := run(ctx, io.Discard, config{addr: c.addr, data: t.TempDir(), open: true}, func(url string) error {
			t.Errorf("%s: opened %s", c.addr, url)
			return nil
		})
		cancel()
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("run(-addr %s) = %v, want an error with %q", c.addr, err, c.want)
		}
	}
}
