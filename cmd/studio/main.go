// Command studio serves the training studio of phase 5b (tasks/05b-studio.md):
// a page on which one builds a model of any recipe that cmd/mlp or cmd/train
// runs, trains it while its charts grow, stops it, samples from it and scores a
// text with it, before, during and after its run, and compares the val losses
// of the runs that have ended. Making a model, using it and talking with it go on
// three tabs, and a "?" beside each part of the page explains it
// (tasks/07b-studio-ux.md). A model is saved as a checkpoint, loaded, and its run
// resumed, with the files of cmd/train's -save and -resume (step 12 of
// tasks/08-tinystories.md). Beside the session's model, GPT-2 samples and scores, read from -data as cmd/fetch
// downloads it, without training (step 10 of tasks/10-gpt2.md). A fine-tune's
// checkpoint loads too, a chat model, which samples a continuation of its
// chat template, each special token shown by its name; the fine-tune itself
// trains in cmd/train (step 11 of tasks/12-finetune.md). With a chat model the
// Chat tab holds a conversation, each reply shown as it is drawn (step 6 of
// tasks/13-conversation.md).
//
// Usage:
//
//	go run ./cmd/studio [flags]
//
// It listens on -addr, 127.0.0.1:8080 by default, which may name another
// loopback address but no other (D11): the studio has no login. It prints
// the page's address and, with -open (the default), opens it in the default
// browser (D13). The corpora and GPT-2 are read from -data, which cmd/fetch
// fills, and the corpora's tokens from -data/tokens, which cmd/tokenize
// fills. The checkpoints are the files name.ckpt of -checkpoints, which the
// page's Save creates if needed.
// The session and its models live in memory: Ctrl+C stops a run, shuts the
// server down, and loses them, but for the checkpoints saved. For example:
//
//	go run ./cmd/studio
//	go run ./cmd/studio -addr 127.0.0.1:9000 -open=false
//	go run ./cmd/studio -checkpoints checkpoints/phase12   # phase 12's chat model, final.ckpt, to Load and talk with
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"runtime"
	"time"

	"tolk/internal/studio"
)

// config holds the flag values.
type config struct {
	addr, data, checkpoints string
	open                    bool
}

// shutdownTime is how long the server waits for its requests to end once it
// is told to stop.
const shutdownTime = 5 * time.Second

func main() {
	cfg, err := parse(os.Args[1:])
	if errors.Is(err, flag.ErrHelp) {
		os.Exit(0)
	}
	if err != nil {
		os.Exit(2) // parse has printed the error and the usage
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	context.AfterFunc(ctx, stop) // so that a second Ctrl+C ends the program at once
	if err := run(ctx, os.Stdout, cfg, openBrowser); err != nil {
		fmt.Fprintln(os.Stderr, "studio:", err)
		os.Exit(2)
	}
}

// parse returns the config of the command-line flags args. An error is the
// flag package's, which it has printed to stderr with the usage; -h gives
// flag.ErrHelp. Arguments after the flags are ignored.
func parse(args []string) (config, error) {
	var cfg config
	fs := flag.NewFlagSet(os.Args[0], flag.ContinueOnError)
	fs.StringVar(&cfg.addr, "addr", "127.0.0.1:8080", "the loopback address to listen on, host:port; port 0 picks a free one")
	fs.StringVar(&cfg.data, "data", "data", "directory with the corpora and GPT-2 (go run ./cmd/fetch fills it), and the corpora's tokens in its tokens/ (go run ./cmd/tokenize)")
	fs.StringVar(&cfg.checkpoints, "checkpoints", "checkpoints", "directory of the checkpoints that the page saves and loads, as cmd/train's -save writes them")
	fs.BoolVar(&cfg.open, "open", true, "open the page in the default browser")
	return cfg, fs.Parse(args)
}

// run serves the studio of a new session on cfg.addr until ctx ends, and
// then closes the session, which stops a run, and shuts the server down. It
// writes the page's address to w, and calls open with it if cfg.open; if
// open fails, it says so and goes on. It returns an error for an address
// that is not host:port with a loopback host, for one it cannot listen on,
// and for a server that fails or does not shut down within shutdownTime.
func run(ctx context.Context, w io.Writer, cfg config, open func(url string) error) error {
	if err := loopback(cfg.addr); err != nil {
		return err
	}
	ln, err := net.Listen("tcp", cfg.addr)
	if err != nil {
		return err
	}
	s := studio.NewSession(cfg.data, cfg.checkpoints)
	defer s.Close()
	srv := &http.Server{
		Handler:           studio.Handler(s),
		ReadHeaderTimeout: 10 * time.Second,
		// Every request's context ends with ctx, so that the streams of
		// events end and Shutdown does not wait for them.
		BaseContext: func(net.Listener) context.Context { return ctx },
	}
	served := make(chan error, 1)
	go func() { served <- srv.Serve(ln) }()

	url := "http://" + ln.Addr().String() + "/"
	fmt.Fprintf(w, "studio: %s (Ctrl+C stops it)\n", url)
	if cfg.open {
		if err := open(url); err != nil {
			fmt.Fprintf(w, "studio: cannot open a browser (%v); open the address above\n", err)
		}
	}
	select {
	case err := <-served:
		return err
	case <-ctx.Done():
	}
	fmt.Fprintln(w, "studio: stopping")
	s.Close() // stops a run, after its last point, and answers the actions still waiting
	shutdown, cancel := context.WithTimeout(context.Background(), shutdownTime)
	defer cancel()
	return srv.Shutdown(shutdown)
}

// loopback returns an error unless addr is host:port with a host that
// studio.LoopbackHost accepts (D11).
func loopback(addr string) error {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		return fmt.Errorf("-addr: %w", err)
	}
	if !studio.LoopbackHost(host) {
		return fmt.Errorf("-addr %s is not a loopback address: the studio has no login, so it listens only on localhost, 127.0.0.0/8 or ::1", addr)
	}
	return nil
}

// browser returns the command that opens url in the default browser on the
// system goos (D13), or "" for a system that has none the studio knows.
func browser(goos, url string) (name string, args []string) {
	switch goos {
	case "darwin":
		return "open", []string{url}
	case "linux":
		return "xdg-open", []string{url}
	case "windows":
		return "rundll32", []string{"url.dll,FileProtocolHandler", url}
	}
	return "", nil
}

// openBrowser opens url in the default browser of this system, and returns
// without waiting for it.
func openBrowser(url string) error {
	name, args := browser(runtime.GOOS, url)
	if name == "" {
		return fmt.Errorf("no browser command on %s", runtime.GOOS)
	}
	c := exec.Command(name, args...)
	if err := c.Start(); err != nil {
		return err
	}
	go c.Wait() // releases the process once it exits; open and xdg-open exit at once
	return nil
}
