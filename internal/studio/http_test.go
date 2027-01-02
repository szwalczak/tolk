package studio

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"mime"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"tolk/internal/dataset"
	"tolk/internal/nn"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer/tokentest"
	"tolk/internal/trainer"
)

// serve returns a test server of Handler(s). When t ends, the contexts of
// its requests end, as cmd/studio's do on Ctrl+C, so that a stream of
// events still open does not hold its Close.
func serve(t *testing.T, s *Session) *httptest.Server {
	t.Helper()
	srv := httptest.NewUnstartedServer(Handler(s))
	ctx, cancel := context.WithCancel(context.Background())
	srv.Config.BaseContext = func(net.Listener) context.Context { return ctx }
	srv.Start()
	t.Cleanup(func() {
		cancel()
		srv.Close()
	})
	return srv
}

// request sends method to url with body, as JSON for a POST, and returns the
// answer's code, the media type of its content and its body.
func request(c *http.Client, method, url, body string) (code int, typ, text string, err error) {
	req, err := http.NewRequest(method, url, strings.NewReader(body))
	if err != nil {
		return 0, "", "", err
	}
	if method == http.MethodPost {
		req.Header.Set("Content-Type", "application/json")
	}
	res, err := c.Do(req)
	if err != nil {
		return 0, "", "", err
	}
	defer res.Body.Close()
	b, err := io.ReadAll(res.Body)
	typ, _, _ = mime.ParseMediaType(res.Header.Get("Content-Type"))
	return res.StatusCode, typ, string(b), err
}

// jsonOf returns v in JSON, for a request's body.
func jsonOf(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// nextEvent reads the next event of a stream of the API from sc, its name and
// its data. It returns io.EOF at the end of the stream.
func nextEvent(sc *bufio.Scanner) (name, data string, err error) {
	for sc.Scan() {
		switch line := sc.Text(); {
		case line == "" && name != "":
			return name, data, nil
		case strings.HasPrefix(line, "event: "):
			name = strings.TrimPrefix(line, "event: ")
		case strings.HasPrefix(line, "data: "):
			data += strings.TrimPrefix(line, "data: ")
		default:
			return "", "", fmt.Errorf("line %q in an event %q", line, name)
		}
	}
	if err := sc.Err(); err != nil {
		return "", "", err
	}
	return "", "", io.EOF
}

// nextStatus reads the next event of a stream of /api/events from sc: an
// event "status" whose data is a Status in JSON. It returns io.EOF at the
// end of the stream.
func nextStatus(sc *bufio.Scanner) (Status, error) {
	name, data, err := nextEvent(sc)
	if err != nil {
		return Status{}, err
	}
	if name != "status" {
		return Status{}, fmt.Errorf("an event %q, want a status", name)
	}
	var st Status
	err = json.Unmarshal([]byte(data), &st)
	return st, err
}

// follow opens the stream of /api/events of srv until ctx ends, and returns
// a scanner of its lines. A line holds a whole status, which grows by about
// 0.5 kB with each run that has ended (D15), so it may be longer than
// bufio's 64 kB: TestHandlerRace ends hundreds of runs.
func follow(ctx context.Context, srv *httptest.Server) (*bufio.Scanner, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, srv.URL+"/api/events", nil)
	if err != nil {
		return nil, err
	}
	res, err := srv.Client().Do(req)
	if err != nil {
		return nil, err
	}
	if typ := res.Header.Get("Content-Type"); res.StatusCode != http.StatusOK || typ != "text/event-stream" {
		res.Body.Close()
		return nil, fmt.Errorf("/api/events: %d %s, want 200 text/event-stream", res.StatusCode, typ)
	}
	context.AfterFunc(ctx, func() { res.Body.Close() })
	sc := bufio.NewScanner(res.Body)
	sc.Buffer(nil, 16<<20)
	return sc, nil
}

// statusRoutes are the routes that answer with the session's status.
var statusRoutes = []string{"/api/status", "/api/build", "/api/train", "/api/stop"}

// TestRoutes: every route's status code, media type and body (D10), in the
// states of one session in turn: empty, ready, training, done after a stop,
// saved, resumed and stopped again, loaded, and ready again. An error is
// {"error": message}: 409 for an action that the state does not allow, 404 for
// a chart that does not exist, and 400 for a recipe that fails Check, a corpus
// not fetched, a body that is not one JSON value of the request's keys within
// 1 MB, a sample out of bounds, a text to score that is empty or outside the
// vocabulary (D18), a sampler that fails nn.Sampler.Check (D14 of
// tasks/09-inference.md), a compare chart of runs that are not numbers or have not
// ended (D15), or a checkpoint's name that is not one, already taken, or of no
// file (step 12 of tasks/08-tinystories.md). Every status answered is
// consistent.
func TestRoutes(t *testing.T) {
	s := newSession(t, testutil.CorpusDir(t, abText))
	srv := serve(t, s)
	r := long()
	bad, missing := r, r
	bad.Batch, missing.Corpus = 0, "pan-tadeusz"
	full := jsonOf(t, r)
	full += strings.Repeat(" ", 1<<20-len(full)) // a body of 1 MB, the most that a request may have (D10)
	const svg, csvType = "image/svg+xml", "text/csv"
	for _, c := range []struct {
		name, method, path, body string
		code                     int
		typ                      string // the media type of the answer
		want                     string // in the body, or in its error's message
		then                     State  // if not "", wait for the session to be in it
	}{
		{"the page", "GET", "/", "", 200, "text/html", "<title>tolk studio</title>", ""},
		{"a file of the page", "GET", "/static/style.css", "", 200, "text/css", "background", ""},
		{"a file the page does not have", "GET", "/static/none.js", "", 404, "text/plain", "not found", ""},
		{"a route that does not exist", "GET", "/api/none", "", 404, "text/plain", "not found", ""},
		{"a route by another method", "GET", "/api/build", "", 405, "text/plain", "Method Not Allowed", ""},
		{"the status while empty", "GET", "/api/status", "", 200, "application/json", `{"state":"empty","built":0,"recipe":null,`, ""},
		{"the presets", "GET", "/api/presets", "", 200, "application/json",
			`{"corpora":["pan-tadeusz","polishstories","shakespeare","tinystories"],`, ""},
		{"no checkpoints", "GET", "/api/checkpoints", "", 200, "application/json", `{"checkpoints":[]}`, ""},
		{"save while empty", "POST", "/api/save", `{"name":"a"}`, 409, "application/json", "save while empty", ""},
		{"resume while empty", "POST", "/api/resume", "{}", 409, "application/json", "resume while empty", ""},
		{"load a checkpoint that does not exist", "POST", "/api/load", `{"name":"a"}`, 400, "application/json", "a.ckpt: " + testutil.NoSuchFile, ""},
		{"load a name that is not one", "POST", "/api/load", `{"name":"../a"}`, 400, "application/json", `a checkpoint named "../a"`, ""},
		{"load's unknown key", "POST", "/api/load", `{"file":"a"}`, 400, "application/json", `unknown field "file"`, ""},
		{"train while empty", "POST", "/api/train", "{}", 409, "application/json", "train while empty", ""},
		{"a sample while empty", "POST", "/api/sample", `{"n":1}`, 409, "application/json", "sample while empty", ""},
		{"a score while empty", "POST", "/api/score", `{"text":"ąb"}`, 409, "application/json", "score while empty", ""},
		{"a model that is not one", "POST", "/api/sample", `{"model":"gpt3","n":1}`, 400, "application/json", `the model "gpt3"`, ""},
		{"a score of a model that is not one", "POST", "/api/score", `{"model":"ours","text":"ąb"}`, 400, "application/json",
			`the model "ours"`, ""},
		{"a sample of GPT-2 too long", "POST", "/api/sample", `{"model":"gpt2","n":1001}`, 400, "application/json",
			"a sample of 1001 ids after a prompt of 0 characters, want 0 to 1000", ""},
		{"GPT-2 not fetched", "POST", "/api/score", `{"model":"gpt2","text":"ąb"}`, 400, "application/json",
			"run go run ./cmd/fetch gpt2-config", ""},
		{"a chart while empty", "GET", "/chart/loss.svg", "", 409, "application/json", "chart while empty", ""},
		{"the log while empty", "GET", "/log.csv", "", 409, "application/json", "csv while empty", ""},
		{"a compare chart while empty", "GET", "/chart/compare.svg?runs=1", "", 400, "application/json",
			"compare run 1, want a run that has ended; the session has 0", ""},
		{"a compare chart of no runs", "GET", "/chart/compare.svg", "", 400, "application/json", "compare 0 runs, want 1 to 8", ""},
		{"a compare chart of runs that are not numbers", "GET", "/chart/compare.svg?runs=1,,2", "", 400, "application/json",
			`runs "1,,2", want run numbers separated by commas`, ""},
		{"a stop with no run", "POST", "/api/stop", "", 200, "application/json", `"state":"empty"`, ""},
		{"a recipe that fails Check", "POST", "/api/build", jsonOf(t, bad), 400, "application/json", "batch = 0, want ≥ 1", ""},
		{"a corpus not fetched", "POST", "/api/build", jsonOf(t, missing), 400, "application/json", "run go run ./cmd/fetch", ""},
		{"an unknown key", "POST", "/api/build", `{"lrate":0.1}`, 400, "application/json", `unknown field "lrate"`, ""},
		{"a key of the wrong type", "POST", "/api/sample", `{"n":"1"}`, 400, "application/json", "cannot unmarshal string", ""},
		{"a body that is not JSON", "POST", "/api/build", "corpus=shakespeare", 400, "application/json", "invalid character", ""},
		{"two values", "POST", "/api/build", jsonOf(t, r) + "{}", 400, "application/json", "more than one JSON value", ""},
		{"a value and a stray brace", "POST", "/api/build", jsonOf(t, r) + "}", 400, "application/json", "more than one JSON value", ""},
		{"a body over 1 MB", "POST", "/api/build", `{"corpus":"` + strings.Repeat("a", 1<<20) + `"}`, 400, "application/json", "request body too large", ""},

		{"build, from a body of 1 MB", "POST", "/api/build", full, 200, "application/json", `"state":"ready"`, ""},
		{"the status while ready", "GET", "/api/status", "", 200, "application/json",
			`"command":"go run ./cmd/mlp -context 2 -emb 2 -hidden 4 -sched cosine -batch 8 -steps 1000000 -every 1000000",` +
				`"params":41,"step":0,"steps":1000000,"resumable":false,"chat":false,"said":0,"trainBits":`, ""},
		{"the end of that status", "GET", "/api/status", "", 200, "application/json",
			`"note":"","err":"","runs":[],"last":null,"elapsed":0,"perSec":0,"left":null,`, ""},
		{"a sample at step 0", "POST", "/api/sample", `{"prompt":"ą","n":5,"seed":1}`, 200, "application/json", `"step":0}`, ""},
		{"a sample too long", "POST", "/api/sample", `{"n":10001}`, 400, "application/json", "a sample of 10001 ids", ""},
		{"a prompt outside the vocabulary", "POST", "/api/sample", `{"prompt":"x","n":1}`, 400, "application/json", `'x' (U+0078) at byte 0 is not in the vocabulary`, ""},
		{"the err of the last action", "GET", "/api/status", "", 200, "application/json", `is not in the vocabulary"`, ""},
		{"a sampler that fails Check", "POST", "/api/sample", `{"n":1,"temp":0.8,"topp":0}`, 400, "application/json", "studio: sample: topp = 0, want 0 < p ≤ 1", ""},
		{"a setting of the wrong type", "POST", "/api/sample", `{"n":1,"topk":0.5}`, 400, "application/json", "cannot unmarshal number 0.5", ""},
		{"a score at step 0", "POST", "/api/score", `{"text":"ąb"}`, 200, "application/json",
			`{"pieces":["ą","b"],"tokens":[1,1],"uniform":1.0986122886681096,"unit":"character","step":0,` +
				`"loss":[1.0986122886681096,1.0986122886681096],"mean":1.0986122886681096,"bits":1.0566416671474375}`, ""},
		{"a score of no text", "POST", "/api/score", `{}`, 400, "application/json", "score a text of 0 characters, want 1 to 10000", ""},
		{"a text outside the vocabulary", "POST", "/api/score", `{"text":"ąx"}`, 400, "application/json",
			`score: tokenizer: Encode: character 'x' (U+0078) at byte 2 is not in the vocabulary`, ""},
		{"a score's unknown key", "POST", "/api/score", `{"prompt":"ąb"}`, 400, "application/json", `unknown field "prompt"`, ""},
		{"the loss chart", "GET", "/chart/loss.svg", "", 200, svg, ">Loss</text>", ""},
		{"the norm chart", "GET", "/chart/norm.svg", "", 200, svg, ">Gradient norm, before clipping</text>", ""},
		{"the rate chart", "GET", "/chart/rate.svg", "", 200, svg, ">Learning rate</text>", ""},
		{"a chart that does not exist", "GET", "/chart/grad.svg", "", 404, "application/json", `"grad", want loss, norm or rate`, ""},
		{"a chart not in SVG", "GET", "/chart/loss.png", "", 404, "application/json", `"loss.png", want a name.svg`, ""},
		{"the log of a model just built", "GET", "/log.csv", "", 200, csvType, "step,batch,train,val,norm,max_norm,clipped\n", ""},
		{"train with no body", "POST", "/api/train", "", 400, "application/json", "the request's body: EOF", ""},
		{"train on a device that is not one", "POST", "/api/train", `{"device":"tpu"}`, 400, "application/json", `the device "tpu"`, ""},
		{"train an MLP on the GPU", "POST", "/api/train", `{"device":"gpu"}`, 400, "application/json",
			"gpu: the GPU runs a GPT's passes, and the model is an mlp", ""},
		{"train's unknown key", "POST", "/api/train", `{"gpu":true}`, 400, "application/json", `unknown field "gpu"`, ""},

		{"train", "POST", "/api/train", "{}", 200, "application/json", `"state":"training"`, ""},
		{"train while training", "POST", "/api/train", "{}", 409, "application/json", "train while training", ""},
		{"build while training", "POST", "/api/build", jsonOf(t, r), 409, "application/json", "build while training", ""},
		{"a sample while training", "POST", "/api/sample", `{"prompt":"ąb","n":5}`, 200, "application/json", `"text":"`, ""},
		{"a score while training", "POST", "/api/score", `{"text":"ąb"}`, 200, "application/json", `{"pieces":["ą","b"],`, ""},
		{"a chart while training", "GET", "/chart/loss.svg", "", 200, svg, "<svg", ""},
		{"stop", "POST", "/api/stop", "", 200, "application/json", `"state":"`, Done},

		{"the status when done", "GET", "/api/status", "", 200, "application/json", `"note":"stopped at step `, ""},
		{"the runs when done", "GET", "/api/status", "", 200, "application/json",
			`"runs":[{"n":1,"recipe":{"corpus":"shakespeare",`, ""},
		{"a run's summary", "GET", "/api/status", "", 200, "application/json",
			`},"shape":"n = 2, d = 2, H = 4, tanh","command":"go run ./cmd/mlp -context 2 -emb 2 -hidden 4 -sched cosine ` +
				`-batch 8 -steps 1000000 -every 1000000","note":"stopped at step `, ""},
		{"the compare chart when done", "GET", "/chart/compare.svg?runs=1&v=2", "", 200, svg,
			">Val loss</text>", ""},
		{"a compare chart of a run that has not ended", "GET", "/chart/compare.svg?runs=1,2", "", 400, "application/json",
			"compare run 2, want a run that has ended; the session has 1", ""},
		{"train when done", "POST", "/api/train", "{}", 409, "application/json", "train while done", ""},
		{"a sample when done", "POST", "/api/sample", `{"n":5}`, 200, "application/json", `"text":"`, ""},
		{"a score when done", "POST", "/api/score", `{"text":"b"}`, 200, "application/json", `{"pieces":["b"],`, ""},
		{"the log when done", "GET", "/log.csv", "", 200, csvType, "\n0,NaN,", ""},
		{"save", "POST", "/api/save", `{"name":"a"}`, 200, "application/json", `"state":"done"`, ""},
		{"the checkpoint saved", "GET", "/api/checkpoints", "", 200, "application/json", `{"checkpoints":["a"]}`, ""},
		{"save under a name taken", "POST", "/api/save", `{"name":"a"}`, 400, "application/json", "Save never replaces a checkpoint", ""},
		{"save under a name that is not one", "POST", "/api/save", `{"name":"a/b"}`, 400, "application/json", `a checkpoint named "a/b"`, ""},
		{"save's unknown key", "POST", "/api/save", `{"file":"b"}`, 400, "application/json", `unknown field "file"`, ""},
		{"resume an MLP on the GPU", "POST", "/api/resume", `{"device":"gpu"}`, 400, "application/json", "the model is an mlp", ""},
		{"resume", "POST", "/api/resume", "{}", 200, "application/json", `"state":"training"`, ""},
		{"save while training", "POST", "/api/save", `{"name":"b"}`, 409, "application/json", "save while training", ""},
		{"load while training", "POST", "/api/load", `{"name":"a"}`, 409, "application/json", "load while training", ""},
		{"resume while training", "POST", "/api/resume", "{}", 409, "application/json", "resume while training", ""},
		{"stop again", "POST", "/api/stop", "", 200, "application/json", `"state":"`, Done},
		{"the runs when stopped again", "GET", "/api/status", "", 200, "application/json", `"n":2,`, ""},
		{"the note of a run resumed", "GET", "/api/status", "", 200, "application/json", `"note":"resumed at step `, ""},
		{"load", "POST", "/api/load", `{"name":"a"}`, 200, "application/json", `"resumable":true,`, ""},
		{"the note of a checkpoint loaded", "GET", "/api/status", "", 200, "application/json", `"note":"loaded from a.ckpt: stopped at step `, ""},
		{"build again", "POST", "/api/build", jsonOf(t, r), 200, "application/json", `"state":"ready"`, ""},
	} {
		code, typ, body, err := request(srv.Client(), c.method, srv.URL+c.path, c.body)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		text := body
		if typ == "application/json" {
			var e struct{ Error string }
			if !json.Valid([]byte(body)) || !strings.HasSuffix(body, "\n") || code >= 400 && json.Unmarshal([]byte(body), &e) != nil {
				t.Errorf("%s: not a line of JSON: %q", c.name, body)
			}
			if code >= 400 {
				text = e.Error
			}
		}
		if code != c.code || typ != c.typ || !strings.Contains(text, c.want) {
			t.Errorf("%s: %s %s = %d %s %.300q, want %d %s with %q", c.name, c.method, c.path, code, typ, text, c.code, c.typ, c.want)
		}
		if code == 200 && slices.Contains(statusRoutes, c.path) {
			var st Status
			if err := json.Unmarshal([]byte(body), &st); err != nil {
				t.Errorf("%s: %v", c.name, err)
			} else if err := consistent(st); err != nil {
				t.Errorf("%s: %v", c.name, err)
			}
		}
		if c.then != "" {
			wait(t, s, c.then)
		}
	}
}

// TestPresets: /api/presets reads back as the corpora that dataset.Load and
// dataset.Stories know, sorted, and the recipes of phases 4 and 5 and phase
// 7's sweep model, which /api/build builds as they are, as the page will send
// them.
func TestPresets(t *testing.T) {
	s := newSession(t, testutil.CorpusDir(t, abText))
	srv := serve(t, s)
	_, _, body, err := request(srv.Client(), "GET", srv.URL+"/api/presets", "")
	if err != nil {
		t.Fatal(err)
	}
	var p struct {
		Corpora                []string
		Phase4, Phase5, Phase7 json.RawMessage
	}
	if err := json.Unmarshal([]byte(body), &p); err != nil {
		t.Fatal(err)
	}
	if want := slices.Sorted(slices.Values(slices.Concat(dataset.Corpora(), dataset.StoryCorpora()))); !slices.Equal(p.Corpora, want) {
		t.Errorf("corpora %q, want %q", p.Corpora, want)
	}
	for _, c := range []struct {
		name string
		raw  json.RawMessage
		want recipe.Recipe
	}{{"phase4", p.Phase4, recipe.Phase4()}, {"phase5", p.Phase5, recipe.Phase5()}, {"phase7", p.Phase7, recipe.Phase7Sweep()}} {
		var r recipe.Recipe
		if err := json.Unmarshal(c.raw, &r); err != nil || r != c.want {
			t.Errorf("%s = %+v (%v), want %+v", c.name, r, err, c.want)
		}
		if code, _, body, err := request(srv.Client(), "POST", srv.URL+"/api/build", string(c.raw)); err != nil || code != 200 {
			t.Errorf("build %s: %d %s %v", c.name, code, body, err)
		}
	}
}

// TestGPT: a GPT over the API, as the page drives it (done-when 6 of
// tasks/07-gpt.md), on characters, on tokens, and with the four choices of
// phase 11 that the form has (step 13 of tasks/11-modern.md): a recipe that the
// page's form sends, in which a choice the model does not read is "", builds
// with the command of cmd/train, which names those choices; it trains, and a
// sample and a score are served while it does and once it is done; its charts
// are drawn and its log is written.
func TestGPT(t *testing.T) {
	options := smallGPT()
	options.Norm, options.Act, options.Pos, options.KVHeads = "rms", "swiglu", "rope", 1
	for _, tt := range []struct {
		name     string
		r        recipe.Recipe
		command  string // what the command of the answer to build holds
		score    string // the keys that a score of "ąb\n" starts with
		answered string // how its status's unit shows in the score
	}{
		{"characters", smallGPT(), `"command":"go run ./cmd/train -`, `{"pieces":["ą","b","\n"],"tokens":[1,1,1],`, `"unit":"character"`},
		{"tokens", smallTokens(), `"command":"go run ./cmd/train -`, `{"pieces":["ąb","\n"],"tokens":[1,1],`, `"unit":"token"`},
		{"options", options, ` -norm rms -act swiglu -pos rope -kv-heads 1 `, `{"pieces":["ą","b","\n"],"tokens":[1,1,1],`, `"unit":"character"`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := testutil.CorpusDir(t, abText)
			if tt.r.Vocab > 0 {
				tokentest.Files(t, dir, abText, tt.r.Vocab)
			}
			s := newSession(t, dir)
			srv := serve(t, s)
			r := tt.r
			r.Steps, r.Every = 200, 100
			steps := []struct {
				method, path, body string
				code               int
				has                string
			}{
				{"POST", "/api/build", jsonOf(t, r), 200, tt.command},
				{"POST", "/api/train", "{}", 200, `"state":"training"`},
				{"POST", "/api/sample", `{"prompt":"ąb","n":5,"seed":1}`, 200, `"text":"`},
				{"POST", "/api/score", `{"text":"ąb\n"}`, 200, tt.score},
			}
			for _, c := range steps {
				code, _, body, err := request(srv.Client(), c.method, srv.URL+c.path, c.body)
				if err != nil || code != c.code || !strings.Contains(body, c.has) {
					t.Errorf("%s %s: %d %s (%v), want %d with %s", c.method, c.path, code, body, err, c.code, c.has)
				}
			}
			wait(t, s, Done)
			for _, c := range []struct{ method, path, body, has string }{
				{"POST", "/api/sample", `{"n":5}`, `"step":200`},
				{"POST", "/api/score", `{"text":"ąb\n"}`, tt.answered},
				{"GET", "/chart/loss.svg", "", ">Loss</text>"},
				{"GET", "/chart/compare.svg?runs=1", "", "bits per byte"},
				{"GET", "/log.csv", "", "\n200,"},
				{"GET", "/api/status", "", `"note":"done: 200 steps"`},
			} {
				code, _, body, err := request(srv.Client(), c.method, srv.URL+c.path, c.body)
				if err != nil || code != 200 || !strings.Contains(body, c.has) {
					t.Errorf("%s %s: %d %s (%v), want 200 with %s", c.method, c.path, code, body, err, c.has)
				}
			}
		})
	}
}

// TestLogCSV: /log.csv is trainer.WriteCSV of the session's log, which is
// cmd/mlp's -csv (done-when 2): the header alone once the model is built,
// and every point once it has trained.
func TestLogCSV(t *testing.T) {
	s, _ := built(t, small())
	srv := serve(t, s)
	for _, when := range []State{Ready, Done} {
		if when == Done {
			if err := s.Train(CPU); err != nil {
				t.Fatal(err)
			}
			wait(t, s, Done)
		}
		m, err := s.snapshot(csv)
		if err != nil {
			t.Fatal(err)
		}
		var want bytes.Buffer
		if err := trainer.WriteCSV(&want, m.log); err != nil {
			t.Fatal(err)
		}
		code, typ, body, err := request(srv.Client(), "GET", srv.URL+"/log.csv", "")
		if err != nil || code != 200 || typ != "text/csv" || body != want.String() {
			t.Errorf("%s: %d %s %v\n%s\nwant 200 text/csv\n%s", when, code, typ, err, body, want.String())
		}
	}
}

// TestCheckpointsRoute: /api/checkpoints answers the error of a directory of
// checkpoints that cannot be read, a file, with a 400 (step 12 of
// tasks/08-tinystories.md); TestRoutes has the list of one that can.
func TestCheckpointsRoute(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("a file in the directory's place reads as a directory that does not exist (Session.Checkpoints)")
	}
	file := filepath.Join(t.TempDir(), "file")
	if err := os.WriteFile(file, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	s := NewSession(t.TempDir(), file)
	t.Cleanup(s.Close)
	srv := serve(t, s)
	code, typ, body, err := request(srv.Client(), "GET", srv.URL+"/api/checkpoints", "")
	if err != nil || code != 400 || typ != "application/json" || !strings.Contains(body, "the checkpoints: ") ||
		!strings.Contains(body, "not a directory") {
		t.Errorf("GET /api/checkpoints of a file = %d %s %q, %v; want 400 with the error of reading it", code, typ, body, err)
	}
}

// TestSampleRoute: /api/sample answers what Sample draws for the prompt, n,
// seed and sampler of its body, with the step it was drawn at: the prompt and
// the text, each a list of pieces, on characters one text each, and an empty
// prompt or text none, never null. A setting left out is plain sampling's
// (D14 of tasks/09-inference.md). On the untrained model, each setting that
// the body names draws the most probable id, where plain sampling would not,
// so that each is seen to reach Sample. Then, at the steps of a run done, two
// seeds draw two texts, so that the seed is seen to reach Sample.
func TestSampleRoute(t *testing.T) {
	s, _ := built(t, small())
	srv := serve(t, s)
	plain, _, err := drawText(s, Ours, "ąb", 40, 1, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		body string // after the prompt, n and seed
		sp   *nn.Sampler
	}{
		{``, nil},
		{`,"temp":1,"topk":0,"topp":1`, nil},
		{`,"temp":0`, &nn.Sampler{Temp: 0, TopP: 1}},
		{`,"topk":1`, &nn.Sampler{Temp: 1, TopK: 1, TopP: 1}},
		{`,"topp":0.01`, &nn.Sampler{Temp: 1, TopP: 0.01}},
		{`,"temp":0.5,"topk":2,"topp":0.01`, &nn.Sampler{Temp: 0.5, TopK: 2, TopP: 0.01}},
	} {
		text, _, err := drawText(s, Ours, "ąb", 40, 1, tt.sp)
		if err != nil {
			t.Fatal(err)
		}
		want := fmt.Sprintf(`{"prompt":[{"text":"ąb"}],"text":[{"text":%s}],"step":0}`+"\n", jsonOf(t, text))
		_, _, body, err := request(srv.Client(), "POST", srv.URL+"/api/sample", `{"prompt":"ąb","n":40,"seed":1`+tt.body+`}`)
		if err != nil || body != want || (text == plain) != (tt.sp == nil) {
			t.Errorf("%s: %q %v, want %q, which plain sampling draws: %v", tt.body, body, err, want, tt.sp == nil)
		}
	}
	if err := s.Train(CPU); err != nil {
		t.Fatal(err)
	}
	wait(t, s, Done)
	var texts []string
	for seed := range uint64(2) {
		text, step, err := drawText(s, Ours, "ąb", 40, seed, nil)
		if err != nil {
			t.Fatal(err)
		}
		want := fmt.Sprintf(`{"prompt":[{"text":"ąb"}],"text":[{"text":%s}],"step":%d}`+"\n", jsonOf(t, text), step)
		_, _, body, err := request(srv.Client(), "POST", srv.URL+"/api/sample", fmt.Sprintf(`{"prompt":"ąb","n":40,"seed":%d}`, seed))
		if err != nil || body != want || step != small().Steps {
			t.Errorf("seed %d: %q %v, want %q at step %d", seed, body, err, want, small().Steps)
		}
		texts = append(texts, text)
	}
	if texts[0] == texts[1] {
		t.Errorf("seeds 0 and 1 both draw %q", texts[0])
	}
	_, _, body, err := request(srv.Client(), "POST", srv.URL+"/api/sample", `{"prompt":"","n":3}`)
	if err != nil || !strings.HasPrefix(body, `{"prompt":[],"text":[{"text":`) {
		t.Errorf("an empty prompt: %q %v, want no piece of it", body, err)
	}
	_, _, body, err = request(srv.Client(), "POST", srv.URL+"/api/sample", `{"prompt":"ąb","n":0}`)
	if want := fmt.Sprintf(`{"prompt":[{"text":"ąb"}],"text":[],"step":%d}`+"\n", small().Steps); err != nil || body != want {
		t.Errorf("n = 0: %q %v, want %q, no piece and no null", body, err, want)
	}
}

// TestScoreRoute: /api/score answers the JSON of what Score makes of the
// text of its body, here with a run done, at its steps.
func TestScoreRoute(t *testing.T) {
	s, _ := built(t, small())
	srv := serve(t, s)
	if err := s.Train(CPU); err != nil {
		t.Fatal(err)
	}
	wait(t, s, Done)
	sc, err := s.Score(Ours, "ąb\nb")
	if err != nil {
		t.Fatal(err)
	}
	want := jsonOf(t, sc) + "\n"
	_, _, body, err := request(srv.Client(), "POST", srv.URL+"/api/score", `{"text":"ąb\nb"}`)
	if err != nil || body != want || sc.Step != small().Steps {
		t.Errorf("%q %v, want %q at step %d", body, err, want, small().Steps)
	}
}

// TestGPT2Route (step 10 of tasks/10-gpt2.md): /api/sample and /api/score of
// the model "gpt2" answer what Sample and Score of GPT2 make of their bodies,
// at step 0, while the session's model is Empty and then once it has trained.
// "model": "" is the session's model, as no key is.
func TestGPT2Route(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	withGPT2(t, dir)
	s := newSession(t, dir)
	srv := serve(t, s)
	check := func(when string) {
		t.Helper()
		d, err := s.Sample(GPT2, "ąb", 20, 3, &nn.Sampler{Temp: 0.8, TopK: 50, TopP: 0.9})
		if err != nil {
			t.Fatal(err)
		}
		sc, err := s.Score(GPT2, "ąb\nb")
		if err != nil {
			t.Fatal(err)
		}
		for _, tt := range []struct{ path, body, want string }{
			{"/api/sample", `{"model":"gpt2","prompt":"ąb","n":20,"seed":3,"temp":0.8,"topk":50,"topp":0.9}`,
				jsonOf(t, d) + "\n"},
			{"/api/score", `{"model":"gpt2","text":"ąb\nb"}`, jsonOf(t, sc) + "\n"},
		} {
			if _, _, body, err := request(srv.Client(), "POST", srv.URL+tt.path, tt.body); err != nil || body != tt.want {
				t.Errorf("%s: POST %s %s = %q %v, want %q", when, tt.path, tt.body, body, err, tt.want)
			}
		}
	}
	check("empty")
	if err := s.Build(small()); err != nil {
		t.Fatal(err)
	}
	if err := s.Train(CPU); err != nil {
		t.Fatal(err)
	}
	wait(t, s, Done)
	check("done")
	sc, err := s.Score(Ours, "ąb")
	if err != nil {
		t.Fatal(err)
	}
	if _, _, body, err := request(srv.Client(), "POST", srv.URL+"/api/score", `{"model":"","text":"ąb"}`); err != nil || body != jsonOf(t, sc)+"\n" {
		t.Errorf(`POST /api/score {"model":""} = %q %v, want the session's model's score %q`, body, err, jsonOf(t, sc))
	}
}

// TestEvents: the stream of /api/events (D8). Its first event is the status
// at once. While a run trains, each event comes at least D8's 250 ms after
// the one before (at most 4 a second), here allowing half of it for the
// delivery, and its steps have grown since the one before; once the run is
// stopped, the last event is the status of the run done. Every event is a
// consistent status. When the client goes, the handler ends, and its
// subscription with it.
func TestEvents(t *testing.T) {
	s, _ := built(t, long())
	srv := serve(t, s)
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	sc, err := follow(ctx, srv)
	if err != nil {
		t.Fatal(err)
	}
	var got []Status
	var at []time.Time
	next := func() Status {
		st, err := nextStatus(sc)
		if err != nil {
			t.Fatalf("after %d events: %v", len(got), err)
		}
		got, at = append(got, st), append(at, time.Now())
		return st
	}
	if st := next(); st.State != Ready || st.Step != 0 {
		t.Fatalf("the first event: %s at step %d, want ready at 0", st.State, st.Step)
	}
	if err := s.Train(CPU); err != nil {
		t.Fatal(err)
	}
	for trained := 0; trained < 3; {
		if st := next(); st.State == Training && st.Step > 0 {
			trained++
		}
	}
	s.Stop()
	for next().State != Done {
	}
	if last, st := got[len(got)-1], s.Status(); last.Step != st.Step || last.Note != st.Note || last.Last.Step != st.Step {
		t.Errorf("the last event at step %d (%q), want the status at %d (%q)", last.Step, last.Note, st.Step, st.Note)
	}
	for i, st := range got {
		if err := consistent(st); err != nil {
			t.Errorf("event %d: %v", i, err)
		}
		if i == 0 {
			continue
		}
		if gap := at[i].Sub(at[i-1]); gap < 125*time.Millisecond {
			t.Errorf("event %d: %v after the one before, want about 250ms", i, gap)
		}
		if prev := got[i-1]; st.Step < prev.Step || st.State == Training && prev.State == Training && st.Step == prev.Step {
			t.Errorf("event %d: %s at step %d after %s at %d, want the steps grown", i, st.State, st.Step, prev.State, prev.Step)
		}
	}
	t.Logf("%d events", len(got))

	cancel()
	for deadline := time.Now().Add(timeout); subscribers(s) > 0; time.Sleep(time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatalf("%d subscriptions left after the client has gone, want 0", subscribers(s))
		}
	}
}

// TestEventsAtOnce: the event of a change that comes more than eventGap
// after the event before is sent at once (D8): the gap runs from the last
// event, not from the change.
func TestEventsAtOnce(t *testing.T) {
	s := newSession(t, t.TempDir())
	srv := serve(t, s)
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	sc, err := follow(ctx, srv)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := nextStatus(sc); err != nil {
		t.Fatal(err)
	}
	time.Sleep(2 * eventGap)
	start := time.Now()
	s.record(errors.New("a change"))
	st, err := nextStatus(sc)
	if d := time.Since(start); err != nil || st.Err != "a change" || d >= eventGap/2 {
		t.Errorf("a change %v after the last event: event %q (%v) after %v, want it at once", 2*eventGap, st.Err, err, d)
	}
}

// writer is an http.ResponseWriter that cannot flush, and whose every Write
// fails if broken.
type writer struct {
	header http.Header
	body   bytes.Buffer
	broken bool
}

func (w *writer) Header() http.Header { return w.header }
func (w *writer) WriteHeader(int)     {}
func (w *writer) Write(b []byte) (int, error) {
	if w.broken {
		return 0, errors.New("broken pipe")
	}
	return w.body.Write(b)
}

// subscribers returns the number of subscriptions of s.
func subscribers(s *Session) int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.subs)
}

// TestEventsEnd: a stream of events ends as soon as it cannot go on. A
// response that cannot be flushed ends after its first event, and one to a
// client that has gone at its first Write. A client that leaves ends the
// stream at once, with only the first event sent: while nothing changes,
// and while the event of a change waits for its gap.
func TestEventsEnd(t *testing.T) {
	s := newSession(t, t.TempDir())
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	for _, c := range []struct {
		name   string
		broken bool
		events int
	}{
		{"a response that cannot be flushed", false, 1},
		{"a client gone", true, 0},
	} {
		w := &writer{header: http.Header{}, broken: c.broken}
		events(w, httptest.NewRequestWithContext(ctx, "GET", "/api/events", nil), s)
		if n := strings.Count(w.body.String(), "event: status\n"); n != c.events {
			t.Errorf("%s: %d events, want %d", c.name, n, c.events)
		}
	}

	for _, change := range []bool{false, true} {
		leave, cancel := context.WithCancel(ctx)
		w, took, start := httptest.NewRecorder(), make(chan time.Duration), time.Now()
		go func() {
			events(w, httptest.NewRequestWithContext(leave, "GET", "/api/events", nil), s)
			took <- time.Since(start)
		}()
		for subscribers(s) == 0 {
			time.Sleep(time.Millisecond)
		}
		if change {
			s.record(fmt.Errorf("change %v", start)) // whose event waits for the gap
		}
		time.Sleep(eventGap / 5)
		cancel()
		if d := <-took; d >= eventGap {
			t.Errorf("a client that leaves, change %v: the stream ended %v after it began, want before the gap of %v", change, d, eventGap)
		}
		if n := strings.Count(w.Body.String(), "event: status\n"); n != 1 {
			t.Errorf("a client that leaves, change %v: %d events, want 1", change, n)
		}
	}
}

// TestGuard: D11's checks, on a request to /api/status or to /api/stop,
// which answer 200 when the request passes. A Host that is not a loopback
// name, a cross-origin POST by Sec-Fetch-Site or by Origin, and a POST that
// is not JSON are refused; a request from no browser, which sends neither
// header, passes, as does a cross-origin GET, which changes nothing.
func TestGuard(t *testing.T) {
	h := Handler(newSession(t, t.TempDir()))
	const local = "127.0.0.1:8080"
	jsonType := map[string]string{"Content-Type": "application/json"}
	with := func(k, v string) map[string]string {
		return map[string]string{"Content-Type": "application/json", k: v}
	}
	for _, c := range []struct {
		name, method, host string
		header             map[string]string
		code               int
	}{
		{"a loopback address", "GET", local, nil, 200},
		{"another of 127.0.0.0/8, with no port", "GET", "127.0.0.2", nil, 200},
		{"IPv6's", "GET", "[::1]:8080", nil, 200},
		{"localhost, in capitals", "GET", "LOCALHOST:8080", nil, 200},
		{"a name rebound to the loopback address", "GET", "evil.example:8080", nil, 403},
		{"a name that starts with localhost", "GET", "localhost.evil.example", nil, 403},
		{"an address of the network", "GET", "192.168.1.2:8080", nil, 403},
		{"every address", "GET", "0.0.0.0:8080", nil, 403},
		{"no Host", "GET", "", nil, 403},
		{"a cross-origin GET", "GET", local, map[string]string{"Sec-Fetch-Site": "cross-site"}, 200},
		{"a POST from no browser", "POST", local, jsonType, 200},
		{"a same-origin POST", "POST", local, with("Sec-Fetch-Site", "same-origin"), 200},
		{"a same-origin POST by Origin", "POST", local, with("Origin", "http://"+local), 200},
		{"a cross-site POST", "POST", local, with("Sec-Fetch-Site", "cross-site"), 403},
		{"a POST from another origin", "POST", local, with("Origin", "http://evil.example"), 403},
		{"a POST of a rebound name", "POST", "evil.example:8080", jsonType, 403},
		{"JSON with a charset", "POST", local, map[string]string{"Content-Type": "application/json; charset=utf-8"}, 200},
		{"JSON with a parameter that does not parse", "POST", local, map[string]string{"Content-Type": "application/json; charset"}, 415},
		{"a form", "POST", local, map[string]string{"Content-Type": "application/x-www-form-urlencoded"}, 415},
		{"text", "POST", local, map[string]string{"Content-Type": "text/plain"}, 415},
		{"no content type", "POST", local, nil, 415},
	} {
		path := "/api/status"
		if c.method == "POST" {
			path = "/api/stop"
		}
		req := httptest.NewRequest(c.method, path, nil)
		req.Host = c.host
		for k, v := range c.header {
			req.Header.Set(k, v)
		}
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		if w.Code != c.code {
			t.Errorf("%s: %s %s, Host %q, %v = %d %q, want %d", c.name, c.method, path, c.host, c.header, w.Code, w.Body, c.code)
		}
	}
}

// TestLoopbackHost: localhost in any case, and the addresses of 127.0.0.0/8
// and ::1; no other name or address, and nothing with a port or brackets.
func TestLoopbackHost(t *testing.T) {
	for _, c := range []struct {
		host string
		want bool
	}{
		{"localhost", true}, {"LocalHost", true}, {"127.0.0.1", true}, {"127.255.0.9", true}, {"::1", true},
		{"", false}, {"0.0.0.0", false}, {"::", false}, {"10.0.0.1", false}, {"128.0.0.1", false},
		{"localhost.example", false}, {"evil.example", false}, {"127.0.0.1:8080", false}, {"[::1]", false},
	} {
		if got := LoopbackHost(c.host); got != c.want {
			t.Errorf("LoopbackHost(%q) = %v, want %v", c.host, got, c.want)
		}
	}
}

// TestReply: a value that has no JSON is a 500, which no answer of Handler
// gives: a Status writes its NaN as null.
func TestReply(t *testing.T) {
	w := httptest.NewRecorder()
	reply(w, http.StatusOK, math.NaN())
	if w.Code != http.StatusInternalServerError || !strings.Contains(w.Body.String(), "unsupported value: NaN") {
		t.Errorf("reply(NaN) = %d %q, want 500", w.Code, w.Body)
	}
}

// TestRender: what render draws is written once it is done, with its type,
// and a drawing that fails answers its error alone, with the error's code,
// even after it has written part of itself.
func TestRender(t *testing.T) {
	for _, c := range []struct {
		name      string
		err       error
		code      int
		typ, body string
	}{
		{"done", nil, 200, "image/svg+xml", "<svg/>"},
		{"failed", fmt.Errorf("%w: half drawn", ErrNoChart), 404, "application/json", `{"error":"studio: no such chart: half drawn"}` + "\n"},
	} {
		w := httptest.NewRecorder()
		render(w, "image/svg+xml", func(w io.Writer) error {
			if c.err != nil {
				io.WriteString(w, "<svg")
				return c.err
			}
			_, err := io.WriteString(w, "<svg/>")
			return err
		})
		if typ := w.Header().Get("Content-Type"); w.Code != c.code || typ != c.typ || w.Body.String() != c.body {
			t.Errorf("%s: %d %s %q, want %d %s %q", c.name, w.Code, typ, w.Body, c.code, c.typ, c.body)
		}
	}
}

// TestHandlerRace is done-when 4 through HTTP, under go test -race: 6
// clients send the API's requests in a random order for a second while 2
// more follow the events. Every answer is 200 or 409, and every status they
// read, answered or streamed, is consistent. So that the test is not one of
// refusals, at least one run has started, and one sample has been drawn from
// a model that has trained and one text scored by one.
func TestHandlerRace(t *testing.T) {
	s := newSession(t, testutil.CorpusDir(t, abText))
	srv := serve(t, s)
	r := small()
	r.Steps, r.Every = 2000, 500
	routes := []struct{ method, path, body string }{
		{"POST", "/api/build", jsonOf(t, r)}, {"POST", "/api/train", "{}"}, {"POST", "/api/stop", ""},
		{"POST", "/api/sample", `{"prompt":"ąb","n":20}`}, {"POST", "/api/score", `{"text":"ąb\n"}`}, {"GET", "/api/status", ""},
		{"GET", "/chart/loss.svg", ""}, {"GET", "/chart/norm.svg", ""}, {"GET", "/chart/rate.svg", ""}, {"GET", "/log.csv", ""},
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	var trains, samples, scores, events atomic.Int64
	trained := map[string]*atomic.Int64{"/api/sample": &samples, "/api/score": &scores} // answers with the step
	var wg sync.WaitGroup
	for g := range 6 {
		wg.Go(func() {
			rng := tensor.NewRNG(uint64(g))
			for ctx.Err() == nil {
				q := routes[rng.IntN(len(routes))]
				code, _, body, err := request(srv.Client(), q.method, srv.URL+q.path, q.body)
				var st Status
				var answer struct{ Step int }
				switch {
				case err != nil:
				case code == 409:
					continue
				case code != 200:
					err = fmt.Errorf("%d %s", code, body)
				case slices.Contains(statusRoutes, q.path):
					if err = json.Unmarshal([]byte(body), &st); err == nil {
						err = consistent(st)
					}
					if err == nil && q.path == "/api/train" {
						trains.Add(1)
					}
				case trained[q.path] != nil:
					if err = json.Unmarshal([]byte(body), &answer); err == nil && answer.Step > 0 {
						trained[q.path].Add(1)
					}
				}
				if err != nil {
					t.Errorf("%s %s: %v", q.method, q.path, err)
					return
				}
			}
		})
	}
	for range 2 {
		wg.Go(func() {
			sc, err := follow(ctx, srv)
			for err == nil {
				var st Status
				if st, err = nextStatus(sc); err == nil {
					err = consistent(st)
					events.Add(1)
				}
			}
			if ctx.Err() == nil {
				t.Errorf("events: %v", err)
			}
		})
	}
	wg.Wait()
	t.Logf("%d runs started, %d samples and %d scores of a trained model, %d events",
		trains.Load(), samples.Load(), scores.Load(), events.Load())
	if trains.Load() == 0 || samples.Load() == 0 || scores.Load() == 0 || events.Load() == 0 {
		t.Error("want at least one of each")
	}
}

// watched trains r once through the studio at srv, as the page watches it
// (D2, D8): a client follows the events, and another fetches the three
// charts every second, with the step in the URL as the page will. It returns
// the status of the run done, the events and the charts.
func watched(t *testing.T, srv *httptest.Server, r recipe.Recipe) (st Status, events, charts int) {
	t.Helper()
	c := srv.Client()
	if code, _, body, err := request(c, "POST", srv.URL+"/api/build", jsonOf(t, r)); err != nil || code != 200 {
		t.Fatalf("build: %d %s %v", code, body, err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	sc, err := follow(ctx, srv)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	wg.Go(func() {
		tick := time.NewTicker(time.Second)
		defer tick.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-tick.C:
			}
			for _, name := range []string{"loss", "norm", "rate"} {
				url := fmt.Sprintf("%s/chart/%s.svg?v=%d", srv.URL, name, charts)
				if code, _, _, err := request(c, "GET", url, ""); err == nil && code == 200 {
					charts++
				}
			}
		}
	})
	if code, _, body, err := request(c, "POST", srv.URL+"/api/train", "{}"); err != nil || code != 200 {
		t.Fatalf("train: %d %s %v", code, body, err)
	}
	for st.State != Done {
		if st, err = nextStatus(sc); err != nil {
			t.Fatal(err)
		}
		events++
	}
	cancel()
	wg.Wait()
	return st, events, charts
}

// median returns the median of xs, the mean of the two in the middle for an
// even number of them.
func median(xs []float64) float64 {
	xs = slices.Sorted(slices.Values(xs))
	return (xs[(len(xs)-1)/2] + xs[len(xs)/2]) / 2
}

// TestWatching is the experiment of done-when 3, what watching costs (design
// note 1). Phase 5's recipe trains for 3,000 steps 5 times through the
// studio, watched as the page watches it, alternating with 5 runs of Train
// called directly, and the medians of their steps per second are compared:
// predicted within 2%. The corpus is the first 100,000 characters of Tiny
// Shakespeare, so that the run's 3 points, whose evaluations both kinds of
// run make alike, take a small share of it. Every run's log is the same to
// the bit. Then, on the whole corpus, a run measures a sample of 500
// characters drawn mid-run (predicted 30 ms, 8 steps) and the delay of a
// stop (the rest of a step and one point: ≤ 3.6 s).
func TestWatching(t *testing.T) {
	testutil.LongExperiment(t)
	testutil.Corpus(t, "shakespeare")
	s := newSession(t, testutil.DataDir)
	srv := serve(t, s)
	r := recipe.Phase5()
	r.Steps, r.Cut = 3000, 100_000
	c, err := recipe.Load(testutil.DataDir, r)
	if err != nil {
		t.Fatal(err)
	}
	var direct, studio, evaluating []float64
	for i := range 5 {
		x := recipe.New(r, c)
		start := time.Now()
		log := trainer.Run(x.Model, c.IDs, c.Train, c.Split.Val.List(), x.Opt, x.TC)
		direct = append(direct, float64(r.Steps)/time.Since(start).Seconds())
		var want bytes.Buffer
		if err := trainer.WriteCSV(&want, log); err != nil {
			t.Fatal(err)
		}

		st, events, charts := watched(t, srv, r)
		studio, evaluating = append(studio, st.PerSec), append(evaluating, st.Evaluating)
		if _, _, got, err := request(srv.Client(), "GET", srv.URL+"/log.csv", ""); err != nil || got != want.String() {
			t.Errorf("run %d: the studio's log is not Train's (%v)", i, err)
		}
		t.Logf("run %d: Train %.1f steps/s, the studio %.1f (%d events, %d charts; evaluating %.1f%%)",
			i, direct[i], studio[i], events, charts, 100*st.Evaluating)
	}
	t.Logf("medians: Train %.1f steps/s, the studio %.1f, %+.2f%%; evaluating %.1f%% of the studio's run",
		median(direct), median(studio), 100*(median(studio)/median(direct)-1), 100*median(evaluating))

	r = recipe.Phase5()
	if code, _, body, err := request(srv.Client(), "POST", srv.URL+"/api/build", jsonOf(t, r)); err != nil || code != 200 {
		t.Fatalf("build: %d %s %v", code, body, err)
	}
	if err := s.Train(CPU); err != nil {
		t.Fatal(err)
	}
	for s.Status().Step < 1000 {
		time.Sleep(10 * time.Millisecond)
	}
	st := s.Status()
	step := st.Elapsed * (1 - st.Evaluating) / float64(st.Step) // the time of a step, without the point's evaluation
	var costs []float64
	for seed := range 5 {
		start := time.Now()
		code, _, body, err := request(srv.Client(), "POST", srv.URL+"/api/sample", fmt.Sprintf(`{"prompt":"ROMEO:","n":500,"seed":%d}`, seed))
		if err != nil || code != 200 {
			t.Fatalf("sample: %d %s %v", code, body, err)
		}
		costs = append(costs, time.Since(start).Seconds())
	}
	start := time.Now()
	if code, _, body, err := request(srv.Client(), "POST", srv.URL+"/api/stop", ""); err != nil || code != 200 {
		t.Fatalf("stop: %d %s %v", code, body, err)
	}
	st = wait(t, s, Done)
	t.Logf("the whole corpus: a sample of 500 characters at step 1000 or so takes %.1f ms (median of 5), %.1f steps of %.2f ms",
		1000*median(costs), median(costs)/step, 1000*step)
	t.Logf("a stop at step %d takes %.2f s to end the run, whose 2 points took %.2f s each: %s",
		st.Step, time.Since(start).Seconds(), st.Evaluating*st.Elapsed/2, st.Note)
}
