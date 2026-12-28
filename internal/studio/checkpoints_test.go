package studio

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"

	"tolk/internal/recipe"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// stopped runs r on the corpus of dir as recipe.New and trainer.Run do, stopped
// after step at as a session's Stop stops it in that step's tick, and returns
// the run, its corpus, its log and the State of its last point, the last that
// Config.Save was given.
func stopped(t *testing.T, dir string, r recipe.Recipe, at int) (*recipe.Run, *recipe.Corpus, []trainer.Point, trainer.State) {
	t.Helper()
	c, err := recipe.Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	x := recipe.New(r, c)
	tc, done := x.TC, make(chan struct{})
	var last trainer.State
	tc.Done = done
	tc.Tick = func(k trainer.Tick) {
		if k.Step == at {
			close(done)
		}
	}
	tc.Save = func(st trainer.State) error {
		last = st
		return nil
	}
	log := trainer.Run(x.Model, c.IDs, x.Train, x.Val, x.Opt, tc)
	return x, c, log, last
}

// checkpointAt writes into ckptDir the checkpoint name of r on the corpus of
// dir, stopped after step at, as cmd/train -save writes it at the last point.
func checkpointAt(t *testing.T, dir, ckptDir, name string, r recipe.Recipe, at int) {
	t.Helper()
	x, _, _, st := stopped(t, dir, r, at)
	if err := x.WriteCheckpoint(filepath.Join(ckptDir, name+ckptExt), st); err != nil {
		t.Fatal(err)
	}
}

// resumedCSV returns the log, as CSV, of r on the corpus of dir stopped after
// step at and resumed from the State of its last point, in memory: the run of a
// session that never saved it.
func resumedCSV(t *testing.T, dir string, r recipe.Recipe, at int) string {
	t.Helper()
	x, c, _, st := stopped(t, dir, r, at)
	tc := x.TC
	tc.From = &st
	var b strings.Builder
	if err := trainer.WriteCSV(&b, trainer.Run(x.Model, c.IDs, x.Train, x.Val, x.Opt, tc)); err != nil {
		t.Fatal(err)
	}
	return b.String()
}

// csvOf returns the log of the session's model, as WriteCSV writes it.
func csvOf(t *testing.T, s *Session) string {
	t.Helper()
	var b bytes.Buffer
	if err := s.WriteCSV(&b); err != nil {
		t.Fatal(err)
	}
	return b.String()
}

// logsOf returns the logs of the session's runs (D15), each as CSV.
func logsOf(t *testing.T, s *Session) []string {
	t.Helper()
	s.mu.Lock()
	runs := s.runs
	s.mu.Unlock()
	var logs []string
	for _, r := range runs {
		var b strings.Builder
		if err := trainer.WriteCSV(&b, r.log); err != nil {
			t.Fatal(err)
		}
		logs = append(logs, b.String())
	}
	return logs
}

// TestSaveLoadResume is done-when 7 of tasks/08-tinystories.md: a run stopped
// in a session A and saved, then loaded by a session B on the same directories
// and resumed there, writes the same CSV, to the byte, as A resuming the run
// itself, in memory, and as trainer.Run stopped after the same step and resumed
// from its State, which never saw a file: a session saved and loaded continues as
// one never saved. A samples and scores between its stop and its Save, as the
// page lets it, which changes nothing that it saves. This holds for a GPT with
// dropout in two micro-batches under AdamW, and for an MLP with BatchNorm,
// whose running averages are state that is not a parameter, under SGD with
// momentum.
//
// The test holds each run, and each resumed run, between two of its steps
// (hold), from a goroutine of its own. So a run must last longer than that
// goroutine can wait for a core: each takes 70 to 80 ms here. At 60 steps of the
// GPT and 20,000 of the MLP, about 10 ms each, a loaded go test ./... once saw
// the GPT end before the hold (step 11 of tasks/10-gpt2.md).
//
// Loaded, B shows A's run at its step: the same log, last point, losses and
// bits, a note that names the file before A's, a row among its runs, no time,
// and Resumable. Resumed, its speed counts only the steps since then. Each
// resumed run ends with a note that says where it was resumed, and joins the
// runs with its whole log, while the run loaded keeps the log it had.
func TestSaveLoadResume(t *testing.T) {
	gpt, mlp := smallGPT(), small()
	gpt.Accum, gpt.Steps, gpt.Every = 2, 3000, 1000
	mlp.Norm, mlp.Momentum, mlp.Steps, mlp.Every = "batch", 0.9, 100000, 25000
	for _, r := range []recipe.Recipe{gpt, mlp} {
		t.Run(r.Model, func(t *testing.T) {
			dir, ckpt := testutil.CorpusDir(t, abText), t.TempDir()
			a := NewSession(dir, ckpt)
			t.Cleanup(a.Close)
			if err := a.Build(r); err != nil {
				t.Fatal(err)
			}
			if err := a.Train(CPU); err != nil {
				t.Fatal(err)
			}
			release := hold(t, a)
			at := a.Status().Step
			a.Stop()
			release()
			stA := wait(t, a, Done)
			if at == r.Steps {
				t.Fatalf("the run did all its %d steps before the test could stop it", r.Steps)
			}
			if !stA.Resumable {
				t.Fatalf("stopped at step %d of %d: not resumable", at, r.Steps)
			}
			t.Logf("stopped at step %d of %d, points every %d", at, r.Steps, r.Every)
			if _, _, err := drawText(a, Ours, "ąb", 5, 1, nil); err != nil {
				t.Fatal(err)
			}
			if _, err := a.Score(Ours, "ąb"); err != nil {
				t.Fatal(err)
			}
			if err := a.Save("run"); err != nil {
				t.Fatal(err)
			}
			if names, err := a.Checkpoints(); err != nil || !slices.Equal(names, []string{"run"}) {
				t.Errorf("Checkpoints = %q, %v; want [run]", names, err)
			}
			upToStop := csvOf(t, a)

			b := NewSession(dir, ckpt)
			t.Cleanup(b.Close)
			if err := b.Load("run"); err != nil {
				t.Fatal(err)
			}
			stB := b.Status()
			if stB.State != Done || stB.Built != 1 || *stB.Recipe != r || stB.Command != stA.Command || stB.Step != at ||
				*stB.Last != *stA.Last || stB.Params != stA.Params || stB.Baseline != stA.Baseline ||
				stB.TrainBits != stA.TrainBits || stB.ValBits != stA.ValBits || !stB.Resumable ||
				stB.Elapsed != 0 || stB.PerSec != 0 || !math.IsNaN(stB.Left) || stB.Evaluating != 0 ||
				stB.Note != "loaded from run.ckpt: "+stA.Note {
				t.Errorf("loaded: %+v, last %+v\nwant the status of\n%+v, last %+v", stB, stB.Last, stA, stA.Last)
			}
			if want := []RunSummary{{N: 1, Recipe: r, Shape: r.Shape(), Command: stA.Command, Note: stB.Note, Steps: at,
				Val: stA.Last.Val, ValBits: stA.ValBits}}; !sameRuns(stB.Runs, want) {
				t.Errorf("loaded: runs %+v, want %+v", stB.Runs, want)
			}
			if err := consistent(stB); err != nil {
				t.Error(err)
			}
			if got := csvOf(t, b); got != upToStop {
				t.Errorf("loaded: the log\n%s\nwant the log that was saved\n%s", got, upToStop)
			}

			sessions := map[string]*Session{"the session that saved": a, "the session that loaded": b}
			for name, s := range sessions {
				if err := s.Resume(CPU); err != nil {
					t.Fatal(err)
				}
				release := hold(t, s)
				st := s.Status()
				if st.State != Training || st.Step <= at || st.Resumable || !(st.Elapsed > 0) ||
					!(math.Abs(st.PerSec*st.Elapsed-float64(st.Step-at)) < 1e-9) {
					t.Errorf("%s, resumed: %s at step %d, %v steps/s over %v s, resumable %v; want training past step %d, at the speed of the steps since",
						name, st.State, st.Step, st.PerSec, st.Elapsed, st.Resumable, at)
				}
				release()
			}
			want := resumedCSV(t, dir, r, at)
			note := fmt.Sprintf("resumed at step %d: done: %d steps", at, r.Steps)
			for name, s := range sessions {
				st := wait(t, s, Done)
				if got := csvOf(t, s); got != want {
					t.Errorf("%s logged\n%s\nwant the run never saved\n%s", name, got, want)
				}
				if st.Step != r.Steps || st.Note != note || st.Resumable {
					t.Errorf("%s: step %d, note %q, resumable %v; want %d, %q, false", name, st.Step, st.Note, st.Resumable, r.Steps, note)
				}
				if err := consistent(st); err != nil {
					t.Error(err)
				}
				if logs := logsOf(t, s); len(logs) != 2 || logs[0] != upToStop || logs[1] != want {
					t.Errorf("%s: runs with the logs\n%q\nwant the run up to its stop, then the whole run", name, logs)
				}
			}
		})
	}
}

// TestLoadOptions is step 13 of tasks/11-modern.md: a checkpoint of a GPT with
// each choice of phase 11 that a recipe holds, RMSNorm, SwiGLU, RoPE, one head
// of keys and values and the products in bf16, and with all of them and the
// weights in bf16, loads into another session with its recipe, its size and
// its command, and that session draws and scores what the session that saved it
// does, to the bit: a sample of 40 ids, five times T, and a text of more than
// 2·T characters. So Load builds the model with every option, and the
// checkpoint holds its weights in the options' layout. Each option changes
// the model, whose score is not that of the same run without options. The
// page fills its form from that recipe, and has a field for each choice but
// the precision (D16).
func TestLoadOptions(t *testing.T) {
	const text = "ąb\nąb\nąb\nąb\nąb\nąb\n"
	plain, _ := built(t, smallGPT())
	if err := plain.Train(CPU); err != nil {
		t.Fatal(err)
	}
	wait(t, plain, Done)
	without, err := plain.Score(Ours, text)
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name, flags string
		set         func(r *recipe.Recipe)
	}{
		{"rms", "-norm rms", func(r *recipe.Recipe) { r.Norm = "rms" }},
		{"swiglu", "-act swiglu", func(r *recipe.Recipe) { r.Act = "swiglu" }},
		{"rope", "-pos rope", func(r *recipe.Recipe) { r.Pos = "rope" }},
		{"kv-heads", "-kv-heads 1", func(r *recipe.Recipe) { r.KVHeads = 1 }},
		{"bf16", "-precision bf16", func(r *recipe.Recipe) { r.Precision = "bf16" }},
		{"all", "-norm rms -act swiglu -pos rope -kv-heads 1 -precision bf16-weights-sr", func(r *recipe.Recipe) {
			r.Norm, r.Act, r.Pos, r.KVHeads, r.Precision = "rms", "swiglu", "rope", 1, "bf16-weights-sr"
		}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r := smallGPT()
			tt.set(&r)
			dir, ckpt := testutil.CorpusDir(t, abText), t.TempDir()
			a := NewSession(dir, ckpt)
			t.Cleanup(a.Close)
			if err := a.Build(r); err != nil {
				t.Fatal(err)
			}
			if err := a.Train(CPU); err != nil {
				t.Fatal(err)
			}
			stA := wait(t, a, Done)
			if !strings.Contains(stA.Command+" ", " "+tt.flags+" ") {
				t.Errorf("the command %q, want it to hold %q", stA.Command, tt.flags)
			}
			sampleA, stepA, err := drawText(a, Ours, "ąb", 40, 1, nil)
			if err != nil {
				t.Fatal(err)
			}
			scoreA, err := a.Score(Ours, text)
			if err != nil {
				t.Fatal(err)
			}
			if scoreA.Mean == without.Mean {
				t.Errorf("it scores %v, as the same run without options does", scoreA.Mean)
			}
			if err := a.Save("options"); err != nil {
				t.Fatal(err)
			}

			b := NewSession(dir, ckpt)
			t.Cleanup(b.Close)
			if err := b.Load("options"); err != nil {
				t.Fatal(err)
			}
			stB := b.Status()
			if *stB.Recipe != r || stB.Params != stA.Params || stB.Command != stA.Command || stB.Step != r.Steps {
				t.Errorf("loaded: the recipe %+v of %d parameters, %q, at step %d\nwant %+v of %d, %q, at step %d",
					*stB.Recipe, stB.Params, stB.Command, stB.Step, r, stA.Params, stA.Command, r.Steps)
			}
			sampleB, stepB, err := drawText(b, Ours, "ąb", 40, 1, nil)
			if err != nil || sampleB != sampleA || stepB != stepA {
				t.Errorf("loaded, it draws %q at step %d (%v), want %q at step %d", sampleB, stepB, err, sampleA, stepA)
			}
			scoreB, err := b.Score(Ours, text)
			if err != nil || !reflect.DeepEqual(scoreB, scoreA) {
				t.Errorf("loaded, it scores %+v (%v)\nwant %+v", scoreB, err, scoreA)
			}
		})
	}
}

// TestResumeStoppedAtOnce: a run resumed and stopped before its first step,
// which trainer.Run returns with no point and no State, ends at the point it
// was resumed from, with its log as it was, and keeps that point's state: it
// is saved, and resumed again to the run never stopped. The run is started as
// Resume starts it (begin) with its Done already closed, so that it takes no
// step. Before that step, it is training at the step it was resumed from, with
// no speed yet and so no time left (NaN), as a run before its first step.
func TestResumeStoppedAtOnce(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	r := small()
	s := newSession(t, dir)
	checkpointAt(t, dir, s.ckptDir, "at10", r, 10)
	if err := s.Load("at10"); err != nil {
		t.Fatal(err)
	}
	loaded := csvOf(t, s)
	run, err := s.begin(CPU) // the owner is idle while Done
	if err != nil {
		t.Fatal(err)
	}
	if st := s.Status(); st.State != Training || st.Step != 10 || st.PerSec != 0 || !math.IsNaN(st.Left) {
		t.Errorf("resumed, before a step: %s at step %d, %v steps/s, %v s left; want training at step 10, 0 steps/s, NaN left",
			st.State, st.Step, st.PerSec, st.Left)
	} else if err := consistent(st); err != nil {
		t.Error(err)
	}
	s.Stop()
	run()
	st := s.Status()
	if st.State != Done || st.Step != 10 || !st.Resumable || len(st.Runs) != 2 ||
		!strings.HasPrefix(st.Note, "resumed at step 10: stopped at step 10 of 30;") || csvOf(t, s) != loaded {
		t.Errorf("stopped at once: %s at step %d, resumable %v, %d runs, note %q", st.State, st.Step, st.Resumable, len(st.Runs), st.Note)
	}
	if err := consistent(st); err != nil {
		t.Error(err)
	}
	if err := s.Save("again"); err != nil {
		t.Errorf("Save = %v", err)
	}
	if err := s.Resume(CPU); err != nil {
		t.Fatal(err)
	}
	wait(t, s, Done)
	if got, want := csvOf(t, s), resumedCSV(t, dir, r, 10); got != want {
		t.Errorf("resumed again, the log\n%s\nwant\n%s", got, want)
	}
}

// TestLoadDiverged: a checkpoint whose last point's val loss is not finite,
// which a run saves (it stops on a minibatch loss alone), loads Done with a
// note that says so, and its model can be neither resumed nor saved again, nor
// sampled, as a run that diverged in the session (TestDiverged).
func TestLoadDiverged(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	s := newSession(t, dir)
	x, _, _, st := stopped(t, dir, small(), 10)
	st.Log = slices.Clone(st.Log)
	st.Log[len(st.Log)-1].Val = math.NaN()
	if err := x.WriteCheckpoint(s.path("nan"), st); err != nil {
		t.Fatal(err)
	}
	if err := s.Load("nan"); err != nil {
		t.Fatal(err)
	}
	got := s.Status()
	if got.State != Done || got.Step != 10 || got.Resumable || got.Note != "loaded from nan.ckpt: diverged at step 10: the val loss is not finite" {
		t.Errorf("loaded: %s at step %d, resumable %v, note %q", got.State, got.Step, got.Resumable, got.Note)
	}
	if err := consistent(got); err != nil {
		t.Error(err)
	}
	for _, a := range []struct {
		name string
		do   func() error
	}{
		{"save", func() error { return s.Save("again") }},
		{"resume", func() error { return s.Resume(CPU) }},
		{"sample from", func() error { _, _, err := drawText(s, Ours, "ąb", 5, 1, nil); return err }},
	} {
		if err := a.do(); !errors.Is(err, ErrState) || !strings.Contains(err.Error(), a.name+" a model that diverged at step 10") {
			t.Errorf("%s = %v, want ErrState: it diverged at step 10", a.name, err)
		}
	}
}

// TestSaveErrors: Save refuses a name that checkName refuses, and one that a
// file already has, which it leaves as it was; it creates a directory of
// checkpoints that does not exist, and returns the error of one it cannot. A
// name of 64 characters is the longest it takes. Each error leaves the session
// Done, says so in the status, and saves nothing.
func TestSaveErrors(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	file := filepath.Join(t.TempDir(), "file")
	if err := os.WriteFile(file, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	s := NewSession(dir, filepath.Join(t.TempDir(), "new", "checkpoints"))
	t.Cleanup(s.Close)
	if err := s.Build(small()); err != nil {
		t.Fatal(err)
	}
	if err := s.Save("x"); !errors.Is(err, ErrState) || !strings.Contains(err.Error(), "save while ready") {
		t.Errorf("Save while ready = %v, want ErrState", err)
	}
	if err := s.Train(CPU); err != nil {
		t.Fatal(err)
	}
	wait(t, s, Done)
	longest := strings.Repeat("a", 64)
	for _, name := range []string{"s27_v2.1-b", longest, "0"} {
		if err := s.Save(name); err != nil {
			t.Errorf("Save(%q) = %v", name, err)
		}
	}
	saved, err := os.ReadFile(s.path("0"))
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct{ name, want string }{
		{"", `a checkpoint named ""`},
		{longest + "a", "want 1 to 64 letters"},
		{"../x", `named "../x"`},
		{"a/b", `named "a/b"`},
		{".hidden", `named ".hidden"`},
		{"-flag", `named "-flag"`},
		{"_x", `named "_x"`},
		{"a b", `named "a b"`},
		{"żółw", `named "żółw"`},
		{"0", "0.ckpt exists, and Save never replaces a checkpoint"},
	} {
		err := s.Save(c.name)
		if err == nil || errors.Is(err, ErrState) || !strings.Contains(err.Error(), c.want) {
			t.Errorf("Save(%q) = %v, want an error with %q", c.name, err, c.want)
		}
		if st := s.Status(); st.State != Done || err != nil && st.Err != err.Error() {
			t.Errorf("Save(%q): %s with the error %q, want done with %v", c.name, st.State, st.Err, err)
		}
	}
	if again, err := os.ReadFile(s.path("0")); err != nil || !bytes.Equal(again, saved) {
		t.Errorf("the checkpoint 0 after a Save under its name: %d bytes, %v; want the %d it had", len(again), err, len(saved))
	}
	if names, err := s.Checkpoints(); err != nil || !slices.Equal(names, []string{"0", longest, "s27_v2.1-b"}) {
		t.Errorf("Checkpoints = %q, %v; want the three saved", names, err)
	}

	under := NewSession(dir, filepath.Join(file, "checkpoints")) // a directory under a file
	t.Cleanup(under.Close)
	if err := under.Build(small()); err != nil {
		t.Fatal(err)
	}
	if err := under.Train(CPU); err != nil {
		t.Fatal(err)
	}
	wait(t, under, Done)
	if err := under.Save("x"); err == nil || errors.Is(err, ErrState) || !strings.Contains(err.Error(), "studio: save: mkdir "+file+": ") {
		t.Errorf("Save under a file = %v, want the error of making its directory", err)
	}
}

// TestLoadErrors: Load refuses a name that checkName refuses, a checkpoint that
// does not exist, a file that is not a checkpoint, and one whose corpus the
// session's data directory does not have, and each leaves the session as it
// was, with the error in its status; Load is refused while training.
func TestLoadErrors(t *testing.T) {
	dir := testutil.CorpusDir(t, abText)
	s := newSession(t, dir)
	checkpointAt(t, dir, s.ckptDir, "good", small(), 10)
	if err := os.WriteFile(s.path("bad"), []byte("not a checkpoint"), 0o644); err != nil {
		t.Fatal(err)
	}
	elsewhere := NewSession(t.TempDir(), s.ckptDir) // with no corpus, so Empty
	t.Cleanup(elsewhere.Close)
	if err := s.Build(long()); err != nil { // a run that is still training at the Load below
		t.Fatal(err)
	}
	for _, c := range []struct {
		s          *Session
		name, want string
	}{
		{s, "../good", `a checkpoint named "../good"`},
		{s, "", `a checkpoint named ""`},
		{s, "none", testutil.NoSuchFile},
		{s, "bad", `not a checkpoint: it does not start with "LLMCKPT1\n"`},
		{elsewhere, "good", "go run ./cmd/fetch"},
	} {
		before := c.s.Status()
		err := c.s.Load(c.name)
		if err == nil || errors.Is(err, ErrState) || !strings.Contains(err.Error(), c.want) {
			t.Errorf("Load(%q) = %v, want an error with %q", c.name, err, c.want)
		}
		if st := c.s.Status(); st.State != before.State || st.Built != before.Built || len(st.Runs) != 0 || err != nil && st.Err != err.Error() {
			t.Errorf("Load(%q): %s, model %d, %d runs, the error %q; want %s and model %d as before, with %v",
				c.name, st.State, st.Built, len(st.Runs), st.Err, before.State, before.Built, err)
		}
	}
	if err := s.Train(CPU); err != nil {
		t.Fatal(err)
	}
	if err := s.Load("good"); !errors.Is(err, ErrState) || !strings.Contains(err.Error(), "load while training") {
		t.Errorf("Load while training = %v, want ErrState", err)
	}
}

// TestCheckpoints: the names of the regular files name.ckpt of the directory
// whose name checkName takes, sorted as names, not as files ("a" before "a-b");
// none in a directory that does not exist; and the error of one that is a
// file, but on Windows, where it reads as one that does not exist. A file being
// written (.part), a hidden one, one whose name is not a checkpoint's, a
// directory and a link are not checkpoints.
func TestCheckpoints(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"b.ckpt", "a.ckpt", "a-b.ckpt", "x.ckpt.part", ".hidden.ckpt", "-x.ckpt", "notes.txt", "ckpt"} {
		if err := os.WriteFile(filepath.Join(dir, name), nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Mkdir(filepath.Join(dir, "d.ckpt"), 0o755); err != nil {
		t.Fatal(err)
	}
	// Windows lets a user make a link only by a right that few have, so there the
	// list may have no link to leave out.
	if err := os.Symlink(filepath.Join(dir, "a.ckpt"), filepath.Join(dir, "link.ckpt")); err != nil && runtime.GOOS != "windows" {
		t.Fatal(err)
	}
	tests := []struct {
		dir  string
		want []string
		err  string
	}{
		{dir, []string{"a", "a-b", "b"}, ""},
		{filepath.Join(dir, "none"), []string{}, ""},
		{filepath.Join(dir, "notes.txt"), nil, "not a directory"},
	}
	if runtime.GOOS == "windows" {
		tests[2].want, tests[2].err = []string{}, ""
	}
	for _, c := range tests {
		s := NewSession(t.TempDir(), c.dir)
		s.Close() // a list of files works once the session is closed
		names, err := s.Checkpoints()
		if !slices.Equal(names, c.want) || (names == nil) != (c.want == nil) || c.err == "" && err != nil ||
			c.err != "" && (err == nil || !strings.Contains(err.Error(), c.err)) {
			t.Errorf("%s: Checkpoints = %q, %v; want %q, %q", c.dir, names, err, c.want, c.err)
		}
	}
}
