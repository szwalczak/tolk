package main

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"tolk/internal/recipe"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// stoppedAt writes the checkpoint of r's run on the corpus in dir, stopped after
// its point at step stop, into path, as -save would have written it there, and
// returns path.
func stoppedAt(t *testing.T, r recipe.Recipe, dir string, stop int, path string) string {
	t.Helper()
	return stoppedOn(t, r, dir, stop, path, false)
}

// stoppedOn is stoppedAt, with the run's passes on the GPU if gpu, as -gpu
// runs them (onGPU).
func stoppedOn(t *testing.T, r recipe.Recipe, dir string, stop int, path string, gpu bool) string {
	t.Helper()
	c, err := recipe.Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	x := recipe.New(r, c)
	var m trainer.Model = x.Model
	if gpu {
		g, err := onGPU(x)
		if err != nil {
			t.Fatal(err)
		}
		defer g.Release()
		m = g
	}
	done := make(chan struct{})
	x.TC.Done = done
	x.TC.Report = func(p trainer.Point) {
		if p.Step == stop {
			close(done)
		}
	}
	x.TC.Save = func(st trainer.State) error { return x.WriteCheckpoint(path, st) }
	trainer.Run(m, c.IDs, x.Train, x.Val, x.Opt, x.TC)
	return path
}

// TestRunResume (done-when 4 of tasks/08-tinystories.md): a GPT with dropout in 2
// micro-batches, stopped after its point at step 0, 3, 6, 9 or 12 of 12 and resumed
// by -resume, writes the -csv of the run straight through, to the byte, and with
// -save its last checkpoint, to the byte. Its report is the straight run's with the
// lines up to the checkpoint's replaced by the step it resumes at, so val at S = 1
// and the sample are the same. Resumed from the last point, the run takes no step
// and writes no checkpoint. With RMSNorm, with SwiGLU, with RoPE and with one
// head of keys and values too: the checkpoint's recipe carries the option,
// and the model it builds takes the weights back (D3 of tasks/11-modern.md),
// with RoPE without a table P, and with -kv-heads 1 a narrower Proj
// (derivation 8 there).
func TestRunResume(t *testing.T) {
	dir, tmp := testutil.CorpusDir(t, abText), t.TempDir()
	for _, opt := range []struct {
		norm, act, pos string
		kv             int
	}{{"", "", "", 0}, {"rms", "", "", 0}, {"", "swiglu", "", 0}, {"", "", "rope", 0}, {"", "", "", 1}} {
		cfg := smallConfig(dir)
		cfg.recipe.Dropout, cfg.recipe.Accum, cfg.recipe.Steps, cfg.recipe.Every = 0.1, 2, 12, 3
		cfg.recipe.Norm, cfg.recipe.Act, cfg.recipe.Pos, cfg.recipe.KVHeads = opt.norm, opt.act, opt.pos, opt.kv
		file := func(name string) string {
			return filepath.Join(tmp, fmt.Sprint(opt.norm, opt.act, opt.pos, opt.kv, name))
		}
		cfg.csv, cfg.save = file("straight.csv"), file("straight.ckpt")
		straight := output(t, cfg)
		wantCSV, wantCkpt := readFile(t, cfg.csv), readFile(t, cfg.save)
		for _, stop := range []int{0, 3, 6, 9, 12} {
			resumed := config{data: dir, n: cfg.n, prompt: cfg.prompt, csv: file(fmt.Sprint(stop, ".csv")), save: file(fmt.Sprint(stop, ".ckpt")),
				resume: stoppedAt(t, cfg.recipe, dir, stop, file(fmt.Sprint("stopped-", stop, ".ckpt")))}
			got := output(t, resumed)
			if !bytes.Equal(readFile(t, resumed.csv), wantCSV) {
				t.Errorf("%+v, resumed at step %d, the log\n%s\nwant\n%s", opt, stop, readFile(t, resumed.csv), wantCSV)
			}
			if ckpt, err := os.ReadFile(resumed.save); stop < 12 && !bytes.Equal(ckpt, wantCkpt) || stop == 12 && !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("%+v, resumed at step %d, the last checkpoint differs from the straight run's, or one is written at the last step (%v)", opt, stop, err)
			}
			next := strings.Index(straight, fmt.Sprintf("\nstep %2d ", stop+3)) + 1 // the line after the checkpoint's
			if stop == 12 {
				next = strings.Index(straight, "\ntrain loss") + 1
			}
			lines := straight[strings.Index(straight, "\nstep  0 ")+1 : next]
			if want := strings.Replace(straight, lines, fmt.Sprintf("resumed at step %d\n", stop), 1); got != want {
				t.Errorf("%+v: the report of the run resumed at step %d\n%s\nwant\n%s", opt, stop, got, want)
			}
		}
	}
}

// readFile returns the bytes of the file path.
func readFile(t *testing.T, path string) []byte {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// TestParseResume: -resume takes -data and the flags of the sample, the files, the
// profiles, the checkpoints and the device, and a flag that fixes a run is an
// error that names it, the first in the order of the names. -save takes them
// all. A flag that does not parse is the flag package's error, as without
// -resume.
func TestParseResume(t *testing.T) {
	cfg, err := parse([]string{"-resume", "run.ckpt", "-save", "next.ckpt", "-data", "d", "-n", "5", "-prompt", "a", "-prompts",
		"-test", "-csv", "c", "-svg", "s", "-cpuprofile", "p", "-memprofile", "m", "-gpu"})
	if err != nil || cfg.resume != "run.ckpt" || cfg.save != "next.ckpt" || !cfg.prompts || !cfg.test || !cfg.gpu || cfg.recipe != recipe.Phase7() {
		t.Errorf("-resume with the program's own flags: %+v, %v", cfg, err)
	}
	for _, tt := range []struct {
		args []string
		want string
	}{
		{[]string{"-resume", "run.ckpt", "-steps", "8000"}, "-steps with -resume: the checkpoint's recipe fixes the run, and another -steps would make it another run"},
		{[]string{"-seed", "2", "-resume", "run.ckpt", "-dropout", "0.1"}, "-dropout with -resume"},
		{[]string{"-resume", "run.ckpt", "-corpus", "shakespeare"}, "-corpus with -resume"},
	} {
		if _, err := parse(tt.args); err == nil || !strings.HasPrefix(err.Error(), tt.want) {
			t.Errorf("parse(%q) = %v, want an error starting %q", tt.args, err, tt.want)
		}
	}
	if cfg, err := parse([]string{"-save", "run.ckpt", "-steps", "8"}); err != nil || cfg.save != "run.ckpt" || cfg.recipe.Steps != 8 {
		t.Errorf("-save with -steps: %+v, %v", cfg, err)
	}
	if _, err := parse([]string{"-resume", "run.ckpt", "-steps", "eight"}); err == nil || !strings.Contains(err.Error(), `invalid value "eight" for flag -steps`) {
		t.Errorf("a flag that does not parse: %v, want the flag package's error", err)
	}
}

// TestRunCheckpointErrors: a checkpoint that cannot be written ends the run after
// the point that wrote it, step 0, with that error, and without val at S = 1, a
// sample or the log's file. A checkpoint that Resume refuses, or one of an MLP, is
// an error before anything is printed.
func TestRunCheckpointErrors(t *testing.T) {
	dir, tmp := testutil.CorpusDir(t, abText), t.TempDir()
	cfg := smallConfig(dir)
	cfg.save, cfg.csv = filepath.Join(tmp, "missing", "run.ckpt"), filepath.Join(tmp, "loss.csv")
	var b strings.Builder
	err := run(&b, cfg)
	if err == nil || !strings.HasPrefix(err.Error(), "checkpoint: ") || !strings.Contains(err.Error(), "run.ckpt.part") {
		t.Errorf("-save into a missing directory: %v", err)
	}
	if out := b.String(); !strings.Contains(out, "\nstep 0 ") || strings.Contains(out, "\nstep 3 ") || strings.Contains(out, "(S = 1)") || strings.Contains(out, "\nsample of") {
		t.Errorf("a run whose checkpoint fails at step 0 reports\n%s", out)
	}
	if _, err := os.Stat(cfg.csv); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("a run whose checkpoint failed wrote its log: %v", err)
	}

	m := recipe.Phase4()
	m.Context, m.Emb, m.Hidden, m.Batch, m.Steps, m.Every = 2, 2, 4, 8, 4, 2
	notOne := filepath.Join(tmp, "loss.ckpt")
	if err := os.WriteFile(notOne, []byte("step,batch\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct{ path, want string }{
		{filepath.Join(tmp, "missing.ckpt"), "missing.ckpt: " + testutil.NoSuchFile},
		{stoppedAt(t, m, dir, 2, filepath.Join(tmp, "mlp.ckpt")), "mlp.ckpt: the checkpoint is of an mlp, and cmd/train trains a GPT"},
		{notOne, "loss.ckpt: not a checkpoint"},
	} {
		b.Reset()
		if err := run(&b, config{data: dir, resume: tt.path}); err == nil || !strings.Contains(err.Error(), tt.want) || b.Len() != 0 {
			t.Errorf("-resume %s: %v, and printed %q; want an error containing %q, and nothing printed", tt.path, err, b.String(), tt.want)
		}
	}
	if err := run(io.Discard, config{data: tmp, resume: stoppedAt(t, cfg.recipe, dir, 3, filepath.Join(tmp, "gpt.ckpt"))}); err == nil ||
		!strings.Contains(err.Error(), "(run go run ./cmd/fetch)") {
		t.Errorf("-resume without the corpus: %v", err)
	}
}
