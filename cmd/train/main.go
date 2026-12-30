// Command train trains a GPT (tasks/07-gpt.md) on a corpus and reports how well
// it predicts held-out text, in bits per byte, the one loss that compares models
// over different tokenizers.
//
// Usage:
//
//	go run ./cmd/train [flags]
//
// The corpus (-corpus shakespeare or pan-tadeusz) is read from -data. At -vocab V
// it is the tokens that cmd/tokenize wrote into -data/tokens, each of phase 4's
// chunks encoded on its own, and a missing file is an error that names the command
// which writes it. At -vocab 0 it is the characters, of which -cut keeps the first
// ones if -cut > 0. Either way the split is phase 4's chunks, 80/10/10, on the same
// bytes, and the first 16 positions are nobody's target. With -train-frac f < 1 the
// model trains on a random ⌊f·K⌋ of the K train chunks, whole.
//
// The model reads windows of -context ids, each as an embedding of -emb numbers,
// through -layers blocks of -heads heads each, -heads dividing -emb, to the logits of
// the next id; -untied gives the head a table of its own, and otherwise it is the
// embedding's (D5). -norm rms puts an RMSNorm in the place of each of GPT-2's
// LayerNorms (D4 of tasks/11-modern.md), -act swiglu SwiGLU's gated MLP in the
// place of each of its GELU MLPs (D5 there), and -pos rope rotary positions,
// which turn every head's queries and keys, in the place of its learned table
// (D6 there); -kv-heads G gives each block's attention G heads of keys and
// values, which its -heads/G heads of queries in a group share, a divisor of
// -heads below it (derivation 8 there). Their defaults, "" and 0, are GPT-2's
// layout. In training a share -dropout of the entries of the stream is
// dropped after the embeddings and at the end of each branch (D11). It decides the
// result: D12 has 0.1 on Shakespeare's tokens and 0.2 on Pan Tadeusz's, and on
// characters 0 and 0.1. The model is initialized with -seed by D6, which also seeds
// the masks, and trains for -steps steps on -batch windows inside the train chunks,
// drawn with the seed -seed + 1 (D7), in -accum micro-batches of -batch/-accum
// windows, whose gradients add up to the batch's: a batch larger than memory
// holds (D11 of tasks/08-tinystories.md).
// The optimizer -opt and the schedule -sched are cmd/mlp's: a flag that the choice
// does not read must be 0, so -opt sgd takes -wd 0 -beta2 0, and -sched drop takes
// -warmup 0 with its -drop. With no flag this is the last row of D12. The flags that
// fix a run are a recipe of internal/recipe, as cmd/mlp's are. -precision trains in
// bf16, with -opt adamw (D12 of tasks/11-modern.md): bf16 rounds the operands of
// every product of the passes, which then sum in float32, and bf16-weights and
// bf16-weights-sr store every parameter in bf16, rounded after each step to nearest
// or stochastically. Its default, "", is float32.
//
// The corpora of stories, -corpus tinystories and polishstories, are read as tokens
// only, from the files of cmd/tokenize -corpus tinystories, and split by stories (D4
// of tasks/08-tinystories.md). Their val is too long to score at every line, so they
// take -eval k > 0: each line then scores samples of whole stories, or on the other
// corpora of whole chunks, of at least k positions, val's drawn with the seed
// -seed + 3 and train's with -seed + 4 (D13 there). A sample is a story's start:
// <|endoftext|>, which every story follows in training, and then -prompt (D15).
// -prompts then continues the corpus's evaluation prompts, on tinystories the 44
// of the TinyStories paper and on polishstories the openings of 20 val stories,
// their first 25 words, each after <|endoftext|> with at most 400 tokens of a
// generator of the seed 1 of its own, cut at the first <|endoftext|> that the
// model writes; and says how many of them ended, and how many of their words no
// train story contains (D15). A corpus without such prompts is an error.
//
// The program prints the size of the vocabulary, the split, the baseline, the model
// and its parameters, and every -every steps a line with the mean minibatch loss since
// the last line, which is the thinned network's, so above train where -dropout is not
// 0, the loss on a stretch of train as long as val, and the val loss, at a stride of
// T/2 (D8), the norms and the clipping with -clip, the time since training began, and
// the tokens (or characters) per second of the steps so far, without the time of the
// lines' evaluations (D16 of tasks/08-tinystories.md); the time stays out of -csv. At
// the end it prints the train and val loss of the last point, and at -eval 0 val again
// at a stride of 1, which reads every position from T ids and costs T passes over val,
// or at -eval > 0 all of val at T/2, which on TinyStories takes minutes where a stride
// of 1 would take days. -test then reads the test split, once, for a model chosen on
// val (D10 of tasks/09-inference.md): the loss of all of test at the stride of that
// last line of val, with its perplexity per id and per byte (D9); the counted bigram
// of the baseline on test; and test − val of both, each with its standard error by
// chunks or stories and that of test alone (derivation 10), for which val is scored
// once more. Then come -n ids sampled with the seed -seed + 2 after -prompt, in which
// \n stands for a newline (D14); a model that diverged gets neither val, test nor a
// sample. -csv writes the log, as cmd/mlp's, and -svg draws its losses. -cpuprofile
// writes a CPU profile of the run, from the model's initialization to the end, and
// -memprofile, at the end, a profile of the allocations since the program started, a
// sample of about one per 512 KB; both are runtime/pprof's, for go tool pprof (D1 of
// tasks/08-tinystories.md).
// The val at a stride of 1 takes about 3 minutes, most of a short run, so a profile of
// training wants a run of thousands of steps. pprof's -focus on a caller cannot leave
// it out, since the goroutines of a parallel product do not have their caller on
// their stacks. On macOS a profile on more than one core books a third to a half of
// its samples to the runtime's waits, most of them work done elsewhere (step 1 of
// tasks/08-tinystories.md), so where the time goes is read at GOMAXPROCS=1, and what
// the cores give from the wall times.
//
// -save writes the run's checkpoint into a file at every line of the log, step 0
// and the last included, but at a stop (D12 of tasks/08-tinystories.md): the
// recipe, the log so far, the weights, the optimizer's moments and the generators
// of the batches and the masks. It writes the file's .part and renames it once
// written, so a run killed while writing keeps the checkpoint before; a checkpoint
// that cannot be written ends the run with that error, without val at the end or
// a sample. -resume continues the run of a checkpoint, on its recipe, as if it
// had never stopped: its -csv is the run's straight through, to the byte, and
// its report has the lines after the checkpoint's. It takes -data and the flags of
// the sample, the files and the profiles, and none that fixes a run, which would
// make it another run: a new -steps would move the cosine. Without -save it
// writes no checkpoint of its own.
//
// -gpu runs the passes of training and of evaluation on the GPU, over the
// model's own memory (step 8 of tasks/10b-gpu.md): every step's gradient, the
// losses of the log, and the last lines of val and of -test. The optimizer,
// the clipping, the samples, the prompts' continuations and the checkpoints
// stay on the CPU, on the same numbers, so a checkpoint resumes on either
// device whichever wrote it, and -gpu, like -data, does not fix a run. The
// GPU runs without dropout (D7 there), so it takes -dropout 0, which phase
// 7's defaults are not. Its losses lie within the noise floor of the CPU's
// (derivation 6 there), not on their bits, and two runs on the GPU give the
// same bits. It runs -norm rms, -act swiglu and -pos rope too (step 7 of
// tasks/11-modern.md), -precision (step 10 there) and -kv-heads (step 11
// there). The report says where the passes ran.
//
// A fine-tune (tasks/12-finetune.md) trains on the chat corpus, -corpus oasst,
// OASST1's conversations in GPT-2's tokens with the chat tokens, which
// cmd/tokenize -corpus oasst -gpt2 writes. -base gpt2 starts it from GPT-2,
// read from -data and grown by the three chat tokens at the mean of its table
// (D5), and fills -context, -emb, -layers, -heads and -vocab from GPT-2's
// config; a flag of them that is set must say GPT-2's own. Each conversation
// is a window of its own, cut to its whole exchanges in -context + 1 ids, and
// the conversations, sorted by length, are cut into batches of at most
// -budget padded ids (D7); a step is one batch, so the corpus takes -batch 1,
// -accum 1 and -eval 0, and every epoch takes each train batch once, in an
// order drawn from -seed + 1 (D8). The loss is the mean over the replies' ids
// and their <|end|>, or with -prompt-loss over every id but the pads; the
// log's columns score the replies either way (D6), in bits per byte of their
// text. -epochs E sets -steps to E epochs of train's batches. A fine-tune's
// checkpoint holds the grown model, so -resume needs no file of GPT-2's.
// -test is refused: a chat corpus's test is read once, by the final model's
// evaluation (D12). -lora r trains a LoRA of rank r beside each block's Proj
// and Out, and the chat tokens' three rows of C, at s = 8/r, and keeps every
// other weight of GPT-2 at its bits (D14 and derivation 7); it takes -wd 0,
// and cmd/sample merges it into the matrices. For example:
//
//	go run ./cmd/tokenize -corpus shakespeare -vocab 1024 -out data/tokens
//	go run ./cmd/train -csv loss.csv -svg loss.svg
//	go run ./cmd/train -corpus pan-tadeusz -dropout 0.2
//	go run ./cmd/train -vocab 0 -dropout 0.1 -corpus pan-tadeusz
//	go run ./cmd/train -untied -prompt 'ROMEO:\n' -n 200
//	go run ./cmd/train -vocab 0 -emb 64 -dropout 0 -warmup 300 -steps 3000 -norm rms   # the sweep model with RMSNorm
//	go run ./cmd/train -vocab 0 -emb 64 -dropout 0 -warmup 300 -steps 3000 -act swiglu  # and with SwiGLU
//	go run ./cmd/train -vocab 0 -emb 64 -dropout 0 -warmup 300 -steps 3000 -pos rope    # and with RoPE
//	go run ./cmd/train -vocab 0 -emb 64 -dropout 0 -warmup 300 -steps 3000 -kv-heads 1 # and with one head of keys and values
//	go run ./cmd/train -corpus tinystories -vocab 4096 -context 256 -dropout 0 -batch 32 -accum 4 -eval 262144 -prompt 'Once upon a time'
//	go run ./cmd/train -accum 2 -eval 20000
//	go run ./cmd/train -save run.ckpt && go run ./cmd/train -resume run.ckpt -save run.ckpt -csv loss.csv
//	go run ./cmd/train -resume s.ckpt -prompts -n 0   # the continuations of a run that saved its last point in s.ckpt
//	go run ./cmd/train -resume s.ckpt -test -n 0      # its test split
//	go run ./cmd/train -dropout 0 -gpu                # phase 7's run without dropout, on the GPU
//	go run ./cmd/train -base gpt2 -corpus oasst -dropout 0 -batch 1 -budget 4096 -lr 3e-5 -beta2 0.95 -wd 0 \
//	  -warmup 28 -epochs 3 -every 31 -clip 1 -gpu -save ft.ckpt -n 0   # GPT-2 fine-tuned on OASST1's conversations
//	go run ./cmd/train -base gpt2 -corpus oasst -dropout 0 -batch 1 -budget 4096 -lr 1e-3 -beta2 0.95 -wd 0 \
//	  -warmup 28 -epochs 3 -every 31 -clip 1 -lora 8 -gpu -save lora.ckpt -n 0   # the same by LoRA of rank 8
//	GOMAXPROCS=1 go run ./cmd/train -cpuprofile cpu.prof -memprofile mem.prof && go tool pprof -top cpu.prof
package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"runtime"
	"runtime/debug"
	"runtime/pprof"
	"strings"
	"time"

	"tolk/internal/cli"
	"tolk/internal/gpt"
	"tolk/internal/gpt2"
	"tolk/internal/gpu"
	"tolk/internal/recipe"
	"tolk/internal/tokenizer"
	"tolk/internal/trainer"
)

// config holds the flag values, and the clock of the progress lines.
type config struct {
	data                   string
	recipe                 recipe.Recipe
	n                      int              // the length of the sample
	prompt                 string           // the text the sample continues, with \n for a newline
	prompts                bool             // continue the corpus's evaluation prompts after the sample
	test                   bool             // read the test split once, at the end
	csv, svg               string           // files for the log and its chart; "" for none
	cpuprofile, memprofile string           // files for the profiles of the run; "" for none
	save, resume           string           // the checkpoint to write at every point, and the one to resume; "" for none
	gpu                    bool             // run the passes of training and evaluation on the GPU
	epochs                 int              // on a chat corpus, the epochs that set the recipe's steps; 0: its steps as given
	set                    map[string]bool  // the flags that the command line set (parse); nil: none
	clock                  func() time.Time // times the progress lines; nil: no time, so that a test's output repeats
}

// own are the flags that do not fix a run, cmd/train's own: every other flag is a
// field of the recipe, which -resume takes from its checkpoint, or -epochs,
// which sets one.
var own = map[string]bool{"data": true, "n": true, "prompt": true, "prompts": true, "test": true, "csv": true, "svg": true,
	"cpuprofile": true, "memprofile": true, "save": true, "resume": true, "gpu": true}

func main() {
	cfg, err := parse(os.Args[1:])
	if errors.Is(err, flag.ErrHelp) {
		os.Exit(0)
	}
	if err != nil {
		os.Exit(2) // parse has printed the error and the usage
	}
	cfg.clock = time.Now
	if err := run(os.Stdout, cfg); err != nil {
		fmt.Fprintln(os.Stderr, "train:", err)
		os.Exit(2)
	}
}

// parse returns the config of the command-line flags args, with the flags set
// in cfg.set. An error is the flag package's, which it has printed to stderr
// with the usage; or one it has printed alone: with -resume a flag that fixes a
// run, and -steps with -epochs, which sets it. -h gives flag.ErrHelp. Arguments
// after the flags are ignored.
func parse(args []string) (config, error) {
	var cfg config
	fs := newFlags(&cfg)
	if err := fs.Parse(args); err != nil {
		return cfg, err
	}
	var fixed []string // the flags set that fix a run, in the order of their names
	cfg.set = map[string]bool{}
	fs.Visit(func(f *flag.Flag) {
		cfg.set[f.Name] = true
		if !own[f.Name] {
			fixed = append(fixed, f.Name)
		}
	})
	var err error
	switch {
	case cfg.resume != "" && len(fixed) > 0:
		err = fmt.Errorf("-%s with -resume: the checkpoint's recipe fixes the run, and another -%s would make it another run (D12 of tasks/08-tinystories.md)",
			fixed[0], fixed[0])
	case cfg.set["epochs"] && cfg.set["steps"]:
		err = errors.New("-steps with -epochs: -epochs sets the steps to that many epochs of the train batches")
	}
	if err != nil {
		fmt.Fprintln(fs.Output(), err)
	}
	return cfg, err
}

// newFlags returns cmd/train's flags, which parse into cfg, with Phase7's recipe
// and cmd/train's own settings as their defaults. An error of Parse is returned,
// not fatal.
func newFlags(cfg *config) *flag.FlagSet {
	cfg.recipe = recipe.Phase7()
	r := &cfg.recipe
	fs := flag.NewFlagSet(os.Args[0], flag.ContinueOnError) // as flag.CommandLine, for the usage
	fs.StringVar(&cfg.data, "data", "data", "directory with the corpora, and the tokens of cmd/tokenize in its tokens/")
	fs.StringVar(&r.Corpus, "corpus", r.Corpus, "corpus: shakespeare or pan-tadeusz, the stories of tinystories or polishstories, or the conversations of oasst")
	fs.StringVar(&r.Base, "base", r.Base, `the model a fine-tune starts from: "" for a GPT of its own init, or gpt2, GPT-2 from -data grown by the chat tokens, whose shape fills -context, -emb, -layers, -heads and -vocab`)
	fs.IntVar(&r.Cut, "cut", r.Cut, "keep only the first cut characters of the corpus, with -vocab 0; 0: all")
	fs.Float64Var(&r.TrainFrac, "train-frac", r.TrainFrac, "train on this share of the train chunks, in (0, 1], drawn at random and whole")
	fs.IntVar(&r.Vocab, "vocab", r.Vocab, "V of the BPE tokenizer that cmd/tokenize wrote; 0: characters")
	fs.IntVar(&r.Context, "context", r.Context, "ids per window T")
	fs.IntVar(&r.Emb, "emb", r.Emb, "numbers per embedding d")
	fs.IntVar(&r.Layers, "layers", r.Layers, "blocks L")
	fs.IntVar(&r.Heads, "heads", r.Heads, "heads h of attention, a divisor of d")
	fs.BoolVar(&r.Untied, "untied", r.Untied, "give the head a table of its own, not the embedding's")
	fs.Float64Var(&r.Dropout, "dropout", r.Dropout, "the share p of the stream's entries dropped in training, in [0, 1)")
	fs.StringVar(&r.Norm, "norm", r.Norm, `normalization of every norm of the model: "" for GPT-2's LayerNorm, or rms for RMSNorm`)
	fs.StringVar(&r.Act, "act", r.Act, `activation of every block's MLP: "" for GPT-2's GELU on 4d units, or swiglu for SwiGLU on about 8d/3`)
	fs.StringVar(&r.Pos, "pos", r.Pos, `positions: "" for GPT-2's learned table, or rope for rotary positions in every head's queries and keys`)
	fs.IntVar(&r.KVHeads, "kv-heads", r.KVHeads, "heads G of keys and values, which the heads of queries share in groups: 0 for one for each head, GPT-2's, or a divisor of -heads below it")
	fs.StringVar(&r.Precision, "precision", r.Precision, `numbers of training, with -opt adamw: "" for float32, bf16 for every product's operands rounded to bf16, bf16-weights for every parameter stored in bf16, rounded to nearest after each step, or bf16-weights-sr, rounded stochastically`)
	fs.StringVar(&r.Opt, "opt", r.Opt, "optimizer: sgd, adam or adamw")
	fs.Float64Var(&r.LR, "lr", r.LR, "learning rate η, the peak of the schedule")
	fs.Float64Var(&r.Momentum, "momentum", r.Momentum, "momentum μ of sgd, in [0, 1)")
	fs.Float64Var(&r.Beta2, "beta2", r.Beta2, "β₂ of adam and adamw, in [0, 1)")
	fs.Float64Var(&r.L2, "l2", r.L2, "L2 regularization λ of sgd and adam, on the weights and embeddings")
	fs.Float64Var(&r.WD, "wd", r.WD, "decoupled weight decay λ of adamw, on the weights and embeddings")
	fs.StringVar(&r.Sched, "sched", r.Sched, "learning-rate schedule: drop (to η/10 after -drop of the steps) or cosine (after -warmup steps, to η/10 at the end)")
	fs.Float64Var(&r.Drop, "drop", r.Drop, "the share of the steps before the rate drops to η/10, in (0, 1] (-sched drop)")
	fs.IntVar(&r.Warmup, "warmup", r.Warmup, "steps of linear warmup to η before the cosine decay (-sched cosine)")
	fs.Float64Var(&r.Clip, "clip", r.Clip, "clip the gradient of every step at this global norm; 0: never")
	fs.IntVar(&r.Batch, "batch", r.Batch, "windows per minibatch B")
	fs.IntVar(&r.Accum, "accum", r.Accum, "micro-batches of B/accum windows per step, whose gradients add up to the batch's; a divisor of B")
	fs.IntVar(&r.Budget, "budget", r.Budget, "on a chat corpus, the padded ids of a step, B·t of each batch of conversations, at least -context")
	fs.BoolVar(&r.PromptLoss, "prompt-loss", r.PromptLoss, "on a chat corpus, train on every id but the pads, not only on the replies; the log scores the replies either way")
	fs.IntVar(&r.LoRA, "lora", r.LoRA, "with -base, train a LoRA of this rank beside each block's attention matrices, and the chat tokens' rows of C, keeping the rest of the base; 0: train every weight")
	fs.IntVar(&r.Steps, "steps", r.Steps, "number of training steps")
	fs.IntVar(&cfg.epochs, "epochs", 0, "on a chat corpus, set -steps to this many epochs of its train batches; 0: -steps as given")
	fs.IntVar(&r.Every, "every", r.Every, "steps between two lines of the log")
	fs.IntVar(&r.Eval, "eval", r.Eval, "score each line's train and val on samples of whole stories or chunks of at least this many positions; 0: all of val")
	fs.Uint64Var(&r.Seed, "seed", r.Seed, "random seed of the initialization and the masks; seed + 1 draws the batches, or on a chat corpus the order of its epochs, seed + 2 the sample, seed + 3 and seed + 4 the samples of -eval")
	fs.IntVar(&cfg.n, "n", 500, "number of ids to sample")
	fs.StringVar(&cfg.prompt, "prompt", "\n", `the text that the sample continues; \n stands for a newline`)
	fs.BoolVar(&cfg.prompts, "prompts", false, "after the sample, continue the corpus's evaluation prompts: the 44 of the TinyStories paper on tinystories, the openings of 20 val stories on polishstories")
	fs.BoolVar(&cfg.test, "test", false, "also read the test split, once, for a model chosen on val: its loss and perplexity, the bigram's, and test - val")
	fs.StringVar(&cfg.csv, "csv", "", "write the training log to this CSV file")
	fs.StringVar(&cfg.svg, "svg", "", "draw the training log as an SVG chart into this file")
	fs.StringVar(&cfg.cpuprofile, "cpuprofile", "", "write a CPU profile of the run to this file, for go tool pprof")
	fs.StringVar(&cfg.memprofile, "memprofile", "", "write a profile of the run's allocations to this file at the end, for go tool pprof")
	fs.StringVar(&cfg.save, "save", "", "write the run's checkpoint to this file at every line of the log")
	fs.StringVar(&cfg.resume, "resume", "", "continue the run of this checkpoint, on its recipe; with no flag that fixes a run")
	fs.BoolVar(&cfg.gpu, "gpu", false, "run the passes of training and evaluation on the GPU, at -dropout 0, with any of -norm rms, -act swiglu, -pos rope, -kv-heads and -precision; the optimizer and the samples stay on the CPU")
	return fs
}

// run trains the GPT of cfg's recipe on its corpus, or with -resume continues the
// run of a checkpoint, with -gpu on the GPU (onGPU), and writes the report to w,
// the progress lines as training goes, timed by cfg.clock if it is not nil, val
// at a stride of 1 at -eval 0, with -test the lines of test (recipe.PrintTest)
// at the stride of the last line of val, a sample at the end, and with -prompts
// the continuations of the evaluation prompts (recipe.PrintPrompts); with -save
// it writes the run's checkpoint at every point, with -csv and -svg the log and
// its chart, and with -cpuprofile and -memprofile the profiles. It returns an
// error for a recipe that fails Check, a negative -n, a checkpoint that
// recipe.Resume refuses or that is not of a GPT, a corpus that cannot be loaded
// (recipe.Load), -prompts on a corpus whose evaluation prompts recipe.Prompts
// cannot give, a prompt that the vocabulary cannot encode, a CPU profile that
// cannot start, -gpu where there is no GPU, at a dropout above 0, or for a
// run whose passes the GPU's memory cannot hold (onGPU), a
// base that cannot be loaded (startBase) or that FromBase refuses, -epochs
// below 0 or on a corpus that is not a chat corpus, -test on a chat corpus, a
// checkpoint that cannot be written, which ends the run there, or the first
// failed write. All but the last two come before anything is printed.
//
// A fresh fine-tune with -base loads the base first and fills the recipe's
// shape from it (startBase); FromBase grows it into the run's model, before
// the passes move to the GPU. The base and the CPU's first copy of the
// weights, which the GPU's buffers replace, are then returned to the system
// (debug.FreeOSMemory): about 1 GB each at GPT-2's size (step 1 of
// tasks/12-finetune.md).
func run(w io.Writer, cfg config) (err error) {
	if cfg.n < 0 {
		return fmt.Errorf("n = %d, want ≥ 0", cfg.n)
	}
	if cfg.epochs < 0 {
		return fmt.Errorf("epochs = %d, want ≥ 0 (0: -steps as given)", cfg.epochs)
	}
	r, x, c := cfg.recipe, (*recipe.Run)(nil), (*recipe.Corpus)(nil)
	var base *gpt.Model // a fresh fine-tune's base, as loaded
	var baseTok *tokenizer.BPE
	if cfg.resume != "" {
		if x, c, err = recipe.Resume(cfg.resume, cfg.data); err != nil {
			return err
		}
		if r = x.Recipe; r.Model != recipe.GPT {
			return fmt.Errorf("%s: the checkpoint is of an %s, and cmd/train trains a GPT", cfg.resume, r.Model)
		}
	} else {
		if r.Base == recipe.BaseGPT2 { // the base fixes the shape: the recipe is checked once startBase has filled it
			if r, base, baseTok, err = startBase(cfg.data, r, cfg.set); err != nil {
				return err
			}
		} else if err := r.Check(); err != nil {
			return err
		}
		if c, err = recipe.Load(cfg.data, r); err != nil {
			return err
		}
		if cfg.epochs > 0 {
			if c.Chat == nil {
				return fmt.Errorf("-epochs on %s: epochs count the batches of a chat corpus", r.Corpus)
			}
			r.Steps = cfg.epochs * c.Chat.TrainBatches
			if err := r.Check(); err != nil {
				return fmt.Errorf("-epochs %d, %d steps: %w", cfg.epochs, r.Steps, err)
			}
		}
	}
	if cfg.test && c.Chat != nil {
		return fmt.Errorf("-test on %s: a chat corpus's test is read once, by the final model's evaluation (D12 of tasks/12-finetune.md)", r.Corpus)
	}
	prompt := strings.ReplaceAll(cfg.prompt, `\n`, "\n")
	start, err := c.Prompt(prompt, r.Pad())
	if err != nil {
		return err
	}
	var prompts []string // the evaluation prompts, read before training so that a missing file costs no run
	if cfg.prompts {
		if prompts, err = recipe.Prompts(cfg.data, c); err != nil {
			return fmt.Errorf("-prompts: %w", err)
		}
	}
	stop, err := startCPUProfile(cfg.cpuprofile)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, stop()) }()
	if x == nil {
		x = recipe.New(r, c)
		if base != nil {
			if err := x.FromBase(c, base, baseTok); err != nil {
				return fmt.Errorf("-base %s: %w", r.Base, err)
			}
		}
	}
	if cfg.gpu {
		g, err := onGPU(x)
		if err != nil {
			return fmt.Errorf("-gpu: %w", err)
		}
		defer g.Release()
	}
	if base != nil || cfg.gpu {
		base = nil
		debug.FreeOSMemory()
	}
	x.Clock = cfg.clock
	var saved error // of the last checkpoint written, which stops the run if it is not nil
	if cfg.save != "" {
		x.TC.Save = func(st trainer.State) error {
			saved = x.WriteCheckpoint(cfg.save, st)
			return saved
		}
	}
	out := cli.NewPrinter(w)
	log := x.TrainAndReport(out, c)
	if saved != nil {
		return errors.Join(fmt.Errorf("checkpoint: %w", saved), out.Err())
	}
	last, g := log[len(log)-1], x.Scorer()
	if !last.Diverged() && r.Eval == 0 && c.Chat == nil { // a chat corpus's log scores all of val already
		val := c.Split.Val.List()
		c.PrintPart(out, recipe.Part{Name: "val", Nats: g.LossAt(c.IDs, val, 1), Pos: val, Note: " (S = 1)"})
	}
	if !last.Diverged() && cfg.test {
		s := 1 // the stride of the last line of val
		if r.Eval > 0 {
			s = x.Model.(*gpt.Model).Config.LogStride()
		}
		c.PrintTest(out, func(pos []int) []float64 { return g.LossesAt(c.IDs, pos, s) }, fmt.Sprintf(" (S = %d)", s))
	}
	if err := x.PrintSample(out, c, last, start, prompt, cfg.n); err != nil {
		return err
	}
	if cfg.prompts {
		if err := x.PrintPrompts(out, c, last, prompts, recipe.ContinueIDs); err != nil {
			return err
		}
	}
	if err := out.Err(); err != nil {
		return err
	}
	if err := x.WriteFiles(cfg.csv, cfg.svg, c, log); err != nil {
		return err
	}
	return writeMemProfile(cfg.memprofile)
}

// startBase loads the base of r, a fresh fine-tune's (D10 of
// tasks/12-finetune.md), from dir, and returns r with the shape of the base
// grown by the chat tokens, with the base and its tokenizer: GPT-2's T, d, L and
// h, and the V of its tokenizer with the chat tokens (tokenizer.GPT2Chat). A
// flag of the shape that set holds, as Args writes them, must say the base's
// own. Its errors are gpt2.Load's, which name the command that fetches a
// missing file; a flag of the shape set to another value; and Check's of the
// recipe so filled, such as a budget below its T. run checks a fine-tune's
// recipe here alone, since its other shape is Phase7's defaults, which a
// budget or a rank of LoRA need not fit.
func startBase(dir string, r recipe.Recipe, set map[string]bool) (recipe.Recipe, *gpt.Model, *tokenizer.BPE, error) {
	m, tok, err := gpt2.Load(dir) // run calls it for BaseGPT2 alone
	if err != nil {
		return r, nil, nil, fmt.Errorf("-base %s: %w", r.Base, err)
	}
	c := m.Config
	for _, f := range []struct {
		name      string
		field     *int
		base      int
		baseField string
	}{
		{"context", &r.Context, c.T, "T"}, {"emb", &r.Emb, c.D, "d"}, {"layers", &r.Layers, c.L, "L"}, {"heads", &r.Heads, c.Heads, "h"},
		{"vocab", &r.Vocab, tokenizer.GPT2Chat(tok).Size(), "V with the chat tokens"},
	} {
		if set[f.name] && *f.field != f.base {
			return r, nil, nil, fmt.Errorf("-%s %d with -base %s, whose %s is %d: the base fixes the shape (D10 of tasks/12-finetune.md)",
				f.name, *f.field, r.Base, f.baseField, f.base)
		}
		*f.field = f.base
	}
	if err := r.Check(); err != nil {
		return r, nil, nil, fmt.Errorf("-base %s, at context = %d: %w", r.Base, r.Context, err)
	}
	return r, m, tok, nil
}

// onGPU moves the GPT of x onto the GPU (D8 of tasks/10b-gpu.md):
// gpu.NewModel over the gpt.Model's own memory, which becomes x.Passes and
// runs the passes of training and of evaluation from then on, as x's report
// and run's last lines read them. Everything else keeps the gpt.Model, which
// computes on the same numbers: the optimizer, the samples, the prompts'
// continuations and the checkpoints. The device makes room for the run's
// largest passes before its first step (Reserve of recipe.Run.LargestPass,
// D9 of tasks/12b-cuda.md), so that a run the device cannot hold is refused
// now, not in the middle. It returns the GPU's model, which the caller
// releases at the end. Its error is gpu.New's, gpu.ErrNoDevice where there
// is no GPU (D3), NewModel's, for a dropout above 0 (D7) or mirrors past the
// device's memory, or Reserve's, which names what the passes need and what
// the device has; after an error nothing is held. NewModel takes RMSNorm,
// SwiGLU and RoPE (step 7 of tasks/11-modern.md).
func onGPU(x *recipe.Run) (*gpu.Model, error) {
	ctx, err := gpu.New()
	if err != nil {
		return nil, err
	}
	g, err := gpu.NewModel(ctx, x.Model.(*gpt.Model))
	if err != nil {
		return nil, err
	}
	if err := g.Reserve(x.LargestPass()); err != nil {
		g.Release()
		return nil, err
	}
	x.Passes = g
	return g, nil
}

// startCPUProfile starts runtime/pprof's CPU profile into the file path, and
// returns stop, which stops it and closes the file, with the error of closing:
// the profile is flushed when it stops. An error is that of creating the file,
// or of a profile that is already running, and then no file is left open. With
// path "" it starts nothing, and stop does nothing.
func startCPUProfile(path string) (stop func() error, err error) {
	if path == "" {
		return func() error { return nil }, nil
	}
	f, err := os.Create(path)
	if err != nil {
		return nil, err
	}
	if err := pprof.StartCPUProfile(f); err != nil {
		return nil, errors.Join(err, f.Close())
	}
	return func() error {
		pprof.StopCPUProfile()
		return f.Close()
	}, nil
}

// writeMemProfile writes runtime/pprof's profile of the allocations since the
// program started into the file path: a sample of about one per 512 KB
// (runtime.MemProfileRate), which go tool pprof scales back up. It collects
// first, which brings the profile up to date, as go test -memprofile does.
// With path "" it writes nothing.
func writeMemProfile(path string) error {
	if path == "" {
		return nil
	}
	runtime.GC()
	return cli.WriteFile(path, func(w io.Writer) error { return pprof.Lookup("allocs").WriteTo(w, 0) })
}
