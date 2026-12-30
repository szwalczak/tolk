// Package recipe is what fixes a training run of a language model, the MLP of
// internal/mlp or the GPT of internal/gpt: the corpus and its split, the
// model's shape, the optimizer, the schedule of the rate, the clipping, the
// batch, the steps and the seed (D4 of tasks/05b-studio.md, D10 of
// tasks/07-gpt.md). cmd/mlp and cmd/train read a recipe from their flags and
// cmd/studio from a page, and each loads its corpus with Load (corpus.go) and
// builds its run with New, so that the same recipe gives the same log in all of
// them; Args is the command line that runs it, and Run.TrainAndReport the report
// the two commands share (report.go). The split and the baseline are those of D1
// and step 1 of tasks/04-mlp.md, the optimizers and schedules those of
// tasks/05-deep.md, and bits per byte, in which the programs report a loss, and
// the token files those of tasks/06-bpe.md. tasks/08-tinystories.md added the
// corpora of stories, on a token file mapped once (corpus.go); a step's
// micro-batches (Accum) and a log scored on a sample of whole stories or chunks
// (Eval); a run's checkpoint and its resumption (checkpoint.go); and the
// evaluation prompts, whose continuations are graded by hand (prompts.go).
// tasks/09-inference.md added a continuation that stops at the end of a story
// (Continue), the prompts' continuations at several seeds through any
// Continuer (prompts.go), and the report's lines of test, read once, with
// test − val and its standard error (PrintTest, report.go). tasks/10-gpt2.md
// added a corpus in the tokens of any tokenizer by its name, GPT-2's among them
// (LoadTokens, GPT2Tokens), with the command that writes its files
// (TokenizeCommand), and a part's mean loss with its standard error by segments
// outside a report (Corpus.MeanError, report.go). tasks/10b-gpu.md added a GPT's
// passes on another device, over the model's own parameters, which a run trains
// and scores with (Passes, Scorer): the GPU's, which cmd/train -gpu sets, while
// the package itself knows no GPU. tasks/11-modern.md added a GPT's norm,
// activation and positions (Norm, Act, Pos), its heads of keys and values
// (KVHeads), and its precision, the products or the weights in bf16
// (Precision). tasks/12-finetune.md added a fine-tune: a model that starts
// from a base, GPT-2 grown by the chat template's tokens (Base, Run.FromBase),
// on a chat corpus of conversations in padded batches of a budget of ids
// (Budget), weighed on the replies or on every id (PromptLoss), by epochs
// (chat.go); and a fine-tune by LoRA, which trains a low-rank update beside
// each matrix of attention and the template's new rows of C, and leaves the
// rest of GPT-2 at its bits (LoRA). Phase 9's words and repeated 4-grams,
// which the final model's tests count too, are exported (Words, Repeats), and
// so are the positions that a log scores, a fine-tune's the replies', which
// the studio scores in bits per byte (Corpus.Targets).
package recipe

import (
	"errors"
	"fmt"
	"iter"
	"math"
	"strconv"
	"time"

	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/mlp"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/tensor"
	"tolk/internal/trainer"
)

// FirstTarget completes the split of D1 of tasks/04-mlp.md, whose constants
// are dataset's: the text is cut into chunks of dataset.Chunk characters, and
// a tenth of them go to val and a tenth to test, drawn with dataset.SplitSeed,
// which also draws the train chunks that TrainFrac keeps. The positions below
// FirstTarget are nobody's target, so that every model of phases 4 to 7,
// whatever its context, is scored on the same positions.
const FirstTarget = mlp.MaxContext

// The models of a recipe, the values of Recipe.Model.
const (
	MLP = "mlp"
	GPT = "gpt"
)

// The precisions of a GPT's training other than float32, "", the values of
// Recipe.Precision (D12 of tasks/11-modern.md).
const (
	BF16          = "bf16"            // every product's operands rounded to bf16 (gpt.Config.BF16)
	BF16Weights   = "bf16-weights"    // every parameter stored in bf16, rounded to nearest after each step (optim.BF16)
	BF16WeightsSR = "bf16-weights-sr" // the same, rounded stochastically
)

// Recipe is what fixes a training run: one field per flag of cmd/mlp or
// cmd/train that does, whose JSON key is the flag's name; Model is which of the
// two programs. A field that the choice of model, optimizer or schedule does
// not read is 0: Hidden, Residual and Gain for a GPT, Vocab, Heads,
// Untied and Dropout for an MLP, Momentum for adam and adamw, Beta2 for sgd, L2
// for adamw, WD for sgd and adam, Drop for cosine and Warmup for drop (Check refuses
// anything else, so that a recipe says only what it does). Context, Emb and
// Layers mean T, d and L for a GPT. Norm and Act are both models' (D3 of
// tasks/11-modern.md): Norm an MLP's none, layer or batch, and a GPT's "",
// GPT-2's LayerNorm, or rms; Act an MLP's tanh or gelu, and a GPT's "", GPT-2's
// GELU, or swiglu. Pos is a GPT's alone: "", GPT-2's learned table, or rope.
// "" is the one spelling of each of GPT-2's choices, which the JSON of every
// checkpoint of phases 7 to 10 holds in norm and act, and reads as "" in a pos
// it does not hold. Precision is a GPT's too, under AdamW (D12 of
// tasks/11-modern.md): "", float32; bf16, every product's operands rounded to
// bf16 (gpt.Config.BF16); bf16-weights, every parameter stored in bf16,
// rounded to nearest after each step (optim.BF16); or bf16-weights-sr, the
// same, rounded stochastically by bits drawn from Seed + 5. Its JSON leaves
// it out at "", so that a recipe in float32 writes the JSON of every
// checkpoint before it, and the studio's page, which has no field for it
// (D16 there), reads and sends a recipe's JSON as before. KVHeads is a GPT's
// too, G, the heads of keys and values of each block's attention (derivation
// 8 there): 0, GPT-2's, or a divisor of Heads below it. The page has a field
// for it (step 13 there), so its JSON always holds it, and a recipe of
// phases 7 to 10 reads as 0 in a kv-heads it does not hold.
//
// Base, Budget and PromptLoss are a fine-tune's (D10 of
// tasks/12-finetune.md). Base is the model a run starts from: "", a GPT of its
// own init, as every run before; or gpt2, GPT-2 grown by the chat template's
// tokens (Run.FromBase), on a chat corpus, with GPT-2's layout. The recipe
// still holds the shape, which cmd/train -base fills from the base, so a
// checkpoint's recipe builds its model without the base's files. Budget is a
// chat corpus's padded ids a step (D7 there), and PromptLoss trains on every
// id of a conversation but the pads, not only on the replies (D6 there). A
// chat corpus trains one batch a step, Batch 1 and Accum 1, and scores all of
// val, Eval 0. The JSON of all three leaves them out at their zero values, so
// that every recipe before writes the JSON it wrote, and the studio's page,
// which has no field for them, sends a recipe as before.
//
// LoRA is a fine-tune's too (D14 and derivation 7 of tasks/12-finetune.md):
// r, the rank of a LoRA beside each block's Proj and Out (gpt.Config.LoRA),
// which with the chat template's new rows of C is all that the optimizer
// trains, the rest of the base kept at its bits; 0, every weight trains, as
// every fine-tune before. It needs a base, and no decay, l2 or wd, which
// would move the rows that the mask of C's gradient holds. Its JSON leaves it
// out at 0, as the other fine-tune fields'.
type Recipe struct {
	Corpus     string  `json:"corpus"`                // shakespeare or pan-tadeusz; tinystories or polishstories, stories; oasst, conversations
	Cut        int     `json:"cut"`                   // the characters kept from the start of the text; 0: all (D12 of tasks/04-mlp.md)
	TrainFrac  float64 `json:"train-frac"`            // the share of the train chunks trained on, in (0, 1], drawn whole
	Vocab      int     `json:"vocab"`                 // a GPT's: the V of a BPE tokenizer that cmd/tokenize wrote; 0: characters
	Model      string  `json:"model"`                 // mlp or gpt
	Context    int     `json:"context"`               // n, 1 to mlp.MaxContext; a GPT's T
	Emb        int     `json:"emb"`                   // d
	Layers     int     `json:"layers"`                // L
	Heads      int     `json:"heads"`                 // a GPT's h, a divisor of d
	Untied     bool    `json:"untied"`                // a GPT's: the head has a table of its own (D5 of tasks/07-gpt.md)
	Dropout    float64 `json:"dropout"`               // a GPT's p, in [0, 1) in float32 (D11 of tasks/07-gpt.md)
	Hidden     int     `json:"hidden"`                // H
	Norm       string  `json:"norm"`                  // an MLP's none, layer or batch; a GPT's "" (LayerNorm) or rms
	Residual   bool    `json:"residual"`              // the skips of derivation 7 of tasks/05-deep.md; needs L ≥ 2
	Gain       float64 `json:"gain"`                  // the g of W₂ … W_L; 0: the activation's own; needs L ≥ 2 if above 0
	Act        string  `json:"act"`                   // an MLP's tanh or gelu; a GPT's "" (GELU) or swiglu
	Pos        string  `json:"pos"`                   // a GPT's "" (a learned table) or rope (D6 of tasks/11-modern.md)
	KVHeads    int     `json:"kv-heads"`              // a GPT's G: 0, a head of keys and values for each head, or a divisor of heads below it (derivation 8 of tasks/11-modern.md)
	Precision  string  `json:"precision,omitempty"`   // a GPT's "" (float32), bf16, bf16-weights or bf16-weights-sr (D12 of tasks/11-modern.md); needs adamw
	Opt        string  `json:"opt"`                   // sgd, adam or adamw
	LR         float64 `json:"lr"`                    // η, the peak of the schedule
	Momentum   float64 `json:"momentum"`              // sgd's μ, in [0, 1)
	Beta2      float64 `json:"beta2"`                 // adam's and adamw's β₂, in [0, 1); their β₁ is optim.AdamBeta1
	L2         float64 `json:"l2"`                    // sgd's and adam's λ, on the weights and embeddings
	WD         float64 `json:"wd"`                    // adamw's decoupled λ, on the weights and embeddings
	Sched      string  `json:"sched"`                 // drop or cosine
	Drop       float64 `json:"drop"`                  // drop's share of the steps at η before η/10, in (0, 1]
	Warmup     int     `json:"warmup"`                // cosine's steps of warmup, 0 to Steps
	Clip       float64 `json:"clip"`                  // the global norm of the gradient's clipping; 0: never
	Batch      int     `json:"batch"`                 // B
	Accum      int     `json:"accum"`                 // k, the micro-batches of a step's B, a divisor of B; 1: the batch whole (D11 of tasks/08-tinystories.md)
	Steps      int     `json:"steps"`                 // the steps of training
	Every      int     `json:"every"`                 // the steps between two points of the log
	Eval       int     `json:"eval"`                  // the positions of each column of the log, in whole chunks or stories drawn at random; 0: all of val (D13 of tasks/08-tinystories.md)
	Seed       uint64  `json:"seed"`                  // draws the initialization and a GPT's masks, Seed + 1 the batches (on a chat corpus, the order of its epochs), a report's sample Seed + 2, at eval > 0 the val column Seed + 3 and the train column Seed + 4, and bf16-weights-sr's bits Seed + 5
	Base       string  `json:"base,omitempty"`        // "" (a GPT of its own init) or gpt2, a fine-tune's start (D10 of tasks/12-finetune.md)
	Budget     int     `json:"budget,omitempty"`      // a chat corpus's padded ids a step, B·t of each batch, at least Context (D7 there); 0 on the other corpora
	PromptLoss bool    `json:"prompt-loss,omitempty"` // a chat corpus's loss on every id but the pads, not only on the replies (D6 there)
	LoRA       int     `json:"lora,omitempty"`        // a fine-tune's r of a LoRA beside each Proj and Out, which trains with C's new rows alone; 0: every weight trains (D14 there)
}

// Phase4 returns phase 4's main model (D6 of tasks/04-mlp.md), which is
// cmd/mlp's defaults: n = 8, d = 16, H = 256, one tanh layer, SGD at 0.3 for
// 50,000 steps of 64 positions, whole, dropping to 0.03 after 80% of them, a
// point every 2,500 steps on all of val.
func Phase4() Recipe {
	return Recipe{Corpus: "shakespeare", TrainFrac: 1, Model: MLP, Context: 8, Emb: 16, Layers: 1, Hidden: 256, Norm: "none", Act: "tanh",
		Opt: "sgd", LR: 0.3, Sched: "drop", Drop: 0.8, Batch: 64, Accum: 1, Steps: 50000, Every: 2500, Seed: 1}
}

// Phase5 returns phase 5's recipe (step 10 of tasks/05-deep.md), the command
// in CLAUDE.md: eight layers of 128 GELU units with LayerNorm and residual
// connections, AdamW at 3·10⁻³ with a decay of 0.01, a warmup of 500 steps
// and a cosine to η/10, and the gradient clipped at norm 2.
func Phase5() Recipe {
	r := Phase4()
	r.Layers, r.Hidden, r.Norm, r.Residual, r.Act = 8, 128, "layer", true, "gelu"
	r.Opt, r.LR, r.Beta2, r.WD = "adamw", 3e-3, optim.AdamBeta2, 0.01
	r.Sched, r.Drop, r.Warmup, r.Clip = "cosine", 0, 500, 2
	return r
}

// Phase7 returns the last row of D12 of tasks/07-gpt.md, which is cmd/train's
// defaults: a GPT of T = 64, d = 128, h = 4 and L = 4 on Shakespeare's tokens at
// V = 1024 with dropout 0.1, AdamW at 3·10⁻³ with a decay of 0.01, a warmup of 400
// steps and a cosine to η/10, the gradient clipped at norm 2, 4000 steps of 32
// windows, whole, and a point every 500 on all of val.
func Phase7() Recipe {
	return Recipe{Corpus: "shakespeare", TrainFrac: 1, Vocab: 1024, Model: GPT, Context: 64, Emb: 128, Layers: 4, Heads: 4, Dropout: 0.1,
		Opt: "adamw", LR: 3e-3, Beta2: optim.AdamBeta2, WD: 0.01, Sched: "cosine", Warmup: 400, Clip: 2,
		Batch: 32, Accum: 1, Steps: 4000, Every: 500, Seed: 1}
}

// Phase7Sweep returns the first row of D12 of tasks/07-gpt.md, the model of the
// sweeps of steps 6 and 7, and the GPT the studio starts from, where the last row's
// steps are too long to watch: Phase7 at d = 64 on Shakespeare's characters, without
// dropout, for 3000 steps with a warmup of 300.
func Phase7Sweep() Recipe {
	r := Phase7()
	r.Vocab, r.Emb, r.Dropout, r.Warmup, r.Steps = 0, 64, 0, 300, 3000
	return r
}

// config returns the shape of r's MLP over a vocabulary of v ids.
func (r Recipe) config(v int) mlp.Config {
	return mlp.Config{V: v, Context: r.Context, Emb: r.Emb, Hidden: r.Hidden, Layers: r.Layers,
		Act: r.Act, Norm: r.Norm, Residual: r.Residual, Gain: r.Gain}
}

// gptConfig returns the shape of r's GPT over a vocabulary of v ids, at the
// model's own init (D6 of tasks/07-gpt.md).
func (r Recipe) gptConfig(v int) gpt.Config {
	return gpt.Config{V: v, T: r.Context, D: r.Emb, Heads: r.Heads, L: r.Layers, Untied: r.Untied, Dropout: float32(r.Dropout),
		Norm: r.Norm, Act: r.Act, Pos: r.Pos, KVHeads: r.KVHeads, BF16: r.Precision == BF16, LoRA: r.LoRA}
}

// Pad returns the length a prompt is padded to (D10 of tasks/07-gpt.md): the
// context of an MLP, whose Sample and Losses read that many ids, and 1 for a GPT,
// which needs no padding but one id to start from.
func (r Recipe) Pad() int {
	if r.Model == GPT {
		return 1
	}
	return r.Context
}

// checkModel returns an error unless r's model is one that New can build: an
// unknown model; a shape that mlp.Config.Check or gpt.Config.Check refuses
// (D5), a GPT's norm, activation and positions among it; a field that the
// model does not read and is not 0, or "" for an MLP's pos and precision; a
// GPT's precision that is not one of D12's; a Vocab that is not 0 or the 256
// bytes and more, which is what cmd/tokenize writes; and a Cut on tokens,
// since a Cut counts characters.
func (r Recipe) checkModel() error {
	// The vocabulary is the corpus's, which has at least one id once Load has
	// split it, so any V ≥ 1 checks the rest of the shape.
	switch r.Model {
	case MLP:
		switch {
		case r.Vocab != 0:
			return fmt.Errorf("vocab = %d with model mlp: tokens are a GPT's", r.Vocab)
		case r.Heads != 0:
			return fmt.Errorf("heads = %d with model mlp: heads are a GPT's", r.Heads)
		case r.Untied:
			return errors.New("untied = true with model mlp: the head's table is a GPT's")
		case r.Dropout != 0:
			return fmt.Errorf("dropout = %v with model mlp: dropout is a GPT's", r.Dropout)
		case r.Pos != "":
			return fmt.Errorf("pos = %q with model mlp: the positions of a window are a GPT's", r.Pos)
		case r.KVHeads != 0:
			return fmt.Errorf("kv-heads = %d with model mlp: heads are a GPT's", r.KVHeads)
		case r.Precision != "":
			return fmt.Errorf("precision = %q with model mlp: training in bf16 is a GPT's", r.Precision)
		}
		return r.config(1).Check()
	case GPT:
		switch {
		case r.Hidden != 0:
			return fmt.Errorf("hidden = %d with model gpt: H is an MLP's", r.Hidden)
		case r.Residual:
			return errors.New("residual = true with model gpt: a GPT's skips are fixed")
		case r.Gain != 0:
			return fmt.Errorf("gain = %v with model gpt: the gain is an MLP's", r.Gain)
		case r.Vocab != 0 && r.Vocab < 256:
			return fmt.Errorf("vocab = %d, want 0 for characters, or at least the 256 bytes", r.Vocab)
		case r.Vocab != 0 && r.Cut != 0:
			return fmt.Errorf("cut = %d with vocab = %d: a cut counts characters", r.Cut, r.Vocab)
		case r.Precision != "" && r.Precision != BF16 && r.Precision != BF16Weights && r.Precision != BF16WeightsSR:
			return fmt.Errorf(`precision = %q, want "" (float32), bf16 (the products), bf16-weights or bf16-weights-sr (the weights, to nearest or stochastically)`, r.Precision)
		}
		return r.gptConfig(1).Check()
	}
	return fmt.Errorf("unknown model %q: want mlp or gpt", r.Model)
}

// Check returns an error unless r is a recipe that New can build and
// trainer.Run can run, naming the first field that fails as the flags do: what
// checkModel refuses; an unknown optimizer or schedule; a batch, accum or every
// below 1, an accum that does not divide the batch, a BatchNorm on batches or
// micro-batches of one, a gain or skips with one layer, negative steps, cut or
// eval, an eval of 0 on a corpus of stories (D6 and D13 of
// tasks/08-tinystories.md), a train fraction outside (0, 1], a rate
// whose tenth (where both schedules end) is not a positive float32, a clip
// that is not a finite norm ≥ 0; a setting of the optimizer or the schedule
// out of its range if it is read, and not 0 if it is not; and a schedule that
// gives some step a rate that is 0 in float32, such as the first of a long
// warmup from a tiny rate. A precision other than "" needs adamw (D12 of
// tasks/11-modern.md). A fine-tune's fields are checked by checkChat (D10 of
// tasks/12-finetune.md), after the model and before the rest.
func (r Recipe) Check() error {
	if err := r.checkModel(); err != nil {
		return err
	}
	if err := r.checkChat(); err != nil {
		return err
	}
	switch {
	case r.Opt != "sgd" && r.Opt != "adam" && r.Opt != "adamw":
		return fmt.Errorf("unknown optimizer %q: want sgd, adam or adamw", r.Opt)
	case r.Precision != "" && r.Opt != "adamw":
		return fmt.Errorf("precision = %s with -opt %s: training in bf16 is measured under adamw (D12 of tasks/11-modern.md)", r.Precision, r.Opt)
	case r.Sched != "drop" && r.Sched != "cosine":
		return fmt.Errorf("unknown schedule %q: want drop or cosine", r.Sched)
	case r.Batch < 1:
		return fmt.Errorf("batch = %d, want ≥ 1", r.Batch)
	case r.Accum < 1:
		return fmt.Errorf("accum = %d, want ≥ 1 (1: the batch whole)", r.Accum)
	case r.Batch%r.Accum != 0:
		return fmt.Errorf("accum = %d does not divide batch = %d: a step cuts its batch into accum micro-batches of one size", r.Accum, r.Batch)
	case r.Every < 1:
		return fmt.Errorf("every = %d, want ≥ 1", r.Every)
	case r.Norm == "batch" && r.Batch < 2:
		return fmt.Errorf("batch = %d with BatchNorm, want ≥ 2: a batch of one has no variance", r.Batch)
	case r.Norm == "batch" && r.Batch/r.Accum < 2:
		return fmt.Errorf("accum = %d with BatchNorm leaves %d position in a micro-batch, want ≥ 2: BatchNorm normalizes each, and one has no variance",
			r.Accum, r.Batch/r.Accum)
	case r.Gain > 0 && r.Layers == 1:
		return fmt.Errorf("gain = %v with layers = 1: the gain is that of layers 2 … L, and there are none", r.Gain)
	case r.Residual && r.Layers == 1:
		return errors.New("residual with layers = 1: a network of one layer has no skip")
	case r.Steps < 0:
		return fmt.Errorf("negative number of steps %d", r.Steps)
	case r.Cut < 0:
		return fmt.Errorf("cut = %d, want ≥ 0", r.Cut)
	case r.Eval < 0:
		return fmt.Errorf("eval = %d, want ≥ 0 (0: all of val)", r.Eval)
	case r.Eval == 0 && dataset.IsStoryCorpus(r.Corpus):
		return fmt.Errorf("eval = 0 on %s, a corpus of stories: every point would score all of val, and the train column would list all of train; want a sample, such as eval = 262144 (D13 of tasks/08-tinystories.md)",
			r.Corpus)
	case !(r.TrainFrac > 0 && r.TrainFrac <= 1):
		return fmt.Errorf("train-frac = %v, want a share of the train chunks in (0, 1]", r.TrainFrac)
	case !(float32(r.LR)/10 > 0 && r.LR <= math.MaxFloat32): // both schedules end at lr/10 in float32
		return fmt.Errorf("lr = %v, want a positive number up to %g whose tenth is above 0 in float32", r.LR, math.MaxFloat32)
	case !(r.Clip >= 0 && r.Clip <= math.MaxFloat64):
		return fmt.Errorf("clip = %v, want a finite norm ≥ 0 (0: never)", r.Clip)

	// The optimizer's settings: in range where it reads them, 0 where not.
	case r.Opt == "sgd" && !(r.Momentum >= 0 && float32(r.Momentum) < 1): // SGD's μ is a float32
		return fmt.Errorf("momentum = %v, want 0 ≤ μ < 1 in float32", r.Momentum)
	case r.Opt != "sgd" && r.Momentum != 0:
		return fmt.Errorf("momentum = %v with -opt %s: momentum is sgd's (Adam's β₁ is %v)", r.Momentum, r.Opt, optim.AdamBeta1)
	case r.Opt != "sgd" && !(r.Beta2 >= 0 && r.Beta2 < 1):
		return fmt.Errorf("beta2 = %v, want 0 ≤ β₂ < 1", r.Beta2)
	case r.Opt == "sgd" && r.Beta2 != 0:
		return fmt.Errorf("beta2 = %v with -opt sgd: β₂ is adam's and adamw's", r.Beta2)
	case r.Opt != "adamw" && !(r.L2 >= 0 && r.L2 <= math.MaxFloat32):
		return fmt.Errorf("l2 = %v, want a number from 0 to %g", r.L2, math.MaxFloat32)
	case r.Opt == "adamw" && r.L2 != 0:
		return fmt.Errorf("l2 = %v with -opt adamw: adamw decays by -wd", r.L2)
	case r.Opt == "adamw" && !(r.WD >= 0 && r.WD <= math.MaxFloat32):
		return fmt.Errorf("wd = %v, want a number from 0 to %g", r.WD, math.MaxFloat32)
	case r.Opt != "adamw" && r.WD != 0:
		return fmt.Errorf("wd = %v with -opt %s: decoupled weight decay is adamw's; %s takes -l2", r.WD, r.Opt, r.Opt)

	// The schedule's, the same way.
	case r.Sched == "drop" && !(r.Drop > 0 && r.Drop <= 1):
		return fmt.Errorf("drop = %v, want a share of the steps in (0, 1]", r.Drop)
	case r.Sched != "drop" && r.Drop != 0:
		return fmt.Errorf("drop = %v with -sched %s: the drop is -sched drop's", r.Drop, r.Sched)
	case r.Sched == "cosine" && (r.Warmup < 0 || r.Warmup > r.Steps):
		return fmt.Errorf("warmup = %d, want 0 to steps = %d", r.Warmup, r.Steps)
	case r.Sched != "cosine" && r.Warmup != 0:
		return fmt.Errorf("warmup = %d with -sched %s: warmup is -sched cosine's", r.Warmup, r.Sched)
	}
	sched, _ := r.schedule()
	for s := range r.Steps {
		if lr := sched(s); !optim.ValidRate(lr) {
			return fmt.Errorf("lr = %v gives step %d the rate %v in float32, want a positive one", r.LR, s, lr)
		}
	}
	return nil
}

// Args returns the flags that run r, a recipe that passes Check, on the program
// of its model: cmd/mlp or cmd/train. They leave out -data and the flags of the
// sample and the files, which no recipe has. It lists only the flags whose value
// is not the program's default, in the order of the command in CLAUDE.md, so
// that Phase4().Args() and Phase7().Args() are empty and Phase5().Args() is that
// command; -lr is always there for adam and adamw on cmd/mlp, which runs them only
// with it. A float is written in the fewest digits that read back as the same
// float64, a bool flag without a value.
func (r Recipe) Args() []string {
	d, lr := Phase7(), g(Phase7().LR)
	if r.Model == MLP { // cmd/mlp's defaults, as the recipe of r's choices has them
		d, lr = Phase4(), g(Phase4().LR)
		if r.Opt != "sgd" {
			d.Beta2 = optim.AdamBeta2
			lr = "" // which no rate is written as
		}
		if r.Sched != "drop" {
			d.Drop = 0
		}
	}
	itoa := strconv.Itoa
	var args []string
	for _, f := range []struct{ name, value, def string }{
		{"corpus", r.Corpus, d.Corpus},
		{"base", r.Base, d.Base},
		{"cut", itoa(r.Cut), itoa(d.Cut)},
		{"train-frac", g(r.TrainFrac), g(d.TrainFrac)},
		{"vocab", itoa(r.Vocab), itoa(d.Vocab)},
		{"context", itoa(r.Context), itoa(d.Context)},
		{"emb", itoa(r.Emb), itoa(d.Emb)},
		{"layers", itoa(r.Layers), itoa(d.Layers)},
		{"heads", itoa(r.Heads), itoa(d.Heads)},
		{"untied", strconv.FormatBool(r.Untied), strconv.FormatBool(d.Untied)},
		{"dropout", g(r.Dropout), g(d.Dropout)},
		{"hidden", itoa(r.Hidden), itoa(d.Hidden)},
		{"norm", r.Norm, d.Norm},
		{"residual", strconv.FormatBool(r.Residual), strconv.FormatBool(d.Residual)},
		{"gain", g(r.Gain), g(d.Gain)},
		{"act", r.Act, d.Act},
		{"pos", r.Pos, d.Pos},
		{"kv-heads", itoa(r.KVHeads), itoa(d.KVHeads)},
		{"precision", r.Precision, d.Precision},
		{"opt", r.Opt, d.Opt},
		{"lr", g(r.LR), lr},
		{"momentum", g(r.Momentum), g(d.Momentum)},
		{"beta2", g(r.Beta2), g(d.Beta2)},
		{"l2", g(r.L2), g(d.L2)},
		{"wd", g(r.WD), g(d.WD)},
		{"sched", r.Sched, d.Sched},
		{"drop", g(r.Drop), g(d.Drop)},
		{"warmup", itoa(r.Warmup), itoa(d.Warmup)},
		{"clip", g(r.Clip), g(d.Clip)},
		{"batch", itoa(r.Batch), itoa(d.Batch)},
		{"accum", itoa(r.Accum), itoa(d.Accum)},
		{"budget", itoa(r.Budget), itoa(d.Budget)},
		{"prompt-loss", strconv.FormatBool(r.PromptLoss), strconv.FormatBool(d.PromptLoss)},
		{"lora", itoa(r.LoRA), itoa(d.LoRA)},
		{"steps", itoa(r.Steps), itoa(d.Steps)},
		{"every", itoa(r.Every), itoa(d.Every)},
		{"eval", itoa(r.Eval), itoa(d.Eval)},
		{"seed", strconv.FormatUint(r.Seed, 10), strconv.FormatUint(d.Seed, 10)},
	} {
		switch {
		case f.value == f.def:
		case f.name == "residual", f.name == "untied", f.name == "prompt-loss": // true, since the default is false
			args = append(args, "-"+f.name)
		default:
			args = append(args, "-"+f.name, f.value)
		}
	}
	return args
}

// g writes x in the fewest digits that read back as x, as fmt's %v does.
func g(x float64) string { return strconv.FormatFloat(x, 'g', -1, 64) }

// Shape describes r's model as a report and its chart's title name it. An MLP:
// n, d and H; L, the skips, the gain and the norm only where they are not
// phase 4's (one layer, no skip, the activation's own gain, no norm), so that
// phase 4's report stays as it was; and the activation. For example "n = 8,
// d = 16, H = 128, L = 8, residual, LayerNorm, gelu" or "…, L = 8, BatchNorm,
// tanh". A GPT: T, d, h and L, V on tokens, "untied" for an untied head, the
// dropout if any, and the options of phase 11 where they are not GPT-2's, so
// that the reports of phases 7 to 10 stay as they were, as "T = 64, d = 128,
// h = 4, L = 4, V = 1024, untied, dropout 0.2, RMSNorm, SwiGLU, RoPE, 1 of
// keys and values", the last for G heads of keys and values, ", bf16
// products" for the precision bf16, which is the model's, and ", LoRA of
// rank 8" for a fine-tune's LoRA.
func (r Recipe) Shape() string {
	if r.Model == GPT {
		s := fmt.Sprintf("T = %d, d = %d, h = %d, L = %d", r.Context, r.Emb, r.Heads, r.Layers)
		if r.Vocab > 0 {
			s += fmt.Sprintf(", V = %d", r.Vocab)
		}
		if r.Untied {
			s += ", untied"
		}
		if r.Dropout > 0 {
			s += fmt.Sprintf(", dropout %v", r.Dropout)
		}
		if r.Norm == gpt.NormRMS {
			s += ", RMSNorm"
		}
		if r.Act == gpt.ActSwiGLU {
			s += ", SwiGLU"
		}
		if r.Pos == gpt.PosRoPE {
			s += ", RoPE"
		}
		if r.KVHeads > 0 {
			s += fmt.Sprintf(", %d of keys and values", r.KVHeads)
		}
		if r.Precision == BF16 {
			s += ", bf16 products"
		}
		if r.LoRA > 0 {
			s += fmt.Sprintf(", LoRA of rank %d", r.LoRA)
		}
		return s
	}
	s := fmt.Sprintf("n = %d, d = %d, H = %d", r.Context, r.Emb, r.Hidden)
	if r.Layers > 1 {
		s += fmt.Sprintf(", L = %d", r.Layers)
	}
	if r.Residual {
		s += ", residual"
	}
	if r.Gain > 0 {
		s += fmt.Sprintf(", gain %v", r.Gain)
	}
	switch r.Norm {
	case "layer":
		s += ", LayerNorm"
	case "batch":
		s += ", BatchNorm"
	}
	return s + ", " + r.Act
}

// optimizer returns r's optimizer over params (D8 of tasks/05-deep.md), with
// its name and its regularization as a report gives them: the name
// "momentum 0.9", "Adam, β₂ 0.999" or "AdamW, β₂ 0.999", and "" for SGD
// without momentum, so that phase 4's report and chart stay as they were;
// and "l2 0.01" or, for AdamW, "weight decay 0.01". With the precision
// bf16-weights or bf16-weights-sr, the AdamW stores its parameters in bf16
// (optim.BF16), which rounds them at once, and its name says so: "AdamW,
// β₂ 0.95, bf16 weights" and "…, bf16 weights rounded stochastically" (D12
// of tasks/11-modern.md).
func (r Recipe) optimizer(params []*nn.Param) (opt optim.Optimizer, name, decay string) {
	switch r.Opt {
	case "adam":
		return optim.NewAdam(params, optim.AdamBeta1, r.Beta2, r.L2), fmt.Sprintf("Adam, β₂ %v", r.Beta2), fmt.Sprintf("l2 %v", r.L2)
	case "adamw":
		o := optim.NewAdamW(params, optim.AdamBeta1, r.Beta2, r.WD)
		name, decay = fmt.Sprintf("AdamW, β₂ %v", r.Beta2), fmt.Sprintf("weight decay %v", r.WD)
		switch r.Precision {
		case BF16Weights:
			return optim.NewBF16(o, false, r.Seed+5), name + ", bf16 weights", decay
		case BF16WeightsSR:
			return optim.NewBF16(o, true, r.Seed+5), name + ", bf16 weights rounded stochastically", decay
		}
		return o, name, decay
	}
	if r.Momentum != 0 {
		name = fmt.Sprintf("momentum %v", r.Momentum)
	}
	return optim.NewSGD(params, float32(r.Momentum), float32(r.L2)), name, fmt.Sprintf("l2 %v", r.L2)
}

// schedule returns r's schedule (D9 of tasks/05-deep.md), with what a report's
// training line says of it after the rate. drop is LR until step
// round(Drop·Steps) and LR/10 from it, ", lr/10 from step 40000", or nothing
// if that step is 0 (which Drop takes as never) or the end; cosine is a
// warmup over Warmup steps and a cosine decay to LR/10 at the last step,
// ", warmup 500 steps, cosine to lr/10 at step 50000", without the warmup's
// part for Warmup 0.
func (r Recipe) schedule() (sched optim.Schedule, when string) {
	lr := float32(r.LR)
	if r.Sched == "cosine" {
		when = fmt.Sprintf(", cosine to lr/10 at step %d", r.Steps)
		if r.Warmup > 0 {
			when = fmt.Sprintf(", warmup %d steps", r.Warmup) + when
		}
		return optim.WarmupCosine(lr, lr/10, r.Warmup, r.Steps), when
	}
	at := int(math.Round(r.Drop * float64(r.Steps)))
	if at > 0 && at < r.Steps {
		when = fmt.Sprintf(", lr/10 from step %d", at)
	}
	return optim.Drop(lr, at), when
}

// Model is what a program does with a model of either kind (D10 of
// tasks/07-gpt.md): mlp.Model and gpt.Model both are one. Sample draws n ids
// at once, and Generate one at a time for as long as the caller ranges, each
// by a sampler that is plain sampling when nil (D3 of tasks/09-inference.md).
type Model interface {
	trainer.Model
	NumParams() int
	Losses(ids []uint16, pos []int) []float64
	Sample(rng *tensor.RNG, prompt []uint16, n int, s *nn.Sampler) []uint16
	Generate(rng *tensor.RNG, prompt []uint16, s *nn.Sampler) iter.Seq[uint16]
}

// Scorer scores the positions of a GPT at a stride, as the last lines of a
// report read them (LossAt and LossesAt of gpt.Model): gpt.Model, and
// gpu.Model on the GPU.
type Scorer interface {
	LossAt(ids []uint16, pos []int, s int) float64
	LossesAt(ids []uint16, pos []int, s int) []float64
}

// Passes runs the passes of a GPT, of training and of evaluation, in the
// place of the gpt.Model's own, over the model's own parameters: gpu.Model,
// which shares the gpt.Model's memory (D8 of tasks/10b-gpu.md). Device names
// where they run, as a report says it. The masked passes of padded batches
// are a fine-tune's (D9 of tasks/12-finetune.md).
type Passes interface {
	trainer.Model
	Scorer
	padder
	Device() string
}

// Run is a recipe built: a fresh model, its optimizer, and the settings of
// its training, with what a report says of them.
type Run struct {
	Recipe Recipe
	Model  Model
	Passes Passes // if not nil, a GPT's passes on another device, over Model's parameters (step 8 of tasks/10b-gpu.md); the caller's, as the hooks are
	Opt    optim.Optimizer
	Train  dataset.Ranges   // what trainer.Run draws batches from: the corpus's Train for an MLP, the ends of the windows inside it for a GPT
	Val    []int            // the val column of the log, which trainer.Run takes: all of the corpus's val, or at Eval > 0 a sample of it (New)
	TC     trainer.Config   // the recipe's Batch, Accum, Steps, Every, schedule, Clip, and Seed + 1; the train column (New); the hooks are the caller's
	Clock  func() time.Time // if not nil, times TrainAndReport's progress lines, as time.Now does; like the hooks, the caller's
	Name   string           // the optimizer, "" for SGD without momentum (optimizer)
	Decay  string           // its regularization, "l2 0" or "weight decay 0.01"
	When   string           // the schedule after the rate, ", lr/10 from step 40000" (schedule)
	chat   *Chat            // a chat corpus's batches, which Train and Val number; nil on the other corpora
	params []*nn.Param      // what Opt trains and the clipping reads: Model.Params(), or with LoRA C and the adapters (New)
	rows   []uint16         // with LoRA, the rows of C whose gradient the mask keeps, the chat template's (chat.Template.Added); nil without
}

// New builds r on c, which is Load's corpus of r: the model of r's shape over
// c's vocabulary, initialized from r.Seed (D5 of tasks/04-mlp.md, D3 of
// tasks/05-deep.md, D6 of tasks/07-gpt.md), its optimizer, and the training
// settings, with the two columns of the log. The same r and c give the same
// model and, trained on c with TC and Val, the same log. Panics unless r passes
// Check.
//
// The columns are those of D13 of tasks/08-tinystories.md:
//   - at Eval = 0, Val is all of c's val. The train column is trainer.Run's
//     random sample of as many positions for an MLP, and for a GPT runs of
//     T/2 targets (gpt.Runs, D9 of tasks/07-gpt.md);
//   - at Eval > 0 they are samples of whole segments, stories or chunks
//     (dataset.SampleSegments): Val of c's val, drawn with Seed + 3, and the
//     train column of c's Train, with Seed + 4, each of at least Eval positions.
//     Neither lists a part, so a train of 550 million positions costs the list
//     of its stories, not of its positions.
//
// On a chat corpus (D9 of tasks/12-finetune.md) a position is a batch of
// conversations: Train is train's batches, [0, n_train), Val val's after them,
// and the train column trainer.Run's random sample of as many of train's
// batches. TC draws the batches by epochs (trainer.Config.Epochs, D8 there),
// and the run trains and scores through the adapter of passes.
//
// A GPT's train column at Eval = 0 is drawn with TC.Seed, the batches' seed,
// from a generator of its own, and IntN reads ⌊u·n⌋ of the same u, so its first
// runs end beside the windows of the first batches: at Phase7Sweep 1041 of the
// 2048 positions of the first batch are in it, against 102 to 391 for ten
// unrelated seeds. Those positions get one more step, at the warmup's smallest
// rates. The rule stays so that phase 7's logs repeat (the second review of
// tasks/07-gpt.md); Seed + 4 is the seed of its own that the review asked for
// once the numbers start over.
//
// With LoRA (D14 of tasks/12-finetune.md) the optimizer trains C and the
// adapters (gpt.Model.Adapters), and the run's passes keep only the chat
// template's rows of C's gradient (batched), so that the rest of the model
// keeps its bits; without, it trains every parameter.
func New(r Recipe, c *Corpus) *Run {
	if err := r.Check(); err != nil {
		panic("recipe: New: " + err.Error())
	}
	sched, when := r.schedule()
	tc := trainer.Config{Batch: r.Batch, Accum: r.Accum, Steps: r.Steps, Every: r.Every, LR: sched, Clip: r.Clip, Seed: r.Seed + 1}
	rng, train := tensor.NewRNG(r.Seed), c.Train
	var m Model
	var val []int
	switch {
	case c.Chat != nil: // a fine-tune, whose positions are batches (D9 of tasks/12-finetune.md)
		m, train, val = gpt.New(r.gptConfig(c.Tok.Size()), rng), c.Chat.trainBatches(), c.Chat.ValBatches()
		tc.Epochs = true
	case r.Model == GPT:
		m, train = gpt.New(r.gptConfig(c.Tok.Size()), rng), gpt.Windows(c.Train, r.Context)
	default:
		m = mlp.New(r.config(c.Tok.Size()), rng)
	}
	switch {
	case c.Chat != nil:
	case r.Eval > 0:
		val = dataset.SampleSegments(c.Split.Val, c.Starts, r.Eval, r.Seed+3).List()
		tc.TrainSample = dataset.SampleSegments(c.Train, c.Starts, r.Eval, r.Seed+4).List()
	default:
		val = c.Split.Val.List()
		if g, ok := m.(*gpt.Model); ok {
			tc.TrainSample = gpt.Runs(train, g.Config.LogStride(), len(val), tc.Seed)
		}
	}
	params, rows := m.Params(), []uint16(nil)
	if r.LoRA > 0 { // a base's, so a chat corpus's GPT (checkChat)
		g := m.(*gpt.Model)
		params, rows = append([]*nn.Param{g.Tok.Table}, g.Adapters()...), c.Chat.Template.Added()
	}
	opt, name, decay := r.optimizer(params)
	return &Run{Recipe: r, Model: m, Opt: opt, Train: train, Val: val, TC: tc, Name: name, Decay: decay, When: when, chat: c.Chat,
		params: params, rows: rows}
}

// passes returns what trains x's model and scores its log: Passes if it is
// set, and the model itself otherwise. On a chat corpus it is the adapter of
// those passes' masked ones over x's batches (batched, D9 of
// tasks/12-finetune.md).
func (x *Run) passes() trainer.Model {
	if x.chat != nil {
		g := x.Model.(*gpt.Model)
		var m padder = g
		if x.Passes != nil {
			m = x.Passes
		}
		return &batched{padder: m, ch: x.chat, all: x.Recipe.PromptLoss, params: x.params, table: g.Tok.Table, rows: x.rows}
	}
	if x.Passes != nil {
		return x.Passes
	}
	return x.Model
}

// LargestPass returns the rows n and the window t that bound every training
// pass of x's run, for a device to lay out before its first
// (gpu.Model.Reserve, D9 of tasks/12b-cuda.md): each has at most n rows in
// windows of at most t.
//   - A GPT on windows trains on micro-batches of Batch/Accum windows of T
//     (trainer.Accumulate), so n = Batch/Accum·T and t = T. Its log's
//     evaluations, in batches of gpt.Config.Batches, are Reserve's own to
//     bound.
//   - On a chat corpus a pass is one batch of B conversations padded to its
//     longest window t_b (D7 of tasks/12-finetune.md), B·t_b rows: train's
//     batches in training, val's in the log's evaluation, a pass with fewer
//     matrices of the same shape. So n is the largest B·t_b and t the largest
//     t_b over all of them, which may be two batches' (gpu.Model.Reserve).
//
// Panics for an MLP's run, which has no such passes.
func (x *Run) LargestPass() (n, t int) {
	if x.Recipe.Model != GPT {
		panic(fmt.Sprintf("recipe: LargestPass of an %s's run, want a GPT's", x.Recipe.Model))
	}
	if x.chat == nil {
		return x.Recipe.Batch / x.Recipe.Accum * x.Recipe.Context, x.Recipe.Context
	}
	for b, convs := range x.chat.Batches {
		tb := x.chat.window(b)
		n, t = max(n, len(convs)*tb), max(t, tb)
	}
	return n, t
}

// Scorer returns what scores the positions of x's GPT at a stride: Passes if
// it is set, and the gpt.Model otherwise. Panics for an MLP's run.
func (x *Run) Scorer() Scorer {
	if x.Passes != nil {
		return x.Passes
	}
	return x.Model.(*gpt.Model)
}
