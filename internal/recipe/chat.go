package recipe

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"tolk/internal/chat"
	"tolk/internal/cli"
	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/tokenizer"
)

// A fine-tune's corpus and run (D7, D9 and D10 of tasks/12-finetune.md): the
// conversations of a chat corpus cut to the model's window and into padded
// batches; the adapter by which trainer.Run trains a GPT's masked passes on
// them, a batch a position; the base that a fine-tune starts from; and what a
// report says of them.

// GPT2ChatTokens is the name of GPT-2's tokenizer with the chat template's
// tokens among cmd/tokenize's files, the tokenizer of a chat corpus, which
// cmd/tokenize -corpus oasst -gpt2 writes (D4 and D10 of tasks/12-finetune.md).
const GPT2ChatTokens = "gpt2-chat"

// BaseGPT2 is the base GPT-2, the value of Recipe.Base that starts a run from
// GPT-2 (124M), grown by the chat template's tokens (D5 and D10 of
// tasks/12-finetune.md).
const BaseGPT2 = "gpt2"

// isChat reports whether corpus is a chat corpus: conversations in the chat
// template, OASST1's (D3 of tasks/12-finetune.md).
func isChat(corpus string) bool { return corpus == chat.OASST }

// checkChat returns an error unless r's fine-tune fields fit (D7, D9 and D10 of
// tasks/12-finetune.md): a base that is "" or BaseGPT2, on a chat corpus; a
// budget and a prompt loss on a chat corpus alone; on a chat corpus a GPT on
// tokens, one batch a step whole (batch and accum 1), the log on all of val
// (eval 0), all of train (train-frac 1), and a budget that holds a window of
// T alone; and with a base, GPT-2's layout: a tied head, LayerNorm, GELU, a
// table of positions, a head of keys and values for each head, in float32.
// A LoRA needs a base, and neither l2 nor wd (D14 and derivation 7 there).
func (r Recipe) checkChat() error {
	on := isChat(r.Corpus)
	switch {
	case r.LoRA != 0 && r.Base == "":
		return fmt.Errorf("lora = %d without a base: LoRA trains an update beside a base's matrices, which it keeps (D14 of tasks/12-finetune.md)", r.LoRA)
	case r.LoRA != 0 && (r.WD != 0 || r.L2 != 0):
		return fmt.Errorf("lora = %d with wd = %v and l2 = %v: a decay would move every row of C, whose gradient LoRA holds at 0 but on the chat tokens' rows (derivation 7 of tasks/12-finetune.md)",
			r.LoRA, r.WD, r.L2)
	case r.Base != "" && r.Base != BaseGPT2:
		return fmt.Errorf(`unknown base %q: want "" (a model of its own init) or %s`, r.Base, BaseGPT2)
	case r.Base != "" && !on:
		return fmt.Errorf("base = %s on %s: a base is fine-tuned on conversations, the chat corpus %s (D10 of tasks/12-finetune.md)", r.Base, r.Corpus, chat.OASST)
	case !on && r.Budget != 0:
		return fmt.Errorf("budget = %d on %s: a budget of padded ids cuts a chat corpus's conversations into batches (D7 of tasks/12-finetune.md)", r.Budget, r.Corpus)
	case !on && r.PromptLoss:
		return fmt.Errorf("prompt-loss on %s: the user's turns are a chat corpus's (D6 of tasks/12-finetune.md)", r.Corpus)
	case !on:
		return nil
	case r.Model != GPT:
		return fmt.Errorf("model %s on %s: conversations train a GPT's masked pass (D9 of tasks/12-finetune.md)", r.Model, r.Corpus)
	case r.Vocab == 0:
		return fmt.Errorf("vocab = 0 on %s: its conversations are read as tokens, GPT-2's with the chat tokens", r.Corpus)
	case r.Batch != 1:
		return fmt.Errorf("batch = %d on %s: a step is one batch of conversations, of at most budget padded ids (D7 of tasks/12-finetune.md)", r.Batch, r.Corpus)
	case r.Accum != 1:
		return fmt.Errorf("accum = %d on %s: the mean of micro-batches' means weighs the replies of a short part above those of a long one (derivation 1 of tasks/12-finetune.md)", r.Accum, r.Corpus)
	case r.Eval != 0:
		return fmt.Errorf("eval = %d on %s: the log scores all of val's replies, an exact mean (D9 of tasks/12-finetune.md)", r.Eval, r.Corpus)
	case r.TrainFrac != 1:
		return fmt.Errorf("train-frac = %v on %s: a fine-tune trains on all of its train conversations", r.TrainFrac, r.Corpus)
	case r.Budget < r.Context:
		return fmt.Errorf("budget = %d with context = %d: a conversation of T rows has to fit a batch alone (D7 of tasks/12-finetune.md)", r.Budget, r.Context)
	case r.Base == "":
		return nil
	}
	for _, o := range []struct {
		set  bool
		flag string
	}{
		{r.Untied, "untied"}, {r.Norm != "", "norm " + r.Norm}, {r.Act != "", "act " + r.Act}, {r.Pos != "", "pos " + r.Pos},
		{r.KVHeads != 0, fmt.Sprint("kv-heads ", r.KVHeads)}, {r.Precision != "", "precision " + r.Precision},
	} {
		if o.set {
			return fmt.Errorf("base = %s with -%s: GPT-2's layout is a tied head, LayerNorm, GELU, a table of positions and a head of keys and values for each head, in float32 (D2 of tasks/12-finetune.md)",
				r.Base, o.flag)
		}
	}
	return nil
}

// Chat is what a chat corpus adds to its Corpus (D7 of tasks/12-finetune.md):
// its template, its conversations as the model reads them, and their batches.
// A conversation is a span of the corpus's IDs, its window's ids, from its
// <|endoftext|> to the last reply's <|end|> that fits T + 1 ids
// (chat.Template.Fit); one whose first exchange does not fit is dropped. The
// split is the corpus's, by conversation (chat.Parts). Train's batches are cut
// from train's conversations by the budget (chat.Batches), and val's from
// val's, and both are fixed once: an epoch is a permutation of train's (D8).
type Chat struct {
	Template     *chat.Template
	Parts        [3][]dataset.Range // the conversations of train, val and test, as cut, in the order of the token file
	Dropped      [3]int             // the conversations of each part dropped by the cut
	Batches      [][]dataset.Range  // train's batches, then val's, each in the order of its conversations' lengths
	TrainBatches int                // train's batches are Batches[:TrainBatches]
}

// newChat returns the Chat of c, a chat corpus that LoadTokens read, for the
// recipe r, which has passed Check: its conversations cut to r.Context + 1 ids,
// and their batches of r.Budget padded ids. It returns an error, which names
// the command that writes the files, for a tokenizer without the template's
// tokens, and for a train or a val part without a conversation that fits.
func newChat(c *Corpus, r Recipe) (*Chat, error) {
	command := TokenizeCommand(c.Name, GPT2ChatTokens)
	tok, _ := c.Tok.(*tokenizer.BPE) // LoadTokens reads a BPE
	tmpl, err := chat.NewTemplate(tok)
	if err != nil {
		return nil, fmt.Errorf("the tokenizer of %s-%s: %w (run %s)", c.Name, GPT2ChatTokens, err, command)
	}
	ch := &Chat{Template: tmpl}
	train, val, test := chat.Parts(len(c.Starts))
	for i, part := range [3][]int{train, val, test} {
		for _, k := range part {
			span := dataset.SegmentSpan(c.Starts, len(c.IDs), k)
			if fit := tmpl.Fit(c.IDs[span.Lo:span.Hi], r.Context+1); fit > 0 {
				ch.Parts[i] = append(ch.Parts[i], dataset.Range{Lo: span.Lo, Hi: span.Lo + fit})
			} else {
				ch.Dropped[i]++
			}
		}
	}
	if len(ch.Parts[0]) == 0 || len(ch.Parts[1]) == 0 {
		return nil, fmt.Errorf("%s has %d train and %d val conversations whose first exchange fits T + 1 = %d ids, want both (D3 and D7 of tasks/12-finetune.md; run %s)",
			c.Name, len(ch.Parts[0]), len(ch.Parts[1]), r.Context+1, command)
	}
	ch.Batches = batchesOf(ch.Parts[0], r.Budget)
	ch.TrainBatches = len(ch.Batches)
	ch.Batches = append(ch.Batches, batchesOf(ch.Parts[1], r.Budget)...)
	return ch, nil
}

// windowRows returns the rows of the window of a conversation s, a span of
// ids: it reads all of them but the last, and predicts all but the first.
func windowRows(s dataset.Range) int { return s.Hi - s.Lo - 1 }

// batchesOf returns the conversations convs, spans of ids, cut into batches of
// at most budget padded ids by chat.Batches over their windowRows.
func batchesOf(convs []dataset.Range, budget int) [][]dataset.Range {
	lens := make([]int, len(convs))
	for k, s := range convs {
		lens[k] = windowRows(s)
	}
	var batches [][]dataset.Range
	for _, b := range chat.Batches(lens, budget) {
		batch := make([]dataset.Range, len(b))
		for i, k := range b {
			batch[i] = convs[k]
		}
		batches = append(batches, batch)
	}
	return batches
}

// trainBatches returns train's batches as trainer.Run's train positions,
// [0, TrainBatches).
func (ch *Chat) trainBatches() dataset.Ranges {
	return dataset.NewRanges(dataset.Range{Lo: 0, Hi: ch.TrainBatches})
}

// ValBatches returns val's batches as trainer.Run's val positions, after
// train's: the batches that a log's val scores.
func (ch *Chat) ValBatches() []int {
	val := make([]int, len(ch.Batches)-ch.TrainBatches)
	for i := range val {
		val[i] = ch.TrainBatches + i
	}
	return val
}

// padded returns the ids that the batches bs hold, each B·t, and the rows of
// their windows, Σ windowRows, without the pads.
func (ch *Chat) padded(bs []int) (ids, rows int) {
	for _, b := range bs {
		for _, s := range ch.Batches[b] {
			rows += windowRows(s)
		}
		ids += len(ch.Batches[b]) * ch.window(b)
	}
	return ids, rows
}

// window returns the window t of batch b, to which chat.Template.Pad pads its
// conversations: the rows of its longest.
func (ch *Chat) window(b int) int {
	t := 0
	for _, s := range ch.Batches[b] {
		t = max(t, windowRows(s))
	}
	return t
}

// PaddedScorer scores a padded batch: its weighted mean loss and its weight
// (gpt.Model.LossPadded, and the GPU's model's).
type PaddedScorer interface {
	LossPadded(p gpt.Padded) (mean, weight float64)
}

// padder is a GPT's masked passes on padded batches (D9 of
// tasks/12-finetune.md): gpt.Model's own, and the GPU's through Passes.
type padder interface {
	Params() []*nn.Param
	ZeroGrad()
	LossGradPadded(p gpt.Padded) float64
	PaddedScorer
}

// pad returns batch b of ids as a padded batch, in the memory of p, with
// AppendWeights's weights at all, and the ids of its conversations, in the
// memory of convs. Panics unless b is one of ch's batches.
func (ch *Chat) pad(p gpt.Padded, convs [][]uint16, ids []uint16, b int, all bool) (gpt.Padded, [][]uint16) {
	if b < 0 || b >= len(ch.Batches) {
		panic(fmt.Sprintf("recipe: a fine-tune's position %d, want a batch in [0, %d)", b, len(ch.Batches)))
	}
	convs = convs[:0]
	for _, s := range ch.Batches[b] {
		convs = append(convs, ids[s.Lo:s.Hi])
	}
	return ch.Template.Pad(p, convs, all), convs
}

// Loss returns the mean loss of the replies of the batches bs of ids on m,
// in evaluation mode, and its weight: Σ_b W_b·L_b / Σ_b W_b over each batch's
// mean L_b and weight W_b (LossPadded), the mean over all their reply ids, not
// a mean of the batches' means (D9 of tasks/12-finetune.md), and Σ_b W_b. On
// ValBatches it is a log's val, which a checkpoint's model gives again on
// either device. Panics as pad does.
func (ch *Chat) Loss(m PaddedScorer, ids []uint16, bs []int) (mean, weight float64) {
	var (
		p          gpt.Padded
		convs      [][]uint16
		sum, total float64
	)
	for _, b := range bs {
		p, convs = ch.pad(p, convs, ids, b, false)
		l, w := m.LossPadded(p)
		sum, total = sum+w*l, total+w
	}
	return sum / total, total
}

// batched is the trainer.Model of a fine-tune (D9 of tasks/12-finetune.md): a
// GPT's masked passes, whose positions are the batches of ch, so that
// trainer.Run's loop, clipping, schedule, log and checkpoints train a fine-tune
// unchanged. Batch b is ch.Batches[b]'s conversations, read from the ids that
// Run passes, padded (chat.Template.Pad). LossGrad weighs the replies, or with
// all every id but the pads; Loss always weighs the replies, so that the log's
// columns score the objective of D6 whichever loss trains (D11's score).
//
// With LoRA (D14 of tasks/12-finetune.md), Params are what the optimizer
// trains, C and the adapters, so that the clipping reads their gradient
// alone, and LossGrad keeps of C's gradient only the rows of the chat
// template's tokens (mask): the other rows, and every parameter that Params
// does not list, keep their bits.
type batched struct {
	padder
	ch     *Chat
	all    bool        // LossGrad weighs every id but the pads (Recipe.PromptLoss)
	p      gpt.Padded  // the last batch, whose memory the next reuses
	convs  [][]uint16  // its conversations' ids
	params []*nn.Param // what the optimizer trains (Run.params)
	table  *nn.Param   // C, whose gradient the mask reads
	rows   []uint16    // with LoRA, the rows of C whose gradient the mask keeps; nil: no mask
	kept   []float32   // their gradients while the mask clears C's
}

// Params returns the parameters that the run trains (Run.params), which the
// trainer clips: the padder's every parameter, or with LoRA C and the
// adapters.
func (a *batched) Params() []*nn.Param { return a.params }

// mask sets C's gradient to 0 but on the rows a.rows, which keep theirs
// (derivation 7 of tasks/12-finetune.md). It reads C's Grad.Data at each
// call, which the GPU's model moves into its buffer after New (D8 of
// tasks/10b-gpu.md).
func (a *batched) mask() {
	g, d := a.table.Grad.Data, a.table.W.Shape[1]
	a.kept = a.kept[:0]
	for _, id := range a.rows {
		a.kept = append(a.kept, g[int(id)*d:(int(id)+1)*d]...)
	}
	clear(g)
	for i, id := range a.rows {
		copy(g[int(id)*d:], a.kept[i*d:(i+1)*d])
	}
}

// batch returns batch b of the ids as a padded batch, with AppendWeights's
// weights at all, in the memory of the last. Panics as Chat.pad does.
func (a *batched) batch(ids []uint16, b int, all bool) gpt.Padded {
	a.p, a.convs = a.ch.pad(a.p, a.convs, ids, b, all)
	return a.p
}

// LossGrad adds the gradient of batch pos[0]'s masked loss, Σ w_r ℓ_r / W
// (derivation 1 of tasks/12-finetune.md), and returns that loss; with LoRA,
// C's gradient is then masked to the chat tokens' rows. A step's gradients
// start from ZeroGrad's 0, and a chat corpus's step is one batch, so the mask
// clears this batch's gradient of the other rows alone. Panics unless
// pos holds one batch: a chat corpus trains one a step (D7, which Check holds),
// since a mean of two batches' means weighs the replies of the shorter one
// above the other's.
func (a *batched) LossGrad(ids []uint16, pos []int) float64 {
	if len(pos) != 1 {
		panic(fmt.Sprintf("recipe: a fine-tune's step of %d batches, want one: a mean of their means is not the mean of their replies (derivation 1 of tasks/12-finetune.md)", len(pos)))
	}
	loss := a.LossGradPadded(a.batch(ids, pos[0], a.all))
	if a.rows != nil {
		a.mask()
	}
	return loss
}

// Loss returns the mean loss of the replies of the batches pos (Chat.Loss),
// whichever loss trains.
func (a *batched) Loss(ids []uint16, pos []int) float64 {
	mean, _ := a.ch.Loss(a.padder, ids, pos)
	return mean
}

// FromBase starts the model of x, a fresh run of a recipe with a base, from
// that base (D5 and D10 of tasks/12-finetune.md): base is the model as the
// base loads it, GPT-2's by gpt2.Load, and tok its tokenizer; c is x's corpus.
// The rows that c's tokenizer adds to tok's, the chat template's three, are
// grown at the mean of base's table (gpt.Model.Grow), in base itself, and then
// every weight of x's model is set to base's, but a LoRA's adapters, which
// keep New's: A drawn, B at 0, so the model is the base's function (D14
// there). Nothing else changes: x's optimizer holds no state yet, and its
// model's generator of masks is New's.
// So x trains from GPT-2 grown, and its checkpoints hold the grown model,
// which Resume builds from the recipe alone.
//
// Errors, with base and x's model as they were: a recipe without a base; a run
// that resumes (TC.From), whose weights are its checkpoint's; a corpus whose
// tokenizer is not tok with the template's tokens (tokenizer.GPT2Chat), which
// names the command that writes its files; and a base whose config, at c's V
// and x's dropout, is not that of x's model, the shape that cmd/train -base
// fills from the base.
func (x *Run) FromBase(c *Corpus, base *gpt.Model, tok *tokenizer.BPE) error {
	r := x.Recipe
	if r.Base == "" {
		return errors.New("the recipe has no base to start from")
	}
	if x.TC.From != nil {
		return fmt.Errorf("the run resumes at step %d, from its checkpoint's weights, not its base's", x.TC.From.Step)
	}
	if ours, ok := c.Tok.(*tokenizer.BPE); !ok || tokenizer.Hash(ours) != tokenizer.Hash(tokenizer.GPT2Chat(tok)) {
		return fmt.Errorf("the tokenizer of %s is not %s's with the chat tokens (run %s)", c.Name, r.Base, TokenizeCommand(c.Name, GPT2ChatTokens))
	}
	if base.Config.V != tok.Size() {
		return fmt.Errorf("base %s has V = %d and its tokenizer %d ids", r.Base, base.Config.V, tok.Size())
	}
	m := x.Model.(*gpt.Model)
	got, want := base.Config, m.Config
	got.V, got.Dropout, got.Std, got.LoRA = c.Tok.Size(), want.Dropout, want.Std, want.LoRA
	if got != want {
		return fmt.Errorf("base %s grown to V = %d is the model %+v, and the recipe's %+v: cmd/train -base fills the recipe's shape from its base", r.Base, got.V, got, want)
	}
	if k := c.Tok.Size() - base.Config.V; k > 0 {
		base.Grow(k)
	}
	ps := m.Params()
	for i, p := range base.Params() {
		copy(ps[i].W.Data, p.W.Data)
	}
	return nil
}

// Targets returns the positions of c's ids that the log's loss scores at
// trainer.Run's positions pos, whose bytes BitsPerNat counts for the log's
// columns, in a report and in the studio: pos itself, or on a chat corpus,
// whose positions are batches (D9 of tasks/12-finetune.md), the reply targets
// of the batches pos, in order: each the index in c.IDs of an id of weight 1
// by chat.Template.AppendWeights without all, a reply's id or its <|end|>,
// which batched.Loss scores.
//
// Panics on a chat corpus for a position that is not one of its batches.
func (c *Corpus) Targets(pos []int) []int {
	if c.Chat == nil {
		return pos
	}
	var targets []int
	var w []float32
	for _, b := range pos {
		for _, s := range c.Chat.Batches[b] {
			w = c.Chat.Template.AppendWeights(w[:0], c.IDs[s.Lo:s.Hi], false)
			for r, v := range w {
				if v > 0 {
					targets = append(targets, s.Lo+r+1)
				}
			}
		}
	}
	return targets
}

// chatBits is BitsPerNat on a chat corpus: the template's tokens are no text,
// so the losses of the positions pos count, and their bytes do not (D12 of
// tasks/12-finetune.md). So the mean loss over a reply's ids and its <|end|> is
// read in bits per byte of the reply's text, the stop's loss charged to it.
func (c *Corpus) chatBits(pos []int) float64 {
	text := slices.DeleteFunc(slices.Clone(pos), func(p int) bool { return c.Chat.Template.Special(c.IDs[p]) })
	bits, err := tokenizer.BitsPerByte(c.Tok, c.IDs, text, 1)
	if err != nil {
		panic("recipe: BitsPerNat: " + err.Error()) // it cannot be: c's ids are of c's vocabulary
	}
	return bits * float64(len(pos)) / float64(len(text))
}

// describeChat writes what a report says of a chat corpus before training, in
// the place of a text's lines (D10 of tasks/12-finetune.md): its tokens and
// conversations, the split by conversation and what the cut to T + 1 ids drops
// of each part, the batches of each part and their pads, and the loss. A chat
// corpus has no counted bigram, whose V² table at GPT-2's V would take 20 GB.
func (c *Corpus) describeChat(out *cli.Printer, r Recipe) {
	ch, v := c.Chat, float64(c.Tok.Size())
	out.Printf("%s: %d %ss in %d conversations, V = %d distinct (ln V = %.4f nats)\n", c.Name, len(c.IDs), c.Unit, len(c.Starts), c.Tok.Size(), math.Log(v))
	part := func(i int) int { return len(ch.Parts[i]) + ch.Dropped[i] }
	out.Printf("split by conversations: train %d, val %d, test %d; cut to their whole exchanges in T + 1 = %d ids, which drops %d, %d and %d whose first exchange is longer\n",
		part(0), part(1), part(2), r.Context+1, ch.Dropped[0], ch.Dropped[1], ch.Dropped[2])
	all := make([]int, len(ch.Batches))
	for b := range all {
		all[b] = b
	}
	ids, rows := ch.padded(all)
	out.Printf("batches of at most %d padded ids: train %d, val %d, %.1f%% of their ids pads\n",
		r.Budget, ch.TrainBatches, len(ch.Batches)-ch.TrainBatches, 100*float64(ids-rows)/float64(ids))
	loss := "the replies' ids and their <|end|>"
	if r.PromptLoss {
		loss = "every id but the pads (prompt-loss), the log's on the replies' ids and their <|end|>"
	}
	out.Printf("loss on %s; bits per byte of the replies' text\n", loss)
}
