package gpt2

import (
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"tolk/internal/chat"
	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
)

// The baselines of phase 12's fine-tune (step 8 and D12 of
// tasks/12-finetune.md): what GPT-2 does with val's conversations before it
// is fine-tuned, in the plain template and grown in ours.

// replySampler is D12's setting of a reply drawn, phase 9's: temperature 0.7
// and top-p 0.9.
var replySampler = nn.Sampler{Temp: 0.7, TopP: 0.9}

// replySeed is the seed of the generator of every reply drawn, one of its own
// for each prompt (recipe.PrintContinuations's rule).
const replySeed = 1

// stopPrompts is how many of val's conversations, the first in the token
// file's order, a baseline draws a reply to (D12).
const stopPrompts = 100

// replyTotals are the sums of the replies of a model's Scored (chat.Score)
// that D12 of tasks/12-finetune.md reads.
type replyTotals struct {
	replies, ids, endIDs, bytes int
	text, end, prob             float64 // Σ Text and Σ End in nats, Σ e^(−End)
}

// totalsOf returns the sums of scored, conversation by conversation and
// reply by reply, in order.
func totalsOf(scored [][]chat.Scored) replyTotals {
	var s replyTotals
	for _, conv := range scored {
		for _, r := range conv {
			s.replies++
			s.ids += r.Reply.Text.Hi - r.Reply.Text.Lo
			s.endIDs += r.Reply.End.Hi - r.Reply.End.Lo
			s.bytes += r.Reply.Bytes
			s.text, s.end, s.prob = s.text+r.Text, s.end+r.End, s.prob+math.Exp(-r.End)
		}
	}
	return s
}

// loss returns D6's mean, over the replies' ids and their ends' ids.
func (s replyTotals) loss() float64 { return (s.text + s.end) / float64(s.ids+s.endIDs) }

// bpb returns the bits per byte of the replies' text, without their ends
// (D12): Σ Text / (ln 2 · Σ Bytes).
func (s replyTotals) bpb() float64 { return s.text / (math.Ln2 * float64(s.bytes)) }

// String writes the sums as a line of the log.
func (s replyTotals) String() string {
	return fmt.Sprintf("%d replies, %d ids, %d bytes (%.3f a text id): %.4f nats a target of D6 (%d ends of %d ids), %.4f a text id = %.4f bits a byte; "+
		"the end %.3f nats a reply, P(end) %.3g a reply",
		s.replies, s.ids, s.bytes, float64(s.bytes)/float64(s.ids), s.loss(), s.replies, s.endIDs, s.text/float64(s.ids), s.bpb(),
		s.end/float64(s.replies), s.prob/float64(s.replies))
}

// scoreReplies scores the replies of convs written by f on m, logs their sums
// and the time under name, and returns the sums.
func scoreReplies(t *testing.T, name string, m *gpt.Model, f chat.Format, convs []chat.Conversation) replyTotals {
	start := time.Now()
	s := totalsOf(chat.Score(m, f, convs))
	took := time.Since(start)
	t.Logf("%s: %v; scored in %v, %.0f reply ids a second", name, s, took.Round(time.Second), float64(s.ids+s.endIDs)/took.Seconds())
	return s
}

// lengths writes the median and the 90th percentile of the lengths xs, which
// it sorts (quantile): "median 154, 90% 412", or "-" for none.
func lengths(xs []float64) string {
	if len(xs) == 0 {
		return "-"
	}
	slices.Sort(xs)
	return fmt.Sprintf("median %.0f, 90%% %.0f", quantile(xs, 0.5), quantile(xs, 0.9))
}

// drawReplies draws a reply from m to the first user's turn of each of convs,
// written by f, each with a generator of replySeed of its own and by
// replySampler, until f's end or the window is full (D12); logs how they
// ended and their lengths in ids against the first replies' of the same
// conversations, as f writes them; and writes each prompt and reply to the
// file of name in checkpoints/phase12/step8/.
func drawReplies(t *testing.T, name string, m *gpt.Model, tok *tokenizer.BPE, f chat.Format, convs []chat.Conversation) {
	start := time.Now()
	var (
		out          strings.Builder
		stops        = map[chat.Stop]int{}
		ended, wants []float64 // the lengths of the replies that ended, and of the first replies of all the prompts
		drawn        int
		sampler      = replySampler // its scratch serves every reply; it keeps no other state
	)
	decode := func(ids []uint16) string {
		s, err := tok.Decode(dataset.Ints(ids))
		if err != nil {
			t.Fatal(err)
		}
		return strings.ToValidUTF8(s, "�") // a reply may stop inside a character's bytes
	}
	for k, c := range convs {
		prompt := f.Prompt(c[:1])
		ids, rs := f.Replies(c[:2]) // OASST's turns alternate from the user's, and Cut kept a reply
		want := rs[0].Text.Hi - rs[0].Text.Lo
		wants = append(wants, float64(want))
		reply, stop := chat.Draw(m, f, tensor.NewRNG(replySeed), prompt, m.Config.T-len(prompt), &sampler)
		stops[stop]++
		drawn += len(reply)
		if stop != chat.Open {
			ended = append(ended, float64(len(reply)))
		}
		fmt.Fprintf(&out, "%d. %v after %d ids (the prompt %d ids, the true reply %d)\n%s\n▸%s\n▹%s\n\n",
			k+1, stop, len(reply), len(prompt), want, c[0].Text, decode(reply), decode(ids[rs[0].Text.Lo:rs[0].Text.Hi]))
	}
	took := time.Since(start)
	n := len(convs)
	t.Logf("%s: of %d replies, %d ended (%.0f%%): %d by the end of a turn, %d by %s; %d ran to the window. "+
		"The replies that ended: %s ids; the true first replies of the %d prompts: %s. "+
		"Drawn in %v, %d reply ids, %.1f ms a reply id",
		name, n, n-stops[chat.Open], 100*float64(n-stops[chat.Open])/float64(n), stops[chat.EndOfTurn], stops[chat.EndOfText], tokenizer.EndOfText,
		stops[chat.Open], lengths(ended), n, lengths(wants), took.Round(time.Second), drawn, 1e3*took.Seconds()/float64(max(drawn, 1)))
	dir := filepath.Join(testutil.CheckpointDir, "phase12", "step8")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, name+".txt")
	if err := os.WriteFile(path, []byte(out.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("%s: the prompts, the replies (▸) and the true replies (▹) in %s", name, path)
}

// TestChatBaselines is step 8 of tasks/12-finetune.md: the numbers that the
// fine-tune must beat, measured before it runs (D12), on val's conversations,
// each cut to its whole exchanges that fit GPT-2's window in both templates
// (chat.Cut), so that every model scores the same replies' bytes:
//
//  1. GPT-2 in the plain template: the loss of every reply's ids, of its
//     text in bits per byte, and of its end, "\nUser:"; and the stop rate,
//     a reply drawn to the first user's turn of each of the first 100
//     conversations at one seed until "\nUser:", <|endoftext|> or the full
//     window;
//  2. GPT-2 grown by the chat tokens at the mean (D5) in the plain template,
//     whose rise over 1 derivation 2 bounds by ln(1 + 3/V) a target, which
//     the test checks;
//  3. GPT-2 grown in our template, whose end is <|end|>, with no bound: its
//     inputs differ from the plain template's; and its stop rate, until
//     <|end|> or the full window.
//
// The replies drawn go to checkpoints/phase12/step8/, with their prompts and
// the true replies. The model is a GPT-2 of the test's own, which it grows,
// so it runs alone. Skips without GPT-2's files or the chat corpus's. About
// 50 minutes, 34 of them the grown model's replies, and 5.6 GB:
//
//	LLM_LONG=1 go test -v -timeout 0 -run 'TestChatBaselines$' ./internal/gpt2
func TestChatBaselines(t *testing.T) {
	testutil.LongExperiment(t)
	m, tok, err := Load(testutil.DataDir)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	c, err := recipe.LoadTokens(testutil.DataDir, chat.OASST, recipe.GPT2ChatTokens)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	tmpl, err := chat.NewTemplate(c.Tok.(*tokenizer.BPE))
	if err != nil {
		t.Fatal(err)
	}
	plain, err := chat.NewPlain(tok)
	if err != nil {
		t.Fatal(err)
	}

	_, val, _ := chat.Parts(len(c.Starts))
	convs, shorter, dropped := cutConvs(t, c, tmpl, plain, val, m.Config.T+1)
	t.Logf("val: %d conversations, %d kept, each cut to its whole exchanges in T + 1 = %d ids in both templates; %d of them cut further than in ours alone, %d dropped",
		len(val), len(convs), m.Config.T+1, shorter, dropped)

	gpt2 := scoreReplies(t, "GPT-2, the plain template", m, plain, convs)
	drawReplies(t, "gpt2-plain", m, tok, plain, convs[:stopPrompts])

	k := c.Tok.Size() - m.Config.V
	bound := math.Log1p(float64(k) / float64(m.Config.V)) // derivation 2's ln(1 + k/V)
	m.Grow(k)
	grown := scoreReplies(t, "GPT-2 grown, the plain template", m, plain, convs)
	rise := (grown.text + grown.end - gpt2.text - gpt2.end) / float64(grown.ids+grown.endIDs)
	t.Logf("GPT-2 grown against GPT-2, the plain template: the loss rises by %.3g nats a target, %.3g of derivation 2's bound ln(1 + %d/V) = %.3g",
		rise, rise/bound, k, bound)
	// Each old logit has the same bits in both models, so the rise is ≥ 0 but for
	// the rounding of float64 sums of about 10⁵ nats, some 10⁻¹¹ nats in all.
	if !(rise >= -1e-9 && rise <= bound) {
		t.Errorf("the loss rises by %v nats a target, want 0 to derivation 2's bound %v", rise, bound)
	}
	ours := scoreReplies(t, "GPT-2 grown, our template", m, tmpl, convs)
	t.Logf("our template against the plain one, GPT-2 grown: %+.4f bits a byte of the replies' text", ours.bpb()-grown.bpb())
	drawReplies(t, "gpt2-grown-ours", m, c.Tok.(*tokenizer.BPE), tmpl, convs[:stopPrompts])
	t.Logf("the process's peak %.2f GB", float64(testutil.MaxRSS(t))/1e9)
}
