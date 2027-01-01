package gpt2

import (
	"slices"
	"testing"
	"time"

	"tolk/internal/chat"
	"tolk/internal/gpt"
	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
)

// Conversations with phase 12's final model (tasks/13-conversation.md).

// sixQuestions is a conversation on two subjects, whose later questions need
// what was said before. Their first tokens all differ, so a prompt that drops
// an exchange shares two ids with the one before it (derivation 1 of
// tasks/13-conversation.md).
var sixQuestions = []string{
	"What is a volcano?", "Why does it erupt?", "Name three famous ones.",
	"How do I cook rice?", "Can I add vegetables to it?", "Thank you!",
}

// exchange is a question and its reply as a conversation drew it: the seed, the
// prompt, the turns that it leaves out, the ids of it that the cache held, and
// the two turns kept.
type exchange struct {
	seed          uint64
	prompt        []uint16
	dropped, held int
	asked, said   chat.Said
}

// pickedSampler is the setting of every conversation: τ = 1 and top-p 0.95, the
// pick of phase 12's sweep (TestFinalSampler).
var pickedSampler = nn.Sampler{Temp: 1, TopP: 0.95}

// converse returns the exchanges of a conversation with m in tmpl, one to each
// of questions, within the limits l. Its replies are drawn through one cache, by
// a Sampler of its own at the setting s, reply j = 0, 1, … with seed + j, as
// cmd/sample -talk draws them. It returns the error of a question that the
// conversation refuses.
func converse(m *gpt.Model, tmpl *chat.Template, l chat.Limits, questions []string, s nn.Sampler, seed uint64) ([]exchange, error) {
	talk, cache, sampler := chat.NewTalk(tmpl, l), m.NewCache(), setting(s)
	var xs []exchange
	for _, q := range questions {
		if err := talk.Ask(q); err != nil {
			return nil, err
		}
		x := exchange{seed: seed}
		x.prompt, x.dropped = talk.Prompt()
		x.held = cache.Held(x.prompt)
		for range talk.Reply(cache, tensor.NewRNG(seed), &sampler) {
		}
		turns := talk.Turns()
		x.asked, x.said = turns[len(turns)-2], turns[len(turns)-1]
		xs = append(xs, x)
		seed++
	}
	return xs, nil
}

// redrawn returns the ids that x's seed draws by the setting s from Forward's
// logits over x's prompt and the ids of its reply, one pass of m over the whole
// text that reads no cache: an id for each of the reply's, and the one after
// them, which ended it, or which the full window left undrawn.
func redrawn(m *gpt.Model, x exchange, s nn.Sampler) []uint16 {
	text := slices.Concat(x.prompt, x.said.IDs)
	z, v, rng, sampler := m.Forward(text, len(text)).Data, m.Config.V, tensor.NewRNG(x.seed), setting(s)
	var ids []uint16
	for i := len(x.prompt) - 1; i < len(text); i++ {
		ids = append(ids, uint16(sampler.Draw(z[i*v:(i+1)*v], rng.Float64())))
	}
	return ids
}

// TestFinalTalk is done-when 1 of tasks/13-conversation.md on the final model:
// the replies of a conversation of six questions, drawn through a cache kept
// from the first to the last, are at three seeds, id for id, those recomputed
// from the whole conversation (redrawn), and each ends at the token that ended
// it. By pickedSampler.
//
// The cache did keep the turns (derivation 1 there): a prompt that leaves out no
// more than the last one runs q + 4 rows for a question of q ids, whatever was
// said before, and one that drops an exchange holds two ids. The conversations
// must have prompts of both kinds.
//
// Copies of the model draw the three conversations at once, and then one checks
// them. Skips without the checkpoint or the data. About 90 seconds and 8.5 GB:
//
//	LLM_LONG=1 go test -v -run 'TestFinalTalk$' ./internal/gpt2
func TestFinalTalk(t *testing.T) {
	testutil.LongExperiment(t)
	f := loadFinal(t)
	start := time.Now()
	talks := make([][]exchange, 3)
	onCopies(copies(f.m, len(talks)), len(talks), func(m *gpt.Model, k int) {
		var err error
		if talks[k], err = converse(m, f.tmpl, chat.LimitsOf(m.Config.T), sixQuestions, pickedSampler, uint64(k+1)); err != nil {
			t.Errorf("conversation %d: %v", k+1, err)
		}
	})
	drew := time.Since(start)

	start = time.Now()
	enders := map[chat.Stop][]string{
		chat.EndOfTurn: {tokenizer.End}, chat.EndOfText: {tokenizer.EndOfText}, chat.RoleToken: {tokenizer.User, tokenizer.Assistant},
	}
	kept, cut, drawn := 0, 0, 0
	for k, xs := range talks {
		for j, x := range xs {
			t.Logf("conversation %d, seed %d: a prompt of %4d ids, %4d held, %d turns left out; a reply of %4d ids, %v",
				k+1, x.seed, len(x.prompt), x.held, x.dropped, len(x.said.IDs), x.said.End)
			held := 0
			switch {
			case j == 0:
			case x.dropped > xs[j-1].dropped:
				held, cut = 2, cut+1
			default:
				held, kept = len(x.prompt)-len(x.asked.IDs)-4, kept+1
			}
			if x.held != held {
				t.Errorf("conversation %d, reply %d: the cache held %d of the prompt's %d ids, want %d", k+1, j+1, x.held, len(x.prompt), held)
			}
			n := len(x.said.IDs)
			ids := redrawn(f.m, x, pickedSampler)
			if !slices.Equal(ids[:n], x.said.IDs) {
				t.Errorf("conversation %d, reply %d: through the cache\n%v\nrecomputed\n%v", k+1, j+1, x.said.IDs, ids[:n])
			}
			if name, err := f.tok.Decode([]int{int(ids[n])}); x.said.End != chat.Open && (err != nil || !slices.Contains(enders[x.said.End], name)) {
				t.Errorf("conversation %d, reply %d: it ended by %v, and recomputed by %q, %v", k+1, j+1, x.said.End, name, err)
			}
			drawn += n
		}
	}
	t.Logf("%d ids drawn in %v, and recomputed in %v; %d prompts kept all that the last one had, and %d dropped an exchange",
		drawn, drew.Round(time.Millisecond), time.Since(start).Round(time.Millisecond), kept, cut)
	if kept == 0 || cut == 0 {
		t.Error("the test needs prompts of both kinds")
	}
}
