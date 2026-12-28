package symmetry

import (
	"errors"
	"io/fs"
	"math"
	"path/filepath"
	"slices"
	"strconv"
	"testing"
	"time"

	"tolk/internal/chat"
	"tolk/internal/gpt"
	"tolk/internal/gpt2"
	"tolk/internal/gpu"
	"tolk/internal/gpu/gputest"
	"tolk/internal/nn"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
)

// Step 6 of tasks/12c-symmetry.md on phase 12's models (D10, derivation 10):
// which of the chat template's three rows, <|user|>, <|assistant|> and
// <|end|>, can win. GPT-2 grown by them at the mean of its table, as phase 12's
// fine-tune began, and the fine-tune's final model: where each row is on top
// over val's conversations, and on all of ln_f's ellipsoid by CanWin. The
// weights are read, not trained (D6).

// forwarder is a model's evaluation pass, on the CPU (gpt.Model) or the GPU
// (gpu.Model).
type forwarder interface {
	Forward(ids []uint16, t int) *tensor.Tensor
}

// chatTop is what a model's logits over val's conversations say of one chat
// row: over every position, and over the positions whose target is the row,
// those that a reply's loss weighs (1) and the rest (0).
type chatTop struct {
	all     topCount
	targets [2]topCount
	best    float64 // the largest margin of any position
	conv    int     // and where: the conversation, the row and its target
	row     int
	target  uint16
}

// topCount counts positions, those where the row is on top, and their
// margins' sum.
type topCount struct {
	n, on int
	sum   float64
}

// add counts one position of margin m.
func (c *topCount) add(m float64) {
	c.n++
	c.sum += m
	if m > 0 {
		c.on++
	}
}

// mean returns the margins' mean, NaN for no position.
func (c topCount) mean() float64 { return c.sum / float64(c.n) }

// chatSweep scores every conversation of spans through dev, each a window of
// its own, and returns what each row of rows says (chatTop), and the largest
// distance between a row's logit and the mean of the first v0 logits (the
// grown model's identity, derivation 10).
func chatSweep(dev forwarder, ids []uint16, spans [][2]int, tmpl *chat.Template, rows []uint16, v, v0 int) (tops []chatTop, offMean float64) {
	tops = make([]chatTop, len(rows))
	for k := range tops {
		tops[k].best = math.Inf(-1)
	}
	for c, sp := range spans {
		conv := ids[sp[0]:sp[1]]
		n := len(conv) - 1
		z := dev.Forward(conv[:n], n).Data
		weights := tmpl.AppendWeights(nil, conv, false)
		margins := make([]float64, n*len(rows))
		dists := make([]float64, n)
		tensor.ParallelFor(n, func(r int) {
			row := z[r*v : (r+1)*v]
			top, second, at := math.Inf(-1), math.Inf(-1), -1
			var sum float64
			for j, x := range row {
				if j < v0 {
					sum += float64(x)
				}
				switch {
				case float64(x) > top:
					top, second, at = float64(x), top, j
				case float64(x) > second:
					second = float64(x)
				}
			}
			for k, id := range rows {
				rival := top
				if at == int(id) {
					rival = second
				}
				margins[r*len(rows)+k] = float64(row[id]) - rival
				dists[r] = max(dists[r], math.Abs(float64(row[id])-sum/float64(v0)))
			}
		})
		for r := range n {
			offMean = max(offMean, dists[r])
			for k, id := range rows {
				m := margins[r*len(rows)+k]
				tops[k].all.add(m)
				if conv[r+1] == id {
					tops[k].targets[int(weights[r])].add(m)
				}
				if m > tops[k].best {
					tops[k].best, tops[k].conv, tops[k].row, tops[k].target = m, c, r, conv[r+1]
				}
			}
		}
	}
	return tops, offMean
}

// tokenName returns a token's text, quoted, or the template's name for one
// of its rows.
func tokenName(tok *tokenizer.BPE, rows []uint16, names []string, id int) string {
	if k := slices.Index(rows, uint16(id)); k >= 0 {
		return names[k]
	}
	s, err := tok.Decode([]int{id})
	if err != nil {
		return "id " + strconv.Itoa(id)
	}
	return strconv.Quote(s)
}

// TestCanWin: the chat rows of GPT-2 grown by them, and of phase 12's final
// model.
//
//   - **On val's states.** Every val conversation through the model on the
//     GPU, each row's margin z_k − max_{j≠k} z_j at every position: how often
//     it is on top, its largest margin and where, and at the positions whose
//     target it is. A position where a row is on top is read again on the CPU.
//     For the grown model, how far each new logit lies from the mean of
//     GPT-2's, which derivation 10 says it is.
//   - **On ln_f's ellipsoid.** CanWin for each row: the grown model's first
//     new row against GPT-2's own (the three are the same bits, which the
//     test checks), and λ uniform's bound beside it; each of the final
//     model's three rows against all the others. A U where a row wins is read
//     back through the model in float32 (modelMargin).
//
// Its known answer is the grown model's: no position puts a new row on top,
// each new logit is GPT-2's mean within float32's rounding, and CanWin's
// bound is negative.
func TestCanWin(t *testing.T) {
	testutil.LongExperiment(t)
	start := time.Now()
	x, c, err := recipe.Resume(filepath.Join(testutil.CheckpointDir, "phase12", "final.ckpt"), testutil.DataDir)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	final := x.Model.(*gpt.Model)
	x = nil // the optimizer's state, 1 GB, to the collector
	tmpl, tok := c.Chat.Template, c.Tok.(*tokenizer.BPE)
	grown, _, err := gpt2.Load(testutil.DataDir)
	if err != nil {
		t.Skip(err)
	}
	v0 := grown.Config.V
	grown.Grow(3)
	rows, names := tmpl.Added(), []string{"<|user|>", "<|assistant|>", "<|end|>"}
	var spans [][2]int
	ids := 0
	for _, r := range c.Chat.Parts[1] {
		spans = append(spans, [2]int{r.Lo, r.Hi})
		ids += r.Hi - r.Lo
	}
	t.Logf("loaded in %v: %d val conversations, %d ids; the chat rows %v", time.Since(start).Round(time.Second), len(spans), ids, rows)
	ctx := gputest.OrNil(t)
	for _, mc := range []struct {
		name string
		m    *gpt.Model
	}{{"grown", grown}, {"final", final}} {
		t.Run(mc.name, func(t *testing.T) {
			m := mc.m
			v, d := m.Config.V, m.Config.D
			var dev forwarder = m
			if ctx != nil {
				g, err := gpu.NewModel(ctx, m)
				if err != nil {
					t.Fatal(err)
				}
				defer g.Release()
				dev = g
			}
			begin := time.Now()
			tops, offMean := chatSweep(dev, c.IDs, spans, tmpl, rows, v, v0)
			t.Logf("val's states in %v", time.Since(begin).Round(time.Second))
			for k, top := range tops {
				t.Logf("%s %-13s on top at %d of %d positions, margin %+.3f on average; the largest %+.4f at conversation %d, row %d, before %s",
					mc.name, names[k], top.all.on, top.all.n, top.all.mean(), top.best, top.conv, top.row, tokenName(tok, rows, names, int(top.target)))
				for w, tc := range top.targets {
					if tc.n > 0 {
						t.Logf("    where it is the target, weight %d: on top at %d of %d, margin %+.3f on average", w, tc.on, tc.n, tc.mean())
					}
				}
				if top.best > 0 {
					sp := spans[top.conv]
					conv := c.IDs[sp[0]:sp[1]]
					z := m.LogitsAt(conv[:len(conv)-1], len(conv)-1, []int{top.row}).Data
					if at := argmax(z); at != int(rows[k]) {
						t.Errorf("%s: on the CPU, %s is on top at conversation %d, row %d, not %s", mc.name, tokenName(tok, rows, names, at), top.conv, top.row, names[k])
					}
				}
			}
			ln := m.Norm.(*nn.LayerNorm)
			table := m.Head.W.Data
			if mc.name == "grown" {
				t.Logf("grown: each new logit within %.3g of GPT-2's mean logit", offMean)
				for k, top := range tops {
					if !(top.best < 0) {
						t.Errorf("grown: %s on top at some position of val, margin %.4g", names[k], top.best)
					}
				}
				if !(offMean <= 1e-3) {
					t.Errorf("grown: a new logit %.3g from GPT-2's mean, want within 10⁻³", offMean)
				}
				first := table[v0*d : (v0+1)*d]
				if !slices.Equal(table[(v0+1)*d:(v0+2)*d], first) || !slices.Equal(table[(v0+2)*d:(v0+3)*d], first) {
					t.Fatal("grown: the three new rows are not the same bits")
				}
				uniform := make([]float64, v0)
				for j := range uniform {
					uniform[j] = 1 / float64(v0)
				}
				g := newWinProblem(table[:(v0+1)*d], v0+1, d, v0, ln.Gain.W.Data, ln.Bias.W.Data).bound(uniform)
				t.Logf("grown: λ uniform over GPT-2's rows bounds the margin by %+.3g on all of E (derivation 10, the mean rounded to float32)", g)
				win := canWinReport(t, mc.name, m, table[:(v0+1)*d], v0+1, v0, tok, rows, names)
				if !win.Never() {
					t.Errorf("grown: bound %.4g, want it negative", win.Bound)
				}
				return
			}
			for _, id := range rows {
				canWinReport(t, mc.name, m, table, v, int(id), tok, rows, names)
			}
		})
	}
	t.Logf("in all %v", time.Since(start).Round(time.Second))
}

// canWinReport runs CanWin on row i of table (v rows of m's d), logs its
// answer and its λ's heaviest rows, and reads a U where the row wins back
// through m (modelMargin): the row must be on top there, unless its margin is
// within float32's rounding.
func canWinReport(t *testing.T, name string, m *gpt.Model, table []float32, v, i int, tok *tokenizer.BPE, rows []uint16, names []string) Win {
	t.Helper()
	ln := m.Norm.(*nn.LayerNorm)
	d := m.Config.D
	begin := time.Now()
	win := CanWin(table, v, d, i, ln.Gain.W.Data, ln.Bias.W.Data)
	who := tokenName(tok, rows, names, i)
	t.Logf("%s %-13s margin %+.4f, bound %+.4f (wins %v, never %v), ‖U‖/√d %.6f, %d passes in %v", name, who, win.Margin, win.Bound, win.Wins(), win.Never(), norm(win.U)/math.Sqrt(float64(d)), win.Passes, time.Since(begin).Round(100*time.Millisecond))
	for _, w := range win.Lambda[:min(6, len(win.Lambda))] {
		t.Logf("    λ %.4f on %s", w.Weight, tokenName(tok, rows, names, w.Row))
	}
	if win.Wins() {
		got, top, tol := modelMargin(m, win.U, i)
		t.Logf("    through the model in float32: margin %+.4f, %s on top (rounding %.2g)", got, tokenName(tok, rows, names, top), tol)
		if win.Margin > tol && top != i {
			t.Errorf("%s %s: margin %.4g at U, but %s on top there in float32", name, who, win.Margin, tokenName(tok, rows, names, top))
		}
	}
	if !(win.Margin <= win.Bound) {
		t.Errorf("%s %s: margin %.6g above bound %.6g", name, who, win.Margin, win.Bound)
	}
	return win
}
