package gpt2

import (
	"math"
	"slices"
	"sync"
	"testing"
	"time"

	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/gpu"
	"tolk/internal/gpu/gputest"
	"tolk/internal/nn"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
)

// GPT-2 on the GPU (step 6 of tasks/10b-gpu.md), against GPT-2 on the CPU,
// within derivation 6's noise floor, which the CPU measures first.

// onGPU is the GPU's model over the package's GPT-2 (realGPT2), made once.
// NewModel moves the weights into the GPU's buffers, where the CPU's tests
// read them too, to the same bits (D8). It is never released, as the package
// keeps its GPT-2.
var onGPU struct {
	once sync.Once
	g    *gpu.Model
	err  error
}

// realGPU returns GPT-2 on the GPU and on the CPU, over the same weights, and
// its tokenizer, or skips t without the files or a GPU (D3).
func realGPU(t *testing.T) (*gpu.Model, *gpt.Model, *tokenizer.BPE) {
	t.Helper()
	m, tok := realGPT2(t)
	ctx := gputest.Context(t)
	onGPU.once.Do(func() { onGPU.g, onGPU.err = gpu.NewModel(ctx, m) })
	if onGPU.err != nil {
		t.Fatal(onGPU.err)
	}
	return onGPU.g, m, tok
}

// floorSeed is the seed of the directions in which the floor nudges GPT-2's
// weights.
const floorSeed = 6

// weights are pointers to the W.Data of every parameter of m, the slices
// that testutil.Floor swaps for their nudged copies.
func weights(m *gpt.Model) []*[]float32 {
	var ws []*[]float32
	for _, p := range m.Params() {
		ws = append(ws, &p.W.Data)
	}
	return ws
}

// nudging is a Scorer over a CPU model that also measures derivation 6's
// floor of the logits it gives (tasks/10b-gpu.md): each LogitsAt runs twice,
// by testutil.Floor, with the weights as they are and nudged, and keeps the
// largest Δ. It returns the logits of the weights as they are, its own copy.
type nudging struct {
	m      *gpt.Model
	ws     []*[]float32
	nudged [][]float32
	delta  float64
}

func (n *nudging) Shape() gpt.Config { return n.m.Config }

func (n *nudging) LogitsAt(ids []uint16, t int, rows []int) *tensor.Tensor {
	z, d := testutil.Floor(n.ws, n.nudged, func() []float32 { return n.m.LogitsAt(ids, t, rows).Data })
	if testutil.Larger(d, n.delta) {
		n.delta = d
	}
	return tensor.FromSlice(z, len(rows), n.m.Config.V)
}

// top2 returns the index of the largest entry of row, the first on a tie, and
// its lead over the second largest, in float64: a greedy decoding's margin.
func top2(row []float32) (best int, lead float64) {
	best = slices.Index(row, slices.Max(row))
	second := math.Inf(-1)
	for j, x := range row {
		if j != best {
			second = max(second, float64(x))
		}
	}
	return best, float64(row[best]) - second
}

// TestGPT2GreedyGPU: the post's greedy text on the GPU (step 6), byte for
// byte, by Forward over the growing window, since every margin of the CPU
// lies above 2·10·Δ (derivation 6). The CPU decodes the post's 40 ids first,
// and its floor is measured on the window of the prompt and the first 39 of
// them, whose rows after the prompt are the rows that pick each id: Δ of
// those 40 rows' logits, and each row's margin, the top logit minus the
// second, logged against 20·Δ. The GPU's last row of each window lies within
// 10·Δ of the CPU's row. Skips without the files or a GPU.
func TestGPT2GreedyGPU(t *testing.T) {
	g, m, tok := realGPU(t)
	ids, err := tok.Encode(postPrompt)
	if err != nil {
		t.Fatal(err)
	}
	prompt, greedy := dataset.Uint16s(ids), &nn.Sampler{Temp: 0, TopP: 1}
	cpu := nn.Take(m.Generate(tensor.NewRNG(1), prompt, greedy), 40)
	window := append(slices.Clone(prompt), cpu[:39]...)
	rows := testutil.Span(len(prompt)-1, len(window))
	start := time.Now()
	ws := weights(m)
	z, delta := testutil.Floor(ws, testutil.Nudged(ws, floorSeed), func() []float32 { return m.LogitsAt(window, len(window), rows).Data })
	t.Logf("the floor of the post's 40 rows: Δ = %.3g, so 10·Δ = %.3g and 20·Δ = %.3g (%v)",
		delta, 10*delta, 20*delta, time.Since(start).Round(time.Millisecond))
	v, least := m.Config.V, math.Inf(1)
	for k := range rows {
		best, lead := top2(z[k*v : (k+1)*v])
		if best != int(cpu[k]) {
			t.Fatalf("id %d: the CPU's argmax %d is not the id %d it decoded", k+1, best, cpu[k])
		}
		least = min(least, lead)
		t.Logf("id %2d: margin %8.4f, %.0f times 20·Δ", k+1, lead, lead/(20*delta))
	}
	t.Logf("the least margin %.4f is %.0f times 20·Δ", least, least/(20*delta))
	if !(least > 20*delta) {
		t.Logf("a margin within 20·Δ: the GPU may pick another id there (derivation 6)")
	}

	start = time.Now()
	text, worst := slices.Clone(prompt), 0.0
	for k := range 40 {
		z1 := g.Forward(text, len(text)).Data
		last := z1[(len(text)-1)*v:]
		if slices.Equal(text, window[:len(text)]) { // the CPU's window so far
			worst = max(worst, testutil.MaxDiff(last, z[k*v:(k+1)*v]))
		}
		best, _ := top2(last)
		text = append(text, uint16(best))
	}
	took := time.Since(start)
	got, err := tok.Decode(dataset.Ints(text))
	if err != nil || got != postText {
		t.Errorf("the GPU's greedy text: %q, %v;\nwant %q", got, err, postText)
	}
	t.Logf("the GPU: 40 ids by Forward over the growing window in %v; the largest error of a row is %.3g, %.3f of 10·Δ",
		took.Round(time.Millisecond), worst, worst/(10*delta))
	if !(worst <= 10*delta) {
		t.Errorf("a row of the GPU %.3g from the CPU's, past 10·Δ = %.3g", worst, 10*delta)
	}
}

// TestLAMBADAGPU: LAMBADA on the GPU (step 6) within derivation 6's count
// and bound. The CPU scores all 5,153 passages first, through nudging, which
// measures Δ on every target row they read and gives each passage's verdict
// and margin: the passages within 20·Δ may change their verdict, and only
// they. n̄ is the mean length of a target, in ids, so the perplexity may move
// by a factor within exp(±20·Δ·n̄). Two passes of the CPU, about 8 minutes,
// and the GPU's. Skips without GPT-2's files or LAMBADA's.
//
//	LLM_LONG=1 go test -v -timeout 0 -run 'TestLAMBADAGPU$' ./internal/gpt2
func TestLAMBADAGPU(t *testing.T) {
	testutil.LongExperiment(t)
	m, tok, ps := realLAMBADA(t)
	eot, _ := tok.Special(tokenizer.EndOfText)
	targets := 0
	for _, p := range ps {
		targets += len(p.IDs) - p.Context
	}
	mean := float64(targets) / float64(len(ps))
	ws := weights(m)
	n := &nudging{m: m, ws: ws, nudged: testutil.Nudged(ws, floorSeed)} // 0.5 GB of nudged weights
	start := time.Now()
	cpu := ScoreLAMBADA(n, ps, uint16(eot))
	correct, ppl := Metrics(cpu)
	near := 0
	for _, s := range cpu {
		if !(s.Margin > 20*n.delta) {
			near++
		}
	}
	t.Logf("the CPU: %d correct, perplexity %.4f, in %v with the nudged pass", correct, ppl, time.Since(start).Round(time.Second))
	t.Logf("the floor of %d target rows: Δ = %.3g, so 20·Δ = %.3g; %d passages within 20·Δ; n̄ = %.4f ids a target, so the perplexity within ×exp(±%.3g)",
		targets, n.delta, 20*n.delta, near, mean, 20*n.delta*mean)

	g, _, _ := realGPU(t)
	start = time.Now()
	got := ScoreLAMBADA(g, ps, uint16(eot))
	took := time.Since(start)
	gpuCorrect, gpuPPL := Metrics(got)
	turned := 0
	for k, s := range got {
		lp := 20 * n.delta * float64(len(ps[k].IDs)-ps[k].Context) // the NLL's bound: 20·Δ an id
		if !(math.Abs(s.NLL-cpu[k].NLL) <= lp) {
			t.Errorf("passage %d: the GPU's NLL %.6f, the CPU's %.6f, past 20·Δ an id = %.3g", k, s.NLL, cpu[k].NLL, lp)
		}
		if s.Correct != cpu[k].Correct {
			turned++
			t.Logf("passage %d turned: the CPU's margin %.4g, %.2f of 20·Δ", k, cpu[k].Margin, cpu[k].Margin/(20*n.delta))
			if cpu[k].Margin > 20*n.delta {
				t.Errorf("passage %d turned with a margin past 20·Δ", k)
			}
		}
	}
	bound := math.Exp(20 * n.delta * mean)
	t.Logf("the GPU: %d correct, perplexity %.4f, %d passages turned; in %v, %.0f ids a second",
		gpuCorrect, gpuPPL, turned, took.Round(time.Millisecond), float64(targets+contexts(ps))/took.Seconds())
	if !(math.Abs(float64(gpuCorrect-correct)) <= float64(near)) || !(gpuPPL <= ppl*bound && gpuPPL >= ppl/bound) {
		t.Errorf("want %d ± %d correct and a perplexity within %.4f × exp(±%.3g)", correct, near, ppl, 20*n.delta*mean)
	}
}

// contexts is the ids of the passages' contexts.
func contexts(ps []Passage) int {
	n := 0
	for _, p := range ps {
		n += p.Context
	}
	return n
}

// TestGPT2PaddedBatchGPU is TestGPT2PaddedBatch on the GPU: each passage
// scores to its own bits in any batch, whatever the pad, which needs that no
// kernel's order of sums depends on the padded length (step 6). Skips without
// the files or a GPU.
func TestGPT2PaddedBatchGPU(t *testing.T) {
	_, tok, all := realLAMBADA(t)
	g, _, _ := realGPU(t)
	paddedBatch(t, g, tok, all)
}

// TestGPT2EvalCostGPU is TestGPT2EvalCost on the GPU (step 6): GPT-2 scores
// Tiny Shakespeare's val by LossesAt at S = 512, in the same batches, against
// phase 10's 351–352 ids a second at 2.62 GB and its 4.1135 nats an id. D14's
// bar is 1,053 ids a second. The peak is the process's, so it runs alone.
// Skips without GPT-2's files, the corpus or a GPU.
//
// On a device with memory of its own LossesAt uploads the weights once,
// before its first pass (D9 of tasks/12b-cuda.md; step 7 there, after an
// upload a pass took 55% of this scoring on the T4). So it also logs the
// scoring's passes; the time of a pass of one id, best of three, which is
// little more than an upload of the weights and a pass's launches, and its
// share of the scoring; and the device's memory that the model holds
// (Model.Held), the card's peak. Phase 10b's M3 scored 2,377 ids a second.
//
//	LLM_LONG=1 go test -v -run 'TestGPT2EvalCostGPU$' ./internal/gpt2
func TestGPT2EvalCostGPU(t *testing.T) {
	testutil.LongExperiment(t)
	_, tok := realGPT2(t)
	loaded := testutil.MaxRSS(t)
	g, _, _ := realGPU(t)
	ids, val := shakespeareVal(t, tok)
	nats, rate, _ := evalCost(t, tok, ids, val, loaded, func() []float64 { return g.LossesAt(ids, val, evalStride) })
	t.Logf("the CPU's 4.1135 nats an id at phase 10: %+.2g apart; %.1f times its 351 ids a second", nats-4.1135, rate/351)
	if rate < 1053 {
		t.Logf("D14 of tasks/10b-gpu.md asks for 1,053 ids a second or more")
	}
	var b gpt.Batch
	passes := 0
	for range g.Shape().Batches(&b, ids, val, evalStride) {
		passes++
	}
	one := time.Duration(math.MaxInt64)
	for range 3 {
		start := time.Now()
		g.LogitsAt(ids[:1], 1, nil)
		one = min(one, time.Since(start))
	}
	took := time.Duration(float64(len(val)) / rate * float64(time.Second))
	t.Logf("%d passes, one upload; a pass of one id, its upload and launches, %v, %.1f%% of the scoring; the model holds %.2f GB of %s",
		passes, one.Round(10*time.Microsecond), 100*one.Seconds()/took.Seconds(), float64(g.Held())/1e9, g.Device())
}

// phase10Val is the val of each corpus in bits a byte, as GPT-2 scored it on
// the CPU in TestGPT2Corpora: the table of step 8 of tasks/10-gpt2.md, printed
// to four places, so known to within phase10Rounding.
var phase10Val = map[string]float64{
	"shakespeare":   1.7989,
	"pan-tadeusz":   3.3394,
	"tinystories":   0.8295,
	"polishstories": 3.0994,
}

// phase10Rounding is half the last place of phase10Val.
const phase10Rounding = 5e-5

// floorRows is how many of a val's first positions the CPU scores twice, with
// GPT-2's weights as they are and nudged, for TestGPT2CorporaGPU's floor.
const floorRows = 2048

// TestGPT2CorporaGPU is TestGPT2Corpora's val on the GPU (step 9 of
// tasks/10b-gpu.md): GPT-2 scores the same positions of each corpus, by
// LossesAt at S = 512, in the same batches. The test of each corpus is not
// read: phase 10 has read it once.
//
// Derivation 6's floor is measured on the CPU first, over the first floorRows
// positions of each val: Δ is the largest change of a position's loss when
// every weight moves by one ulp. On those positions every loss of the GPU
// must lie within 10·Δ of the CPU's. If the rest of val's do too, the mean,
// a plain mean of the positions' losses, lies within 10·Δ of the CPU's mean,
// which phase 10 printed to four places, so the GPU's bits a byte must lie
// within 10·Δ·BitsPerNat + phase10Rounding of phase10Val. A sample's Δ is at
// most the whole val's, so the bound is if anything the stricter for it.
// Each corpus logs its floor and the CPU's time for it, the largest error of
// a row against 10·Δ, its val in nats a token and bits a byte against phase
// 10's, and its time and ids a second; the process's peak comes last. A
// corpus without its files is skipped, and the test without a GPU. About 6
// minutes and 4.8 GB:
//
//	LLM_LONG=1 go test -v -timeout 0 -run 'TestGPT2CorporaGPU$' ./internal/gpt2
func TestGPT2CorporaGPU(t *testing.T) {
	testutil.LongExperiment(t)
	g, m, _ := realGPU(t)
	ws := weights(m)
	nudged := testutil.Nudged(ws, floorSeed) // 0.5 GB of nudged weights
	for _, corpus := range corpora {
		t.Run(corpus, func(t *testing.T) {
			c := gpt2Tokens(t, corpus)
			list, held := scored(c, c.Split.Val)
			rows := list[:min(floorRows, len(list))]
			start := time.Now()
			cpu, delta := testutil.Floor(ws, nudged, func() []float64 { return m.LossesAt(c.IDs, rows, evalStride) })
			floorTook := time.Since(start)
			worst := testutil.MaxDiff(g.LossesAt(c.IDs, rows, evalStride), cpu)
			t.Logf("%s: the floor of val's first %d positions: Δ = %.3g, so 10·Δ = %.3g (%v on the CPU); the GPU's largest error of a row %.3g, %.3f of 10·Δ",
				corpus, len(rows), delta, 10*delta, floorTook.Round(time.Second), worst, worst/(10*delta))
			if !(worst <= 10*delta) {
				t.Errorf("a row of the GPU %.3g from the CPU's, past 10·Δ = %.3g", worst, 10*delta)
			}

			start = time.Now()
			losses := g.LossesAt(c.IDs, list, evalStride)
			took := time.Since(start)
			nats, natsSE := c.MeanError(list, losses)
			perNat := c.BitsPerNat(list)
			bpb, want, bound := nats*perNat, phase10Val[corpus], 10*delta*perNat+phase10Rounding
			t.Logf("%s val: %d positions in %s: %.6f nats a token (SE %.4f) = %.6f bits a byte (SE %.4f); phase 10's %.4f, %+.2g apart, %.3f of the bound %.3g; scored in %v, %.0f ids a second",
				corpus, len(list), held, nats, natsSE, bpb, natsSE*perNat, want, bpb-want, math.Abs(bpb-want)/bound, bound,
				took.Round(time.Millisecond), float64(len(list))/took.Seconds())
			if !(math.Abs(bpb-want) <= bound) {
				t.Errorf("%s val: %.6f bits a byte, want phase 10's %.4f within %.3g", corpus, bpb, want, bound)
			}
		})
	}
	t.Logf("the process's peak %.2f GB", float64(testutil.MaxRSS(t))/1e9)
}
