package gpt2

import (
	"errors"
	"fmt"
	"io/fs"
	"math"
	"runtime"
	"slices"
	"testing"
	"time"

	"tolk/internal/dataset"
	"tolk/internal/recipe"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
)

// evalStride is the stride at which GPT-2 is scored, T/2 (D11 of
// tasks/10-gpt2.md).
const evalStride = 512

// TestGPT2EvalCost is step 6's measurement of done-when 4 of tasks/10-gpt2.md
// (D8): GPT-2 scores the val of Tiny Shakespeare by LossesAt at S = 512, in
// batches of EvalWindows, one window of 1024 since step 6c. The corpus is cut
// into phase 4's chunks, each encoded alone by GPT-2's tokenizer, and val
// holds the positions of the val chunks under SegmentSplit, as D11 will read
// them through recipe.LoadTokens. It logs the ids, the positions and their
// runs, the loss in nats and in bits a byte, the time, ids a second, the
// process's peak resident size after the load and after the scoring, and the
// live heap after it, against done-when 4: 340 ids a second or more under
// 4.5 GB. A run of val shorter than S still costs a window of 1024 rows. The
// peak is the process's, so it runs alone. Skips without GPT-2's files or the
// corpus. About 100 s and 2.6 GB:
//
//	LLM_LONG=1 go test -v -run TestGPT2EvalCost ./internal/gpt2
func TestGPT2EvalCost(t *testing.T) {
	testutil.LongExperiment(t)
	m, tok := realGPT2(t)
	ids, val := shakespeareVal(t, tok)
	_, rate, peak := evalCost(t, tok, ids, val, testutil.MaxRSS(t), func() []float64 { return m.LossesAt(ids, val, evalStride) })
	if rate < 340 || peak >= 4.5e9 {
		t.Logf("done-when 4 of tasks/10-gpt2.md asks for 340 ids a second or more under 4.5 GB")
	}
}

// shakespeareVal returns Tiny Shakespeare in GPT-2's ids, and the positions
// of its val, as TestGPT2EvalCost reads them, and logs their counts.
func shakespeareVal(t *testing.T, tok *tokenizer.BPE) (ids []uint16, val []int) {
	segs, _, _ := testutil.Chunks(t, "shakespeare")
	start := time.Now()
	starts := make([]int, len(segs))
	for c, s := range segs {
		starts[c] = len(ids)
		enc, err := tok.Encode(s)
		if err != nil {
			t.Fatal(err)
		}
		for _, id := range enc {
			ids = append(ids, uint16(id))
		}
	}
	split := dataset.SegmentSplit(starts, len(ids), dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed).From(1)
	val = split.Val.List()
	runs := len(split.Val.Runs())
	t.Logf("Tiny Shakespeare: %d chunks, %d of GPT-2's ids, encoded in %v; val %d positions in %d runs, %.0f a run",
		len(segs), len(ids), time.Since(start).Round(time.Millisecond), len(val), runs, float64(len(val))/float64(runs))
	return ids, val
}

// evalCost is the measurement of TestGPT2EvalCost, by losses, which scores
// the positions val of ids, after a load whose peak resident size was
// loaded. It logs and returns the loss in nats, ids a second and the
// process's peak, and logs the time and the live heap after it.
func evalCost(t *testing.T, tok *tokenizer.BPE, ids []uint16, val []int, loaded int64, losses func() []float64) (nats, rate float64, peak int64) {
	start := time.Now()
	ls := losses()
	took := time.Since(start)
	var sum float64
	for _, l := range ls {
		sum += l
	}
	nats = sum / float64(len(ls))
	bpb, err := tokenizer.BitsPerByte(tok, ids, val, nats)
	if err != nil {
		t.Fatal(err)
	}
	rate, peak = float64(len(val))/took.Seconds(), testutil.MaxRSS(t)
	var heap runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&heap)
	t.Logf("val at S = %d: %.4f nats an id, %.4f bits a byte, perplexity %.2f", evalStride, nats, bpb, math.Exp(nats))
	t.Logf("scored in %v: %.0f ids a second; the process's peak %.2f GB after the load, %.2f GB after the scoring; the live heap after it %.2f GB",
		took.Round(time.Millisecond), rate, float64(loaded)/1e9, float64(peak)/1e9, float64(heap.HeapAlloc)/1e9)
	return nats, rate, peak
}

// TestLAMBADA is step 7's measurement of done-when 3 of tasks/10-gpt2.md (D9):
// GPT-2 scores OpenAI's LAMBADA as lm-eval's lambada_openai does, all 5,153
// passages in batches padded on the right with <|endoftext|>. It logs the
// batches and the rows that the padding adds, the accuracy and the perplexity
// beside lm-eval's 1,678 (0.3256) and 40.0554, the contexts whose ids were not
// a prefix of the whole text's, the time, ids a second and the process's peak
// resident size. It fails outside derivation 6's tolerance, 3 passages and
// 0.01 of perplexity, or for a context that was not a prefix. The peak is the
// process's, so it runs alone. Skips without GPT-2's files or LAMBADA's.
//
//	LLM_LONG=1 go test -v -run 'TestLAMBADA$' ./internal/gpt2
func TestLAMBADA(t *testing.T) {
	testutil.LongExperiment(t)
	m, tok, ps := realLAMBADA(t)
	eot, _ := tok.Special(tokenizer.EndOfText)
	lens := make([]int, len(ps))
	ids, notPrefix := 0, 0
	for k, p := range ps {
		lens[k] = len(p.IDs)
		ids += len(p.IDs)
		if !p.Prefix {
			notPrefix++
		}
	}
	batches := lambadaBatches(lens, m.Config.EvalWindows)
	rows, most, least := 0, 0, math.MaxInt
	for _, b := range batches {
		rows += len(b) * lens[b[len(b)-1]]
		most, least = max(most, len(b)), min(least, len(b))
	}
	t.Logf("%d passages, %d ids; %d batches of %d to %d passages, %d rows with the padding (%.1f%% more)",
		len(ps), ids, len(batches), least, most, rows, 100*float64(rows-ids)/float64(ids))
	t.Logf("the first batch, of the most rows, %d passages of %d ids; then from %d ids down",
		len(batches[0]), lens[batches[0][len(batches[0])-1]], lens[batches[1][len(batches[1])-1]])

	start := time.Now()
	scored := ScoreLAMBADA(m, ps, uint16(eot))
	took := time.Since(start)
	correct, ppl := Metrics(scored)
	t.Logf("accuracy %d of %d (%.4f), perplexity %.4f; lm-eval's 1,678 (0.3256) and 40.0554",
		correct, len(ps), float64(correct)/float64(len(ps)), ppl)
	t.Logf("%d contexts whose ids were not a prefix of the whole text's", notPrefix)
	t.Logf("scored in %v: %.0f ids a second, %.0f rows with the padding; the process's peak %.2f GB",
		took.Round(time.Millisecond), float64(ids)/took.Seconds(), float64(rows)/took.Seconds(), float64(testutil.MaxRSS(t))/1e9)
	if notPrefix > 0 || !(math.Abs(float64(correct-1678)) <= 3) || !(math.Abs(ppl-40.0554) <= 0.01) {
		t.Errorf("want 1,678 ± 3 passages correct and a perplexity of 40.0554 ± 0.01 (derivation 6), every context a prefix")
	}
}

// storySample is the positions of each part of a corpus of stories that
// TestGPT2Corpora scores, whole stories drawn until they hold as many, and
// storySeed the seed of the draw (D11 of tasks/10-gpt2.md).
const (
	storySample = 1 << 18
	storySeed   = 1
)

// TestGPT2Corpora is step 8's measurement of done-when 5 of tasks/10-gpt2.md
// (D11, derivation 8): GPT-2 scores the val and the test of our four corpora,
// in its own tokens as cmd/tokenize -gpt2 writes them, by LossesAt at S = 512.
// The two texts are scored whole; each part of the stories is a sample of
// whole stories, storySample positions or a story more, drawn with storySeed
// (dataset.SampleSegments), since all of TinyStories' val would take two
// hours. Each part logs its positions and the segments they lie in, its bytes
// a token, the mean loss with its standard error by segments
// (recipe.Corpus.MeanError, derivation 10 of tasks/09-inference.md), in nats a
// token and bits a byte, the perplexity a token and a byte, and the time; each
// corpus then logs test − val in bits a byte, with the standard error of the
// two parts together. The process's peak comes last. A corpus without its
// files is skipped. About an hour and 4 GB:
//
//	LLM_LONG=1 go test -v -timeout 0 -run TestGPT2Corpora ./internal/gpt2
func TestGPT2Corpora(t *testing.T) {
	testutil.LongExperiment(t)
	m, _ := realGPT2(t)
	for _, corpus := range corpora {
		t.Run(corpus, func(t *testing.T) {
			c := gpt2Tokens(t, corpus)
			var bpb, se [2]float64
			for i, part := range []struct {
				name string
				pos  dataset.Ranges
			}{{"val", c.Split.Val}, {"test", c.Split.Test}} {
				list, held := scored(c, part.pos)
				start := time.Now()
				losses := m.LossesAt(c.IDs, list, evalStride)
				took := time.Since(start)
				nats, natsSE := c.MeanError(list, losses)
				perNat := c.BitsPerNat(list)
				bpb[i], se[i] = nats*perNat, natsSE*perNat
				t.Logf("%s %s: %d positions in %s, %.3f bytes a token: %.4f nats a token (SE %.4f) = %.4f bits a byte (SE %.4f), perplexity %.2f a token = %.3f a byte; scored in %v, %.0f ids a second",
					corpus, part.name, len(list), held, 1/(math.Ln2*perNat), nats, natsSE, bpb[i], se[i],
					math.Exp(nats), math.Exp2(bpb[i]), took.Round(time.Second), float64(len(list))/took.Seconds())
			}
			diff, diffSE := bpb[1]-bpb[0], math.Hypot(se[0], se[1])
			t.Logf("%s test − val: %+.4f bits a byte, SE %.4f (%+.1f SE)", corpus, diff, diffSE, diff/diffSE)
		})
	}
	t.Logf("the process's peak %.2f GB", float64(testutil.MaxRSS(t))/1e9)
}

// corpora are our four corpora, in the order of TestGPT2Corpora's table.
var corpora = []string{"shakespeare", "pan-tadeusz", "tinystories", "polishstories"}

// gpt2Tokens returns corpus in GPT-2's tokens, as cmd/tokenize -gpt2 writes
// it, or skips t without its files.
func gpt2Tokens(t *testing.T, corpus string) *recipe.Corpus {
	t.Helper()
	c, err := recipe.LoadTokens(testutil.DataDir, corpus, recipe.GPT2Tokens)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// scored returns the positions of the part pos of c that TestGPT2Corpora
// scores (D11 of tasks/10-gpt2.md), ascending, and the segments that hold
// them, as "111 chunks" or "1306 of 13815 stories": in a text all of them, and
// in stories a sample of whole stories, storySample positions or a story
// more, drawn with storySeed (dataset.SampleSegments).
func scored(c *recipe.Corpus, pos dataset.Ranges) (list []int, held string) {
	if !c.Stories {
		list = pos.List()
		return list, fmt.Sprintf("%d chunks", segments(c.Starts, list))
	}
	list = dataset.SampleSegments(pos, c.Starts, storySample, storySeed).List()
	return list, fmt.Sprintf("%d of %d stories", segments(c.Starts, list), segments(c.Starts, pos.List()))
}

// segments returns how many of the segments that starts begins hold a
// position of pos, which ascends.
func segments(starts, pos []int) int {
	n, last := 0, -1
	for _, p := range pos {
		if s, _ := slices.BinarySearch(starts, p+1); s != last {
			n, last = n+1, s
		}
	}
	return n
}
