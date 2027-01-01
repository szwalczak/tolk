package gpt

import (
	"fmt"
	"iter"
	"slices"

	"tolk/internal/nn"
	"tolk/internal/tensor"
)

// A Cache keeps what the last text run through it left, from one sample to the
// next: the keys and values of its rows in every block, and its ids (D3 and
// derivation 1 of tasks/13-conversation.md). The keys and values of row i
// depend on the ids 0 … i and the weights, and on nothing after it, so a text
// that begins as the last one did needs only the rows after their common
// prefix. A conversation is such a text at every turn: its turns so far, and a
// new question.
//
// No caller says what changed from one text to the next. A new turn, a reply
// drawn again, a turn dropped from the front and a new conversation are each a
// prompt, which the cache compares with the ids it holds. It is an optimization
// alone: whatever ran before, Generate draws the ids that the model's own
// Generate draws from the same prompt.
//
// The head's copy Hᵀ is made once, by NewCache, and again by Reset, rather
// than at each sample: at GPT-2's shape it takes 102 ms, three quarters of the
// wait for the first id of a short prompt (derivation 2 there). It is the
// model's own buffer, which every other pass of the model makes again from the
// same weights, so a score or a sample in between leaves it right.
//
// So the weights must not change under a Cache unless Reset follows: an
// optimizer's step, Grow and Merge change them. Without it the rows held are
// those of the old weights, and nothing tells.
//
// A cache takes 2·L·T·G·d_h float32s, 75.5 MB at GPT-2's shape, allocated by
// NewCache. It runs the model's layers in the model's buffers, so it is not
// for two goroutines at once, nor beside another pass of the model.
type Cache struct {
	m   *Model
	kv  []*nn.KV // one per block, of capacity T, each of the G heads of keys and values of the block's attention
	ids []uint16 // the ids whose rows have run through every block, at most T: every kv holds at least these
}

// NewCache returns a cache of m that holds nothing, and makes Hᵀ, so that the
// first id of the first prompt does not wait for it.
func (m *Model) NewCache() *Cache {
	heads, cols := m.Config.KV()
	c := &Cache{m: m, ids: make([]uint16, 0, m.Config.T)}
	for range m.Blocks {
		c.kv = append(c.kv, nn.NewKV(cols, heads, m.Config.T))
	}
	m.transposeHead()
	return c
}

// Reset makes c hold nothing, and makes Hᵀ again from the weights as they are
// now: what a change of the weights must be followed by. It keeps c's memory.
func (c *Cache) Reset() {
	c.clear()
	c.m.transposeHead()
}

// clear makes c hold nothing, and leaves Hᵀ as it is.
func (c *Cache) clear() {
	for _, kv := range c.kv {
		kv.Reset()
	}
	c.ids = c.ids[:0]
}

// Held returns how many of the last T ids of prompt, those that Generate
// reads, c holds already, so that Generate would not run them: the length of
// their longest common prefix with the ids held, at most one less than their
// number, since the last one always runs. It changes nothing.
func (c *Cache) Held(prompt []uint16) int {
	window, k := c.m.Config.tail(prompt), 0
	for most := min(len(c.ids), len(window)-1); k < most && c.ids[k] == window[k]; {
		k++
	}
	return k
}

// Generate continues the text prompt by ids drawn from the model by s, one at a
// time, for as long as the caller ranges, as Model.Generate does, but running
// only the rows of prompt that c does not hold (Held). When the range ends, c
// holds the prompt and every id drawn but the last, which the caller saw and
// the model did not read.
//
// Contract:
//   - it is Model.Generate for the same prompt, generator and sampler, whatever
//     c ran before: the same ids, each drawn from the same logits, to the bit
//   - at least the last id of the prompt runs, since c keeps no logits. So a
//     prompt that c holds whole, a reply drawn again, costs one row
//   - between two ids, and between two samples, the model may run any pass: a
//     score, a sample, another Cache's, or another range of c, which costs the
//     first the rows that it has replaced
//   - c is right after a range that stopped at any id, and after one that
//     panicked, on an id outside [0, V) for one: an id counts as held once its
//     row has run through every block, and the next prompt cuts each block back
//     to the ids held
//   - a Backward after a range panics until the next Forward
//   - prompt is copied when Generate is called; each id yielded has consumed
//     one value of rng.Float64; and once a range has filled its window and
//     shifted once, an id allocates no tensor, as with Model.Generate
//
// Panics as Model.Generate does.
func (c *Cache) Generate(rng *tensor.RNG, prompt []uint16, s *nn.Sampler) iter.Seq[uint16] {
	mustContinue("Cache.Generate", prompt, s)
	start := slices.Clone(c.m.Config.tail(prompt))
	return func(yield func(uint16) bool) { c.generate(rng, start, s, c.m.Config.shift(), yield) }
}

// tail returns the last min(T, len(ids)) ids of ids, not a copy: the window
// that a sample after ids starts from.
func (c Config) tail(ids []uint16) []uint16 { return ids[max(len(ids)-c.T, 0):] }

// shift returns S, the ids that Generate's window drops when it is full: T/2,
// or 1 at T = 1 (D7 of tasks/09-inference.md).
func (c Config) shift() int { return max(c.T/2, 1) }

// rolls is the shift of generate that rolls the caches (Roll) instead of
// moving the window.
const rolls = 0

// generate is one range of Generate, of Model.Generate and of Roll, after the
// 1 to T ids of start, for an s that passes Check. Each id is drawn from the
// logits of the last row of the window, of which run runs what c does not hold:
// the prompt's new rows at the first id, one row at each later one. A window of
// T ids drops its first shift ids, 1 ≤ shift ≤ T, before the id drawn joins it
// (D7 of tasks/09-inference.md), and since each id left has moved to another
// place, run finds next to nothing of it held. At shift = 1 every window past T
// is Sample's, so its ids are Sample's at any length. At shift = rolls, for a
// model with RoPE, the window drops one id and so does c, whose rows stay at
// their positions (forget), so one row runs (Roll). It draws through one
// nn.Plain for a nil s, as windows does.
func (c *Cache) generate(rng *tensor.RNG, start []uint16, s *nn.Sampler, shift int, yield func(uint16) bool) {
	t := c.m.Config.T
	window := append(make([]uint16, 0, t), start...)
	if s == nil {
		s = nn.Plain()
	}
	for {
		z := c.m.next(c.run(window))
		id := uint16(s.Draw(z.Data, rng.Float64())) // an id below V ≤ dataset.MaxVocab
		if !yield(id) {
			return
		}
		if len(window) == t {
			drop := shift
			if shift == rolls {
				c.forget()
				drop = 1
			}
			window = append(window[:0], window[drop:]...)
		}
		window = append(window, id)
	}
}

// run makes c hold window, 1 to T ids, and returns Y of the rows that it ran
// (r×d), LN_f's tensor: those after the k = Held(window) ids that window shares
// with what c held, r = len(window) − k ≥ 1, the last row among them. Every
// block forgets its rows from k on (nn.KV.Keep) before any new one runs, so
// that a panic on the way leaves c holding the k ids.
func (c *Cache) run(window []uint16) *tensor.Tensor {
	k := c.Held(window)
	for _, kv := range c.kv {
		kv.Keep(k)
	}
	c.ids = c.ids[:k]
	return c.extend(window[k:])
}

// extend runs r ids through the model as the rows after the n₀ that c holds,
// n₀ + r ≤ T, and returns their Y (r×d), LN_f's tensor (D6 of
// tasks/09-inference.md): stream a few rows at a time, with every block's
// Extend and without masks. The embedding adds P[n₀ …], the rows' places in the
// window, or with RoPE each attention turns its rows at their positions in the
// sequence, after those its KV holds: n₀ … until a roll, and past T after it
// (nn.KV.Start). Once they have run, c holds them too. It leaves no Forward to
// go back through (ints), as Attention.Extend does, so Backward panics until the
// next Forward.
func (c *Cache) extend(ids []uint16) *tensor.Tensor {
	m, n0 := c.m, len(c.ids)
	m.pos = m.pos[:0]
	for k := range ids {
		m.pos = append(m.pos, n0+k)
	}
	x := m.embed(m.ints(ids), m.pos)
	for l, b := range m.Blocks {
		x = b.Extend(x, c.kv[l])
	}
	y := m.Norm.Forward(x, true) // a GPT's norms ignore the mode
	c.ids = append(c.ids, ids...)
	return y
}

// forget makes c forget its oldest row, and keep the others at their positions
// (nn.KV.Drop): a roll, which a model with RoPE takes before each id past T.
// What c then holds is a band of attention, not the rows of a window from
// position 0, so only the range of Roll or RollLosses that rolled may go on
// with it: every other starts from a Reset.
func (c *Cache) forget() {
	for _, kv := range c.kv {
		kv.Drop(1)
	}
	c.ids = slices.Delete(c.ids, 0, 1)
}

// restart returns the model's own cache, the one of Generate, Roll and
// RollLosses, holding nothing and with Hᵀ of the weights as they are now. The
// model's first sample makes it.
func (m *Model) restart() *Cache {
	if m.own == nil {
		m.own = m.NewCache()
	} else {
		m.own.Reset()
	}
	return m.own
}

// mustContinue panics, naming the method, unless prompt holds at least one id
// and s passes Check: what Generate and Roll refuse when they are called.
func mustContinue(method string, prompt []uint16, s *nn.Sampler) {
	if len(prompt) == 0 {
		panic("gpt: " + method + ": a prompt of 0 ids, want at least 1")
	}
	if err := s.Check(); err != nil {
		panic(fmt.Sprintf("gpt: %s: %v", method, err))
	}
}
