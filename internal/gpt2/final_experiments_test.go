package gpt2

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"tolk/internal/chat"
	"tolk/internal/cli"
	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/gpu"
	"tolk/internal/gpu/gputest"
	"tolk/internal/nn"
	"tolk/internal/recipe"
	"tolk/internal/scaling"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/tokenizer"
	"tolk/internal/trainer"
)

// The final model of phase 12's fine-tune (step 10 of tasks/12-finetune.md):
// D11's winning run, copied to checkpoints/phase12/final.ckpt and read back,
// against GPT-2 in the plain template (D12, derivation 11). Its replies, their
// blind file, its key and the grades go to checkpoints/phase12/final/.

var (
	// finalCkpt is the final model's checkpoint, the model of phases 13 to
	// 15: rate/lr3e-05.ckpt of step 9, its second epoch.
	finalCkpt = filepath.Join(testutil.CheckpointDir, "phase12", "final.ckpt")
	// finalDir holds step 10's replies, the blind file, its key and grades.
	finalDir = filepath.Join(testutil.CheckpointDir, "phase12", "final")
)

// drawWorkers is how many copies of a model draw replies at once. Each step
// runs on every core, and three copies of GPT-2 drew at 13.1 ms an id in all,
// against one copy's 20.2 (step 9 of tasks/10-gpt2.md).
const drawWorkers = 3

// final is the final model read back, with what step 10 reads of its run.
type final struct {
	m    *gpt.Model
	c    *recipe.Corpus // the chat corpus oasst, its conversations as the run cut them (c.Chat)
	tmpl *chat.Template
	tok  *tokenizer.BPE // GPT-2's with the chat tokens
	r    recipe.Recipe
	at   *trainer.State // the run's state at the checkpoint: its step and its log
}

// loadFinal returns the final model, read from finalCkpt by recipe.Resume, or
// skips t without the checkpoint or the data. Its optimizer's state, 1 GB, is
// left to the collector.
func loadFinal(t *testing.T) *final {
	t.Helper()
	x, c, err := recipe.Resume(finalCkpt, testutil.DataDir)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	return &final{m: x.Model.(*gpt.Model), c: c, tmpl: c.Chat.Template, tok: c.Tok.(*tokenizer.BPE), r: x.Recipe, at: x.TC.From}
}

// prompt is a user's turn that a model replies to, and the true first reply
// to it, its text and its text's ids in our template, where there is one.
type prompt struct {
	user, reply string
	replyIDs    int
}

// decoded returns the conversations spans of c's ids, as tmpl decodes them. It
// fails t for one that does not decode.
func decoded(t *testing.T, c *recipe.Corpus, tmpl *chat.Template, spans []dataset.Range) []chat.Conversation {
	t.Helper()
	convs := make([]chat.Conversation, len(spans))
	for k, span := range spans {
		var err error
		if convs[k], err = tmpl.Decode(c.IDs[span.Lo:span.Hi]); err != nil {
			t.Fatal(err)
		}
	}
	return convs
}

// firstTurns returns the first user's turn and the true reply to it of each
// of the conversations spans of c's ids (decoded). It fails t for a
// conversation that does not start with an exchange (the run's cut keeps one).
func firstTurns(t *testing.T, c *recipe.Corpus, tmpl *chat.Template, spans []dataset.Range) []prompt {
	t.Helper()
	ps := make([]prompt, len(spans))
	for k, conv := range decoded(t, c, tmpl, spans) {
		if len(conv) < 2 || conv[0].Role != chat.User || conv[1].Role != chat.Assistant {
			t.Fatalf("conversation %d does not start with an exchange", k)
		}
		_, rs := tmpl.Replies(conv[:2])
		ps[k] = prompt{user: conv[0].Text, reply: conv[1].Text, replyIDs: rs[0].Text.Hi - rs[0].Text.Lo}
	}
	return ps
}

// task is a reply to draw: the index of its prompt in a list, its
// generator's seed, and the ids of the prompt as a format writes it.
type task struct {
	prompt int
	seed   uint64
	ids    []uint16
}

// tasksOf returns a task for each of ps and each of seeds, the prompts in
// order and each one's seeds in order, its ids the user's turn alone as f
// writes it for a reply (f.Prompt).
func tasksOf(f chat.Format, ps []prompt, seeds []uint64) []task {
	var ts []task
	for k, p := range ps {
		ids := f.Prompt(chat.Conversation{{Role: chat.User, Text: p.user}})
		for _, s := range seeds {
			ts = append(ts, task{prompt: k, seed: s, ids: ids})
		}
	}
	return ts
}

// copies returns m and n − 1 copies of it, each gpt.New's model of m's config
// with m's weights, so that each draws on buffers of its own; gpt2.Load
// builds GPT-2 the same way.
func copies(m *gpt.Model, n int) []*gpt.Model {
	ms, src := []*gpt.Model{m}, m.Params()
	for range n - 1 {
		c := gpt.New(m.Config, tensor.NewRNG(1))
		for i, p := range c.Params() {
			copy(p.W.Data, src[i].W.Data)
		}
		ms = append(ms, c)
	}
	return ms
}

// drawn is a reply drawn: its ids without its end, and how it ended.
type drawn struct {
	ids  []uint16
	stop chat.Stop
}

// setting returns a new Sampler of s's setting, its τ, top-k and top-p,
// without the scratch that s keeps from one draw to the next, which two
// goroutines cannot share and a file need not hold.
func setting(s nn.Sampler) nn.Sampler { return nn.Sampler{Temp: s.Temp, TopK: s.TopK, TopP: s.TopP} }

// onCopies calls do(m, i) once for each i of 0 … n−1, in the order of i, on the
// models ms at once, copies of one model (copies), each one call at a time. It
// returns when every call has.
func onCopies(ms []*gpt.Model, n int, do func(m *gpt.Model, i int)) {
	next := make(chan int)
	var wg sync.WaitGroup
	for _, m := range ms {
		wg.Go(func() {
			for i := range next {
				do(m, i)
			}
		})
	}
	for i := range n {
		next <- i
	}
	close(next)
	wg.Wait()
}

// drawAll returns the reply to each of tasks by chat.Draw: from its prompt,
// with a generator of its seed and a Sampler of its own at the setting s
// (setting), until f's end or the full window. The models ms, copies of one
// model, draw at once (onCopies).
//
// Contract: the replies are those of one model drawing the tasks in order, to
// the bit: a draw reads its own generator and its model's weights, and the
// bits of a step do not depend on the workers of its loops (phase 8).
func drawAll(ms []*gpt.Model, f chat.Format, tasks []task, s nn.Sampler) []drawn {
	out := make([]drawn, len(tasks))
	onCopies(ms, len(tasks), func(m *gpt.Model, i int) {
		sampler := setting(s)
		ids, stop := chat.Draw(m, f, tensor.NewRNG(tasks[i].seed), tasks[i].ids, m.Config.T-len(tasks[i].ids), &sampler)
		out[i] = drawn{ids, stop}
	})
	return out
}

// speaker is a model in its template, as step 10 draws its replies: its name
// in the files, the model, the format of its prompts and replies, its
// tokenizer, which ids its replies' texts leave out, and its copies, made
// at its first draw.
type speaker struct {
	name    string
	m       *gpt.Model
	f       chat.Format
	tok     *tokenizer.BPE
	special func(id uint16) bool
	ms      []*gpt.Model
}

// finalSpeaker is the final model in our template, its replies' special ids
// left out of their texts.
func finalSpeaker(f *final) *speaker {
	return &speaker{name: finalCkpt, m: f.m, f: f.tmpl, tok: f.tok, special: f.tmpl.Special}
}

// gpt2Speaker is GPT-2 in the plain template (D12). A reply of it ends at
// its first <|endoftext|>, so its text holds no special id.
func gpt2Speaker(t *testing.T) *speaker {
	m, tok := realGPT2(t)
	plain, err := chat.NewPlain(tok)
	if err != nil {
		t.Fatal(err)
	}
	return &speaker{name: "gpt2 in the plain template", m: m, f: plain, tok: tok, special: func(uint16) bool { return false }}
}

// workers returns s's model and its copies, made the first time.
func (s *speaker) workers() []*gpt.Model {
	if s.ms == nil {
		s.ms = copies(s.m, drawWorkers)
	}
	return s.ms
}

// text returns the text of a reply's ids, without its special ids, and how
// many it left out. A reply may stop inside a character's bytes, which it
// writes as U+FFFD.
func (s *speaker) text(ids []uint16) (string, int, error) {
	kept, left := make([]int, 0, len(ids)), 0
	for _, id := range ids {
		if s.special(id) {
			left++
		} else {
			kept = append(kept, int(id))
		}
	}
	text, err := s.tok.Decode(kept)
	return strings.ToValidUTF8(text, "�"), left, err
}

// replyFile is what a speaker's replies to a list of prompts leave in their
// JSON file: the speaker, the setting, each reply, and the seconds it took.
type replyFile struct {
	From    string      `json:"from"`
	Sampler nn.Sampler  `json:"sampler"`
	Replies []fileReply `json:"replies"`
	Seconds float64     `json:"seconds"`
}

// took returns the time that drawing rf's replies took, to the second.
func (rf replyFile) took() time.Duration {
	return time.Duration(rf.Seconds * float64(time.Second)).Round(time.Second)
}

// fileReply is one reply drawn: its prompt's index in the list and its
// generator's seed; the room that its prompt left it, of a reply in a
// conversation (talkReplies); its ids without its end, and how many of them
// are special ids that its text leaves out; whether it stopped, by the end of
// its turn or of the text, before the window filled, and how (chat.Stop); its
// text.
type fileReply struct {
	Prompt  int    `json:"prompt"`
	Seed    uint64 `json:"seed"`
	Room    int    `json:"room,omitempty"`
	IDs     int    `json:"ids"`
	Special int    `json:"special,omitempty"`
	Stopped bool   `json:"stopped"`
	Stop    string `json:"stop"`
	Text    string `json:"text"`
}

// readReplies returns the replies that replies wrote into path, and whether
// the file is there. It is an error if the file cannot be read or decoded, or
// holds the replies of another speaker than from, by another setting than s,
// or to other tasks.
func readReplies(path, from string, s nn.Sampler, tasks []task) (replyFile, bool, error) {
	b, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return replyFile{}, false, nil
	} else if err != nil {
		return replyFile{}, false, err
	}
	var rf replyFile
	if err := json.Unmarshal(b, &rf); err != nil {
		return replyFile{}, false, fmt.Errorf("%s: %w", path, err)
	}
	same := rf.From == from && rf.Sampler.Temp == s.Temp && rf.Sampler.TopK == s.TopK && rf.Sampler.TopP == s.TopP && len(rf.Replies) == len(tasks)
	for i := 0; same && i < len(tasks); i++ {
		same = rf.Replies[i].Prompt == tasks[i].prompt && rf.Replies[i].Seed == tasks[i].seed
	}
	if !same {
		return replyFile{}, false, fmt.Errorf("%s holds %d replies of %s at τ = %g, top-k %d, top-p %g, not those of %s to these %d tasks at τ = %g, top-k %d, top-p %g: remove it to draw them",
			path, len(rf.Replies), rf.From, rf.Sampler.Temp, rf.Sampler.TopK, rf.Sampler.TopP, from, len(tasks), s.Temp, s.TopK, s.TopP)
	}
	return rf, true, nil
}

// replies returns sp's replies to tasks by the setting s: read back from
// path + ".json" if it holds them, or else drawn (drawAll) and written there
// (writeReplies), with a text of each prompt of ps, the reply (▸) and the true
// reply (▹). It fails t with readReplies' errors and those of decoding and
// writing.
func replies(t *testing.T, path string, sp *speaker, s nn.Sampler, tasks []task, ps []prompt) replyFile {
	t.Helper()
	if rf, ok, err := readReplies(path+".json", sp.name, s, tasks); err != nil {
		t.Fatal(err)
	} else if ok {
		return rf
	}
	start := time.Now()
	ds := drawAll(sp.workers(), sp.f, tasks, s)
	rf := replyFile{From: sp.name, Sampler: setting(s), Seconds: time.Since(start).Seconds()}
	var out strings.Builder
	for i, d := range ds {
		text, left, err := sp.text(d.ids)
		if err != nil {
			t.Fatal(err)
		}
		tk := tasks[i]
		rf.Replies = append(rf.Replies, fileReply{Prompt: tk.prompt, Seed: tk.seed, IDs: len(d.ids), Special: left,
			Stopped: d.stop != chat.Open, Stop: d.stop.String(), Text: text})
		p := ps[tk.prompt]
		fmt.Fprintf(&out, "%d. %v after %d ids, seed %d (the prompt %d ids, the true reply %d)\n%s\n▸%s\n▹%s\n\n",
			tk.prompt+1, d.stop, len(d.ids), tk.seed, len(tk.ids), p.replyIDs, p.user, text, p.reply)
	}
	writeReplies(t, path, rf, out.String())
	return rf
}

// writeReplies writes the replies rf into path + ".json" through a .part file
// (writeJSON), after text, the same to read, into path + ".txt", in a directory
// that it makes. It fails t with the errors of writing.
func writeReplies(t *testing.T, path string, rf replyFile, text string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path+".txt", []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	writeJSON(t, path+".json", rf)
}

// writeJSON writes v as indented JSON into path through a .part file
// (cli.ReplaceFile), or fails t.
func writeJSON(t *testing.T, path string, v any) {
	t.Helper()
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := cli.ReplaceFile(path, func(w io.Writer) error {
		_, err := w.Write(append(b, '\n'))
		return err
	}); err != nil {
		t.Fatal(err)
	}
}

// proxies are derivation 11's numbers of a set of replies, which need no
// reader (phase 9's, D12 of tasks/09-inference.md): how many replies and how
// many stopped; their words (recipe.Words) and those that no train
// conversation holds; their word 4-grams and those that occurred earlier in
// the same reply (recipe.Repeats).
type proxies struct {
	replies, stopped int
	words, unseen    int
	grams, repeated  int
}

// proxiesOf returns the proxies of the replies texts, of which stopped says
// which stopped, against seen, the words of train.
func proxiesOf(texts []string, stopped []bool, seen map[string]bool) proxies {
	var p proxies
	for i, text := range texts {
		p.replies++
		if stopped[i] {
			p.stopped++
		}
		ws := slices.Collect(recipe.Words(text))
		for _, w := range ws {
			if !seen[w] {
				p.unseen++
			}
		}
		grams, repeated := recipe.Repeats(ws)
		p.words, p.grams, p.repeated = p.words+len(ws), p.grams+grams, p.repeated+repeated
	}
	return p
}

// ratios returns p's repetition and made-up words, each as a ratio to
// truth's (shareRatio).
func (p proxies) ratios(truth proxies) (repetition, madeUp float64) {
	return shareRatio(p.repeated, p.grams, truth.repeated, truth.grams), shareRatio(p.unseen, p.words, truth.unseen, truth.words)
}

// shareRatio returns the share a/b over the share c/d, as a·d/(b·c) so that it
// is rounded once and a ratio of exactly 1.5 is 1.5: 0 for a = 0, and +Inf
// for a share above 0 over one of 0.
func shareRatio(a, b, c, d int) float64 {
	switch {
	case a == 0:
		return 0
	case c == 0:
		return math.Inf(1)
	}
	return float64(a) * float64(d) / (float64(b) * float64(c))
}

// passBound is the most that a setting's repetition and made-up words may be,
// each as a ratio to the true replies', for it to pass (derivation 11, phase
// 9's 1.5).
const passBound = 1.5

// sharper reports whether the setting a is sharper than b: a smaller τ, or
// the same τ and a smaller top-p.
func sharper(a, b nn.Sampler) bool { return a.Temp < b.Temp || a.Temp == b.Temp && a.TopP < b.TopP }

// pickSampler returns the index in settings of the setting that derivation
// 11's rule picks, by ps, the proxies of each setting's replies, against
// truth, the true replies' proxies; and whether it passed.
//   - A setting passes if its repetition and its made-up words are each at
//     most passBound times the true replies'.
//   - Of those that pass, the one that stopped most; on a tie the sharper.
//   - If none passes, the one whose larger ratio is the smallest; on a tie
//     the sharper.
//
// Panics unless settings and ps have the same length ≥ 1.
func pickSampler(settings []nn.Sampler, ps []proxies, truth proxies) (best int, passed bool) {
	if len(settings) == 0 || len(ps) != len(settings) {
		panic(fmt.Sprintf("gpt2: pickSampler: %d settings and %d proxies, want as many, at least one", len(settings), len(ps)))
	}
	best = -1
	for i, p := range ps {
		rep, made := p.ratios(truth)
		if !(rep <= passBound && made <= passBound) {
			continue
		}
		if best < 0 || p.stopped > ps[best].stopped || p.stopped == ps[best].stopped && sharper(settings[i], settings[best]) {
			best = i
		}
	}
	if best >= 0 {
		return best, true
	}
	worst := func(p proxies) float64 { return max(p.ratios(truth)) }
	best = 0
	for i, p := range ps[1:] {
		if w, b := worst(p), worst(ps[best]); w < b || w == b && sharper(settings[i+1], settings[best]) {
			best = i + 1
		}
	}
	return best, false
}

// samplerGrid is the sweep's settings (derivation 11): τ ∈ {0.7, 0.85, 1} ×
// top-p ∈ {0.9, 0.95, 1}, no top-k; its first is phase 9's, D12's.
var samplerGrid = func() []nn.Sampler {
	var grid []nn.Sampler
	for _, temp := range []float64{0.7, 0.85, 1} {
		for _, p := range []float64{0.9, 0.95, 1} {
			grid = append(grid, nn.Sampler{Temp: temp, TopP: p})
		}
	}
	return grid
}()

// settingName names a setting of the grid in its files: t0.85-p0.95.
func settingName(s nn.Sampler) string { return fmt.Sprintf("t%g-p%g", s.Temp, s.TopP) }

// sweepPrompts is how many of val's first conversations the sweep's replies
// answer: step 9's 50.
const sweepPrompts = 50

// sweepResult is the sweep of derivation 11: each setting's replies and their
// proxies, the true replies' proxies, and the setting that the rule picks,
// an index of samplerGrid, and whether it passed.
type sweepResult struct {
	files  []replyFile
	ps     []proxies
	truth  proxies
	best   int
	passed bool
}

// wordsOf returns the words (recipe.Words) of every turn of the
// conversations spans of c's ids (decoded).
func wordsOf(t *testing.T, c *recipe.Corpus, tmpl *chat.Template, spans []dataset.Range) map[string]bool {
	t.Helper()
	seen := map[string]bool{}
	for _, conv := range decoded(t, c, tmpl, spans) {
		for _, turn := range conv {
			for w := range recipe.Words(turn.Text) {
				seen[w] = true
			}
		}
	}
	return seen
}

// sweep returns the sweep of derivation 11 on the final model f: its replies
// at each setting of samplerGrid to the first user's turn of val's first
// sweepPrompts conversations, each from a generator of the seed 1, read back
// from finalDir/sweep/<setting>.json or, if draw, drawn there; their proxies
// against the true replies'; and the setting that the rule picks
// (pickSampler). Without draw, it skips t unless every setting's file is
// there.
func sweep(t *testing.T, f *final, draw bool) sweepResult {
	t.Helper()
	ps := firstTurns(t, f.c, f.tmpl, f.c.Chat.Parts[1][:sweepPrompts])
	tasks := tasksOf(f.tmpl, ps, []uint64{1})
	sp := finalSpeaker(f)
	var r sweepResult
	for _, s := range samplerGrid {
		path := filepath.Join(finalDir, "sweep", settingName(s))
		if !draw {
			rf, ok, err := readReplies(path+".json", sp.name, s, tasks)
			if err != nil {
				t.Fatal(err)
			}
			if !ok {
				t.Skipf("%s.json is not there: run TestFinalSampler first", path)
			}
			r.files = append(r.files, rf)
			continue
		}
		r.files = append(r.files, replies(t, path, sp, s, tasks, ps))
	}
	seen := wordsOf(t, f.c, f.tmpl, f.c.Chat.Parts[0]) // train's, as the run cut them
	for _, rf := range r.files {
		texts, stopped := make([]string, len(rf.Replies)), make([]bool, len(rf.Replies))
		for i, rp := range rf.Replies {
			texts[i], stopped[i] = rp.Text, rp.Stopped
		}
		r.ps = append(r.ps, proxiesOf(texts, stopped, seen))
	}
	texts, stopped := make([]string, len(ps)), make([]bool, len(ps))
	for i, p := range ps {
		texts[i], stopped[i] = p.reply, true
	}
	r.truth = proxiesOf(texts, stopped, seen)
	r.best, r.passed = pickSampler(samplerGrid, r.ps, r.truth)
	return r
}

// loopTail is how many bytes at the end of a reply that ran to the window
// loops tests.
const loopTail = 40

// loops reports whether text ends in a stretch that repeats: its last
// loopTail bytes occur three or more times in it, overlapping or not, so that
// a period shorter than loopTail counts (step 9's test of
// tasks/12-finetune.md). A shorter text does not.
func loops(text string) bool {
	if len(text) < loopTail {
		return false
	}
	tail, n := text[len(text)-loopTail:], 0
	for i := 0; n < 3; i++ {
		j := strings.Index(text[i:], tail)
		if j < 0 {
			return false
		}
		i, n = i+j, n+1
	}
	return true
}

// stopShares returns the share of each prompt's replies among rs that stopped,
// by the prompts' indices, the smallest first. Panics unless every prompt of rs
// has as many replies, at least one.
func stopShares(rs []fileReply) []float64 {
	stops, of := map[int]int{}, map[int]int{}
	for _, r := range rs {
		of[r.Prompt]++
		if r.Stopped {
			stops[r.Prompt]++
		}
	}
	if len(of) == 0 {
		panic("gpt2: stopShares of no replies")
	}
	prompts := slices.Sorted(maps.Keys(of))
	shares := make([]float64, len(prompts))
	for i, p := range prompts {
		if of[p] != of[prompts[0]] {
			panic(fmt.Sprintf("gpt2: stopShares: prompt %d has %d replies, prompt %d %d", p, of[p], prompts[0], of[prompts[0]]))
		}
		shares[i] = float64(stops[p]) / float64(of[p])
	}
	return shares
}

// stopRate returns the share of the replies rs that stopped, as the mean over
// their prompts of each prompt's share (stopShares), and its standard error by
// prompts, sd/√n over the n prompts (derivation 11). One prompt gives an SE of
// NaN. Panics as stopShares does.
func stopRate(rs []fileReply) (rate, se float64) {
	shares := stopShares(rs)
	if len(shares) == 1 {
		return shares[0], math.NaN()
	}
	rate, sd := scaling.MeanSD(shares)
	return rate, sd / math.Sqrt(float64(len(shares)))
}

// ratioError returns r = Σx/Σb and its standard error by the K pairs (x_k,
// b_k), SE² = K/(K − 1) · Σ (x_k − r·b_k)² / (Σb)², the variance of a ratio
// of sums over K independent units (derivation 11). One pair gives an SE of
// NaN. Panics unless x and b have the same length ≥ 1.
func ratioError(x, b []float64) (r, se float64) {
	if len(x) == 0 || len(b) != len(x) {
		panic(fmt.Sprintf("gpt2: ratioError of %d and %d numbers, want as many, at least one", len(x), len(b)))
	}
	var sx, sb float64
	for k := range x {
		sx, sb = sx+x[k], sb+b[k]
	}
	r = sx / sb
	if len(x) == 1 {
		return r, math.NaN()
	}
	var dev float64
	for k := range x {
		d := x[k] - r*b[k]
		dev += d * d
	}
	k := float64(len(x))
	return r, math.Sqrt(k/(k-1)*dev) / sb
}

// pairedError returns (Σa − Σb)/Σbytes, the difference in bits a byte between
// two scores a and b of the same replies, conversation by conversation, with
// its standard error paired by conversation: ratioError of the differences.
// Panics unless the three have the same length ≥ 1.
func pairedError(a, b, bytes []float64) (diff, se float64) {
	d := make([]float64, len(a))
	for k := range d {
		d[k] = a[k] - b[k]
	}
	return ratioError(d, bytes)
}

// convText returns, for each conversation of scored (chat.Score's), the nats
// of its replies' text ids over ln 2, its bits, and its replies' bytes.
func convText(scored [][]chat.Scored) (bits, bytes []float64) {
	bits, bytes = make([]float64, len(scored)), make([]float64, len(scored))
	for k, conv := range scored {
		for _, r := range conv {
			bits[k] += r.Text / math.Ln2
			bytes[k] += float64(r.Reply.Bytes)
		}
	}
	return bits, bytes
}

// fixedPrompts are D12's twelve prompts, written before any reply was read,
// which phase 13 can ask again.
var fixedPrompts = []string{
	"Hi! Who are you?",
	"What is the capital of France?",
	"Explain what a prime number is.",
	"Write a short poem about the sea.",
	"How do I make a cup of tea?",
	"What is 17 + 25?",
	"Tell me a story about a dog who learns to fly.",
	"What is the difference between a list and an array?",
	"Give me three tips for sleeping better.",
	"Why is the sky blue?",
	`Translate "good morning" into Polish.`,
	"Can you write a Go function that adds two numbers?",
}

// testPrompts is how many of test's first conversations give a graded prompt
// their first user's turn (D12).
const testPrompts = 40

// gradeSeed is the seed of the blind file's order.
const gradeSeed = 12

// keyEntry is a line of the blind file's key: which reply its label is, the
// speaker's file name (final or gpt2), the set of its prompt (test or fixed)
// and the prompt's number in it, from 1, and what the grader does not grade:
// whether it stopped, its ids, and the special ids its text leaves out.
type keyEntry struct {
	Label   int    `json:"label"`
	Model   string `json:"model"`
	Set     string `json:"set"`
	Prompt  int    `json:"prompt"`
	Stopped bool   `json:"stopped"`
	IDs     int    `json:"ids"`
	Special int    `json:"special,omitempty"`
}

// graded is a speaker's replies to the graded prompts, under its name in the
// files.
type graded struct {
	model string
	rf    replyFile
}

// blind returns the blind file of D12 and its key: the replies of each of gs,
// to the prompts ps, testPrompts of test's and then fixedPrompts, in an order
// shuffled by gradeSeed, labeled 1, 2, …, each as its prompt and its text
// alone. Panics unless each of gs replies once to each of ps, in order.
func blind(gs []graded, ps []prompt) (string, []keyEntry) {
	type entry struct {
		model string
		r     fileReply
	}
	var all []entry
	for _, g := range gs {
		if len(g.rf.Replies) != len(ps) {
			panic(fmt.Sprintf("gpt2: blind: %s has %d replies to %d prompts", g.model, len(g.rf.Replies), len(ps)))
		}
		for k, r := range g.rf.Replies {
			if r.Prompt != k {
				panic(fmt.Sprintf("gpt2: blind: %s's reply %d is to prompt %d", g.model, k, r.Prompt))
			}
			all = append(all, entry{g.model, r})
		}
	}
	rng := tensor.NewRNG(gradeSeed)
	for i := len(all) - 1; i > 0; i-- { // Fisher–Yates
		j := rng.IntN(i + 1)
		all[i], all[j] = all[j], all[i]
	}
	var b strings.Builder
	fmt.Fprintf(&b, "Replies to grade blind (D12 of tasks/12-finetune.md): each on topic, English and coherent from 1 to 3,\n"+
		"and correct yes, no or unclear. Write a line \"label topic english coherent correct\" for each into grades.txt.\n\n")
	key := make([]keyEntry, len(all))
	for i, e := range all {
		set, number := "test", e.r.Prompt+1
		if e.r.Prompt >= testPrompts {
			set, number = "fixed", e.r.Prompt-testPrompts+1
		}
		key[i] = keyEntry{Label: i + 1, Model: e.model, Set: set, Prompt: number, Stopped: e.r.Stopped, IDs: e.r.IDs, Special: e.r.Special}
		fmt.Fprintf(&b, "## %d\nPrompt: %s\nReply:\n%s\n\n", i+1, ps[e.r.Prompt].user, e.r.Text)
	}
	return b.String(), key
}

// grade is a reply's grades by D12's rubric: on topic, English and coherent,
// each 1 to 3, and whether its facts are correct: yes, no or unclear.
type grade struct {
	topic, english, coherent int
	correct                  string
}

// passes reports whether a reply passes D12's rubric: it stopped, and has 2 or
// more in every grade.
func (g grade) passes(stopped bool) bool {
	return stopped && g.topic >= 2 && g.english >= 2 && g.coherent >= 2
}

// readLabels returns what a person wrote of the labels 1 to n in r, the label l's
// at l − 1: a line "label field …" each, in any order, a # starting a comment,
// blank lines skipped, whose fields after the label parse reads. It is an error if
// a label does not parse, lies outside 1 to n, comes twice or is missing, or if
// parse refuses its fields.
func readLabels[T any](r io.Reader, n int, parse func(label int, fields []string) (T, error)) ([]T, error) {
	xs, got := make([]T, n), make([]bool, n)
	s := bufio.NewScanner(r)
	for line := 1; s.Scan(); line++ {
		text, _, _ := strings.Cut(s.Text(), "#")
		fields := strings.Fields(text)
		if len(fields) == 0 {
			continue
		}
		label, err := strconv.Atoi(fields[0])
		switch {
		case err != nil:
		case label < 1 || label > n:
			err = fmt.Errorf("label %d, want 1 to %d", label, n)
		case got[label-1]:
			err = fmt.Errorf("label %d comes twice", label)
		default:
			got[label-1] = true
			xs[label-1], err = parse(label, fields[1:])
		}
		if err != nil {
			return nil, fmt.Errorf("line %d: %w", line, err)
		}
	}
	if err := s.Err(); err != nil {
		return nil, err
	}
	if i := slices.Index(got, false); i >= 0 {
		return nil, fmt.Errorf("label %d is missing", i+1)
	}
	return xs, nil
}

// written returns what a person wrote of the labels 1 to n, n ≥ 1, in the file at
// path, which read reads, or nil if the file is not there: then it logs what the
// file is to hold. It fails t with the errors of opening it and of read.
func written[T any](t *testing.T, path, what string, n int, read func(r io.Reader, n int) ([]T, error)) []T {
	t.Helper()
	f, err := os.Open(path)
	if errors.Is(err, fs.ErrNotExist) {
		t.Logf("%s is not there: it is to hold %s", path, what)
		return nil
	}
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	xs, err := read(f, n)
	if err != nil {
		t.Fatalf("%s: %v", path, err)
	}
	return xs
}

// parseGrade returns the grade that the fields "topic english coherent correct"
// give. It is an error if there are not four, a grade is not 1 to 3, or correct is
// not yes, no or unclear.
func parseGrade(fields []string) (grade, error) {
	if len(fields) != 4 {
		return grade{}, fmt.Errorf("%d fields, want topic english coherent correct", len(fields))
	}
	g := grade{correct: fields[3]}
	for i, to := range []*int{&g.topic, &g.english, &g.coherent} {
		var err error
		if *to, err = parseScore(fields[i]); err != nil {
			return grade{}, err
		}
	}
	if g.correct != "yes" && g.correct != "no" && g.correct != "unclear" {
		return grade{}, fmt.Errorf("correct %q, want yes, no or unclear", g.correct)
	}
	return g, nil
}

// parseScore returns the score 1, 2 or 3 that s is, or an error.
func parseScore(s string) (int, error) {
	x, err := strconv.Atoi(s)
	if err != nil || x < 1 || x > 3 {
		return 0, fmt.Errorf("the grade %q, want 1 to 3", s)
	}
	return x, nil
}

// readGrades returns the grades of the labels 1 to n that r holds, grades[l−1]
// the label l's: a line "label topic english coherent correct" each
// (readLabels, parseGrade).
func readGrades(r io.Reader, n int) ([]grade, error) {
	return readLabels(r, n, func(_ int, fields []string) (grade, error) { return parseGrade(fields) })
}

// gradeSum sums the grades of a list of replies: those of a model to a set of
// prompts.
type gradeSum struct {
	replies, stopped, passed int
	topic, english, coherent int
	correct                  map[string]int
}

// add counts one more reply, its grades g, and whether it stopped.
func (s *gradeSum) add(g grade, stopped bool) {
	s.replies++
	if stopped {
		s.stopped++
	}
	if g.passes(stopped) {
		s.passed++
	}
	s.topic, s.english, s.coherent = s.topic+g.topic, s.english+g.english, s.coherent+g.coherent
	if s.correct == nil {
		s.correct = map[string]int{}
	}
	s.correct[g.correct]++
}

// gradeSums returns the sums of grades, by key's model and set, and by the
// model over both sets under the set "all".
func gradeSums(key []keyEntry, grades []grade) map[[2]string]*gradeSum {
	sums := map[[2]string]*gradeSum{}
	for i, k := range key {
		for _, set := range []string{k.Set, "all"} {
			s := sums[[2]string{k.Model, set}]
			if s == nil {
				s = &gradeSum{}
				sums[[2]string{k.Model, set}] = s
			}
			s.add(grades[i], k.Stopped)
		}
	}
	return sums
}

// TestFinalReadBack: the final model is D11's winning run read back (step 10
// of tasks/12-finetune.md, derivation 11): final.ckpt holds the masked run at
// seed 1 and 3·10⁻⁵ from GPT-2, at step 620, the end of its second epoch, and
// on the GPU val's batches through LossPadded give its log's last val to the
// bit, the run's own evaluation. Skips without the checkpoint, the data or
// a GPU. About 15 seconds and 4.1 GB:
//
//	LLM_LONG=1 go test -v -run 'TestFinalReadBack$' ./internal/gpt2
func TestFinalReadBack(t *testing.T) {
	testutil.LongExperiment(t)
	f := loadFinal(t)
	r, last := f.r, f.at.Log[len(f.at.Log)-1]
	t.Logf("final.ckpt: corpus %s from %s, η = %g, seed %d, prompt loss %v, budget %d, %d steps, at step %d (val %.6f)",
		r.Corpus, r.Base, r.LR, r.Seed, r.PromptLoss, r.Budget, r.Steps, f.at.Step, last.Val)
	if r.Corpus != chat.OASST || r.Base != "gpt2" || r.LR != 3e-5 || r.Seed != 1 || r.PromptLoss || f.at.Step != 620 || last.Step != 620 {
		t.Errorf("final.ckpt is not D11's winning run at its best epoch: %+v at step %d", r, f.at.Step)
	}
	g, err := gpu.NewModel(gputest.Context(t), f.m)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Release()
	start := time.Now()
	val, total := f.c.Chat.Loss(g, f.c.IDs, f.c.Chat.ValBatches())
	t.Logf("val on the GPU: %.16g nats a reply target over %.0f targets in %d batches (%v); the log's %.16g",
		val, total, len(f.c.Chat.Batches)-f.c.Chat.TrainBatches, time.Since(start).Round(time.Millisecond), last.Val)
	if val != last.Val {
		t.Errorf("val %v on the GPU, want the log's %v to the bit", val, last.Val)
	}
}

// TestFinalSampler is the sweep of derivation 11 of tasks/12-finetune.md: the
// final model's replies at each of samplerGrid's 9 settings to the first
// user's turn of val's first 50 conversations, at the seed 1, on the CPU, in
// finalDir/sweep/; each setting's proxies against the true replies', and the
// setting that the rule picks. At τ = 0.7 and top-p 0.9 the replies are step
// 9's masked-seed1, reply for reply, the check of the instrument. A setting
// whose file is there is read back. Skips without the checkpoint or the
// data. About 40 minutes and 4 GB, then seconds:
//
//	LLM_LONG=1 go test -v -timeout 0 -run 'TestFinalSampler$' ./internal/gpt2
func TestFinalSampler(t *testing.T) {
	testutil.LongExperiment(t)
	f := loadFinal(t)
	sw := sweep(t, f, true)

	step9 := filepath.Join(testutil.CheckpointDir, "phase12", "mask", "masked-seed1-stops.json")
	if b, err := os.ReadFile(step9); err != nil {
		t.Logf("the check against step 9's replies skipped: %v", err)
	} else {
		var old struct {
			Replies []struct {
				IDs   int  `json:"ids"`
				Ended bool `json:"ended"`
			} `json:"replies"`
		}
		if err := json.Unmarshal(b, &old); err != nil {
			t.Fatal(err)
		}
		got := sw.files[0].Replies
		if len(old.Replies) != len(got) {
			t.Fatalf("step 9's %d replies, the sweep's %d", len(old.Replies), len(got))
		}
		for i, o := range old.Replies {
			if o.IDs != got[i].IDs || o.Ended != (got[i].Stop == chat.EndOfTurn.String()) {
				t.Errorf("reply %d at %s: %d ids, %s; step 9's %d ids, ended %v", i+1, settingName(samplerGrid[0]), got[i].IDs, got[i].Stop, o.IDs, o.Ended)
			}
		}
		t.Logf("at %s the %d replies are step 9's masked-seed1, reply for reply", settingName(samplerGrid[0]), len(got))
	}

	tr := sw.truth
	lines := []string{"setting       stopped   repetition (ratio)   made-up words (ratio)   loops of the open   ids drawn   time",
		fmt.Sprintf("true replies  %3d/%d   %.4f               %.4f", tr.stopped, tr.replies, float64(tr.repeated)/float64(tr.grams), float64(tr.unseen)/float64(tr.words))}
	for i, rf := range sw.files {
		p := sw.ps[i]
		rep, made := p.ratios(tr)
		open, looped, ids := 0, 0, 0
		for _, r := range rf.Replies {
			ids += r.IDs
			if !r.Stopped {
				open++
				if loops(r.Text) {
					looped++
				}
			}
		}
		mark := ""
		if rep <= passBound && made <= passBound {
			mark = " passes"
		}
		if i == sw.best {
			mark += " ← the pick"
		}
		lines = append(lines, fmt.Sprintf("%-12s  %3d/%d   %.4f (%5.2f)       %.4f (%5.2f)          %2d of %2d          %6d     %v%s",
			settingName(samplerGrid[i]), p.stopped, p.replies, float64(p.repeated)/float64(p.grams), rep, float64(p.unseen)/float64(p.words), made,
			looped, open, ids, rf.took(), mark))
	}
	t.Logf("the sweep of derivation 11: the final model's replies to the first user's turn of val's first %d conversations, the seed 1; repetition and made-up words as ratios to the true replies':\n%s",
		sweepPrompts, strings.Join(lines, "\n"))
	verdict := "it passes"
	if !sw.passed {
		verdict = "no setting passes, and the rule takes the one whose larger ratio is the smallest"
	}
	t.Logf("the rule picks τ = %g, top-p %g (%s)", samplerGrid[sw.best].Temp, samplerGrid[sw.best].TopP, verdict)
}

// stopSeeds are the seeds of the final model's 500 replies (derivation 11):
// 2 to 6, so that none of them is a reply of the sweep.
var stopSeeds = []uint64{2, 3, 4, 5, 6}

// stopReport logs the stop rate of rf, a speaker's replies to ps under name:
// how many stopped and how, the rate and its standard error by prompts
// (stopRate), its 95% interval against D12's bar of 95%, the lengths of the
// replies that stopped against the true replies', how many of the open ones
// loop, and the time; and returns the rate.
func stopReport(t *testing.T, name string, rf replyFile, ps []prompt) float64 {
	rate, se := stopRate(rf.Replies)
	stops := map[string]int{}
	var ended, truth []float64 // the lengths of the replies that stopped, and of the true replies
	looped, ids := 0, 0
	for _, r := range rf.Replies {
		stops[r.Stop]++
		ids += r.IDs
		if r.Stopped {
			ended = append(ended, float64(r.IDs))
		} else if loops(r.Text) {
			looped++
		}
	}
	for _, p := range ps {
		truth = append(truth, float64(p.replyIDs))
	}
	open := stops[chat.Open.String()]
	bar := "below"
	if rate >= 0.95 {
		bar = "at or above"
	}
	t.Logf("%s, τ = %g, top-p %g: %d of %d replies stopped, %d by the end of a turn and %d by %s; %d ran to the window, %d of them loops. "+
		"The rate %.1f%%, SE %.1f points by %d prompts, 95%% interval [%.1f%%, %.1f%%]: %s D12's bar of 95%%. "+
		"The replies that stopped: %s ids; the true first replies: %s. Drawn in %v, %d ids, %.1f ms an id",
		name, rf.Sampler.Temp, rf.Sampler.TopP, len(rf.Replies)-open, len(rf.Replies), stops[chat.EndOfTurn.String()], stops[chat.EndOfText.String()], tokenizer.EndOfText,
		open, looped, 100*rate, 100*se, len(ps), 100*(rate-1.96*se), 100*(rate+1.96*se), bar,
		lengths(ended), lengths(truth), rf.took(), ids, 1e3*rf.Seconds/float64(max(ids, 1)))
	return rate
}

// TestFinalStops is D12's stop rate of the final model (step 10 of
// tasks/12-finetune.md, derivation 11): by the setting that TestFinalSampler
// picks, read back from its files, the final model's replies to the first
// user's turn of val's first 100 conversations at the seeds 2 to 6, and GPT-2's
// in the plain template to the same at the seed 1, on the CPU, in finalDir;
// each one's rate against D12's bar. Replies whose file is there are read
// back. Skips without the checkpoint, the data, GPT-2's files or the sweep.
// About 36 minutes and 6.3 GB, then seconds:
//
//	LLM_LONG=1 go test -v -timeout 0 -run 'TestFinalStops$' ./internal/gpt2
func TestFinalStops(t *testing.T) {
	testutil.LongExperiment(t)
	f := loadFinal(t)
	s := samplerGrid[sweep(t, f, false).best]
	ps := firstTurns(t, f.c, f.tmpl, f.c.Chat.Parts[1][:stopPrompts])
	fin := replies(t, filepath.Join(finalDir, "stops-final"), finalSpeaker(f), s, tasksOf(f.tmpl, ps, stopSeeds), ps)
	rate := stopReport(t, "the final model", fin, ps)
	sp := gpt2Speaker(t)
	g := replies(t, filepath.Join(finalDir, "stops-gpt2"), sp, s, tasksOf(sp.f, ps, []uint64{1}), ps)
	base := stopReport(t, "GPT-2 in the plain template", g, ps)
	t.Logf("the final model against GPT-2: %+.1f points of stop rate", 100*(rate-base))
}

// TestFinalGrades is D12's rubric (step 10 of tasks/12-finetune.md): by the
// setting that TestFinalSampler picks, the final model's reply in our
// template and GPT-2's in the plain one to the first user's turn of test's
// first 40 conversations, read once, and to D12's 12 prompts, each at the seed
// 1, on the CPU. They go to finalDir/graded-*.json; then the blind file,
// finalDir/blind.txt, their texts alone in an order shuffled by gradeSeed, and
// its key, key.json. Once finalDir/grades.txt holds a line of grades for each
// label of the blind file, written without reading the key, it joins them:
// each model's replies that pass, its grades and its correct answers, on test,
// on D12's prompts and on both, and each of D12's prompts. Skips without the
// checkpoint, the data, GPT-2's files or the sweep. About 8 minutes and
// 7.3 GB, then seconds:
//
//	LLM_LONG=1 go test -v -timeout 0 -run 'TestFinalGrades$' ./internal/gpt2
func TestFinalGrades(t *testing.T) {
	testutil.LongExperiment(t)
	f := loadFinal(t)
	s := samplerGrid[sweep(t, f, false).best]
	ps := firstTurns(t, f.c, f.tmpl, f.c.Chat.Parts[2][:testPrompts])
	for _, q := range fixedPrompts {
		ps = append(ps, prompt{user: q})
	}
	var gs []graded
	for _, g := range []struct {
		model string
		sp    *speaker
	}{{"final", finalSpeaker(f)}, {"gpt2", gpt2Speaker(t)}} {
		gs = append(gs, graded{g.model, replies(t, filepath.Join(finalDir, "graded-"+g.model), g.sp, s, tasksOf(g.sp.f, ps, []uint64{1}), ps)})
	}
	text, key := blind(gs, ps)
	if err := os.WriteFile(filepath.Join(finalDir, "blind.txt"), []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	writeJSON(t, filepath.Join(finalDir, "key.json"), key)

	grades := written(t, filepath.Join(finalDir, "grades.txt"),
		fmt.Sprintf("the grades of the %d replies of blind.txt, graded without reading its key, key.json", len(key)), len(key), readGrades)
	if grades == nil {
		return
	}
	sums := gradeSums(key, grades)
	lines := []string{"model  set    replies  stopped  pass  on topic  English  coherent  correct: yes  no  unclear"}
	for _, model := range []string{"final", "gpt2"} {
		for _, set := range []string{"test", "fixed", "all"} {
			g := sums[[2]string{model, set}]
			n := float64(g.replies)
			lines = append(lines, fmt.Sprintf("%-5s  %-5s  %7d  %7d  %4d  %8.2f  %7.2f  %8.2f  %12d  %2d  %7d",
				model, set, g.replies, g.stopped, g.passed, float64(g.topic)/n, float64(g.english)/n, float64(g.coherent)/n,
				g.correct["yes"], g.correct["no"], g.correct["unclear"]))
		}
	}
	t.Logf("the rubric of D12, graded blind: the replies that pass (stopped, 2 or more in every grade), the mean grades and the facts:\n%s", strings.Join(lines, "\n"))
	byPrompt := map[[2]string]int{} // the label of a model's reply to a fixed prompt, by model and its number
	for i, k := range key {
		if k.Set == "fixed" {
			byPrompt[[2]string{k.Model, strconv.Itoa(k.Prompt)}] = i
		}
	}
	rows := []string{"prompt                                                 final: grades  stopped pass   gpt2: grades  stopped pass"}
	for j, q := range fixedPrompts {
		row := fmt.Sprintf("%2d. %-50.50s", j+1, q)
		for _, model := range []string{"final", "gpt2"} {
			i := byPrompt[[2]string{model, strconv.Itoa(j + 1)}]
			g, k := grades[i], key[i]
			row += fmt.Sprintf("  %d %d %d %-7s %-5v %-4v", g.topic, g.english, g.coherent, g.correct, k.Stopped, g.passes(k.Stopped))
		}
		rows = append(rows, row)
	}
	t.Logf("D12's prompts, each model's grades (on topic, English, coherent, correct):\n%s", strings.Join(rows, "\n"))
}

// cutConvs returns the conversations of the part idx of c (chat.Parts's
// indices, decoded), each cut to its whole exchanges that fit n ids in both tmpl
// and plain (chat.Cut), so that both formats score the same replies' bytes; how
// many of them plain cut further than tmpl alone; and how many neither
// keeps.
func cutConvs(t *testing.T, c *recipe.Corpus, tmpl *chat.Template, plain *chat.Plain, idx []int, n int) (convs []chat.Conversation, shorter, dropped int) {
	t.Helper()
	spans := make([]dataset.Range, len(idx))
	for i, k := range idx {
		spans[i] = dataset.SegmentSpan(c.Starts, len(c.IDs), k)
	}
	for _, whole := range decoded(t, c, tmpl, spans) {
		cut, ours := chat.Cut(whole, n, tmpl, plain), chat.Cut(whole, n, tmpl)
		if len(cut) < len(ours) {
			shorter++
		}
		if cut == nil {
			dropped++
			continue
		}
		convs = append(convs, cut)
	}
	return convs, shorter, dropped
}

// TestFinalReplies is D12's loss on held-out replies of the final model
// (step 10 of tasks/12-finetune.md, derivation 11), against GPT-2 in the plain
// template, on val's conversations and on test's, read once, each cut to its
// whole exchanges that fit the window in both templates (cutConvs), so that
// both score the same replies' bytes, on the CPU. Each part logs each model's
// sums (replyTotals), its bits a byte with their standard error by
// conversations (ratioError), and the fine-tune less GPT-2, paired by
// conversation; test − val comes last, with the standard error of the two
// parts together. On val, D6's mean is logged against the log's val at the
// checkpoint, the GPU's, and GPT-2's bits a byte must be step 8's 0.7599. Skips
// without the checkpoint, the data or GPT-2's files. About 4 minutes and 7.5
// GB:
//
//	LLM_LONG=1 go test -v -timeout 0 -run 'TestFinalReplies$' ./internal/gpt2
func TestFinalReplies(t *testing.T) {
	testutil.LongExperiment(t)
	f := loadFinal(t)
	m, tok := realGPT2(t)
	plain, err := chat.NewPlain(tok)
	if err != nil {
		t.Fatal(err)
	}
	_, val, test := chat.Parts(len(f.c.Starts))
	var bpb, se [2][2]float64 // [part][fine-tune, GPT-2]
	for i, part := range []struct {
		name string
		idx  []int
	}{{"val", val}, {"test", test}} {
		convs, shorter, dropped := cutConvs(t, f.c, f.tmpl, plain, part.idx, m.Config.T+1)
		t.Logf("%s: %d conversations, %d kept, each cut to its whole exchanges in T + 1 = %d ids in both templates; %d of them cut further than in ours alone, %d dropped",
			part.name, len(part.idx), len(convs), m.Config.T+1, shorter, dropped)
		var bits [2][]float64
		var bytes []float64
		for j, s := range []struct {
			name string
			m    *gpt.Model
			f    chat.Format
		}{{"the final model, our template", f.m, f.tmpl}, {"GPT-2, the plain template", m, plain}} {
			start := time.Now()
			scored := chat.Score(s.m, s.f, convs)
			took := time.Since(start)
			totals := totalsOf(scored)
			t.Logf("%s, %s: %v; scored in %v", part.name, s.name, totals, took.Round(time.Second))
			bits[j], bytes = convText(scored)
			bpb[i][j], se[i][j] = ratioError(bits[j], bytes)
			t.Logf("%s, %s: %.4f bits a byte of the replies' text, SE %.4f by %d conversations", part.name, s.name, bpb[i][j], se[i][j], len(convs))
			if i == 0 && j == 0 {
				last := f.at.Log[len(f.at.Log)-1]
				t.Logf("val, D6's mean on the CPU %.6f nats a target, the log's %.6f on the GPU at step %d: %+.2g apart", totals.loss(), last.Val, last.Step, totals.loss()-last.Val)
			}
			if i == 0 && j == 1 && !(math.Abs(bpb[i][j]-0.7599) <= 5e-5) {
				t.Errorf("val, GPT-2 in the plain template: %.6f bits a byte, want step 8's 0.7599 within half its last place", bpb[i][j])
			}
		}
		diff, diffSE := pairedError(bits[0], bits[1], bytes)
		t.Logf("%s: the final model − GPT-2 %+.4f bits a byte, SE %.4f paired by conversation (%+.1f SE), %+.1f%%",
			part.name, diff, diffSE, diff/diffSE, 100*diff/bpb[i][1])
	}
	for j, name := range []string{"the final model", "GPT-2"} {
		diff, diffSE := bpb[1][j]-bpb[0][j], math.Hypot(se[0][j], se[1][j])
		t.Logf("%s, test − val: %+.4f bits a byte, SE %.4f (%+.1f SE)", name, diff, diffSE, diff/diffSE)
	}
}

// forgot is what one corpus's val says of a fine-tune's forgetting: the mean
// loss before and after in nats a token, each with its SE by segments, the
// paired rise with its own, the factor from nats a token to bits a byte; the
// rise of the positions whose target id train reads and of those whose
// target it never reads, with their counts; and the target ids whose
// positions changed most in all (topRises).
type forgot struct {
	before, beforeSE, after, afterSE, rise, riseSE, perNat float64
	readRise, unreadRise                                   float64
	read, unread                                           int
	tops                                                   []idRise
}

// idRise is the change of the loss at the positions of one target id: how
// many there are and the sum of their changes, in nats.
type idRise struct {
	id  uint16
	n   int
	sum float64
}

// topRisen is how many target ids topRises returns for a corpus.
const topRisen = 8

// topRises returns the k target ids whose positions changed most in all: the
// target of pos[i] is ids[pos[i]] and its change d[i], and the ids are ranked
// by |Σ d| over their positions, the largest first, a tie by the smaller id.
// Fewer ids than k give them all.
func topRises(ids []uint16, pos []int, d []float64, k int) []idRise {
	by := map[uint16]*idRise{}
	for i, p := range pos {
		r := by[ids[p]]
		if r == nil {
			r = &idRise{id: ids[p]}
			by[ids[p]] = r
		}
		r.n, r.sum = r.n+1, r.sum+d[i]
	}
	all := make([]idRise, 0, len(by))
	for _, r := range by {
		all = append(all, *r)
	}
	slices.SortFunc(all, func(a, b idRise) int {
		if x, y := math.Abs(a.sum), math.Abs(b.sum); x != y {
			if x > y {
				return -1
			}
			return 1
		}
		return int(a.id) - int(b.id)
	})
	return all[:min(k, len(all))]
}

// forgetting returns the forgot of the losses before and after of the
// positions pos of c, whose target id is c.IDs[p] (gpt.Model.LossesAt), and
// read, which ids train reads.
func forgetting(c *recipe.Corpus, pos []int, before, after []float64, read []bool) forgot {
	var f forgot
	f.before, f.beforeSE = c.MeanError(pos, before)
	f.after, f.afterSE = c.MeanError(pos, after)
	d := make([]float64, len(pos))
	for i, p := range pos {
		d[i] = after[i] - before[i]
		if read[c.IDs[p]] {
			f.read, f.readRise = f.read+1, f.readRise+d[i]
		} else {
			f.unread, f.unreadRise = f.unread+1, f.unreadRise+d[i]
		}
	}
	f.rise, f.riseSE = c.MeanError(pos, d)
	f.tops = topRises(c.IDs, pos, d, topRisen)
	f.readRise /= float64(max(f.read, 1))
	f.unreadRise /= float64(max(f.unread, 1))
	f.perNat = c.BitsPerNat(pos)
	return f
}

// TestFinalForgetting is what the fine-tune forgot (step 10 of
// tasks/12-finetune.md, D12, derivation 11), on the GPU: GPT-2 as the tests
// load it, before, against the final model, after, on each corpus's val in
// GPT-2's tokens, the positions of TestGPT2CorporaGPU (scored), by LossesAt at
// S = 512: the bits a byte before and after, the paired rise with its SE by
// segments, and the rise of the positions whose target train reads against
// those whose target it never reads; LAMBADA's correct and perplexity before
// and after (ScoreLAMBADA), and the passages that turned; and the share of
// the mass that the final model puts on the three new ids on Shakespeare's
// val, against derivation 2's bound before the fine-tune. Skips without the
// checkpoint, the data, GPT-2's files or a GPU; a corpus without its files is
// skipped. About 12 minutes and 4.4 GB:
//
//	LLM_LONG=1 go test -v -timeout 0 -run 'TestFinalForgetting$' ./internal/gpt2
func TestFinalForgetting(t *testing.T) {
	testutil.LongExperiment(t)
	before, _, tok := realGPU(t)
	f := loadFinal(t)
	after, err := gpu.NewModel(gputest.Context(t), f.m)
	if err != nil {
		t.Fatal(err)
	}
	defer after.Release()
	read := make([]bool, f.m.Config.V)
	for _, span := range f.c.Chat.Parts[0] {
		for _, id := range f.c.IDs[span.Lo:span.Hi] {
			read[id] = true
		}
	}
	n := 0
	for _, r := range read[:gpt2Shape.V] {
		if r {
			n++
		}
	}
	t.Logf("train's conversations read %d of GPT-2's %d ids", n, gpt2Shape.V)

	for _, corpus := range corpora {
		t.Run(corpus, func(t *testing.T) {
			c := gpt2Tokens(t, corpus)
			list, held := scored(c, c.Split.Val)
			start := time.Now()
			fg := forgetting(c, list, before.LossesAt(c.IDs, list, evalStride), after.LossesAt(c.IDs, list, evalStride), read)
			k := fg.perNat
			t.Logf("%s val, %d positions in %s: before %.4f bits a byte (SE %.4f), after %.4f (SE %.4f); the rise %+.4f bits a byte, SE %.4f paired (%+.1f SE), %+.2f%%; phase 10's %.4f before (%v)",
				corpus, len(list), held, fg.before*k, fg.beforeSE*k, fg.after*k, fg.afterSE*k, fg.rise*k, fg.riseSE*k, fg.rise/fg.riseSE,
				100*fg.rise/fg.before, phase10Val[corpus], time.Since(start).Round(time.Second))
			t.Logf("%s val, the rise in nats a token: %+.4f in all; %+.4f at the %d positions whose target train reads, %+.4f at the %d (%.2f%%) whose target it never reads",
				corpus, fg.rise, fg.readRise, fg.read, fg.unreadRise, fg.unread, 100*float64(fg.unread)/float64(len(list)))
			var tops []string
			for _, r := range fg.tops {
				piece, err := tok.Decode([]int{int(r.id)})
				if err != nil {
					t.Fatal(err)
				}
				tops = append(tops, fmt.Sprintf("%-12q %6d positions (%5.2f%%)  %+9.1f nats in all (%+.3f a token of val)  %+.3f each, read by train %v",
					piece, r.n, 100*float64(r.n)/float64(len(list)), r.sum, r.sum/float64(len(list)), r.sum/float64(r.n), read[r.id]))
			}
			t.Logf("%s val, the target ids whose positions changed most in all:\n%s", corpus, strings.Join(tops, "\n"))
		})
	}

	_, _, ps := realLAMBADA(t)
	eot, _ := tok.Special(tokenizer.EndOfText)
	start := time.Now()
	s0, s1 := ScoreLAMBADA(before, ps, uint16(eot)), ScoreLAMBADA(after, ps, uint16(eot))
	c0, ppl0 := Metrics(s0)
	c1, ppl1 := Metrics(s1)
	lost, won := 0, 0
	for k := range s0 {
		switch {
		case s0[k].Correct && !s1[k].Correct:
			lost++
		case !s0[k].Correct && s1[k].Correct:
			won++
		}
	}
	t.Logf("LAMBADA: before %d correct (%.2f%%), perplexity %.4f; after %d (%.2f%%), perplexity %.4f, ×%.4f; %d passages lost, %d won (%v)",
		c0, 100*float64(c0)/float64(len(ps)), ppl0, c1, 100*float64(c1)/float64(len(ps)), ppl1, ppl1/ppl0, lost, won, time.Since(start).Round(time.Second))

	ids, val := shakespeareVal(t, tok)
	v := gpt2Shape.V
	var buf gpt.Batch
	var mass, rise, worst float64
	for b := range f.m.Config.Batches(&buf, ids, val, evalStride) {
		z := after.LogitsAt(b.IDs, b.T, b.Rows)
		w := f.m.Config.V
		for k := range b.Rows {
			row := z.Data[k*w : (k+1)*w]
			old, _ := lseMean(row[:v])
			all, _ := lseMean(row)
			up := all - old
			rise, mass, worst = rise+up, mass-math.Expm1(-up), max(worst, -math.Expm1(-up))
		}
	}
	t.Logf("the new ids' share of the mass on Shakespeare's val after the fine-tune: %.4g on average, %.4g at most; the loss it adds %.4g nats a token (derivation 2's bound before the fine-tune: ln(1 + 3/V) = %.4g)",
		mass/float64(len(val)), worst, rise/float64(len(val)), math.Log1p(3/float64(v)))
	t.Logf("the process's peak %.2f GB", float64(testutil.MaxRSS(t))/1e9)
}
