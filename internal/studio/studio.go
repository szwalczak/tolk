// Package studio is the training studio of phase 5b (tasks/05b-studio.md): a
// session that holds one model at a time, of internal/mlp or of internal/gpt
// (step 11 of tasks/07-gpt.md), built from a recipe, trains it while others
// read its status, its log and its charts, stops it, and samples from it and
// scores a text with it before, during and after its run. One goroutine, the
// owner, runs every use of the model (D7, design note 2); the others send it
// commands, and read what it publishes under a mutex. A run's losses reach the
// page in nats, with what turns them into bits per byte (tasks/06-bpe.md), the
// unit that cmd/mlp and cmd/train also report, and the only one in which runs on
// different tokenizers compare. The page that http.go embeds has three tabs, Train,
// Sample and Chat, and a dialog of help for each of its parts
// (tasks/07b-studio-ux.md, and step 6 of tasks/13-conversation.md for Chat).
// A session saves its model as a checkpoint, loads one, and resumes a run that
// was stopped (checkpoints.go, step 12 of tasks/08-tinystories.md). It samples
// at a temperature, with top-k and top-p, through a GPT's cache, and a sample
// on stories ends with its story (step 12 of tasks/09-inference.md). Beside its
// model, it samples and scores with GPT-2, which it reads from the data
// directory and never trains (Source, step 10 of tasks/10-gpt2.md). Its form
// has phase 11's choices of a GPT, and a run's passes go on the GPU, as
// cmd/train -gpu runs them (Device, step 13 of tasks/11-modern.md). It loads a
// fine-tune's checkpoint, a chat model, and samples a continuation of its chat
// template, the special tokens shown by their names apart from the text
// (Drawn); the fine-tune itself trains in cmd/train (step 11 of
// tasks/12-finetune.md). With a chat model it also holds a conversation, whose
// replies it streams as they are drawn (talk.go, step 5 of
// tasks/13-conversation.md).
package studio

import (
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/gpt2"
	"tolk/internal/gpu"
	"tolk/internal/nn"
	"tolk/internal/optim"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/tokenizer"
	"tolk/internal/trainer"
)

// State is where a session is in the life of its model (D3): Empty before
// the first Build, Ready with a model just built, Training and Stopping while
// it trains, and Done once its run has ended, finished, stopped or diverged,
// or with a model loaded from a checkpoint. Train starts a run from step 0
// once: Done goes on to Ready only through Build, and back to Training only
// through Resume, which continues the run from its last point. Replying is Done
// while the model of a conversation draws a reply (D7 of
// tasks/13-conversation.md): Say and Again enter it, and its end leaves it.
type State string

const (
	Empty    State = "empty"
	Ready    State = "ready"
	Training State = "training"
	Stopping State = "stopping"
	Done     State = "done"
	Replying State = "replying"
)

// action is what a caller asks of a session, and needs the states in which
// each is allowed (D3, D7). Stop is allowed in every state, and does nothing
// unless the session is training. A model that diverged cannot be sampled,
// saved or resumed, but it can score a text: its losses are NaN or +Inf. A run
// that has done all its steps cannot be resumed, nor can a fine-tune, which
// resumes in cmd/train (step 11 of tasks/12-finetune.md).
// The compare chart reads only the runs that have ended (D15), so it is
// allowed in every state. So are a sample and a score of GPT-2, which needs no
// model of the session's (Source), but while Replying: then whatever needs the
// owner is refused, rather than left to wait for the reply, up to 20 s (D7 of
// tasks/13-conversation.md). StopReply, as Stop, is allowed in every state.
// Every action is refused once the session is closed.
type action string

const (
	build   action = "build"
	train   action = "train"
	sample  action = "sample"
	score   action = "score"
	chart   action = "chart"
	csv     action = "csv"
	compare action = "compare"
	save    action = "save"
	load    action = "load"
	resume  action = "resume"
	useGPT2 action = "gpt2" // a sample or a score of GPT-2
	say     action = "say"
	again   action = "again"
	fresh   action = "new" // NewTalk
)

var needs = map[action][]State{
	build:   {Empty, Ready, Done},
	train:   {Ready},
	sample:  {Ready, Training, Stopping, Done},
	score:   {Ready, Training, Stopping, Done},
	chart:   {Ready, Training, Stopping, Done, Replying},
	csv:     {Ready, Training, Stopping, Done, Replying},
	compare: {Empty, Ready, Training, Stopping, Done, Replying},
	save:    {Done},
	load:    {Empty, Ready, Done},
	resume:  {Done},
	useGPT2: {Empty, Ready, Training, Stopping, Done},
	say:     {Done},
	again:   {Done},
	fresh:   {Done},
}

var (
	// ErrState is wrapped by the error of an action that the session's state
	// does not allow (409 in D10).
	ErrState = errors.New("studio: not allowed in this state")
	// ErrNoChart is wrapped by the error of Chart for a name it does not draw
	// (404 in D10).
	ErrNoChart = errors.New("studio: no such chart")
)

// The bounds of a sample and of a text to score (D10, D18), so that one
// request cannot hold the owner for long: 10,000 characters take 0.06 s to
// sample with phase 4's model and 0.25 s with phase 5's recipe, a forward
// pass each, and 0.01 s and 0.04 s to score, in batches (BenchmarkScore, step
// 12 of tasks/09-inference.md). A GPT samples through its cache, one row for
// each id: 0.64 s with recipe.Phase7Sweep and 1.45 s at phase 7's d = 128,
// where reading its whole window for each id took 15 s and 18 s. To score, it
// still reads T ids for each, so it holds the owner, and its run, for longer:
// 3.3 s and 6.6 s, which is why the page's GPT is the first. A text to score
// is bounded as a prompt is, and so is a question of a conversation (Say),
// before it is encoded and its tokens are counted.
//
// GPT-2 draws an id in about 20 ms on the CPU, 300 times the page's GPT's
// 0.064 ms, so its sample is bounded at 1,000 ids, about 20 s (step 10 of
// tasks/10-gpt2.md). Its score of 10,000 characters of Shakespeare, 2,805 of its
// tokens, takes 5 s. A fine-tune of GPT-2 has its shape and draws at its
// speed, 19 ms an id, so its sample is bounded as GPT-2's (step 11 of
// tasks/12-finetune.md).
const maxPrompt, maxSample, maxGPT2Sample = 10000, 10000, 1000

// Source is the model that Sample and Score use (step 10 of tasks/10-gpt2.md),
// as the API's key "model" names it: Ours, the session's model, which Build
// builds or Load loads and which trains here; or GPT2, GPT-2 (124M) as OpenAI
// trained it, which the session reads from its data directory as gpt2.Load
// does, the first time it is used, and keeps, about 2.5 GB. GPT-2 needs no model
// of the session's and changes nothing of it: its sample or its score while
// Training is served between two steps, as the session's own are. So the same
// text is scored by both, piece by piece, and in bits per byte (Score.Bits).
type Source string

const (
	Ours Source = ""
	GPT2 Source = "gpt2"
)

// check returns an error unless src is Ours or GPT2.
func (src Source) check() error {
	if src != Ours && src != GPT2 {
		return fmt.Errorf("studio: the model %q, want %q for the session's or %q for GPT-2", string(src), string(Ours), string(GPT2))
	}
	return nil
}

// Device is where Train and Resume run the passes of a run, its forward and
// backward passes and its evaluations, as the API's key "device" names it:
// CPU, the model's own, or GPU, a gpu.Model over the model's memory, as
// cmd/train -gpu runs them (step 8 of tasks/10b-gpu.md), for a GPT at a
// dropout of 0 (D7 there). The optimizer, the samples, the scores and the
// checkpoints stay on the CPU, on the same numbers (D8 there). A device is
// not the recipe's: like cmd/train's -gpu, it does not fix a run, whose
// numbers on the GPU lie within derivation 6's noise floor there of the
// CPU's, and not on its bits. The user asked for it at the review of step 13
// of tasks/11-modern.md, where D16 had left the GPU out of the studio.
type Device string

const (
	CPU Device = ""
	GPU Device = "gpu"
)

// Status is a copy of what the page shows of a session (D12), taken at one
// moment, so that its fields agree with each other. Its JSON (D10, json.go)
// has the keys of its tags, and those of statusJSON for the fields tagged
// "-": the last point and the numbers that may be NaN, which it writes as
// null.
type Status struct {
	State State `json:"state"`

	// Built is the number of the session's model: 1 for the first that Build
	// built, one more for each later one, and 0 while Empty. A sample, a score
	// and their errors are of one model, so the page forgets those it shows once
	// a status has another number (D12).
	Built int `json:"built"`

	Recipe  *recipe.Recipe `json:"recipe"`  // nil while Empty
	Command string         `json:"command"` // the command that runs Recipe, on the device of its last run (commandLine, done-when 2)
	Params  int            `json:"params"`  // the model's parameters
	Step    int            `json:"step"`    // the steps done
	Steps   int            `json:"steps"`   // the recipe's steps
	Last    *trainer.Point `json:"-"`       // the last point of the log; nil before the first

	// Resumable is whether Resume is allowed: the session is Done, with a model
	// that has not diverged and has steps left. The page enables Resume by it.
	Resumable bool `json:"resumable"`

	// Chat is whether the model can hold a conversation (D1 of
	// tasks/13-conversation.md): a chat model that has not diverged. Said counts
	// the changes of that conversation, so that a page that has shown another
	// count, or another Built, reads Talk again.
	Chat bool `json:"chat"`
	Said int  `json:"said"`

	// The run's times (D17), in seconds, its evaluations and the samples drawn
	// in it included, since it started or was last resumed. Elapsed is the run's
	// so far, or the whole run's once it has ended, and 0 before it starts and
	// for a model loaded and not resumed; PerSec is the steps done in that time
	// over Elapsed, 0 before the first of them; Left is the time to the last
	// step at PerSec while training, NaN before the first of those steps, when
	// PerSec is 0, or when not training; Evaluating is the share of Elapsed spent
	// evaluating the points of the log.
	Elapsed, PerSec, Left, Evaluating float64 `json:"-"`

	Baseline float64 `json:"-"` // the counted bigram's val loss, the line to beat (recipe.Corpus.Baseline)

	// What 1 nat is in bits per byte (recipe.Corpus.BitsPerNat), at the
	// positions of Last.Train, and at those of Last.Val and Baseline. So the
	// page shows what cmd/mlp's report shows.
	TrainBits float64 `json:"trainBits"`
	ValBits   float64 `json:"valBits"`

	Note string `json:"note"` // why the run ended, once it has (note), after where it was resumed or loaded from
	Err  string `json:"err"`  // the message of the last action, if it failed: Build, Train, Sample, Score or Say

	// The runs of the session that have ended, numbered from 1 in the order
	// they ended (D15), and the runs of the checkpoints it loaded. A run joins
	// them in the change that leaves it Done, so a Done status's model is the
	// last of them; a run resumed joins them again when it ends, with its whole
	// log. Status never leaves it nil, so that its JSON is a list.
	Runs []RunSummary `json:"runs"`
}

// RunSummary is what the page lists of a run that has ended (D15),
// finished, stopped or diverged, or of a checkpoint loaded. Its JSON (json.go)
// writes Val as null when it is not finite.
type RunSummary struct {
	N       int           `json:"n"` // numbered from 1
	Recipe  recipe.Recipe `json:"recipe"`
	Shape   string        `json:"shape"`   // Recipe.Shape
	Command string        `json:"command"` // as Status.Command
	Note    string        `json:"note"`    // why it ended, as Status.Note
	Steps   int           `json:"steps"`   // the steps done: the step of its last point
	Val     float64       `json:"-"`       // the val loss of its last point; NaN or ±Inf if it diverged there
	ValBits float64       `json:"valBits"` // what 1 nat of Val is in bits per byte, as Status.ValBits
}

// Score is what a model makes of a text (D18, step 11 of tasks/07-gpt.md): the
// loss of each of its pieces, the surprise of the model at it,
//
//	ℓ_t = −ln p(x_t | x_{t−n}, …, x_{t−1})   (nats, recipe.Model's Losses)
//
// at the steps done when it was scored. On characters a piece is one character
// and one id. On tokens it is as few tokens as make whole characters (cut), and
// its loss the sum over them, so a character whose token is half of it has two
// tokens over it. The context of the first ids reaches before the text, into
// the ids of an empty prompt (lm.start): the line breaks of recipe.Recipe.Pad on
// a text, as those of a short prompt (recipe.Corpus.Prompt), and <|endoftext|>
// on stories and for GPT-2. So every piece is scored, the first as the start of
// a line, a story or a document. Its JSON (json.go) writes Losses as "loss",
// and a loss, a Mean or Bits that is not finite as null.
//
// Bits is the text's loss in bits for each of its B bytes of UTF-8, the one
// loss that compares models of different tokenizers (derivation 6 of
// tasks/06-bpe.md, step 10 of tasks/10-gpt2.md):
//
//	bits = Σ_t ℓ_t / (B · ln 2)
//
// over every id of the text, since the ids decode to its bytes, each once.
type Score struct {
	Pieces  []string  `json:"pieces"`  // the text's pieces, in order, which join to the text
	Tokens  []int     `json:"tokens"`  // the ids of each piece, 1 each on characters
	Losses  []float64 `json:"-"`       // ℓ of each piece; NaN or +Inf where the logits are not finite
	Mean    float64   `json:"-"`       // the mean loss of an id: the text's loss, as the val loss is the val split's
	Bits    float64   `json:"-"`       // the text's loss in bits per byte
	Uniform float64   `json:"uniform"` // ln V: the loss of every id under a uniform guess
	Unit    string    `json:"unit"`    // what an id is: "character" or "token" (recipe.Corpus.Unit)
	Step    int       `json:"step"`    // the steps done; 0 for GPT-2, which does none here
}

// Session is the studio's one session (D3): at most one model, its recipe,
// its log and its ticks, and the runs that have ended (D15). Its methods may
// be called from any goroutine.
//
// The owner, a goroutine that NewSession starts, runs every use of the model:
// Build, Train, Sample, Score and Say are commands that it takes from cmds.
// While it trains, it takes one in every tick, between two steps, where the
// model is consistent (design note 2): a sample and a score are served there,
// and Build and Train are refused. While it draws a reply, it takes one between
// two ids, and refuses it. A command that the state does not allow is refused at
// once, without waiting for the owner, and the owner checks again when it takes
// it. Stop needs no owner: it closes the run's Done, as StopReply ends the
// reply's context.
//
// What the others read is published under mu: the owner writes it there, and
// every reader copies it out, so that no lock is held over a step and no
// reader touches a tensor.
type Session struct {
	dataDir string
	ckptDir string        // the directory of checkpoints that Save writes and Load reads (checkpoints.go)
	cmds    chan command  // to the owner
	quit    chan struct{} // closed by Close: the owner returns
	ended   chan struct{} // closed once the owner has returned

	// gpt2 is GPT-2 once the owner has loaded it (loadGPT2): nil before its
	// first use. It is the owner's alone.
	gpt2 *lm

	mu     sync.Mutex // guards the fields below, and those of m
	state  State
	m      *model // nil while Empty
	built  int    // Status.Built: the models built so far
	runs   []ended
	err    string
	closed bool
	subs   map[chan struct{}]struct{} // Subscribe's channels
}

// ended is a run that has ended (D15), or a checkpoint loaded: its summary,
// and its log of points for the compare chart, a few kB. Neither changes once
// the run has ended, and runs is only appended to, so that a reader that took
// runs under the mutex may go on reading them once it has released it. The
// model and its ticks are not kept.
type ended struct {
	summary RunSummary
	log     []trainer.Point
}

// lm is a model as Sample and Score use it, with the conventions of its text
// (step 10 of tasks/10-gpt2.md): the session's, on its corpus (ours), or GPT-2,
// on its own (pretrained). Its fields are the owner's to use, and never change.
type lm struct {
	net      recipe.Model
	tok      tokenizer.Tokenizer
	unit     string                                  // what an id is: "character" or "token"
	start    func(text string) ([]uint16, error)     // the ids that a sample continues; of "", the context of a text scored
	template bool                                    // a chat model, whose prompt is a user's turn in its template: a sample shows the prompt so
	ends     func(id uint16) bool                    // whether id ends a sample
	most     int                                     // the most ids that a sample draws
	losses   func(ids []uint16, pos []int) []float64 // the loss of each position of pos, as Score reads them
}

// ours returns the lm of the run x on the corpus c: its model, which scores a
// text at the stride 1, and the corpus's conventions. A prompt is padded to
// recipe.Recipe.Pad as recipe.Corpus.Prompt pads it, after <|endoftext|> on
// stories, which ends a sample there (D14 of tasks/09-inference.md). On a chat
// corpus it is a user's turn in the template, and so is a text scored, the
// model's reply to an empty one; nothing ends a sample, which continues the
// template past the reply's <|end|> (D13 of tasks/12-finetune.md). A fine-tune
// of GPT-2 draws at GPT-2's speed, and is bounded as GPT-2 is.
func ours(x *recipe.Run, c *recipe.Corpus) lm {
	pad, most := x.Recipe.Pad(), maxSample
	if x.Recipe.Base != "" {
		most = maxGPT2Sample
	}
	return lm{net: x.Model, tok: c.Tok, unit: c.Unit, template: c.Chat != nil, ends: c.Ends, most: most, losses: x.Model.Losses,
		start: func(text string) ([]uint16, error) { return c.Prompt(text, pad) }}
}

// pretrained returns the lm of GPT-2, m with its tokenizer tok, as gpt2.Load
// reads them (step 10 of tasks/10-gpt2.md). A prompt is gpt2.Prompt's, as
// cmd/sample -gpt2 draws from it: the text with nothing in front, and
// <|endoftext|> alone for an empty one, which is so the context of a text
// scored, the start of a document. <|endoftext|> ends a sample, as it ends a
// document. A text scored is read at the stride T/2 (gpt.Config.LogStride),
// the shift of Generate: within the window of T = 1,024 ids that is the stride
// 1, and past it each id reads 513 to 1,024 ids before it, for a pass of the
// window every 512 ids, where the stride 1 takes one for every id: a text of
// 1,100 ids took 64 s at the stride 1, in 77 passes, and one of 2,805 takes 5 s
// at T/2.
func pretrained(m *gpt.Model, tok *tokenizer.BPE) lm {
	eot, _ := tok.Special(tokenizer.EndOfText) // gpt2.Load's tokenizer has it, the last id
	return lm{net: m, tok: tok, unit: "token", most: maxGPT2Sample,
		start:  func(text string) ([]uint16, error) { return gpt2.Prompt(tok, text), nil },
		ends:   func(id uint16) bool { return int(id) == eot },
		losses: func(ids []uint16, pos []int) []float64 { return m.LossesAt(ids, pos, m.Config.LogStride()) }}
}

// model is a model built by Build or loaded by Load, and what its run has
// published. The owner writes its fields under the session's mutex, and only
// appends to ticks and log, so that a reader that took them under the mutex
// may go on reading them once it has released it: what it took is never
// written again (snapshot).
type model struct {
	lm lm // what Sample and Score use of it: the run's model on its corpus (ours)

	recipe   recipe.Recipe
	command  string
	corpus   *recipe.Corpus
	run      *recipe.Run // its Model and Opt are the owner's alone
	params   int
	baseline float64

	trainBits, valBits float64 // Status.TrainBits and ValBits

	// base is the steps done before the first of ticks: 0 for a model built,
	// and the checkpoint's step for a model loaded, since a checkpoint keeps
	// the points of its log but not the ticks of its steps. Tick i is step
	// base + i + 1.
	base int

	// saved is the state of the run's loop at its last point (trainer.State),
	// which Save writes with the model and a run starts from: nil for a model
	// built, whose run starts at step 0; once Done, the last state that
	// trainer.Run gave Config.Save, or the checkpoint's for a model loaded.
	// Neither Save nor Resume takes a model that diverged (allows), so its
	// state is never read. It is the owner's alone.
	saved *trainer.State

	talk *talk // the conversation with a chat model that has not diverged, and nil for any other (talk.go)

	stop       chan struct{} // the run's Done, closed by Stop
	ticks      []trainer.Tick
	log        []trainer.Point
	first      int           // the steps done when the run started or was resumed, for its speed
	start, end time.Time     // of the run since then: zero before it starts, and end until it ends
	evaluating time.Duration // the time spent evaluating the points logged since then (D17)
	diverged   bool          // the run has ended on a point that Diverged, as cmd/mlp tests it
	note       string
}

// step returns the steps that m has done.
func (m *model) step() int { return m.base + len(m.ticks) }

// summary returns what the list of runs shows of m once its run has ended or
// it has been loaded, as the n-th run: its recipe, its note, and its last point.
func (m *model) summary(n int) RunSummary {
	last := m.log[len(m.log)-1]
	return RunSummary{N: n, Recipe: m.recipe, Shape: m.recipe.Shape(), Command: m.command, Note: m.note,
		Steps: last.Step, Val: last.Val, ValBits: m.valBits}
}

// command is an action that the owner runs. Its f gives the action's answer,
// which do waits for, and then, if not nil, what the owner runs after
// answering: a run, so that Train returns as soon as the run has started.
type command struct {
	f      func() (then func(), err error)
	answer chan error // capacity 1, so that the owner never waits on it
}

// NewSession returns an Empty session that loads its corpora from dataDir and
// keeps its checkpoints in ckptDir, which Save creates if it does not exist,
// and starts its owner. Close ends the owner.
func NewSession(dataDir, ckptDir string) *Session {
	s := &Session{dataDir: dataDir, ckptDir: ckptDir, cmds: make(chan command), quit: make(chan struct{}),
		ended: make(chan struct{}), state: Empty, subs: map[chan struct{}]struct{}{}}
	go s.own()
	return s
}

// own is the owner: it serves commands one at a time until Close.
func (s *Session) own() {
	defer close(s.ended)
	for {
		select {
		case c := <-s.cmds:
			s.serve(c)
		case <-s.quit:
			return
		}
	}
}

// serve runs c in the owner, answers it, and then runs what c leaves to run.
func (s *Session) serve(c command) {
	then, err := c.f()
	c.answer <- err
	if then != nil {
		then()
	}
}

// poll serves at most one command, if one waits, in the owner between two steps
// of a run or two ids of a reply: one, so that a client that keeps asking cannot
// hold either.
func (s *Session) poll() {
	select {
	case c := <-s.cmds:
		s.serve(c)
	default:
	}
}

// do has the owner run f for the action a, if the state allows a, and
// returns f's error: an error wrapping ErrState at once if the state does not
// allow a, and again if it no longer does when the owner takes the command or
// once the session is closed. It records the outcome in Err.
func (s *Session) do(a action, f func() (then func(), err error)) error {
	err := s.allowed(a)
	if err == nil {
		c := command{answer: make(chan error, 1), f: func() (func(), error) {
			if err := s.allowed(a); err != nil {
				return nil, err
			}
			return f()
		}}
		select {
		case s.cmds <- c:
			err = <-c.answer
		case <-s.quit:
			err = s.allowed(a) // closed: Close sets closed before it closes quit
		}
	}
	s.record(err)
	return err
}

// allowed returns nil if the session's state allows a, and otherwise an
// error wrapping ErrState that says why.
func (s *Session) allowed(a action) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.allows(a)
}

// allows is allowed, with s.mu held.
func (s *Session) allows(a action) error {
	switch {
	case s.closed:
		return fmt.Errorf("%w: %s: the session is closed", ErrState, a)
	case !slices.Contains(needs[a], s.state):
		names := make([]string, len(needs[a]))
		for i, st := range needs[a] {
			names[i] = string(st)
		}
		return fmt.Errorf("%w: %s while %s (%s needs %s)", ErrState, a, s.state, a, strings.Join(names, ", "))
	case a == sample && s.m.diverged:
		return fmt.Errorf("%w: sample from a model that diverged at step %d", ErrState, s.m.step())
	case (a == save || a == resume) && s.m.diverged:
		return fmt.Errorf("%w: %s a model that diverged at step %d", ErrState, a, s.m.step())
	case a == resume && s.m.step() == s.m.recipe.Steps:
		return fmt.Errorf("%w: resume while done: the run has done all its %d steps", ErrState, s.m.recipe.Steps)
	case a == resume && s.m.corpus.Chat != nil:
		return fmt.Errorf("%w: resume a fine-tune, whose masked passes train in cmd/train -resume (D9 of tasks/12-finetune.md)", ErrState)
	case a == say || a == again || a == fresh:
		return s.m.allowsTalk(a)
	}
	return nil
}

// record sets Err to the message of err, or to "" if err is nil, and
// notifies the subscribers if that changes it.
func (s *Session) record(err error) {
	msg := ""
	if err != nil {
		msg = err.Error()
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.err != msg {
		s.err = msg
		s.notify()
	}
}

// update changes the session with f under the mutex, and notifies the
// subscribers. Once the session is closed it also stops what f has started: a
// run or a reply that the owner began as Close came, and that Close did not see.
func (s *Session) update(f func()) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f()
	if s.closed {
		s.stopAll()
	}
	s.notify()
}

// notify tells every subscriber of a change, with s.mu held, without waiting
// for any (design note 4): a channel that already holds a notification keeps
// it, and the subscriber reads the status after this change too.
func (s *Session) notify() {
	for ch := range s.subs {
		select {
		case ch <- struct{}{}:
		default:
		}
	}
}

// Build builds a fresh model from r (D3), in place of the session's model if
// it has one: r passes Check, its corpus is loaded from the session's data
// directory, and recipe.New builds its model, optimizer and schedule. It is
// allowed while Empty, Ready or Done, and leaves the session Ready, with the
// next number in Built. It returns Check's error or Load's, an error for a
// fine-tune, whose corpus is a chat corpus, and leaves the session as it was,
// or an error wrapping ErrState. A fine-tune starts from GPT-2 and trains its
// masked passes in cmd/train (D10 of tasks/12-finetune.md); its checkpoint
// loads here (Load).
func (s *Session) Build(r recipe.Recipe) error {
	return s.do(build, func() (func(), error) {
		if err := r.Check(); err != nil {
			return nil, err
		}
		c, err := recipe.Load(s.dataDir, r)
		if err != nil {
			return nil, err
		}
		if c.Chat != nil {
			return nil, fmt.Errorf("studio: build a fine-tune on %s: it starts from GPT-2 in cmd/train -base gpt2, and its checkpoint loads here (D10 of tasks/12-finetune.md)", r.Corpus)
		}
		m := newModel(recipe.New(r, c), c)
		s.update(func() { s.state, s.m, s.built = Ready, m, s.built+1 })
		return nil, nil
	})
}

// newModel returns the model of the run x on the corpus c, as Build and Load
// make it, with what the status shows of it before it trains: its counted
// bigram, and what 1 nat is in bits per byte at its train and val columns, at
// the positions they score (recipe.Corpus.Targets). A chat corpus has no
// counted bigram (Baseline's NaN), as a report has none (step 11 of
// tasks/12-finetune.md).
func newModel(x *recipe.Run, c *recipe.Corpus) *model {
	baseline, _ := c.Baseline()
	return &model{lm: ours(x, c), recipe: x.Recipe, command: commandLine(x.Recipe, CPU), corpus: c, run: x,
		params: x.Model.NumParams(), baseline: baseline, trainBits: c.BitsPerNat(c.Targets(x.TC.Sample(x.Train, x.Val))),
		valBits: c.BitsPerNat(c.Targets(x.Val))}
}

// commandLine returns the command that runs r on the device on (done-when 2,
// done-when 6 of tasks/07-gpt.md): "go run" of the program of r's model, and
// r.Args, then -gpu on the GPU.
func commandLine(r recipe.Recipe, on Device) string {
	program := "go run ./cmd/mlp"
	if r.Model == recipe.GPT {
		program = "go run ./cmd/train"
	}
	args := append([]string{program}, r.Args()...)
	if on == GPU {
		args = append(args, "-gpu")
	}
	return strings.Join(args, " ")
}

// Train starts training the model just built, for its recipe's steps, its
// passes on the device on, and returns once the run has started (D3, D7):
// the run goes on in the owner. It is allowed while Ready only, and leaves
// the session Training; the run leaves it Done. It returns an error wrapping
// ErrState otherwise, or passes's, and then leaves the session as it was.
func (s *Session) Train(on Device) error {
	return s.do(train, func() (func(), error) { return s.begin(on) })
}

// Resume continues the run of the session's model from its last point, to its
// recipe's last step, as trainer.Run does from a State (D12 of
// tasks/08-tinystories.md): a run that Stop ended, in this session or in the
// one that saved its checkpoint, goes on as if it had never stopped. Its log
// goes on from the points it has, and its time and speed start again. It returns
// once the run has started, as Train does. It is allowed while Done, for a model
// that has not diverged and has steps left, and leaves the session Training; the
// run leaves it Done, and joins the session's runs again. It returns an error
// wrapping ErrState otherwise. Its passes run on the device on, which may be
// another than that of the run before: the numbers are the same (Device). It
// returns passes's error as Train does.
func (s *Session) Resume(on Device) error {
	return s.do(resume, func() (func(), error) { return s.begin(on) })
}

// begin starts the run of the session's model, in the owner, for Train and
// Resume, which needs tells apart, with its passes on the device on: it
// leaves the session Training, with the run's time and speed counted from
// now and the command of the device, and returns the run, for do to run once
// it has answered, which gives up the device's passes once it ends. It
// returns passes's error, and then changes nothing.
func (s *Session) begin(on Device) (func(), error) {
	m, _ := s.current()
	p, release, err := passes(m.run, on)
	if err != nil {
		return nil, err
	}
	s.update(func() {
		m.stop, m.start, m.end, m.first, m.evaluating = make(chan struct{}), time.Now(), time.Time{}, m.step(), 0
		m.note, m.command = "", commandLine(m.recipe, on)
		s.state = Training
	})
	return func() {
		defer release()
		s.run(m, p)
	}, nil
}

// passes returns what runs the passes of x on the device on, and what gives
// it up once the run has ended: x's model on the CPU, with nothing to give
// up, and on the GPU a gpu.Model over its memory, which Release gives up,
// with room made for the run's largest passes before its first step
// (gpu.Model.Reserve of recipe.Run.LargestPass, D9 of tasks/12b-cuda.md). It
// returns an error for a device that is neither, and on the GPU for an MLP,
// which has no passes there, where there is no GPU (gpu.ErrNoDevice), for a
// dropout above 0 (gpu.NewModel), and for passes past the device's memory
// (Reserve), holding nothing then.
func passes(x *recipe.Run, on Device) (trainer.Model, func(), error) {
	switch on {
	case CPU:
		return x.Model, func() {}, nil
	case GPU:
		m, ok := x.Model.(*gpt.Model)
		if !ok {
			return nil, nil, fmt.Errorf("gpu: the GPU runs a GPT's passes, and the model is an %s", x.Recipe.Model)
		}
		c, err := gpu.New()
		if err != nil {
			return nil, nil, fmt.Errorf("gpu: %w", err)
		}
		g, err := gpu.NewModel(c, m)
		if err != nil {
			return nil, nil, err
		}
		if err := g.Reserve(x.LargestPass()); err != nil {
			g.Release()
			return nil, nil, err
		}
		return g, g.Release, nil
	}
	return nil, nil, fmt.Errorf("studio: the device %q, want %q for the CPU or %q for the GPU", string(on), string(CPU), string(GPU))
}

// run trains m in the owner with trainer.Run and its recipe's settings, its
// passes run by p, the model's own or the GPU's (passes), from the state of its
// last point (model.saved), or from step 0 for a model built, which has none,
// with the hooks of D6. Each tick is published, and then the owner serves at most
// one command (poll); each point is published with the time of its evaluation,
// from the end of the last tick to the point (D17). Once trainer.Run returns, the
// run is Done, with its note, and its model has diverged if its last point has;
// in the same change, the run joins the session's runs (D15), and m keeps the
// state of its last point: the last that trainer.Run gave Config.Save, or the one
// it started from if it gave none.
func (s *Session) run(m *model, p trainer.Model) {
	x, c := m.run, m.corpus
	tc := x.TC
	from := m.saved
	saved := from
	tc.Done, tc.From = m.stop, from
	tc.Save = func(st trainer.State) error {
		saved = &st
		return nil
	}
	mark := m.start // the end of the last tick
	tc.Tick = func(k trainer.Tick) {
		s.update(func() { m.ticks = append(m.ticks, k) })
		s.poll()
		mark = time.Now()
	}
	tc.Report = func(p trainer.Point) {
		d := time.Since(mark)
		s.update(func() {
			m.log = append(m.log, p)
			m.evaluating += d
		})
	}
	log := trainer.Run(p, c.IDs, x.Train, x.Val, x.Opt, tc)
	last := log[len(log)-1]
	why := note(last, m.recipe.Steps, tc.LR)
	if from != nil {
		why = fmt.Sprintf("resumed at step %d: %s", from.Step, why)
	}
	s.update(func() {
		m.end, m.note, m.diverged, m.saved = time.Now(), why, last.Diverged(), saved
		s.done(m)
	})
}

// done leaves the session Done with m, its model, which has just ended its run
// or been loaded, and adds m's run to the session's runs (D15), with s.mu held.
func (s *Session) done(m *model) {
	s.state = Done
	s.runs = append(s.runs, ended{m.summary(len(s.runs) + 1), m.log})
}

// note says why a run whose last point is last ended: it diverged (Point's
// Stopped and Diverged), it was stopped before its steps were done, with the
// rate it would have had next and the rate its schedule ends at (design note
// 3: stopping is not shortening), or it is done.
func note(last trainer.Point, steps int, lr optim.Schedule) string {
	switch {
	case last.Stopped():
		return fmt.Sprintf("diverged at step %d: the minibatch loss is not finite", last.Step)
	case last.Diverged():
		return fmt.Sprintf("diverged at step %d: the val loss is not finite", last.Step)
	case last.Step < steps:
		return fmt.Sprintf("stopped at step %d of %d; the rate is still %.3g, not the schedule's end, %.3g",
			last.Step, steps, lr(last.Step), lr(steps-1))
	}
	return fmt.Sprintf("done: %d steps", steps)
}

// Stop stops the run (D6, D7): it closes the run's Done, and leaves the
// session Stopping until the run has logged its last point. It does nothing
// unless the session is Training, and never waits.
func (s *Session) Stop() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.stopRun()
}

// stopRun is Stop, with s.mu held.
func (s *Session) stopRun() {
	if s.state == Training {
		s.state = Stopping
		close(s.m.stop)
		s.notify()
	}
}

// Piece is a part of a text that a sample shows (D13 of tasks/12-finetune.md):
// a run of text, or one special token, by its name, which the page shows apart
// from the text, since a special token is no text: Decode writes its name, and
// a text that holds the name encodes to other ids (D9 of tasks/06-bpe.md).
type Piece struct {
	Text    string `json:"text"`
	Special bool   `json:"special,omitempty"`
}

// Drawn is a sample as Sample draws it: the prompt as the page shows it, the
// text that the model drew after it, and the steps done when it was drawn. The
// prompt is the text given, or a chat model's turn in its template, as the
// model reads it (D13 of tasks/12-finetune.md).
type Drawn struct {
	Prompt []Piece `json:"prompt"`
	Text   []Piece `json:"text"`
	Step   int     `json:"step"`
}

// pieces returns ids, of tok's vocabulary, as Pieces: each run of ids that are
// not special tokens' as one text, decoded, with U+FFFD for each run of bytes
// that is not UTF-8 (D14 of tasks/07-gpt.md), and each special token's id
// alone, as its name (tokenizer.BPE.IsSpecial). A run of text is never empty,
// and a tokenizer of characters has no special tokens.
//
// Contract:
//   - the pieces' texts in a row are strings.ToValidUTF8 of tok.Decode(ids)
//     with "\uFFFD": a special token's name is ASCII, so it ends a run of
//     invalid bytes before it and starts none after it
//   - no two text pieces are neighbours
//
// Panics for an id outside tok's vocabulary.
func pieces(tok tokenizer.Tokenizer, ids []uint16) []Piece {
	special := func(id uint16) bool { return false }
	if b, ok := tok.(interface{ IsSpecial(id int) bool }); ok { // a BPE
		special = func(id uint16) bool { return b.IsSpecial(int(id)) }
	}
	decode := func(ids []uint16) string {
		text, err := tok.Decode(dataset.Ints(ids))
		if err != nil {
			panic("studio: pieces: " + err.Error())
		}
		return strings.ToValidUTF8(text, "\uFFFD")
	}
	ps := []Piece{}
	for len(ids) > 0 {
		if special(ids[0]) {
			ps, ids = append(ps, Piece{Text: decode(ids[:1]), Special: true}), ids[1:]
			continue
		}
		n := 1
		for n < len(ids) && !special(ids[n]) {
			n++
		}
		ps, ids = append(ps, Piece{Text: decode(ids[:n])}), ids[n:]
	}
	return ps
}

// Sample draws at most n ids after prompt from the model of src (D9 of
// tasks/04-mlp.md) by the sampler sp, nil for plain sampling, with the RNG of
// seed, and returns them, with the prompt and the steps done when they were
// drawn (Drawn). It draws through the model's Generate, which a GPT runs
// through its cache, and stops at the first id that ends a sample (lm.ends),
// which it drops (recipe.Continue, D14 of tasks/09-inference.md): <|endoftext|>
// on a corpus of stories and for GPT-2. A token can be half a character, so
// what is not UTF-8 shows as U+FFFD (D14 of tasks/07-gpt.md). The prompt is the
// lm's start: padded to recipe.Recipe.Pad as recipe.Corpus.Prompt does, a chat
// model's turn in its template, or GPT-2's (Source); the Drawn shows the prompt
// as given, or a chat model's as it reads it. Each special token shows by its
// name (pieces). While Training it is served between two steps, and changes no
// number of the run (design note 2). It returns an error for a src that is
// neither Ours nor GPT2, for n outside 0 … 10,000, or 0 … 1,000 for GPT-2 and a
// fine-tune of it, a prompt of more than 10,000 characters or one that the
// vocabulary cannot encode, a sampler that fails nn.Sampler.Check, and GPT-2's
// files that gpt2.Load refuses; an error wrapping ErrState for the session's
// model before the first Build, or one that diverged.
func (s *Session) Sample(src Source, prompt string, n int, seed uint64, sp *nn.Sampler) (Drawn, error) {
	most := maxSample
	if src == GPT2 {
		most = maxGPT2Sample
	}
	err := src.check()
	switch {
	case err != nil:
	case n < 0 || n > most || utf8.RuneCountInString(prompt) > maxPrompt:
		err = sampleBounds(n, prompt, most)
	default:
		if bad := sp.Check(); bad != nil {
			err = fmt.Errorf("studio: sample: %w", bad)
		}
	}
	if err != nil {
		s.record(err)
		return Drawn{}, err
	}
	var d Drawn
	err = s.with(sample, src, func(l *lm, at int) error {
		if n > l.most { // a fine-tune of GPT-2
			return sampleBounds(n, prompt, l.most)
		}
		ids, err := l.start(prompt)
		if err != nil {
			return err
		}
		out, err := drawSample(l, tensor.NewRNG(seed), ids, n, sp)
		if err != nil {
			return err
		}
		shown := []Piece{}
		switch {
		case l.template:
			shown = pieces(l.tok, ids)
		case prompt != "":
			shown = []Piece{{Text: prompt}}
		}
		d = Drawn{Prompt: shown, Text: pieces(l.tok, out), Step: at}
		return nil
	})
	return d, err
}

// sampleBounds is Sample's error for n ids after prompt, when a sample draws
// at most most ids.
func sampleBounds(n int, prompt string, most int) error {
	return fmt.Errorf("studio: a sample of %d ids after a prompt of %d characters, want 0 to %d ids after at most %d characters",
		n, utf8.RuneCountInString(prompt), most, maxPrompt)
}

// with has the owner run f on the model of src, and records its error, as do
// does: with the session's model, if the state allows the action a, Sample or
// Score, and the steps it has done; or with GPT-2 (loadGPT2), in any state but
// Replying, at step 0. f may hold the owner for long: the model is the owner's,
// and so are the tensors that f reads.
func (s *Session) with(a action, src Source, f func(l *lm, step int) error) error {
	if src == GPT2 {
		return s.do(useGPT2, func() (func(), error) {
			l, err := s.loadGPT2()
			if err != nil {
				return nil, err
			}
			return nil, f(l, 0)
		})
	}
	return s.do(a, func() (func(), error) {
		m, at := s.current()
		return nil, f(&m.lm, at)
	})
}

// loadGPT2 returns GPT-2's lm (pretrained), which it reads from the session's
// data directory by gpt2.Load the first time, and keeps; it returns Load's
// error, and keeps nothing, so that a later call tries again. In the owner
// only.
func (s *Session) loadGPT2() (*lm, error) {
	if s.gpt2 == nil {
		m, tok, err := gpt2.Load(s.dataDir)
		if err != nil {
			return nil, err
		}
		l := pretrained(m, tok)
		s.gpt2 = &l
	}
	return s.gpt2, nil
}

// current returns the session's model and the steps it has done, for a
// command of the owner that uses the model, such as Sample or Say. Both are
// published under the mutex; the tensors of the model are the owner's.
func (s *Session) current() (m *model, step int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.m, s.m.step()
}

// drawSample is recipe.Continue of l by s, with its one panic left as an error
// wrapping ErrState: once the prompt, n and s are checked, it panics only for
// logits that are not finite. A model may diverge before its run ends on a
// point that shows it, in an update or in the step whose loss is not finite,
// and a panic in the owner would end the program.
func drawSample(l *lm, rng *tensor.RNG, prompt []uint16, n int, s *nn.Sampler) (ids []uint16, err error) {
	defer func() {
		if p := recover(); p != nil {
			err = fmt.Errorf("%w: sample: %v", ErrState, p)
		}
	}()
	ids, _ = recipe.Continue(l.net, l.ends, rng, prompt, n, s)
	return ids, nil
}

// Score scores text with the model of src (Score): the loss of each of its
// pieces. While Training it is served between two steps, as a sample is, and
// changes no number of the run (design note 2): the model evaluates, as Loss
// does. It returns an error for a src that is neither Ours nor GPT2, a text of
// no character or of more than 10,000, one that is not UTF-8 or one that the
// vocabulary cannot encode, and GPT-2's files that gpt2.Load refuses; an error
// wrapping ErrState for the session's model before the first Build. A model
// whose logits are not finite, as those of a model that diverged may be, scores
// NaN or +Inf.
func (s *Session) Score(src Source, text string) (Score, error) {
	bad := src.check()
	switch n := utf8.RuneCountInString(text); {
	case bad != nil:
	case n < 1 || n > maxPrompt:
		bad = fmt.Errorf("studio: score a text of %d characters, want 1 to %d", n, maxPrompt)
	case !utf8.ValidString(text):
		bad = errors.New("studio: score: a text that is not valid UTF-8")
	}
	if bad != nil {
		s.record(bad)
		return Score{}, bad
	}
	var sc Score
	err := s.with(score, src, func(l *lm, at int) error {
		ids, err := l.tok.Encode(text)
		if err != nil {
			return fmt.Errorf("studio: score: %w", err)
		}
		front, err := l.start("") // line breaks, or <|endoftext|>
		if err != nil {
			return err
		}
		pos := make([]int, len(ids))
		for i := range pos {
			pos[i] = len(front) + i
		}
		losses := l.losses(append(front, dataset.Uint16s(ids)...), pos)
		var sum float64
		for _, x := range losses {
			sum += x
		}
		pieces, tokens, summed := cut(l.tok, text, ids, losses)
		sc = Score{Pieces: pieces, Tokens: tokens, Losses: summed, Mean: sum / float64(len(losses)),
			Bits: sum / (math.Ln2 * float64(len(text))), Uniform: math.Log(float64(l.tok.Size())), Unit: l.unit, Step: at}
		return nil
	})
	return sc, err
}

// cut cuts text, valid UTF-8 that encodes to ids, into the pieces of a Score, and
// sums the loss of each id into its piece. A piece ends after an id that ends a
// character of text: on tokens that is not every id, since a token can be half a
// character (D5 of tasks/06-bpe.md), and then the piece runs on to the first token
// that ends one. So the pieces join to text, and each is at most as long as it has
// to be. On characters every id is a piece.
//
// Panics for an id outside tok's vocabulary, which no id of Encode is.
func cut(tok tokenizer.Tokenizer, text string, ids []int, losses []float64) (pieces []string, tokens []int, summed []float64) {
	start, end, n, sum := 0, 0, 0, 0.0
	for i, id := range ids {
		part, err := tok.Decode([]int{id})
		if err != nil {
			panic("studio: cut: " + err.Error()) // it cannot be: Score's ids are Encode's
		}
		end, n, sum = end+len(part), n+1, sum+losses[i]
		if end == len(text) || utf8.RuneStart(text[end]) {
			pieces, tokens, summed = append(pieces, text[start:end]), append(tokens, n), append(summed, sum)
			start, n, sum = end, 0, 0
		}
	}
	return pieces, tokens, summed
}

// Status returns a copy of the session's status.
func (s *Session) Status() Status {
	s.mu.Lock()
	defer s.mu.Unlock()
	st := Status{State: s.state, Built: s.built, Left: math.NaN(), Err: s.err, Runs: make([]RunSummary, len(s.runs))}
	for i, r := range s.runs {
		st.Runs[i] = r.summary
	}
	m := s.m
	if m == nil {
		return st
	}
	r := m.recipe
	st.Recipe, st.Command, st.Params, st.Baseline, st.Note = &r, m.command, m.params, m.baseline, m.note
	st.TrainBits, st.ValBits = m.trainBits, m.valBits
	st.Step, st.Steps, st.Resumable = m.step(), r.Steps, s.allows(resume) == nil
	if m.talk != nil {
		st.Chat, st.Said = true, m.talk.changes
	}
	if n := len(m.log); n > 0 {
		last := m.log[n-1]
		st.Last = &last
	}
	var elapsed time.Duration
	switch {
	case !m.end.IsZero():
		elapsed = m.end.Sub(m.start)
	case !m.start.IsZero():
		elapsed = time.Since(m.start)
	}
	if elapsed > 0 {
		st.Elapsed = elapsed.Seconds()
		st.PerSec = float64(st.Step-m.first) / st.Elapsed
		st.Evaluating = m.evaluating.Seconds() / st.Elapsed
	}
	if s.state == Training && st.PerSec > 0 {
		st.Left = float64(st.Steps-st.Step) / st.PerSec
	}
	return st
}

// Subscribe returns a channel of capacity 1 that receives a notification
// after every change of the status, and only then, and the function that ends
// the subscription. The session never waits for a subscriber (design note 4):
// changes made before a notification is read merge into it, so a subscriber
// that reads the status after each notification has seen the last change.
func (s *Session) Subscribe() (changed <-chan struct{}, cancel func()) {
	ch := make(chan struct{}, 1)
	s.mu.Lock()
	s.subs[ch] = struct{}{}
	s.mu.Unlock()
	return ch, func() {
		s.mu.Lock()
		delete(s.subs, ch)
		s.mu.Unlock()
	}
}

// snapshot returns a copy of the session's model as it is, for a reader that
// does not use the model itself, if the state allows a: a chart or the log.
func (s *Session) snapshot(a action) (model, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.allows(a); err != nil {
		return model{}, err
	}
	return *s.m, nil
}

// WriteCSV writes the log of the session's model as trainer.WriteCSV does, which
// is cmd/mlp's -csv (done-when 2): the points logged so far, only the header
// before training. It returns an error wrapping ErrState before the first
// Build, or the first error of w.
func (s *Session) WriteCSV(w io.Writer) error {
	m, err := s.snapshot(csv)
	if err != nil {
		return err
	}
	return trainer.WriteCSV(w, m.log)
}

// stopAll stops the run or the reply that the owner is at, if any, with s.mu
// held.
func (s *Session) stopAll() {
	s.stopRun()
	s.stopReply()
}

// Close stops a run or a reply, refuses every later action, the reads of Chart
// and WriteCSV too, and returns once the owner has ended. Status, Subscribe and
// Talk still work.
func (s *Session) Close() {
	s.mu.Lock()
	s.stopAll()
	if !s.closed {
		s.closed = true
		close(s.quit)
	}
	s.mu.Unlock()
	<-s.ended
}
