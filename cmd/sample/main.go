// Command sample streams a sample from the model of a checkpoint, at any
// setting of the sampler, through the cache (D13 of tasks/09-inference.md).
//
// Usage:
//
//	go run ./cmd/sample -ckpt file [flags]
//	go run ./cmd/sample -gpt2 [flags]
//
// -ckpt is a checkpoint of either model, as cmd/train -save and the studio
// write them. recipe.Resume loads it with the corpus and the tokenizer that its
// recipe names, from -data, as cmd/train -resume does. The model draws each id
// by nn.Sampler at the temperature -temp τ (1; 0 draws the most probable id),
// -topk k (0 keeps every id) and -topp p (1 keeps every id).
//
// The sample continues -prompt, in which \n stands for a newline, by at most -n
// ids drawn with the seed -seed. A prompt is padded as cmd/train pads it (D10
// of tasks/07-gpt.md), and on a corpus of stories it follows <|endoftext|>, as
// every story does in training; with -stop, the default, the first
// <|endoftext|> that the model writes ends the sample (D4). The ids are drawn
// by the model's Generate, through the cache, or with -cache=false by Sample,
// which computes the window again for every id: the reference, to compare.
// While the text fits in the window of T ids, the two draw the same ids (D3).
//
// The text is printed as it is drawn: the prompt, "▸", and each character once
// its bytes are complete, since a token can end inside one (tokenizer.Partial).
// A byte that cannot be UTF-8 prints as U+FFFD, as cmd/train prints a sample.
// The last line gives the ids drawn, the prefill's time, which is the time to
// the first id, then the time an id and the ids a second. Sample draws its n
// ids before any is printed and has no prefill, so its line gives the time an
// id of all n, the ids after an <|endoftext|> included.
//
// With -gpt2 in place of -ckpt, the model is GPT-2 (124M), which gpt2.Load
// reads from -data, where cmd/fetch downloads its four files (D10 of
// tasks/10-gpt2.md). Its prompt is the text as GPT-2's tokenizer encodes it,
// with no padding, since T = 1024, and nothing in front, as the prompt of
// Hugging Face's post on generation has nothing; an empty prompt is
// <|endoftext|> alone, the start of a document, from which GPT-2's
// unconditional samples are drawn. With -stop, the first <|endoftext|> that it
// writes ends the sample, as it ends a document.
//
// -corpus gives GPT-2 a corpus in its tokens, which cmd/tokenize -gpt2 writes
// into -data's tokens/, and the corpus's conventions, as a checkpoint's corpus
// gives them (step 9 of tasks/10-gpt2.md): on a corpus of stories a prompt
// follows <|endoftext|>, which with -stop ends a sample, and on a text an empty
// prompt is a line break and nothing ends a sample early. With it, -prompts
// continues the corpus's evaluation prompts, as below. -corpus needs -gpt2, and
// -prompts with -gpt2 needs -corpus.
//
// -chat q asks a chat model, the checkpoint of a fine-tune on the chat corpus
// oasst (cmd/train -base gpt2, tasks/12-finetune.md), the question q, in which
// \n stands for a newline, in place of -prompt (D13 there). The prompt is q as
// a user's turn in the chat template, after which the model's turn opens,
//
//	<|endoftext|><|user|>q<|end|><|assistant|>
//
// and it is printed so, the template's tokens by their names, before "▸". The
// sample is the model's reply, which with -stop the first <|end|> that it
// writes ends, unwritten. A reply runs at most to the end of the window, T ids,
// since past it the model would no longer read the question (D12 there), or
// -n ids if those are fewer; without -n, to the end of the window. With
// -stop=false the sample goes on past <|end|>, into what the model never
// learned to write: no role's token follows, since D6 weighed those targets
// 0, but plain text (step 11 there), every special token by its name. A chat model takes
// -chat, not -prompt or -prompts, and -chat needs a chat model. A fine-tune by
// LoRA (cmd/train -lora) is merged into its matrices before it draws
// (gpt.Model.Merge), the same function without the adapters' products
// (derivation 7 there).
//
// -prompts continues the corpus's evaluation prompts instead: the 44 of the
// TinyStories paper on tinystories, and the openings of 20 val stories on
// polishstories (recipe.Prompts). Each is continued -seeds k times, with the
// seeds 1 to k, as the sweep of D12 draws them, and printed as
// recipe.PrintContinuations prints them, each as soon as it is drawn: with
// -cache=false at the defaults, that is phase 8's report from its line
// "continuations of" on, byte for byte. The line before the last reads all of
// train's words, 20 s on TinyStories. The last line gives the ids drawn and
// their time, the prefills included. -prompts takes no -prompt, no -seed and
// no -stop=false, and -seeds needs -prompts.
//
// Every flag is checked before anything loads; a bad one, a checkpoint that
// Resume refuses, GPT-2's files that gpt2.Load refuses, a corpus of GPT-2's
// tokens that recipe.LoadTokens refuses or that another tokenizer cut, a model
// that diverged, a prompt that the vocabulary cannot encode, a corpus without
// evaluation prompts, a chat model without -chat or -chat without one, and a
// question that fills the window are errors before anything is printed. For
// example:
//
//	go run ./cmd/sample -ckpt checkpoints/mw85.ckpt -prompt 'Once upon a time' -temp 0.8 -topp 0.95
//	go run ./cmd/sample -ckpt checkpoints/mw85.ckpt -prompts -temp 0.7 -seeds 10   # the 44, as the sweep draws them
//	go run ./cmd/sample -ckpt checkpoints/mw85.ckpt -prompt 'Once' -n 1000 -cache=false   # through Sample, to compare
//	go run ./cmd/sample -gpt2 -prompt 'I enjoy walking with my cute dog' -temp 0 -n 40   # the post's greedy text
//	go run ./cmd/sample -gpt2 -corpus tinystories -prompts -topk 10   # GPT-2 on the 44, at M's setting
//	go run ./cmd/sample -ckpt checkpoints/phase12/final.ckpt -chat 'What is a prime?' -topp 0.95   # phase 12's chat model, at its sampler
package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"tolk/internal/cli"
	"tolk/internal/dataset"
	"tolk/internal/fetch"
	"tolk/internal/gpt"
	"tolk/internal/gpt2"
	"tolk/internal/nn"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/tokenizer"
)

// config holds the flag values, and the clock of the last line.
type config struct {
	ckpt, data string
	gpt2       bool             // sample GPT-2, read from data, in place of a checkpoint
	corpus     string           // with gpt2, the corpus in GPT-2's tokens whose conventions it takes; "": none
	prompt     string           // the text the sample continues, with \n for a newline
	chat       string           // with a chat model, the user's turn that it replies to, in place of prompt, with \n for a newline
	n          int              // the most ids that a sample draws
	nSet       bool             // whether -n was given: without it, a chat model's reply runs to the end of its window
	seed       uint64           // the seed of the one sample
	sampler    nn.Sampler       // -temp, -topk and -topp
	stop       bool             // on a corpus of stories and for GPT-2, end a sample at its first <|endoftext|>
	cache      bool             // draw by Generate; false: by Sample
	prompts    bool             // continue the corpus's evaluation prompts instead of -prompt
	seeds      int              // with prompts, continue each with the seeds 1 … seeds
	clock      func() time.Time // times the draws; nil: no time, so that a test's output repeats
}

func main() {
	cfg, err := parse(os.Args[1:])
	if errors.Is(err, flag.ErrHelp) {
		os.Exit(0)
	}
	if err != nil {
		os.Exit(2) // parse has printed the error and the usage
	}
	cfg.clock = time.Now
	if err := run(os.Stdout, cfg); err != nil {
		fmt.Fprintln(os.Stderr, "sample:", err)
		os.Exit(2)
	}
}

// parse returns the config of the command-line flags args. An error is the
// flag package's, which it has printed to stderr with the usage; -h gives
// flag.ErrHelp. Arguments after the flags are ignored. The values are checked
// by run (config.check).
func parse(args []string) (config, error) {
	var cfg config
	s := &cfg.sampler
	fs := flag.NewFlagSet(os.Args[0], flag.ContinueOnError) // as flag.CommandLine, for the usage
	fs.StringVar(&cfg.ckpt, "ckpt", "", "the checkpoint of the model, as cmd/train -save and the studio write it")
	fs.StringVar(&cfg.data, "data", "data", "directory with the corpora and GPT-2's files, and the tokens of cmd/tokenize in its tokens/")
	fs.BoolVar(&cfg.gpt2, "gpt2", false, "sample GPT-2 (124M), read from -data as cmd/fetch downloads it, in place of -ckpt")
	fs.StringVar(&cfg.corpus, "corpus", "", "with -gpt2, the corpus in GPT-2's tokens, as cmd/tokenize -gpt2 writes it, whose conventions and evaluation prompts the sample takes")
	fs.StringVar(&cfg.prompt, "prompt", "", `the text that the sample continues; \n stands for a newline`)
	fs.IntVar(&cfg.n, "n", recipe.ContinueIDs, "the most ids that a sample draws; with -chat, by default the room that the window leaves")
	fs.Uint64Var(&cfg.seed, "seed", 1, "random seed of the sample")
	fs.Float64Var(&s.Temp, "temp", 1, "temperature τ ≥ 0, which divides the logits; 0 draws the most probable id")
	fs.IntVar(&s.TopK, "topk", 0, "keep the k most probable ids; 0 keeps them all")
	fs.Float64Var(&s.TopP, "topp", 1, "keep the fewest most probable ids whose mass reaches p of theirs, in (0, 1]; 1 keeps them all")
	fs.StringVar(&cfg.chat, "chat", "", `with the checkpoint of a chat model, the user's turn that it replies to, in place of -prompt; \n stands for a newline`)
	fs.BoolVar(&cfg.stop, "stop", true, "on a corpus of stories and for GPT-2, end the sample at the first <|endoftext|> that the model writes; with -chat, the reply at its first <|end|>")
	fs.BoolVar(&cfg.cache, "cache", true, "draw through the cache; false: by Sample, which computes the window again for every id")
	fs.BoolVar(&cfg.prompts, "prompts", false, "continue the corpus's evaluation prompts instead: the 44 of the TinyStories paper on tinystories, the openings of 20 val stories on polishstories")
	fs.IntVar(&cfg.seeds, "seeds", 1, "with -prompts, continue each prompt with the seeds 1 to this")
	err := fs.Parse(args)
	fs.Visit(func(f *flag.Flag) { cfg.nSet = cfg.nSet || f.Name == "n" })
	return cfg, err
}

// check returns an error unless cfg is a sample that run can draw: a
// checkpoint or GPT-2, not both, -corpus only with GPT-2, a sampler that passes
// Check, which names the field by its flag, n ≥ 0 and seeds ≥ 1; with -prompts
// a corpus, a checkpoint's or GPT-2's -corpus, which has the prompts, no
// -prompt, no other -seed than 1 and no -stop=false, which it would not read;
// without it no other -seeds than 1; and -chat with a checkpoint, which may be
// a chat model's, not GPT-2, and with neither -prompt nor -prompts.
func (cfg config) check() error {
	switch {
	case cfg.ckpt == "" && !cfg.gpt2:
		return errors.New("no -ckpt: want the checkpoint of a model, as cmd/train -save writes it, or -gpt2")
	case cfg.ckpt != "" && cfg.gpt2:
		return errors.New("-ckpt with -gpt2: want one model to sample")
	case cfg.corpus != "" && !cfg.gpt2:
		return errors.New("-corpus without -gpt2: a checkpoint's corpus is its recipe's")
	case cfg.gpt2 && cfg.prompts && cfg.corpus == "":
		return errors.New("-prompts with -gpt2 and no -corpus: want the corpus in GPT-2's tokens whose evaluation prompts it continues")
	case cfg.chat != "" && cfg.gpt2:
		return errors.New("-chat with -gpt2: GPT-2 has no chat template; want the checkpoint of a chat model, a fine-tune on oasst")
	case cfg.chat != "" && cfg.prompt != "":
		return errors.New("-prompt with -chat, which is a chat model's prompt")
	case cfg.chat != "" && cfg.prompts:
		return errors.New("-prompts with -chat, which asks one question")
	case cfg.n < 0:
		return fmt.Errorf("n = %d, want ≥ 0", cfg.n)
	case cfg.seeds < 1:
		return fmt.Errorf("seeds = %d, want ≥ 1", cfg.seeds)
	case !cfg.prompts && cfg.seeds != 1:
		return fmt.Errorf("seeds = %d without -prompts: one sample takes its seed from -seed", cfg.seeds)
	case cfg.prompts && cfg.prompt != "":
		return errors.New("-prompt with -prompts, which continues the corpus's evaluation prompts")
	case cfg.prompts && cfg.seed != 1:
		return fmt.Errorf("seed = %d with -prompts, whose seeds are 1 to -seeds", cfg.seed)
	case cfg.prompts && !cfg.stop:
		return fmt.Errorf("-stop=false with -prompts, whose continuations end at the first %s (D4 of tasks/09-inference.md)",
			tokenizer.EndOfText)
	}
	return cfg.sampler.Check()
}

// run loads the model of cfg, from its checkpoint or GPT-2's files, and writes
// to w its sample, or with -prompts the continuations of its corpus's
// evaluation prompts. The first line names the model, and the second the
// setting; then the text, and the last line. It returns an error for flags that
// check refuses, before anything loads; for what fromCheckpoint or fromGPT2
// refuses, before anything is printed; and the first failed write.
func run(w io.Writer, cfg config) error {
	if err := cfg.check(); err != nil {
		return err
	}
	text := cfg.prompt
	if cfg.chat != "" { // check refuses both
		text = cfg.chat
	}
	prompt := strings.ReplaceAll(text, `\n`, "\n")
	load := fromCheckpoint
	if cfg.gpt2 {
		load = fromGPT2
	}
	src, err := load(cfg, prompt, source{end: tokenizer.EndOfText, shown: prompt, n: cfg.n})
	if err != nil {
		return err
	}
	out := cli.NewPrinter(w)
	out.Printf("%s\n", src.about)
	d := drawer{cfg: cfg, source: src}
	if cfg.prompts {
		err = d.continuations(out)
	} else {
		d.sample(out)
	}
	return errors.Join(err, out.Err())
}

// source is what run draws from, as a checkpoint or GPT-2 gives it (D10 of
// tasks/10-gpt2.md): the line that names the model, the model, its tokenizer,
// what its ids are, the id that ends a sample and its name, the ids that the
// one sample continues, the prompt as it is printed and the most ids drawn
// after it; or with -prompts the corpus whose evaluation prompts are
// continued, the prompts, and the length to which each is padded. A source on
// a corpus takes its conventions from it (onCorpus), and a chat model its own
// (onChat). The source that run gives a loader prints the prompt as it is, and
// draws at most -n ids, which <|endoftext|> ends.
type source struct {
	about   string               // the first line of the output, without its newline
	m       recipe.Model         // the model
	tok     tokenizer.Tokenizer  // its tokenizer
	unit    string               // what an id is: "character" or "token"
	ends    func(id uint16) bool // whether id ends a sample with -stop; nil if no id does
	end     string               // the name of the id that ends a sample: <|endoftext|>, or a chat model's <|end|>
	start   []uint16             // the ids of the prompt, which the one sample continues
	shown   string               // the prompt as the one sample prints it: as given, or a chat model's in its template
	n       int                  // the most ids that the one sample draws: -n, or a chat model's at most the room of its window
	c       *recipe.Corpus       // with -prompts, the corpus whose evaluation prompts are continued
	prompts []string             // with -prompts, those prompts
	pad     int                  // with -prompts, the length to which a prompt is padded (recipe.Recipe.Pad)
}

// fromCheckpoint returns src as the source of the checkpoint cfg.ckpt: its
// model, resumed with its corpus from cfg.data by recipe.Resume, and the
// corpus's conventions (D13 of tasks/09-inference.md). The prompt is padded as
// cmd/train pads it, and on a corpus of stories it follows <|endoftext|>, which
// with -stop ends a sample; with -prompts, the corpus's evaluation prompts in
// its place. A chat model's prompt is -chat's question in its template, as
// onChat has it. A fine-tune by LoRA is merged first (gpt.Model.Merge), so
// that it samples as a GPT without adapters. It returns an error for a
// checkpoint that Resume refuses, a model that diverged, a prompt that the
// vocabulary cannot encode, with -prompts a corpus whose evaluation prompts
// recipe.Prompts cannot give, -chat on a model that is not a chat model, and
// onChat's.
func fromCheckpoint(cfg config, prompt string, src source) (source, error) {
	x, c, err := recipe.Resume(cfg.ckpt, cfg.data)
	if err != nil {
		return source{}, err
	}
	log := x.TC.From.Log
	last := log[len(log)-1] // State.Check refuses an empty log
	if last.Diverged() {
		return source{}, fmt.Errorf("%s: the model diverged at step %d, and its logits have no distribution to draw from", cfg.ckpt, last.Step)
	}
	r := x.Recipe
	merged := ""
	if r.LoRA > 0 { // derivation 7 of tasks/12-finetune.md: the same function, without the adapters' products
		x.Model.(*gpt.Model).Merge()
		merged = ", its LoRA merged"
	}
	src.about = fmt.Sprintf("%s: %s on %s at step %d, %s: %d parameters%s",
		cfg.ckpt, strings.ToUpper(r.Model), c.Name, last.Step, r.Shape(), x.Model.NumParams(), merged)
	src.m, src.tok, src.unit = x.Model, c.Tok, c.Unit
	switch {
	case c.Chat != nil:
		err = src.onChat(cfg, prompt, c, r.Context)
	case cfg.chat != "":
		err = fmt.Errorf("-chat on %s, which is no chat model: want the checkpoint of a fine-tune on the chat corpus oasst (cmd/train -base gpt2)", c.Name)
	default:
		err = src.onCorpus(cfg, prompt, c, r.Pad())
	}
	if err != nil {
		return source{}, err
	}
	return src, nil
}

// onChat gives src the conventions of a chat model, on the chat corpus c, of a
// window of t ids (D13 of tasks/12-finetune.md): the prompt is the text of
// -chat as a user's turn in the chat template, after which the model's turn
// opens (recipe.Corpus.Prompt), printed as the model reads it, the template's
// tokens by their names; the first <|end|> ends a sample with -stop; and the
// reply has at most the room that the window leaves after the prompt, or -n ids
// if those are fewer and -n was given. It returns an error without -chat, and
// for a question that leaves the window no room.
func (src *source) onChat(cfg config, text string, c *recipe.Corpus, t int) error {
	if cfg.chat == "" {
		return fmt.Errorf("%s is a chat model: want -chat, the user's turn that it replies to (D13 of tasks/12-finetune.md)", cfg.ckpt)
	}
	src.start, _ = c.Prompt(text, 1) // a chat corpus's Prompt takes any text
	room := t - len(src.start)
	if room <= 0 {
		return fmt.Errorf("-chat: the prompt of %d %ss fills the window of %d, and leaves its reply no room", len(src.start), c.Unit, t)
	}
	src.n = room
	if cfg.nSet {
		src.n = min(cfg.n, room)
	}
	shown, _ := c.Tok.Decode(dataset.Ints(src.start))       // the ids of a prompt, which decode
	end, _ := c.Tok.(*tokenizer.BPE).Special(tokenizer.End) // a chat corpus's tokenizer, a BPE, has the template's tokens
	src.shown, src.end = shown, tokenizer.End
	src.ends = func(id uint16) bool { return int(id) == end }
	return nil
}

// onCorpus gives src the conventions of the corpus c (D13 of
// tasks/09-inference.md): on a corpus of stories its <|endoftext|> ends a
// sample, and on a text no id does; with -prompts, c's evaluation prompts,
// each padded to pad ids; and without, the ids of prompt as c.Prompt pads
// them, after <|endoftext|> on a corpus of stories. It returns an error for a
// prompt that the vocabulary cannot encode, and with -prompts a corpus whose
// evaluation prompts recipe.Prompts cannot give.
func (src *source) onCorpus(cfg config, prompt string, c *recipe.Corpus, pad int) error {
	src.c, src.pad = c, pad
	if c.Stories {
		src.ends = c.Ends
	}
	var err error
	if cfg.prompts {
		if src.prompts, err = recipe.Prompts(cfg.data, c); err != nil {
			return fmt.Errorf("-prompts: %w", err)
		}
	} else if src.start, err = c.Prompt(prompt, pad); err != nil {
		return err
	}
	return nil
}

// fromGPT2 returns src as the source of GPT-2, which gpt2.Load reads from cfg.data
// (D10 of tasks/10-gpt2.md). The prompt is the text as GPT-2's tokenizer
// encodes it, with no padding and nothing in front; an empty prompt is
// <|endoftext|> alone, the start of a document. With -stop the first
// <|endoftext|> ends a sample, as it ends a document.
//
// With -corpus, the corpus in GPT-2's tokens that recipe.LoadTokens reads from
// cfg.data gives the conventions in their place, as a checkpoint's corpus does
// (onCorpus), with a GPT's padding of one id (Recipe.Pad). The corpus must be
// cut by the tokenizer that Load read, by its hash.
//
// It returns gpt2.Load's error, which for a missing file names the command
// that fetches the four; LoadTokens's, which names the command that writes the
// corpus's files; a corpus of another tokenizer, with that command; and
// onCorpus's.
func fromGPT2(cfg config, prompt string, src source) (source, error) {
	m, tok, err := gpt2.Load(cfg.data)
	if err != nil {
		return source{}, err
	}
	weights, _ := fetch.Lookup("gpt2") // the file of the weights, which Load has read
	path, mc := filepath.Join(cfg.data, weights.File), m.Config
	src.m, src.tok, src.unit = m, tok, "token"
	shape := fmt.Sprintf("T = %d, d = %d, h = %d, L = %d, V = %d: %d parameters", mc.T, mc.D, mc.Heads, mc.L, mc.V, m.NumParams())
	if cfg.corpus == "" {
		eot, _ := tok.Special(tokenizer.EndOfText) // ReadGPT2 gives it the last id
		src.about = fmt.Sprintf("%s: GPT-2, %s", path, shape)
		src.ends = func(id uint16) bool { return int(id) == eot }
		src.start = gpt2.Prompt(tok, prompt)
		return src, nil
	}
	c, err := recipe.LoadTokens(cfg.data, cfg.corpus, recipe.GPT2Tokens)
	if err != nil {
		return source{}, err
	}
	if tokenizer.Hash(c.Tok.(*tokenizer.BPE)) != tokenizer.Hash(tok) { // LoadTokens reads a BPE
		return source{}, fmt.Errorf("the tokens of %s-%s were cut by another tokenizer than GPT-2's in %s (run %s)",
			cfg.corpus, recipe.GPT2Tokens, cfg.data, recipe.TokenizeCommand(cfg.corpus, recipe.GPT2Tokens))
	}
	src.about = fmt.Sprintf("%s: GPT-2 on %s, %s", path, c.Name, shape)
	if err := src.onCorpus(cfg, prompt, c, 1); err != nil {
		return source{}, err
	}
	return src, nil
}

// drawer draws from the model of a source by the flags of cfg, and times the
// draws by cfg.clock.
type drawer struct {
	cfg config
	source
}

// tally is what the last line says of the ids drawn.
type tally struct {
	drawn   int           // the ids drawn, an <|endoftext|> that ended a sample included
	ended   bool          // whether an <|endoftext|> ended the one sample
	prefill time.Duration // Generate's time to the first id: the prefill of the prompt and one draw
	spent   time.Duration // the time of all the draws, the prefill included
}

// now returns the time by cfg.clock, or the zero time without one.
func (d *drawer) now() time.Time {
	if d.cfg.clock == nil {
		return time.Time{}
	}
	return d.cfg.clock()
}

// piece returns the bytes of the token id, which the model drew: an id of the
// vocabulary, which decodes.
func (d *drawer) piece(id uint16) string {
	s, _ := d.tok.Decode([]int{int(id)})
	return s
}

// by names the method that draws: Generate, through the cache, or Sample.
func (d *drawer) by() string {
	if d.cfg.cache {
		return "Generate"
	}
	return "Sample"
}

// drawn returns the start of the last line, which counts the ids of t:
// "153 tokens drawn by Generate".
func (d *drawer) drawn(t tally) string {
	return fmt.Sprintf("%d %ss drawn by %s", t.drawn, d.unit, d.by())
}

// sample streams to out the sample after the ids of the source's start: the
// setting, the prompt as the source shows it, "▸" and the text, each character
// once its bytes are complete (tokenizer.Partial), and then the last line.
func (d *drawer) sample(out *cli.Printer) {
	cfg := &d.cfg
	stops, until := cfg.stop && d.ends != nil, ""
	if stops {
		until = ", to the first " + d.end
	}
	out.Printf("%v, seed %d, at most %d %ss by %s%s:\n%s▸", &cfg.sampler, cfg.seed, d.n, d.unit, d.by(), until, d.shown)
	var text tokenizer.Partial
	write := func(id uint16) { out.Printf("%s", text.Add(d.piece(id))) }
	draw := d.generate
	if !cfg.cache {
		draw = d.sampled
	}
	t := draw(write, d.start, stops)
	out.Printf("%s", text.End())
	line := d.drawn(t)
	if t.ended {
		line += ", ended by " + d.end
	}
	switch {
	case cfg.clock == nil || t.drawn == 0:
	case !cfg.cache:
		line += ": " + rate(t.spent, t.drawn, d.unit)
	case t.drawn == 1:
		line += ": the prefill " + ms(t.prefill)
	default:
		line += ": the prefill " + ms(t.prefill) + ", then " + rate(t.spent-t.prefill, t.drawn-1, d.unit)
	}
	out.Printf("\n%s\n", line)
}

// generate gives write the ids that Generate draws, at most the source's n, up
// to the first that ends a sample if stops, which write does not get, and
// returns their tally. An id's time runs from the end of the last one's
// writing to its arrival, so that writing is not counted; the first id's is
// the prefill.
func (d *drawer) generate(write func(id uint16), start []uint16, stops bool) tally {
	var t tally
	if d.n == 0 {
		return t
	}
	last := d.now()
	for id := range d.m.Generate(tensor.NewRNG(d.cfg.seed), start, &d.cfg.sampler) {
		took := d.now().Sub(last)
		if t.drawn == 0 {
			t.prefill = took
		}
		t.spent += took
		t.drawn++
		if stops && d.ends(id) {
			t.ended = true
			break
		}
		write(id)
		if t.drawn == d.n {
			break
		}
		last = d.now()
	}
	return t
}

// sampled gives write the source's n ids that Sample draws, up to the first
// that ends a sample if stops, which write does not get, as Generate's would be
// by causality, and returns their tally, which counts all n.
func (d *drawer) sampled(write func(id uint16), start []uint16, stops bool) tally {
	began := d.now()
	ids := d.m.Sample(tensor.NewRNG(d.cfg.seed), start, d.n, &d.cfg.sampler)
	t := tally{drawn: len(ids), spent: d.now().Sub(began)}
	for _, id := range ids {
		if stops && d.ends(id) {
			t.ended = true
			break
		}
		write(id)
	}
	return t
}

// continuations writes to out the setting, then -seeds continuations of each
// of the source's prompts on its corpus, as recipe.PrintContinuations prints
// them, each drawn by Corpus.Continue through Generate, or by Sample and cut
// (Corpus.Cut); and then the last line, the ids drawn and their time, the
// prefills included. Sample draws n ids for each. It returns an error as
// PrintContinuations does.
func (d *drawer) continuations(out *cli.Printer) error {
	cfg, c, s := &d.cfg, d.c, &d.cfg.sampler
	out.Printf("%v, by %s\n", s, d.by())
	var t tally
	cont := func(rng *tensor.RNG, start []uint16, n int) ([]uint16, bool) {
		began := d.now()
		defer func() { t.spent += d.now().Sub(began) }()
		if !cfg.cache {
			t.drawn += n
			return c.Cut(d.m.Sample(rng, start, n, s))
		}
		ids, ended := c.Continue(d.m, rng, start, n, s)
		t.drawn += len(ids)
		if ended {
			t.drawn++ // the <|endoftext|>
		}
		return ids, ended
	}
	if err := c.PrintContinuations(out, d.prompts, d.pad, cfg.n, cfg.seeds, cont); err != nil {
		return err
	}
	line := d.drawn(t)
	if cfg.clock != nil && t.drawn > 0 {
		line += fmt.Sprintf(" in %.2f s: %s", t.spent.Seconds(), rate(t.spent, t.drawn, d.unit))
	}
	out.Printf("\n%s\n", line)
	return nil
}

// rate returns the time an id of n ids that took d in all, and the ids a
// second: "0.541 ms a token, 1848 tokens a second".
func rate(d time.Duration, n int, unit string) string {
	return fmt.Sprintf("%s a %s, %.0f %ss a second", ms(d/time.Duration(n)), unit, float64(n)/d.Seconds(), unit)
}

// ms returns d in milliseconds, to the microsecond: "0.541 ms".
func ms(d time.Duration) string { return fmt.Sprintf("%.3f ms", d.Seconds()*1000) }
