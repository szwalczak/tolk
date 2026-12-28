package recipe

import (
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"sync"

	"tolk/internal/bigram"
	"tolk/internal/chat"
	"tolk/internal/dataset"
	"tolk/internal/gpt"
	"tolk/internal/tokenizer"
)

// Corpus is a recipe's text, cleaned, cut and split: its ids, characters or
// tokens, as the uint16 that a model reads (D5 of tasks/08-tinystories.md), with
// the split of D1 of tasks/04-mlp.md, or of a corpus of stories that of D4 of
// tasks/08-tinystories.md, and the train positions that the recipe's TrainFrac
// keeps, as runs (D6 there). The ids are read only: on tokens they are a mapped
// file's (mapTokens).
type Corpus struct {
	Name    string // the corpus, and its cut if any: "shakespeare, its first 10003 characters"
	Unit    string // what an id is: "character" or "token"
	Tok     tokenizer.Tokenizer
	IDs     []uint16
	Bytes   int               // the length of the text in UTF-8 bytes
	Split   dataset.Positions // train, val and test, from FirstTarget
	Train   dataset.Ranges    // the positions of Split.Train in the chunks that TrainFrac keeps (step 10 of tasks/04-mlp.md)
	Starts  []int             // the first id of each segment that the split deals: a chunk's characters or tokens, or a story's tokens
	Stories bool              // a corpus of stories: each segment is a story and its <|endoftext|> (D4 of tasks/08-tinystories.md)
	Chat    *Chat             // a chat corpus's conversations as the model reads them, and their batches (D7 of tasks/12-finetune.md); nil on the others
	end     int               // on a corpus of stories, the id of <|endoftext|>
}

// Load reads r's corpus from dir, the text of readText or at r.Vocab > 0 the
// tokens of readTokens, on the same chunks either way. A corpus of stories,
// tinystories or polishstories, is read as tokens only, one segment a story.
// Train is the whole train chunks or stories that r.TrainFrac keeps, drawn with
// the split's seed. It reads only r.Corpus, r.Cut, r.Vocab, r.TrainFrac, and for
// a GPT r.Context, which must pass Check. A missing file gets a hint to run
// cmd/fetch or cmd/tokenize; a corpus of stories at r.Vocab = 0, a text too short
// for a val split, a train fraction that keeps no train chunk, a GPT with no
// window inside the train chunks and a vocabulary of more ids than a uint16 holds
// are errors, and so is what the readers refuse. A chat corpus, oasst, is read
// as tokens too, and its conversations are cut to r.Context + 1 ids and into
// batches of r.Budget padded ids (Chat, D7 of tasks/12-finetune.md): a part
// without a conversation that fits is its error.
func Load(dir string, r Recipe) (*Corpus, error) {
	read := readText
	if r.Vocab > 0 {
		read = readTokens
	} else if dataset.IsStoryCorpus(r.Corpus) {
		return nil, fmt.Errorf("%s is a corpus of stories, which a model reads as tokens: want vocab > 0 (D4 of tasks/08-tinystories.md)", r.Corpus)
	}
	c, err := read(dir, r)
	if err != nil {
		return nil, err
	}
	if c.Chat != nil { // whose parts newChat has checked
		return c, nil
	}
	if c.Split.Val.Len() == 0 {
		if dataset.IsStoryCorpus(r.Corpus) {
			return nil, fmt.Errorf("%s has %d %ss, too few for a val split: D4 of tasks/08-tinystories.md puts 5%% of its stories there",
				c.Name, len(c.IDs), c.Unit)
		}
		return nil, fmt.Errorf("%s has %d %ss, too few for a val split: D1 puts a tenth of its chunks of %d characters there",
			c.Name, len(c.IDs), c.Unit, dataset.Chunk)
	}
	if c.Train.Len() == 0 {
		return nil, fmt.Errorf("train-frac = %v keeps none of the train chunks of %s", r.TrainFrac, c.Name)
	}
	if r.Model == GPT && gpt.Windows(c.Train, r.Context).Len() == 0 {
		return nil, fmt.Errorf("context = %d: no window of that length lies inside the train chunks of %s", r.Context, c.Name)
	}
	return c, nil
}

// readText returns r's corpus as characters: the text cleaned, cut to its first
// r.Cut characters if r.Cut > 0 (D12 of tasks/04-mlp.md), tokenized and split. The
// vocabulary is that of the text kept. A cut longer than the text is an error, and
// so is a text of more distinct characters than a uint16 holds ids.
func readText(dir string, r Recipe) (*Corpus, error) {
	name := r.Corpus
	text, err := dataset.Load(dir, name)
	if err != nil {
		return nil, err
	}
	if r.Cut > 0 {
		runes := []rune(text)
		if r.Cut > len(runes) {
			return nil, fmt.Errorf("cut = %d, but %s has %d characters", r.Cut, name, len(runes))
		}
		text = string(runes[:r.Cut])
		name = fmt.Sprintf("%s, its first %d characters", name, r.Cut)
	}
	tok := tokenizer.NewChar(text)
	if v := tok.Size(); v > dataset.MaxVocab {
		return nil, fmt.Errorf("%s has %d distinct characters, and a text holds at most %d ids", name, v, dataset.MaxVocab)
	}
	ids, err := tok.Encode(text)
	if err != nil {
		return nil, err
	}
	split := dataset.ChunkSplit(len(ids), dataset.Chunk, dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed).From(FirstTarget)
	train := dataset.KeepChunks(split.Train, dataset.Chunk, r.TrainFrac, dataset.SplitSeed)
	return &Corpus{Name: name, Unit: "character", Tok: tok, IDs: dataset.Uint16s(ids), Bytes: len(text), Split: split, Train: train,
		Starts: dataset.ChunkStarts(len(ids), dataset.Chunk)}, nil
}

// readTokens returns r's corpus as tokens (D10 of tasks/07-gpt.md): LoadTokens
// of the tokenizer of r.Vocab ids, named by that number, with the train
// positions that r.TrainFrac keeps, whole segments drawn as on characters. Segment
// c of a text is the tokens of chunk c, so each part holds the bytes of the same
// chunks as on characters, and so does Train. A chat corpus's tokenizer is
// GPT2ChatTokens, and its Chat is built (newChat). Its errors are LoadTokens's
// and newChat's, and files of another V than r.Vocab, an error that names the
// command which writes them.
func readTokens(dir string, r Recipe) (*Corpus, error) {
	name := strconv.Itoa(r.Vocab)
	if isChat(r.Corpus) {
		name = GPT2ChatTokens
	}
	c, err := LoadTokens(dir, r.Corpus, name)
	if err != nil {
		return nil, err
	}
	if v := c.Tok.Size(); v != r.Vocab {
		return nil, fmt.Errorf("the files of %s-%s have V = %d, want vocab = %d (run %s)", r.Corpus, name, v, r.Vocab, TokenizeCommand(r.Corpus, name))
	}
	if isChat(r.Corpus) {
		c.Train = c.Split.Train // train-frac is 1 (Check)
		c.Chat, err = newChat(c, r)
		return c, err
	}
	c.Train = dataset.KeepSegments(c.Split.Train, c.Starts, r.TrainFrac, dataset.SplitSeed)
	return c, nil
}

// GPT2Tokens is the name of GPT-2's tokenizer among cmd/tokenize's files, which
// cmd/tokenize -gpt2 writes (D11 of tasks/10-gpt2.md).
const GPT2Tokens = "gpt2"

// LoadTokens returns the corpus as the tokenizer name cuts it, from the files of
// cmd/tokenize in dir/tokens: the tokenizer <corpus>-<name>.bpe and the tokens
// <corpus>-<name>.<corpus>.tok, split by their segments (D11 of
// tasks/10-gpt2.md). The name is the V of a tokenizer that cmd/tokenize trained,
// in decimal, or GPT2Tokens for GPT-2's. Segment c of a text is the tokens of
// chunk c, and segment c of a corpus of stories is story c and its
// <|endoftext|>, split by dataset.StorySplit (D4 of tasks/08-tinystories.md). So
// every tokenizer's val and test hold the bytes of the same chunks or stories.
// The chat corpus, oasst, is in the tokenizer GPT2ChatTokens alone, and its
// segment c is conversation c, opened by <|endoftext|>, split by conversation
// as chat.Parts deals them (D3 of tasks/12-finetune.md), whole, from position
// 0.
// Train is all of the train segments. The ids are the token file's, mapped once
// for the process (mapTokens), and Bytes is counted from them, token by token,
// without decoding them (tokenBytes).
//
// Errors: an unknown corpus, as dataset.Load's is, and a name that is neither
// GPT2Tokens nor a V, since both go into a path and the command of a hint, or
// that is not GPT2ChatTokens on the chat corpus, or is on another; a
// missing file, a token file of another tokenizer, a token file whose V is not
// its tokenizer's, a token file of stories with fewer segments than the valid
// file has stories and a tokenizer of stories without <|endoftext|>, which name
// the command that writes the files; a file that does not read, which names
// itself.
func LoadTokens(dir, corpus, name string) (*Corpus, error) {
	corpora := append(dataset.Corpora(), dataset.StoryCorpora()...)
	if corpora = append(corpora, chat.OASST); !slices.Contains(corpora, corpus) {
		return nil, fmt.Errorf("unknown corpus %q: want one of %v", corpus, corpora)
	}
	switch v, err := strconv.Atoi(name); {
	case isChat(corpus) != (name == GPT2ChatTokens):
		return nil, fmt.Errorf("the tokenizer %q of %s: the chat corpus %s is in %s, and only it", name, corpus, chat.OASST, GPT2ChatTokens)
	case name != GPT2Tokens && name != GPT2ChatTokens && (err != nil || v < 1 || strconv.Itoa(v) != name):
		return nil, fmt.Errorf("unknown tokenizer %q: want %s or a vocabulary size", name, GPT2Tokens)
	}
	base := corpus + "-" + name
	path := filepath.Join(dir, "tokens", base)
	command := TokenizeCommand(corpus, name)
	tok, err := readBPE(path+".bpe", command)
	if err != nil {
		return nil, err
	}
	file, err := mapTokens(path + "." + corpus + ".tok")
	if err != nil {
		return nil, hint(err, command)
	}
	toks := file.Tokens
	if hash := tokenizer.Hash(tok); toks.Tokenizer != hash {
		return nil, fmt.Errorf("the tokens of %s were made by the tokenizer %x, not by %x, which %s.bpe holds (run %s)",
			base, toks.Tokenizer, hash, base, command)
	}
	if toks.V != tok.Size() {
		return nil, fmt.Errorf("the files of %s have V = %d and %d (run %s)", base, tok.Size(), toks.V, command)
	}
	var split dataset.Positions
	stories, end, ok := dataset.IsStoryCorpus(corpus), 0, false
	if stories {
		if end, ok = tok.Special(tokenizer.EndOfText); !ok {
			return nil, fmt.Errorf("%s.bpe has no %s, which ends every story (run %s)", base, tokenizer.EndOfText, command)
		}
		if split, err = dataset.StorySplit(corpus, toks.Starts, len(toks.IDs)); err != nil {
			return nil, fmt.Errorf("the tokens of %s: %w (run %s)", base, err, command)
		}
		split = split.From(FirstTarget)
	} else if isChat(corpus) { // whole conversations, each its own window
		split = dataset.SegmentSplit(toks.Starts, len(toks.IDs), chat.ValFrac, chat.TestFrac, dataset.SplitSeed)
	} else {
		split = dataset.SegmentSplit(toks.Starts, len(toks.IDs), dataset.ValFrac, dataset.TestFrac, dataset.SplitSeed).From(FirstTarget)
	}
	return &Corpus{Name: corpus, Unit: "token", Tok: tok, IDs: toks.IDs, Bytes: tokenBytes(tok, toks.IDs), Split: split, Train: split.Train,
		Starts: toks.Starts, Stories: stories, end: end}, nil
}

// TokenizeCommand returns the command of cmd/tokenize that writes the files of
// the tokenizer name of corpus, as LoadTokens names them, into data/tokens: the
// hint of every error of those files. GPT2Tokens and GPT2ChatTokens are both
// -gpt2's, which adds the chat tokens on the chat corpus.
func TokenizeCommand(corpus, name string) string {
	flag := "-vocab " + name
	if name == GPT2Tokens || name == GPT2ChatTokens {
		flag = "-gpt2"
	}
	return fmt.Sprintf("go run ./cmd/tokenize -corpus %s %s -out data/tokens", corpus, flag)
}

// tokenBytes returns the bytes that ids decode to under tok, the sum of each
// id's bytes, from a table of V lengths: on TinyStories that is 550 million
// lookups, where Decode would build 4.4 GB of ints and a string of 2.2 GB (step
// 7 of tasks/08-tinystories.md). A special token counts the bytes of its name,
// as Decode writes it. The ids are of tok's vocabulary, as LoadTokens has
// checked.
func tokenBytes(tok tokenizer.Tokenizer, ids []uint16) int {
	lengths := make([]int, tok.Size())
	for id := range lengths {
		s, err := tok.Decode([]int{id})
		if err != nil {
			panic("recipe: tokenBytes: " + err.Error()) // it cannot be: a tokenizer decodes every id below its Size
		}
		lengths[id] = len(s)
	}
	n := 0
	for _, id := range ids {
		n += lengths[id]
	}
	return n
}

// readBPE reads the tokenizer's file at path. A missing file gets a hint to run
// command, and an error of tokenizer.ReadBPE names the file.
func readBPE(path, command string) (*tokenizer.BPE, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, hint(err, command)
	}
	defer f.Close()
	tok, err := tokenizer.ReadBPE(f)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return tok, nil
}

// hint returns err, with a hint to run command if it is of a missing file.
func hint(err error, command string) error {
	if errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("%w (run %s)", err, command)
	}
	return err
}

// mapped holds the token files that mapTokens has mapped, by path.
var mapped = struct {
	sync.Mutex
	files map[string]mappedFile
}{files: map[string]mappedFile{}}

// mappedFile is a token file as mapTokens mapped it, and what the file system
// said of it then.
type mappedFile struct {
	info fs.FileInfo
	file *dataset.TokenFile
}

// mapTokens returns the token file at path, mapped once for the life of the
// process (D5 of tasks/08-tinystories.md). A corpus's ids are a slice of the
// mapping, which must outlive every corpus and model that reads them, so
// nothing unmaps it, and a corpus loaded again shares it: the studio builds and
// drops corpora for as long as it runs. A file replaced since, a new file under
// the same path or the same file changed, is mapped anew, and the old mapping
// stays for whoever still reads it. It is safe for concurrent use.
//
// Errors are dataset.MapTokens's and os.Stat's.
func mapTokens(path string) (*dataset.TokenFile, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	// On Windows a FileInfo reads which file it is of when SameFile first asks,
	// by the path, which may name another file by then. So it is asked now.
	os.SameFile(info, info)
	mapped.Lock()
	defer mapped.Unlock()
	if m, ok := mapped.files[path]; ok && unchanged(m.info, info) {
		return m.file, nil
	}
	file, err := dataset.MapTokens(path)
	if err != nil {
		return nil, err
	}
	mapped.files[path] = mappedFile{info, file}
	return file, nil
}

// unchanged reports whether now describes the file that was, as it was: the
// same file, not another renamed over its name, of the same size and time of
// modification, so not rewritten in place.
func unchanged(was, now fs.FileInfo) bool {
	return os.SameFile(was, now) && was.Size() == now.Size() && was.ModTime().Equal(now.ModTime())
}

// Prompt returns the ids that a sample continues (D9 of tasks/04-mlp.md):
// text as ids of c's vocabulary, padded in front with the id of "\n" to n
// ids if it is shorter, as the uint16 of a text. On a corpus of stories the ids
// start with <|endoftext|>, which every story follows in training, so that a
// prompt is the start of a story (D15 of tasks/08-tinystories.md). On a chat
// corpus the text is a user's turn in the template, and the ids end with
// <|assistant|>, so that a sample is the model's reply (chat.Template.Prompt,
// D13 of tasks/12-finetune.md). It returns an error for a character of text
// outside the vocabulary, or for a text that needs padding in a vocabulary
// without "\n".
func (c *Corpus) Prompt(text string, n int) ([]uint16, error) {
	if c.Chat != nil { // at least <|endoftext|>, <|user|>, <|end|> and <|assistant|>, and n is a GPT's 1
		return c.Chat.Template.Prompt(chat.Conversation{{Role: chat.User, Text: text}}), nil
	}
	ids, err := c.Tok.Encode(text)
	if err != nil {
		return nil, fmt.Errorf("prompt %q: %w", text, err)
	}
	if c.Stories {
		ids = append([]int{c.end}, ids...)
	}
	if len(ids) >= n {
		return dataset.Uint16s(ids), nil
	}
	newline, err := c.Tok.Encode("\n")
	if err != nil {
		return nil, fmt.Errorf("prompt %q is shorter than the context of %d, and padding it needs \"\\n\": %w", text, n, err)
	}
	return dataset.Uint16s(append(slices.Repeat(newline, n-len(ids)), ids...)), nil
}

// Baseline returns the val loss of the counted bigram on c's train positions
// at the α that suits val best, and that α (bigram.BaselineRanges, which gives
// bigram.Baseline's numbers): the line that the model has to beat. It reads the
// ids and the runs of train and val as they are, so it copies nothing, and on
// TinyStories its cost is the table of V² counts (step 7 of
// tasks/08-tinystories.md). A chat corpus has none, NaN and NaN: at GPT-2's V
// the table would take 20 GB, and its log scores the replies alone (step 11
// of tasks/12-finetune.md).
func (c *Corpus) Baseline() (val, alpha float64) {
	if c.Chat != nil {
		return math.NaN(), math.NaN()
	}
	return bigram.BaselineRanges(c.IDs, c.Train, c.Split.Val, c.Tok.Size())
}

// BitsPerNat returns what a mean loss of 1 nat at the positions pos of c's ids
// is in bits per byte of text, so that a report multiplies a loss in nats by
// it (tokenizer.BitsPerByte, derivation 6 of tasks/06-bpe.md). It counts the
// bytes of those positions, so each set of positions has its own: the poem's
// val has 1.07789 bytes per character, and the whole poem 1.07975 (D16).
//
// On a chat corpus the template's tokens count their losses and no bytes
// (chatBits).
//
// Panics if pos is outside c's ids.
func (c *Corpus) BitsPerNat(pos []int) float64 {
	if c.Chat != nil {
		return c.chatBits(pos)
	}
	bits, err := tokenizer.BitsPerByte(c.Tok, c.IDs, pos, 1)
	if err != nil {
		panic("recipe: BitsPerNat: " + err.Error()) // it cannot be: c's ids are of c's vocabulary
	}
	return bits
}
