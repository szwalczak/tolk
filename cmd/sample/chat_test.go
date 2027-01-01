package main

import (
	"fmt"
	"io"
	"path/filepath"
	"strings"
	"testing"

	"tolk/internal/chat"
	"tolk/internal/cli"
	"tolk/internal/gpt"
	"tolk/internal/gpt2"
	"tolk/internal/gpt2/gpt2test"
	"tolk/internal/nn"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
	"tolk/internal/trainer"
)

// chatShape is the GPT-2 of the chat tests: a window of T = 32, and V = 300
// before the template's three tokens.
var chatShape = gpt.Config{V: 300, T: 32, D: 16, Heads: 2, L: 2}

// chatCheckpoint writes into a new directory GPT-2's files of a random GPT-2
// of chatShape and the chat corpus oasst of 40 conversations (gpt2test), then
// fine-tunes that GPT-2 there for 60 steps, as cmd/train -base gpt2 -corpus
// oasst does, at a rate high enough that its replies end with <|end|> within
// the window. It returns the directory and the checkpoint of the last point.
func chatCheckpoint(t *testing.T) (dir, ckpt string) {
	t.Helper()
	return loraCheckpoint(t, 0)
}

// loraCheckpoint is chatCheckpoint's fine-tune by a LoRA of rank lora, 0
// for none (D14 of tasks/12-finetune.md).
func loraCheckpoint(t *testing.T, lora int) (dir, ckpt string) {
	t.Helper()
	c := chatShape
	dir, _ = gpt2test.ChatFiles(t, gpt2test.Random(c, 3), chat.OASST, recipe.GPT2ChatTokens, gpt2test.Conversations(40, 3))
	r := recipe.Recipe{Corpus: chat.OASST, TrainFrac: 1, Vocab: c.V + 3, Model: recipe.GPT, Context: c.T, Emb: c.D, Layers: c.L, Heads: c.Heads,
		Opt: "adamw", LR: 1e-2, Beta2: 0.95, Sched: "cosine", Warmup: 5, Clip: 1, Batch: 1, Accum: 1, Steps: 60, Every: 60, Seed: 1,
		Base: recipe.BaseGPT2, Budget: 2 * c.T, LoRA: lora}
	corpus, err := recipe.Load(dir, r)
	if err != nil {
		t.Fatal(err)
	}
	x := recipe.New(r, corpus)
	base, tok, err := gpt2.Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := x.FromBase(corpus, base, tok); err != nil {
		t.Fatal(err)
	}
	ckpt = filepath.Join(t.TempDir(), "chat.ckpt")
	x.TC.Save = func(st trainer.State) error { return x.WriteCheckpoint(ckpt, st) }
	x.TrainAndReport(cli.NewPrinter(io.Discard), corpus)
	return dir, ckpt
}

// TestRunChat (D13 of tasks/12-finetune.md): -chat q asks a chat model: the
// prompt is q as a user's turn in the template, printed with the template's
// tokens by their names, and the sample is chat.Draw's reply, drawn with the
// seed and sampler of the flags until <|end|> or the room that the window of T
// leaves, or -n ids if fewer; a reply that ends counts its <|end|> and does not
// print it. With -stop=false it is Generate's first ids, past <|end|>, every
// special token by its name; with -cache=false, Sample's, the same text within
// the window.
func TestRunChat(t *testing.T) {
	dir, ckpt := chatCheckpoint(t)
	x, c := resumed(t, ckpt, dir)
	plain := nn.Sampler{Temp: 1, TopP: 1}
	endings := map[bool]int{}
	for _, tt := range []struct {
		name     string
		args     []string
		question string
		s        nn.Sampler
		seed     uint64
		n        int // -n, or −1 without it: the room of the window
		stop     bool
	}{
		{"seed 1", []string{"-chat", "aa b"}, "aa b", plain, 1, -1, true},
		{"seed 2", []string{"-chat", "aa b", "-seed", "2"}, "aa b", plain, 2, -1, true},
		{"seed 3", []string{"-chat", "aa b", "-seed", "3"}, "aa b", plain, 3, -1, true},
		{"seed 4", []string{"-chat", "aa b", "-seed", "4"}, "aa b", plain, 4, -1, true},
		{"a newline", []string{"-chat", `bab\nc`, "-seed", "5"}, "bab\nc", plain, 5, -1, true},
		{"a setting", []string{"-chat", "c", "-temp", "0.7", "-topk", "5", "-topp", "0.9", "-seed", "6"},
			"c", nn.Sampler{Temp: 0.7, TopK: 5, TopP: 0.9}, 6, -1, true},
		{"greedy", []string{"-chat", "ab ba", "-temp", "0"}, "ab ba", nn.Sampler{TopP: 1}, 1, -1, true},
		{"a short n", []string{"-chat", "aa b", "-n", "2", "-seed", "2"}, "aa b", plain, 2, 2, true}, // seed 2's reply is longer
		{"n = 0", []string{"-chat", "aa b", "-n", "0"}, "aa b", plain, 1, 0, true},
		{"an n past the window", []string{"-chat", "aa b", "-n", "1000"}, "aa b", plain, 1, 1000, true},
		{"no stop", []string{"-chat", "aa b", "-stop=false", "-seed", "2"}, "aa b", plain, 2, -1, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			out := output(t, parsed(t, ckpt, dir, tt.args...))
			start := c.Chat.Template.Prompt(chat.Conversation{{Role: chat.User, Text: tt.question}})
			room := chatShape.T - len(start)
			if tt.n >= 0 {
				room = min(room, tt.n)
			}
			ids, stop := chat.Draw(x.Model, c.Chat.Template, tensor.NewRNG(tt.seed), start, room, &tt.s)
			until, drawn, how := ", to the first <|end|>", len(ids), ""
			if !tt.stop {
				ids, until = nn.Take(x.Model.Generate(tensor.NewRNG(tt.seed), start, &tt.s), room), ""
				drawn = len(ids)
			} else if stop == chat.EndOfTurn {
				drawn, how = drawn+1, ", ended by <|end|>"
			}
			shown := "<|endoftext|><|user|>" + tt.question + "<|end|><|assistant|>"
			want := header(ckpt, x, c) + fmt.Sprintf("%v, seed %d, at most %d tokens by Generate%s:\n%s▸%s\n%d tokens drawn by Generate%s\n",
				&tt.s, tt.seed, room, until, shown, decoded(t, c.Tok, ids), drawn, how)
			if out != want {
				t.Errorf("the output\n%s\nwant\n%s", out, want)
			}
			if tt.stop && tt.n < 0 {
				endings[stop == chat.EndOfTurn]++
			}
			if tt.name == "a short n" && stop != chat.Open {
				t.Errorf("-n 2 ends the reply %q itself, and cuts nothing", decoded(t, c.Tok, ids))
			}
			if !tt.stop && !strings.Contains(out, "<|end|>") {
				t.Errorf("without -stop, the reply runs into no <|end|>: %q", out)
			}
			if tt.stop {
				uncached := output(t, parsed(t, ckpt, dir, append(tt.args, "-cache=false")...))
				text, _ := parts(t, out)
				if again, _ := parts(t, uncached); again != text {
					t.Errorf("-cache=false prints %q, through the cache %q", again, text)
				}
			}
		})
	}
	if endings[true] == 0 || endings[false] == 0 {
		t.Errorf("%d replies ended and %d did not; the test needs both", endings[true], endings[false])
	}
}

// TestRunChatLoRA (derivation 7 of tasks/12-finetune.md): a fine-tune by LoRA
// is merged before it samples, and says so; its greedy reply is chat.Draw's
// of the merged model, and the merged model's logits of the prompt lie within
// the noise floor of the unmerged model's.
func TestRunChatLoRA(t *testing.T) {
	dir, ckpt := loraCheckpoint(t, 4)
	x, c := resumed(t, ckpt, dir)
	m := x.Model.(*gpt.Model)
	start := c.Chat.Template.Prompt(chat.Conversation{{Role: chat.User, Text: "aa b"}})
	var ws []*[]float32
	for _, p := range m.Params() {
		ws = append(ws, &p.W.Data)
	}
	before, delta := testutil.Floor(ws, testutil.Nudged(ws, 3), func() []float32 { return m.Forward(start, len(start)).Data })
	shape := x.Recipe.Shape()
	m.Merge()
	if d := testutil.MaxDiff(m.Forward(start, len(start)).Data, before); !(d <= testutil.FloorFactor*delta) {
		t.Errorf("the merged logits lie %.3g from the unmerged, past 10·Δ = %.3g", d, testutil.FloorFactor*delta)
	}
	greedy := nn.Sampler{TopP: 1}
	ids, stop := chat.Draw(m, c.Chat.Template, tensor.NewRNG(1), start, chatShape.T-len(start), &greedy)
	how := ""
	if stop == chat.EndOfTurn {
		how = ", ended by <|end|>"
	}
	drawn := len(ids)
	if stop == chat.EndOfTurn {
		drawn++
	}
	log := x.TC.From.Log
	want := fmt.Sprintf("%s: GPT on oasst at step %d, %s: %d parameters, its LoRA merged\n", ckpt, log[len(log)-1].Step, shape, m.NumParams()) +
		fmt.Sprintf("%v, seed 1, at most %d tokens by Generate, to the first <|end|>:\n<|endoftext|><|user|>aa b<|end|><|assistant|>▸%s\n%d tokens drawn by Generate%s\n",
			&greedy, chatShape.T-len(start), decoded(t, c.Tok, ids), drawn, how)
	if out := output(t, parsed(t, ckpt, dir, "-chat", "aa b", "-temp", "0")); out != want {
		t.Errorf("the output\n%s\nwant\n%s", out, want)
	}
}

// TestRunChatErrors: a chat model without -chat, -prompt in its place, -chat
// and -talk on a model that is not a chat model, and a question that fills the
// window, to its last id or past it, are errors before anything is printed.
func TestRunChatErrors(t *testing.T) {
	dir, ckpt := chatCheckpoint(t)
	_, c := resumed(t, ckpt, dir)
	full := "" // a question whose prompt is T ids, which leaves the reply no room
	for k := 1; k <= chatShape.T && full == ""; k++ {
		if q := strings.Repeat("x", k); len(c.Chat.Template.Prompt(chat.Conversation{{Role: chat.User, Text: q}})) == chatShape.T {
			full = q
		}
	}
	if full == "" {
		t.Fatal("no run of x makes a prompt of T ids; the test needs one")
	}
	stories := storiesDir(t)
	storyCkpt := checkpoint(t, tinyGPT("tinystories", storiesV, 3), stories)
	for _, tt := range []struct {
		name, ckpt, data string
		args             []string
		want             string
	}{
		{"no -chat", ckpt, dir, nil, "chat.ckpt is a chat model: want -chat"},
		{"a prompt", ckpt, dir, []string{"-prompt", "aa"}, "chat.ckpt is a chat model: want -chat"},
		{"prompts", ckpt, dir, []string{"-prompts"}, "chat.ckpt is a chat model: want -chat"},
		{"stories", storyCkpt, stories, []string{"-chat", "Tom"}, "-chat or -talk on tinystories, which is no chat model"},
		{"stories, a conversation", storyCkpt, stories, []string{"-talk"}, "-chat or -talk on tinystories, which is no chat model"},
		{"a question of the window", ckpt, dir, []string{"-chat", full}, "the prompt of 32 tokens fills the window of 32"},
		{"a long question", ckpt, dir, []string{"-chat", strings.Repeat("aa ", 30)}, "fills the window of 32"},
	} {
		var b strings.Builder
		err := run(&b, parsed(t, tt.ckpt, tt.data, tt.args...))
		if err == nil || !strings.Contains(err.Error(), tt.want) || b.Len() != 0 {
			t.Errorf("%s: run = %v, and printed %q; want an error containing %q", tt.name, err, b.String(), tt.want)
		}
	}
}
