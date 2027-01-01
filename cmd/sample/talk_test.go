package main

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"strings"
	"testing"
	"testing/iotest"
	"time"

	"tolk/internal/chat"
	"tolk/internal/nn"
	"tolk/internal/recipe"
	"tolk/internal/tensor"
	"tolk/internal/testutil"
)

// talking returns the config of -talk and the flags args on the checkpoint
// ckpt, whose questions are the lines of in.
func talking(t *testing.T, ckpt, dir, in string, args ...string) config {
	t.Helper()
	cfg := parsed(t, ckpt, dir, append([]string{"-talk"}, args...)...)
	cfg.in = strings.NewReader(in)
	return cfg
}

// answered returns what run prints for the reply to q, drawn with seed by s,
// from "▸" to the line below it, and the turn. The reply is that of talk on the
// model itself, whose every prompt runs whole. The ids that the cache held come
// from derivation 1 of tasks/13-conversation.md: what the prompt shares with
// last, the prompt before it and its reply, whose last id did not run if it
// filled the window; and at most all of the prompt but its last id. It returns
// the new last too.
func answered(t *testing.T, x *recipe.Run, talk *chat.Talk, last []uint16, q string, s nn.Sampler, seed uint64) (string, chat.Said, []uint16) {
	t.Helper()
	if err := talk.Ask(q); err != nil {
		t.Fatal(err)
	}
	prompt, dropped := talk.Prompt()
	held := 0
	for held < min(len(last), len(prompt)-1) && last[held] == prompt[held] {
		held++
	}
	var text strings.Builder
	drawn := 0
	for piece := range talk.Reply(x.Model, tensor.NewRNG(seed), &s) {
		text.WriteString(piece)
		drawn++
	}
	turns := talk.Turns()
	said := turns[len(turns)-1]
	ran := append(prompt, said.IDs...)
	how := map[chat.Stop]string{chat.EndOfTurn: "ended by <|end|>", chat.EndOfText: "ended by <|endoftext|>",
		chat.RoleToken: "ended by the token of a role", chat.Open: "cut at the end of the window"}[said.End]
	if said.End == chat.Open {
		ran = ran[:len(ran)-1]
	}
	return fmt.Sprintf("▸%s\n[seed %d, a prompt of %d tokens, %d held, %d turns left out; %d drawn, %s]\n",
		&text, seed, len(prompt), held, dropped, drawn, how), said, ran
}

// TestRunTalk: -talk holds the conversation of a chat.Talk in the window's
// limits (chat.LimitsOf), whose questions are the lines of the input, \n in one
// a newline, and whose reply j draws with the seed -seed + j by the flags'
// sampler. A question that is empty, blank or too long is refused, with Ask's error,
// takes no seed, and leaves the conversation as it was. The last line needs no
// newline, and one that ends with \r\n is without both. Below each reply stand
// its seed, its prompt's ids, those that the cache held, the turns left out, the
// ids drawn and how it ended. The first reply is -chat's with the same flags,
// unless a token other than <|end|> ends it, which -chat writes and goes on. An
// input of no lines is a conversation of no questions.
func TestRunTalk(t *testing.T) {
	dir, ckpt := chatCheckpoint(t)
	x, c := resumed(t, ckpt, dir)
	const refused = "!" // before a line that the conversation refuses
	lines := []string{"aa b", refused, refused + "  ", `bab\nc`, "c", refused + strings.Repeat("aa ", 30), "ab ba", "b", "a", "aa b", "c c"}
	ends, cut, kept, on := map[chat.Stop]int{}, 0, 0, 0 // on: the first replies after which -chat goes on
	for _, tt := range []struct {
		name string
		args []string
		s    nn.Sampler
		seed uint64
	}{
		{"the defaults", nil, nn.Sampler{Temp: 1, TopP: 1}, 1},
		{"a seed", []string{"-seed", "20"}, nn.Sampler{Temp: 1, TopP: 1}, 20},
		{"a setting", []string{"-temp", "1.5", "-topk", "50", "-topp", "0.95", "-seed", "7"}, nn.Sampler{Temp: 1.5, TopK: 50, TopP: 0.95}, 7},
		{"greedy", []string{"-temp", "0"}, nn.Sampler{TopP: 1}, 1},
		{"hot", []string{"-temp", "100", "-seed", "119"}, nn.Sampler{Temp: 100, TopP: 1}, 119}, // nearly any id, so that other tokens than <|end|> end a reply, the first among them
	} {
		talk, seed, last := chat.NewTalk(c.Chat.Template, chat.LimitsOf(chatShape.T)), tt.seed, []uint16(nil)
		head := header(ckpt, x, c) + fmt.Sprintf("%v, seeds from %d, a question a line to the end of the input:\n", &tt.s, tt.seed)
		want := head
		for _, line := range lines {
			want += "\n> "
			q, bad := strings.CutPrefix(strings.ReplaceAll(line, `\n`, "\n"), refused)
			if bad {
				err := talk.Ask(q)
				if err == nil {
					t.Fatalf("the question %q is not refused", q)
				}
				want += err.Error() + "\n"
				continue
			}
			out, said, ran := answered(t, x, talk, last, q, tt.s, seed)
			if strings.Contains(out, ", 0 turns left out") {
				kept++
			} else {
				cut++
			}
			want, last = want+out, ran
			ends[said.End]++
			seed++
		}
		want += "\n> \n"
		in := strings.ReplaceAll(strings.Join(lines, "\n"), refused, "")
		out := output(t, talking(t, ckpt, dir, in, tt.args...))
		if out != want {
			t.Errorf("%s: the output\n%s\nwant\n%s", tt.name, out, want)
		}
		if crlf := output(t, talking(t, ckpt, dir, strings.ReplaceAll(in, "\n", "\r\n")+"\r\n", tt.args...)); crlf != out {
			t.Errorf("%s: with lines that end with \\r\\n, the output\n%s\nwant\n%s", tt.name, crlf, out)
		}
		if none := output(t, talking(t, ckpt, dir, "", tt.args...)); none != head+"\n> \n" {
			t.Errorf("%s: without a question, the output\n%s\nwant\n%s", tt.name, none, head)
		}
		reply, _ := parts(t, output(t, parsed(t, ckpt, dir, append([]string{"-chat", "aa b"}, tt.args...)...)))
		switch first := talk.Turns()[1]; first.End {
		case chat.EndOfTurn, chat.Open:
			if reply != first.Text {
				t.Errorf("%s: -chat replies %q, and the conversation begins with %q", tt.name, reply, first.Text)
			}
		default:
			on++
			if !strings.HasPrefix(reply, first.Text+"<|") {
				t.Errorf("%s: -chat replies %q; want it to go on from %q, which ended by %v", tt.name, reply, first.Text, first.End)
			}
		}
	}
	if len(ends) != 4 || kept < 5 || cut < 5 || on != 1 {
		t.Errorf("the replies ended by %v, %d after every turn and %d after some, and -chat went on %d times; the test needs four ways to end, several of each prompt, and one that goes on",
			ends, kept, cut, on)
	}
	t.Logf("the replies ended by %v, %d after every turn and %d after some", ends, kept, cut)
}

// TestRunTalkLoRA: a fine-tune by LoRA is merged before the cache is made from
// its weights, and says so: the conversation begins with the reply of -chat,
// under the same first line.
func TestRunTalkLoRA(t *testing.T) {
	dir, ckpt := loraCheckpoint(t, 4)
	about, asked, _ := strings.Cut(output(t, parsed(t, ckpt, dir, "-chat", "aa b")), "\n")
	if !strings.HasSuffix(about, ", its LoRA merged") {
		t.Errorf("-chat's first line %q", about)
	}
	reply, _ := parts(t, asked)
	out := output(t, talking(t, ckpt, dir, "aa b\nc\n"))
	talked, rest, _ := strings.Cut(out, "\n")
	if _, first, _ := strings.Cut(rest, "▸"); talked != about || !strings.HasPrefix(first, reply+"\n[") || strings.Count(rest, "▸") != 2 {
		t.Errorf("the conversation\n%s\nwant two replies, the first -chat's %q, under\n%s", out, reply, about)
	}
}

// TestRunTalkClock: with a clock, the line below a reply ends with its times,
// as the last line of a sample does: the prefill's, then the time an id and the
// ids a second of the rest. None counts printing. The clock is TestRunClock's,
// which moves k ms at its k-th reading and a second at each write, so the i-th
// id of a reply whose first reading is the a-th takes a + 2i − 1 ms, and the
// next reply's first is the (a + 2n + 1)-th.
func TestRunTalkClock(t *testing.T) {
	dir, ckpt := chatCheckpoint(t)
	const in = "aa b\nc\nab ba"
	cfg := talking(t, ckpt, dir, in, "-seed", "2")
	want, a, replies := "", 1, 0
	for line := range strings.Lines(output(t, cfg)) {
		if before, _, ok := strings.Cut(line, " drawn, "); ok {
			var n int
			fmt.Sscan(before[strings.LastIndex(before, " ")+1:], &n)
			line = fmt.Sprintf("%s: the prefill %d.000 ms", strings.TrimSuffix(line, "]\n"), a+1)
			if n > 1 {
				mean := time.Duration(a+n+1) * time.Millisecond
				line += ", then " + rate(mean*time.Duration(n-1), n-1, "token")
			}
			line += "]\n"
			a, replies = a+2*n+1, replies+1
		}
		want += line
	}
	if replies != 3 {
		t.Errorf("%d replies, want 3", replies)
	}
	cfg.in = strings.NewReader(in)
	now, k := time.Unix(0, 0), 0
	cfg.clock = func() time.Time { k++; now = now.Add(time.Duration(k) * time.Millisecond); return now }
	w := &clocked{now: &now}
	if err := run(w, cfg); err != nil {
		t.Fatal(err)
	}
	if out := w.String(); out != want {
		t.Errorf("the output\n%s\nwant\n%s", out, want)
	}
}

// oneLine is an input whose every Read gives one question, 50 of them, and
// counts them.
type oneLine int

func (r *oneLine) Read(p []byte) (int, error) {
	if *r == 50 {
		return 0, io.EOF
	}
	*r++
	return copy(p, "aa b\n"), nil
}

// TestRunTalkErrors: an input that fails is run's error, after the replies to
// the lines before, and so is a line past the 64 KiB that bufio.Scanner holds.
// A failed write is run's error too, and ends the conversation: no question is
// read after it.
func TestRunTalkErrors(t *testing.T) {
	dir, ckpt := chatCheckpoint(t)
	broken := errors.New("the input broke")
	for _, tt := range []struct {
		name string
		in   io.Reader
		want error
	}{
		{"a failed read", io.MultiReader(strings.NewReader("aa b\n"), iotest.ErrReader(broken)), broken},
		{"a long line", strings.NewReader("aa b\n" + strings.Repeat("a", bufio.MaxScanTokenSize) + "\nc\n"), bufio.ErrTooLong},
	} {
		cfg := talking(t, ckpt, dir, "")
		cfg.in = tt.in
		var b strings.Builder
		if err := run(&b, cfg); !errors.Is(err, tt.want) || !strings.Contains(err.Error(), "-talk: a question of the standard input") ||
			strings.Count(b.String(), "▸") != 1 || !strings.HasSuffix(b.String(), "]\n\n> \n") {
			t.Errorf("%s: run = %v, and printed\n%s\nwant %v after one reply", tt.name, err, &b, tt.want)
		}
	}
	// The model's line, the setting's, "> ", then "▸" and the reply to the first question.
	for n, want := range []oneLine{0, 0, 0, 1, 1, 1} {
		cfg, in := talking(t, ckpt, dir, ""), new(oneLine)
		cfg.in = in
		if err := run(&testutil.FailAfter{N: n}, cfg); !errors.Is(err, testutil.ErrWrite) || *in != want {
			t.Errorf("a write that fails after %d: run = %v, after %d questions; want %d", n, err, *in, want)
		}
	}
}
