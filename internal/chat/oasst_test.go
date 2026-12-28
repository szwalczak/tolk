package chat

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"testing/iotest"

	"tolk/internal/dataset"
	"tolk/internal/fetch"
	"tolk/internal/testutil"
)

// The trees of these tests are written by hand, in the file's own field
// names, so that a wrong tag of message would fail them: none is made by
// marshaling message.

// msg writes a message as the ready trees' file holds it: its role, its text,
// lang "en" unless extra names a lang, the JSON fields of extra (such as
// `"rank": 0`), and its replies.
func msg(role, text, extra string, replies []string) string {
	quoted, _ := json.Marshal(text)
	s := fmt.Sprintf(`{"role": %q, "text": %s`, role, quoted)
	if !strings.Contains(extra, `"lang"`) {
		s += `, "lang": "en"`
	}
	if extra != "" {
		s += ", " + extra
	}
	return s + `, "replies": [` + strings.Join(replies, ", ") + "]}"
}

// u and a write a message of the prompter and of the assistant (msg).
func u(text, extra string, replies ...string) string { return msg("prompter", text, extra, replies) }
func a(text, extra string, replies ...string) string { return msg("assistant", text, extra, replies) }

// line writes a tree of the given id and prompt as a line of the file, with
// its newline.
func line(id, prompt string) string {
	return fmt.Sprintf(`{"message_tree_id": %q, "tree_state": "ready_for_export", "prompt": %s}`+"\n", id, prompt)
}

// conv is a conversation of alternating turns, the user's first.
func conv(texts ...string) Conversation {
	c := make(Conversation, len(texts))
	for i, s := range texts {
		c[i] = Turn{Role(i % 2), s}
	}
	return c
}

// fileForm is a tree as the file writes it, every field of its two messages
// kept: those that message does not name are skipped.
const fileForm = `{"message_tree_id": "6ab2", "tree_state": "ready_for_export", "prompt": {"message_id": "6ab2", "user_id": "c3fe", "created_date": "2023-02-05T14:23:50.983374+00:00", "text": "What is \"monopsony\"?", "role": "prompter", "lang": "en", "review_count": 3, "review_result": true, "deleted": false, "synthetic": false, "emojis": {"+1": 10, "_skip_reply": 1}, "replies": [{"message_id": "c8e8", "parent_id": "6ab2", "user_id": "2c96", "created_date": "2023-02-06T13:50:44.657083+00:00", "text": "A market with one buyer.\n\nRecent research…", "role": "assistant", "lang": "en", "review_count": 3, "review_result": true, "deleted": false, "rank": 0, "synthetic": false, "model_name": null, "detoxify": null, "emojis": {"+1": 3}, "replies": [], "labels": {"spam": {"value": 0.0, "count": 3}}}], "labels": {"spam": {"value": 0.0, "count": 3}}}}` + "\n"

// TestReadOASST: the best path of D3 of tasks/12-finetune.md on trees
// written by hand, one tree a case.
func TestReadOASST(t *testing.T) {
	for _, tt := range []struct {
		name, prompt string
		want         Conversation // nil: the tree gives none
	}{
		{"the lowest rank", u("Q", "", a("A2", `"rank": 2`), a("A0", `"rank": 0`), a("A1", `"rank": 1`)), conv("Q", "A0")},
		{"ranked before unranked", u("Q", "", a("Au", `"rank": null`), a("A3", `"rank": 3`)), conv("Q", "A3")},
		{"ranked before unranked, the other order", u("Q", "", a("A3", `"rank": 3`), a("Au", "")), conv("Q", "A3")},
		{"unranked: the first", u("Q", "", a("x", ""), a("y", `"rank": null`)), conv("Q", "x")},
		{"a tie: the first", u("Q", "", a("x", `"rank": 0`), a("y", `"rank": 0`)), conv("Q", "x")},
		{"a deleted reply of rank 0 passed over", u("Q", "", a("bad", `"rank": 0, "deleted": true`), a("good", `"rank": 1, "deleted": false`)), conv("Q", "good")},
		{"a rejected reply of rank 0 passed over", u("Q", "", a("bad", `"rank": 0, "review_result": false`), a("good", `"rank": 1, "review_result": true`)), conv("Q", "good")},
		{"a reply without a review is a candidate", u("Q", "", a("A1", `"rank": 1, "review_result": true`), a("A0", `"rank": 0, "review_result": null`)), conv("Q", "A0")},
		{"a deleted reply's subtree is never reached",
			u("Q", "", a("bad", `"rank": 0, "deleted": true`, u("Q2", "", a("A2", ""))), a("good", `"rank": 1`)), conv("Q", "good")},
		{"three exchanges, the best at each",
			u("Q1", "",
				a("A1 worse", `"rank": 1`, u("never", "", a("never", ""))),
				a("A1", `"rank": 0`,
					u("Q2", `"rank": 0`, a("A2", `"rank": 0`, u("Q3", "", a("A3 worse", `"rank": 1`), a("A3", `"rank": 0`))), a("A2 worse", `"rank": 1`)),
					u("Q2 worse", `"rank": 1`, a("never", "")))),
			conv("Q1", "A1", "Q2", "A2", "Q3", "A3")},
		{"a path that ends on the user drops the turn", u("Q", "", a("A", "", u("Q2", ""))), conv("Q", "A")},
		{"so does one whose last user has no candidate reply",
			u("Q", "", a("A", "", u("Q2", "", a("A2", `"deleted": true`)))), conv("Q", "A")},
		{"the prompt alone", u("Q", ""), nil},
		{"no candidate reply", u("Q", "", a("A", `"deleted": true`), a("B", `"review_result": false`)), nil},
		{"a deleted prompt", u("Q", `"deleted": true`, a("A", "")), nil},
		{"a rejected prompt", u("Q", `"review_result": false`, a("A", "")), nil},
		{"a prompt in another language", u("Wie?", `"lang": "de"`, a("So.", `"lang": "de"`)), nil},
		{"a prompt without a lang", `{"role": "prompter", "text": "Q", "replies": [` + a("A", "") + "]}", nil},
		{"a message in another language in the middle",
			u("Q", "", a("A", "", u("Und?", `"lang": "de"`, a("A2", "")))), nil},
		{"a reply in another language off the path", u("Q", "", a("A", `"rank": 0`), a("B", `"rank": 1, "lang": "de"`)), conv("Q", "A")},
		{"a last user's turn in another language is dropped before the check",
			u("Q", "", a("A", "", u("Und?", `"lang": "de"`))), conv("Q", "A")},
		{"texts verbatim", u("  *Hi*\r\n", "", a("“ł” 🙂\t<|end|>\n", "")), conv("  *Hi*\r\n", "“ł” 🙂\t<|end|>\n")},
		{"an empty text", u("", "", a("", "")), conv("", "")},
	} {
		t.Run(tt.name, func(t *testing.T) {
			trees, err := ReadOASST(strings.NewReader(line("t", tt.prompt)))
			if err != nil {
				t.Fatal(err)
			}
			var want []Tree
			if tt.want != nil {
				want = []Tree{{"t", tt.want}}
			}
			if !reflect.DeepEqual(trees, want) {
				t.Errorf("ReadOASST = %q, want %q", trees, want)
			}
		})
	}
}

// TestReadOASSTFile: a file of several trees gives their conversations in its
// order, each with its id, the trees without one left out; the file's own form
// reads; the last line needs no newline, and no lines give no trees.
func TestReadOASSTFile(t *testing.T) {
	file := fileForm +
		line("t2", u("Hallo", `"lang": "de"`, a("Hi", `"lang": "de"`))) +
		line("t3", u("Q3", "", a("A3", ""))) +
		line("t4", u("Q4", "")) +
		strings.TrimSuffix(line("t5", u("Q5", "", a("A5", "", u("Q6", "", a("A6", ""))))), "\n")
	trees, err := ReadOASST(strings.NewReader(file))
	if err != nil {
		t.Fatal(err)
	}
	want := []Tree{
		{"6ab2", conv(`What is "monopsony"?`, "A market with one buyer.\n\nRecent research…")},
		{"t3", conv("Q3", "A3")},
		{"t5", conv("Q5", "A5", "Q6", "A6")},
	}
	if !reflect.DeepEqual(trees, want) {
		t.Errorf("ReadOASST = %q, want %q", trees, want)
	}
	if trees, err := ReadOASST(strings.NewReader("")); trees != nil || err != nil {
		t.Errorf("ReadOASST of no lines = %v, %v; want no trees and no error", trees, err)
	}
}

// TestReadOASSTErrors: a malformed tree is an error that names its line, and
// no trees are returned.
func TestReadOASSTErrors(t *testing.T) {
	good := line("t1", u("Q", "", a("A", "")))
	boom := errors.New("boom")
	for _, tt := range []struct {
		name string
		r    io.Reader
		want string // the error, or its start when it ends with encoding/json's
	}{
		{"not JSON", strings.NewReader(good + "{not json\n"), "chat: ReadOASST: line 2: invalid character 'n'"},
		{"an empty line", strings.NewReader(good + "\n" + line("t2", u("Q", ""))), "chat: ReadOASST: line 2: unexpected end of JSON input"},
		{"two trees on a line", strings.NewReader(strings.TrimSuffix(good, "\n") + line("t2", u("Q", ""))), "chat: ReadOASST: line 1: invalid character '{' after top-level value"},
		{"a cut line", strings.NewReader(good[:40]), "chat: ReadOASST: line 1: unexpected end of JSON input"},
		{"null", strings.NewReader("null\n"), "chat: ReadOASST: line 1: a tree without message_tree_id"},
		{"no id", strings.NewReader(`{"prompt": ` + u("Q", "") + "}\n"), "chat: ReadOASST: line 1: a tree without message_tree_id"},
		{"an id twice", strings.NewReader(good + good), "chat: ReadOASST: line 2: the tree t1, already on line 1"},
		{"an id twice, after another tree", strings.NewReader(line("t0", u("Q", "")) + good + line("t2", u("Q", "")) + good), "chat: ReadOASST: line 4: the tree t1, already on line 2"},
		{"a rank that is not an integer", strings.NewReader(line("t1", u("Q", "", a("A", `"rank": 1.5`)))), "chat: ReadOASST: line 1: json: cannot unmarshal number 1.5"},
		{"a text that is not a string", strings.NewReader(`{"message_tree_id": "t1", "prompt": {"role": "prompter", "text": 7}}` + "\n"), "chat: ReadOASST: line 1: json: cannot unmarshal number"},
		{"a prompt by the assistant", strings.NewReader(line("t1", a("Q", ""))),
			`chat: ReadOASST: line 1: the tree t1: a message of role "assistant" at depth 0, want "prompter"`},
		{"a reply by the prompter", strings.NewReader(good + line("t2", u("Q", "", a("A", ""), u("Q again", "")))),
			`chat: ReadOASST: line 2: the tree t2: a message of role "prompter" at depth 1, want "assistant"`},
		{"a role deeper down", strings.NewReader(line("t1", u("Q", "", a("A", "", a("A again", ""))))),
			`chat: ReadOASST: line 1: the tree t1: a message of role "assistant" at depth 2, want "prompter"`},
		{"an unknown role", strings.NewReader(line("t1", msg("system", "S", "", nil))),
			`chat: ReadOASST: line 1: the tree t1: a message of role "system" at depth 0, want "prompter"`},
		{"no role", strings.NewReader(line("t1", `{"text": "Q"}`)),
			`chat: ReadOASST: line 1: the tree t1: a message of role "" at depth 0, want "prompter"`},
		{"a bad role in a tree of another language, off its path", strings.NewReader(line("t1",
			u("Q", `"lang": "de"`, a("A", `"rank": 0, "lang": "de"`), a("B", `"rank": 1, "lang": "de"`, a("C", ""))))),
			`chat: ReadOASST: line 1: the tree t1: a message of role "assistant" at depth 2, want "prompter"`},
		{"an error of the reader", io.MultiReader(strings.NewReader(good), iotest.ErrReader(boom)), "chat: ReadOASST: line 2: boom"},
		{"an error of the reader in a line", io.MultiReader(strings.NewReader(good[:40]), iotest.ErrReader(boom)), "chat: ReadOASST: line 1: boom"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			trees, err := ReadOASST(tt.r)
			if err == nil || !strings.HasPrefix(err.Error(), tt.want) || trees != nil {
				t.Fatalf("ReadOASST = %v, %v; want no trees and an error that starts %q", trees, err, tt.want)
			}
		})
	}
	if _, err := ReadOASST(io.MultiReader(strings.NewReader(good), iotest.ErrReader(boom))); !errors.Is(err, boom) {
		t.Errorf("ReadOASST's error %v does not wrap the reader's", err)
	}
}

// TestLoadOASST: the trees of fetch's oasst1 file, gzipped, are ReadOASST's,
// and a missing, unreadable, plain, cut or malformed file is an error.
func TestLoadOASST(t *testing.T) {
	src, ok := fetch.Lookup("oasst1")
	if !ok || src.File != "oasst1-ready-trees.jsonl.gz" {
		t.Fatalf("fetch.Lookup(oasst1) = %+v, %v; want the file oasst1-ready-trees.jsonl.gz", src, ok)
	}
	file := line("t1", u("Q", "", a("A", ""))) + line("t2", u("Q", "")) + line("t3", u("Q3", "", a("A3", "")))
	dir := testutil.OASSTDir(t, file)
	files := testutil.OpenFiles()
	trees, err := LoadOASST(dir)
	if want := []Tree{{"t1", conv("Q", "A")}, {"t3", conv("Q3", "A3")}}; err != nil || !reflect.DeepEqual(trees, want) {
		t.Errorf("LoadOASST = %q, %v; want %q", trees, err, want)
	}

	_, err = LoadOASST(t.TempDir())
	if !errors.Is(err, fs.ErrNotExist) || !strings.Contains(err.Error(), "(run go run ./cmd/fetch oasst1)") {
		t.Errorf("LoadOASST of an empty directory: %v; want fs.ErrNotExist and the command that fetches it", err)
	}
	locked := testutil.OASSTDir(t, file)
	unreadable := testutil.Unreadable(t, filepath.Join(locked, src.File))
	if _, err = LoadOASST(locked); unreadable && (!errors.Is(err, fs.ErrPermission) || strings.Contains(err.Error(), "cmd/fetch")) {
		t.Errorf("LoadOASST of a file it may not read: %v; want fs.ErrPermission, and no command to fetch it", err)
	}

	whole := testutil.Gzipped(t, []byte(file))
	for _, tt := range []struct {
		name string
		data []byte
		want string
	}{
		{"not gzip", []byte(file), "chat: LoadOASST: oasst1-ready-trees.jsonl.gz: gzip: invalid header"},
		{"cut", whole[:len(whole)-10], "chat: ReadOASST: line 4: unexpected EOF"}, // its three lines whole, its checksum gone
		{"malformed", testutil.Gzipped(t, []byte("null\n")), "chat: ReadOASST: line 1: a tree without message_tree_id"},
	} {
		if err := os.WriteFile(filepath.Join(dir, src.File), tt.data, 0o644); err != nil {
			t.Fatal(err)
		}
		if trees, err := LoadOASST(dir); err == nil || err.Error() != tt.want || trees != nil {
			t.Errorf("LoadOASST of a file %s = %v, %v; want the error %q", tt.name, trees, err, tt.want)
		}
	}
	if n := testutil.OpenFiles(); n != files {
		t.Errorf("open files: %d before LoadOASST, %d after; want each call to close its file", files, n)
	}
}

// TestParts: the split by tree is dataset.Parts at 5% and 5% with
// dataset.SplitSeed, so on OASST1's 3,668 trees 3,302, 183 and 183.
func TestParts(t *testing.T) {
	train, val, test := Parts(3668)
	if len(train) != 3302 || len(val) != 183 || len(test) != 183 {
		t.Errorf("Parts(3668) has %d, %d and %d trees, want 3302, 183 and 183", len(train), len(val), len(test))
	}
	wtrain, wval, wtest := dataset.Parts(3668, 0.05, 0.05, 1)
	if !slices.Equal(train, wtrain) || !slices.Equal(val, wval) || !slices.Equal(test, wtest) {
		t.Error("Parts(3668) is not dataset.Parts(3668, 0.05, 0.05, 1)")
	}
}

// FuzzReadOASST: on any bytes ReadOASST returns an error and no trees, or
// trees that keep its contract: each has an id of its own and a conversation
// that opens with the user, alternates and ends on a reply; and there are no
// more trees than lines. It never panics.
func FuzzReadOASST(f *testing.F) {
	f.Add(fileForm)
	f.Add(line("t", u("Q", "", a("A1", `"rank": 1`, u("Q2", "", a("A2", ""))), a("A0", `"rank": 0, "deleted": true`))))
	f.Add(line("t", u("Q", `"lang": "de"`, a("A", `"review_result": false`))) + line("t", u("Q", "")))
	f.Add(line("t", u("Q", "", a("A", "", a("A", "")))))
	f.Add("null\n")
	f.Fuzz(func(t *testing.T, file string) {
		trees, err := ReadOASST(strings.NewReader(file))
		if err != nil {
			if trees != nil {
				t.Fatalf("ReadOASST = %v trees and the error %v", len(trees), err)
			}
			return
		}
		if lines := strings.Count(file, "\n") + 1; len(trees) > lines {
			t.Fatalf("%d trees from %d lines", len(trees), lines)
		}
		ids := map[string]bool{}
		for _, tr := range trees {
			if tr.ID == "" || ids[tr.ID] {
				t.Fatalf("the id %q is empty or comes twice", tr.ID)
			}
			ids[tr.ID] = true
			c := tr.Conversation
			if len(c) == 0 || len(c)%2 == 1 {
				t.Fatalf("tree %s: %d turns, want an even number, at least two", tr.ID, len(c))
			}
			for i, turn := range c {
				if turn.Role != Role(i%2) {
					t.Fatalf("tree %s: turn %d is the %v's", tr.ID, i, turn.Role)
				}
			}
		}
	})
}
