package cli

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"tolk/internal/testutil"
)

// TestPrinter: text comes out as fmt.Fprintf formats it, the first failed write
// is the last one tried, and Err keeps its error.
func TestPrinter(t *testing.T) {
	tests := []struct {
		name  string
		n     int // the writes that succeed
		want  string
		calls int
		err   error
	}{
		{"every write succeeds", 3, "a 1\nb 2\nc 3\n", 3, nil},
		{"the second write fails", 1, "a 1\n", 2, testutil.ErrWrite},
		{"the first write fails", 0, "", 1, testutil.ErrWrite},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			w := &testutil.FailAfter{N: tt.n}
			var kept strings.Builder // a failed write reaches w and stops there
			p := NewPrinter(io.MultiWriter(w, &kept))
			if err := p.Err(); err != nil {
				t.Fatalf("Err before any write = %v", err)
			}
			p.Printf("a %d\n", 1)
			p.Printf("b %d\n", 2)
			p.Printf("c %d\n", 3)
			if got := kept.String(); got != tt.want {
				t.Errorf("wrote %q, want %q", got, tt.want)
			}
			if w.Calls != tt.calls {
				t.Errorf("%d writes tried, want %d", w.Calls, tt.calls)
			}
			if err := p.Err(); !errors.Is(err, tt.err) {
				t.Errorf("Err = %v, want %v", err, tt.err)
			}
		})
	}
}

// TestPrinterFirstError: a writer that fails differently each time gives the
// first error, not the last.
func TestPrinterFirstError(t *testing.T) {
	calls := 0
	p := NewPrinter(writerFunc(func([]byte) (int, error) {
		calls++
		return 0, fmt.Errorf("error %d", calls)
	}))
	p.Printf("a")
	p.Printf("b")
	if err := p.Err(); err == nil || err.Error() != "error 1" {
		t.Errorf("Err = %v, want error 1", err)
	}
}

// writerFunc is a function as an io.Writer.
type writerFunc func([]byte) (int, error)

func (f writerFunc) Write(b []byte) (int, error) { return f(b) }

// readFile returns the content of path, failing t if it cannot be read.
func readFile(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// TestWriteFile: the file holds what write wrote, and a file that exists is
// truncated, not added to.
func TestWriteFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "f")
	for _, text := range []string{"a longer text", "short"} {
		err := WriteFile(path, func(w io.Writer) error {
			_, err := io.WriteString(w, text)
			return err
		})
		if err != nil {
			t.Fatal(err)
		}
		if got := readFile(t, path); got != text {
			t.Errorf("the file holds %q, want %q", got, text)
		}
	}
}

// TestWriteFileCreateError: a file that cannot be created is an error, and
// write is not called.
func TestWriteFileCreateError(t *testing.T) {
	path := filepath.Join(t.TempDir(), "no such directory", "f")
	called := false
	err := WriteFile(path, func(io.Writer) error {
		called = true
		return nil
	})
	if !errors.Is(err, os.ErrNotExist) {
		t.Errorf("error = %v, want one of a missing directory", err)
	}
	if called {
		t.Error("write was called without a file")
	}
}

// TestWriteFileErrors: the error of write and the error of closing both come
// back. A write function that closes the file itself makes the close of
// WriteFile fail, with os.ErrClosed.
func TestWriteFileErrors(t *testing.T) {
	closeFile := func(w io.Writer) error { return w.(*os.File).Close() }
	tests := []struct {
		name  string
		write func(io.Writer) error
		want  []error
	}{
		{"write fails", func(io.Writer) error { return testutil.ErrWrite }, []error{testutil.ErrWrite}},
		{"closing fails", closeFile, []error{os.ErrClosed}},
		{"both fail", func(w io.Writer) error { return errors.Join(testutil.ErrWrite, closeFile(w)) }, []error{testutil.ErrWrite, os.ErrClosed}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := WriteFile(filepath.Join(t.TempDir(), "f"), tt.write)
			for _, want := range tt.want {
				if !errors.Is(err, want) {
					t.Errorf("error = %v, want one that holds %v", err, want)
				}
			}
		})
	}
}

// TestWriteFileKeepsPart: a file whose write failed stays as far as it got.
func TestWriteFileKeepsPart(t *testing.T) {
	path := filepath.Join(t.TempDir(), "f")
	err := WriteFile(path, func(w io.Writer) error {
		if _, err := io.WriteString(w, "part"); err != nil {
			return err
		}
		return testutil.ErrWrite
	})
	if !errors.Is(err, testutil.ErrWrite) {
		t.Fatalf("error = %v, want %v", err, testutil.ErrWrite)
	}
	if got := readFile(t, path); got != "part" {
		t.Errorf("the file holds %q, want %q", got, "part")
	}
}

// writeString returns a write function that writes text and then returns err.
func writeString(text string, err error) func(io.Writer) error {
	return func(w io.Writer) error {
		if _, werr := io.WriteString(w, text); werr != nil {
			return werr
		}
		return err
	}
}

// noPart fails t if path has a .part file beside it.
func noPart(t *testing.T, path string) {
	t.Helper()
	if _, err := os.Stat(path + ".part"); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("%s.part is there (%v)", path, err)
	}
}

// TestReplaceFile: the file holds what write wrote, a file that exists is
// replaced, longer or shorter, and the .part file, there while write runs, does
// not stay.
func TestReplaceFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "f")
	for _, text := range []string{"a longer text", "short", "longer again"} {
		err := ReplaceFile(path, func(w io.Writer) error {
			if _, err := os.Stat(path + ".part"); err != nil {
				t.Errorf("while the file is written: %v", err)
			}
			return writeString(text, nil)(w)
		})
		if err != nil {
			t.Fatal(err)
		}
		if got := readFile(t, path); got != text {
			t.Errorf("the file holds %q, want %q", got, text)
		}
		noPart(t, path)
	}
}

// TestReplaceFileOpen: a file opened before the replace still reads its old
// bytes, since the rename gave the name to a new file (D5 of
// tasks/08-tinystories.md). On Windows the replace is refused instead, and the
// name keeps the old bytes too, with no .part file beside it.
func TestReplaceFileOpen(t *testing.T) {
	path := filepath.Join(t.TempDir(), "f")
	if err := ReplaceFile(path, writeString("old", nil)); err != nil {
		t.Fatal(err)
	}
	old, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer old.Close()
	want := "new"
	err = ReplaceFile(path, writeString(want, nil))
	if runtime.GOOS == "windows" {
		if !errors.Is(err, os.ErrPermission) {
			t.Errorf("replacing an open file: %v, want %v", err, os.ErrPermission)
		}
		want = "old"
	} else if err != nil {
		t.Fatal(err)
	}
	if got := readFile(t, path); got != want {
		t.Errorf("the file holds %q, want %q", got, want)
	}
	noPart(t, path)
	if b, err := io.ReadAll(old); err != nil || string(b) != "old" {
		t.Errorf("the file opened before reads %q (%v), want its own %q", b, err, "old")
	}
}

// TestReplaceFileCreateError: a .part file that cannot be created is an error,
// and write is not called.
func TestReplaceFileCreateError(t *testing.T) {
	path := filepath.Join(t.TempDir(), "no such directory", "f")
	called := false
	err := ReplaceFile(path, func(io.Writer) error {
		called = true
		return nil
	})
	if !errors.Is(err, os.ErrNotExist) {
		t.Errorf("error = %v, want one of a missing directory", err)
	}
	if called {
		t.Error("write was called without a file")
	}
}

// TestReplaceFileKeepsTheOld: when write fails, or the rename does, the error
// comes back, the .part file is gone, and path is as it was: the old file, no
// file, or a directory that a file cannot replace.
func TestReplaceFileKeepsTheOld(t *testing.T) {
	t.Run("write fails over a file", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "f")
		if err := ReplaceFile(path, writeString("old", nil)); err != nil {
			t.Fatal(err)
		}
		if err := ReplaceFile(path, writeString("part", testutil.ErrWrite)); !errors.Is(err, testutil.ErrWrite) {
			t.Errorf("error = %v, want %v", err, testutil.ErrWrite)
		}
		if got := readFile(t, path); got != "old" {
			t.Errorf("the file holds %q, want the old %q", got, "old")
		}
		noPart(t, path)
	})
	t.Run("write fails with no file", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "f")
		if err := ReplaceFile(path, writeString("part", testutil.ErrWrite)); !errors.Is(err, testutil.ErrWrite) {
			t.Errorf("error = %v, want %v", err, testutil.ErrWrite)
		}
		if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
			t.Errorf("%s is there (%v), want no file", path, err)
		}
		noPart(t, path)
	})
	t.Run("the rename fails", func(t *testing.T) {
		path := t.TempDir()
		if err := os.WriteFile(filepath.Join(path, "inside"), nil, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := ReplaceFile(path, writeString("new", nil)); err == nil {
			t.Error("a file replaced a directory")
		}
		if info, err := os.Stat(filepath.Join(path, "inside")); err != nil || info.Size() != 0 {
			t.Errorf("the directory changed: %v", err)
		}
		noPart(t, path)
	})
}
