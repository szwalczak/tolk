// Package cli holds what the programs in cmd share: a printer that keeps its
// first error, and writing a file (D14 of tasks/06-bpe.md), or replacing one
// that another process may have mapped (D5 of tasks/08-tinystories.md).
package cli

import (
	"errors"
	"fmt"
	"io"
	"os"
)

// Printer writes formatted text to a writer. After the first failed write it
// writes nothing more, and Err keeps that error, so that a program can print a
// whole report and check once.
type Printer struct {
	w   io.Writer
	err error
}

// NewPrinter returns a Printer that writes to w.
func NewPrinter(w io.Writer) *Printer { return &Printer{w: w} }

// Printf writes as fmt.Fprintf does, unless a write has failed before.
func (p *Printer) Printf(format string, args ...any) {
	if p.err == nil {
		_, p.err = fmt.Fprintf(p.w, format, args...)
	}
}

// Err returns the error of the first failed write, or nil.
func (p *Printer) Err() error { return p.err }

// WriteFile creates or truncates the file path and calls write on it.
//
// Contract:
//   - if the file cannot be created it returns that error, and write is not
//     called
//   - otherwise it closes the file whatever write returns, and joins write's
//     error with the error of closing, so that neither is lost: a full disk may
//     show only when the file is closed
//   - a file whose write failed stays as far as it got
func WriteFile(path string, write func(io.Writer) error) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	return errors.Join(write(f), f.Close())
}

// ReplaceFile writes the file path as WriteFile does, but through path +
// ".part", which it renames to path once written and closed. A rename gives
// the name to new bytes and leaves the old ones to whoever still has them open
// or mapped, where truncating the file would take its pages from under a
// mapping, and reading them would fault (D5 of tasks/08-tinystories.md).
//
// Contract:
//   - on success path holds what write wrote, and no .part file is left
//   - if the .part file cannot be created it returns that error, and write is
//     not called
//   - an error of write, of closing or of renaming is returned, the .part file
//     is removed, and path stays as it was, or missing if it was
//   - Windows does not rename over a file that someone has open, so there that
//     is such an error of renaming
func ReplaceFile(path string, write func(io.Writer) error) error {
	part := path + ".part"
	err := WriteFile(part, write)
	if err == nil {
		err = os.Rename(part, path)
	}
	if err != nil {
		os.Remove(part) // what is left of it, if anything; its error would say no more than err
		return err
	}
	return nil
}
