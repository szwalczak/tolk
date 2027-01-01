package studio

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"tolk/internal/recipe"
)

// The checkpoints of a session (D17 of tasks/08-tinystories.md): the files
// name.ckpt in its directory of checkpoints, which recipe.Run.WriteCheckpoint
// writes and recipe.Resume reads, as cmd/train's -save and -resume do. So a
// model saved here resumes there, and a run of hours of cmd/train is sampled,
// scored and resumed here.

// ckptExt ends the name of every checkpoint's file.
const ckptExt = ".ckpt"

// validName is what a checkpoint's name may be (checkName).
var validName = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`)

// checkName returns an error unless name can name a checkpoint: 1 to 64 ASCII
// letters, digits, '.', '_' and '-', the first a letter or a digit. So name.ckpt
// is a file in the directory of checkpoints and nothing outside it, not hidden,
// not read as a flag in a command line, and the same name on every file system:
// macOS keeps a name of other letters in another form of Unicode than it was
// given.
func checkName(name string) error {
	if !validName.MatchString(name) {
		return fmt.Errorf("studio: a checkpoint named %q, want 1 to 64 letters, digits, '.', '_' or '-', from a-z, A-Z and 0-9, the first a letter or a digit", name)
	}
	return nil
}

// path returns the file of the checkpoint name in the session's directory of
// checkpoints.
func (s *Session) path(name string) string { return filepath.Join(s.ckptDir, name+ckptExt) }

// Checkpoints returns the names of the checkpoints in the session's directory
// of checkpoints, sorted, as Save and Load take them: those of its regular files
// name.ckpt whose name checkName takes. A directory that does not exist has none,
// and on Windows neither has a file in its place, which reads there as one that
// does not exist. It returns the error of reading the directory otherwise. It
// reads the directory, not the session, so it works in every state, and once the
// session is closed.
func (s *Session) Checkpoints() ([]string, error) {
	entries, err := os.ReadDir(s.ckptDir)
	if errors.Is(err, fs.ErrNotExist) {
		return []string{}, nil
	}
	if err != nil {
		return nil, fmt.Errorf("studio: the checkpoints: %w", err)
	}
	names := []string{}
	for _, e := range entries {
		if name, ok := strings.CutSuffix(e.Name(), ckptExt); ok && e.Type().IsRegular() && checkName(name) == nil {
			names = append(names, name)
		}
	}
	slices.Sort(names) // ReadDir sorts the files: "a-b.ckpt" before "a.ckpt", but "a" before "a-b"
	return names, nil
}

// Save writes the checkpoint of the session's model at the last point of its
// run into the file name.ckpt of the session's directory of checkpoints, which
// it creates if it does not exist, as cmd/train -save writes it
// (recipe.Run.WriteCheckpoint): the recipe, the weights, the optimizer's state
// and the state of the run's loop, its log among them. So Load here, or
// cmd/train -resume there, continues the run as if it had never stopped. It is
// allowed while Done, for a model that has not diverged, and leaves the session
// as it was. It never replaces a file: it returns an error for a name that
// checkName refuses or that a file already has, and the error of writing; an
// error wrapping ErrState otherwise.
func (s *Session) Save(name string) error {
	return s.do(save, func() (func(), error) {
		if err := checkName(name); err != nil {
			return nil, err
		}
		m, _ := s.current()
		path := s.path(name)
		if _, err := os.Lstat(path); err == nil {
			return nil, fmt.Errorf("studio: save: %s exists, and Save never replaces a checkpoint: choose another name", path)
		}
		if err := os.MkdirAll(s.ckptDir, 0o755); err != nil {
			return nil, fmt.Errorf("studio: save: %w", err)
		}
		return nil, m.run.WriteCheckpoint(path, *m.saved)
	})
}

// Load builds the session's model from the checkpoint name in the session's
// directory of checkpoints, in place of its model if it has one, as Build does:
// recipe.Resume's run of the checkpoint, on its recipe's corpus, loaded from the
// session's data directory. It leaves the session Done at the checkpoint's step,
// with the next number in Built, the checkpoint's log, and a note that names
// the file and says why its run ended (note); the run joins the session's runs.
// Resume continues it. Its ticks start after that step, since a checkpoint keeps
// the points of its log but not the steps between them. A chat model that has not
// diverged opens a conversation of no turns (talk.go). It is allowed while
// Empty, Ready or Done. It returns an error for a name that checkName refuses,
// and recipe.Resume's, and leaves the session as it was; or an error wrapping
// ErrState.
func (s *Session) Load(name string) error {
	return s.do(load, func() (func(), error) {
		if err := checkName(name); err != nil {
			return nil, err
		}
		x, c, err := recipe.Resume(s.path(name), s.dataDir)
		if err != nil {
			return nil, err
		}
		from := x.TC.From
		last := from.Log[len(from.Log)-1] // State.Check holds that the log has a point at From.Step
		m := newModel(x, c)
		m.base, m.log, m.saved, m.diverged = from.Step, from.Log, from, last.Diverged()
		m.note = fmt.Sprintf("loaded from %s: %s", name+ckptExt, note(last, x.Recipe.Steps, x.TC.LR))
		if c.Chat != nil && !m.diverged {
			m.talk = newTalk(m)
		}
		s.update(func() {
			s.m, s.built = m, s.built+1
			s.done(m)
		})
		return nil, nil
	})
}
