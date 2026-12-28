package gputest

import (
	"testing"

	"tolk/internal/gpu"
)

// TestContext: OrNil gives gpu.New's Context, or nil where there is no GPU;
// Context gives the same one, or skips the test.
func TestContext(t *testing.T) {
	want, none := gpu.New()
	if got := OrNil(t); got != want || (got == nil) != (none != nil) {
		t.Errorf("OrNil = %v; gpu.New gives %v, %v", got, want, none)
	}
	ran := false
	t.Run("Context", func(t *testing.T) {
		defer func() {
			if t.Skipped() != (none != nil) {
				t.Errorf("skipped %v, with gpu.New's error %v", t.Skipped(), none)
			}
		}()
		if got := Context(t); got != want {
			t.Errorf("Context = %v, want %v", got, want)
		}
		ran = true
	})
	if ran != (none == nil) {
		t.Errorf("the test went on: %v, with gpu.New's error %v", ran, none)
	}
}
