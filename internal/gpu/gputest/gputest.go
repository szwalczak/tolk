// Package gputest gives the tests of the packages above internal/gpu its
// Context, or skips them where there is no GPU (step 1 of
// tasks/12b-cuda.md, D12). It is not part of testutil because the tests of
// gpu import testutil, so testutil cannot import gpu.
package gputest

import (
	"errors"
	"testing"

	"tolk/internal/gpu"
	"tolk/internal/testutil"
)

// Context returns gpu.New's Context, or skips t where there is no GPU
// (OrNil).
func Context(t testing.TB) *gpu.Context {
	t.Helper()
	c := OrNil(t)
	if c == nil {
		t.Skip(gpu.ErrNoDevice)
	}
	return c
}

// OrNil returns gpu.New's Context, or nil where there is no GPU
// (gpu.ErrNoDevice), whose reason it logs, for a test that then does without
// one. Under LLM_GPU_REQUIRED=1 that fails t (testutil.GPURequired), as any
// other error of gpu.New always does.
func OrNil(t testing.TB) *gpu.Context {
	t.Helper()
	c, err := gpu.New()
	if errors.Is(err, gpu.ErrNoDevice) {
		testutil.GPURequired(t, err)
		t.Log(err, ": the test does without a GPU")
		return nil
	}
	if err != nil {
		t.Fatal(err)
	}
	return c
}
