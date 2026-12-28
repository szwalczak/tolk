package gpu

import "testing"

// compileMSL compiles source, a test's own kernels in Metal's language, and
// skips t on a device of another language. t's cleanup releases the library.
func compileMSL(t testing.TB, c *Context, source string) library {
	t.Helper()
	d, ok := c.dev.(metalDevice)
	if !ok {
		t.Skipf("the test's kernels are MSL, and the device is %s", c.Device())
	}
	lib, err := d.Compile(source)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(lib.Release)
	return metalLibrary{lib}
}

// kernelMSL is the kernel name of lib, which t's cleanup releases.
func kernelMSL(t testing.TB, lib library, name string) pipeline {
	t.Helper()
	p, err := lib.pipeline(name)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(p.Release)
	return p
}
