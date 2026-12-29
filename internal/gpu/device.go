package gpu

import (
	"errors"
	"fmt"
	"time"
)

// The seam of phase 12b (D8 of tasks/12b-cuda.md): what a GPU gives the
// package. Everything above it is one code for every GPU: the operands and
// their checks, the kernels' grids and parameters, the model and its arena.
// Below it, an adapter answers in the words of its driver: metal.go, over
// internal/metal.

// ErrNoDevice is New's error where this build reaches no GPU: tests that need
// one skip with it, or fail under LLM_GPU_REQUIRED=1 (testutil.GPURequired). New
// wraps it with each device's own reason.
var ErrNoDevice = errors.New("gpu: no GPU that this build reaches")

// device is a GPU behind the seam. Its methods may be called from any
// goroutine.
type device interface {
	Name() string       // such as "Apple M3"
	MaxBuffer() int     // the bytes of the longest buffer it makes
	MaxWorkingSet() int // the bytes of memory that it can use without hurting the machine
	Allocated() int     // the bytes that it holds now

	newMemory(bytes int) memory      // zeroed; panics for a size it does not make
	kernels() (library, tile, error) // the package's kernels, and the tile of the tiled product
	begin() work                     // a batch's work, on one goroutine until its end

	// lock returns n ≥ 1 zeros of Go's memory for the host's side of a
	// mirror whose device's side the host does not see, and the function
	// that gives them up, after which they stay Go's: page-locked where the
	// device copies such memory faster (D9 of tasks/12b-cuda.md), plain
	// elsewhere. An error is the device's.
	lock(n int) ([]float32, func(), error)
}

// memory is a buffer of a device.
type memory interface {
	Len() int        // its bytes: newMemory's
	view() []float32 // the memory as the host sees it, or nil where it does not
	Release()        // gives it up; a view of it stays valid
}

// library is compiled source. pipeline returns its kernel name, specialized by
// consts, ready to run; a kernel stays valid after Release.
type library interface {
	pipeline(name string, consts ...uint32) (pipeline, error)
	Release()
}

// pipeline is a kernel ready to run, with its limits: the threads that run in
// lockstep, and the most threads of a group.
type pipeline interface {
	Name() string
	Width() int
	MaxThreads() int
	Release()
}

// work is a batch on a device. Batch calls it in order, uploads and zeros,
// then dispatches, then downloads, and with no empty copy. Offsets and n count
// float32s.
type work interface {
	upload(dst memory, off int, src []float32)
	uploadIDs(dst memory, off int, src []uint32)
	zero(dst memory, off, n int)
	dispatch(p pipeline, groups, threads [3]int, args []argument)
	download(dst []float32, src memory, off int) // dst holds the numbers once end returns
	end() (time.Duration, error)                 // runs it, waits, and returns the GPU's time
}

// Buffer is memory of the device. Its numbers reach it by a Batch's Upload
// and come back by its Download. Where the device shares the host's memory,
// they are Go's own, which a mirror and the model's results read in place.
type Buffer struct{ mem memory }

// NewBuffer returns a buffer of the given bytes, zeroed. It panics, as the
// device does, for a size below 1 or past its MaxBuffer.
func (c *Context) NewBuffer(bytes int) *Buffer {
	return &Buffer{c.dev.newMemory(bytes)}
}

// free is the bytes of the device's memory that new buffers may take: its
// working set less what it holds; on a card, what is free of it.
func (c *Context) free() int { return c.dev.MaxWorkingSet() - c.dev.Allocated() }

// megabytes is n bytes in MB, for a message.
func megabytes(n int) string { return fmt.Sprintf("%.1f MB", float64(n)/1e6) }

// Len is the buffer's length in bytes: NewBuffer's.
func (b *Buffer) Len() int { return b.mem.Len() }

// Release gives up the device's memory. A view of it that a mirror or a
// result holds stays valid, as Go's memory. It panics the second time.
func (b *Buffer) Release() { b.mem.Release() }

// mirror is the host's float32s and their place on the device (D9 of
// tasks/12b-cuda.md): one memory where the two share it, on which its copies
// do nothing, and otherwise two, which only a batch's copies make equal; the
// host's then from the device's lock, page-locked on a card.
type mirror struct {
	host   []float32
	buf    *Buffer
	one    bool   // the host's side is the device's memory
	unlock func() // gives up the host's side where it is apart, else nil
}

// newMirror returns a mirror of n ≥ 1 zeros on each side, or the device's
// error at locking the host's side, and then it holds nothing.
func (c *Context) newMirror(n int) (mirror, error) {
	m := mirror{buf: c.NewBuffer(4 * n)}
	if m.host = m.buf.mem.view(); m.host != nil {
		m.one = true
		return m, nil
	}
	host, unlock, err := c.dev.lock(n)
	if err != nil {
		m.buf.Release()
		return mirror{}, err
	}
	m.host, m.unlock = host, unlock
	return m, nil
}

// release gives up both sides: the device's memory, and the host's lock.
// The host's numbers stay valid, as Go's memory.
func (m mirror) release() {
	m.buf.Release()
	if m.unlock != nil {
		m.unlock()
	}
}

// all is the mirror's numbers as one row.
func (m mirror) all() Mat { return Dense(m.buf, 0, 1, len(m.host)) }

// up uploads the host's numbers in the batch b.
func (m mirror) up(b *Batch) {
	if !m.one {
		b.Upload(m.all(), m.host)
	}
}

// zero sets the device's numbers to 0 in the batch b, where the host's are 0
// already, without sending them.
func (m mirror) zero(b *Batch) {
	if !m.one {
		b.Zero(m.all())
	}
}

// down downloads the device's numbers in the batch b.
func (m mirror) down(b *Batch) {
	if !m.one {
		b.Download(m.host, m.all())
	}
}

// load uploads the host's numbers in a batch of their own: those that no pass
// changes go up once.
func (m mirror) load(c *Context) error {
	if m.one {
		return nil
	}
	b := c.Begin()
	m.up(b)
	_, err := b.End()
	return err
}

// Batch is one pass's work on the device (D9 of tasks/10b-gpu.md, D8 of
// tasks/12b-cuda.md), in three stages: Upload, UploadIDs and Zero, then the
// kernels, each a method of Context that records a dispatch, then Download.
// End runs it. A call out of that order panics, so that no kernel reads
// numbers that a later copy brings, and no copy takes numbers that a later
// kernel writes. A batch is used from the goroutine that began it, and ended
// there, once.
type Batch struct {
	work  work
	stage stage
	ups   []upload                              // what it has put on the device, which the checks of indices read
	only  func(name string, groups [3]int) bool // the dispatches it records (Only); nil: all
}

// stage is how far a batch has come.
type stage int

const (
	uploading stage = iota
	dispatching
	downloading
	ended
)

// String names a call of the stage s, for a panic's message.
func (s stage) String() string {
	return [...]string{"an upload", "a dispatch", "a download", "End"}[s]
}

// upload is a place that a batch has written before its dispatches, and the
// host's uint32s that it holds, or nil if it holds float32s.
type upload struct {
	dst Mat
	ids []uint32
}

// Begin begins a batch, which End must end on the same goroutine.
func (c *Context) Begin() *Batch { return &Batch{work: c.dev.begin()} }

// enter moves b on to the stage s of a call, or panics, and leaves b where it
// was: after End; for an upload after a dispatch or a download, or a dispatch
// after a download; and for a download before any dispatch, which could only
// bring back what the host has.
func (b *Batch) enter(s stage) {
	switch {
	case b.stage == ended:
		panic("gpu: a batch used after its End")
	case s < b.stage:
		panic(fmt.Sprintf("gpu: %v after %v of the batch", s, b.stage))
	case s == downloading && b.stage == uploading:
		panic("gpu: a download before a dispatch of the batch")
	}
	b.stage = s
}

// Upload copies src into the dense dst, of as many float32s, before the
// batch's first dispatch. src must not change until End, when the device may
// read it. It panics out of its stage (Batch), for a dst that is not dense,
// and for a src of another length.
func (b *Batch) Upload(dst Mat, src []float32) {
	if b.copies(uploading, "dst", dst, len(src)) {
		b.ups = append(b.ups, upload{dst: dst})
		b.work.upload(dst.Buf.mem, dst.Off, src)
	}
}

// UploadIDs is Upload of uint32s, the indices of Embed, Gather, ScatterAdd and
// the cross-entropy, whose checks read src too.
func (b *Batch) UploadIDs(dst Mat, src []uint32) {
	if b.copies(uploading, "dst", dst, len(src)) {
		b.ups = append(b.ups, upload{dst: dst, ids: src})
		b.work.uploadIDs(dst.Buf.mem, dst.Off, src)
	}
}

// Zero sets the dense dst to 0 on the device, before the batch's first
// dispatch, as an Upload of zeros would. It panics as Upload does.
func (b *Batch) Zero(dst Mat) {
	if n := dst.Rows * dst.Cols; b.copies(uploading, "dst", dst, n) {
		b.ups = append(b.ups, upload{dst: dst})
		b.work.zero(dst.Buf.mem, dst.Off, n)
	}
}

// Download copies the dense src into dst, of as many float32s, after the
// batch's last dispatch: dst holds them once End returns without an error. It
// panics as Upload does.
func (b *Batch) Download(dst []float32, src Mat) {
	if b.copies(downloading, "src", src, len(dst)) {
		b.work.download(dst, src.Buf.mem, src.Off)
	}
}

// copies checks a copy of the stage s, its device's side m, named side,
// against the n numbers of the host's, moves b on to s, and says whether
// there is anything to copy.
func (b *Batch) copies(s stage, side string, m Mat, n int) bool {
	dense(side, m, m.Rows, m.Cols)
	if m.Rows*m.Cols != n {
		panic(fmt.Sprintf("gpu: %v of %d numbers, and %s is %v", s, n, side, m))
	}
	b.enter(s)
	return n > 0
}

// uploaded returns the uint32s that the batch uploaded into the dense m, or
// false unless the last thing it put in any of m is an UploadIDs that covers
// m whole. The host reads them there, since it may not see the device's
// memory.
func (b *Batch) uploaded(m Mat) ([]uint32, bool) {
	n := m.Rows * m.Cols
	for i := len(b.ups) - 1; i >= 0; i-- {
		up := b.ups[i]
		if !overlap(up.dst, m) {
			continue
		}
		lo := m.Off - up.dst.Off
		if lo < 0 || lo+n > len(up.ids) {
			return nil, false
		}
		return up.ids[lo : lo+n], true
	}
	return nil, false
}

// Only makes b record, from its next dispatch on, only the dispatches for
// which keep returns true, given the kernel's name and the grid's groups; the
// others are dropped once the kernel's method has checked them. A profile
// times each kind of kernel of a pass alone this way, by the GPU's clock of a
// batch that holds that kind alone (step 8 of tasks/10b-gpu.md). A nil keep
// records every dispatch, as a batch does from Begin.
func (b *Batch) Only(keep func(name string, groups [3]int) bool) { b.only = keep }

// dispatch records a dispatch of p: a grid of groups groups of threads
// threads each, with args at the kernel's parameters in order. The kernel runs
// at End, after the dispatches before it, whose writes it sees. The device
// panics for a grid or an argument that it does not take.
func (b *Batch) dispatch(p pipeline, groups, threads [3]int, args ...argument) {
	b.enter(dispatching)
	if b.only == nil || b.only(p.Name(), groups) {
		b.work.dispatch(p, groups, threads, args)
	}
}

// End runs the batch and waits for it. It returns the GPU's time, by its own
// clock, and the device's error if a kernel failed, and then no download has
// happened. The batch cannot be used again: every method panics after it.
func (b *Batch) End() (time.Duration, error) {
	b.enter(ended)
	return b.work.end()
}

// argument is a parameter of a kernel: a range of a buffer, or constants.
type argument struct {
	buf        *Buffer // nil for constants
	off, bytes int     // the range, in bytes: the extent that the kernel reads or writes
	v          any     // the constants: 4-byte numbers, or structs and arrays of them
}

// rangeOf is the range of b from offset, length bytes long, as an argument.
func rangeOf(b *Buffer, offset, length int) argument {
	return argument{buf: b, off: offset, bytes: length}
}

// constants is v as an argument, copied when the dispatch is recorded: a
// struct laid out field for field as the kernel's.
func constants(v any) argument { return argument{v: v} }
