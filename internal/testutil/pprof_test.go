package testutil

import (
	"bytes"
	"context"
	"encoding/binary"
	"maps"
	"runtime"
	"runtime/pprof"
	"slices"
	"strings"
	"testing"
	"time"
)

// pb is a protobuf message that a test builds field by field.
type pb []byte

// key appends the key of field num with wire type wire.
func (b pb) key(num, wire int) pb { return binary.AppendUvarint(b, uint64(num)<<3|uint64(wire)) }

// varint appends field num as a varint.
func (b pb) varint(num int, v uint64) pb { return binary.AppendUvarint(b.key(num, 0), v) }

// bytes appends field num as length-delimited bytes: a string, a message or
// packed varints.
func (b pb) bytes(num int, v []byte) pb {
	return append(binary.AppendUvarint(b.key(num, 2), uint64(len(v))), v...)
}

// packed returns vs as packed varints.
func packed(vs ...uint64) []byte {
	var b []byte
	for _, v := range vs {
		b = binary.AppendUvarint(b, v)
	}
	return b
}

// profileStrings is the string table of the profiles of the tests.
var profileStrings = []string{"", "samples", "count", "cpu", "nanoseconds", "main.f", "main.g", "main.h", "seconds"}

// stringTable returns the string table ss as fields 6, one per string.
func stringTable(ss ...string) pb {
	var p pb
	for _, s := range ss {
		p = p.bytes(6, []byte(s))
	}
	return p
}

// testProfile returns a CPU profile with samples of 10, 20, 5, 1 and 2 ms, its
// fields in the order runtime/pprof writes them, the strings last. Location 1
// is main.f; location 2 is main.g inlined into main.h; location 3 has no line.
// The samples' innermost locations are 1, 2, 3, none and 9, which is not in
// the profile, so main.f has 10 ms, main.g 20 and "?" the other 8. Their
// varints come one per field and packed. Each function's name follows a 0,
// which the last overrides, and comes before a field 2 of bytes, which is no
// name and is skipped, and so are three unknown fields of wire types 0, 1 and
// 5, the last at the very end.
//
// The labels, strings 9 to 11 of the table (labelStrings), are part = a on
// main.f; part = b on main.g; b = a and part = a on location 3; part = 7, a
// number, on the sample without a location; and none on location 9's.
func testProfile() pb {
	ms := uint64(time.Millisecond)
	var p pb
	p = p.bytes(1, pb{}.varint(1, 1).varint(2, 2))
	p = p.bytes(1, pb{}.varint(1, 3).varint(2, 4))
	label := func(key, str uint64) []byte { return pb{}.varint(1, key).varint(2, str) }
	p = p.bytes(2, pb{}.varint(1, 1).varint(2, 1).varint(2, 10*ms).bytes(3, label(9, 10)))
	p = p.bytes(2, pb{}.bytes(1, packed(2, 1)).bytes(3, label(9, 11)).bytes(2, packed(2, 20*ms)))
	p = p.bytes(2, pb{}.varint(1, 3).varint(2, 1).varint(2, 5*ms).bytes(3, label(11, 10)).bytes(3, label(9, 10)))
	p = p.bytes(2, pb{}.varint(2, 1).varint(2, 1*ms).bytes(3, pb{}.varint(1, 9).varint(3, 7)))
	p = p.bytes(2, pb{}.varint(1, 9).varint(2, 1).varint(2, 2*ms))
	p = p.bytes(4, pb{}.varint(1, 1).bytes(4, pb{}.varint(1, 1).varint(2, 12)))
	p = p.bytes(4, pb{}.varint(1, 2).bytes(4, pb{}.varint(1, 2)).bytes(4, pb{}.varint(1, 3)))
	p = p.bytes(4, pb{}.varint(1, 3))
	for id := range uint64(3) {
		p = p.bytes(5, pb{}.varint(1, id+1).varint(2, 0).varint(2, id+5).bytes(2, nil))
	}
	p = p.varint(12, 10*ms)
	p = binary.LittleEndian.AppendUint64(p.key(99, 1), 7)
	p = append(p, stringTable(slices.Concat(profileStrings, labelStrings)...)...)
	return binary.LittleEndian.AppendUint32(p.key(98, 5), 7)
}

// labelStrings are the keys and values of testProfile's labels, after
// profileStrings in its table.
var labelStrings = []string{"part", "a", "b"}

// TestReadProfile: the total and the flat time of every function of
// testProfile, which add up.
func TestReadProfile(t *testing.T) {
	p, err := ReadProfile(bytes.NewReader(Gzipped(t, testProfile())))
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]time.Duration{"main.f": 10 * time.Millisecond, "main.g": 20 * time.Millisecond, "?": 8 * time.Millisecond}
	if p.Total != 38*time.Millisecond || !maps.Equal(p.Flat, want) {
		t.Errorf("ReadProfile = %v, %v; want 38ms, %v", p.Total, p.Flat, want)
	}
}

// TestReadLabeledProfile: the samples of each label of testProfile, by any of
// a sample's labels; a number matches only an empty value, and a label that
// no sample carries gives an empty profile.
func TestReadLabeledProfile(t *testing.T) {
	ms := time.Millisecond
	for _, tt := range []struct {
		key, value string
		total      time.Duration
		flat       map[string]time.Duration
	}{
		{"part", "a", 15 * ms, map[string]time.Duration{"main.f": 10 * ms, "?": 5 * ms}},
		{"part", "b", 20 * ms, map[string]time.Duration{"main.g": 20 * ms}},
		{"part", "", 1 * ms, map[string]time.Duration{"?": 1 * ms}},
		{"b", "a", 5 * ms, map[string]time.Duration{"?": 5 * ms}},
		{"a", "part", 0, map[string]time.Duration{}},
	} {
		p, err := ReadLabeledProfile(bytes.NewReader(Gzipped(t, testProfile())), tt.key, tt.value)
		if err != nil {
			t.Fatal(err)
		}
		if p.Total != tt.total || !maps.Equal(p.Flat, tt.flat) {
			t.Errorf("ReadLabeledProfile(%s = %q) = %v, %v; want %v, %v", tt.key, tt.value, p.Total, p.Flat, tt.total, tt.flat)
		}
	}
}

// TestReadProfileErrors: each broken input is an error that says what broke,
// and none panics. A broken label is an error only where labels are read, so
// ReadProfile reads those inputs.
func TestReadProfileErrors(t *testing.T) {
	cpu := pb{}.bytes(1, pb{}.varint(1, 3).varint(2, 4))
	table := stringTable(profileStrings...)
	for _, tt := range []struct {
		name, want string
		data       []byte // a message, gzipped unless raw
		raw        bool
	}{
		{"not gzip", "gzip: invalid header", []byte("not a profile at all"), true},
		{"gzip cut short", "unexpected EOF", Gzipped(t, testProfile())[:40], true},
		{"a key cut short", "key is cut short", []byte{0x80}, false},
		{"a varint cut short", "varint of field 12", append(pb{}.key(12, 0), 0x80), false},
		{"bytes past the end", "bytes of field 6 run past", append(pb{}.key(6, 2), 5, 'a'), false},
		{"a fixed64 past the end", "value of field 99 runs past", append(pb{}.key(99, 1), 1, 2, 3), false},
		{"a group", "field 3 has wire type 3", pb{}.key(3, 3), false},
		{"a string that is a varint", "field 6 has wire type 0", pb{}.varint(6, 1), false},
		{"a sample that is a varint", "field 2 has wire type 0, want a message", pb{}.varint(2, 1), false},
		{"a packed value cut short", "packed varint of field 2", pb{}.bytes(2, pb{}.bytes(2, []byte{0x80})), false},
		{"a value of 4 bytes", "field 2 has wire type 5, want varints", pb{}.bytes(2, binary.LittleEndian.AppendUint32(pb{}.key(2, 5), 1)), false},
		{"a location of 4 bytes", "field 1 has wire type 5, want varints", pb{}.bytes(2, binary.LittleEndian.AppendUint32(pb{}.key(1, 5), 1)), false},
		{"a line that is a varint", "field 4 has wire type 0", pb{}.bytes(4, pb{}.varint(1, 1).varint(4, 1)), false},
		{"a type outside the strings", "string index 9 in a table of 9", append(pb{}.bytes(1, pb{}.varint(1, 9)), table...), false},
		{"a unit outside the strings", "string index 20 in a table of 9", append(pb{}.bytes(1, pb{}.varint(1, 3).varint(2, 20)), table...), false},
		{"no cpu", "not a CPU profile", append(pb{}.bytes(1, pb{}.varint(1, 1).varint(2, 2)), table...), false},
		{"cpu in seconds", "not a CPU profile", append(pb{}.bytes(1, pb{}.varint(1, 3).varint(2, 8)), table...), false},
		{"too few values", "a sample has 0 values, want 1", slices.Concat(cpu, pb{}.bytes(2, pb{}.varint(1, 1)), table), false},
		{"a name outside the strings", "string index 30 in a table of 9", slices.Concat(cpu,
			pb{}.bytes(2, pb{}.varint(1, 1).varint(2, 1)),
			pb{}.bytes(4, pb{}.varint(1, 1).bytes(4, pb{}.varint(1, 1))),
			pb{}.bytes(5, pb{}.varint(1, 1).varint(2, 30)), table), false},
	} {
		data := tt.data
		if !tt.raw {
			data = Gzipped(t, data)
		}
		_, err := ReadProfile(bytes.NewReader(data))
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: ReadProfile error %v, want one with %q", tt.name, err, tt.want)
		}
	}
	for _, tt := range []struct {
		name, want string
		sample     pb // a sample of one value, cpu's, and a broken label
	}{
		{"a label that is a varint", "field 3 has wire type 0, want a message", pb{}.varint(2, 1).varint(3, 1)},
		{"a key outside the strings", "string index 30 in a table of 9", pb{}.varint(2, 1).bytes(3, pb{}.varint(1, 30).varint(2, 1))},
		{"a value outside the strings", "string index 40 in a table of 9", pb{}.varint(2, 1).bytes(3, pb{}.varint(1, 1).varint(2, 40))},
	} {
		data := Gzipped(t, slices.Concat(cpu, pb{}.bytes(2, tt.sample), table))
		if _, err := ReadProfile(bytes.NewReader(data)); err != nil {
			t.Errorf("%s: ReadProfile error %v, want none: it skips labels", tt.name, err)
		}
		_, err := ReadLabeledProfile(bytes.NewReader(data), "part", "a")
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: ReadLabeledProfile error %v, want one with %q", tt.name, err, tt.want)
		}
	}
}

// spin returns the n-th number of a linear congruential sequence: a function
// that keeps one core busy for a time proportional to n and touches no memory.
//
//go:noinline
func spin(n int) uint64 {
	var x uint64
	for range n {
		x = x*6364136223846793005 + 1442695040888963407
	}
	return x
}

// spinShare is the least of a profile's total that spin must have, when spin
// is all that the profiled code runs: half, or a quarter on Windows, whose
// profiler samples every thread that is not parked, running or not. On a
// loaded machine half of the samples were another thread's (step 2 of
// tasks/12b-cuda.md), and 58% of a labeled part's (step 3).
func spinShare(total time.Duration) time.Duration {
	if runtime.GOOS == "windows" {
		return total / 4
	}
	return total / 2
}

// TestReadProfileOfRuntime: a profile that runtime/pprof wrote while spin ran
// about 0.3 s on one core. Its total is some of that, its flat times add up to
// it, and spin has at least spinShare of it. The work is fixed, not the time,
// so that a loaded machine only makes it slower.
func TestReadProfileOfRuntime(t *testing.T) {
	var b bytes.Buffer
	if err := pprof.StartCPUProfile(&b); err != nil {
		t.Skip(err) // go test -cpuprofile holds the profiler
	}
	x := spin(3e8)
	pprof.StopCPUProfile()
	p, err := ReadProfile(&b)
	if err != nil {
		t.Fatal(err)
	}
	var sum time.Duration
	for _, d := range p.Flat {
		sum += d
	}
	own, least := p.Flat["tolk/internal/testutil.spin"], spinShare(p.Total)
	t.Logf("total %v, spin %v (x = %d)", p.Total, own, x)
	if !(p.Total >= 50*time.Millisecond) || sum != p.Total || !(own >= least) {
		t.Errorf("total %v, flat %v in all and %v in spin; want ≥ 50ms, the total, and at least %v", p.Total, sum, own, least)
	}
}

// TestReadLabeledProfileOfRuntime: spin ran under pprof.Do with a label, and
// then as long again without it. The labeled profile has at least 50 ms less
// than the whole, and spin has at least spinShare of it.
func TestReadLabeledProfileOfRuntime(t *testing.T) {
	var b bytes.Buffer
	if err := pprof.StartCPUProfile(&b); err != nil {
		t.Skip(err) // go test -cpuprofile holds the profiler
	}
	var x uint64
	pprof.Do(context.Background(), pprof.Labels("part", "a"), func(context.Context) { x = spin(3e8) })
	x += spin(3e8)
	pprof.StopCPUProfile()
	whole, err := ReadProfile(bytes.NewReader(b.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	p, err := ReadLabeledProfile(bytes.NewReader(b.Bytes()), "part", "a")
	if err != nil {
		t.Fatal(err)
	}
	own := p.Flat["tolk/internal/testutil.spin"]
	t.Logf("whole %v, labeled %v, spin in it %v (x = %d)", whole.Total, p.Total, own, x)
	if least := spinShare(p.Total); !(p.Total >= 50*time.Millisecond) || !(p.Total <= whole.Total-50*time.Millisecond) || !(own >= least) {
		t.Errorf("labeled %v of %v, spin %v; want ≥ 50ms, at least 50ms less than the whole, and spin at least %v", p.Total, whole.Total, own, least)
	}
}

// TestProfileTop: the most flat time first, a tie by name, and no more names
// than the profile has.
func TestProfileTop(t *testing.T) {
	p := Profile{Flat: map[string]time.Duration{"a": 1, "b": 3, "c": 3, "d": 2}}
	for _, tt := range []struct {
		n    int
		want []string
	}{
		{0, []string{}},
		{3, []string{"b", "c", "d"}},
		{10, []string{"b", "c", "d", "a"}},
	} {
		if got := p.Top(tt.n); !slices.Equal(got, tt.want) {
			t.Errorf("Top(%d) = %q, want %q", tt.n, got, tt.want)
		}
	}
}
