package celt

import (
	"math"
	"slices"
	"strings"
	"testing"
)

// TestMDCTRotationArgumentPanics checks that the rotation wrappers compare lengths and
// arguments before a kernel runs. Each slice is one element short with spare capacity
// behind it, so a check that resliced instead (a reslice checks capacity) would pass it
// and let an unchecked kernel touch memory past the slice. Every row must panic on every
// target. The bad-index rows run on the shift-3 static tables, where every gate passes:
// they must panic where a kernel runs, since the kernel stops before the bad index and
// would leave f2 partly unwritten, and return false without panicking elsewhere.
func TestMDCTRotationArgumentPanics(t *testing.T) {
	const n4 = 2
	tw := make([]int16, 2*n4+4)
	bitrev := []int16{1, 0, 0, 0}
	f2 := make([]kissFFTCpx, n4+2)
	buf := make([]int32, 64)
	span1 := 2 * n4                               // (n-1)*1 + 1
	span3 := (2*n4-1)*3 + 1                       // stride 3
	overflowInt := math.MaxInt/2 + 1              // (n-1)*stride goes negative in int
	overflowUint := int(uint(math.MaxUint/3) + 1) // (n-1)*stride wraps to 2 in uint
	cases := []struct {
		name string
		call func() bool
	}{
		// mdctPreRotate(f2, f, tw, bitrev, scale)
		{"forward pre f2 short", func() bool { _, ok := mdctPreRotate(f2[:n4-1], buf[:2*n4], tw[:2*n4], bitrev[:n4], 1); return ok }},
		{"forward pre f short", func() bool { _, ok := mdctPreRotate(f2[:n4], buf[:2*n4-1], tw[:2*n4], bitrev[:n4], 1); return ok }},
		{"forward pre tw short", func() bool { _, ok := mdctPreRotate(f2[:n4], buf[:2*n4], tw[:2*n4-1], bitrev[:n4], 1); return ok }},
		{"forward pre tw long", func() bool { _, ok := mdctPreRotate(f2[:n4], buf[:2*n4], tw[:2*n4+2], bitrev[:n4], 1); return ok }},
		{"forward pre bitrev empty", func() bool { _, ok := mdctPreRotate(f2[:n4], buf[:2*n4], tw[:0], bitrev[:0], 1); return ok }},

		// mdctPostRotate(out, f2, tw, stride, shift)
		{"forward post out short", func() bool { return mdctPostRotate(buf[:span3-1], f2[:n4], tw[:2*n4], 3, 0) }},
		{"forward post out short stride 1", func() bool { return mdctPostRotate(buf[:span1-1], f2[:n4], tw[:2*n4], 1, 0) }},
		{"forward post f2 short", func() bool { return mdctPostRotate(buf[:span1], f2[:n4-1], tw[:2*n4], 1, 0) }},
		{"forward post tw odd", func() bool { return mdctPostRotate(buf[:span1], f2[:n4], tw[:2*n4-1], 1, 0) }},
		{"forward post empty shape", func() bool { return mdctPostRotate(buf[:span1], f2[:n4], tw[:0], 1, 0) }},
		{"forward post stride 0", func() bool { return mdctPostRotate(buf[:span1], f2[:n4], tw[:2*n4], 0, 0) }},
		{"forward post stride -1", func() bool { return mdctPostRotate(buf[:span1], f2[:n4], tw[:2*n4], -1, 0) }},
		{"forward post stride int overflow", func() bool { return mdctPostRotate(buf[:span1], f2[:n4], tw[:2*n4], overflowInt, 0) }},
		{"forward post stride uint wrap", func() bool { return mdctPostRotate(buf[:span1], f2[:n4], tw[:2*n4], overflowUint, 0) }},
		{"forward post shift -1", func() bool { return mdctPostRotate(buf[:span1], f2[:n4], tw[:2*n4], 1, -1) }},
		{"forward post shift 32", func() bool { return mdctPostRotate(buf[:span1], f2[:n4], tw[:2*n4], 1, 32) }},

		// imdctPreRotate(f2, in, tw, bitrev, stride, shift)
		{"inverse pre f2 short", func() bool { return imdctPreRotate(f2[:n4-1], buf[:span1], tw[:2*n4], bitrev[:n4], 1, 0) }},
		{"inverse pre in short", func() bool { return imdctPreRotate(f2[:n4], buf[:span3-1], tw[:2*n4], bitrev[:n4], 3, 0) }},
		{"inverse pre tw short", func() bool { return imdctPreRotate(f2[:n4], buf[:span1], tw[:2*n4-1], bitrev[:n4], 1, 0) }},
		{"inverse pre tw long", func() bool { return imdctPreRotate(f2[:n4], buf[:span1], tw[:2*n4+2], bitrev[:n4], 1, 0) }},
		{"inverse pre empty shape", func() bool { return imdctPreRotate(f2[:n4], buf[:span1], tw[:0], bitrev[:0], 1, 0) }},
		{"inverse pre stride 0", func() bool { return imdctPreRotate(f2[:n4], buf[:span1], tw[:2*n4], bitrev[:n4], 0, 0) }},
		{"inverse pre stride -1", func() bool { return imdctPreRotate(f2[:n4], buf[:span1], tw[:2*n4], bitrev[:n4], -1, 0) }},
		{"inverse pre stride int overflow", func() bool {
			return imdctPreRotate(f2[:n4], buf[:span1], tw[:2*n4], bitrev[:n4], overflowInt, 0)
		}},
		{"inverse pre stride uint wrap", func() bool {
			return imdctPreRotate(f2[:n4], buf[:span1], tw[:2*n4], bitrev[:n4], overflowUint, 0)
		}},
		{"inverse pre shift -1", func() bool { return imdctPreRotate(f2[:n4], buf[:span1], tw[:2*n4], bitrev[:n4], 1, -1) }},
		{"inverse pre shift 32", func() bool { return imdctPreRotate(f2[:n4], buf[:span1], tw[:2*n4], bitrev[:n4], 1, 32) }},

		// imdctPostRotate(out, f2, tw, shift)
		{"inverse post out short", func() bool { return imdctPostRotate(buf[:2*n4-1], f2[:n4], tw[:2*n4], 0) }},
		{"inverse post f2 short", func() bool { return imdctPostRotate(buf[:2*n4], f2[:n4-1], tw[:2*n4], 0) }},
		{"inverse post tw odd", func() bool { return imdctPostRotate(buf[:2*n4], f2[:n4], tw[:2*n4-1], 0) }},
		{"inverse post tw empty", func() bool { return imdctPostRotate(buf[:2*n4], f2[:n4], tw[:0], 0) }},
		{"inverse post shift -1", func() bool { return imdctPostRotate(buf[:2*n4], f2[:n4], tw[:2*n4], -1) }},
		{"inverse post shift 32", func() bool { return imdctPostRotate(buf[:2*n4], f2[:n4], tw[:2*n4], 32) }},
	}
	for _, c := range cases {
		func() {
			defer func() {
				if p := recover(); !isWrapperPanic(p) {
					t.Errorf("%s: panic %v, want a celt: argument panic (kernels %v)", c.name, p, hasMDCTKernels)
				}
			}()
			c.call()
		}()
	}

	l := &mode48000_960.mdct
	tw3 := l.rotTw[3]
	N4 := len(l.kfft[3].bitrev)
	in := make([]int32, 2*N4)
	big := make([]kissFFTCpx, N4)
	for _, bad := range []int16{int16(N4), -1} {
		br := slices.Clone(l.kfft[3].bitrev)
		br[N4/2+1] = bad
		for _, c := range []struct {
			name string
			call func() bool
		}{
			{"forward pre", func() bool { _, ok := mdctPreRotate(big, in, tw3, br, 17476); return ok }},
			{"inverse pre", func() bool { return imdctPreRotate(big, in, tw3, br, 1, 0) }},
		} {
			func() {
				defer func() {
					if p := recover(); (p != nil) != hasMDCTKernels || (p != nil && !isWrapperPanic(p)) {
						t.Errorf("%s with bitrev entry %d: panic %v, want a celt: panic %v", c.name, bad, p, hasMDCTKernels)
					}
				}()
				if c.call() {
					t.Errorf("%s with bitrev entry %d: reported a kernel run", c.name, bad)
				}
			}()
		}
	}
}

// isWrapperPanic reports whether a recovered value is one of the wrappers' own panics,
// not a runtime error such as a slice bounds failure.
func isWrapperPanic(p any) bool {
	s, ok := p.(string)
	return ok && strings.HasPrefix(s, "celt:")
}

// TestMDCTRotationTwiddlesPrecomputed checks the rotation twiddles built at init against
// each shift's sub-table of the trig table (mdctSubTable). On a
// host without kernels nothing else reads rotTw, so a cosine and sine swap or a trigOff
// slip in the builder would go unseen there. It also checks that no value is -32768,
// which the NEON kernels cannot multiply MinInt32 by (they saturate where S_MUL wraps)
// and which random data would almost never expose, and that every N4 is a multiple of 4,
// which the AVX2 and NEON kernels need.
func TestMDCTRotationTwiddlesPrecomputed(t *testing.T) {
	l := &mode48000_960.mdct
	for shift := 0; shift <= l.maxshift; shift++ {
		sub := mdctSubTable(l, shift)
		N4 := len(sub) / 2
		tw := l.rotTw[shift]
		if len(tw) != 2*N4 || len(l.kfft[shift].bitrev) != N4 {
			t.Fatalf("shift %d: len(rotTw) = %d, len(bitrev) = %d, want %d and %d", shift, len(tw), len(l.kfft[shift].bitrev), 2*N4, N4)
		}
		if N4%4 != 0 {
			t.Errorf("shift %d: N4 = %d is not a multiple of 4", shift, N4)
		}
		for k := 0; k < N4; k++ {
			if tw[2*k] != sub[k] || tw[2*k+1] != sub[N4+k] {
				t.Fatalf("shift %d k %d: rotTw = (%d, %d), want (%d, %d)", shift, k, tw[2*k], tw[2*k+1], sub[k], sub[N4+k])
			}
		}
		if slices.Contains(tw, math.MinInt16) {
			t.Errorf("shift %d: rotTw holds -32768", shift)
		}
	}
}

// TestHoldsStrided checks the span test of the strided wrappers: n values stride apart
// need (n-1)*stride+1 elements, and a count or stride below 1 or a product wider than an
// int never fits.
func TestHoldsStrided(t *testing.T) {
	x := make([]int32, 10)
	for _, c := range []struct {
		name      string
		n, stride int
		want      bool
	}{
		{"exact span", 4, 3, true},
		{"one short", 11, 1, false}, // needs 11 elements
		{"n 0 stride 0", 0, 0, false},
		{"n 1 stride -1", 1, -1, false},
		{"n 0 stride 1", 0, 1, false},
		{"product wraps to 0", 5, math.MaxInt/2 + 1, false}, // 4 * 2^(bits-2) wraps to 0
	} {
		if got := holdsStrided(x, c.n, c.stride); got != c.want {
			t.Errorf("%s: holdsStrided(len %d, %d, %d) = %v, want %v", c.name, len(x), c.n, c.stride, got, c.want)
		}
	}
}
