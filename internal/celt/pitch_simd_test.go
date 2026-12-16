package celt

import (
	"math"
	"strconv"
	"testing"
)

// Differential tests for the SIMD pitch kernels. celtInnerProd and xcorrKernel
// are backed by github.com/tphakala/simd/i16 (i16.DotProduct and i16.XCorr) on
// every architecture (pitch_simd.go), while celtInnerProdGeneric and
// xcorrKernelGeneric in pitch_ref.go are the scalar reference. These tests
// compare the live library-backed kernels against that reference on identical
// inputs, so a mapping bug (wrong slice, wrong operand order, write-vs-
// accumulate) or a library regression surfaces here.
//
// The hazard being hunted here is a vector kernel that agrees with the scalar
// path on well-behaved audio-shaped input but diverges on the corners:
//
//   - -32768 (INT16_MIN) operands. This is the one input where the products can
//     reach 2^30 and a widening multiply-accumulate lane can land exactly on
//     2^31, i.e. wrap to INT32_MIN. A kernel that saturates instead of wrapping
//     passes random tests and fails here.
//   - int32 accumulator overflow. MAC16_16 accumulates into a *wrapping* int32;
//     any implementation that widens to int64 and saturates, or that reduces
//     lanes through a wider type without truncating back, diverges once the sum
//     exceeds 2^31.
//   - every tail remainder. The library's vector loops step several samples at a
//     time and hand the rest to a scalar epilogue, so every length mod the
//     vector width has to be exercised -- hence every length from 0 to 600
//     rather than a handful of sizes.
//
// A codec that is bit-exact for random input and wrong on INT16_MIN would ship
// broken packets on real clipped audio, so these cases are tested deliberately
// rather than hoped for.

const simdMaxLen = 600

// fillPattern is one adversarial input generator: given the sample index and the
// length of x, it returns the x and y sample at that index.
//
// n is passed because a pattern that wants to place a sample at the END of the
// vector has to key off the length actually under test. Keying off a global
// maximum instead silently degrades the pattern to all-zero for every shorter
// length, which is exactly the tail-boundary coverage these tests exist to give.
type fillPattern struct {
	name string
	f    func(i, n int) (x, y int16)
}

// simdPatterns are the input patterns both kernels are tested against. The
// wraparound cases are engineered, not incidental: "all INT16_MIN" reaches the
// 2^31 PMADDWD corner on every single lane, and the saturating patterns push the
// int32 accumulator through several full wraps well before length 600.
var simdPatterns = []fillPattern{
	{"all zero", func(_, _ int) (int16, int16) { return 0, 0 }},
	{"all INT16_MIN", func(_, _ int) (int16, int16) { return math.MinInt16, math.MinInt16 }},
	{"all INT16_MAX", func(_, _ int) (int16, int16) { return math.MaxInt16, math.MaxInt16 }},
	{"INT16_MIN x INT16_MAX", func(_, _ int) (int16, int16) { return math.MinInt16, math.MaxInt16 }},
	{"INT16_MIN x 1", func(_, _ int) (int16, int16) { return math.MinInt16, 1 }},
	{"alternating signs", func(i, _ int) (int16, int16) {
		if i%2 == 0 {
			return math.MinInt16, math.MaxInt16
		}
		return math.MaxInt16, math.MinInt16
	}},
	{"alternating INT16_MIN/0", func(i, _ int) (int16, int16) {
		if i%2 == 0 {
			return math.MinInt16, math.MinInt16
		}
		return 0, 0
	}},
	// Every product is +2^30, so the accumulator wraps every 2 samples: this
	// walks the full int32 range over and over.
	{"forced accumulator wrap", func(_, _ int) (int16, int16) { return math.MinInt16, math.MinInt16 }},
	// Products alternate around the top of the int32 range to straddle the wrap
	// boundary rather than sail through it.
	{"straddle INT32_MAX", func(i, _ int) (int16, int16) {
		if i%3 == 0 {
			return math.MaxInt16, math.MaxInt16
		}
		return math.MinInt16, math.MaxInt16
	}},
	{"one nonzero at end", func(i, n int) (int16, int16) {
		if i == n-1 {
			return math.MinInt16, math.MinInt16
		}
		return 0, 0
	}},
	{"lcg pseudorandom", func(i, _ int) (int16, int16) {
		s := uint32(i)*2654435761 ^ 0x9E3779B9
		s = s*1664525 + 1013904223
		t := s*1664525 + 1013904223
		return int16(s >> 16), int16(t >> 16)
	}},
	{"full-scale ramp", func(i, _ int) (int16, int16) {
		return int16(math.MinInt16 + i%65536), int16(math.MaxInt16 - i%65536)
	}},
}

// poisonPad samples of poisonValue are written into the spare capacity past the
// logical end of every slice makeVecs returns. A kernel that reads past its
// operand length lands in this region and diverges from the scalar reference
// (which reads only the logical length), turning a silent over-read into a
// deterministic differential failure instead of a read of zeroed allocator
// padding. poisonValue (0x5555) is deliberately odd, so its self-product is odd
// and has full additive order (2^32) in the wrapping int32 accumulator: even a
// block-aligned, even-count over-read shifts the sum and is caught. INT16_MIN
// would be useless as the poison here, because its self-product 2^30 has
// additive order 4, so a block-aligned over-read of it sums to exactly zero and
// stays invisible. That is why the poison tail carries its own odd value rather
// than reusing the adversarial operand patterns above (several of which center
// on INT16_MIN for their wrap behavior). poisonPad is 32, wider than one whole
// block of the widest backend kernel (16 samples on AVX2).
const (
	poisonPad   = 32
	poisonValue = 0x5555
)

// makeVecs builds x and y for a pattern. y is given `slack` extra samples beyond
// n, which xcorrKernel needs (it reads three past the end of x). Both returned
// slices carry poisonPad poison samples in the spare capacity past their logical
// length (see poisonValue), so an over-reading kernel fails the differential
// comparison rather than silently reading zeroed padding.
func makeVecs(p fillPattern, n, slack int) (x, y []int16) {
	xback := make([]int16, n+poisonPad)
	yback := make([]int16, n+slack+poisonPad)
	for i := range xback {
		if i < n {
			xv, _ := p.f(i, n)
			xback[i] = xv
		} else {
			xback[i] = poisonValue
		}
	}
	for i := range yback {
		if i < n+slack {
			_, yv := p.f(i, n)
			yback[i] = yv
		} else {
			yback[i] = poisonValue
		}
	}
	return xback[:n], yback[:n+slack]
}

// simdTestLengths returns the sample lengths the SIMD differential sweep runs
// at. The full set is every length from 0 to simdMaxLen: that breadth is the
// whole point of these tests, because the vector kernels hand every length's
// tail remainder to a hand-written scalar epilogue and a bug there can hide at
// all but a single length. Paying the full sweep on every PR is what issue #15
// is about, so under -short we run a representative subset and leave the
// exhaustive sweep to the nightly (non -short) job.
//
// The subset keeps every length 0..40, which already covers every residue
// modulo the 4, 8 and 16 sample block widths several times over, and then adds
// every multiple of those block widths up to simdMaxLen together with its two
// neighbors. The block widths are the strides the i16 library's vector loops
// use (4 samples per SMLAL/SMLAL2 on arm64, 8 per PMADDWD and 16 per AVX2 on
// amd64), so each boundary and its neighbors straddle the point where the
// vector body stops and the scalar epilogue begins, sampled at large lengths
// where the wrapping int32 accumulator has walked far from zero. Every boundary
// neighbor, being one off a block multiple, drives a non-zero tail remainder,
// so the scalar epilogue stays exercised for every pattern even in the short
// subset.
func simdTestLengths(short bool) []int {
	if !short {
		lengths := make([]int, 0, simdMaxLen+1)
		for n := 0; n <= simdMaxLen; n++ {
			lengths = append(lengths, n)
		}
		return lengths
	}

	keep := make([]bool, simdMaxLen+1)
	for n := 0; n <= 40 && n <= simdMaxLen; n++ {
		keep[n] = true
	}
	for _, width := range []int{4, 8, 16} {
		for m := width; m <= simdMaxLen; m += width {
			for _, n := range []int{m - 1, m, m + 1} {
				if n >= 0 && n <= simdMaxLen {
					keep[n] = true
				}
			}
		}
	}

	lengths := make([]int, 0, simdMaxLen+1)
	for n, ok := range keep {
		if ok {
			lengths = append(lengths, n)
		}
	}
	return lengths
}

func TestCeltInnerProdSIMDMatchesScalar(t *testing.T) {
	lengths := simdTestLengths(testing.Short())
	for _, p := range simdPatterns {
		t.Run(p.name, func(t *testing.T) {
			t.Parallel()
			for _, n := range lengths {
				x, y := makeVecs(p, n, 0)
				want := celtInnerProdGeneric(x, 0, y, 0, n)
				got := celtInnerProd(x, 0, y, 0, n)
				if got != want {
					t.Fatalf("n=%d: celtInnerProd = %d, scalar reference = %d", n, got, want)
				}
			}
		})
	}
}

// TestCeltInnerProdShiftedMatchesScalar compares celtInnerProdShifted with
// celtInnerProdShiftedGeneric for every pattern, length and shift from 0 to 31, and
// checks that an x or y window one element past the slice panics even with capacity
// behind it.
func TestCeltInnerProdShiftedMatchesScalar(t *testing.T) {
	lengths := simdTestLengths(testing.Short())
	for _, p := range simdPatterns {
		t.Run(p.name, func(t *testing.T) {
			t.Parallel()
			for _, n := range lengths {
				x, y := makeVecs(p, n, 0)
				for shift := 0; shift <= 31; shift++ {
					want := celtInnerProdShiftedGeneric(x, 0, y, 0, n, shift)
					got := celtInnerProdShifted(x, 0, y, 0, n, shift)
					if got != want {
						t.Fatalf("n=%d shift=%d: celtInnerProdShifted = %d, scalar reference = %d", n, shift, got, want)
					}
				}
			}
		})
	}

	back := make([]int16, 20)
	if !panics(func() { celtInnerProdShifted(back[:10], 5, back, 0, 6, 2) }) {
		t.Error("x window past len (len 10 cap 20, xOff 5, N 6): no panic")
	}
	if !panics(func() { celtInnerProdShifted(back, 0, back[:10], 5, 6, 2) }) {
		t.Error("y window past len (len 10 cap 20, yOff 5, N 6): no panic")
	}
}

// TestCeltInnerProdSIMDOffsets exercises non-zero xOff/yOff, which is how every
// real caller uses it (removeDoubling correlates x against x at a lag) and which
// is where the assembly's base-pointer arithmetic could go wrong. Offsets are
// deliberately not equal to each other and not multiples of the vector width, so
// the two operands sit at different misalignments.
func TestCeltInnerProdSIMDOffsets(t *testing.T) {
	for _, p := range simdPatterns {
		t.Run(p.name, func(t *testing.T) {
			t.Parallel()
			for _, xOff := range []int{0, 1, 3, 7, 8, 15} {
				for _, yOff := range []int{0, 1, 2, 5, 9, 16} {
					for _, n := range []int{0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 31, 33, 100, 240, 481} {
						x, y := makeVecs(p, n+xOff, 0)
						_, y2 := makeVecs(p, n+yOff, 0)
						y = append(y, y2...) //nolint:gocritic // building a longer y, not reassigning a param alias
						want := celtInnerProdGeneric(x, xOff, y, yOff, n)
						got := celtInnerProd(x, xOff, y, yOff, n)
						if got != want {
							t.Fatalf("xOff=%d yOff=%d n=%d: celtInnerProd = %d, scalar reference = %d",
								xOff, yOff, n, got, want)
						}
						shift := (xOff + 2*yOff + n) % 32
						want = celtInnerProdShiftedGeneric(x, xOff, y, yOff, n, shift)
						got = celtInnerProdShifted(x, xOff, y, yOff, n, shift)
						if got != want {
							t.Fatalf("xOff=%d yOff=%d n=%d shift=%d: celtInnerProdShifted = %d, scalar reference = %d",
								xOff, yOff, n, shift, got, want)
						}
					}
				}
			}
		})
	}
}

// TestDualInnerProdMatchesScalar checks which lag each dualInnerProd result belongs
// to and which window it covers, at the lengths remove_doubling uses (half of a 2.5,
// 5, 10 or 20 ms frame) and its buffer layout: the signal starts at 512 and ends with
// the buffer. Offset 512 is lag 0, and offsets 1 and 0 are the longest lags it reaches.
func TestDualInnerProdMatchesScalar(t *testing.T) {
	const xb = 512 // maxperiod/2 in removeDoubling
	for _, p := range simdPatterns {
		t.Run(p.name, func(t *testing.T) {
			t.Parallel()
			for _, n := range []int{60, 120, 240, 480} {
				x, _ := makeVecs(p, xb+n, 0)
				for _, off := range [][2]int{{xb, 101}, {411, 303}, {1, 0}} {
					got1, got2 := dualInnerProd(x, xb, off[0], off[1], n)
					want1 := celtInnerProdGeneric(x, xb, x, off[0], n)
					want2 := celtInnerProdGeneric(x, xb, x, off[1], n)
					if got1 != want1 || got2 != want2 {
						t.Fatalf("n=%d offsets=%v: dualInnerProd = %d, %d, scalar reference = %d, %d",
							n, off, got1, got2, want1, want2)
					}
				}
			}
		})
	}
}

// TestDualInnerProdWindowGuard pins the panic on a window that runs past len(x). cap
// is larger than len on purpose: slicing is bounded by cap, so without celtInnerProd's
// index checks each of these windows would sum stale samples from the spare capacity.
func TestDualInnerProdWindowGuard(t *testing.T) {
	x := make([]int16, 10, 20)
	const n = 6
	for _, c := range []struct {
		name         string
		xb, y01, y02 int
	}{
		{"xb", 5, 0, 0},
		{"y01b", 0, 5, 0},
		{"y02b", 0, 0, 5},
	} {
		t.Run(c.name, func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Errorf("window [5:11] of a slice with len 10 did not panic")
				}
			}()
			dualInnerProd(x, c.xb, c.y01, c.y02, n)
		})
	}
}

func TestXcorrKernelSIMDMatchesScalar(t *testing.T) {
	// Non-zero seeds prove the kernel *accumulates* into sum rather than
	// overwriting it, and that the seed is carried through the wrap correctly.
	seeds := [][4]int32{
		{0, 0, 0, 0},
		{1, -1, 2, -2},
		{math.MaxInt32, math.MinInt32, math.MaxInt32 - 1, math.MinInt32 + 1},
		{-1, -1, -1, -1},
	}
	lengths := simdTestLengths(testing.Short())
	for _, p := range simdPatterns {
		t.Run(p.name, func(t *testing.T) {
			t.Parallel()
			for _, n := range lengths {
				// xcorrKernel reads three samples of y past the end of x.
				x, y := makeVecs(p, n, 3)
				for si, seed := range seeds {
					want := seed
					xcorrKernelGeneric(x, y, &want, n)
					got := seed
					xcorrKernel(x, y, &got, n)
					if got != want {
						t.Fatalf("n=%d seed=%d: xcorrKernel = %v, scalar reference = %v",
							n, si, got, want)
					}
				}
			}
		})
	}
}

// TestCeltPitchXcorrSIMDMatchesScalar checks the whole driver loop, not just the
// kernel: celtPitchXcorr mixes the vectorized xcorrKernel (four lags at a time)
// with a celtInnerProd tail when maxPitch is not a multiple of 4, so both paths
// have to agree with a fully scalar recomputation, including the returned
// running maximum.
func TestCeltPitchXcorrSIMDMatchesScalar(t *testing.T) {
	for _, p := range simdPatterns {
		t.Run(p.name, func(t *testing.T) {
			t.Parallel()
			for _, len_ := range []int{3, 4, 5, 7, 8, 9, 16, 17, 60, 240} {
				// Cover every maxPitch mod 4 so the scalar tail is exercised.
				for _, maxPitch := range []int{1, 2, 3, 4, 5, 6, 7, 8, 17, 244} {
					x, y := makeVecs(p, len_+maxPitch+8, 0)
					x = x[:len_]

					xcorr := make([]int32, maxPitch)
					maxcorr := celtPitchXcorr(x, y, xcorr, len_, maxPitch)

					// Independent scalar recomputation from the definition.
					wantXcorr := make([]int32, maxPitch)
					wantMax := int32(1)
					for i := 0; i < maxPitch; i++ {
						s := celtInnerProdGeneric(x, 0, y, i, len_)
						wantXcorr[i] = s
						if s > wantMax {
							wantMax = s
						}
					}
					for i := range wantXcorr {
						if xcorr[i] != wantXcorr[i] {
							t.Fatalf("len_=%d maxPitch=%d: xcorr[%d] = %d, want %d",
								len_, maxPitch, i, xcorr[i], wantXcorr[i])
						}
					}
					if maxcorr != wantMax {
						t.Fatalf("len_=%d maxPitch=%d: maxcorr = %d, want %d",
							len_, maxPitch, maxcorr, wantMax)
					}
				}
			}
		})
	}
}

func FuzzCeltInnerProd(f *testing.F) {
	f.Add([]byte{}, []byte{})
	f.Add([]byte{0x00, 0x80}, []byte{0x00, 0x80})                         // INT16_MIN * INT16_MIN
	f.Add([]byte{0xff, 0x7f, 0xff, 0x7f}, []byte{0x00, 0x80, 0x00, 0x80}) // MAX * MIN
	f.Add(make([]byte, 64), make([]byte, 64))

	f.Fuzz(func(t *testing.T, xb, yb []byte) {
		// Interpret the corpus bytes as int16 samples; n is whatever both cover.
		n := min(len(xb)/2, len(yb)/2)
		if n > 4096 {
			n = 4096
		}
		x := make([]int16, n)
		y := make([]int16, n)
		for i := 0; i < n; i++ {
			x[i] = int16(uint16(xb[2*i]) | uint16(xb[2*i+1])<<8)
			y[i] = int16(uint16(yb[2*i]) | uint16(yb[2*i+1])<<8)
		}
		want := celtInnerProdGeneric(x, 0, y, 0, n)
		got := celtInnerProd(x, 0, y, 0, n)
		if got != want {
			t.Fatalf("n=%d: celtInnerProd = %d, scalar reference = %d\nx=%v\ny=%v", n, got, want, x, y)
		}
		if n > 0 {
			// The shift mixes a byte of each operand, so the extreme samples do not
			// each pin one shift.
			shift := int(xb[0]^yb[len(yb)-1]) % 32
			want = celtInnerProdShiftedGeneric(x, 0, y, 0, n, shift)
			got = celtInnerProdShifted(x, 0, y, 0, n, shift)
			if got != want {
				t.Fatalf("n=%d shift=%d: celtInnerProdShifted = %d, scalar reference = %d\nx=%v\ny=%v", n, shift, got, want, x, y)
			}
		}
	})
}

func FuzzXcorrKernel(f *testing.F) {
	f.Add([]byte{}, []byte{}, int32(0))
	f.Add(make([]byte, 32), make([]byte, 38), int32(0))
	f.Add([]byte{0x00, 0x80, 0x00, 0x80, 0x00, 0x80},
		[]byte{0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80}, int32(math.MaxInt32))

	f.Fuzz(func(t *testing.T, xb, yb []byte, seed int32) {
		// y must carry three samples more than x. Clamping n at 0 can leave the
		// corpus with fewer than the 2*(n+3) bytes y wants, so both buffers are
		// filled defensively and any shortfall stays zero -- the kernels must be
		// exact for zero samples too.
		n := min(len(xb)/2, len(yb)/2-3)
		if n < 0 {
			n = 0
		}
		if n > 4096 {
			n = 4096
		}
		sampleAt := func(b []byte, i int) int16 {
			if 2*i+1 >= len(b) {
				return 0
			}
			return int16(uint16(b[2*i]) | uint16(b[2*i+1])<<8)
		}
		x := make([]int16, n)
		y := make([]int16, n+3)
		for i := 0; i < n; i++ {
			x[i] = sampleAt(xb, i)
		}
		for i := 0; i < n+3; i++ {
			y[i] = sampleAt(yb, i)
		}
		want := [4]int32{seed, seed - 1, seed + 1, -seed}
		got := want
		xcorrKernelGeneric(x, y, &want, n)
		xcorrKernel(x, y, &got, n)
		if got != want {
			t.Fatalf("n=%d seed=%d: xcorrKernel = %v, scalar reference = %v\nx=%v\ny=%v",
				n, seed, got, want, x, y)
		}
	})
}

// BenchmarkCeltInnerProd pins the inner product at two shapes that matter: N=480
// is the length remove_doubling correlates at, and N=8 is a short CELT band --
// the case where Go's un-inlined assembly call overhead could plausibly make the
// vector path a loss rather than a win.
func BenchmarkCeltInnerProd(b *testing.B) {
	for _, n := range []int{8, 480} {
		x := make([]int16, n)
		y := make([]int16, n)
		s := uint32(0x9E3779B9)
		for i := range x {
			s = s*1664525 + 1013904223
			x[i] = int16(s >> 17)
			s = s*1664525 + 1013904223
			y[i] = int16(s >> 17)
		}
		b.Run("N="+strconv.Itoa(n), func(b *testing.B) {
			b.ReportAllocs()
			var sink int32
			for b.Loop() {
				sink = celtInnerProd(x, 0, y, 0, n)
			}
			_ = sink
		})
	}
}
