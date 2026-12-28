package celt

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/tphakala/simd/cpu"

	"github.com/tphakala/go-opus/internal/fixedmath"
)

// This file is the fast (no-cgo) bit-exactness oracle for the MDCT rotations. The four
// rotation references below are VERBATIM copies of the C-shaped loops of cltMDCTForward
// and cltMDCTBackward (mdct.go), the scalar transliteration of libopus celt/mdct.c that
// the refc gate (internal/reftest/oracle) proves byte-identical to the C reference.
// forwardMDCTRef and inverseMDCTRef compose them with the frozen opusFFTImplRef
// (fft_oracle_test.go) into whole transforms. Production runs each rotation through its
// in-tree kernel where the CPU has one (mdct_kernels_<arch>.go) and through those loops
// otherwise; the tests here assert production == reference over every shape the codec
// uses, so reference == C (refc gate) carries over to production without cgo. The fold
// of the forward transform is a kernel too, on ARMv6 (mdctFoldARMv6), NEON and AVX2
// (mdctFoldKernel), which the same tests cover.
//
// Each rotation reference takes the shift's sub-table of the mode's trig table, trig[k]
// for k < 2*N4 (cosine half, then sine half), as mdct.go indexes it from trigOff.

// mdctPreRotateRef is the forward pre-rotation loop of cltMDCTForward. It returns the
// loop's maxval, which starts at 1.
func mdctPreRotateRef(f2 []kissFFTCpx, f []int32, trig, bitrev []int16, scale int16) int32 {
	N4 := len(bitrev)
	yp := 0
	maxval := int32(1)
	for i := 0; i < N4; i++ {
		t0 := trig[i]
		t1 := trig[N4+i]
		re := f[yp]
		yp++
		im := f[yp]
		yp++
		yr := sMul(re, t0) - sMul(im, t1)
		yi := sMul(im, t0) + sMul(re, t1)
		var yc kissFFTCpx
		yc.r = sMul2(yr, scale)
		yc.i = sMul2(yi, scale)
		maxval = fixedmath.MAX32(maxval, fixedmath.MAX32(fixedmath.ABS32(yc.r), fixedmath.ABS32(yc.i)))
		f2[bitrev[i]] = yc
	}
	return maxval
}

// mdctPostRotateRef is the forward post-rotation loop of cltMDCTForward.
func mdctPostRotateRef(out []int32, f2 []kissFFTCpx, trig []int16, stride, headroom int) {
	N4 := len(trig) / 2
	N2 := 2 * N4
	fp := 0
	yp1 := 0
	yp2 := stride * (N2 - 1)
	for i := 0; i < N4; i++ {
		t0 := trig[i]
		t1 := trig[N4+i]
		yr := fixedmath.PSHR32(sMul(f2[fp].i, t1)-sMul(f2[fp].r, t0), headroom)
		yi := fixedmath.PSHR32(sMul(f2[fp].r, t1)+sMul(f2[fp].i, t0), headroom)
		out[yp1] = yr
		out[yp2] = yi
		fp++
		yp1 += 2 * stride
		yp2 -= 2 * stride
	}
}

// imdctPreRotateRef is the pre-rotation loop of cltMDCTBackward.
func imdctPreRotateRef(f2 []kissFFTCpx, in []int32, trig, bitrev []int16, stride, preShift int) {
	N4 := len(bitrev)
	N2 := 2 * N4
	xp1 := 0
	xp2 := stride * (N2 - 1)
	for i := 0; i < N4; i++ {
		rev := int(bitrev[i])
		x1 := fixedmath.SHL32_ovflw(in[xp1], preShift)
		x2 := fixedmath.SHL32_ovflw(in[xp2], preShift)
		yr := fixedmath.ADD32_ovflw(sMul(x2, trig[i]), sMul(x1, trig[N4+i]))
		yi := fixedmath.SUB32_ovflw(sMul(x1, trig[i]), sMul(x2, trig[N4+i]))
		f2[rev].i = yr
		f2[rev].r = yi
		xp1 += 2 * stride
		xp2 -= 2 * stride
	}
}

// imdctPostRotateRef is the post-rotation loop of cltMDCTBackward, with out starting at
// the loop's o = overlap/2.
func imdctPostRotateRef(out []int32, f2 []kissFFTCpx, trig []int16, postShift int) {
	N4 := len(trig) / 2
	N2 := 2 * N4
	for i := 0; i < (N4+1)>>1; i++ {
		k0 := i
		k1 := N4 - i - 1
		re := f2[k0].i
		im := f2[k0].r
		t0 := trig[i]
		t1 := trig[N4+i]
		yr0 := fixedmath.PSHR32_ovflw(fixedmath.ADD32_ovflw(sMul(re, t0), sMul(im, t1)), postShift)
		yi0 := fixedmath.PSHR32_ovflw(fixedmath.SUB32_ovflw(sMul(re, t1), sMul(im, t0)), postShift)

		re = f2[k1].i
		im = f2[k1].r
		out[2*k0] = yr0
		out[N2-1-2*k0] = yi0

		t0 = trig[N4-i-1]
		t1 = trig[N2-i-1]
		yr1 := fixedmath.PSHR32_ovflw(fixedmath.ADD32_ovflw(sMul(re, t0), sMul(im, t1)), postShift)
		yi1 := fixedmath.PSHR32_ovflw(fixedmath.SUB32_ovflw(sMul(re, t1), sMul(im, t0)), postShift)
		out[N2-2-2*k0] = yr1
		out[2*k0+1] = yi1
	}
}

// mdctSubTable returns the shift's sub-table of the mode's trig table, walking N and
// trigOff as cltMDCTForward and cltMDCTBackward do.
func mdctSubTable(l *mdctLookup, shift int) []int16 {
	N, trigOff := l.n, 0
	for i := 0; i < shift; i++ {
		N >>= 1
		trigOff += N
	}
	return l.trig[trigOff : trigOff+N>>1]
}

// forwardMDCTRef mirrors cltMDCTForward with the rotation references and opusFFTImplRef.
func forwardMDCTRef(m *celtMode, in, out []int32, shift, stride int) {
	l := &m.mdct
	window := m.window
	overlap := m.overlap
	st := l.kfft[shift]
	scaleShift := st.scaleShift - 1
	scale := st.scale
	trig := mdctSubTable(l, shift)
	N2 := len(trig)
	N4 := N2 >> 1

	f := make([]int32, N2)
	f2 := make([]kissFFTCpx, N4)
	{
		xp1 := overlap >> 1
		xp2 := N2 - 1 + (overlap >> 1)
		yp := 0
		wp1 := overlap >> 1
		wp2 := (overlap >> 1) - 1
		i := 0
		for ; i < (overlap+3)>>2; i++ {
			f[yp] = sMul(in[xp1+N2], window[wp2]) + sMul(in[xp2], window[wp1])
			yp++
			f[yp] = sMul(in[xp1], window[wp1]) - sMul(in[xp2-N2], window[wp2])
			yp++
			xp1 += 2
			xp2 -= 2
			wp1 += 2
			wp2 -= 2
		}
		wp1 = 0
		wp2 = overlap - 1
		for ; i < N4-((overlap+3)>>2); i++ {
			f[yp] = in[xp2]
			yp++
			f[yp] = in[xp1]
			yp++
			xp1 += 2
			xp2 -= 2
		}
		for ; i < N4; i++ {
			f[yp] = -sMul(in[xp1-N2], window[wp1]) + sMul(in[xp2], window[wp2])
			yp++
			f[yp] = sMul(in[xp1], window[wp2]) + sMul(in[xp2+N2], window[wp1])
			yp++
			xp1 += 2
			xp2 -= 2
			wp1 += 2
			wp2 -= 2
		}
	}
	maxval := mdctPreRotateRef(f2, f, trig, st.bitrev, scale)
	headroom := fixedmath.IMAX(0, fixedmath.IMIN(scaleShift, 28-fixedmath.Celt_ilog2(maxval)))
	opusFFTImplRef(st, f2, scaleShift-headroom)
	mdctPostRotateRef(out, f2, trig, stride, headroom)
}

// inverseMDCTRef mirrors cltMDCTBackward with the rotation references and
// opusFFTImplRef, writing the overlap-add output into out.
func inverseMDCTRef(m *celtMode, in, out []int32, shift, stride int) {
	l := &m.mdct
	window := m.window
	overlap := m.overlap
	trig := mdctSubTable(l, shift)
	N2 := len(trig)
	N4 := N2 >> 1

	var preShift, postShift, fftShift int
	{
		sumval := int32(N2)
		maxval := int32(0)
		for i := 0; i < N2; i++ {
			maxval = fixedmath.MAX32(maxval, fixedmath.ABS32(in[i*stride]))
			sumval = fixedmath.ADD32_ovflw(sumval, fixedmath.ABS32(fixedmath.SHR32(in[i*stride], 11)))
		}
		preShift = fixedmath.IMAX(0, 29-fixedmath.Celt_zlog2(1+maxval))
		postShift = fixedmath.IMAX(0, 19-fixedmath.Celt_ilog2(fixedmath.ABS32(sumval)))
		postShift = fixedmath.IMIN(postShift, preShift)
		fftShift = preShift - postShift
	}

	f2 := make([]kissFFTCpx, N4)
	imdctPreRotateRef(f2, in, trig, l.kfft[shift].bitrev, stride, preShift)
	opusFFTImplRef(l.kfft[shift], f2, fftShift)
	imdctPostRotateRef(out[overlap>>1:], f2, trig, postShift)

	{
		xp1 := overlap - 1
		yp1 := 0
		wp1 := 0
		wp2 := overlap - 1
		for i := 0; i < overlap/2; i++ {
			x1 := out[xp1]
			x2 := out[yp1]
			out[yp1] = fixedmath.SUB32_ovflw(sMul(x2, window[wp2]), sMul(x1, window[wp1]))
			out[xp1] = fixedmath.ADD32_ovflw(sMul(x2, window[wp1]), sMul(x1, window[wp2]))
			yp1++
			xp1--
			wp1++
			wp2--
		}
	}
}

// mdctShapes are the (shift, B) pairs the codec runs the MDCT with: a long block at each
// shift, and transient short blocks (shift 3) at B = 2, 4 and 8, where B is also the
// stride (celt_encoder.go computeMdcts, celt_decoder.go celtSynthesis).
var mdctShapes = []struct{ shift, B int }{
	{0, 1}, {1, 1}, {2, 1}, {3, 1}, {3, 2}, {3, 4}, {3, 8},
}

// mdctSentinel fills the slots no transform call may write.
const mdctSentinel = int32(0x5EED5EED)

// mdctInput is one named data set of mdctInputs.
type mdctInput struct {
	name string
	data []int32
}

// mdctInputs returns the data sets of TestMDCTMatchesFrozenRef for a buffer of n values,
// in a fixed order, so every draw from r happens in the same order on every run.
func mdctInputs(n int, r *rand.Rand) []mdctInput {
	fill := func(f func(i int) int32) []int32 {
		x := make([]int32, n)
		for i := range x {
			x[i] = f(i)
		}
		return x
	}
	sets := []mdctInput{
		{"zeros", make([]int32, n)},
		{"impulse", fill(func(i int) int32 {
			if i == n/3 {
				return 1 << 28
			}
			return 0
		})},
		{"maxint", fill(func(int) int32 { return math.MaxInt32 })},
		{"minint", fill(func(int) int32 { return math.MinInt32 })},
		{"alternating", fill(func(i int) int32 {
			if i&1 == 0 {
				return math.MaxInt32
			}
			return math.MinInt32
		})},
		// The scan before the inverse skips MinInt32, so the peak is that of the other values.
		{"one minint among negatives", fill(func(i int) int32 {
			if i == n/3 {
				return math.MinInt32
			}
			return -int32(i)
		})},
		{"full", fill(func(int) int32 { return int32(r.Uint32()) })},
	}
	for _, bits := range []int{4, 12, 20, 28} {
		for trial := 0; trial < 3; trial++ {
			lim := int64(1) << bits
			sets = append(sets, mdctInput{fmt.Sprintf("random 2^%d #%d", bits, trial), fill(func(int) int32 { return int32(r.Int64N(2*lim+1) - lim) })})
		}
	}
	return sets
}

// TestMDCTMatchesFrozenRef runs the forward and inverse MDCT through the codec's
// sub-block layout at every shape the codec uses and compares production with the
// frozen references after every sub-block call. The forward transform writes out[b:]
// of one interleaved buffer, so sub-blocks before the last get slices longer than their
// span and the last one the exact span; the inverse writes out[N2*b:] of one overlap-add
// buffer that holds random TDAC input and sentinels past its end. Comparing after each
// call catches a stray write that a later sub-block would overwrite. One scratch serves
// every call, so under -tags poison an f2 entry left unwritten shows up as well.
func TestMDCTMatchesFrozenRef(t *testing.T) {
	m := &mode48000_960
	overlap := m.overlap
	r := rand.New(rand.NewPCG(0x3d7c, 0x9e3779b97f4a7c15))
	var sc scratch
	for _, s := range mdctShapes {
		N2 := m.mdct.n >> s.shift >> 1
		B := s.B

		for _, set := range mdctInputs(B*N2+overlap, r) {
			name, in := set.name, set.data
			got := slices.Repeat([]int32{mdctSentinel}, N2*B)
			want := slices.Clone(got)
			for b := 0; b < B; b++ {
				cltMDCTForward(&m.mdct, in[b*N2:], got[b:], m.window, overlap, s.shift, B, &sc)
				forwardMDCTRef(m, in[b*N2:], want[b:], s.shift, B)
				if i := firstDiff(got, want); i >= 0 {
					t.Fatalf("forward shift %d B %d %s: after sub-block %d out[%d] got=%d want=%d",
						s.shift, B, name, b, i, got[i], want[i])
				}
			}
		}

		const pad = 16
		for _, set := range mdctInputs(B*N2, r) {
			name, in := set.name, set.data
			got := make([]int32, N2*B+overlap/2+pad)
			for i := range got {
				got[i] = int32(r.Uint32())
			}
			for i := len(got) - pad; i < len(got); i++ {
				got[i] = mdctSentinel
			}
			want := slices.Clone(got)
			for b := 0; b < B; b++ {
				cltMDCTBackward(&m.mdct, in[b:], got[N2*b:], m.window, overlap, s.shift, B, &sc)
				inverseMDCTRef(m, in[b:], want[N2*b:], s.shift, B)
				if i := firstDiff(got, want); i >= 0 {
					t.Fatalf("inverse shift %d B %d %s: after sub-block %d out[%d] got=%d want=%d",
						s.shift, B, name, b, i, got[i], want[i])
				}
			}
		}
	}
}

// TestMDCTFoldOverlaps runs the forward MDCT at overlaps other than the one of the mode,
// which the kernels of the fold take too: with and without a middle part, and with ends of
// whole and of split groups. The window is random and, as the kernels require, not negative.
func TestMDCTFoldOverlaps(t *testing.T) {
	m := mode48000_960
	if slices.Min(m.window) < 0 {
		t.Error("the window of the mode has a negative value")
	}
	r := rand.New(rand.NewPCG(0x3d7d, 0x9e3779b97f4a7c15))
	var sc scratch
	for shift := range 4 {
		N2 := m.mdct.n >> shift >> 1
		for m.overlap = 0; m.overlap <= N2; m.overlap += 4 {
			m.window = make([]int16, m.overlap)
			for i := range m.window {
				m.window[i] = int16(r.IntN(math.MaxInt16 + 1))
			}
			in := make([]int32, N2+m.overlap)
			for i := range in {
				in[i] = int32(r.Uint32())
			}
			got, want := make([]int32, N2), make([]int32, N2)
			cltMDCTForward(&m.mdct, in, got, m.window, m.overlap, shift, 1, &sc)
			forwardMDCTRef(&m, in, want, shift, 1)
			if i := firstDiff(got, want); i >= 0 {
				t.Fatalf("shift %d overlap %d: out[%d] got=%d want=%d", shift, m.overlap, i, got[i], want[i])
			}
		}
	}
}

// firstDiff returns the first index where a and b differ, or -1.
func firstDiff(a, b []int32) int {
	for i := range a {
		if a[i] != b[i] {
			return i
		}
	}
	return -1
}

// FuzzMDCT drives one sub-block call of the production forward or inverse MDCT against
// the frozen reference. The first byte picks the direction, the second one of the codec's
// shapes, the third the sub-block, and the rest, read as little-endian int32 and repeated
// as needed, fills the input and the overlap-add buffer. It catches a data-dependent wrap
// or rounding error in a rotation kernel that the fixed sets of TestMDCTMatchesFrozenRef
// miss.
func FuzzMDCT(f *testing.F) {
	extreme := []byte{0xff, 0xff, 0xff, 0x7f, 0x00, 0x00, 0x00, 0x80}
	f.Add(uint8(0), uint8(0), uint8(0), []byte{0x12, 0x34, 0x56, 0x07, 0x89, 0xab, 0xcd, 0xef})
	f.Add(uint8(0), uint8(6), uint8(7), extreme)
	f.Add(uint8(1), uint8(0), uint8(0), []byte{0x00, 0x00, 0x00, 0x40, 0xff, 0xff, 0xff, 0xbf, 0x12, 0x34})
	f.Add(uint8(1), uint8(6), uint8(3), extreme)
	f.Fuzz(func(t *testing.T, dir, shape, sub uint8, data []byte) {
		m := &mode48000_960
		overlap := m.overlap
		s := mdctShapes[int(shape)%len(mdctShapes)]
		B := s.B
		b := int(sub) % B
		N2 := m.mdct.n >> s.shift >> 1
		n := len(data) / 4
		next := 0
		fill := func(x []int32) {
			if n == 0 {
				return
			}
			for i := range x {
				j := 4 * (next % n)
				x[i] = int32(binary.LittleEndian.Uint32(data[j:]))
				next++
			}
		}
		var sc scratch
		if dir&1 == 0 {
			in := make([]int32, B*N2+overlap)
			fill(in)
			got := make([]int32, N2*B)
			want := make([]int32, N2*B)
			cltMDCTForward(&m.mdct, in[b*N2:], got[b:], m.window, overlap, s.shift, B, &sc)
			forwardMDCTRef(m, in[b*N2:], want[b:], s.shift, B)
			if i := firstDiff(got, want); i >= 0 {
				t.Fatalf("forward shift %d B %d b %d: out[%d] got=%d want=%d", s.shift, B, b, i, got[i], want[i])
			}
			return
		}
		in := make([]int32, B*N2)
		fill(in)
		got := make([]int32, N2*B+overlap/2)
		fill(got)
		want := slices.Clone(got)
		cltMDCTBackward(&m.mdct, in[b:], got[N2*b:], m.window, overlap, s.shift, B, &sc)
		inverseMDCTRef(m, in[b:], want[N2*b:], s.shift, B)
		if i := firstDiff(got, want); i >= 0 {
			t.Fatalf("inverse shift %d B %d b %d: out[%d] got=%d want=%d", s.shift, B, b, i, got[i], want[i])
		}
	})
}

// rotationShape is one set of rotation arguments for TestMDCTRotationKernels: a split
// sub-table as mdct.go indexes it, its interleaved twiddles as the kernels take them, and
// a permutation of N4.
type rotationShape struct {
	name   string
	trig   []int16
	tw     []int16
	bitrev []int16
	static bool // a shape of the static mode, which the strided rotations also take at stride 3
}

// rotationShapes returns the four static shapes (the real rotTw tables) and off-table
// N4 = 2, 4 and 6 with random twiddles in [-32767, 32767] and a random permutation. N4 = 4
// sends the AVX2 and NEON post-rotations straight to their four-column middle block with
// no loop pass; the static shapes cover the loop alone (N4 = 480, 240, 120) and the loop
// plus the middle block (N4 = 60). N4 = 2 and 6 have no kernel on AVX2 and NEON.
func rotationShapes(r *rand.Rand) []rotationShape {
	l := &mode48000_960.mdct
	var shapes []rotationShape
	for shift := 0; shift < 4; shift++ {
		shapes = append(shapes, rotationShape{
			name:   fmt.Sprintf("shift %d", shift),
			trig:   mdctSubTable(l, shift),
			tw:     l.rotTw[shift],
			bitrev: l.kfft[shift].bitrev,
			static: true,
		})
	}
	for _, n4 := range []int{2, 4, 6} {
		trig := make([]int16, 2*n4)
		for i := range trig {
			trig[i] = int16(r.IntN(2*32767+1) - 32767)
		}
		tw := make([]int16, 2*n4)
		for k := 0; k < n4; k++ {
			tw[2*k], tw[2*k+1] = trig[k], trig[n4+k]
		}
		bitrev := make([]int16, n4)
		for i, v := range r.Perm(n4) {
			bitrev[i] = int16(v)
		}
		shapes = append(shapes, rotationShape{name: fmt.Sprintf("off-table N4 %d", n4), trig: trig, tw: tw, bitrev: bitrev})
	}
	return shapes
}

// TestMDCTRotationKernels calls each rotation wrapper directly against its reference on
// the data sets of mdctInputs, which include data the transforms rarely produce (FFT outputs near full scale, MinInt32 before a
// shift), at shifts 0, 13 and 31 and at stride 3 on the static shapes for the two strided
// rotations. A kernel must run exactly where its gate says (on ARMv6 for every shape, on
// AVX2 and NEON for N4 a multiple of 4 and, for the strided rotations, stride 1), and
// where one runs its output must match the reference, sentinels between strided slots
// and past the span included.
func TestMDCTRotationKernels(t *testing.T) {
	r := rand.New(rand.NewPCG(0x707, 0x9e3779b97f4a7c15))
	wantRan := func(n4, stride int, strided bool) bool {
		return hasMDCTKernels && (cpu.ARM.ARMv6 || (n4%4 == 0 && (stride == 1 || !strided)))
	}
	check := func(t *testing.T, what string, ran, want bool, got, ref []int32) {
		t.Helper()
		if ran != want {
			t.Fatalf("%s: kernel ran %v, want %v (cpu.Info() = %q)", what, ran, want, cpu.Info())
		}
		if !ran {
			return
		}
		if i := firstDiff(got, ref); i >= 0 {
			t.Fatalf("%s: dst[%d] got=%d want=%d", what, i, got[i], ref[i])
		}
	}
	const pad = 3
	for _, sh := range rotationShapes(r) {
		n4 := len(sh.bitrev)
		n2 := 2 * n4
		strides := []int{1}
		if sh.static {
			strides = append(strides, 3)
		}
		for _, set := range mdctInputs(n2*3+pad, r) {
			name, data := set.name, set.data
			// Forward pre-rotation: f is 2*N4 values, f2 gets every entry.
			for _, scale := range []int16{17476, -32768} {
				got := slices.Repeat([]kissFFTCpx{{mdctSentinel, mdctSentinel}}, n4+pad)
				want := slices.Clone(got)
				peak, ran := mdctPreRotate(got, data[:n2], sh.tw, sh.bitrev, scale)
				refMax := mdctPreRotateRef(want, data[:n2], sh.trig, sh.bitrev, scale)
				what := sh.name + " " + name + " forward pre"
				check(t, what, ran, wantRan(n4, 1, false), cpxAsInt32(got), cpxAsInt32(want))
				if ran && max(1, peak) != refMax {
					t.Fatalf("%s scale %d: max(1, peak) = %d, want %d", what, scale, max(1, peak), refMax)
				}
			}
			f2 := make([]kissFFTCpx, n4)
			copy(cpxAsInt32(f2), data)
			for _, shift := range []int{0, 13, 31} {
				// Inverse post-rotation: out is exactly 2*N4 values in production.
				got := slices.Repeat([]int32{mdctSentinel}, n2+pad)
				want := slices.Clone(got)
				ran := imdctPostRotate(got, f2, sh.tw, shift)
				imdctPostRotateRef(want, f2, sh.trig, shift)
				check(t, sh.name+" "+name+" inverse post shift "+fmt.Sprint(shift), ran, wantRan(n4, 1, false), got, want)

				for _, stride := range strides {
					span := (n2-1)*stride + 1
					// Forward post-rotation into a strided out, longer than the span.
					got := slices.Repeat([]int32{mdctSentinel}, span+pad)
					want := slices.Clone(got)
					ran := mdctPostRotate(got, f2, sh.tw, stride, shift)
					mdctPostRotateRef(want, f2, sh.trig, stride, shift)
					what := fmt.Sprintf("%s %s forward post shift %d stride %d", sh.name, name, shift, stride)
					check(t, what, ran, wantRan(n4, stride, true), got, want)

					// Inverse pre-rotation from a strided in, longer than the span.
					in := data[:span+pad]
					g2 := slices.Repeat([]kissFFTCpx{{mdctSentinel, mdctSentinel}}, n4+pad)
					w2 := slices.Clone(g2)
					ran = imdctPreRotate(g2, in, sh.tw, sh.bitrev, stride, shift)
					imdctPreRotateRef(w2, in, sh.trig, sh.bitrev, stride, shift)
					what = fmt.Sprintf("%s %s inverse pre shift %d stride %d", sh.name, name, shift, stride)
					check(t, what, ran, wantRan(n4, stride, true), cpxAsInt32(g2), cpxAsInt32(w2))
				}
			}
		}
	}
}
