package celt

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/tphakala/simd/cpu"

	"github.com/tphakala/go-opus/internal/fixedmath"
)

// This file is the fast (no-cgo) bit-exactness oracle for the FFT stages. The
// reference implementations below (kfBfly{2,3,4,5}Ref and opusFFTImplRef) are
// VERBATIM copies of the original scalar transliteration of libopus that the
// differential refc gate (internal/reftest/oracle) already proved byte-identical to
// the C reference. The production kiss_fft.go runs each stage through its in-tree
// kernel where the CPU has one (fft_kernels_<arch>.go) and through kfBfly2..5
// otherwise; TestFFTMatchesFrozenRef and FuzzFFT assert the production opusFFTImpl
// is byte-identical to this frozen scalar reference over every FFT size the codec
// uses and over adversarial and fuzzed inputs. Reference == C (refc gate) and production ==
// reference (this test) transitively proves production == C without cgo. The
// per-stage downshift has its own frozen copy, fftDownshiftRef, because production
// fftDownshift runs through simd's shifts; TestFFTDownshiftMatchesRef compares the
// two directly over every shift and length the FFT can pass and more.

// fftDownshiftRef is the frozen scalar fft_downshift (celt/kiss_fft.c:539): the C
// loops, SHR32 at a shift of 1 and PSHR32 above it.
func fftDownshiftRef(x []kissFFTCpx, N int, total *int, step int) {
	shift := fixedmath.IMIN(step, *total)
	*total -= shift
	if shift == 1 {
		for i := 0; i < N; i++ {
			x[i].r = fixedmath.SHR32(x[i].r, 1)
			x[i].i = fixedmath.SHR32(x[i].i, 1)
		}
	} else if shift > 0 {
		for i := 0; i < N; i++ {
			x[i].r = fixedmath.PSHR32(x[i].r, shift)
			x[i].i = fixedmath.PSHR32(x[i].i, shift)
		}
	}
}

func kfBfly2Ref(fout []kissFFTCpx, m, N int) {
	_ = m
	tw := int16(fixedmath.QCONST32(0.7071067812, coefShift-1))
	pos := 0
	for i := 0; i < N; i++ {
		var t kissFFTCpx
		t = fout[pos+4]
		fout[pos+4] = cSub(fout[pos+0], t)
		fout[pos+0] = cAdd(fout[pos+0], t)

		t.r = sMul(fixedmath.ADD32_ovflw(fout[pos+5].r, fout[pos+5].i), tw)
		t.i = sMul(fixedmath.SUB32_ovflw(fout[pos+5].i, fout[pos+5].r), tw)
		fout[pos+5] = cSub(fout[pos+1], t)
		fout[pos+1] = cAdd(fout[pos+1], t)

		t.r = fout[pos+6].i
		t.i = fixedmath.NEG32_ovflw(fout[pos+6].r)
		fout[pos+6] = cSub(fout[pos+2], t)
		fout[pos+2] = cAdd(fout[pos+2], t)

		t.r = sMul(fixedmath.SUB32_ovflw(fout[pos+7].i, fout[pos+7].r), tw)
		t.i = sMul(fixedmath.NEG32_ovflw(fixedmath.ADD32_ovflw(fout[pos+7].i, fout[pos+7].r)), tw)
		fout[pos+7] = cSub(fout[pos+3], t)
		fout[pos+3] = cAdd(fout[pos+3], t)
		pos += 8
	}
}

func kfBfly4Ref(fout []kissFFTCpx, fstride int, st *kissFFTState, m, N, mm int) {
	if m == 1 {
		pos := 0
		for i := 0; i < N; i++ {
			var scratch0, scratch1 kissFFTCpx
			scratch0 = cSub(fout[pos+0], fout[pos+2])
			fout[pos+0] = cAdd(fout[pos+0], fout[pos+2])
			scratch1 = cAdd(fout[pos+1], fout[pos+3])
			fout[pos+2] = cSub(fout[pos+0], scratch1)
			fout[pos+0] = cAdd(fout[pos+0], scratch1)
			scratch1 = cSub(fout[pos+1], fout[pos+3])

			fout[pos+1].r = fixedmath.ADD32_ovflw(scratch0.r, scratch1.i)
			fout[pos+1].i = fixedmath.SUB32_ovflw(scratch0.i, scratch1.r)
			fout[pos+3].r = fixedmath.SUB32_ovflw(scratch0.r, scratch1.i)
			fout[pos+3].i = fixedmath.ADD32_ovflw(scratch0.i, scratch1.r)
			pos += 4
		}
	} else {
		m2 := 2 * m
		m3 := 3 * m
		for i := 0; i < N; i++ {
			pos := i * mm
			tw1, tw2, tw3 := 0, 0, 0
			for j := 0; j < m; j++ {
				var scratch [6]kissFFTCpx
				scratch[0] = cMul(fout[pos+m], st.twiddles[tw1])
				scratch[1] = cMul(fout[pos+m2], st.twiddles[tw2])
				scratch[2] = cMul(fout[pos+m3], st.twiddles[tw3])

				scratch[5] = cSub(fout[pos], scratch[1])
				fout[pos] = cAdd(fout[pos], scratch[1])
				scratch[3] = cAdd(scratch[0], scratch[2])
				scratch[4] = cSub(scratch[0], scratch[2])
				fout[pos+m2] = cSub(fout[pos], scratch[3])
				tw1 += fstride
				tw2 += fstride * 2
				tw3 += fstride * 3
				fout[pos] = cAdd(fout[pos], scratch[3])

				fout[pos+m].r = fixedmath.ADD32_ovflw(scratch[5].r, scratch[4].i)
				fout[pos+m].i = fixedmath.SUB32_ovflw(scratch[5].i, scratch[4].r)
				fout[pos+m3].r = fixedmath.SUB32_ovflw(scratch[5].r, scratch[4].i)
				fout[pos+m3].i = fixedmath.ADD32_ovflw(scratch[5].i, scratch[4].r)
				pos++
			}
		}
	}
}

func kfBfly3Ref(fout []kissFFTCpx, fstride int, st *kissFFTState, m, N, mm int) {
	m2 := 2 * m
	epi3i := int16(-fixedmath.QCONST32(0.86602540, coefShift-1))
	for i := 0; i < N; i++ {
		pos := i * mm
		tw1, tw2 := 0, 0
		for k := 0; k < m; k++ {
			var scratch [5]kissFFTCpx
			scratch[1] = cMul(fout[pos+m], st.twiddles[tw1])
			scratch[2] = cMul(fout[pos+m2], st.twiddles[tw2])

			scratch[3] = cAdd(scratch[1], scratch[2])
			scratch[0] = cSub(scratch[1], scratch[2])
			tw1 += fstride
			tw2 += fstride * 2

			fout[pos+m].r = fixedmath.SUB32_ovflw(fout[pos].r, scratch[3].r>>1)
			fout[pos+m].i = fixedmath.SUB32_ovflw(fout[pos].i, scratch[3].i>>1)

			scratch[0] = cMulByScalar(scratch[0], epi3i)

			fout[pos] = cAdd(fout[pos], scratch[3])

			fout[pos+m2].r = fixedmath.ADD32_ovflw(fout[pos+m].r, scratch[0].i)
			fout[pos+m2].i = fixedmath.SUB32_ovflw(fout[pos+m].i, scratch[0].r)

			fout[pos+m].r = fixedmath.SUB32_ovflw(fout[pos+m].r, scratch[0].i)
			fout[pos+m].i = fixedmath.ADD32_ovflw(fout[pos+m].i, scratch[0].r)
			pos++
		}
	}
}

func kfBfly5Ref(fout []kissFFTCpx, fstride int, st *kissFFTState, m, N, mm int) {
	ya := kissTwiddleCpx{
		r: int16(fixedmath.QCONST32(0.30901699, coefShift-1)),
		i: int16(-fixedmath.QCONST32(0.95105652, coefShift-1)),
	}
	yb := kissTwiddleCpx{
		r: int16(-fixedmath.QCONST32(0.80901699, coefShift-1)),
		i: int16(-fixedmath.QCONST32(0.58778525, coefShift-1)),
	}
	tw := st.twiddles
	for i := 0; i < N; i++ {
		f0 := i * mm
		f1 := f0 + m
		f2 := f0 + 2*m
		f3 := f0 + 3*m
		f4 := f0 + 4*m
		for u := 0; u < m; u++ {
			var scratch [13]kissFFTCpx
			scratch[0] = fout[f0]

			scratch[1] = cMul(fout[f1], tw[u*fstride])
			scratch[2] = cMul(fout[f2], tw[2*u*fstride])
			scratch[3] = cMul(fout[f3], tw[3*u*fstride])
			scratch[4] = cMul(fout[f4], tw[4*u*fstride])

			scratch[7] = cAdd(scratch[1], scratch[4])
			scratch[10] = cSub(scratch[1], scratch[4])
			scratch[8] = cAdd(scratch[2], scratch[3])
			scratch[9] = cSub(scratch[2], scratch[3])

			fout[f0].r = fixedmath.ADD32_ovflw(fout[f0].r, fixedmath.ADD32_ovflw(scratch[7].r, scratch[8].r))
			fout[f0].i = fixedmath.ADD32_ovflw(fout[f0].i, fixedmath.ADD32_ovflw(scratch[7].i, scratch[8].i))

			scratch[5].r = fixedmath.ADD32_ovflw(scratch[0].r, fixedmath.ADD32_ovflw(sMul(scratch[7].r, ya.r), sMul(scratch[8].r, yb.r)))
			scratch[5].i = fixedmath.ADD32_ovflw(scratch[0].i, fixedmath.ADD32_ovflw(sMul(scratch[7].i, ya.r), sMul(scratch[8].i, yb.r)))

			scratch[6].r = fixedmath.ADD32_ovflw(sMul(scratch[10].i, ya.i), sMul(scratch[9].i, yb.i))
			scratch[6].i = fixedmath.NEG32_ovflw(fixedmath.ADD32_ovflw(sMul(scratch[10].r, ya.i), sMul(scratch[9].r, yb.i)))

			fout[f1] = cSub(scratch[5], scratch[6])
			fout[f4] = cAdd(scratch[5], scratch[6])

			scratch[11].r = fixedmath.ADD32_ovflw(scratch[0].r, fixedmath.ADD32_ovflw(sMul(scratch[7].r, yb.r), sMul(scratch[8].r, ya.r)))
			scratch[11].i = fixedmath.ADD32_ovflw(scratch[0].i, fixedmath.ADD32_ovflw(sMul(scratch[7].i, yb.r), sMul(scratch[8].i, ya.r)))
			scratch[12].r = fixedmath.SUB32_ovflw(sMul(scratch[9].i, ya.i), sMul(scratch[10].i, yb.i))
			scratch[12].i = fixedmath.SUB32_ovflw(sMul(scratch[10].r, yb.i), sMul(scratch[9].r, ya.i))

			fout[f2] = cAdd(scratch[11], scratch[12])
			fout[f3] = cSub(scratch[11], scratch[12])

			f0++
			f1++
			f2++
			f3++
			f4++
		}
	}
}

func opusFFTImplRef(st *kissFFTState, fout []kissFFTCpx, downshift int) {
	var fstride [maxFactors]int
	shift := 0
	if st.shift > 0 {
		shift = st.shift
	}

	fstride[0] = 1
	L := 0
	var m, m2 int
	for {
		p := int(st.factors[2*L])
		m = int(st.factors[2*L+1])
		fstride[L+1] = fstride[L] * p
		L++
		if m == 1 {
			break
		}
	}
	m = int(st.factors[2*L-1])
	for i := L - 1; i >= 0; i-- {
		if i != 0 {
			m2 = int(st.factors[2*i-1])
		} else {
			m2 = 1
		}
		switch st.factors[2*i] {
		case 2:
			fftDownshiftRef(fout, st.nfft, &downshift, 1)
			kfBfly2Ref(fout, m, fstride[i])
		case 4:
			fftDownshiftRef(fout, st.nfft, &downshift, 2)
			kfBfly4Ref(fout, fstride[i]<<shift, st, m, fstride[i], m2)
		case 3:
			fftDownshiftRef(fout, st.nfft, &downshift, 2)
			kfBfly3Ref(fout, fstride[i]<<shift, st, m, fstride[i], m2)
		case 5:
			fftDownshiftRef(fout, st.nfft, &downshift, 3)
			kfBfly5Ref(fout, fstride[i]<<shift, st, m, fstride[i], m2)
		}
		m = m2
	}
	fftDownshiftRef(fout, st.nfft, &downshift, downshift)
}

// adversarialCpx returns named boundary complex vectors of length nfft that
// stress the fixed-point wrap and truncation corners.
func adversarialCpx(nfft int) map[string][]kissFFTCpx {
	mk := func(f func(i int) (int32, int32)) []kissFFTCpx {
		v := make([]kissFFTCpx, nfft)
		for i := range v {
			r, im := f(i)
			v[i] = kissFFTCpx{r, im}
		}
		return v
	}
	const minI32 = -2147483648
	const maxI32 = 2147483647
	return map[string][]kissFFTCpx{
		"zeros":  mk(func(int) (int32, int32) { return 0, 0 }),
		"allMin": mk(func(int) (int32, int32) { return minI32, minI32 }),
		"allMax": mk(func(int) (int32, int32) { return maxI32, maxI32 }),
		"minMax": mk(func(int) (int32, int32) { return minI32, maxI32 }),
		"altExtms": mk(func(i int) (int32, int32) {
			if i%2 == 0 {
				return maxI32, minI32
			}
			return minI32, maxI32
		}),
		"altSign": mk(func(i int) (int32, int32) {
			if i%2 == 0 {
				return 1 << 30, -(1 << 30)
			}
			return -(1 << 30), 1 << 30
		}),
		"tailOne": mk(func(i int) (int32, int32) {
			if i == nfft-1 {
				return maxI32, minI32
			}
			return 0, 0
		}),
		"headOne": mk(func(i int) (int32, int32) {
			if i == 0 {
				return minI32, maxI32
			}
			return 0, 0
		}),
		"straddle": mk(func(i int) (int32, int32) {
			if i%3 == 0 {
				return maxI32 - 1, minI32 + 1
			}
			return 1 << 29, -(1 << 29)
		}),
	}
}

// TestFFTMatchesFrozenRef is the core oracle: production opusFFTImpl (stage kernels
// or kfBfly2..5, whichever the CPU selects) must be byte-identical to the frozen scalar reference over every FFT size, the
// full downshift budget, adversarial vectors, and random full-scale fuzz.
func TestFFTMatchesFrozenRef(t *testing.T) {
	downshifts := []int{0, 1, 2, 3, 5, 8, 13, 20, 22, 29}
	for idx := 0; idx < 4; idx++ {
		st := mode48000_960.mdct.kfft[idx]
		nfft := st.nfft

		// Adversarial boundary vectors across the downshift range.
		for name, v := range adversarialCpx(nfft) {
			for _, ds := range downshifts {
				got := make([]kissFFTCpx, nfft)
				want := make([]kissFFTCpx, nfft)
				copy(got, v)
				copy(want, v)
				opusFFTImpl(st, got, ds)
				opusFFTImplRef(st, want, ds)
				for i := range got {
					if got[i] != want[i] {
						t.Fatalf("idx %d nfft %d vec %s ds %d: out[%d] got=(%d,%d) want=(%d,%d)",
							idx, nfft, name, ds, i, got[i].r, got[i].i, want[i].r, want[i].i)
					}
				}
			}
		}

		// Random full-scale fuzz across the downshift range.
		r := rand.New(rand.NewPCG(uint64(0xF17+idx), 0x9e3779b97f4a7c15))
		for _, ds := range downshifts {
			for trial := 0; trial < 60; trial++ {
				base := make([]kissFFTCpx, nfft)
				fillCpx(base, r)
				got := make([]kissFFTCpx, nfft)
				want := make([]kissFFTCpx, nfft)
				copy(got, base)
				copy(want, base)
				opusFFTImpl(st, got, ds)
				opusFFTImplRef(st, want, ds)
				for i := range got {
					if got[i] != want[i] {
						t.Fatalf("idx %d nfft %d fuzz ds %d trial %d: out[%d] got=(%d,%d) want=(%d,%d)",
							idx, nfft, ds, trial, i, got[i].r, got[i].i, want[i].r, want[i].i)
					}
				}
			}
		}
	}
}

// TestFFTDownshiftMatchesRef compares production fftDownshift with the frozen
// fftDownshiftRef for every shift from -1 to 31 (through step and total pairs,
// total 0 and negative included), lengths -1 to 33 and the four FFT sizes, over
// boundary values, the values on each side of every shift's rounding wrap, and random
// vectors. The buffer is longer than N and the whole of it is compared, so a write past
// N fails. FuzzFFT reaches shifts 1, 2 and 3 per stage and one final shift, always at a
// length that is a multiple of 8 int32 lanes; this covers the other shifts and the
// kernels' tails. A buffer shorter than N must panic before any element changes.
func TestFFTDownshiftMatchesRef(t *testing.T) {
	type budget struct{ step, total int }
	var budgets []budget
	for s := -1; s <= 31; s++ {
		budgets = append(budgets, budget{s, s + 2}, budget{s + 2, s})
	}
	budgets = append(budgets, budget{3, 0}, budget{0, 3})

	lengths := []int{60, 120, 240, 480}
	for n := -1; n <= 33; n++ {
		lengths = append(lengths, n)
	}

	const tail = 3
	r := rand.New(rand.NewPCG(0xd05, 0x9e3779b97f4a7c15))
	vectors := func(n, shift int) map[string][]int32 {
		special := []int32{0, 1, -1, math.MinInt32, math.MaxInt32, 1 << 30, -(1 << 30), -(1 << 30) - 1}
		if shift >= 2 && shift <= 30 {
			bias := int32(1) << (shift - 1)
			special = append(special, math.MaxInt32-bias, math.MaxInt32-bias+1, -bias, -bias-1)
		}
		m := map[string][]int32{}
		cyc := make([]int32, 2*n)
		alt := make([]int32, 2*n)
		rnd := make([]int32, 2*n)
		for i := range cyc {
			cyc[i] = special[i%len(special)]
			alt[i] = math.MaxInt32
			if i%2 == 1 {
				alt[i] = math.MinInt32
			}
			rnd[i] = int32(r.Uint32())
		}
		m["special"], m["alternating"], m["random"] = cyc, alt, rnd
		return m
	}

	for _, b := range budgets {
		shift := min(b.step, b.total)
		for _, n := range lengths {
			for name, v := range vectors(max(n, 0), shift) {
				base := make([]kissFFTCpx, max(n, 0)+tail)
				bv := cpxAsInt32(base)
				copy(bv, v)
				for i := len(v); i < len(bv); i++ {
					bv[i] = 0x5a5a5a5a
				}
				got, want := slices.Clone(base), slices.Clone(base)
				gotTotal, wantTotal := b.total, b.total
				fftDownshift(got, n, &gotTotal, b.step)
				fftDownshiftRef(want, n, &wantTotal, b.step)
				if gotTotal != wantTotal {
					t.Fatalf("step %d total %d n %d: total got %d, want %d", b.step, b.total, n, gotTotal, wantTotal)
				}
				for i := range got {
					if got[i] != want[i] {
						t.Fatalf("step %d total %d n %d %s: x[%d] got=(%d,%d) want=(%d,%d)",
							b.step, b.total, n, name, i, got[i].r, got[i].i, want[i].r, want[i].i)
					}
				}
			}
		}
	}

	for _, shift := range []int{1, 3} {
		const n = 9
		buf := make([]kissFFTCpx, n)
		for i := range buf {
			buf[i] = kissFFTCpx{int32(1000 + i), int32(-1000 - i)}
		}
		orig := slices.Clone(buf)
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("shift %d: fftDownshift(len %d cap %d, N %d) did not panic", shift, n-1, n, n)
				}
			}()
			total := shift
			fftDownshift(buf[:n-1], n, &total, shift)
		}()
		if !slices.Equal(buf, orig) {
			t.Errorf("shift %d: fftDownshift wrote the buffer before panicking on a short slice", shift)
		}
	}
}

// FuzzFFT drives production opusFFTImpl against the frozen opusFFTImplRef. The first
// byte picks the FFT size, the second the downshift budget, and the rest, read as
// little-endian int32 and repeated as needed, fills the buffer. It catches a
// data-dependent wrap or truncation error in a stage kernel that the fixed adversarial
// and random sets of TestFFTMatchesFrozenRef miss.
func FuzzFFT(f *testing.F) {
	f.Add(uint8(0), uint8(0), []byte{0xff, 0xff, 0xff, 0x7f, 0x00, 0x00, 0x00, 0x80})
	f.Add(uint8(1), uint8(6), []byte{0x01, 0x00, 0x00, 0x80})
	f.Add(uint8(2), uint8(13), []byte{0x00, 0x00, 0x00, 0x40, 0xff, 0xff, 0xff, 0xbf, 0x12, 0x34})
	f.Add(uint8(3), uint8(29), []byte{0x55, 0xaa, 0x55, 0xaa})
	f.Fuzz(func(t *testing.T, size, downshift uint8, data []byte) {
		st := mode48000_960.mdct.kfft[int(size)%4]
		ds := int(downshift) % 32
		got := make([]kissFFTCpx, st.nfft)
		if n := len(data) / 4; n > 0 {
			v := cpxAsInt32(got)
			for i := range v {
				j := 4 * (i % n)
				v[i] = int32(binary.LittleEndian.Uint32(data[j:]))
			}
		}
		want := slices.Clone(got)
		opusFFTImpl(st, got, ds)
		opusFFTImplRef(st, want, ds)
		for i := range got {
			if got[i] != want[i] {
				t.Fatalf("nfft %d ds %d: out[%d] got=(%d,%d) want=(%d,%d)",
					st.nfft, ds, i, got[i].r, got[i].i, want[i].r, want[i].i)
			}
		}
	})
}

// TestFFTStageOffTableShapes sends stages that no static mode has through fftStage: the
// kernels must run exactly where their gate says (on ARMv6 for any m, on AVX2 and NEON
// for the fixed-twiddle radix-4 m = 1 stage and for m a multiple of 4), and where one
// runs it must match kfBfly3/4/5 on the same input. The production tests only reach m
// that are multiples of 4, so without this a lost m&3 gate, or an ARMv6 kernel wrong at
// another m, would go unseen.
func TestFFTStageOffTableShapes(t *testing.T) {
	st := mode48000_960.mdct.kfft[0]
	const fstride = 4 // a twiddle stride inside st.twiddles for every shape below
	r := rand.New(rand.NewPCG(0x0ff, 0x9e3779b97f4a7c15))
	for _, s := range []struct{ radix, m int }{
		{3, 1}, {3, 3}, {3, 5}, {3, 6}, {3, 12}, {4, 1}, {4, 3}, {4, 6}, {4, 12},
		{5, 1}, {5, 3}, {5, 4}, {5, 6}, {5, 8},
	} {
		const blocks = 2
		mm := s.radix * s.m
		var tw []int16
		if fftTakesTable(s.radix, s.m) {
			for k := 1; k < s.radix; k++ {
				for j := 0; j < s.m; j++ {
					c := st.twiddles[j*k*fstride]
					tw = append(tw, c.r, c.i)
				}
			}
		}
		got := make([]kissFFTCpx, blocks*mm)
		fillCpx(got, r)
		want := slices.Clone(got)
		ran := fftStage(s.radix, s.m, cpxAsInt32(got), tw)
		wantRan := hasFFTKernels && (cpu.ARM.ARMv6 || (s.radix == 4 && s.m == 1) || s.m%4 == 0)
		if ran != wantRan {
			t.Errorf("radix %d m %d: kernel ran %v, want %v (cpu.Info() = %q)", s.radix, s.m, ran, wantRan, cpu.Info())
			continue
		}
		if !ran {
			continue
		}
		switch s.radix {
		case 3:
			kfBfly3(want, fstride, st, s.m, blocks, mm)
		case 4:
			kfBfly4(want, fstride, st, s.m, blocks, mm)
		case 5:
			kfBfly5(want, fstride, st, s.m, blocks, mm)
		}
		for i := range got {
			if got[i] != want[i] {
				t.Fatalf("radix %d m %d: out[%d] got=(%d,%d) want=(%d,%d)", s.radix, s.m, i, got[i].r, got[i].i, want[i].r, want[i].i)
			}
		}
	}
}

// TestFFTStageShortSlicePanics checks that fftStage and opusFFTImpl compare lengths
// before a kernel runs: a slice one element short of the shape, with spare capacity
// behind it, must panic on every target. A check that only resliced would pass it, because a reslice
// checks capacity, and the kernels would then touch memory past the slice.
func TestFFTStageShortSlicePanics(t *testing.T) {
	tw := make([]int16, 2*(3-1)*4+2)
	x := make([]int32, 2*3*4+2)
	cases := []struct {
		name  string
		radix int
		m     int
		x     []int32
		tw    []int16
	}{
		{"x short", 3, 4, x[:2*3*4-1], tw[:2*(3-1)*4]},
		{"x empty", 3, 4, x[:0], tw[:2*(3-1)*4]},
		{"x partial block", 3, 4, x[:2*3*4+2], tw[:2*(3-1)*4]},
		{"tw short", 3, 4, x[:2*3*4], tw[:2*(3-1)*4-1]},
		{"tw long", 3, 4, x[:2*3*4], tw[:2*(3-1)*4+2]},
		{"4x1 empty", 4, 1, x[:0], nil},
		{"4x1 partial block", 4, 1, x[:7], nil},
		{"2x4 partial block", 2, 4, x[:15], nil},
		{"m negative", 2, -4, x[:16], nil},
		{"radix 3 m one, no table", 3, 1, x[:6], nil},
		{"radix 5 m one, no table", 5, 1, x[:10], nil},
	}
	for _, c := range cases {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%s: fftStage(%d, %d, len %d cap %d, len %d) did not panic (kernels %v)",
						c.name, c.radix, c.m, len(c.x), cap(c.x), len(c.tw), hasFFTKernels)
				}
			}()
			fftStage(c.radix, c.m, c.x, c.tw)
		}()
	}

	// opusFFTImpl slices its buffer to nfft before the stages, a reslice that checks
	// capacity only, so it compares the length first. Downshift 0 runs no fftDownshift
	// loop, and the kernels and kfBfly2..5 (whose full slice expressions also check
	// capacity) would both run past the slice, so on every target only that comparison
	// can panic.
	st := mode48000_960.mdct.kfft[3]
	buf := make([]kissFFTCpx, st.nfft)
	func() {
		defer func() {
			if recover() == nil {
				t.Errorf("opusFFTImpl(nfft %d, len %d cap %d) did not panic (kernels %v)",
					st.nfft, st.nfft-1, cap(buf), hasFFTKernels)
			}
		}()
		opusFFTImpl(st, buf[:st.nfft-1], 0)
	}()
}
