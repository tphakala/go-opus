package celt

import (
	"math/rand/v2"
	"testing"
)

// fillCpx populates a kissFFTCpx slice with pseudo-random full-scale values.
func fillCpx(dst []kissFFTCpx, r *rand.Rand) {
	for i := range dst {
		dst[i] = kissFFTCpx{int32(r.Uint32()), int32(r.Uint32())}
	}
}

// benchFFTImpl runs opus_fft_impl in place; the working buffer is reset from a
// golden copy each iteration (the transform is destructive). The reset copy is
// small relative to the transform and is identical before/after any change, so
// it does not bias the comparison.
func benchFFTImpl(b *testing.B, idx, downshift int) {
	b.Helper()
	st := mode48000_960.mdct.kfft[idx]
	r := rand.New(rand.NewPCG(0x1234+uint64(idx), 0x9e3779b97f4a7c15))
	golden := make([]kissFFTCpx, st.nfft)
	fillCpx(golden, r)
	buf := make([]kissFFTCpx, st.nfft)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		copy(buf, golden)
		opusFFTImpl(st, buf, downshift)
	}
}

func BenchmarkFFTImpl480(b *testing.B) { benchFFTImpl(b, 0, 6) }
func BenchmarkFFTImpl240(b *testing.B) { benchFFTImpl(b, 1, 6) }
func BenchmarkFFTImpl120(b *testing.B) { benchFFTImpl(b, 2, 6) }
func BenchmarkFFTImpl60(b *testing.B)  { benchFFTImpl(b, 3, 6) }

// benchFFTImplRef is the scalar-reference counterpart of benchFFTImpl, used to
// benchstat the production path against the frozen scalar path in the same
// binary under identical conditions.
func benchFFTImplRef(b *testing.B, idx, downshift int) {
	b.Helper()
	st := mode48000_960.mdct.kfft[idx]
	r := rand.New(rand.NewPCG(0x1234+uint64(idx), 0x9e3779b97f4a7c15))
	golden := make([]kissFFTCpx, st.nfft)
	fillCpx(golden, r)
	buf := make([]kissFFTCpx, st.nfft)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		copy(buf, golden)
		opusFFTImplRef(st, buf, downshift)
	}
}

func BenchmarkFFTImplRef480(b *testing.B) { benchFFTImplRef(b, 0, 6) }
func BenchmarkFFTImplRef240(b *testing.B) { benchFFTImplRef(b, 1, 6) }
func BenchmarkFFTImplRef120(b *testing.B) { benchFFTImplRef(b, 2, 6) }
func BenchmarkFFTImplRef60(b *testing.B)  { benchFFTImplRef(b, 3, 6) }

// benchStage isolates the stage of the given radix in FFT size idx, through its kernel
// (fftStage on the stageTw run) or through the C-shaped kfBfly3/kfBfly5, on a buffer
// of exactly nfft values reset each iteration.
func benchStage(b *testing.B, idx, radix int, kernel bool) {
	b.Helper()
	st := mode48000_960.mdct.kfft[idx]
	shift := max(st.shift, 0)
	fstride := 1
	i := 0
	for int(st.factors[2*i]) != radix {
		fstride *= int(st.factors[2*i])
		i++
	}
	m := int(st.factors[2*i+1])
	mm := radix * m
	r := rand.New(rand.NewPCG(0x777, 0x9e3779b97f4a7c15))
	golden := make([]kissFFTCpx, st.nfft)
	fillCpx(golden, r)
	buf := make([]kissFFTCpx, st.nfft)
	x := cpxAsInt32(buf)
	if kernel && !fftStage(radix, m, x, st.stageTw[i]) {
		b.Skip("no FFT stage kernel on this CPU or build")
	}
	for b.Loop() {
		copy(buf, golden)
		switch {
		case kernel:
			fftStage(radix, m, x, st.stageTw[i])
		case radix == 3:
			kfBfly3(buf, fstride<<shift, st, m, fstride, mm)
		default:
			kfBfly5(buf, fstride<<shift, st, m, fstride, mm)
		}
	}
}

// Radix 3 runs with m = 32, 16, 8 and 4 for nfft 480, 240, 120 and 60.
func BenchmarkBfly3_m32_kernel(b *testing.B) { benchStage(b, 0, 3, true) }
func BenchmarkBfly3_m32_ref(b *testing.B)    { benchStage(b, 0, 3, false) }
func BenchmarkBfly3_m16_kernel(b *testing.B) { benchStage(b, 1, 3, true) }
func BenchmarkBfly3_m16_ref(b *testing.B)    { benchStage(b, 1, 3, false) }
func BenchmarkBfly3_m8_kernel(b *testing.B)  { benchStage(b, 2, 3, true) }
func BenchmarkBfly3_m8_ref(b *testing.B)     { benchStage(b, 2, 3, false) }
func BenchmarkBfly3_m4_kernel(b *testing.B)  { benchStage(b, 3, 3, true) }
func BenchmarkBfly3_m4_ref(b *testing.B)     { benchStage(b, 3, 3, false) }

// Radix 5 runs with m = 96, 48, 24 and 12 for nfft 480, 240, 120 and 60.
func BenchmarkBfly5_m96_kernel(b *testing.B) { benchStage(b, 0, 5, true) }
func BenchmarkBfly5_m96_ref(b *testing.B)    { benchStage(b, 0, 5, false) }
func BenchmarkBfly5_m48_kernel(b *testing.B) { benchStage(b, 1, 5, true) }
func BenchmarkBfly5_m48_ref(b *testing.B)    { benchStage(b, 1, 5, false) }
func BenchmarkBfly5_m24_kernel(b *testing.B) { benchStage(b, 2, 5, true) }
func BenchmarkBfly5_m24_ref(b *testing.B)    { benchStage(b, 2, 5, false) }
func BenchmarkBfly5_m12_kernel(b *testing.B) { benchStage(b, 3, 5, true) }
func BenchmarkBfly5_m12_ref(b *testing.B)    { benchStage(b, 3, 5, false) }

// benchInverseMDCT runs the full backward MDCT hot path (pre-rotate, FFT,
// post-rotate, TDAC) for the given LM.
func benchInverseMDCT(b *testing.B, lm int) {
	b.Helper()
	m := &mode48000_960
	shift := m.maxLM - lm
	overlap := m.overlap
	N := m.mdct.n >> shift
	N2 := N >> 1
	r := rand.New(rand.NewPCG(0x55+uint64(lm), 0x9e3779b97f4a7c15))
	in := make([]int32, N2)
	for i := range in {
		// Constrain to the decoder's operational range (|x| <= SIG_SAT).
		in[i] = int32(r.IntN(2*536870911+1) - 536870911)
	}
	out := make([]int32, overlap/2+N2)
	var sc scratch
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		cltMDCTBackward(&m.mdct, in, out, m.window, overlap, shift, 1, &sc)
	}
}

func BenchmarkInverseMDCT_LM3(b *testing.B) { benchInverseMDCT(b, 3) }
func BenchmarkInverseMDCT_LM2(b *testing.B) { benchInverseMDCT(b, 2) }
func BenchmarkInverseMDCT_LM1(b *testing.B) { benchInverseMDCT(b, 1) }
func BenchmarkInverseMDCT_LM0(b *testing.B) { benchInverseMDCT(b, 0) }

// TestFFTAllocFree pins the FFT hot path at zero allocations per call over all four
// sizes, whichever of the stage kernels and kfBfly2..5 the CPU selects. A missing
// //go:noescape on a kernel declaration, or a twiddle run built on the hot path
// instead of once at init, would otherwise pass the bit-exact oracle silently.
func TestFFTAllocFree(t *testing.T) {
	for idx := 0; idx < 4; idx++ {
		st := mode48000_960.mdct.kfft[idx]
		r := rand.New(rand.NewPCG(0x1234+uint64(idx), 0x9e3779b97f4a7c15))
		golden := make([]kissFFTCpx, st.nfft)
		fillCpx(golden, r)
		buf := make([]kissFFTCpx, st.nfft)
		got := testing.AllocsPerRun(50, func() {
			copy(buf, golden)
			opusFFTImpl(st, buf, 6)
		})
		if got != 0 {
			t.Errorf("nfft=%d: opusFFTImpl allocated %v allocs/op, want 0", st.nfft, got)
		}
	}
}
