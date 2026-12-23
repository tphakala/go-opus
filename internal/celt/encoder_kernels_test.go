package celt

import (
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/tphakala/go-opus/internal/fixedmath"
)

// Tests of the encoder kernels that more than one architecture has. No reference runs the
// kernel under test. opPvqSearchGo calls simd, through functions that have scalar references
// of their own (norm_ref.go). dispatch_count_test.go shows which kernels ran.

// checkTfL1 runs tfCopyL1 over src, and tfHaar1L1 at the strides 1 to 16. The encoder uses
// 1 to 8, and 16 has to stay off the NEON and AVX2 kernels. The operand has a sentinel on
// either side.
func checkTfL1(t *testing.T, src []int32) {
	t.Helper()
	n := len(src)
	check := func(name string, k int, got, want []int32, gotL1 int32) {
		t.Helper()
		if wantL1 := sumAbsShiftedGeneric(want[1:n+1], normShift-14); gotL1 != wantL1 {
			t.Fatalf("%s of %d, stride %d: L1 %d, want %d", name, n, 1<<k, gotL1, wantL1)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("%s of %d, stride %d:\ngot  %v\nwant %v", name, n, 1<<k, got, want)
		}
	}
	padded := slices.Concat([]int32{simdSentinel}, src, []int32{simdSentinel})
	dst := sentinelBuf(n + 2)
	l1 := tfCopyL1(dst[1:n+1], src)
	check("copy", 0, dst, padded, l1)
	for k := range 5 {
		got, want := slices.Clone(padded), slices.Clone(padded)
		l1 := tfHaar1L1(got[1:n+1], k)
		haar1Generic(want[1:n+1], n>>k, 1<<k)
		check("haar1", k, got, want, l1)
	}
}

func TestTfL1MatchesRef(t *testing.T) {
	r := rand.New(rand.NewSource(0x36))
	// Seven edges, so that each one meets every lane of a vector.
	edges := []int32{math.MinInt32, math.MaxInt32, 0, -1, 1, -1024, 1023}
	for n := range 201 {
		for range 20 {
			checkTfL1(t, fillRandI32(r, n))
		}
		checkTfL1(t, edgeFill([]int32{math.MinInt32}, n))
		checkTfL1(t, altMinMax(n))
		checkTfL1(t, edgeFill(edges, n))
	}
	// Long enough for the sum in each lane of a vector to wrap.
	checkTfL1(t, edgeFill([]int32{math.MinInt32}, 1<<15))
}

func FuzzTfL1Kernels(f *testing.F) {
	f.Add(fuzzBand(16), uint8(0))
	f.Add(fuzzBand(176), uint8(4))
	f.Fuzz(func(t *testing.T, data []byte, shift uint8) {
		checkTfL1(t, fuzzI32(data, 176, shift))
	})
}

// checkPvqSearch compares opPvqSearch with opPvqSearchGo on src and returns the pulses. The
// operands have a sentinel on either side.
func checkPvqSearch(t *testing.T, src []int32, k int, sc *scratch) []int32 {
	t.Helper()
	n := len(src)
	padded := slices.Concat([]int32{simdSentinel}, src, []int32{simdSentinel})
	x, iy := slices.Clone(padded), sentinelBuf(n+2)
	wantX, wantIy := slices.Clone(padded), sentinelBuf(n+2)
	yy := opPvqSearch(x[1:n+1], iy[1:n+1], k, n, sc)
	wantYy := opPvqSearchGo(wantX[1:n+1], wantIy[1:n+1], k, n, sc)
	if yy != wantYy || !slices.Equal(iy, wantIy) || !slices.Equal(x, wantX) {
		t.Fatalf("N=%d K=%d, band %v:\ngot  yy %d, iy %v, X %v\nwant yy %d, iy %v, X %v", n, k, src, yy, iy, x, wantYy, wantIy, wantX)
	}
	return iy[1 : n+1]
}

func TestPvqSearchMatchesGo(t *testing.T) {
	r := rand.New(rand.NewSource(0x30))
	sc := &scratch{}
	bands := []func(x []int32){
		func(x []int32) { clear(x) },
		// Norms from 2.79, just inside the documented limit, down to 2^-20 of that.
		func(x []int32) { fillPvqBand(r, x, math.Ldexp(2.79, -r.Intn(21))) },
		func(x []int32) { x[r.Intn(len(x))] = -int32(math.Ldexp(2.79, normShift)) },
		func(x []int32) { // three magnitudes, for ties
			for i := range x {
				x[i] = int32(1+r.Intn(3)) * int32(1-2*r.Intn(2)) << 18
			}
		},
		func(x []int32) { copy(x, edgeFill([]int32{1 << 20}, len(x))) },
		// A sum of at most K, which the search replaces by a pulse at 0 with the sign of x[0].
		func(x []int32) {
			for i := range x {
				x[i] = int32(r.Intn(3) - 1)
			}
			x[0] = -1
		},
	}
	ns := []int{48, 72, 88, 96, 144, 176, 177}
	for n := 1; n <= 40; n++ {
		ns = append(ns, n)
	}
	ks := []int{32, 64, 127, 128}
	for k := 1; k <= 16; k++ {
		ks = append(ks, k)
	}
	for _, n := range ns {
		for _, k := range append(ks, 1+r.Intn(celtMaxPulses), 1+r.Intn(celtMaxPulses)) {
			for _, fill := range bands {
				src := make([]int32, n)
				fill(src)
				checkPvqSearch(t, src, k, sc)
			}
		}
	}
}

// TestPvqSearchFlatBandMatchesGo covers the branch for more than N+3 pulses left after the
// projection, which no other band here reaches. The magnitudes are just below those where
// the shift steps up, so the sum is large and the reciprocal loses the most to truncation.
func TestPvqSearchFlatBandMatchesGo(t *testing.T) {
	sc := &scratch{}
	spilled := false
	for _, norm := range []float64{1.41, 0.70} {
		for n := 33; n <= 80; n++ {
			src := edgeFill([]int32{int32(math.Ldexp(norm, normShift) / math.Sqrt(float64(n)))}, n)
			src[0] = -src[0]
			for k := n/2 + 1; k <= celtMaxPulses; k++ {
				iy := checkPvqSearch(t, src, k, sc)
				spilled = spilled || iy[0] < -int32(n+3)
			}
		}
	}
	if !spilled {
		t.Error("no band left more than N+3 pulses")
	}
}

// TestPvqSearchTieKeepsLowest checks that the lowest position wins a tie, for every pair of
// vector lanes and for many lanes at once.
func TestPvqSearchTieKeepsLowest(t *testing.T) {
	sc := &scratch{}
	for _, n := range []int{8, 9, 15, 16, 17, 24, 31, 40} {
		for i := range n {
			for j := i + 1; j < n; j++ {
				src := edgeFill([]int32{1 << 18}, n)
				src[i], src[j] = 1<<22, 1<<22
				want := make([]int32, n)
				want[i] = 1
				if iy := checkPvqSearch(t, src, 1, sc); !slices.Equal(iy, want) {
					t.Fatalf("N=%d, equal maxima at %d and %d: pulses %v", n, i, j, iy)
				}
			}
		}
		src, want := edgeFill([]int32{1 << 20}, n), make([]int32, n)
		for k := 1; k <= n; k++ {
			want[k-1] = 1
			if iy := checkPvqSearch(t, src, k, sc); !slices.Equal(iy, want) {
				t.Fatalf("N=%d K=%d, all equal: pulses %v", n, k, iy)
			}
		}
	}
}

// limitNorm scales x down to a norm of limit (1.0 is 1<<normShift) if it is above it.
func limitNorm(x []int32, limit float64) {
	var energy float64
	for _, v := range x {
		energy += float64(v) * float64(v)
	}
	if scale := math.Ldexp(limit, normShift) / math.Sqrt(energy); scale < 1 {
		for i, v := range x {
			x[i] = int32(float64(v) * scale)
		}
	}
}

// TestPvqSearchStaysInScratch checks that opPvqSearch asks for all the scratch its kernels
// write, padding included. A kernel that overran the window would not change the result. K is
// 1, since a larger one can send a band to opPvqSearchGo, which asks for less after the kernel.
func TestPvqSearchStaysInScratch(t *testing.T) {
	r := rand.New(rand.NewSource(0x3a))
	for n := 2; n <= 40; n++ {
		buf := sentinelBuf(2 * (n + 8)) // more than any search asks for
		sc := &scratch{pvqY: buf}
		x := make([]int32, n)
		fillPvqBand(r, x, 1)
		opPvqSearch(x, make([]int32, n), 1, n, sc)
		for i, v := range buf[len(sc.pvqY):] {
			if v != simdSentinel {
				t.Fatalf("N=%d: the search asked for %d values and wrote value %d", n, len(sc.pvqY), len(sc.pvqY)+i)
			}
		}
	}
}

func FuzzPvqSearchKernel(f *testing.F) {
	f.Add(fuzzBand(8), uint8(35), uint8(0))
	f.Add(fuzzBand(24), uint8(8), uint8(3))
	sc := &scratch{}
	f.Fuzz(func(t *testing.T, data []byte, k, shift uint8) {
		x := fuzzI32(data, 176, shift)
		if len(x) < 2 {
			return
		}
		limitNorm(x, 2.79)
		checkPvqSearch(t, x, 1+int(k%celtMaxPulses), sc)
	})
}

// checkBandEnergies compares computeBandEnergies with the C loop. x holds no MinInt32.
func checkBandEnergies(t *testing.T, x []int32, end, C, lm int) {
	t.Helper()
	m := &mode48000_960
	got, want := sentinelBuf(C*m.nbEBands+1), sentinelBuf(C*m.nbEBands+1)
	computeBandEnergies(m, x, got[:C*m.nbEBands], end, C, lm, 0)
	computeBandEnergiesGeneric(m, x, want, end, C, lm)
	if !slices.Equal(got, want) {
		t.Fatalf("C=%d LM=%d end=%d:\ngot  %v\nwant %v", C, lm, end, got, want)
	}
}

func TestBandEnergiesMatchRef(t *testing.T) {
	r := rand.New(rand.NewSource(0x32))
	m := &mode48000_960
	for rep := range 2000 {
		C, lm, end := 1+r.Intn(2), r.Intn(4), 1+r.Intn(m.nbEBands)
		n := m.shortMdctSize << lm
		x := fillRandI32(r, C*n)
		for i := range x {
			x[i] >>= 2 + rep%30
			if rep%7 == 0 && i%50 < 30 {
				x[i] = 0
			}
		}
		checkBandEnergies(t, x, end, C, lm)
	}
}

func FuzzBandEnergiesKernel(f *testing.F) {
	f.Add(fuzzBand(100), uint8(0), uint8(20), uint8(0))
	f.Add(fuzzBand(800), uint8(3), uint8(20), uint8(5))
	f.Fuzz(func(t *testing.T, data []byte, lm, end, shift uint8) {
		m := &mode48000_960
		x := make([]int32, m.shortMdctSize<<(lm%4))
		copy(x, fuzzI32(data, len(x), shift))
		for i, v := range x {
			x[i] = max(v, -math.MaxInt32)
		}
		checkBandEnergies(t, x, 1+int(end)%m.nbEBands, 1, int(lm%4))
	})
}

// checkCeltFir5 filters all but the last two values of x, which must stay as they are.
func checkCeltFir5(t *testing.T, x, num []int16) {
	t.Helper()
	n := len(x) - 2
	got, want := slices.Clone(x), slices.Clone(x)
	celtFir5(got, num, n)
	celtFir5Generic(want, num, n)
	if !slices.Equal(got, want) {
		t.Fatalf("N=%d num=%v:\ngot  %v\nwant %v", n, num, got, want)
	}
}

func TestCeltFir5MatchesRef(t *testing.T) {
	r := rand.New(rand.NewSource(0x35))
	// Full-scale operands make the sum wrap, which the audio never does.
	value := func(extreme bool) int16 {
		if extreme {
			return []int16{math.MinInt16, math.MaxInt16}[r.Intn(2)]
		}
		return int16(r.Uint32())
	}
	for n := range 100 {
		// 32 rounds per pair of modes, so that some sum lands on the rounding boundary.
		for round := range 128 {
			mode := round % 4
			x, num := make([]int16, n+2), make([]int16, 5)
			for i := range x {
				x[i] = value(mode&1 != 0)
			}
			for i := range num {
				num[i] = value(mode&2 != 0)
			}
			checkCeltFir5(t, x, num)
		}
	}
}

func FuzzCeltFir5Kernel(f *testing.F) {
	f.Add([]byte{0, 0x20, 0, 0xf0, 0, 8, 0, 0xfc, 0, 2, 1, 0, 0xff, 0x7f, 0, 0x80, 9, 0, 1, 1, 2, 2})
	f.Add(make([]byte, 10+2*(80+2)))
	f.Fuzz(func(t *testing.T, data []byte) {
		v := fuzzI16(data, 5+1024+2)
		if len(v) < 5+2 {
			return
		}
		checkCeltFir5(t, v[5:], v[:5])
	})
}

// celtPreemphasisGeneric is the 48 kHz loop of celt_preemphasis (celt_encoder.c:557), the
// scalar reference for celtPreemphasis and its kernels.
func celtPreemphasisGeneric(pcmp []int16, pcmOff int, inp []int32, N, CC int, coef0 int16, mem *int32) {
	m := *mem
	for i := range N {
		x := fixedmath.SHL32(fixedmath.EXTEND32(pcmp[pcmOff+CC*i]), sigShift)
		inp[i] = x - m
		m = fixedmath.MULT16_32_Q15(coef0, x)
	}
	*mem = m
}

// checkPreemphasis filters N samples of pcm, every CC-th from pcmOff on.
func checkPreemphasis(t *testing.T, pcm []int16, pcmOff, N, CC int, coef0 int16, mem int32) {
	t.Helper()
	got, want := sentinelBuf(N+1), sentinelBuf(N+1)
	gotMem, wantMem := mem, mem
	celtPreemphasis(pcm, pcmOff, got[:N], N, CC, 1, []int16{coef0, 0, 0, 0}, &gotMem, 0)
	celtPreemphasisGeneric(pcm, pcmOff, want, N, CC, coef0, &wantMem)
	if gotMem != wantMem || !slices.Equal(got, want) {
		t.Fatalf("N=%d, CC=%d, offset %d, coef %d, pcm %v:\ngot  %v, mem %d\nwant %v, mem %d",
			N, CC, pcmOff, coef0, pcm, got, gotMem, want, wantMem)
	}
}

func TestPreemphasisMatchesRef(t *testing.T) {
	r := rand.New(rand.NewSource(0x3d))
	edges := []int16{math.MinInt16, math.MaxInt16, 0, -1, 1}
	for n := 1; n <= 40; n++ {
		for CC := 1; CC <= 2; CC++ {
			for _, coef0 := range []int16{mode48000_960.preemph[0], math.MinInt16, math.MaxInt16} {
				for rep := range 20 {
					pcm := make([]int16, CC*n)
					for i := range pcm {
						pcm[i] = int16(r.Uint32())
						if rep%2 == 0 {
							pcm[i] = edges[r.Intn(len(edges))]
						}
					}
					mem := int32(r.Uint32()) >> 4
					for c := range CC {
						checkPreemphasis(t, pcm, c, n, CC, coef0, mem)
					}
				}
			}
		}
	}
}

// TestPreemphasisGateMatchesRef has the operands that the C loop takes and the kernels do
// not: a pcm that stops within its last pair, an offset past the first sample of mono, and
// channel counts other than 1 and 2.
func TestPreemphasisGateMatchesRef(t *testing.T) {
	r := rand.New(rand.NewSource(0x3e))
	for _, c := range []struct{ samples, pcmOff, N, CC int }{
		{63, 0, 32, 2},
		{35, 3, 32, 1},
		{96, 0, 32, 3},
		{96, 2, 32, 3},
		{21, 20, 10, -1},
	} {
		pcm := make([]int16, c.samples)
		for i := range pcm {
			pcm[i] = int16(r.Uint32())
		}
		checkPreemphasis(t, pcm, c.pcmOff, c.N, c.CC, mode48000_960.preemph[0], 1000)
	}
}

func FuzzPreemphasisKernel(f *testing.F) {
	f.Add(fuzzBand(24), false, int32(0))
	f.Add(fuzzBand(24), true, int32(-1000))
	f.Fuzz(func(t *testing.T, data []byte, stereo bool, mem int32) {
		CC := 1 + b2i(stereo)
		pcm := fuzzI16(data, 960*CC)
		for c := range CC {
			checkPreemphasis(t, pcm, c, len(pcm)/CC, CC, mode48000_960.preemph[0], mem)
		}
	})
}
