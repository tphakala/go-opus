//go:build linux && arm.6

package celt

import (
	"encoding/binary"
	"math"
	"math/rand"
	"slices"
	"testing"
)

// The tests in this file run an encoder function with hasEncoderKernels set and cleared
// and compare what the two leave behind. The Go forms are pinned to libopus by the refc
// tests on amd64 and arm64. The transient passes and the MDCT fold are not here:
// TestTransientPassesMatchRef and TestMDCTMatchesFrozenRef run their kernels on this target.
// They change a package variable, so they must not run in parallel with other tests.
//
// The fuzz targets at the end compare the same way and run in the test-armv6 CI job. They
// build only operands within the contracts of the kernels (band_kernels_arm.go,
// frame_kernels_arm.go), so a failure is a difference between a kernel and its Go form.
// Go does not instrument 32-bit ARM, so they run without coverage guidance.

// onAndOff runs f with the kernels on and off and returns both results.
func onAndOff[T any](t *testing.T, f func() T) (kernel, scalar T) {
	t.Helper()
	if !hasEncoderKernels {
		t.Skip("the encoder kernels are off (SIMD_DISABLE)")
	}
	defer func() { hasEncoderKernels = true }()
	kernel = f()
	hasEncoderKernels = false
	return kernel, f()
}

// pvqShapes are some of the band sizes of the encoder, from the smallest to the largest,
// with the largest K it uses with each.
var pvqShapes = []struct{ N, K int }{
	{2, 128}, {3, 128}, {4, 128}, {6, 88}, {8, 36}, {9, 26}, {11, 18}, {12, 16},
	{16, 12}, {24, 9}, {32, 7}, {48, 6}, {96, 5}, {176, 4},
}

func checkPvqSearch(t *testing.T, src []int32, k int, sc *scratch) {
	t.Helper()
	type result struct {
		x, iy []int32
		yy    int16
	}
	n := len(src)
	got, want := onAndOff(t, func() result {
		x, iy := slices.Clone(src), make([]int32, n)
		yy := opPvqSearch(x, iy, k, n, sc)
		return result{x, iy, yy}
	})
	if got.yy != want.yy || !slices.Equal(got.iy, want.iy) || !slices.Equal(got.x, want.x) {
		t.Fatalf("N=%d K=%d: kernel %v, Go %v\n%v", n, k, got, want, src)
	}
}

func TestPvqSearchKernelMatchesGo(t *testing.T) {
	r := rand.New(rand.NewSource(0x30))
	sc := &scratch{}
	for _, sh := range pvqShapes {
		for rep := range 300 {
			// Norms from 2.79, just inside the documented limit, down to 2^-20 of that,
			// and a silent band.
			src := make([]int32, sh.N)
			if rep%50 != 0 {
				fillPvqBand(r, src, math.Ldexp(2.79, -(rep%21)))
			}
			checkPvqSearch(t, src, 1+r.Intn(sh.K), sc)
		}
	}
}

// checkStereoItheta takes the two halves of x as the two operands.
func checkStereoItheta(t *testing.T, x []int32) {
	t.Helper()
	n := len(x) / 2
	got, want := onAndOff(t, func() int32 { return StereoItheta(x[:n], x[n:], 0, n) })
	if got != want {
		t.Fatalf("N=%d: kernel %d, Go %d\n%v", n, got, want, x)
	}
}

func TestStereoIthetaKernelMatchesGo(t *testing.T) {
	r := rand.New(rand.NewSource(0x31))
	for rep := range 20000 {
		n := 1 + r.Intn(24)
		x := make([]int32, 2*n)
		// Up to the documented norm of 2.8 in each half, where the square root saturates.
		fillPvqBand(r, x[:n], math.Ldexp(2.79, -(rep%21)))
		fillPvqBand(r, x[n:], math.Ldexp(2.79, -r.Intn(21)))
		switch r.Intn(8) {
		case 0:
			clear(x[:n])
		case 1:
			clear(x[n:])
		case 2:
			clear(x)
		case 3:
			copy(x[n:], x[:n])
		case 4:
			for i := range n {
				x[i] >>= r.Intn(24)
			}
		}
		checkStereoItheta(t, x)
	}
}

func checkBandEnergies(t *testing.T, x []int32, end, C, lm int) {
	t.Helper()
	m := &mode48000_960
	got, want := onAndOff(t, func() []int32 {
		e := sentinelBuf(C*m.nbEBands + 1)
		computeBandEnergies(m, x, e[:C*m.nbEBands], end, C, lm, 0)
		return e
	})
	if !slices.Equal(got, want) {
		t.Fatalf("C=%d LM=%d end=%d:\nkernel %v\nGo     %v", C, lm, end, got, want)
	}
}

func TestBandEnergiesKernelMatchesGo(t *testing.T) {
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

func checkExpRotation(t *testing.T, x []int32, dir, stride, k, spread int) {
	t.Helper()
	n := len(x)
	got, want := onAndOff(t, func() []int32 {
		y := append(slices.Clone(x), simdSentinel)
		expRotation(y, n, dir, stride, k, spread)
		return y
	})
	if !slices.Equal(got, want) {
		t.Fatalf("N=%d K=%d stride=%d spread=%d dir=%d:\nkernel %v\nGo     %v", n, k, stride, spread, dir, got, want)
	}
}

func TestExpRotationKernelMatchesGo(t *testing.T) {
	r := rand.New(rand.NewSource(0x33))
	for rep := range 20000 {
		stride := 1 << r.Intn(5)
		n := stride * (1 + r.Intn(176/stride))
		if n < 3 {
			continue
		}
		k, spread, dir := 1+r.Intn((n-1)/2), 1+r.Intn(3), 1-2*r.Intn(2)
		// The kernel is exact up to a norm of 1.99.
		src := make([]int32, n)
		norm := 1.99 * r.Float64()
		if rep%4 == 0 {
			src[r.Intn(n)] = int32(math.Ldexp(1.99, normShift))
		} else {
			fillPvqBand(r, src, norm)
		}
		checkExpRotation(t, src, dir, stride, k, spread)
	}
}

func checkIcwrs(t *testing.T, y []int32) {
	t.Helper()
	got, want := onAndOff(t, func() uint32 { return icwrs(len(y), y) })
	if got != want {
		t.Fatalf("N=%d %v: kernel %d, Go %d", len(y), y, got, want)
	}
}

func TestIcwrsKernelMatchesGo(t *testing.T) {
	r := rand.New(rand.NewSource(0x34))
	for _, sh := range pvqShapes {
		for k := 1; k <= sh.K; k++ {
			for range 100 {
				y := make([]int32, sh.N)
				for range k {
					j := r.Intn(sh.N)
					if y[j] < 0 || (y[j] == 0 && r.Intn(2) == 0) {
						y[j]--
					} else {
						y[j]++
					}
				}
				checkIcwrs(t, y)
			}
		}
	}
}

// checkCeltFir5 filters all but the last two values of x, which must stay as they are.
func checkCeltFir5(t *testing.T, x, num []int16) {
	t.Helper()
	n := len(x) - 2
	got, want := onAndOff(t, func() []int16 {
		y := slices.Clone(x)
		celtFir5(y, num, n)
		return y
	})
	if !slices.Equal(got, want) {
		t.Fatalf("N=%d num=%v:\nkernel %v\nGo     %v", n, num, got, want)
	}
}

func TestCeltFir5KernelMatchesGo(t *testing.T) {
	r := rand.New(rand.NewSource(0x35))
	// Full-scale operands make the sum wrap, which the audio never does.
	value := func(extreme bool) int16 {
		if extreme {
			return []int16{math.MinInt16, math.MaxInt16}[r.Intn(2)]
		}
		return int16(r.Uint32())
	}
	for n := 2; n <= 80; n += 2 {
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

// checkTfL1 runs tfCopyL1 over src, and tfHaar1L1 at the strides 1 to 8, all that the
// encoder uses, as far as src holds whole combs.
func checkTfL1(t *testing.T, src []int32) {
	t.Helper()
	type result struct {
		l1 int32
		x  []int32
	}
	n := len(src)
	got, want := onAndOff(t, func() result {
		dst := sentinelBuf(n + 1)
		return result{tfCopyL1(dst[:n], src), dst}
	})
	if got.l1 != want.l1 || !slices.Equal(got.x, want.x) {
		t.Fatalf("copy of %d: kernel %v, Go %v", n, got, want)
	}
	for k := 0; k < 4 && n&(2<<k-1) == 0; k++ {
		got, want := onAndOff(t, func() result {
			x := append(slices.Clone(src), simdSentinel)
			return result{tfHaar1L1(x[:n], k), x}
		})
		if got.l1 != want.l1 || !slices.Equal(got.x, want.x) {
			t.Fatalf("haar1 of %d, stride %d: kernel %v, Go %v", n, 1<<k, got, want)
		}
	}
}

func TestTfL1KernelsMatchGo(t *testing.T) {
	r := rand.New(rand.NewSource(0x36))
	edges := []int32{math.MinInt32, math.MaxInt32, 0, -1, 1, -1024, 1023, -1023}
	for n := 1; n <= 176; n++ {
		checkTfL1(t, fillRandI32(r, n))
		checkTfL1(t, edgeFill(edges, n))
	}
}

// TestHalfwordAlignedKernels runs the encoder kernels that load a []int16 by words at both
// halfword offsets of one buffer, so that one of the two is not word aligned wherever the
// buffer lies: the compiler aligns a []int16 on the stack to 2 bytes only. A multi-word load
// at such an address raises SIGBUS under qemu; on a real ARM1176 Linux completes it in the
// kernel, at a cost, so only the emulated run can fail.
func TestHalfwordAlignedKernels(t *testing.T) {
	const n = 240
	in := randI32(0x37, n)
	for i := range in {
		in[i] >>= 17
	}
	num := []int16{8192, -4096, 2048, -1024, 512}
	type result struct {
		mean     int32
		maxE     int16
		env, fir []int16
	}
	buf := make([]int16, n+1)
	run := func(tmp []int16) (r result) {
		transientHighPass(tmp, in, 0)
		r.mean = transientForward(tmp, 0, 4)
		r.maxE = transientBackward(tmp[:n/2])
		r.env = slices.Clone(tmp[:n/2])
		celtFir5(tmp, num, n)
		r.fir = slices.Clone(tmp)
		return r
	}
	want, got := run(buf[:n]), run(buf[1:])
	if got.mean != want.mean || got.maxE != want.maxE || !slices.Equal(got.env, want.env) {
		t.Errorf("transient passes one halfword off: mean %d max %d, want %d %d", got.mean, got.maxE, want.mean, want.maxE)
	}
	if !slices.Equal(got.fir, want.fir) {
		t.Errorf("celtFir5 one halfword off:\ngot  %v\nwant %v", got.fir, want.fir)
	}
}

func TestEncoderKernelsGuardPages(t *testing.T) {
	if !hasEncoderKernels {
		t.Skip("the encoder kernels are off (SIMD_DISABLE); the Go loops are bounds checked")
	}
	m := &mode48000_960
	r := rand.New(rand.NewSource(0x38))
	for _, atEnd := range []bool{false, true} {
		for _, n := range []int{2, 3, 8, 24, 176} {
			x := guarded[int32](t, n, atEnd)
			fillPvqBand(r, x, 1)
			iy, w, y := guarded[int32](t, n, atEnd), guarded[int32](t, n, atEnd), guarded[int32](t, n, atEnd)
			fillPvqBand(r, y, 1)
			stereoIthetaARMv6(&x[0], &y[0], n)
			if n > 2 {
				expRotationARMv6(&x[0], n, 1, 1, 15)
				expRotationARMv6(&x[0], n, -1, 1, 15)
			}
			for _, k := range []int{1, 3} {
				fillPvqBand(r, x, 1)
				opPvqSearchARMv6(&x[0], &iy[0], &w[0], k, n)
				icwrsARMv6(&iy[0], n, &celtPVQURowOffset[0], &celtPVQUData[0])
			}
			tfCopyL1ARMv6(y, x)
			for k := 0; k < 3 && n%(2<<k) == 0; k++ { // n = 2 takes the single last pair
				tfHaar1L1ARMv6(y, 1<<k, haarK)
			}
		}
		for lm := range 4 {
			n := m.shortMdctSize << lm
			eBands, logN := guarded[int16](t, len(m.eBands), atEnd), guarded[int16](t, len(m.logN), atEnd)
			copy(eBands, m.eBands[:])
			copy(logN, m.logN[:])
			spec := guarded[int32](t, int(m.eBands[m.nbEBands])<<lm, atEnd)
			spec[len(spec)-1] = 1 << 20
			bandEnergiesARMv6(&spec[0], &guarded[int32](t, m.nbEBands, atEnd)[0], &eBands[0], &logN[0], m.nbEBands, lm)

			tmp := guarded[int16](t, n+m.overlap, atEnd)
			transientHighPassARMv6(tmp, guarded[int32](t, len(tmp), atEnd), 3)
			transientForwardARMv6(tmp, 0)
			transientBackwardARMv6(tmp)

			num := guarded[int16](t, 5, atEnd)
			celtFir5ARMv6(guarded[int16](t, n, atEnd), (*[5]int16)(num))

			window := guarded[int16](t, m.overlap, atEnd)
			copy(window, m.window)
			mdctFoldARMv6(guarded[int32](t, n, atEnd), guarded[int32](t, n+m.overlap, atEnd), window, n)
		}
	}
}

// fuzzI32 reads up to limit int32 values from data, shifted right by shift%31.
func fuzzI32(data []byte, limit int, shift uint8) []int32 {
	x := make([]int32, min(len(data)/4, limit))
	for i := range x {
		x[i] = int32(binary.LittleEndian.Uint32(data[4*i:])) >> (shift % 31)
	}
	return x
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

// maxPulses is the K of the first entry of pvqShapes with n values or more. The table of
// icwrs holds every (n, K) up to it, since K falls as N grows.
func maxPulses(n int) int {
	for _, sh := range pvqShapes {
		if sh.N >= n {
			return sh.K
		}
	}
	return 0
}

// fuzzBand returns a band of n values with the coefficients of a decaying tone, as a seed.
func fuzzBand(n int) []byte {
	b := make([]byte, 4*n)
	for i := range n {
		v := int32(1<<normShift) / int32(i+2) * int32(1-i%2*2)
		binary.LittleEndian.PutUint32(b[4*i:], uint32(v))
	}
	return b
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

func FuzzStereoIthetaKernel(f *testing.F) {
	f.Add(fuzzBand(16), uint8(0), uint8(0))
	f.Add(fuzzBand(48), uint8(0), uint8(9))
	f.Fuzz(func(t *testing.T, data []byte, shiftX, shiftY uint8) {
		n := min(len(data)/8, 176)
		if n < 1 {
			return
		}
		x, y := fuzzI32(data, n, shiftX), fuzzI32(data[4*n:], n, shiftY)
		limitNorm(x, 2.79)
		limitNorm(y, 2.79)
		checkStereoItheta(t, append(x, y...))
	})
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

func FuzzExpRotationKernel(f *testing.F) {
	f.Add(fuzzBand(16), uint8(3), uint8(0), uint8(1), true, uint8(0))
	f.Add(fuzzBand(64), uint8(4), uint8(3), uint8(2), false, uint8(0))
	f.Fuzz(func(t *testing.T, data []byte, k, logStride, spread uint8, inverse bool, shift uint8) {
		x := fuzzI32(data, 960, shift)
		n := len(x)
		if n < 3 {
			return
		}
		limitNorm(x, 1.99)
		stride := 1 << (logStride % 5)
		for stride > n {
			stride >>= 1
		}
		dir := 1
		if inverse {
			dir = -1
		}
		checkExpRotation(t, x, dir, stride, 1+int(k)%((n-1)/2), 1+int(spread%3))
	})
}

func FuzzIcwrsKernel(f *testing.F) {
	f.Add([]byte{3, 0, 0xfe, 1})
	f.Add([]byte{0, 1, 0, 0, 0xff, 0, 2, 0, 0, 0, 0, 0xff, 0, 0, 0, 0})
	f.Fuzz(func(t *testing.T, data []byte) {
		n := min(len(data), 176)
		if n < 2 {
			return
		}
		// Each byte is the signed number of pulses at one position, as far as they last.
		y, left := make([]int32, n), int32(maxPulses(n))
		for i := range y {
			y[i] = min(max(int32(int8(data[i])), -left), left)
			left -= int32(iabs(y[i]))
		}
		checkIcwrs(t, y)
	})
}

func FuzzCeltFir5Kernel(f *testing.F) {
	f.Add([]byte{0, 0x20, 0, 0xf0, 0, 8, 0, 0xfc, 0, 2, 1, 0, 0xff, 0x7f, 0, 0x80, 9, 0, 1, 1, 2, 2})
	f.Add(make([]byte, 10+2*(80+2)))
	f.Fuzz(func(t *testing.T, data []byte) {
		v := make([]int16, min(len(data)/2, 5+1024+2)&^1+1)
		for i := range min(len(v), len(data)/2) {
			v[i] = int16(binary.LittleEndian.Uint16(data[2*i:]))
		}
		if len(v) < 5+2+2 {
			return
		}
		checkCeltFir5(t, v[5:], v[:5])
	})
}

func FuzzTfL1Kernels(f *testing.F) {
	f.Add(fuzzBand(16), uint8(0))
	f.Add(fuzzBand(176), uint8(4))
	f.Fuzz(func(t *testing.T, data []byte, shift uint8) {
		if x := fuzzI32(data, 176, shift); len(x) > 0 {
			checkTfL1(t, x)
		}
	})
}
