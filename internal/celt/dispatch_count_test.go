//go:build dispatchcount

package celt

import (
	"math"
	"os"
	"runtime"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/tphakala/simd/cpu"
)

// These tests run only under -tags dispatchcount (a dedicated CI step). They exist
// because the SIMD differential suites diff a dispatcher against a scalar reference
// that is also the dispatcher's fallback, so a green suite cannot tell a working
// vector kernel from one that silently never ran (issue #72).
//
// The strength of a dispatch counter depends on whether the dispatcher has an
// in-tree fallback BRANCH, and the two classes are deliberately not claimed to be
// equivalent:
//
//   - comb routes to the vector kernel only past a real shape branch (the block
//     width and N reach minCombBlock). The counter sits on the vector side of that
//     branch, so a threshold retune that silently demoted every call into the scalar
//     fallback drops the count to zero and turns the test red. The test drives both
//     a shape above the branch (counter MUST move) and one below it (counter must
//     NOT move), so the counter is proven to track the branch, not merely the call.
//     This is the case issue #72 was filed for and it is fully closed here.
//     normaliseResidual (16 values) and imdctRange (stride 1) call simd past such a
//     branch too, on every CPU.
//     The in-tree kernels branch on the CPU instead of on a shape: the encoder
//     kernels' counters must move once per call when simd reports a CPU that the
//     kernel is for, ARMv6, AVX2 or NEON (most of these kernels also turn down the
//     shapes they do not take), and the spreading
//     histogram counter once per call when simd reports SSE2 on amd64 or NEON on
//     arm64, and each FFT stage counter once per stage of its kind when simd reports
//     AVX2 on amd64, NEON on arm64 or the ARMv6 kernels on 32-bit ARM; none moves on
//     any other CPU or with SIMD_DISABLE=all. The MDCT rotation counters follow the
//     same CPUs, except that the forward post-rotation and inverse pre-rotation
//     kernels also branch on the stride: on AVX2 and NEON they take stride 1 only.
//
//   - bandGainRequant, celtInnerProd, celtInnerProdShifted, xcorrKernel and
//     fftDownshift have NO in-tree scalar fallback: they delegate to the library
//     unconditionally (past an empty-input guard for the pitch kernels, and past
//     the no-op guard on the shift and length for fftDownshift). Their counter
//     therefore proves only that
//     the differential suites actually EXERCISE the dispatcher (it is not dead
//     code), and for pitch that non-empty input passes the empty-input guard. It
//     canNOT prove the library kernel ran rather than a hypothetical scalar
//     reimplementation, because there is no in-tree branch to bind the counter to;
//     a source edit swapping the library call for the generic would leave the
//     wrapper-entry counter firing. That residual gap is inherent to a
//     branch-free wrapper, not something these tests claim to cover.
//
// The counters are atomic and every check uses a before/after delta, so a stray
// increment from another test cannot make a positive assertion flaky; the negative
// assertions run in serial (non-parallel) tests, before the package's parallel
// pitch differential tests resume, so no concurrent increment lands between the
// two reads.
//
// TestSIMDDispatchEnabled guards the normal run and TestSIMDFallbackForced the
// forced run (SIMD_DISABLE=all).

// TestSIMDDispatchEnabled is the positive counterpart of TestSIMDFallbackForced: it
// fails the normal dispatch run when SIMD is turned off for it. SIMD_DISABLE is
// checked directly, on every GOARCH, because a token that clears only AVX2 (avx2,
// say) leaves SSE2 set but zeroes the FFT and MDCT expectations below. On amd64 and
// arm64 the baseline flag (SSE2 or NEON) must be set, and no GODEBUG field may turn
// a CPU feature off (cpu.avx2=off clears AVX2 through golang.org/x/sys/cpu, which
// simd reads, with the same effect as SIMD_DISABLE=avx2). AVX2 is not required,
// because the qemu tiers in CI run this on CPUs without it. Set
// GOOPUS_ASSERT_SIMD_DISABLED to force the fallback on purpose.
func TestSIMDDispatchEnabled(t *testing.T) {
	if os.Getenv("GOOPUS_ASSERT_SIMD_DISABLED") != "" {
		t.Skip("the fallback is forced on purpose; TestSIMDFallbackForced checks that run")
	}
	if v := os.Getenv("SIMD_DISABLE"); v != "" {
		t.Fatalf("SIMD_DISABLE=%q is set: the dispatch tests take their expected counts from "+
			"simd's flags and would pass without checking a kernel; set "+
			"GOOPUS_ASSERT_SIMD_DISABLED=1 to force the fallback on purpose", v)
	}
	var baseline bool
	switch runtime.GOARCH {
	case "amd64":
		baseline = cpu.X86.SSE2
	case "arm64":
		baseline = cpu.ARM64.NEON
	default:
		t.Skipf("no baseline SIMD flag to check on %s", runtime.GOARCH)
	}
	if !baseline {
		t.Fatalf("the baseline SIMD flag (SSE2 on amd64, NEON on arm64) is clear, so the "+
			"dispatch tests expect no kernel (cpu.Info() = %q)", cpu.Info())
	}
	for f := range strings.SplitSeq(os.Getenv("GODEBUG"), ",") {
		if strings.HasPrefix(f, "cpu.") && strings.HasSuffix(f, "=off") {
			t.Fatalf("GODEBUG field %q turns a CPU feature off, so the dispatch tests "+
				"expect fewer kernels than this CPU has", f)
		}
	}
}

func TestCombDispatchObserved(t *testing.T) {
	g10, g11, g12 := int16(10048), int16(7112), int16(4248)

	// Above the gate and spanning several blocks: must reach i32.FIRSymValidQ15.
	const vecT, vecN = 120, 480
	buf, xb := combBuf(combValues(1), vecT, vecN)
	out := make([]int32, xb+vecN)
	before := combDispatches.Load()
	combFilterConst(out, xb, buf, xb, vecT, vecN, g10, g11, g12)
	if combDispatches.Load() == before {
		t.Fatalf("comb vector kernel not observed for T=%d N=%d: the dispatcher never reached FIRSymValidQ15", vecT, vecN)
	}

	// Below the gate (block width T-2 and N both under minCombBlock): must take the
	// scalar fallback and leave the counter untouched.
	const fbT, fbN = 15, 8
	fbuf, fxb := combBuf(combValues(2), fbT, fbN)
	fout := make([]int32, fxb+fbN)
	mid := combDispatches.Load()
	combFilterConst(fout, fxb, fbuf, fxb, fbT, fbN, g10, g11, g12)
	if combDispatches.Load() != mid {
		t.Fatalf("comb fallback shape T=%d N=%d wrongly counted as a vector dispatch", fbT, fbN)
	}
}

// TestResidualDispatchObserved checks that normaliseResidual runs through simd from 16 values
// up, and in the loop below that. simd is called on every CPU.
func TestResidualDispatchObserved(t *testing.T) {
	for n, want := range map[int]uint64{15: 0, 16: 1} {
		before := residualDispatches.Load()
		normaliseResidual(make([]int32, n), make([]int32, n), n, 1, q31one)
		if got := residualDispatches.Load() - before; got != want {
			t.Errorf("%d values: %d simd runs, want %d", n, got, want)
		}
	}
}

func TestBandGainDispatchObserved(t *testing.T) {
	// bandGainRequant has no in-tree fallback branch; the counter only proves the
	// dispatcher is exercised (not dead code), not that i32.GainQ31 ran rather than
	// a scalar reimplementation (see the file header on branch-free wrappers).
	src := randI32(3, 96)
	dst := make([]int32, len(src))
	before := bandGainDispatches.Load()
	bandGainRequant(dst, src, 1<<24, 6, 14)
	if bandGainDispatches.Load() == before {
		t.Fatal("bandGainRequant did not reach i32.GainQ31")
	}
}

func TestMaxabsDispatchObserved(t *testing.T) {
	// celtMaxabs32 / celtMaxabs16 / celtMaxabsRes have no in-tree fallback branch;
	// they delegate to i32.MaxAbs / i16.MaxAbs past a window guard that panics
	// rather than returning, so the counter only proves the dispatcher is exercised
	// (not dead code), not that the vector kernel ran rather than a scalar
	// reimplementation (see the file header on branch-free wrappers).
	x32 := seqFillI32(480)
	before32 := maxabs32Dispatches.Load()
	_ = celtMaxabs32(x32, 0, len(x32))
	if maxabs32Dispatches.Load() == before32 {
		t.Fatal("celtMaxabs32 did not reach i32.MaxAbs")
	}

	x16 := make([]int16, 480)
	for i := range x16 {
		x16[i] = int16(i - 240)
	}
	before16 := maxabs16Dispatches.Load()
	_ = celtMaxabs16(x16, len(x16))
	if maxabs16Dispatches.Load() == before16 {
		t.Fatal("celtMaxabs16 did not reach i16.MaxAbs")
	}
	// celtMaxabsRes shares the i16.MaxAbs counter; a windowed call must also move it.
	midRes := maxabs16Dispatches.Load()
	_ = celtMaxabsRes(x16, 16, 448)
	if maxabs16Dispatches.Load() == midRes {
		t.Fatal("celtMaxabsRes did not reach i16.MaxAbs")
	}
}

func TestPitchDispatchObserved(t *testing.T) {
	x := make([]int16, 480)
	y := make([]int16, 480+3)
	for i := range x {
		x[i] = int16(math.MinInt16 + i%65536)
	}
	for i := range y {
		y[i] = int16(math.MaxInt16 - i%65536)
	}

	// Non-empty input passes the empty-input guard and reaches the DotProduct call
	// site. The counter tracks that guard (the negative case below), not that the
	// vector kernel ran vs a scalar reimplementation (see the file header).
	before := innerProdDispatches.Load()
	_ = celtInnerProd(x, 0, y, 0, 480)
	if innerProdDispatches.Load() == before {
		t.Fatal("celtInnerProd did not reach the post-guard DotProduct call for N=480")
	}
	// N<=0 returns at the empty-input guard, before the call: counter must not move.
	mid := innerProdDispatches.Load()
	_ = celtInnerProd(x, 0, y, 0, 0)
	if innerProdDispatches.Load() != mid {
		t.Fatal("celtInnerProd N=0 incremented past the empty-input guard")
	}

	// Same for celtInnerProdShifted, the shifted sum.
	beforeS := innerProdShiftDispatches.Load()
	_ = celtInnerProdShifted(x, 0, y, 0, 480, 2)
	if innerProdShiftDispatches.Load() == beforeS {
		t.Fatal("celtInnerProdShifted did not reach the post-guard DotProductShifted call for N=480")
	}
	midS := innerProdShiftDispatches.Load()
	_ = celtInnerProdShifted(x, 0, y, 0, 0, 2)
	if innerProdShiftDispatches.Load() != midS {
		t.Fatal("celtInnerProdShifted N=0 incremented past the empty-input guard")
	}

	// Same for xcorrKernel: non-empty input passes the len_<=0 guard.
	var sum [4]int32
	beforeX := xcorrDispatches.Load()
	xcorrKernel(x, y, &sum, 480)
	if xcorrDispatches.Load() == beforeX {
		t.Fatal("xcorrKernel did not reach the post-guard XCorr call for len_=480")
	}
	// len_<=0 returns at the guard, before the call: counter must not move.
	midX := xcorrDispatches.Load()
	xcorrKernel(x, y, &sum, 0)
	if xcorrDispatches.Load() != midX {
		t.Fatal("xcorrKernel len_=0 incremented past the empty-input guard")
	}
}

// TestSpreadingHistDispatchObserved checks that the spreading histogram kernel runs once
// per call where simd reports SSE2 (amd64) or NEON (arm64), and never on other GOARCHes or
// with SIMD_DISABLE=all. cpu.X86 is filled only on amd64 and cpu.ARM64 only on arm64,
// exactly the two GOARCHes with a kernel. The expected count comes from simd's flags, not
// from hasSpreadingHistAsm, so a flag that is stuck, or that ignores SIMD_DISABLE, fails.
// TestSIMDFallbackForced checks that SIMD_DISABLE=all clears the flags.
func TestSpreadingHistDispatchObserved(t *testing.T) {
	want := uint64(0)
	if cpu.X86.SSE2 || cpu.ARM64.NEON {
		want = 1
	}
	x := make([]int32, 16)
	before := spreadingHistDispatches.Load()
	spreadingHist(x, len(x))
	if got := spreadingHistDispatches.Load() - before; got != want {
		t.Fatalf("spreading histogram kernel ran %d times, want %d (cpu.Info() = %q)", got, want, cpu.Info())
	}
}

// TestFFTStageDispatchObserved checks that every stage of every FFT size runs its kernel
// where simd reports AVX2 (amd64), NEON (arm64) or the ARMv6 kernels (32-bit ARM), and
// that no stage does on other targets or with SIMD_DISABLE=all. cpu.X86, cpu.ARM64 and
// cpu.ARM are each filled only on the GOARCH that has these kernels. The expected counts
// come from simd's flags and the static factor tables, not from hasFFTKernels, so a flag
// that is stuck or ignores SIMD_DISABLE fails, and so does a stage the shape switch
// stops sending to its kernel.
func TestFFTStageDispatchObserved(t *testing.T) {
	kernels := cpu.X86.AVX2 || cpu.ARM64.NEON || cpu.ARM.ARMv6
	counters := []struct {
		name string
		c    *atomic.Uint64
	}{
		{"4x1", &fftBfly4x1Dispatches},
		{"2x4", &fftBfly2x4Dispatches},
		{"3", &fftBfly3Dispatches},
		{"4", &fftBfly4Dispatches},
		{"5", &fftBfly5Dispatches},
	}
	for idx := 0; idx < 4; idx++ {
		st := mode48000_960.mdct.kfft[idx]
		want := make(map[string]uint64)
		if kernels {
			for i := 0; i < maxFactors && st.factors[2*i] != 0; i++ {
				radix, m := st.factors[2*i], st.factors[2*i+1]
				switch {
				case radix == 4 && m == 1:
					want["4x1"]++
				case radix == 2:
					want["2x4"]++
				case radix == 3:
					want["3"]++
				case radix == 4:
					want["4"]++
				case radix == 5:
					want["5"]++
				}
			}
		}
		before := make([]uint64, len(counters))
		for i, c := range counters {
			before[i] = c.c.Load()
		}
		opusFFTImpl(st, make([]kissFFTCpx, st.nfft), 0)
		for i, c := range counters {
			if got := c.c.Load() - before[i]; got != want[c.name] {
				t.Errorf("nfft %d: stage kernel %s ran %d times, want %d (cpu.Info() = %q)", st.nfft, c.name, got, want[c.name], cpu.Info())
			}
		}
	}
}

// TestFFTDownshiftDispatchObserved checks that fftDownshift reaches its simd shift when
// it has a shift to apply, and that a budget of zero or less, a step of zero or an
// empty buffer leave the counter alone. A shift of 0 must not reach simd, where it
// would copy the buffer onto itself: the differential cannot see that.
func TestFFTDownshiftDispatchObserved(t *testing.T) {
	buf := make([]kissFFTCpx, 16)
	for _, c := range []struct {
		n, total, step int
		want           uint64
	}{
		{16, 1, 1, 1},
		{16, 5, 3, 1},
		{16, 0, 2, 0},
		{16, -1, 2, 0},
		{16, 4, 0, 0},
		{0, 4, 2, 0},
	} {
		before := fftDownshiftDispatches.Load()
		total := c.total
		fftDownshift(buf, c.n, &total, c.step)
		if got := fftDownshiftDispatches.Load() - before; got != c.want {
			t.Errorf("n %d total %d step %d: simd shift ran %d times, want %d", c.n, c.total, c.step, got, c.want)
		}
	}
}

// TestMDCTRotationDispatchObserved checks that each forward and inverse MDCT at the
// codec's shapes reaches the rotation kernels where simd reports AVX2 (amd64), NEON
// (arm64) or the ARMv6 kernels (32-bit ARM), and none of them on other targets or with
// SIMD_DISABLE=all. On AVX2 and NEON the forward post-rotation and the inverse
// pre-rotation take stride 1 only, so a transient short block (stride 8) must leave
// their counters alone there. The expected counts come from simd's flags, not from
// hasMDCTKernels, so a flag that is stuck or ignores SIMD_DISABLE fails, and so does a
// rotation the transforms stop sending to its kernel.
func TestMDCTRotationDispatchObserved(t *testing.T) {
	m := &mode48000_960
	kernels := cpu.X86.AVX2 || cpu.ARM64.NEON || cpu.ARM.ARMv6
	var sc scratch
	for _, s := range []struct{ shift, stride int }{{0, 1}, {1, 1}, {2, 1}, {3, 1}, {3, 8}} {
		N2 := m.mdct.n >> s.shift >> 1
		strided := uint64(0)
		if kernels && (s.stride == 1 || cpu.ARM.ARMv6) {
			strided = 1
		}
		plain := uint64(0)
		if kernels {
			plain = 1
		}
		counters := []struct {
			name string
			c    *atomic.Uint64
			want uint64
		}{
			{"forward pre", &mdctPreRotateDispatches, plain},
			{"forward post", &mdctPostRotateDispatches, strided},
			{"inverse pre", &imdctPreRotateDispatches, strided},
			{"inverse post", &imdctPostRotateDispatches, plain},
			// simd runs the scan on every CPU, but only over contiguous input.
			{"inverse input scan", &imdctRangeDispatches, uint64(b2i(s.stride == 1))},
		}
		before := make([]uint64, len(counters))
		for i, c := range counters {
			before[i] = c.c.Load()
		}
		in := make([]int32, s.stride*N2+m.overlap)
		for i := range in {
			in[i] = int32(i * 7919)
		}
		cltMDCTForward(&m.mdct, in, make([]int32, s.stride*N2), m.window, m.overlap, s.shift, s.stride, &sc)
		cltMDCTBackward(&m.mdct, in, make([]int32, N2+m.overlap/2), m.window, m.overlap, s.shift, s.stride, &sc)
		for i, c := range counters {
			if got := c.c.Load() - before[i]; got != c.want {
				t.Errorf("shift %d stride %d: %s kernel ran %d times, want %d (cpu.Info() = %q)",
					s.shift, s.stride, c.name, got, c.want, cpu.Info())
			}
		}
	}
}

// TestEncoderKernelDispatchObserved checks that each encoder kernel runs once per call where
// simd reports a CPU that has it, and never elsewhere, with SIMD_DISABLE=all, or for a shape
// its dispatcher has to keep from it. These are left out: the Go path panics on
// computeBandEnergies with an end above nbEBands and on the fold with an overlap up to N2
// that is not a multiple of 4, it does not return from expRotation with a stride of 0, and
// no FFT table has an odd N2 for the fold. The expected counts come from simd's CPU flags;
// TestSIMDFallbackForced checks that SIMD_DISABLE=all clears them.
func TestEncoderKernelDispatchObserved(t *testing.T) {
	const N = 16
	m := &mode48000_960
	sc := &scratch{}
	// The ARMv6 kernels that are NEON and AVX2 kernels too. TestEncoderKernel64DispatchObserved
	// covers the ones that ARMv6 does not have.
	on64 := []encoderKernel{kernelPvqSearch, kernelTfHaar1L1, kernelCeltFir5, kernelMDCTFold}
	band := func(n int) []int32 {
		x := make([]int32, n)
		x[n/2] = 1 << normShift
		return x
	}
	frame := make([]int32, 960+m.overlap)
	for i := range frame {
		frame[i] = int32(i*7919) % (1 << 20)
	}
	type counts map[encoderKernel]uint64
	for _, c := range []struct {
		name string
		run  func()
		want counts
	}{
		{"PVQ search", func() { opPvqSearch(band(N), make([]int32, N), 4, N, sc) }, counts{kernelPvqSearch: 1}},
		{"PVQ search, K 0", func() { opPvqSearch(band(N), make([]int32, N), 0, N, sc) }, nil},
		{"PVQ search, one value", func() { opPvqSearch(band(1), make([]int32, 1), 1, 1, sc) }, nil},
		{"PVQ search, K 129", func() { opPvqSearch(band(N), make([]int32, N), 129, N, sc) }, nil},
		{"stereo angle of a split", func() { StereoItheta(band(N), band(N), 0, N) }, counts{kernelStereoItheta: 1}},
		{"stereo angle of two channels", func() { StereoItheta(band(N), band(N), 1, N) }, nil},
		{"stereo angle, empty", func() { StereoItheta(nil, nil, 0, 0) }, nil},
		{"band energies", func() {
			computeBandEnergies(m, make([]int32, 2*120), make([]int32, 2*m.nbEBands), m.nbEBands, 2, 0, 0)
		}, counts{kernelBandEnergies: 2}},
		{"band energies, no bands", func() { computeBandEnergies(m, nil, nil, 0, 1, 0, 0) }, nil},
		{"rotation", func() { expRotation(band(N), N, 1, 2, 2, spreadNormal) }, counts{kernelExpRotation: 1}},
		{"rotation, half as many pulses as values", func() { expRotation(band(N), N, 1, 2, N/2, spreadNormal) }, nil},
		{"rotation, spread none", func() { expRotation(band(N), N, 1, 2, 2, spreadNone) }, nil},
		{"rotation, stride 3", func() { expRotation(band(15), 15, 1, 3, 2, spreadNormal) }, nil},
		{"rotation, stride above the length", func() { expRotation(band(8), 8, 1, 16, 1, spreadNormal) }, nil},
		{"pulse index", func() { icwrs(4, []int32{1, 0, -1, 0}) }, counts{kernelIcwrs: 1}},
		{"pulse index, one value", func() { icwrs(1, []int32{-1}) }, nil},
		{"whitening filter", func() { celtFir5(make([]int16, 32), make([]int16, 5), 32) }, counts{kernelCeltFir5: 1}},
		{"whitening filter, odd length", func() { celtFir5(make([]int16, 32), make([]int16, 5), 31) }, nil},
		{"whitening filter, empty", func() { celtFir5(nil, make([]int16, 5), 0) }, nil},
		{"transient passes, lengths the kernels do not take", func() {
			transientHighPass(make([]int16, 15), frame, 0)
			transientForward(make([]int16, 14), 0, 4)
			transientBackward(make([]int16, 15))
		}, nil},
		{"transient passes, empty", func() {
			transientHighPass(nil, nil, 0)
			transientForward(nil, 0, 4)
			transientBackward(nil)
		}, nil},
		{"transient analysis", func() { TransientAnalysis(frame[:240], 240, 1, 0, -1, 0) },
			counts{kernelTransientHighPass: 1, kernelTransientForward: 1, kernelTransientBackward: 1}},
		{"transient analysis, weak transients", func() { TransientAnalysis(frame[:240], 240, 1, 1, -1, 0) },
			counts{kernelTransientHighPass: 1, kernelTransientBackward: 1}},
		{"L1 of a band", func() { tfCopyL1(make([]int32, N), band(N)) }, counts{kernelTfCopyL1: 1}},
		{"L1 after haar1", func() { tfHaar1L1(band(N), 3) }, counts{kernelTfHaar1L1: 1}},
		{"L1 after haar1, half a comb", func() { tfHaar1L1(band(N+8), 3) }, nil},
		{"L1 after haar1, empty", func() { tfHaar1L1(nil, 3) }, nil},
		{"MDCT fold", func() {
			cltMDCTForward(&m.mdct, frame, make([]int32, 960), m.window, m.overlap, 0, 1, sc)
		}, counts{kernelMDCTFold: 1}},
		{"MDCT fold of a short block", func() {
			cltMDCTForward(&m.mdct, frame, make([]int32, 960), m.window, m.overlap, 3, 8, sc)
		}, counts{kernelMDCTFold: 1}},
		{"MDCT without an overlap", func() {
			cltMDCTForward(&m.mdct, frame, make([]int32, 960), nil, 0, 0, 1, sc)
		}, nil},
		{"MDCT with an overlap above N2", func() { // N2 is 120 at shift 3
			cltMDCTForward(&m.mdct, frame, make([]int32, 960), make([]int16, 240), 240, 3, 1, sc)
		}, nil},
	} {
		var before [numEncoderKernels]uint64
		for k := range before {
			before[k] = encoderKernelDispatches[k].Load()
		}
		c.run()
		for k := range before {
			want := uint64(0)
			if cpu.ARM.ARMv6 || (slices.Contains(on64, encoderKernel(k)) && (cpu.X86.AVX2 || cpu.ARM64.NEON)) {
				want = c.want[encoderKernel(k)]
			}
			if got := encoderKernelDispatches[k].Load() - before[k]; got != want {
				t.Errorf("%s: kernel %d ran %d times, want %d (cpu.Info() = %q)", c.name, k, got, want, cpu.Info())
			}
		}
	}
}

// TestEncoderKernel64DispatchObserved checks the shapes where the gates of the AVX2 and NEON
// kernels differ from the ARMv6 ones: tfHaar1L1 takes whole groups of eight, at strides up
// to 8, the PVQ search bands of eight values or more, less those with K above N/2 and a
// scaled sum of at most K, and the whitening filter any length from 32 up. The kernels that
// ARMv6 does not have are here too.
func TestEncoderKernel64DispatchObserved(t *testing.T) {
	if cpu.ARM.ARMv6 {
		t.Skip("the ARMv6 kernels have gates of their own")
	}
	sc := &scratch{}
	haar := func(n, k int) func() { return func() { tfHaar1L1(make([]int32, n), k) } }
	search := func(n, k int, x int32) func() {
		return func() { opPvqSearch(edgeFill([]int32{x}, n), make([]int32, n), k, n, sc) }
	}
	fir := func(n int) func() { return func() { celtFir5(make([]int16, n), make([]int16, 5), n) } }
	decimate := func(n, C int) func() { // the first output is formed apart
		x := [][]int32{make([]int32, 2*n), make([]int32, 2*n)}
		return func() { PitchDownsample(x[:C], n, C, 2) }
	}
	preemph := func(n, CC, upsample int) func() {
		return func() { CeltPreemphasis(make([]int16, n*CC), n, CC, upsample, 0) }
	}
	fold := func(overlap int) func() {
		l := &mode48000_960.mdct
		return func() {
			cltMDCTForward(l, make([]int32, 960+overlap), make([]int32, 960), make([]int16, overlap), overlap, 0, 1, sc)
		}
	}
	for _, c := range []struct {
		name   string
		kernel encoderKernel
		run    func()
		want   uint64
	}{
		{"haar1 of 8, stride 1", kernelTfHaar1L1, haar(8, 0), 1},
		{"haar1 of 8, stride 2", kernelTfHaar1L1, haar(8, 1), 1},
		{"haar1 of 8, stride 4", kernelTfHaar1L1, haar(8, 2), 1},
		{"haar1 of 12, stride 1", kernelTfHaar1L1, haar(12, 0), 0},
		{"haar1 of 32, stride 16", kernelTfHaar1L1, haar(32, 4), 0},
		{"PVQ search, N 7", kernelPvqSearch, search(7, 4, 1<<20), 0},
		{"PVQ search, N 8, K 1", kernelPvqSearch, search(8, 1, 1<<20), 1},
		{"PVQ search, N 8, K 128", kernelPvqSearch, search(8, 128, 1<<20), 1},
		{"PVQ search, N 8, K 8, silence", kernelPvqSearch, search(8, 8, 0), 0},
		{"whitening filter of 33", kernelCeltFir5, fir(33), 1},
		{"decimation to 15", kernelDecimate2, decimate(16, 1), 0},
		{"decimation to 16", kernelDecimate2, decimate(17, 1), 1},
		{"decimation of two channels to 16", kernelDecimate2, decimate(17, 2), 2},
		{"pre-emphasis of 8", kernelPreemphasis, preemph(8, 1, 1), 0},
		{"pre-emphasis of 9", kernelPreemphasis, preemph(9, 1, 1), 1},
		{"pre-emphasis of 9, two channels", kernelPreemphasis, preemph(9, 2, 1), 1},
		{"pre-emphasis at 24 kHz", kernelPreemphasis, preemph(32, 1, 2), 0},
		{"MDCT fold, overlap 8", kernelMDCTFold, fold(8), 0},
		{"MDCT fold, overlap 20", kernelMDCTFold, fold(20), 0},
		{"MDCT fold, overlap 16", kernelMDCTFold, fold(16), 1},
	} {
		want := c.want
		if !cpu.X86.AVX2 && !cpu.ARM64.NEON {
			want = 0
		}
		before := encoderKernelDispatches[c.kernel].Load()
		c.run()
		if got := encoderKernelDispatches[c.kernel].Load() - before; got != want {
			t.Errorf("%s: the kernel ran %d times, want %d (cpu.Info() = %q)", c.name, got, want, cpu.Info())
		}
	}
}
