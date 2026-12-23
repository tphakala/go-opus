package celt

import (
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/tphakala/simd/i32"

	"github.com/tphakala/go-opus/internal/fixedmath"
)

// TestResamplingFactor pins resampling_factor (celt/celt.c:62). The value is the
// encoder's st->upsample and the decoder's st->downsample, i.e. the integer ratio
// between the 48 kHz CELT mode and the rate the caller runs at. The differential
// test TestCeltResamplingFactorMatchesC asserts these same numbers against the C;
// this one keeps the table honest in the default (no-cgo) test job.
func TestResamplingFactor(t *testing.T) {
	cases := map[int32]int{
		48000: 1,
		24000: 2,
		16000: 3,
		12000: 4,
		8000:  6,
		// Everything else is 0, which is what the C returns once celt_assert is
		// compiled out (the frozen config has no ENABLE_ASSERTIONS). 96000 is
		// ENABLE_QEXT-only and therefore unsupported here.
		0:      0,
		44100:  0,
		32000:  0,
		96000:  0,
		-48000: 0,
	}
	for rate, want := range cases {
		if got := ResamplingFactor(rate); got != want {
			t.Errorf("ResamplingFactor(%d) = %d, want %d", rate, got, want)
		}
	}
}

// TestNewEncoderRateDomain is the CELT half of the CP10 invariant: THE API MUST
// NEVER ACCEPT A SAMPLE RATE IT CANNOT ENCODE. A rate resampling_factor returns 0
// for would leave st.upsample == 0, and celt_preemphasis (celt_encoder.c:583)
// divides N by it. In the C that is an assertion the frozen build compiles out,
// leaving a division by zero; here the constructor refuses.
func TestNewEncoderRateDomain(t *testing.T) {
	for _, fs := range []int32{8000, 12000, 16000, 24000, 48000} {
		st := NewEncoder(fs, 2)
		if st == nil {
			t.Fatalf("NewEncoder(%d, 2) = nil, want an encoder", fs)
		}
		if got, want := st.upsample, ResamplingFactor(fs); got != want {
			t.Errorf("NewEncoder(%d, 2).upsample = %d, want %d", fs, got, want)
		}
	}
	for _, fs := range []int32{0, 1, 32000, 44100, 96000, -48000} {
		if st := NewEncoder(fs, 2); st != nil {
			t.Errorf("NewEncoder(%d, 2) = %p, want nil (resampling_factor = 0)", fs, st)
		}
	}
	// The channel check is unchanged by CP10 and must still hold at every rate.
	for _, ch := range []int{0, 3, -1} {
		if st := NewEncoder(48000, ch); st != nil {
			t.Errorf("NewEncoder(48000, %d) = %p, want nil", ch, st)
		}
	}
}

// TestToneLpcGolden pins the window and the lags of the three correlations in toneLpc.
// The wanted coefficients are those of the C loop. The refc test
// TestCeltencToneDetectMatchesC needs libopus, so it does not run on 386 or 32-bit ARM.
// The second half reaches the same delay the way toneDetect does, through delays 1 and 2
// on one toneCorr, and pins the sums carried over from the shorter delays.
func TestToneLpcGolden(t *testing.T) {
	x := make([]int16, 243)
	for i, v := range randI32(1, len(x)) {
		x[i] = int16(v >> 22)
	}
	var lpc [2]int32
	want := [2]int32{-35200167, -21518558}
	if fail := toneLpc(x, len(x), 4, lpc[:], new(toneCorr)); fail != 0 || lpc != want {
		t.Errorf("toneLpc = %d, lpc %v, want 0, lpc %v", fail, lpc, want)
	}
	var corr toneCorr
	toneLpc(x, len(x), 1, lpc[:], &corr)
	toneLpc(x, len(x), 2, lpc[:], &corr)
	if fail := toneLpc(x, len(x), 4, lpc[:], &corr); fail != 0 || lpc != want {
		t.Errorf("toneLpc after delays 1 and 2 = %d, lpc %v, want 0, lpc %v", fail, lpc, want)
	}
}

// sumAbsShiftedGeneric is the loop of l1_metric (celt_encoder.c:650) with its shift as a
// parameter, the scalar reference for i32.SumAbsShifted, which l1_metric, run_prefilter and
// the scan before the inverse MDCT call, and for the tf kernels.
func sumAbsShiftedGeneric(x []int32, shift int) int32 {
	var sum int32
	for _, v := range x {
		sum = fixedmath.ADD32(sum, fixedmath.ABS32(fixedmath.SHR32(v, shift)))
	}
	return sum
}

// TestSumAbsShiftedMatchesScalar compares i32.SumAbsShifted with the C expression at every
// length up to 200 and at the shifts of its callers. Full-range input tells an absolute value
// taken before the shift, or narrowed to 16 bits, from the right one.
func TestSumAbsShiftedMatchesScalar(t *testing.T) {
	r := rand.New(rand.NewSource(0x3e))
	const maxLen = 200
	edges := edgeFill([]int32{math.MinInt32, math.MaxInt32, 0, -1, 1, -2048, 2047}, maxLen)
	for n := range maxLen + 1 {
		for _, x := range [][]int32{fillRandI32(r, n), edges[:n]} {
			for _, shift := range []int{normShift - 14, 11, 12} {
				if got, want := i32.SumAbsShifted(x, shift), sumAbsShiftedGeneric(x, shift); got != want {
					t.Fatalf("shift %d: %d, want %d\nx = %v", shift, got, want, x)
				}
			}
		}
	}
}

// checkPitchDecimate2 compares the factor 2 path of pitchDownsample, which decimate2 and its
// kernels are part of, with the C loop that any other factor takes: factor 4 reads the same
// samples from an input with a zero inserted after each one. x holds one or two channels.
func checkPitchDecimate2(t *testing.T, x [][]int32) {
	t.Helper()
	n := len(x[0]) / 2
	x4 := make([][]int32, len(x))
	for c := range x {
		x4[c] = make([]int32, 4*n)
		for i, v := range x[c][:2*n] {
			x4[c][2*i] = v
		}
	}
	want := PitchDownsample(x4, n, len(x), 4)
	// Pooled in the codec, so what an earlier frame left in it must not show.
	got := slices.Repeat([]int16{0x5AD}, n)
	pitchDownsample(x, got, n, len(x), 2, &scratch{})
	if !slices.Equal(got, want) {
		t.Fatalf("%d outputs, %d channels, factor 2:\n got %v\nwant %v", n, len(x), got, want)
	}
}

// TestPitchDecimate2MatchesGeneralLoop goes from 2^8 to full scale, which are shifts of 0 to
// 21, and over the lengths around the blocks of the kernels.
func TestPitchDecimate2MatchesGeneralLoop(t *testing.T) {
	r := rand.New(rand.NewSource(0x3c))
	for n := 5; n <= 70; n++ { // the whitening needs 5
		for bits := 8; bits <= 32; bits++ {
			x := [][]int32{fillRandI32(r, 2*n), fillRandI32(r, 2*n)}
			for c := range x {
				for i := range x[c] {
					x[c][i] >>= 32 - bits
				}
			}
			checkPitchDecimate2(t, x)
			checkPitchDecimate2(t, x[:1])
		}
	}
}

func FuzzDecimate2Kernel(f *testing.F) {
	f.Add(fuzzBand(70), uint8(0))
	f.Add(fuzzBand(280), uint8(12))
	f.Fuzz(func(t *testing.T, data []byte, shift uint8) {
		v := fuzzI32(data, 4*160, shift)
		n := len(v) / 4
		if n < 5 {
			return
		}
		checkPitchDecimate2(t, [][]int32{v[:2*n], v[2*n : 4*n]})
	})
}

// TestPitchDownsample2MatchesPitchDownsample pins the seam: the sample at the start of the
// second piece takes its left neighbour from the first. The bit widths of the two pieces
// differ both ways round, so that a scale taken from one of them alone fails. The sizes are
// the frame lengths of the 48 kHz encoder.
func TestPitchDownsample2MatchesPitchDownsample(t *testing.T) {
	const na = combfilterMaxperiod
	for _, nb := range []int{120, 240, 480, 960} {
		for _, bits := range [][2]uint{{8, 8}, {20, 30}, {30, 20}, {32, 32}} {
			x := randI32(int64(nb), na+nb)
			for i := range x {
				x[i] >>= 32 - bits[min(i/na, 1)]
			}
			got := make([]int16, (na+nb)/2)
			pitchDownsample2(x[:na], x[na:], got, &scratch{})
			if want := PitchDownsample([][]int32{x}, len(got), 1, 2); !slices.Equal(got, want) {
				t.Errorf("nb %d, %d bits: pieces and whole differ", nb, bits)
			}
		}
	}
}

// TestRunPrefilterMemoryWithoutFilter pins what a frame without a filter leaves behind: in
// is unchanged past the overlap, and prefilterMem is the end of the history and the new
// samples. runPrefilter does not fill pre for such a frame, so memory taken from pre would
// be stale. No encode has an N above the maximum period, which takes a branch of its own.
func TestRunPrefilterMemoryWithoutFilter(t *testing.T) {
	const overlap = 120
	for _, cc := range []int{1, 2} {
		for _, n := range []int{120, 960, combfilterMaxperiod + 6} {
			st := NewEncoder(48000, cc)
			mem := randI32(1, cc*combfilterMaxperiod)
			in := randI32(2, cc*(n+overlap))
			var want []int32
			for c := range cc {
				h := slices.Concat(mem[c*combfilterMaxperiod:][:combfilterMaxperiod], in[c*(n+overlap)+overlap:][:n])
				want = append(want, h[n:]...)
			}
			wantIn := slices.Clone(in)
			for c := range cc {
				clear(wantIn[c*(n+overlap):][:overlap])
			}
			var pitch, qgain int
			var gain int16
			st.runPrefilter(in, mem, cc, n, 0, &pitch, &gain, &qgain, 0, 0, 0, 100, 0, 0)
			if !slices.Equal(mem, want) {
				t.Errorf("channels %d, N %d: prefilterMem is not the end of the unfiltered input", cc, n)
			}
			if !slices.Equal(in, wantIn) {
				t.Errorf("channels %d, N %d: in changed without a filter", cc, n)
			}
		}
	}
}

// TestNormalizeToneInputMatchesScalar compares normalizeToneInput with the C expression at
// amplitudes over the whole int16 range, so that a wrong shift in the energy sum changes the
// scale. An error there leaves the packets of ordinary signals alone.
func TestNormalizeToneInputMatchesScalar(t *testing.T) {
	const n = 960
	for amp := int32(1); amp <= math.MaxInt16; amp += amp/4 + 1 {
		x := make([]int16, n)
		for i, v := range randI32(int64(amp), n) {
			x[i] = int16(v % (amp + 1))
		}
		energy := int32(n) + celtInnerProdShiftedGeneric(x, 0, x, 0, n, 10)
		want := slices.Clone(x)
		if shift := 5 - (28-fixedmath.Celt_ilog2(energy))/2; shift > 0 {
			for i, v := range x {
				want[i] = int16(fixedmath.PSHR32(int32(v), shift))
			}
		}
		if normalizeToneInput(x, n); !slices.Equal(x, want) {
			t.Errorf("amplitude %d: wrong scale", amp)
		}
	}
}
