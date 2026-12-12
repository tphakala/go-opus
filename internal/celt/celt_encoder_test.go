package celt

import (
	"slices"
	"testing"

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
func TestToneLpcGolden(t *testing.T) {
	x := make([]int16, 243)
	for i, v := range randI32(1, len(x)) {
		x[i] = int16(v >> 22)
	}
	var lpc [2]int32
	fail := toneLpc(x, len(x), 4, lpc[:])
	if want := [2]int32{-35200167, -21518558}; fail != 0 || lpc != want {
		t.Errorf("toneLpc = %d, lpc %v, want 0, lpc %v", fail, lpc, want)
	}
}

// TestL1MetricMatchesScalar compares the branchless sum with the C expression. LM 0
// makes the bias term zero. Full-range input tells an absolute value taken before the
// shift, or narrowed to 16 bits, from the right one. tfAnalysis passes a buffer that is
// longer than most bands, so the window ends before the buffer does.
func TestL1MetricMatchesScalar(t *testing.T) {
	const n = 160
	x := randI32(1, n+16)
	var want int32
	for _, v := range x[:n] {
		want += fixedmath.ABS32(fixedmath.SHR32(v, normShift-14))
	}
	if got := l1Metric(x, n, 0, 0); got != want {
		t.Errorf("l1Metric = %d, want %d", got, want)
	}
}

// TestPitchDecimate2MatchesGeneralLoop compares the factor 2 path of pitchDownsample
// with the C loop that any other factor takes: factor 4 reads the same samples from an
// input with a zero inserted after each one.
func TestPitchDecimate2MatchesGeneralLoop(t *testing.T) {
	const n = 64
	x2 := [][]int32{randI32(1, 2*n), randI32(2, 2*n)}
	x4 := [][]int32{make([]int32, 4*n), make([]int32, 4*n)}
	for c := range x2 {
		for i, v := range x2[c] {
			x4[c][2*i] = v
		}
	}
	got := PitchDownsample(x2, n, 2, 2)
	want := PitchDownsample(x4, n, 2, 4)
	if !slices.Equal(got, want) {
		t.Errorf("factor 2:\n got %v\nwant %v", got, want)
	}
}
