package celt

import (
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/tphakala/simd/i32"
)

func checkInnerProdNormShift(t *testing.T, x, y []int32, length int) {
	t.Helper()
	got, want := celtInnerProdNormShift(x, y, length), celtInnerProdNormShiftGeneric(x, y, length)
	if got != want {
		t.Fatalf("length %d: got %d, want %d\nx = %v\ny = %v", length, got, want, x, y)
	}
}

func TestCeltInnerProdNormShiftMatchesScalar(t *testing.T) {
	r := rand.New(rand.NewSource(0x39))
	// The operands are longer than any length, so a kernel that runs past it differs.
	const maxLen, slack = 200, 8
	// Offset by one, MinInt32 meets MaxInt32.
	edges := edgeFill([]int32{math.MinInt32, math.MaxInt32, 0, -1, 1, -1024, 1023}, maxLen+slack+1)
	for length := -1; length <= maxLen; length++ {
		x, y := fillRandI32(r, maxLen+slack), fillRandI32(r, maxLen+slack)
		checkInnerProdNormShift(t, x, y, length)
		checkInnerProdNormShift(t, edges, edges[1:], length)
		checkInnerProdNormShift(t, edges, edges, length)
	}
}

// TestCeltInnerProdNormShiftShortOperandPanics checks that an operand without room for
// length values panics: i32.DotProduct alone would sum over the shorter operand.
func TestCeltInnerProdNormShiftShortOperandPanics(t *testing.T) {
	const n = 16
	full, short := make([]int32, n), make([]int32, n-1)
	if !panics(func() { celtInnerProdNormShift(short, full, n) }) {
		t.Error("short x: no panic")
	}
	if !panics(func() { celtInnerProdNormShift(full, short, n) }) {
		t.Error("short y: no panic")
	}
}

func FuzzCeltInnerProdNormShift(f *testing.F) {
	f.Add(fuzzBand(16), uint8(0), uint8(0))
	f.Add(fuzzBand(96), uint8(0), uint8(9))
	f.Fuzz(func(t *testing.T, data []byte, shiftX, shiftY uint8) {
		n := min(len(data)/8, 176)
		checkInnerProdNormShift(t, fuzzI32(data, n, shiftX), fuzzI32(data[4*n:], n, shiftY), n)
	})
}

// normSlack is the number of values behind the band in the buffers of the checks below,
// so that a kernel that runs past the band differs.
const normSlack = 8

// checkNormScaledown compares normScaledown with its C loop on the first n values of x,
// which has normSlack more.
func checkNormScaledown(t *testing.T, x []int32, n, shift int) {
	t.Helper()
	got, want := slices.Clone(x), slices.Clone(x)
	normScaledown(got, n, shift)
	normScaledownGeneric(want, n, shift)
	if !slices.Equal(got, want) {
		t.Fatalf("normScaledown of %d, shift %d:\ngot  %v\nwant %v", n, shift, got, want)
	}
}

// checkNormScaleup compares i32.ShiftLeft, which expRotation and RenormaliseVector call for
// norm_scaleup, with the C loop on the first n values of x, which has normSlack more.
func checkNormScaleup(t *testing.T, x []int32, n, shift int) {
	t.Helper()
	got, want := slices.Clone(x), slices.Clone(x)
	i32.ShiftLeft(got[:n], got[:n], shift)
	normScaleupGeneric(want, n, shift)
	if !slices.Equal(got, want) {
		t.Fatalf("ShiftLeft of %d by %d:\ngot  %v\nwant %v", n, shift, got, want)
	}
}

// checkFoldScale compares i32.ScaleQ15, which quantBand calls for the folding scale, with
// the C loop on the first n values of x, which has normSlack more.
func checkFoldScale(t *testing.T, x []int32, n int, k int16) {
	t.Helper()
	got, want := sentinelBuf(len(x)), sentinelBuf(len(x))
	i32.ScaleQ15(got[:n], x[:n], k)
	foldScaleGeneric(want, x, n, k)
	if !slices.Equal(got, want) {
		t.Fatalf("ScaleQ15 of %d by %d:\ngot  %v\nwant %v", n, k, got, want)
	}
}

// checkResidual compares normaliseResidual with its C loop on the first n values of iy, which
// has normSlack more.
func checkResidual(t *testing.T, iy []int32, n int, ryy, gain int32) {
	t.Helper()
	got, want := sentinelBuf(len(iy)), sentinelBuf(len(iy))
	normaliseResidual(iy, got, n, ryy, gain)
	normaliseResidualGeneric(iy, want, n, ryy, gain)
	if !slices.Equal(got, want) {
		t.Fatalf("normaliseResidual of %d, ryy %d, gain %d, iy %v:\ngot  %v\nwant %v", n, ryy, gain, iy, got, want)
	}
}

// TestNormaliseResidualMatchesScalar runs the check at every length up to 200 and at every
// shift: ryy runs from one pulse to 128 pulses on one value.
func TestNormaliseResidualMatchesScalar(t *testing.T) {
	r := rand.New(rand.NewSource(0x41))
	const maxLen = 200
	random := fillRandI32(r, maxLen+normSlack)
	for i := range random {
		random[i] >>= 24 // -128 to 127
	}
	edges := edgeFill([]int32{128, -128, 0, 1, -1, 127, 3}, maxLen+normSlack)
	for n := range maxLen + 1 {
		for ryy := int32(1); ryy <= 128*128; ryy *= 2 {
			for _, gain := range []int32{q31one, sqrt2Inv31, 1} {
				checkResidual(t, random, n, ryy, gain)
				checkResidual(t, edges, n, ryy, gain)
			}
		}
	}
}

// checkSaturate compares i32.Clamp at the bounds of celtSynthesis with the C loop, in place on
// the first n values of x, which has normSlack more. TestSynthesisSaturates covers the call.
func checkSaturate(t *testing.T, x []int32, n int) {
	t.Helper()
	got, want := slices.Clone(x), slices.Clone(x)
	i32.Clamp(got[:n], got[:n], -sigSat, sigSat)
	saturateGeneric(want[:n])
	if !slices.Equal(got, want) {
		t.Fatalf("Clamp of %d:\ngot  %v\nwant %v", n, got, want)
	}
}

// TestSynthesisSaturates runs celtSynthesis on 20 ms frames so loud that the inverse MDCT
// passes +-sigSat, for every pair of stream and output channels (C and CC) and for one long and
// eight short blocks, and compares it with the frozen inverse MDCT and saturateGeneric. Only the
// N samples of the frame are limited: the overlap behind them is not finished yet.
func TestSynthesisSaturates(t *testing.T) {
	m := &mode48000_960
	r := rand.New(rand.NewSource(0x40))
	const N, LM = 960, 3
	X := fillRandI32(r, 2*N)
	for i := range X {
		X[i] >>= 31 - normShift
	}
	bandE := edgeFill([]int32{12 << dbShift}, 2*m.nbEBands)
	for _, tc := range []struct{ C, CC, isTransient int }{
		{1, 1, 0}, {2, 2, 0}, {1, 2, 0}, {2, 1, 0},
		{1, 1, 1}, {2, 2, 1}, {1, 2, 1}, {2, 1, 1},
	} {
		outSyn := [][]int32{make([]int32, N+m.overlap), make([]int32, N+m.overlap)}[:tc.CC]
		celtSynthesis(m, X, outSyn, bandE, 0, m.nbEBands, tc.C, tc.CC, tc.isTransient, LM, 1, 0, &scratch{})

		freq := [][]int32{make([]int32, N), make([]int32, N)}[:tc.C]
		for c := range freq {
			denormaliseBands(m, X[c*N:], freq[c], bandE[c*m.nbEBands:], 0, m.nbEBands, 1<<LM, 1, 0)
		}
		if tc.C > tc.CC {
			for i := range freq[0] {
				freq[0][i] = freq[0][i]>>1 + freq[1][i]>>1
			}
		}
		B, shift := 1, 0
		if tc.isTransient != 0 {
			B, shift = 1<<LM, LM
		}
		for c, got := range outSyn {
			want := make([]int32, N+m.overlap)
			for b := range B {
				inverseMDCTRef(m, freq[min(c, tc.C-1)][b:], want[N/B*b:], shift, B)
			}
			last := want[N-N/B : N]
			if slices.Max(last) <= sigSat || slices.Min(last) >= -sigSat || slices.Max(want[N:]) <= sigSat {
				t.Fatalf("%+v, channel %d: the last block does not pass sigSat at both ends and in the overlap", tc, c)
			}
			saturateGeneric(want[:N])
			if i := firstDiff(got, want); i >= 0 {
				t.Fatalf("%+v, channel %d: out[%d] = %d, want %d", tc, c, i, got[i], want[i])
			}
		}
	}
}

// TestNormScalesMatchScalar runs the four checks at every length up to 200. The call in
// quantBand itself is covered by TestGoldenPackets (opus) for its values and by
// TestShortSlicePanics for its bound.
func TestNormScalesMatchScalar(t *testing.T) {
	r := rand.New(rand.NewSource(0x3b))
	const maxLen = 200
	edges := edgeFill([]int32{math.MinInt32, math.MaxInt32, 0, -1, 1, -512, 511,
		sigSat, sigSat + 1, -sigSat, -sigSat - 1}, maxLen+normSlack)
	for n := range maxLen + 1 {
		for _, x := range [][]int32{fillRandI32(r, maxLen+normSlack), edges} {
			for _, shift := range []int{-1, 1, normShift - 14, 12} {
				checkNormScaledown(t, x, n, shift)
			}
			checkNormScaleup(t, x, n, normShift-14)
			checkSaturate(t, x, n)
			for _, k := range []int16{math.MinInt16, -1, 23170, math.MaxInt16} {
				checkFoldScale(t, x, n, k)
			}
		}
	}
}

func FuzzNormScales(f *testing.F) {
	f.Add(fuzzBand(16), uint8(0), uint8(normShift-14), int16(16384))
	f.Add(fuzzBand(176), uint8(5), uint8(1), int16(-23170))
	f.Fuzz(func(t *testing.T, data []byte, shiftX, shift uint8, k int16) {
		band := fuzzI32(data, 200, shiftX)
		x := sentinelBuf(len(band) + normSlack)
		copy(x, band)
		checkNormScaledown(t, x, len(band), int(shift%32))
		checkNormScaleup(t, x, len(band), int(shift%32))
		checkFoldScale(t, x, len(band), k)
		checkSaturate(t, x, len(band))
		for i := range x {
			x[i] >>= 24 // -128 to 127 pulses
		}
		checkResidual(t, x, len(band), 1<<(shift%15), int32(k)<<16|0xFFFF)
	})
}
