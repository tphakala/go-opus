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

// TestNormScaledownMatchesScalar compares normScaledown with its C loop. The buffer is
// longer than any length, so a kernel that runs past it differs.
func TestNormScaledownMatchesScalar(t *testing.T) {
	r := rand.New(rand.NewSource(0x3b))
	const maxLen, slack = 200, 8
	edges := edgeFill([]int32{math.MinInt32, math.MaxInt32, 0, -1, 1, -512, 511}, maxLen+slack)
	for n := range maxLen + 1 {
		for _, x := range [][]int32{fillRandI32(r, maxLen+slack), edges} {
			for _, shift := range []int{-1, 1, normShift - 14, 12} {
				got, want := slices.Clone(x), slices.Clone(x)
				normScaledown(got, n, shift)
				normScaledownGeneric(want, n, shift)
				if !slices.Equal(got, want) {
					t.Fatalf("normScaledown of %d, shift %d:\ngot  %v\nwant %v", n, shift, got, want)
				}
			}
		}
	}
}

// TestFoldScaleQ15MatchesScalar compares i32.ScaleQ15, which quantBand calls for the folding
// scale, with the C loop. The output is longer than any length, so a kernel that runs past
// it differs. TestGoldenPackets (opus) covers the values of the call itself and
// TestShortSlicePanics its bound.
func TestFoldScaleQ15MatchesScalar(t *testing.T) {
	r := rand.New(rand.NewSource(0x3c))
	const maxLen, slack = 200, 8
	edges := edgeFill([]int32{math.MinInt32, math.MaxInt32, 0, -1, 1, -512, 511}, maxLen+slack)
	for n := range maxLen + 1 {
		for _, x := range [][]int32{fillRandI32(r, maxLen+slack), edges} {
			for _, k := range []int16{math.MinInt16, -1, 23170, math.MaxInt16} {
				got, want := sentinelBuf(maxLen+slack), sentinelBuf(maxLen+slack)
				i32.ScaleQ15(got[:n], x[:n], k)
				foldScaleGeneric(want, x, n, k)
				if !slices.Equal(got, want) {
					t.Fatalf("ScaleQ15 of %d by %d:\ngot  %v\nwant %v", n, k, got, want)
				}
			}
		}
	}
}
