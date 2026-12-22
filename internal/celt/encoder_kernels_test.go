package celt

import (
	"math"
	"math/rand"
	"slices"
	"testing"
)

// Tests of the encoder kernels that more than one architecture has, against references that
// no kernel backs. dispatch_count_test.go shows which of them ran.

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
