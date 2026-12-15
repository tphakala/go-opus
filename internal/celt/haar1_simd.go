package celt

import (
	"math/bits"

	"github.com/tphakala/simd/i32"

	"github.com/tphakala/go-opus/internal/fixedmath"
)

// haar1 is the CELT Hadamard/Haar step (bands.c:623), the SIMD-backed form of
// haar1Generic (haar1_ref.go). The per-element 1/sqrt(2) scale is the expensive
// part (a 32x32 -> Q31 multiply run twice per pair); it is hoisted out of the
// comb loop into a single vectorized i32.ScaleQ31 pass over the whole touched
// region. The wrapping add/sub butterfly then runs per comb in Go: an unrolled
// loop for each of the strides 1, 2 and 4, and a general loop for any other
// stride. Production uses strides 1, 2, 4 and 8: tf_analysis and the recombine
// loops pass 1<<k with k <= 3, and the time-division loops pass at most 8 blocks.
//
// Bit-exactness. i32.ScaleQ31 computes int32(int64(a[i]) * int64(k) >> 31), the
// integer MULT32_32_Q31: a truncating (arithmetic, no rounding) Q31 multiply
// that wraps in int32, identical to fixedmath.MULT32_32_Q31 for every input (the
// multiply is commutative, so scaling by sqrt2Inv31 on either operand is the
// same value). ScaleQ31 documents exact element-for-element aliasing, so the
// in-place dst==src scale is defined. Scaling every touched element up front and
// combining afterwards yields the same values as haar1Generic's interleaved
// order, because the scale is elementwise and carries no dependency into the
// add/sub. The differential proof over the (N0, stride) matrix, the int32
// wrapping edges, and fuzz is TestHaar1SIMDMatchesScalar / TestHaar1SIMDExtremes
// / FuzzHaar1 in haar1_simd_test.go.
func haar1(X []int32, N0, stride int) {
	m := N0 >> 1
	// stride<=0 or m<=0 makes the original double loop empty; touch nothing.
	if stride <= 0 || m <= 0 {
		return
	}
	// haar1 only ever reaches the first m*stride*2 elements of X (m combs, each
	// 2*stride wide); the exact-bound reslice is also what ScaleQ31 scales. The
	// third index bounds the region by len(X), so a short X panics here, before
	// ScaleQ31 writes anything, instead of being written past its length.
	// m*stride*2 can overflow int for an absurd N0 or stride and wrap into
	// range, so the region is first checked on the double-width product, as
	// holdsStrided (mdct.go) does.
	if hi, lo := bits.Mul(uint(m), uint(stride)); hi != 0 || lo > uint(len(X))/2 {
		panic("celt: haar1 region exceeds len(X)")
	}
	rest := X[: m*stride*2 : len(X)]
	// One contiguous pass scales every even and odd sample by sqrt2Inv31 in
	// place, amortizing the one expensive op (the Q31 multiply) across the
	// buffer and reaching the vector kernel once.
	i32.ScaleQ31(rest, rest, sqrt2Inv31)
	switch stride {
	case 1:
		haar1Stride1(rest)
		return
	case 2:
		haar1Stride2(rest)
		return
	case 4:
		haar1Stride4(rest)
		return
	}
	// Stride 8, and the strides that only tests use.
	for len(rest) >= 2*stride {
		evens := rest[:stride]
		odds := rest[stride:][:stride]
		for i := range evens {
			t1 := evens[i]
			t2 := odds[i]
			evens[i] = fixedmath.ADD32(t1, t2)
			odds[i] = fixedmath.SUB32(t1, t2)
		}
		rest = rest[2*stride:]
	}
}

// haar1Stride1, haar1Stride2 and haar1Stride4 are the scalar loop of haar1 unrolled
// for one comb width, so a comb costs one length check instead of two slices and an
// inner loop. Stride 1 indexes x because advancing the slice for every pair is slower.
func haar1Stride1(x []int32) {
	for i := 1; i < len(x); i += 2 {
		a, b := x[i-1], x[i]
		x[i-1], x[i] = a+b, a-b
	}
}

func haar1Stride2(x []int32) {
	for len(x) >= 4 {
		a, b, c, d := x[0], x[1], x[2], x[3]
		x[0], x[1], x[2], x[3] = a+c, b+d, a-c, b-d
		x = x[4:]
	}
}

func haar1Stride4(x []int32) {
	for len(x) >= 8 {
		a, b := x[0], x[4]
		x[0], x[4] = a+b, a-b
		a, b = x[1], x[5]
		x[1], x[5] = a+b, a-b
		a, b = x[2], x[6]
		x[2], x[6] = a+b, a-b
		a, b = x[3], x[7]
		x[3], x[7] = a+b, a-b
		x = x[8:]
	}
}
