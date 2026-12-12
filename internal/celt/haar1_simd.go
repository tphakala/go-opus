package celt

import (
	"github.com/tphakala/simd/i32"

	"github.com/tphakala/go-opus/internal/fixedmath"
)

// minHaar1ButterflyStride is the comb width from which haar1's add/sub butterfly
// runs through i32.Butterfly (via haar1WideButterfly). The library call beats a
// scalar loop only once a comb spans two or more vector blocks: at stride 16 it is
// about 17% faster on amd64 and 19% on arm64, at stride 8 it breaks even. Production
// never gets this far. It uses strides 1, 2, 4 and 8: tf_analysis and the recombine
// loops pass 1<<k with k <= 3, and the time-division loops pass at most 8 blocks.
const minHaar1ButterflyStride = 16

// haar1 is the CELT Hadamard/Haar step (bands.c:623), the SIMD-backed form of
// haar1Generic (haar1_ref.go). The per-element 1/sqrt(2) scale is the expensive
// part (a 32x32 -> Q31 multiply run twice per pair); it is hoisted out of the
// comb loop into a single vectorized i32.ScaleQ31 pass over the whole touched
// region. The wrapping add/sub butterfly then runs per comb through i32.Butterfly
// when the comb is wide enough to reach the vector kernel
// (stride >= minHaar1ButterflyStride) and stays scalar below that, with an unrolled
// loop for each of the strides 1, 2 and 4.
//
// Bit-exactness. i32.ScaleQ31 computes int32(int64(a[i]) * int64(k) >> 31), the
// integer MULT32_32_Q31: a truncating (arithmetic, no rounding) Q31 multiply
// that wraps in int32, identical to fixedmath.MULT32_32_Q31 for every input (the
// multiply is commutative, so scaling by sqrt2Inv31 on either operand is the
// same value). ScaleQ31 documents exact element-for-element aliasing, so the
// in-place dst==src scale is defined. Scaling every touched element up front and
// combining afterwards yields the same values as haar1Generic's interleaved
// order, because the scale is elementwise and carries no dependency into the
// add/sub. i32.Butterfly writes lo[i], hi[i] = lo[i]+hi[i], lo[i]-hi[i] with
// two's-complement wrapping int32 adds and subtracts, exactly ADD32/SUB32 per
// lane with no saturation, reading both lanes before writing either; evens and
// odds are the disjoint halves [0,stride) and [stride,2*stride) of one comb, so
// they satisfy i32.Butterfly's no-overlap contract and the stride only selects
// between implementations of the same arithmetic (a codegen choice, never a
// value change). The differential proof over the (N0, stride) matrix, the int32
// wrapping edges, and fuzz is TestHaar1SIMDMatchesScalar / TestHaar1SIMDExtremes
// / FuzzHaar1 in haar1_simd_test.go.
func haar1(X []int32, N0, stride int) {
	m := N0 >> 1
	// stride<=0 or m<=0 makes the original double loop empty; touch nothing.
	if stride <= 0 || m <= 0 {
		return
	}
	// haar1 only ever reaches the first m*stride*2 elements of X (m combs, each
	// 2*stride wide); the exact-bound reslice is also what ScaleQ31 scales.
	rest := X[:m*stride*2]
	// One contiguous pass scales every even and odd sample by sqrt2Inv31 in
	// place, amortizing the one expensive op (the Q31 multiply) across the
	// buffer and reaching the vector kernel once.
	i32.ScaleQ31(rest, rest, sqrt2Inv31)
	if stride >= minHaar1ButterflyStride {
		haar1WideButterfly(rest, stride)
		return
	}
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

// haar1WideButterfly runs the add/sub butterfly through i32.Butterfly once per
// comb over the already-scaled region rest, for strides at or above
// minHaar1ButterflyStride. It is kept out of line so that haar1 stays small; the
// per-comb halves rest[:stride] and rest[stride:][:stride] are the disjoint
// [0,stride) and [stride,2*stride) windows Butterfly requires, and its wrapping
// (lo+hi, lo-hi) is exactly the scalar ADD32/SUB32 lane for lane.
//
//go:noinline
func haar1WideButterfly(rest []int32, stride int) {
	observeHaar1Dispatch() // dispatch-observation hook, compiled out unless -tags dispatchcount
	for len(rest) >= 2*stride {
		i32.Butterfly(rest[:stride], rest[stride:][:stride])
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
