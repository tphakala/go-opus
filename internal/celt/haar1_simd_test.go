package celt

import (
	"fmt"
	"math"
	"math/bits"
	"math/rand"
	"slices"
	"testing"
)

// haar1TouchLen is the number of X elements haar1 reads and writes for a given
// (N0, stride): m combs, each 2*stride wide, m = N0>>1.
func haar1TouchLen(N0, stride int) int {
	m := N0 >> 1
	if stride <= 0 || m <= 0 {
		return 0
	}
	return m * stride * 2
}

// runHaar1Pair runs the scalar reference and the library-backed haar1 on two
// copies of the same buffer and reports the first divergence. The buffer carries
// slack past the touched region so a stray write past m*stride*2 is caught too:
// slices.Equal compares the whole buffer, slack included.
func runHaar1Pair(t *testing.T, src []int32, N0, stride int) {
	t.Helper()
	a := append([]int32(nil), src...)
	b := append([]int32(nil), src...)
	haar1Generic(a, N0, stride)
	haar1(b, N0, stride)
	if !slices.Equal(a, b) {
		t.Fatalf("haar1 mismatch N0=%d stride=%d len=%d:\n scalar=%v\n simd  =%v", N0, stride, len(src), a, b)
	}
}

func TestHaar1SIMDMatchesScalar(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	strides := []int{-1, 0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 30}
	n0s := []int{0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 30, 32, 64, 120, 176, 240}
	for _, stride := range strides {
		for _, N0 := range n0s {
			total := haar1TouchLen(N0, stride) + 8 // + slack to catch overwrites
			for trial := 0; trial < 4; trial++ {
				runHaar1Pair(t, fillRandI32(r, total), N0, stride)
			}
		}
	}
}

// TestHaar1SIMDExtremes exercises the int32 wrapping edges: the scale product and
// the add/sub can both wrap, and MinInt32 has no positive counterpart.
func TestHaar1SIMDExtremes(t *testing.T) {
	edges := []int32{math.MinInt32, math.MinInt32 + 1, -1, 0, 1, math.MaxInt32 - 1, math.MaxInt32}
	cases := []struct{ N0, stride int }{
		{2, 1}, {4, 1}, {4, 2}, {8, 2}, {16, 4}, {64, 8},
	}
	for _, c := range cases {
		n := haar1TouchLen(c.N0, c.stride) + 4
		// Every-edge buffer.
		runHaar1Pair(t, edgeFill(edges, n), c.N0, c.stride)
		// Alternating min/max to stress sum/difference overflow.
		runHaar1Pair(t, altMinMax(n), c.N0, c.stride)
	}
}

// TestHaar1ShortSlicePanics checks that haar1 and haar1Generic bound the touched
// region by len(X), not cap(X): an X one element short must panic before writing
// anything, and an exact fit must not panic or write into spare capacity. Each
// stride takes its own loop in haar1, and the odd N0 makes the bound
// (N0>>1)*stride*2 differ from N0*stride. The sentinel is nonzero, so any write of
// the transform changes it. Shapes whose region overflows int must panic too.
func TestHaar1ShortSlicePanics(t *testing.T) {
	const N0, sentinel = 17, 1 << 20
	fns := []struct {
		name string
		fn   func([]int32, int, int)
	}{{"haar1", haar1}, {"haar1Generic", haar1Generic}}
	for _, f := range fns {
		for _, stride := range []int{1, 2, 4, 8} {
			need := haar1TouchLen(N0, stride)
			backing := make([]int32, need+8)
			for _, n := range []int{need - 1, need} {
				wantPanic := n < need
				for i := range backing {
					backing[i] = sentinel
				}
				panicked := func() (p bool) {
					defer func() { p = recover() != nil }()
					f.fn(backing[:n], N0, stride)
					return false
				}()
				if panicked != wantPanic {
					t.Errorf("%s stride=%d len=%d cap=%d: panic=%v, want %v", f.name, stride, n, cap(backing), panicked, wantPanic)
				}
				// A panic must come before any write; an exact fit writes only X.
				untouched := n
				if wantPanic {
					untouched = 0
				}
				for i := untouched; i < len(backing); i++ {
					if backing[i] != sentinel {
						t.Errorf("%s stride=%d len=%d: backing[%d] written (%d)", f.name, stride, n, i, backing[i])
						break
					}
				}
			}
		}
		// Shapes whose region m*stride*2 overflows int and wraps into range: the
		// first wraps to 4 with the product below 2^W (the low word check), the
		// second has a product of exactly 2^W (the high word check) and wraps to 0.
		// Both must panic before writing anything.
		for _, sh := range []struct{ N0, stride int }{
			{4, 1<<(bits.UintSize-2) + 1},
			{1 << (bits.UintSize/2 + 1), 1 << (bits.UintSize / 2)},
		} {
			backing := make([]int32, 16)
			for i := range backing {
				backing[i] = sentinel
			}
			panicked := func() (p bool) {
				defer func() { p = recover() != nil }()
				f.fn(backing[:8], sh.N0, sh.stride)
				return false
			}()
			if !panicked {
				t.Errorf("%s N0=%d stride=%d: no panic for an overflowing region", f.name, sh.N0, sh.stride)
			}
			for i, v := range backing {
				if v != sentinel {
					t.Errorf("%s N0=%d stride=%d: backing[%d] written (%d)", f.name, sh.N0, sh.stride, i, v)
					break
				}
			}
		}
	}
}

func FuzzHaar1(f *testing.F) {
	f.Add(4, 2, int64(1))
	f.Add(2, 1, int64(7))
	f.Add(176, 8, int64(42))
	f.Fuzz(func(t *testing.T, N0, stride int, seed int64) {
		// Keep the allocation bounded; the interesting behaviour is in the
		// arithmetic, not in huge buffers.
		if stride < -4 || stride > 128 || N0 < -4 || N0 > 1024 {
			t.Skip()
		}
		total := haar1TouchLen(N0, stride) + 4
		r := rand.New(rand.NewSource(seed))
		runHaar1Pair(t, fillRandI32(r, total), N0, stride)
	})
}

func BenchmarkHaar1(b *testing.B) {
	// Representative (N0, stride) pairs from quant_all_bands haar1(X, N>>k, 1<<k)
	// and the TF analysis: stride grows and comb count shrinks as k rises.
	cases := []struct{ N0, stride int }{
		{960, 1}, {480, 2}, {240, 4}, {120, 8},
		{176, 1}, {176, 2}, {88, 4},
		// touch = 100 is not a multiple of the 8-wide SIMD width, so this shape
		// times the ScaleQ31 scalar remainder that the divisible-by-8 shapes skip.
		{100, 1},
	}
	for _, c := range cases {
		n := haar1TouchLen(c.N0, c.stride)
		if n == 0 {
			continue
		}
		seed := seqFillI32(n)
		b.Run(fmt.Sprintf("N%d_s%d/impl=scalar", c.N0, c.stride), func(b *testing.B) {
			buf := append([]int32(nil), seed...)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				haar1Generic(buf, c.N0, c.stride)
			}
		})
		b.Run(fmt.Sprintf("N%d_s%d/impl=simd", c.N0, c.stride), func(b *testing.B) {
			buf := append([]int32(nil), seed...)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				haar1(buf, c.N0, c.stride)
			}
		})
	}
}
