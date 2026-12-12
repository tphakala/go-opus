package celt

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

// vqBenchLCG fills dst with deterministic pseudo-random norm-domain samples. The
// values only need to exercise the rotation arithmetic, not be meaningful audio; the same seed feeds both sides of any A/B comparison.
func vqBenchLCG(dst []int32, seed uint32) {
	s := seed
	for i := range dst {
		s = s*1664525 + 1013904223
		// int16-range magnitude shifted up into the celt_norm (int32) domain.
		dst[i] = int32(int16(s>>17)) << 8
	}
}

// BenchmarkOpPvqSearch pins the greedy PVQ pulse search (opPvqSearch, the top
// scalar consumer of the encode path) over (N,K) shapes the 48 kHz encoder uses: N 6
// to 11 carry most of a mono encode, 16 and 32 a stereo one, and 176 is the widest
// band. Shapes with K > N>>1 also run the pre-search projection.
//
// Each shape cycles through pvqBenchBands different unit-norm bands. With one repeated
// band the branch predictor learns which elements update the running best, and a loop
// that branches on it then looks faster than one that does not, the opposite of what a
// real encode shows. An i7-1260P still learns 64 bands, and 256 in part. opPvqSearch
// changes X in place, so each call gets a fresh copy.
func BenchmarkOpPvqSearch(b *testing.B) {
	shapes := []struct{ N, K int }{
		{6, 20}, {8, 12}, {9, 10}, {11, 14}, {16, 6}, {32, 7}, {176, 4},
	}
	for _, sh := range shapes {
		src := pvqBenchInput(sh.N)
		X := make([]int32, sh.N)
		iy := make([]int32, sh.N)
		sc := &scratch{}
		b.Run(fmt.Sprintf("N%d/K%d", sh.N, sh.K), func(b *testing.B) {
			// Grow the pooled scratch outside the timed loop, so that its one-time
			// allocation does not show up in B/op.
			copy(X, src)
			opPvqSearch(X, iy, sh.K, sh.N, sc)
			b.ReportAllocs()
			band := 0
			for b.Loop() {
				copy(X, src[band*sh.N:][:sh.N])
				opPvqSearch(X, iy, sh.K, sh.N, sc)
				if band++; band == pvqBenchBands {
					band = 0
				}
			}
		})
	}
}

const pvqBenchBands = 1024

// pvqBenchInput returns pvqBenchBands pseudo-random bands of n samples, each scaled to
// unit norm (2^normShift), back to back.
func pvqBenchInput(n int) []int32 {
	r := rand.New(rand.NewSource(1))
	src := make([]int32, pvqBenchBands*n)
	band := make([]float64, n)
	for i := range pvqBenchBands {
		var energy float64
		for j := range band {
			band[j] = r.NormFloat64()
			energy += band[j] * band[j]
		}
		scale := float64(int(1)<<normShift) / math.Sqrt(energy)
		for j, v := range band {
			src[i*n+j] = int32(v * scale)
		}
	}
	return src
}

// BenchmarkExpRotation pins the spread rotation (expRotation, whose expRotation1
// inner passes are the second scalar flat consumer of the encode path) in both
// the forward (dir<0) and inverse (dir>0) directions. expRotation mutates X, so
// it runs on a fresh copy of the seeded source each iteration.
//
// The shapes cover both dispatch paths that reach the specialized stride-1 pass:
//   - Single-pass (length < 8*stride, so stride2 == 0): only expRotation1Stride1
//     runs, isolating the kernel this benchmark exists to measure. The B4 shapes
//     land here; N8/B4 gives a per-block length of 2, which exercises the
//     backward-skip / boundary-flush tail of expRotation1Stride1.
//   - Two-pass (length >= 8*stride): the wide stride2 expRotation1 pass runs
//     first, then expRotation1Stride1.
func BenchmarkExpRotation(b *testing.B) {
	shapes := []struct {
		N, B, K, spread, dir int
	}{
		{8, 4, 2, spreadNormal, -1},   // single-pass, per-block length 2 (tail)
		{16, 4, 2, spreadNormal, -1},  // single-pass, per-block length 4
		{16, 1, 2, spreadNormal, -1},  // two-pass
		{24, 1, 3, spreadNormal, -1},  // two-pass
		{48, 1, 6, spreadNormal, -1},  // two-pass
		{88, 2, 10, spreadNormal, -1}, // two-pass
		{176, 1, 20, spreadNormal, -1},
		{48, 1, 6, spreadNormal, 1}, // two-pass, inverse direction
	}
	for _, sh := range shapes {
		src := make([]int32, sh.N)
		vqBenchLCG(src, 0x85EBCA6B^uint32(sh.N<<8|sh.B))
		X := make([]int32, sh.N)
		dir := "fwd"
		if sh.dir > 0 {
			dir = "inv"
		}
		b.Run(fmt.Sprintf("N%d/B%d/%s", sh.N, sh.B, dir), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				copy(X, src)
				expRotation(X, sh.N, sh.dir, sh.B, sh.K, sh.spread)
			}
		})
	}
}
