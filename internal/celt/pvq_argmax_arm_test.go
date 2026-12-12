//go:build linux && arm.6

package celt

import (
	"math"
	"math/rand"
	"slices"
	"testing"
)

// TestPvqArgmaxAsmBounds pins that the kernel searches the first min(len(X), len(y))
// elements and no more. The element right after them would win, so reading one too many
// changes the result.
func TestPvqArgmaxAsmBounds(t *testing.T) {
	const size = 9
	for n := range size {
		for m := range size {
			X, y := make([]int32, size), make([]int32, size)
			X[0], X[min(n, m)] = 1000, 20000
			if got := pvqArgmaxAsm(X[:n], y[:m], 0, 1, 1); got != 0 {
				t.Errorf("len(X)=%d len(y)=%d: got %d, want 0", n, m, got)
			}
		}
	}
	if got := pvqArgmaxAsm(nil, nil, 0, 1, 1); got != 0 {
		t.Errorf("nil operands: got %d, want 0", got)
	}
}

// TestOpPvqSearchAsmMatchesGo runs the whole search with the kernel on and off. The
// comparison with libopus does not run on 32-bit ARM, so this is what pins the kernel's
// call site.
func TestOpPvqSearchAsmMatchesGo(t *testing.T) {
	defer func(v bool) { hasPvqArgmaxAsm = v }(hasPvqArgmaxAsm)
	r := rand.New(rand.NewSource(0x30))
	sc := &scratch{}
	for _, sh := range []struct{ N, K int }{{2, 128}, {3, 128}, {4, 128}, {6, 88}, {8, 36}, {9, 26}, {11, 18}, {12, 16}, {16, 12}, {24, 9}, {32, 7}, {48, 6}, {96, 5}, {176, 4}} {
		for rep := range 200 {
			// Band norms from 1.4 times unit, about the encoder's largest, down to 2^-15.
			band := make([]float64, sh.N)
			var energy float64
			for j := range band {
				band[j] = r.NormFloat64()
				energy += band[j] * band[j]
			}
			scale := 1.4 * float64(int(1)<<normShift) / math.Sqrt(energy) / float64(int(1)<<(rep%16))
			src := make([]int32, sh.N)
			for j, v := range band {
				src[j] = int32(v * scale)
			}
			k := 1 + r.Intn(sh.K)
			var iy [2][]int32
			var yy [2]int16
			for i, v := range []bool{false, true} {
				hasPvqArgmaxAsm = v
				iy[i] = make([]int32, sh.N)
				yy[i] = opPvqSearch(slices.Clone(src), iy[i], k, sh.N, sc)
			}
			if yy[0] != yy[1] || !slices.Equal(iy[0], iy[1]) {
				t.Fatalf("N=%d K=%d: asm %v %d, go %v %d", sh.N, k, iy[1], yy[1], iy[0], yy[0])
			}
		}
	}
}
