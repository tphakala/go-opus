package celt

import (
	"math/rand"
	"testing"
)

// pvqShapes are some of the band sizes of the encoder, from the smallest to the largest,
// with the largest K it uses with each.
var pvqShapes = []struct{ N, K int }{
	{2, 128}, {3, 128}, {4, 128}, {6, 88}, {8, 36}, {9, 26}, {11, 18}, {12, 16},
	{16, 12}, {24, 9}, {32, 7}, {48, 6}, {96, 5}, {176, 4},
}

// checkIcwrs compares icwrs, which runs the kernel on ARMv6, and its Go form with the C loop.
func checkIcwrs(t *testing.T, y []int32) {
	t.Helper()
	got, gotGo, want := icwrs(len(y), y), icwrsGo(len(y), y), icwrsGeneric(len(y), y)
	if got != want || gotGo != want {
		t.Fatalf("N=%d %v: icwrs %d, icwrsGo %d, want %d", len(y), y, got, gotGo, want)
	}
}

func TestIcwrsMatchesRef(t *testing.T) {
	r := rand.New(rand.NewSource(0x34))
	for _, sh := range pvqShapes {
		for k := 1; k <= sh.K; k++ {
			for range 100 {
				y := make([]int32, sh.N)
				for range k {
					j := r.Intn(sh.N)
					if y[j] < 0 || (y[j] == 0 && r.Intn(2) == 0) {
						y[j]--
					} else {
						y[j]++
					}
				}
				checkIcwrs(t, y)
			}
		}
	}
}

// TestPVQUByNMatchesTable compares every entry of celtPVQUByN with celtPVQU. 2529 is the
// number of pairs (n,k) that the table of the C can look up.
func TestPVQUByNMatchesTable(t *testing.T) {
	entries := 0
	for n, row := range celtPVQUByN {
		entries += len(row)
		for k, got := range row {
			if want := celtPVQU(n, k); got != want {
				t.Fatalf("U(%d,%d) = %d, want %d", n, k, got, want)
			}
		}
	}
	if entries != 2529 {
		t.Errorf("celtPVQUByN has %d entries, want 2529", entries)
	}
}
