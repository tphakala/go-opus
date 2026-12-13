//go:build amd64 || arm64

package celt

import (
	"math/rand"
	"testing"
)

// TestSpreadingHistFallbackMatchesGeneric runs spreadingHist with its kernel flag
// cleared, the state SIMD_DISABLE=all leaves it in, and pins the result to
// spreadingHistGeneric over the same inputs as TestSpreadingHistMatchesGeneric.
// It checks the fallback wiring (argument order, the N it passes) in an ordinary
// test run, where the flag is otherwise set on every amd64 and arm64 machine. It
// changes a package variable, so it must not run in parallel.
func TestSpreadingHistFallbackMatchesGeneric(t *testing.T) {
	saved := hasSpreadingHistAsm
	hasSpreadingHistAsm = false
	t.Cleanup(func() { hasSpreadingHistAsm = saved })

	r := rand.New(rand.NewSource(0x533E))
	for _, n := range spreadingHistNs {
		for pi, x := range spreadingHistPatterns(r, n) {
			g0, g1, g2 := spreadingHistGeneric(x, n)
			a0, a1, a2 := spreadingHist(x, n)
			if g0 != a0 || g1 != a1 || g2 != a2 {
				t.Fatalf("N=%d pattern=%d: generic=(%d,%d,%d) fallback=(%d,%d,%d)",
					n, pi, g0, g1, g2, a0, a1, a2)
			}
		}
	}
}
