//go:build amd64

package celt

import "github.com/tphakala/simd/cpu"

// spreadingHistSSE2 is the hand-written SSE2 kernel (spreading_hist_amd64.s),
// processing 4 int32 lanes per iteration with a scalar tail. On Intel the pure-Go
// restructure does not help (the original inline is already optimal there), so
// amd64 needs real vectorization for a win. Bit-exact against spreadingHistGeneric
// (TestSpreadingHistMatchesGeneric). n must satisfy n <= len(x).
//
// The two int16 truncations that int16(...) performs are done with PSRAL/PAND
// 0xFFFF plus PMADDWL (not a saturating PACKSSDW), so a >>10 or (xj*xj)>>15 that
// leaves int16 range wraps exactly as the scalar reference does.
//
//go:noescape
func spreadingHistSSE2(x []int32, n int) (t0, t1, t2 int)

// hasSpreadingHistAsm selects spreadingHistSSE2; simd clears it under SIMD_DISABLE=all.
var hasSpreadingHistAsm = cpu.X86.SSE2

func spreadingHist(x []int32, N int) (t0, t1, t2 int) {
	if N <= 0 {
		return 0, 0, 0
	}
	_ = x[N-1] // checked on both paths, so SIMD_DISABLE cannot turn a short x into a read past len
	if !hasSpreadingHistAsm {
		return spreadingHistGeneric(x, N)
	}
	observeSpreadingHistDispatch() // dispatch-observation hook, compiled out unless -tags dispatchcount
	return spreadingHistSSE2(x, N)
}
