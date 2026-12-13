//go:build arm64

package celt

import "github.com/tphakala/simd/cpu"

// spreadingHistNEON is the hand-written NEON kernel (spreading_hist_arm64.s). Go
// 1.26's arm64 assembler has no mnemonics for the integer NEON ops this needs
// (SSHR, XTN, SMULL, CMGT), so the vector body is WORD-encoded (encodings taken
// from clang, cross-checked, and pinned bit-for-bit against spreadingHistGeneric
// by TestSpreadingHistMatchesGeneric across every N and adversarial pattern). It
// processes 4 int32 lanes per iteration with a scalar tail. n must satisfy
// n <= len(x); the wrapper below enforces it before the pointer reaches asm.
//
//go:noescape
func spreadingHistNEON(x []int32, n int) (t0, t1, t2 int)

// hasSpreadingHistAsm selects spreadingHistNEON; simd clears it under SIMD_DISABLE=all.
var hasSpreadingHistAsm = cpu.ARM64.NEON

func spreadingHist(x []int32, N int) (t0, t1, t2 int) {
	if N <= 0 {
		return 0, 0, 0
	}
	_ = x[N-1] // checked on both paths, so SIMD_DISABLE cannot turn a short x into a read past len
	if !hasSpreadingHistAsm {
		return spreadingHistGeneric(x, N)
	}
	observeSpreadingHistDispatch() // dispatch-observation hook, compiled out unless -tags dispatchcount
	return spreadingHistNEON(x, N)
}
