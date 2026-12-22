package celt

import "github.com/tphakala/go-opus/internal/fixedmath"

// Q13 thresholds of the spreading-decision CDF (celt/bands.c spreading_decision):
// QCONST16(0.25,13)=2048, QCONST16(0.0625,13)=512, QCONST16(0.015625,13)=128.
// The float->fixed conversions fold to these constants at compile time.
const (
	spreadThr0 = int32(2048) // 0.25     in Q13
	spreadThr1 = int32(512)  // 0.0625   in Q13
	spreadThr2 = int32(128)  // 0.015625 in Q13
)

// spreadingHist computes the 3-bin magnitude CDF of one band, the vectorizable
// core of spreadingDecision (celt/bands.c). For each position j in [0, N):
//
//	xj  = int16(x[j] >> (normShift-14))         // to Q14, truncated to int16
//	x2N = int16((xj*xj) >> 15) * int16(N)        // |x|^2 * N, Q13 (int32)
//
// then t0/t1/t2 count how many x2N fall below the nested thresholds 2048/512/128.
// Because the thresholds are nested, t2 <= t1 <= t0, but the three counts stay
// independent so the result is bit-identical to the scalar reference. The counts
// are order-independent (no cross-position dependency beyond the three sums), so
// this is safe to reassociate and to vectorize. It is dispatched per architecture
// (spreading_hist_{arm64,amd64,noasm}.go); on arm64 and amd64 the kernel also
// depends on simd's CPU flags, so SIMD_DISABLE=all selects spreadingHistGo. This
// file holds the shared constants, the pure-Go form and the C-shaped reference.
//
// spreadingHistGeneric is the C loop, and the oracle the SIMD kernels and
// spreadingHistGo are checked against in TestSpreadingHistMatchesGeneric. What
// spreadingHist runs is compared with C spreading_decision itself in
// TestSpreadingDecisionMatchesC. Callers pass N with N <= len(x) and N <= 32767,
// since the C narrows N to 16 bits.
func spreadingHistGeneric(x []int32, N int) (t0, t1, t2 int) {
	if N <= 0 {
		return 0, 0, 0
	}
	x = x[:N] // BCE: make the per-position read below check-free (one slice check)
	nT := int16(N)
	for j := 0; j < N; j++ {
		xj := int16(fixedmath.SHR32(x[j], normShift-14))
		x2N := fixedmath.MULT16_16(int16(fixedmath.MULT16_16_Q15(xj, xj)), nT)
		if x2N < spreadThr0 {
			t0++
		}
		if x2N < spreadThr1 {
			t1++
		}
		if x2N < spreadThr2 {
			t2++
		}
	}
	return
}

// spreadingHistGo is spreadingHistGeneric for 1 to 32767 values (the C holds N in 16
// bits; a band has at most 176), with N moved into the thresholds and without branches:
// x2N < thr is q*N < thr, which for a positive N is q < ceil(thr/N). Every target without
// a kernel, or with it switched off, runs this form.
func spreadingHistGo(x []int32) (t0, t1, t2 int) {
	n := int32(len(x))
	// Each threshold is a quarter of the one before, and so is its rounded-up quotient,
	// rounded up again: one division, which 32-bit ARM may have to do in software.
	l0 := (spreadThr0 + n - 1) / n
	l1 := (l0 + 3) >> 2
	l2 := (l1 + 3) >> 2
	var c0, c1, c2 uint32
	for _, v := range x {
		xj := int32(int16(v >> (normShift - 14)))
		q := int32(int16(xj * xj >> 15))
		c0 += uint32(q-l0) >> 31
		c1 += uint32(q-l1) >> 31
		c2 += uint32(q-l2) >> 31
	}
	return int(c0), int(c1), int(c2)
}
