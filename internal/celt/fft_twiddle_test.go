package celt

import "testing"

// TestStageTwiddlesPrecomputed independently re-walks the opusFFTImpl fstride/m
// factorization and, for every stage that takes a table (radix 3 or 5, or radix 4 with
// m > 1), asserts that st.stageTw[stage] is the radix-1 strided twiddle gathers
// r*j*fstride (r = 1 to radix-1) laid end to end, computed inline here from the factor
// table, so an r/i swap, a wrong stride or a stage index off by one in
// buildStageTwiddles fails. Radix-2 stages and the radix-4 stage with m == 1 take no
// table and must stay nil. No value may be -32768: the NEON kernels multiply with
// SQDMULH, which saturates where S_MUL wraps for that twiddle, and nothing scans for it
// at run time. The kernels and kfBfly3/4/5 read different tables (stageTw and
// st.twiddles), so this test is what keeps them in step; TestFFTMatchesFrozenRef pins
// the end-to-end result.
func TestStageTwiddlesPrecomputed(t *testing.T) {
	for idx := 0; idx < 4; idx++ {
		st := mode48000_960.mdct.kfft[idx]

		var fstride [maxFactors]int
		shift := 0
		if st.shift > 0 {
			shift = st.shift
		}
		fstride[0] = 1
		L := 0
		var m, m2 int
		for {
			p := int(st.factors[2*L])
			m = int(st.factors[2*L+1])
			fstride[L+1] = fstride[L] * p
			L++
			if m == 1 {
				break
			}
		}
		m = int(st.factors[2*L-1])
		for i := L - 1; i >= 0; i-- {
			if i != 0 {
				m2 = int(st.factors[2*i-1])
			} else {
				m2 = 1
			}
			radix := int(st.factors[2*i])
			got := st.stageTw[i]
			if radix == 2 || (radix == 4 && m == 1) {
				if got != nil {
					t.Fatalf("idx %d stage %d (radix %d, m %d): want nil, got len %d", idx, i, radix, m, len(got))
				}
				m = m2
				continue
			}
			bf := fstride[i] << shift
			var want []int16
			for r := 1; r < radix; r++ {
				for j := 0; j < m; j++ {
					c := st.twiddles[j*r*bf]
					want = append(want, c.r, c.i)
				}
			}
			if len(got) != len(want) {
				t.Fatalf("idx %d stage %d (radix %d, m %d): len got=%d want=%d", idx, i, radix, m, len(got), len(want))
			}
			for j := range want {
				if got[j] != want[j] {
					t.Fatalf("idx %d stage %d (radix %d, m %d): tw[%d] got=%d want=%d", idx, i, radix, m, j, got[j], want[j])
				}
				if got[j] == -32768 {
					t.Fatalf("idx %d stage %d (radix %d, m %d): tw[%d] is -32768, which SQDMULH cannot multiply by", idx, i, radix, m, j)
				}
			}
			m = m2
		}
	}
}
