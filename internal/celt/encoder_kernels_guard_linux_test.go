package celt

import "testing"

// TestTfL1KernelGuardPages runs the NEON or AVX2 kernel of tfHaar1L1 on slices that end
// right before an unreadable page and that start right after one, to catch an access
// outside the slice that does not change the result. TestEncoderKernelsGuardPages covers
// the ARMv6 kernel.
func TestTfL1KernelGuardPages(t *testing.T) {
	if !hasEncoderKernels64 {
		t.Skip("no NEON or AVX2 encoder kernels on this CPU or build; the Go loops are bounds checked")
	}
	for _, atEnd := range []bool{false, true} {
		for _, n := range []int{8, 16, 24, 176} {
			for k := 0; k < 4 && n%(2<<k) == 0; k++ {
				tfHaar1L1Kernel(guarded[int32](t, n, atEnd), 1<<k, sqrt2Inv31)
			}
		}
	}
}
