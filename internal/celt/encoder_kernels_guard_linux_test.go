package celt

import (
	"math/rand"
	"testing"
)

// needEncoderKernels64 skips a test of the NEON or AVX2 encoder kernels where there are none.
func needEncoderKernels64(t *testing.T) {
	t.Helper()
	if !hasEncoderKernels64 {
		t.Skip("no NEON or AVX2 encoder kernels on this CPU or build; the Go loops are bounds checked")
	}
}

// TestTfL1KernelGuardPages runs the NEON or AVX2 kernel of tfHaar1L1 on slices that end
// right before an unreadable page and that start right after one, to catch an access
// outside the slice that does not change the result. TestEncoderKernelsGuardPages covers
// the ARMv6 kernel.
func TestTfL1KernelGuardPages(t *testing.T) {
	needEncoderKernels64(t)
	for _, atEnd := range []bool{false, true} {
		for _, n := range []int{8, 16, 24, 176} {
			for k := 0; k < 4 && n%(2<<k) == 0; k++ {
				tfHaar1L1Kernel(guarded[int32](t, n, atEnd), 1<<k, sqrt2Inv31)
			}
		}
	}
}

// TestPvqSearchKernelGuardPages does the same for the two kernels of the PVQ search.
func TestPvqSearchKernelGuardPages(t *testing.T) {
	needEncoderKernels64(t)
	r := rand.New(rand.NewSource(0x39))
	for _, atEnd := range []bool{false, true} {
		for _, n := range []int{8, 9, 10, 11, 12, 13, 14, 15, 16, 23, 176} {
			x, sx := guarded[int32](t, n, atEnd), guarded[int32](t, n, atEnd)
			w := guarded[int32](t, 2*((n+7)&^7), atEnd)
			for _, k := range []int{3, celtMaxPulses} {
				fillPvqBand(r, x, 1)
				sum := pvqScaleKernel(&x[0], &sx[0], &w[0], n, normShift-14)
				rcp := 0 // no projection
				if k > n/2 {
					rcp = k << 15 / int(sum+1)
				}
				pvqPulsesKernel(&w[0], &sx[0], n, k, rcp)
			}
		}
	}
}

// TestCeltFir5KernelGuardPages does the same for the whitening filter.
func TestCeltFir5KernelGuardPages(t *testing.T) {
	needEncoderKernels64(t)
	for _, atEnd := range []bool{false, true} {
		num := (*[5]int16)(guarded[int16](t, 5, atEnd))
		for n := 32; n <= 64; n++ {
			celtFir5Kernel(guarded[int16](t, n, atEnd), num)
		}
	}
}

// TestDecimate2KernelGuardPages does the same for the decimation of the pitch analysis.
func TestDecimate2KernelGuardPages(t *testing.T) {
	needEncoderKernels64(t)
	for _, atEnd := range []bool{false, true} {
		for n := 16; n <= 48; n++ {
			dst, src := guarded[int16](t, n, atEnd), guarded[int32](t, 2*n+1, atEnd)
			decimate2Kernel(dst, src, 4, 0)
			decimate2Kernel(dst, src, 4, -1)
		}
	}
}

// TestPreemphasisKernelsGuardPages does the same for the pre-emphasis.
func TestPreemphasisKernelsGuardPages(t *testing.T) {
	needEncoderKernels64(t)
	for _, atEnd := range []bool{false, true} {
		for n := 8; n <= 24; n++ {
			out := guarded[int32](t, n, atEnd)
			preemphMonoKernel(out, guarded[int16](t, n+1, atEnd), 27853)
			pairs := guarded[int16](t, 2*(n+1), atEnd)
			preemphStereoKernel(out, pairs, 27853, 0)
			preemphStereoKernel(out, pairs, 27853, 1)
		}
	}
}

// TestMDCTFoldKernelGuardPages does the same for the fold of the forward MDCT, at overlaps of
// one group, of a split group and without a middle part, and at the one of the mode.
func TestMDCTFoldKernelGuardPages(t *testing.T) {
	needEncoderKernels64(t)
	for _, atEnd := range []bool{false, true} {
		for _, n2 := range []int{120, 240, 480, 960} {
			for _, overlap := range []int{16, 24, 120, n2} {
				mdctFoldKernel(guarded[int32](t, n2, atEnd), guarded[int32](t, n2+overlap, atEnd), guarded[int16](t, overlap, atEnd), n2)
			}
		}
	}
}
