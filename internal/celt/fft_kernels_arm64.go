//go:build arm64

package celt

import "github.com/tphakala/simd/cpu"

// hasFFTKernels selects the NEON kernels of the FFT stages (fft_kernels_arm64.s). simd
// clears it under SIMD_DISABLE.
var hasFFTKernels = cpu.ARM64.NEON

// fftStageKernel runs one stage of opusFFTImpl through its NEON kernel and reports
// whether it did. fftStage has checked the shape. radix 4 with m = 1 and radix 2 with
// m = 4 have fixed twiddles; the three others need m to be a multiple of 4, because their
// kernels have no scalar tail. Every twiddled stage of the static modes has such an m.
func fftStageKernel(radix, m int, x []int32, tw []int16) bool {
	if !hasFFTKernels {
		return false
	}
	switch {
	case radix == 4 && m == 1:
		observeFFTBfly4x1Dispatch()
		butterfly4x1NEON(x)
	case radix == 2 && m == 4:
		observeFFTBfly2x4Dispatch()
		butterfly2x4NEON(x)
	case m&3 != 0:
		return false
	case radix == 3:
		observeFFTBfly3Dispatch()
		butterfly3NEON(x, tw, m)
	case radix == 4:
		observeFFTBfly4Dispatch()
		butterfly4NEON(x, tw, m)
	case radix == 5:
		observeFFTBfly5Dispatch()
		butterfly5NEON(x, tw, m)
	default:
		return false
	}
	return true
}

// The kernels of the FFT stages take whole blocks of x, at least one, and tw as whole
// runs of m. The three that have twiddles need m to be a multiple of 4, as they have no
// scalar tail, and a tw without -32768: they multiply with SQDMULH, which saturates where
// S_MUL wraps when that twiddle meets MinInt32. Nothing here scans for it: tw is always a
// stageTw run built from the static twiddle table, which holds no -32768
// (TestStageTwiddlesPrecomputed), and the constants of the stages are all above it.

//go:noescape
func butterfly4x1NEON(x []int32)

//go:noescape
func butterfly2x4NEON(x []int32)

//go:noescape
func butterfly3NEON(x []int32, tw []int16, m int)

//go:noescape
func butterfly4NEON(x []int32, tw []int16, m int)

//go:noescape
func butterfly5NEON(x []int32, tw []int16, m int)
