//go:build linux && arm.6

package celt

import "github.com/tphakala/simd/cpu"

// hasFFTKernels selects the ARMv6 kernels of the FFT stages (fft_kernels_arm.s). simd
// sets it on every linux/arm build from GOARM=6 and clears it under SIMD_DISABLE.
var hasFFTKernels = cpu.ARM.ARMv6

// fftStageKernel runs one stage of opusFFTImpl through its ARMv6 kernel and reports
// whether it did. fftStage has checked the shape. These kernels take any m of 1 or more.
func fftStageKernel(radix, m int, x []int32, tw []int16) bool {
	if !hasFFTKernels {
		return false
	}
	switch {
	case radix == 4 && m == 1:
		observeFFTBfly4x1Dispatch()
		butterfly4x1ARMv6(x)
	case radix == 2 && m == 4:
		observeFFTBfly2x4Dispatch()
		butterfly2x4ARMv6(x)
	case radix == 3:
		observeFFTBfly3Dispatch()
		butterfly3ARMv6(x, tw, m)
	case radix == 4:
		observeFFTBfly4Dispatch()
		butterfly4ARMv6(x, tw, m)
	case radix == 5:
		observeFFTBfly5Dispatch()
		butterfly5ARMv6(x, tw, m)
	default:
		return false
	}
	return true
}

// The kernels of the FFT stages take whole blocks of x, at least one, and tw as whole
// runs of m, for any m of 1 or more.

//go:noescape
func butterfly4x1ARMv6(x []int32)

//go:noescape
func butterfly2x4ARMv6(x []int32)

//go:noescape
func butterfly3ARMv6(x []int32, tw []int16, m int)

//go:noescape
func butterfly4ARMv6(x []int32, tw []int16, m int)

//go:noescape
func butterfly5ARMv6(x []int32, tw []int16, m int)
