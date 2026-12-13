//go:build amd64

package celt

import "github.com/tphakala/simd/cpu"

// hasFFTKernels selects the AVX2 kernels of the FFT stages (fft_kernels_amd64.s). Every
// kernel does integer work on 256-bit lanes (VPMULDQ, VPBLENDD, VPMOVSXWD and the like),
// which needs AVX2: AVX or FMA alone is not enough. simd clears it under SIMD_DISABLE.
var hasFFTKernels = cpu.X86.AVX2

// fftStageKernel runs one stage of opusFFTImpl through its AVX2 kernel and reports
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
		butterfly4x1AVX2(x)
	case radix == 2 && m == 4:
		observeFFTBfly2x4Dispatch()
		butterfly2x4AVX2(x)
	case m&3 != 0:
		return false
	case radix == 3:
		observeFFTBfly3Dispatch()
		butterfly3AVX2(x, tw, m)
	case radix == 4:
		observeFFTBfly4Dispatch()
		butterfly4AVX2(x, tw, m)
	case radix == 5:
		observeFFTBfly5Dispatch()
		butterfly5AVX2(x, tw, m)
	default:
		return false
	}
	return true
}

// The kernels of the FFT stages take whole blocks of x, at least one, and tw as whole
// runs of m. The three that have twiddles need m to be a multiple of 4: they have no
// scalar tail.

//go:noescape
func butterfly4x1AVX2(x []int32)

//go:noescape
func butterfly2x4AVX2(x []int32)

//go:noescape
func butterfly3AVX2(x []int32, tw []int16, m int)

//go:noescape
func butterfly4AVX2(x []int32, tw []int16, m int)

//go:noescape
func butterfly5AVX2(x []int32, tw []int16, m int)
