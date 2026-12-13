//go:build !amd64 && !arm64 && !(linux && arm.6)

package celt

// hasFFTKernels is false: this target has no kernels for the FFT stages.
const hasFFTKernels = false

// fftStageKernel reports that it ran nothing, so opusFFTImpl runs kfBfly2 to kfBfly5.
func fftStageKernel(radix, m int, x []int32, tw []int16) bool { return false }
