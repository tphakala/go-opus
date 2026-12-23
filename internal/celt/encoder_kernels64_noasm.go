//go:build !amd64 && !arm64

package celt

// This target has no 64-bit encoder kernels, so the functions below are never called.
const hasEncoderKernels64 = false

func tfHaar1L1Kernel(x []int32, stride int, k int32) (l1 int32) { panic("unreachable") }

func pvqScaleKernel(x, sx, w *int32, n, shift int) (sum int32) { panic("unreachable") }
func pvqPulsesKernel(w, sx *int32, n, k, rcp int) (yy int32)   { panic("unreachable") }

func celtFir5Kernel(x []int16, num *[5]int16)                    { panic("unreachable") }
func decimate2Kernel(dst []int16, src []int32, shift, keep int)  { panic("unreachable") }
func preemphMonoKernel(out []int32, pcm []int16, coef int)       { panic("unreachable") }
func preemphStereoKernel(out []int32, pcm []int16, coef, ch int) { panic("unreachable") }
func mdctFoldKernel(f, in []int32, window []int16, n2 int)       { panic("unreachable") }
