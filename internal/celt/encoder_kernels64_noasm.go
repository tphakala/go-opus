//go:build !amd64 && !arm64

package celt

// This target has no 64-bit encoder kernels, so the function below is never called.
const hasEncoderKernels64 = false

func tfHaar1L1Kernel(x []int32, stride int, k int32) (l1 int32) { panic("unreachable") }
