//go:build amd64

package celt

import "github.com/tphakala/simd/cpu"

// hasEncoderKernels64 selects the AVX2 kernels of the encoder (encoder_kernels_amd64.s).
// simd clears it under SIMD_DISABLE.
var hasEncoderKernels64 = cpu.X86.AVX2

// tfHaar1L1Kernel is tfHaar1L1AVX2.
func tfHaar1L1Kernel(x []int32, stride int, k int32) (l1 int32) { return tfHaar1L1AVX2(x, stride, k) }

// tfHaar1L1AVX2 runs haar1 over x and returns the wrapping sum of |v>>10| of the result.
// stride is 1, 2, 4 or 8, and len(x) a multiple of 8 and of 2*stride, at least one. k is
// sqrt2Inv31; any k gives int32(x*k >> 31).
//
//go:noescape
func tfHaar1L1AVX2(x []int32, stride int, k int32) (l1 int32)
