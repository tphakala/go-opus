//go:build arm64

package celt

import "github.com/tphakala/simd/cpu"

// hasEncoderKernels64 selects the NEON kernels of the encoder (encoder_kernels_arm64.s).
// simd clears it under SIMD_DISABLE.
var hasEncoderKernels64 = cpu.ARM64.NEON

// tfHaar1L1Kernel is tfHaar1L1NEON.
func tfHaar1L1Kernel(x []int32, stride int, k int32) (l1 int32) { return tfHaar1L1NEON(x, stride, k) }

// tfHaar1L1NEON runs haar1 over x and returns the wrapping sum of |v>>10| of the result.
// stride is 1, 2, 4 or 8, and len(x) a multiple of 8 and of 2*stride, at least one. k is
// sqrt2Inv31; any k but MinInt32 gives int32(x*k >> 31).
//
//go:noescape
func tfHaar1L1NEON(x []int32, stride int, k int32) (l1 int32)
