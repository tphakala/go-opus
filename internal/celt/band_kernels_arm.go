//go:build linux && arm.6

package celt

import "github.com/tphakala/simd/cpu"

// hasEncoderKernels selects the ARMv6 kernels of the encoder (band_kernels_arm.s,
// frame_kernels_arm.s and the fold in mdct_kernels_arm.s). simd sets it on every linux/arm
// build from GOARM=6 and clears it under SIMD_DISABLE.
var hasEncoderKernels = cpu.ARM.ARMv6

// opPvqSearchARMv6 is op_pvq_search_c for n >= 2 and k in 1..128 on a band whose norm is
// below 2.8 (1.0 is 1<<normShift; see pvqArgmaxGo). x, iy and w hold n values each and do
// not overlap; w is scratch.
//
//go:noescape
func opPvqSearchARMv6(x, iy, w *int32, k, n int) (yy int32)

// stereoIthetaARMv6 is stereo_itheta for stereo == 0 and n >= 1, on halves whose norm is
// below 2.8, so that neither energy exceeds an int32.
//
//go:noescape
func stereoIthetaARMv6(x, y *int32, n int) int32

// bandEnergiesARMv6 is compute_band_energies for one channel and the first end >= 1 bands.
// x holds no MinInt32.
//
//go:noescape
func bandEnergiesARMv6(x, bandE *int32, eBands, logN *int16, end, lm int)

// expRotationARMv6 is exp_rotation for 2*K < n, a spread other than none, a stride that is
// a power of two and at most n, and kf = SPREAD_FACTOR[spread-1]*K, for n up to a frame of
// 960. The norm of x must be at most 1.99 (1.0 is 1<<normShift): the kernel multiplies
// 16-bit halves, and from just below 2.0 a rounded value may not fit one. The encoder stays
// below 1.49 and the decoder near 1.
//
//go:noescape
func expRotationARMv6(x *int32, n, dir, stride, kf int)

// icwrsARMv6 is icwrs for n >= 2. rows and u are celtPVQURowOffset and celtPVQUData, and
// for k = sum of |y| the table holds U(n,k) and U(n,k+1), as for every band the pulse cache
// allows.
//
//go:noescape
func icwrsARMv6(y *int32, n int, rows *int, u *uint32) uint32
