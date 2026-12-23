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

// pvqScaleKernel is pvqScaleNEON.
func pvqScaleKernel(x, sx, w *int32, n, shift int) (sum int32) {
	return pvqScaleNEON(x, sx, w, n, shift)
}

// pvqPulsesKernel is pvqPulsesNEON.
func pvqPulsesKernel(w, sx *int32, n, k, rcp int) (yy int32) {
	return pvqPulsesNEON(w, sx, n, k, rcp)
}

// pvqScaleNEON replaces the n values of x by |PSHR32(x, shift)|, writes the same values
// with their signs to sx and returns their wrapping sum. It fills w for pvqPulsesNEON. n is
// 8 to 32760 and shift 0 to 30; x and sx hold n values and w 2*((n+7)&^7), and none overlaps
// another. No scaled value may exceed 32767 in magnitude.
//
//go:noescape
func pvqScaleNEON(x, sx, w *int32, n, shift int) (sum int32)

// pvqPulsesNEON is op_pvq_search_c from the pre-search on. It places k pulses, 1 to 128, on
// the band that pvqScaleNEON left in w, with the projection when rcp is not 0, writes the
// pulse vector to sx, whose signs it takes, and returns yy. It overwrites w. The band norm
// must be below 2.8, as for opPvqSearchARMv6.
//
//go:noescape
func pvqPulsesNEON(w, sx *int32, n, k, rcp int) (yy int32)

// celtFir5Kernel is celtFir5NEON.
func celtFir5Kernel(x []int16, num *[5]int16) { celtFir5NEON(x, num) }

// celtFir5NEON is celt_fir5 over x, in place, for any taps. len(x) is 32 or more.
//
//go:noescape
func celtFir5NEON(x []int16, num *[5]int16)

// decimate2Kernel is decimate2NEON.
func decimate2Kernel(dst []int16, src []int32, shift, keep int) {
	decimate2NEON(dst, src, shift, keep)
}

// decimate2NEON is decimate2 when keep is 0. When keep is -1 it adds the result to dst, in 16
// bits. len(dst) is 16 or more, src holds 2*len(dst)+1 values and does not overlap dst, and
// shift is 0 to 29.
//
//go:noescape
func decimate2NEON(dst []int16, src []int32, shift, keep int)

// preemphMonoKernel is preemphMonoNEON.
func preemphMonoKernel(out []int32, pcm []int16, coef int) { preemphMonoNEON(out, pcm, coef) }

// preemphMonoNEON writes pcm[i+1]<<12 - (pcm[i]*coef >> 3) to out. len(out) is 8 or more, pcm
// holds len(out)+1 values and coef fits an int16.
//
//go:noescape
func preemphMonoNEON(out []int32, pcm []int16, coef int)

// preemphStereoKernel is preemphStereoNEON.
func preemphStereoKernel(out []int32, pcm []int16, coef, ch int) {
	preemphStereoNEON(out, pcm, coef, ch)
}

// preemphStereoNEON is preemphMonoNEON for channel ch, 0 or 1, of interleaved pairs: pcm holds
// len(out)+1 pairs, all of which it reads.
//
//go:noescape
func preemphStereoNEON(out []int32, pcm []int16, coef, ch int)

// mdctFoldKernel is mdctFoldNEON.
func mdctFoldKernel(f, in []int32, window []int16, n2 int) { mdctFoldNEON(f, in, window, n2) }

// mdctFoldNEON is the windowing and folding of clt_mdct_forward for an overlap of len(window).
// The overlap is a multiple of 8 from 16 to n2, and n2 less the overlap a multiple of 8, 0
// included. f holds n2 values, all of which it writes, and in n2+overlap; they do not
// overlap. No window value is negative.
//
//go:noescape
func mdctFoldNEON(f, in []int32, window []int16, n2 int)
