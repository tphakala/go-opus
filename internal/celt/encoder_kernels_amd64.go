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

// pvqScaleKernel is pvqScaleAVX2.
func pvqScaleKernel(x, sx, w *int32, n, shift int) (sum int32) {
	return pvqScaleAVX2(x, sx, w, n, shift)
}

// pvqPulsesKernel is pvqPulsesAVX2.
func pvqPulsesKernel(w, sx *int32, n, k, rcp int) (yy int32) {
	return pvqPulsesAVX2(w, sx, n, k, rcp)
}

// pvqScaleAVX2 replaces the n values of x by |PSHR32(x, shift)|, writes the same values
// with their signs to sx and returns their wrapping sum. It fills w for pvqPulsesAVX2. n is
// 8 to 32760 and shift 0 to 30; x and sx hold n values and w 2*((n+7)&^7), and none overlaps
// another. No scaled value may exceed 32767 in magnitude.
//
//go:noescape
func pvqScaleAVX2(x, sx, w *int32, n, shift int) (sum int32)

// pvqPulsesAVX2 is op_pvq_search_c from the pre-search on. It places k pulses, 1 to 128, on
// the band that pvqScaleAVX2 left in w, with the projection when rcp is not 0, writes the
// pulse vector to sx, whose signs it takes, and returns yy. It overwrites w. The band norm
// must be below 2.8, as for opPvqSearchARMv6.
//
//go:noescape
func pvqPulsesAVX2(w, sx *int32, n, k, rcp int) (yy int32)

// celtFir5Kernel is celtFir5AVX2.
func celtFir5Kernel(x []int16, num *[5]int16) { celtFir5AVX2(x, num) }

// celtFir5AVX2 is celt_fir5 over x, in place, for any taps. len(x) is 32 or more.
//
//go:noescape
func celtFir5AVX2(x []int16, num *[5]int16)

// decimate2Kernel is decimate2AVX2.
func decimate2Kernel(dst []int16, src []int32, shift, keep int) {
	decimate2AVX2(dst, src, shift, keep)
}

// decimate2AVX2 is decimate2 when keep is 0. When keep is -1 it adds the result to dst, in 16
// bits. len(dst) is 16 or more, src holds 2*len(dst)+1 values and does not overlap dst, and
// shift is 0 to 29.
//
//go:noescape
func decimate2AVX2(dst []int16, src []int32, shift, keep int)

// preemphMonoKernel is preemphMonoAVX2.
func preemphMonoKernel(out []int32, pcm []int16, coef int) { preemphMonoAVX2(out, pcm, coef) }

// preemphMonoAVX2 writes pcm[i+1]<<12 - (pcm[i]*coef >> 3) to out. len(out) is 8 or more, pcm
// holds len(out)+1 values and coef fits an int16.
//
//go:noescape
func preemphMonoAVX2(out []int32, pcm []int16, coef int)

// preemphStereoKernel is preemphStereoAVX2.
func preemphStereoKernel(out []int32, pcm []int16, coef, ch int) {
	preemphStereoAVX2(out, pcm, coef, ch)
}

// preemphStereoAVX2 is preemphMonoAVX2 for channel ch, 0 or 1, of interleaved pairs: pcm holds
// len(out)+1 pairs, all of which it reads.
//
//go:noescape
func preemphStereoAVX2(out []int32, pcm []int16, coef, ch int)

// mdctFoldKernel is mdctFoldAVX2.
func mdctFoldKernel(f, in []int32, window []int16, n2 int) { mdctFoldAVX2(f, in, window, n2) }

// mdctFoldAVX2 is the windowing and folding of clt_mdct_forward for an overlap of len(window).
// The overlap is a multiple of 8 from 16 to n2, and n2 less the overlap a multiple of 8, 0
// included. f holds n2 values, all of which it writes, and in n2+overlap; they do not
// overlap. No window value is negative.
//
//go:noescape
func mdctFoldAVX2(f, in []int32, window []int16, n2 int)
