//go:build linux && arm.6

package celt

import "github.com/tphakala/simd/cpu"

// hasMDCTKernels selects the ARMv6 kernels of the MDCT rotations (mdct_kernels_arm.s).
// simd sets it on every linux/arm build from GOARM=6 and clears it under SIMD_DISABLE. The
// fold in the same file goes by hasEncoderKernels.
var hasMDCTKernels = cpu.ARM.ARMv6

// bytesPerComplex is the step of one column in the strided pointers of the kernels.
const bytesPerComplex = 8

// The ...Kernel functions run one rotation through its ARMv6 kernel and report whether
// they did; the wrappers in mdct.go have checked the arguments and pass exact slices.
// The kernels take one column per pass, so any N4 of 1 or more and any stride.

func mdctPreRotateKernel(dst, a []int32, tw, perm []int16, scale int16) (done int, peak int32, ok bool) {
	if !hasMDCTKernels {
		return 0, 0, false
	}
	observeMDCTPreRotateDispatch()
	done, peak = mdctPreRotateARMv6(dst, a, tw, perm, scale)
	return done, peak, true
}

func mdctPostRotateKernel(dst, a []int32, tw []int16, stride, shift int) bool {
	if !hasMDCTKernels {
		return false
	}
	observeMDCTPostRotateDispatch()
	postRotateARMv6(&dst[0], &dst[len(dst)-1], &a[0], tw, bytesPerComplex*stride, shift)
	return true
}

func imdctPreRotateKernel(dst, a []int32, tw, perm []int16, stride, shift int) (done int, ok bool) {
	if !hasMDCTKernels {
		return 0, false
	}
	observeIMDCTPreRotateDispatch()
	return imdctPreRotateARMv6(&dst[0], &a[0], &a[len(a)-1], tw, perm, bytesPerComplex*stride, shift), true
}

func imdctPostRotateKernel(dst, a []int32, tw []int16, shift int) bool {
	if !hasMDCTKernels {
		return false
	}
	observeIMDCTPostRotateDispatch()
	postRotateARMv6(&dst[len(dst)-1], &dst[0], &a[0], tw, -bytesPerComplex, shift)
	return true
}

// The kernels of the MDCT rotations take one column per pass, so any number of columns
// from 1, and any stride. The two with a mirrored index get pointers to the two ends of
// the strided span, which therefore has to have its exact length, and a step in bytes.
// The pre-rotations take the end of perm from len(tw), stop before the first index out of
// range and return the number of columns they stored, and the forward one the peak of
// those.

//go:noescape
func mdctPreRotateARMv6(dst, a []int32, tw, perm []int16, scale int16) (done int, peak int32)

//go:noescape
func imdctPreRotateARMv6(dst, p, q *int32, tw, perm []int16, step, shift int) (done int)

//go:noescape
func postRotateARMv6(p, q, a *int32, tw []int16, step, shift int)

// mdctFoldARMv6 is the window, shuffle and fold of cltMDCTForward for an overlap =
// len(window) that is a multiple of 4, at least 4 and at most n2, which is even. f holds n2
// values and in n2+overlap.
//
//go:noescape
func mdctFoldARMv6(f, in []int32, window []int16, n2 int)
