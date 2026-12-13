//go:build amd64

package celt

import "github.com/tphakala/simd/cpu"

// hasMDCTKernels selects the AVX2 kernels of the MDCT rotations (mdct_kernels_amd64.s).
// simd clears it under SIMD_DISABLE.
var hasMDCTKernels = cpu.X86.AVX2

// The ...Kernel functions run one rotation through its AVX2 kernel and report whether
// they did; the wrappers in mdct.go have checked the arguments and pass exact slices.
// The kernels are do-while loops over whole groups of four columns with no tail, so the
// gates on N4 (len(perm), len(tw)/2) being a multiple of 4 keep them inside their
// slices; every static shape passes them (N4 is 480, 240, 120 or 60). The forward
// post-rotation and the inverse pre-rotation have no strided form here and take stride
// 1 alone.

func mdctPreRotateKernel(dst, a []int32, tw, perm []int16, scale int16) (done int, peak int32, ok bool) {
	if !hasMDCTKernels || len(perm)&3 != 0 {
		return 0, 0, false
	}
	observeMDCTPreRotateDispatch()
	done, peak = mdctPreRotateAVX2(dst, a, tw, perm, scale)
	return done, peak, true
}

func mdctPostRotateKernel(dst, a []int32, tw []int16, stride, shift int) bool {
	if !hasMDCTKernels || stride != 1 || len(tw)&7 != 0 {
		return false
	}
	observeMDCTPostRotateDispatch()
	postRotateAVX2(dst, a, tw, shift, false)
	return true
}

func imdctPreRotateKernel(dst, a []int32, tw, perm []int16, stride, shift int) (done int, ok bool) {
	if !hasMDCTKernels || stride != 1 || len(perm)&3 != 0 {
		return 0, false
	}
	observeIMDCTPreRotateDispatch()
	return imdctPreRotateAVX2(dst, a, tw, perm, shift), true
}

func imdctPostRotateKernel(dst, a []int32, tw []int16, shift int) bool {
	if !hasMDCTKernels || len(tw)&7 != 0 {
		return false
	}
	observeIMDCTPostRotateDispatch()
	postRotateAVX2(dst, a, tw, shift, true)
	return true
}

// The kernels of the MDCT rotations take exact slices at stride 1 and whole groups of
// four columns, at least one. The pre-rotations stop before the first group that has an
// index out of range and return the number of columns they stored, and the forward one
// the peak of those.

//go:noescape
func mdctPreRotateAVX2(dst, a []int32, tw, perm []int16, scale int16) (done int, peak int32)

//go:noescape
func imdctPreRotateAVX2(dst, a []int32, tw, perm []int16, shift int) (done int)

//go:noescape
func postRotateAVX2(dst, a []int32, tw []int16, shift int, inverse bool)
