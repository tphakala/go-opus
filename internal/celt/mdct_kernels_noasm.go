//go:build !amd64 && !arm64 && !(linux && arm.6)

package celt

// hasMDCTKernels is false: this target has no kernels for the MDCT rotations.
const hasMDCTKernels = false

// The rotation kernels report that they ran nothing, so cltMDCTForward and
// cltMDCTBackward run their loops.

func mdctPreRotateKernel(dst, a []int32, tw, perm []int16, scale int16) (done int, peak int32, ok bool) {
	return 0, 0, false
}

func mdctPostRotateKernel(dst, a []int32, tw []int16, stride, shift int) bool { return false }

func imdctPreRotateKernel(dst, a []int32, tw, perm []int16, stride, shift int) (done int, ok bool) {
	return 0, false
}

func imdctPostRotateKernel(dst, a []int32, tw []int16, shift int) bool { return false }
