//go:build !(linux && arm.6)

package celt

const hasPvqArgmaxAsm = false

func pvqArgmaxAsm(X, y []int32, xy int32, yy int16, rshift int) int {
	return pvqArgmaxGo(X, y, xy, yy, rshift)
}
