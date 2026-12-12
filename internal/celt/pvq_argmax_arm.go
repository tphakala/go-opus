//go:build linux && arm.6

package celt

import "github.com/tphakala/simd/cpu"

var hasPvqArgmaxAsm = cpu.ARM.ARMv6

//go:noescape
func pvqArgmaxAsm(X, y []int32, xy int32, yy int16, rshift int) int
