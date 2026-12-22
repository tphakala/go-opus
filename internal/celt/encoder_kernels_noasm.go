//go:build !(linux && arm.6)

package celt

// This target has none of the ARMv6 encoder kernels, so the functions below are never called.
const hasEncoderKernels = false

func opPvqSearchARMv6(x, iy, w *int32, k, n int) (yy int32)               { panic("unreachable") }
func stereoIthetaARMv6(x, y *int32, n int) int32                          { panic("unreachable") }
func bandEnergiesARMv6(x, bandE *int32, eBands, logN *int16, end, lm int) { panic("unreachable") }
func expRotationARMv6(x *int32, n, dir, stride, kf int)                   { panic("unreachable") }
func icwrsARMv6(y *int32, n int, rows *int, u *uint32) uint32             { panic("unreachable") }
func celtFir5ARMv6(x []int16, num *[5]int16)                              { panic("unreachable") }
func transientHighPassARMv6(tmp []int16, in []int32, shift int)           { panic("unreachable") }
func transientForwardARMv6(tmp []int16, normShl int) (mean int32)         { panic("unreachable") }
func transientBackwardARMv6(tmp []int16) (maxE int32)                     { panic("unreachable") }
func tfCopyL1ARMv6(dst, src []int32) (l1 int32)                           { panic("unreachable") }
func tfHaar1L1ARMv6(x []int32, stride int, k int32) (l1 int32)            { panic("unreachable") }
func mdctFoldARMv6(f, in []int32, window []int16, n2 int)                 { panic("unreachable") }
