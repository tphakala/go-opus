//go:build linux && arm.6

package celt

// celtFir5ARMv6 is celt_fir5 for an even len(x) of 2 or more.
//
//go:noescape
func celtFir5ARMv6(x []int16, num *[5]int16)

// transientHighPassARMv6, transientForwardARMv6 and transientBackwardARMv6 are the three
// passes of transientAnalysis. The lengths of tmp are a multiple of 2, 4 and 2.
// transientForwardARMv6 is for a forward shift of 4.
//
//go:noescape
func transientHighPassARMv6(tmp []int16, in []int32, shift int)

//go:noescape
func transientForwardARMv6(tmp []int16, normShl int) (mean int32)

//go:noescape
func transientBackwardARMv6(tmp []int16) (maxE int32)

// tfCopyL1ARMv6 copies src to dst and returns the sum of |v>>10|. tfHaar1L1ARMv6 runs
// haar1 over x, whole combs of 2*stride for a stride of 1 or an even one, and returns that
// sum of the result; k is haarK.
//
//go:noescape
func tfCopyL1ARMv6(dst, src []int32) (l1 int32)

//go:noescape
func tfHaar1L1ARMv6(x []int32, stride int, k int32) (l1 int32)
