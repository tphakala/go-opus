package celt

import (
	"testing"

	"github.com/tphakala/simd/cpu"
)

// TestMDCTRotationKernelsGuardPages runs each rotation wrapper at every shift with every
// slice ending at, and starting right after, an unreadable page: f2, f or in, the out
// span, tw copied from rotTw and bitrev copied from the static table. The strided
// rotations run at strides 1 and 8. It catches a kernel that reads or writes past either
// end of a slice without changing the result (the inverse pre-rotation and both
// post-rotations walk from the end of a slice), which the bit-exactness tests cannot see.
func TestMDCTRotationKernelsGuardPages(t *testing.T) {
	if !hasMDCTKernels {
		t.Skip("no MDCT rotation kernels on this CPU or build; the Go loops are bounds checked")
	}
	l := &mode48000_960.mdct
	for _, atEnd := range []bool{false, true} {
		for shift := 0; shift <= l.maxshift; shift++ {
			n4 := len(l.kfft[shift].bitrev)
			n2 := 2 * n4
			tw := guarded[int16](t, len(l.rotTw[shift]), atEnd)
			copy(tw, l.rotTw[shift])
			bitrev := guarded[int16](t, n4, atEnd)
			copy(bitrev, l.kfft[shift].bitrev)

			if _, ran := mdctPreRotate(guarded[kissFFTCpx](t, n4, atEnd), guarded[int32](t, n2, atEnd), tw, bitrev, 17476); !ran {
				t.Errorf("shift %d forward pre: no kernel ran", shift)
			}
			if !imdctPostRotate(guarded[int32](t, n2, atEnd), guarded[kissFFTCpx](t, n4, atEnd), tw, 7) {
				t.Errorf("shift %d inverse post: no kernel ran", shift)
			}
			for _, stride := range []int{1, 8} {
				// Only the ARMv6 kernels take a stride other than 1.
				want := stride == 1 || cpu.ARM.ARMv6
				span := (n2-1)*stride + 1
				if ran := mdctPostRotate(guarded[int32](t, span, atEnd), guarded[kissFFTCpx](t, n4, atEnd), tw, stride, 7); ran != want {
					t.Errorf("shift %d forward post stride %d: kernel ran %v, want %v", shift, stride, ran, want)
				}
				if ran := imdctPreRotate(guarded[kissFFTCpx](t, n4, atEnd), guarded[int32](t, span, atEnd), tw, bitrev, stride, 7); ran != want {
					t.Errorf("shift %d inverse pre stride %d: kernel ran %v, want %v", shift, stride, ran, want)
				}
			}
		}
	}
}
