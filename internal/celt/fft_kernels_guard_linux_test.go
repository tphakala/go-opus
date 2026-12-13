package celt

import (
	"syscall"
	"testing"
	"unsafe"
)

// guarded returns n zero elements that end right before an unreadable page (atEnd) or
// start right after one. A read outside the slice faults even when its value is thrown
// away, which values planted around the slice do not show.
func guarded[T any](t *testing.T, n int, atEnd bool) []T {
	t.Helper()
	page := syscall.Getpagesize()
	size := n * int(unsafe.Sizeof(*new(T)))
	body := (size + page - 1) / page * page
	mem, err := syscall.Mmap(-1, 0, body+2*page, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		t.Fatalf("mmap: %v", err)
	}
	t.Cleanup(func() {
		if err := syscall.Munmap(mem); err != nil {
			t.Errorf("munmap: %v", err)
		}
	})
	for _, guard := range [][]byte{mem[:page], mem[page+body:]} {
		if err := syscall.Mprotect(guard, syscall.PROT_NONE); err != nil {
			t.Fatalf("mprotect: %v", err)
		}
	}
	off := page
	if atEnd {
		off += body - size
	}
	return unsafe.Slice((*T)(unsafe.Pointer(&mem[off])), n)
}

// TestFFTStageKernelsGuardPages runs every stage of every FFT size through fftStage with
// x and its twiddle run each ending at, and starting after, an unreadable page. It
// catches a kernel that reads or writes past either end of its slices without changing
// the result, which the bit-exactness tests cannot see.
func TestFFTStageKernelsGuardPages(t *testing.T) {
	if !hasFFTKernels {
		t.Skip("no FFT stage kernels on this CPU or build; the Go stages are bounds checked")
	}
	for _, atEnd := range []bool{false, true} {
		for idx := 0; idx < 4; idx++ {
			st := mode48000_960.mdct.kfft[idx]
			for i := 0; i < maxFactors && st.factors[2*i] != 0; i++ {
				radix, m := int(st.factors[2*i]), int(st.factors[2*i+1])
				x := guarded[int32](t, 2*st.nfft, atEnd)
				var tw []int16
				if src := st.stageTw[i]; src != nil {
					tw = guarded[int16](t, len(src), atEnd)
					copy(tw, src)
				}
				if !fftStage(radix, m, x, tw) {
					t.Errorf("nfft %d stage %d (radix %d, m %d): no kernel ran", st.nfft, i, radix, m)
				}
			}
		}
	}
}
