package rangecoding

import (
	"testing"

	"github.com/tphakala/go-opus/internal/opustest"
)

// encRawBits40 puts 40 raw bits at the end of the coder's window, so EncShrink
// has three bytes (end_offs 3) to move.
func encRawBits40(e *Encoder) {
	e.EncBits(0x2d2d2d, 24)
	e.EncBits(0x2d2d, 16)
}

// TestEncShrinkGrowthPanics checks that EncShrink panics on a size larger than
// the current one before it moves a byte. ec_enc_shrink must not grow the
// window (entenc.h), so the copy is bounded by storage, not by cap and not by
// len(buf): a coder shrunk once still has len(buf) past storage, and a grow
// inside len would move the raw bits over bytes outside the window.
func TestEncShrinkGrowthPanics(t *testing.T) {
	// Past len: the coder window is the whole slice, so growing it reaches
	// into the spare capacity.
	opustest.ProbeShort(t, "EncShrink past len", 8, 7, byte(0xA5), func(s []byte, n int) {
		var e Encoder
		e.Init(s)
		encRawBits40(&e)
		e.EncShrink(uint32(n))
	})

	// Grow within len: after a shrink to 8, growing back to 12 stays inside
	// len(buf) but outside the window, and must still panic. The raw bits sit
	// at b[13:16] and b[5:8]; a grow to 12 would move the bits at b[5:8] to
	// b[9:12], so b[8:12], between the shrunk window and the grown one, must
	// stay untouched.
	b := make([]byte, 16)
	for i := range b {
		b[i] = 0xA5
	}
	var e Encoder
	e.Init(b)
	encRawBits40(&e)
	e.EncShrink(8)
	if !opustest.Panics(func() { e.EncShrink(12) }) {
		t.Error("EncShrink(12) after EncShrink(8): no panic")
	}
	for i := 8; i < 12; i++ {
		if b[i] != 0xA5 {
			t.Errorf("EncShrink(12) after EncShrink(8): b[%d] written (%#x)", i, b[i])
			break
		}
	}
}
