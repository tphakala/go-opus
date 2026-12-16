package silk

import (
	"testing"

	"github.com/tphakala/go-opus/internal/opustest"
	"github.com/tphakala/go-opus/internal/rangecoding"
)

// TestShortOutputPanics checks that the exported SILK entry points that write a
// caller-supplied slice never write past its length: a slice shorter than the
// documented size must panic without writing its spare capacity.
func TestShortOutputPanics(t *testing.T) {
	in := make([]int16, 160)
	for i := range in {
		in[i] = int16(i + 1)
	}
	resample := func(s []int16, n int) {
		// Equal rates select the copy path.
		var st ResamplerState
		ResamplerInit(&st, 16000, 16000, 0)
		Resampler(&st, s, in, int32(n))
	}
	// 15 is short of the first 1 ms copy; 159 lets it fit and cuts the second.
	opustest.ProbeShort(t, "Resampler out, first copy", 160, 15, int16(0x5A5A), resample)
	opustest.ProbeShort(t, "Resampler out, second copy", 160, 159, int16(0x5A5A), resample)

	// An all-zero payload decodes every shell block to zero pulses, so each
	// takes the clear branch. frameLength 120 rounds up to 8 blocks of 16.
	opustest.ProbeShort(t, "DecodePulses pulses", 128, 127, int16(0x5A5A), func(s []int16, _ int) {
		var dec rangecoding.Decoder
		dec.Init([]byte{0, 0, 0, 0})
		DecodePulses(&dec, s, 0, 0, 120)
	})
}
