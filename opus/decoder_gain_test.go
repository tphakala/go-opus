package opus_test

import (
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/tphakala/go-opus/internal/opustest"
	"github.com/tphakala/go-opus/opus"
)

// TestDecoderGain pins SetGain on both decoders against the plain decode of
// the same packets scaled by the factor libopus uses, so it also checks the scaling
// on the 32-bit targets, where the differential against the C does not run. The
// packets are CELT only: without a mode transition every sample is scaled exactly
// once, the concealed ones included. Each gain is set before a Reset, so the row
// fails when Reset drops it, and the multistream layout has two streams, so it fails
// when only one of them gets the gain. The last pass goes back to 0.
func TestDecoderGain(t *testing.T) {
	const ch = 3 // of the multistream layout; the plain decoder has 2
	enc, err := opus.NewEncoder(opus.EncoderConfig{SampleRate: 48000, Channels: 2, Bitrate: 128000})
	if err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewPCG(171, 1))
	var steps []silkAllocStep
	for i := range 8 {
		if i == 5 {
			steps = append(steps, silkAllocStep{lossMS: 60}) // concealed 20 ms at a time
		}
		steps = append(steps, silkAllocStep{packet: noisePacket(t, enc, r, 28000)})
	}

	type gainDecoder interface {
		stepDecoder
		SetGain(gain int16)
		Reset()
	}
	dec, err := opus.NewDecoder(48000, 2)
	if err != nil {
		t.Fatal(err)
	}
	msDec, err := opus.NewMultistreamDecoder(48000, ch, 2, 1, []byte{0, 2, 1})
	if err != nil {
		t.Fatal(err)
	}
	for _, row := range []struct {
		name  string
		dec   gainDecoder
		ch    int
		steps []silkAllocStep
	}{
		{"Decoder", dec, 2, steps},
		{"MultistreamDecoder", msDec, ch, multistreamSteps(t, steps)},
	} {
		t.Run(row.name, func(t *testing.T) {
			decode := func(gain int16) []int16 {
				t.Helper()
				row.dec.SetGain(gain)
				row.dec.Reset()
				var out []int16
				for i, s := range row.steps {
					pcm := make([]int16, 48*max(s.lossMS, 20)*row.ch)
					n, err := row.dec.Decode(s.packet, pcm)
					if err != nil {
						t.Fatalf("step %d: %v", i, err)
					}
					out = append(out, pcm[:n*row.ch]...)
				}
				return out
			}
			plain := decode(0)
			if lo, hi := slices.Min(plain), slices.Max(plain); lo > -20000 || hi < 20000 {
				t.Fatalf("the plain decode spans %d to %d: a 6 dB boost would not clip both ways", lo, hi)
			}
			for _, g := range opustest.Gains {
				if got := decode(g.DB256); !slices.Equal(got, g.Scale(plain)) {
					t.Errorf("gain %d: the output is not the plain decode scaled by %d/65536", g.DB256, g.Factor)
				}
			}
			if !slices.Equal(decode(0), plain) {
				t.Error("output after setting the gain back to 0 differs from the plain decode")
			}
		})
	}
}
