package opusdec

import (
	"testing"

	"github.com/tphakala/go-opus/internal/opustest"
)

// TestShortPCMPanics checks that Decode never writes past len(pcm) when
// frameSize asks for more than pcm holds. A 5 ms PLC after a SILK frame decodes
// into the 10 ms local SILK buffer and copies frameSize*channels samples into
// pcm, so a pcm one sample short must panic without writing its spare capacity.
func TestShortPCMPanics(t *testing.T) {
	opustest.ProbeShort(t, "Decode pcm", 240, 239, int16(0x5A5A), func(s []int16, n int) {
		st, err := NewDecoder(48000, 1)
		if err != nil {
			t.Fatal(err)
		}
		// TOC config 1 (SILK NB 20 ms mono), code 0. The prime must succeed:
		// without a SILK prevMode, PLC zero-fills pcm by index instead and the
		// row would panic for another reason.
		if ret, err := st.Decode([]byte{0x08, 0x00, 0x00}, make([]int16, 960), 960, 0); ret != 960 || err != nil {
			t.Fatalf("prime: returned (%d, %v), want (960, nil)", ret, err)
		}
		if ret, err := st.Decode(nil, s, n, 0); ret != n || err != nil {
			t.Errorf("Decode len(pcm)=%d: returned (%d, %v), want (%d, nil)", len(s), ret, err, n)
		}
	})
}
