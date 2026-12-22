package opusenc

import (
	"errors"
	"testing"

	"github.com/tphakala/go-opus/internal/opustest"
)

// TestShortDataPanics checks that the encoder entry points never write past
// len(data): with maxDataBytes beyond len(data), a CBR call at the maximum
// bitrate must panic before the range coder or the repacketizer writes the
// spare capacity, and an exact fit must return the full packet.
func TestShortDataPanics(t *testing.T) {
	// 20 ms of mono or of two interleaved mono streams.
	sig := make([]int16, 1920)
	for i := range sig {
		sig[i] = int16((i*97)%2000 - 1000)
	}
	// CELT-only reaches the coder Init (other modes return OPUS_UNIMPLEMENTED
	// first), and CBR at the maximum bitrate keeps maxDataBytes unclamped.
	type cbrEncoder interface {
		SetForceMode(int) error
		SetVBR(int) error
		SetBitrate(int32) error
	}
	celtCBRMax := func(st cbrEncoder) {
		if err := errors.Join(st.SetForceMode(ModeCeltOnly), st.SetVBR(0), st.SetBitrate(OpusBitrateMax)); err != nil {
			t.Fatal(err)
		}
	}

	// 20 ms keeps EncodeRaw on the single-frame path.
	opustest.ProbeShort(t, "EncodeRaw data", 40, 39, byte(0xA5), func(s []byte, n int) {
		st := NewEncoder(48000, 1, ApplicationAudio)
		celtCBRMax(st)
		if ret := st.EncodeRaw(sig[:960], 960, s, n); ret != n {
			t.Errorf("EncodeRaw len(data)=%d: returned %d, want %d", len(s), ret, n)
		}
	})

	// Two mono streams, so stream 0 is written self-delimited into
	// data[totSize:maxDataBytes]. Its frame is longer than 10 bytes, so a
	// 10-byte data shows the overrun itself, not only a later failure.
	opustest.ProbeShort(t, "OpusMSEncoder.Encode data", 200, 10, byte(0xA5), func(s []byte, n int) {
		st, err := NewMSEncoder(48000, 2, 2, 0, ApplicationAudio, []byte{0, 1})
		if err != nil {
			t.Fatal(err)
		}
		celtCBRMax(st)
		if ret, err := st.Encode(sig, 960, s, n); ret != n || err != nil {
			t.Errorf("OpusMSEncoder.Encode len(data)=%d: returned (%d, %v), want (%d, nil)", len(s), ret, err, n)
		}
	})
}

// TestShortSlicePanics checks that mono DCReject bounds its input and its output by len: a
// slice one sample short must panic instead of the filter reading or writing the spare
// capacity behind it.
func TestShortSlicePanics(t *testing.T) {
	opustest.ProbeShort(t, "DCReject mono in", 120, 119, int16(1000), func(s []int16, n int) {
		DCReject(s, dcRejectCutoffHz, make([]int16, n), new([4]int32), n, 1, 48000)
	})
	opustest.ProbeShort(t, "DCReject mono out", 120, 119, int16(1000), func(s []int16, n int) {
		DCReject(make([]int16, n), dcRejectCutoffHz, s, new([4]int32), n, 1, 48000)
	})
}
