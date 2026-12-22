package oggopus

import (
	"bytes"
	"slices"
	"testing"

	"github.com/tphakala/go-opus/internal/opustest"
)

// TestDecoderAppliesOutputGain pins that every way of decoding a stream applies the
// OpusHead output gain, for a plain and a multistream codec. The packets are CELT
// only, so each sample is scaled exactly once, and the gain does not touch the codec
// state, so each path must yield what it yields for the same stream without a gain,
// scaled. The seeks also pin that the gain outlives the codec reset each of them does.
func TestDecoderAppliesOutputGain(t *testing.T) {
	const target = seekPreRoll + 4000 // past the pre-roll, so SeekToSample lands on a page
	gain := opustest.Gains[1]         // a cut, so nothing clips
	paths := []struct {
		name   string
		decode func(t *testing.T, stream []byte) []byte
	}{
		{"Read", func(t *testing.T, stream []byte) []byte { t.Helper(); return readAll(t, seekDecoder(t, stream)) }},
		{"WriteTo", streamingDecode}, // io.Copy calls WriteTo
		{"DecodeInterleaved", func(t *testing.T, stream []byte) []byte {
			t.Helper()
			out, _, err := DecodeInterleaved(bytes.NewReader(stream))
			if err != nil {
				t.Fatal(err)
			}
			return out
		}},
		{"SeekToSample and SeekToSampleExact", func(t *testing.T, stream []byte) []byte {
			t.Helper()
			d := seekDecoder(t, stream)
			requireLanding(t, d, target)
			var out bytes.Buffer
			// The landing leaves the decoder out of sequence, so the exact seek after
			// it restarts, and each of the two resets the codec.
			for _, seek := range []func(int64) (int64, error){d.SeekToSample, d.SeekToSampleExact} {
				if n, err := seek(target); n != target || err != nil {
					t.Fatalf("seek = %d, %v; want %d", n, err, target)
				}
				out.Write(readAll(t, d))
			}
			return out.Bytes()
		}},
	}
	for _, row := range []struct {
		name   string
		stream []byte
	}{
		{"stereo", repage(t, seekFixture(t, 2, 20, target+1760, 64000), &repageOpts{maxSegs: 3})},
		{"family 1", repage(t, family1Stream(t, 71), &repageOpts{maxSegs: 6})},
	} {
		for _, path := range paths {
			t.Run(row.name+"/"+path.name, func(t *testing.T) {
				plain := bytesToInt16s(path.decode(t, row.stream))
				if len(plain) == 0 || slices.Max(plain) == 0 {
					t.Fatal("the stream decodes to nothing audible")
				}
				got := bytesToInt16s(path.decode(t, withOutputGain(row.stream, gain.DB256)))
				if !slices.Equal(got, gain.Scale(plain)) {
					t.Errorf("gain %d: the output is not the plain one scaled by %d/65536", gain.DB256, gain.Factor)
				}
			})
		}
	}
}
