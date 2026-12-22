package oggopus

import (
	"bytes"
	"errors"
	"io"
	"testing"

	"github.com/tphakala/go-opus/opus"
)

// TestResetMatchesFreshDecoder pins that Reset onto a new stream yields exactly what
// a new Decoder yields, whether the codec is reused (same layout) or rebuilt, and
// whatever the previous stream left in it.
func TestResetMatchesFreshDecoder(t *testing.T) {
	mono := seekFixture(t, 1, 20, 48000, 64000)
	stereo := seekFixture(t, 2, 20, 48000, 64000)
	family1, shortFamily1 := family1Stream(t, 40), family1Stream(t, 30)
	ms2 := func(streams, coupled int, mapping ...byte) []byte {
		return msStream(t, 1, 2, streams, coupled, mapping, 40)
	}
	seekedAndRead := func(t *testing.T, d *Decoder) {
		t.Helper()
		if _, err := d.SeekToSample(20000); err != nil {
			t.Fatalf("SeekToSample: %v", err)
		}
		if _, err := io.ReadFull(d, make([]byte, 3000)); err != nil {
			t.Fatalf("read after seek: %v", err)
		}
	}
	// land is 3 s on 60 ms pages, so a seek to 100000 has a landing page below
	// 100000-seekPreRoll. landedAndRead leaves the decoder after a SeekToSample that
	// lands, or, with exact set, after a SeekToSampleExact past that landing, which
	// restarts from the first audio page because SeekToSample left the decoder out
	// of sequence.
	land := repage(t, seekFixture(t, 2, 20, 3*48000, 64000), &repageOpts{maxSegs: 3})
	landedAndRead := func(target int64, exact bool) func(t *testing.T, d *Decoder) {
		return func(t *testing.T, d *Decoder) {
			t.Helper()
			requireLanding(t, d, target)
			if _, err := d.SeekToSample(target); err != nil {
				t.Fatalf("SeekToSample(%d): %v", target, err)
			}
			if exact {
				if _, err := d.SeekToSampleExact(target + 20000); err != nil {
					t.Fatalf("SeekToSampleExact(%d): %v", target+20000, err)
				}
			}
			if _, err := io.ReadFull(d, make([]byte, 3000)); err != nil {
				t.Fatalf("read after seek: %v", err)
			}
		}
	}
	_, monoAudio := readContainer(t, bytes.NewReader(mono))
	oversizeFirst := limitStream(t, testHead(1, 312).marshal(), opusTags{vendor: "v"}.marshal(),
		append([][]byte{filled(audioPacketLimit(testHead(1, 312)) + 1)}, monoAudio...), maxPageSegments, true)
	// readUntil reads a to the error want, the state a one-shot decode leaves it in.
	readUntil := func(want error) func(t *testing.T, d *Decoder) {
		return func(t *testing.T, d *Decoder) {
			t.Helper()
			if _, err := io.ReadAll(d); !errors.Is(err, want) {
				t.Fatalf("ReadAll = %v, want an error wrapping %v", err, want)
			}
		}
	}
	// landOffset is land with every granule position raised by 1000, so the stream
	// starts at a nonzero granule position (RFC 7845 section 4.5).
	landOffset := repage(t, seekFixture(t, 2, 20, 3*48000, 64000), &repageOpts{maxSegs: 3, offset: 1000})
	rows := []struct {
		name    string
		a, b    []byte
		partial int // bytes read from a before Reset; 0 decodes it fully
		// dirty, when set, leaves a in another state before Reset instead of the read above.
		dirty func(t *testing.T, d *Decoder)
	}{
		{"mono->mono", mono, mono, 0, nil},
		{"stereo->stereo partial", stereo, stereo, 5000, nil},
		{"family1->family1", family1, shortFamily1, 5000, nil},
		{"mono->stereo", mono, stereo, 0, nil},
		{"stereo->family1 2ch", stereo, ms2(2, 0, 0, 1), 5000, nil},
		{"family1 2 streams->1 coupled stream", ms2(2, 0, 0, 1), ms2(1, 1, 0, 1), 5000, nil},
		{"family1 mapping 0,1->1,0", ms2(2, 0, 0, 1), ms2(2, 0, 1, 0), 5000, nil},
		{"stereo->stereo after seek", stereo, stereo, 0, seekedAndRead},
		{"family1->family1 after seek", family1, shortFamily1, 0, seekedAndRead},
		{"stereo->stereo after landing seek", land, stereo, 0, landedAndRead(100000, false)},
		{"stereo->stereo after exact seek", land, stereo, 0, landedAndRead(100000, true)},
		{"mono after latched ErrPacketTooLarge", oversizeFirst, mono, 0, readUntil(ErrPacketTooLarge)},
		{"stereo after ErrDecodeLimit", stereo, stereo, 0, func(t *testing.T, d *Decoder) {
			t.Helper()
			_, err := d.WriteTo(&cappedWriter{buf: new(bytes.Buffer), max: 10000})
			if !errors.Is(err, ErrDecodeLimit) {
				t.Fatalf("WriteTo = %v, want an error wrapping ErrDecodeLimit", err)
			}
		}},
		{"family1 after a mid-stream decode error", family1CorruptStream(t), shortFamily1, 0, readUntil(opus.ErrInvalidPacket)},
		// A 20 ms stereo packet decodes to 3840 bytes, so 300000 bytes is past the first 40
		// SILK packets, the transition pairs and the long SILK packets, into the hybrid
		// run. A partial read of 20000 bytes passed even with a codec reset that did
		// nothing.
		{"silk and hybrid partial", silkHybridStream(t), silkHybridStream(t), 300000, nil},
		// stereo is end-trimmed, so an initial granule that survived Reset would cut
		// samples from its tail.
		{"offset->plain after landing seek", landOffset, stereo, 0, landedAndRead(100000, false)},
		// The codec is reused, so the gain has to be set again for the new stream, to 0
		// too.
		{"gain->no gain", withOutputGain(mono, -3072), mono, 5000, nil},
		{"family1 no gain->gain", family1, withOutputGain(shortFamily1, -3072), 5000, nil},
	}
	for _, row := range rows {
		t.Run(row.name, func(t *testing.T) {
			d := seekDecoder(t, row.a)
			if row.dirty != nil {
				row.dirty(t, d)
			} else if row.partial == 0 {
				drainDecoder(t, d, nil)
			} else if _, err := io.ReadFull(d, make([]byte, row.partial)); err != nil {
				t.Fatalf("partial read: %v", err)
			}
			if err := d.Reset(bytes.NewReader(row.b)); err != nil {
				t.Fatalf("Reset: %v", err)
			}
			var got bytes.Buffer
			if _, err := d.WriteTo(&got); err != nil {
				t.Fatalf("WriteTo: %v", err)
			}
			if want := streamingDecode(t, row.b); !bytes.Equal(got.Bytes(), want) {
				t.Fatalf("Reset output differs from a new Decoder's: %d bytes, want %d", got.Len(), len(want))
			}
		})
	}
}

// TestResetDoesNotReuseCodecAcrossFamilyValidation pins that codec reuse never
// accepts a header the constructor would reject: Reset from a family-255 9-channel
// stream to a family-1 9-channel stream, which RFC 7845 caps at 8 channels, fails
// even though the codec layout matches.
func TestResetDoesNotReuseCodecAcrossFamilyValidation(t *testing.T) {
	mapping := []byte{0, 1, 2, 3, 4, 5, 6, 7, 8}
	a := msStream(t, 255, 9, 9, 0, mapping, 10)
	b := msStream(t, 1, 9, 9, 0, mapping, 10)
	d := seekDecoder(t, a)
	if err := d.Reset(bytes.NewReader(b)); err == nil {
		t.Fatal("Reset accepted a 9-channel family-1 header")
	}
	if _, err := d.Read(make([]byte, 16)); !errors.Is(err, errUninitialized) {
		t.Fatalf("Read after a failed Reset: err = %v, want errUninitialized", err)
	}
}
