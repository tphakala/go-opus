package oggopus

import (
	"bytes"
	"encoding/binary"
	"errors"
	"slices"
	"testing"

	"github.com/tphakala/go-opus/opus"
)

func TestOpusHeadGoldenBytes(t *testing.T) {
	h := opusHead{
		version:         1,
		channels:        1,
		preSkip:         312,
		inputSampleRate: 48000,
		outputGain:      0,
		mappingFamily:   0,
	}
	want := []byte{
		0x4f, 0x70, 0x75, 0x73, 0x48, 0x65, 0x61, 0x64, // "OpusHead"
		0x01,       // version 1
		0x01,       // channels 1
		0x38, 0x01, // pre-skip 312
		0x80, 0xbb, 0x00, 0x00, // input rate 48000
		0x00, 0x00, // gain 0
		0x00, // family 0
	}
	if got := h.marshal(); !bytes.Equal(got, want) {
		t.Fatalf("OpusHead marshal\n got %x\nwant %x", got, want)
	}
}

func TestOpusTagsGoldenBytes(t *testing.T) {
	tg := opusTags{vendor: "go-opus"}
	want := []byte{
		0x4f, 0x70, 0x75, 0x73, 0x54, 0x61, 0x67, 0x73, // "OpusTags"
		0x07, 0x00, 0x00, 0x00, // vendor length 7
		0x67, 0x6f, 0x2d, 0x6f, 0x70, 0x75, 0x73, // "go-opus"
		0x00, 0x00, 0x00, 0x00, // comment count 0
	}
	if got := tg.marshal(); !bytes.Equal(got, want) {
		t.Fatalf("OpusTags marshal\n got %x\nwant %x", got, want)
	}
}

func TestOpusHeadRoundTrip(t *testing.T) {
	cases := []opusHead{
		{version: 1, channels: 1, preSkip: 312, inputSampleRate: 48000, outputGain: 0, mappingFamily: 0},
		{version: 1, channels: 2, preSkip: 0, inputSampleRate: 16000, outputGain: -256, mappingFamily: 0},
		{version: 1, channels: 2, preSkip: 65535, inputSampleRate: 0, outputGain: 12345, mappingFamily: 0},
	}
	for _, want := range cases {
		got, err := parseOpusHead(want.marshal())
		if err != nil {
			t.Fatalf("parseOpusHead(%+v): %v", want, err)
		}
		if got.version != want.version || got.channels != want.channels ||
			got.preSkip != want.preSkip || got.inputSampleRate != want.inputSampleRate ||
			got.outputGain != want.outputGain || got.mappingFamily != want.mappingFamily {
			t.Fatalf("OpusHead round-trip\n got %+v\nwant %+v", got, want)
		}
	}
}

func TestOpusTagsRoundTrip(t *testing.T) {
	want := opusTags{
		vendor:   "go-opus 0.1.3",
		comments: []string{"ENCODER=go-opus", "TITLE=hello", "ARTIST=BirdNET-Go"},
	}
	got, err := parseOpusTags(want.marshal())
	if err != nil {
		t.Fatalf("parseOpusTags: %v", err)
	}
	if got.vendor != want.vendor {
		t.Fatalf("vendor got %q want %q", got.vendor, want.vendor)
	}
	if len(got.comments) != len(want.comments) {
		t.Fatalf("comment count got %d want %d", len(got.comments), len(want.comments))
	}
	for i := range want.comments {
		if got.comments[i] != want.comments[i] {
			t.Fatalf("comment %d got %q want %q", i, got.comments[i], want.comments[i])
		}
	}
}

func TestParseOpusHeadRejectsBad(t *testing.T) {
	full := testHead(2, 312).marshal()
	// withFamily is a head of the given family and channel count followed by
	// tableLen table bytes.
	withFamily := func(family, channels byte, tableLen int) []byte {
		b := append(bytes.Clone(full[:opusHeadFamily0Len]), make([]byte, tableLen)...)
		b[9], b[18] = channels, family
		return b
	}
	tests := []struct {
		name    string
		in      []byte
		notOpus bool
		// unsupported marks a well-formed head this package cannot decode.
		unsupported bool
	}{
		{"empty", nil, true, false},
		{"truncated", full[:10], false, false},
		{"bad magic", append([]byte("XpusHead"), full[8:]...), true, false},
		{"zero channels", func() []byte { b := bytes.Clone(full); b[9] = 0; return b }(), false, false},
		{"family0 too many channels", func() []byte { b := bytes.Clone(full); b[9] = 3; return b }(), false, false},
		{"bad major version", func() []byte { b := bytes.Clone(full); b[8] = 0x10; return b }(), false, false},
		{"vorbis identification header", vorbisIdentHeader(), true, false},
		{"ogg flac mapping header", oggFLACMappingHeader(), true, false},
		{"foreign 7 bytes", []byte("\x01vorbis"), true, false},
		{"family 3", withFamily(3, 4, 6), false, true},
		// The family check precedes the mapping table check, so a short head of a
		// reserved family is unsupported, not truncated.
		{"family 4 without table", withFamily(4, 2, 0), false, true},
		{"family 254 without table", withFamily(254, 2, 0), false, true},
		// A corrupt head is corruption even when its family is unsupported.
		{"family 3 with zero channels", withFamily(3, 0, 2), false, false},
		// A channel count the family does not allow is a corrupt head, not an
		// unsupported one. TestParseOpusHeadFamily2ChannelCounts covers every
		// family-2 count.
		{"family 1 with 9 channels", withFamily(1, 9, 2+9), false, false},
		{"family 2 with 5 channels", withFamily(2, 5, 2+5), false, false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := parseOpusHead(tc.in)
			if err == nil {
				t.Fatalf("parseOpusHead(%s) = nil error, want error", tc.name)
			}
			if got := errors.Is(err, ErrNotOpus); got != tc.notOpus {
				t.Fatalf("parseOpusHead(%s) errors.Is(ErrNotOpus) = %v, want %v (err %v)", tc.name, got, tc.notOpus, err)
			}
			if got := errors.Is(err, opus.ErrUnsupported); got != tc.unsupported {
				t.Fatalf("parseOpusHead(%s) errors.Is(opus.ErrUnsupported) = %v, want %v (err %v)", tc.name, got, tc.unsupported, err)
			}
		})
	}
}

func TestParseOpusTagsRejectsBad(t *testing.T) {
	tests := []struct {
		name string
		in   []byte
	}{
		{"empty", nil},
		{"bad magic", []byte("XpusTags\x00\x00\x00\x00")},
		{"vendor overruns", []byte("OpusTags\xff\xff\xff\x7f")},
		{"missing comment count", func() []byte {
			return append([]byte("OpusTags"), 0x03, 0, 0, 0, 'a', 'b', 'c')
		}()},
		// OpusTags + empty vendor (len 0) + comment count 1 + a huge comment length.
		{"comment overruns", []byte("OpusTags\x00\x00\x00\x00\x01\x00\x00\x00\xff\xff\xff\x7f")},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := parseOpusTags(tc.in); err == nil {
				t.Fatalf("parseOpusTags(%s) = nil error, want error", tc.name)
			}
		})
	}
}

// TestParseCutOpusTags pins the parse of an OpusTags cut at maxHeaderPacketLen:
// at every cut point it keeps the vendor once it is whole and exactly the comments
// whose length and bytes lie inside the kept bytes, fails only on an incomplete
// magic, and reads the comment count unsigned on every platform.
func TestParseCutOpusTags(t *testing.T) {
	tags := opusTags{vendor: "vend", comments: []string{"title=Day", "", "artist=Night"}}
	b := tags.marshal()
	vendorEnd := len(opusTagsMagic) + 4 + len(tags.vendor)
	ends := make([]int, 0, len(tags.comments)) // end offset of each comment
	pos := vendorEnd + 4
	for _, c := range tags.comments {
		pos += 4 + len(c)
		ends = append(ends, pos)
	}
	for n := range len(b) + 1 {
		got, err := parseCutOpusTags(b[:n])
		if n < len(opusTagsMagic) {
			if err == nil {
				t.Fatalf("n=%d: nil error for an incomplete magic", n)
			}
			continue
		}
		if err != nil {
			t.Fatalf("n=%d: %v", n, err)
		}
		wantVendor := ""
		if n >= vendorEnd {
			wantVendor = tags.vendor
		}
		var wantComments []string
		for i, e := range ends {
			if e <= n {
				wantComments = append(wantComments, tags.comments[i])
			}
		}
		if got.vendor != wantVendor || !slices.Equal(got.comments, wantComments) {
			t.Fatalf("n=%d: got vendor %q comments %q, want %q %q", n, got.vendor, got.comments, wantVendor, wantComments)
		}
	}
	// A count of 2^31 or more must not turn negative where int is 32 bits.
	for _, count := range []uint32{0x80000000, 0xFFFFFFFF} {
		p := slices.Clone(b)
		binary.LittleEndian.PutUint32(p[vendorEnd:], count)
		got, err := parseCutOpusTags(p)
		if err != nil || !slices.Equal(got.comments, tags.comments) {
			t.Fatalf("count %#x: parseCutOpusTags = %q, %v, want all %d comments", count, got.comments, err, len(tags.comments))
		}
		if _, err := parseOpusTags(p); err == nil {
			t.Fatalf("count %#x: parseOpusTags = nil error, want error", count)
		}
	}
}

// TestParseOpusHeadFamily1 checks the parser accepts a mapping-family header and
// retains the mapping table, so third-party streams do not choke the reader.
func TestParseOpusHeadFamily1(t *testing.T) {
	b := []byte{
		'O', 'p', 'u', 's', 'H', 'e', 'a', 'd',
		1,    // version
		2,    // channels
		0, 0, // pre-skip
		0x80, 0xbb, 0, 0, // rate 48000
		0, 0, // gain
		1,    // family 1
		1,    // stream count
		1,    // coupled count
		0, 1, // channel mapping (2 bytes)
	}
	h, err := parseOpusHead(b)
	if err != nil {
		t.Fatalf("family 1 parse: %v", err)
	}
	if h.mappingFamily != 1 || h.streamCount != 1 || h.coupledCount != 1 || len(h.channelMapping) != 2 {
		t.Fatalf("family 1 fields wrong: %+v", h)
	}
}

// TestParseOpusHeadFamily1ChannelCounts checks every channel count from 1 to 255
// on a family-1 head with a complete mapping table: parseOpusHead accepts exactly
// 1 to 8 channels (RFC 7845 section 5.1.1.2) and rejects the rest with a plain
// error.
func TestParseOpusHeadFamily1ChannelCounts(t *testing.T) {
	for n := 1; n <= 255; n++ {
		b := opusHead{
			version: opusHeadVersion, channels: byte(n), inputSampleRate: 48000,
			mappingFamily: mappingFamily1, streamCount: 1, channelMapping: make([]byte, n),
		}.marshal()
		_, err := parseOpusHead(b)
		if want := n <= 8; (err == nil) != want {
			t.Fatalf("family 1 with %d channels: err = %v, want accepted = %v", n, err, want)
		}
		if errors.Is(err, opus.ErrUnsupported) || errors.Is(err, ErrNotOpus) {
			t.Fatalf("family 1 with %d channels: err = %v, want a plain error", n, err)
		}
	}
}

// family2Channels is the list of channel counts RFC 8486 section 3.3 allows for
// mapping family 2, copied from the RFC rather than computed, so the tests do not
// share the parser's formula.
var family2Channels = []int{
	1, 3, 4, 6, 9, 11, 16, 18, 25, 27, 36, 38, 49, 51, 64, 66,
	81, 83, 100, 102, 121, 123, 144, 146, 169, 171, 196, 198, 225, 227,
}

// TestParseOpusHeadFamily2ChannelCounts checks every channel count from 1 to 255
// on a family-2 head with a complete mapping table: parseOpusHead accepts exactly
// the RFC 8486 list and rejects the rest with a plain error.
func TestParseOpusHeadFamily2ChannelCounts(t *testing.T) {
	for n := 1; n <= 255; n++ {
		b := opusHead{
			version: opusHeadVersion, channels: byte(n), inputSampleRate: 48000,
			mappingFamily: mappingFamily2, streamCount: 1, channelMapping: make([]byte, n),
		}.marshal()
		_, err := parseOpusHead(b)
		if want := slices.Contains(family2Channels, n); (err == nil) != want {
			t.Fatalf("family 2 with %d channels: err = %v, want accepted = %v", n, err, want)
		}
		if errors.Is(err, opus.ErrUnsupported) || errors.Is(err, ErrNotOpus) {
			t.Fatalf("family 2 with %d channels: err = %v, want a plain error", n, err)
		}
	}
}

// TestOpusHeadMarshalRoundTripFamily1 pins that marshal emits the family-1 mapping
// table exactly as parseOpusHead reads it back, so a parsed family-1 head
// round-trips through marshal.
func TestOpusHeadMarshalRoundTripFamily1(t *testing.T) {
	want := opusHead{
		version:         opusHeadVersion,
		channels:        6,
		preSkip:         312,
		inputSampleRate: 48000,
		outputGain:      -256,
		mappingFamily:   1,
		streamCount:     4,
		coupledCount:    2,
		channelMapping:  []byte{0, 4, 1, 2, 3, 5},
	}
	b := want.marshal()
	if len(b) != opusHeadFamily0Len+2+int(want.channels) {
		t.Fatalf("marshal length = %d, want %d", len(b), opusHeadFamily0Len+2+int(want.channels))
	}
	got, err := parseOpusHead(b)
	if err != nil {
		t.Fatalf("parseOpusHead: %v", err)
	}
	if got.mappingFamily != want.mappingFamily || got.streamCount != want.streamCount ||
		got.coupledCount != want.coupledCount || got.channels != want.channels ||
		!bytes.Equal(got.channelMapping, want.channelMapping) {
		t.Fatalf("family-1 round-trip mismatch:\n got %+v\nwant %+v", got, want)
	}
}

// TestParseOpusHeadFamily1Truncated rejects a family-1 header that carries the base
// 19 bytes but is short of its declared mapping table, rather than reading out of
// bounds.
func TestParseOpusHeadFamily1Truncated(t *testing.T) {
	// 19-byte family-1 head (channels=6) with the streamCount/coupledCount bytes but
	// none of the 6 mapping bytes.
	b := []byte{
		'O', 'p', 'u', 's', 'H', 'e', 'a', 'd',
		1,    // version
		6,    // channels
		0, 0, // pre-skip
		0x80, 0xbb, 0, 0, // rate 48000
		0, 0, // gain
		1, // family 1
		4, // stream count
		2, // coupled count
		// mapping table (6 bytes) omitted: truncated
	}
	if _, err := parseOpusHead(b); err == nil {
		t.Fatal("parseOpusHead accepted a truncated family-1 mapping table; want an error")
	}
}
