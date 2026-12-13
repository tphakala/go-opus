package oggopus

import (
	"encoding/binary"
	"fmt"

	"github.com/tphakala/go-opus/opus"
)

// RFC 7845 identification and comment header magic signatures.
const (
	opusHeadMagic = "OpusHead"
	opusTagsMagic = "OpusTags"
	// opusHeadFamily0Len is the exact OpusHead size for channel mapping family
	// 0 (no mapping table): magic (8) + version (1) + channels (1) + pre-skip
	// (2) + input sample rate (4) + output gain (2) + mapping family (1).
	opusHeadFamily0Len = 19
	// opusHeadVersion is the RFC 7845 identification header version go-opus emits.
	opusHeadVersion = 1
	// mappingFamily0 is the mono/stereo mapping family: no mapping table, 1 or 2
	// channels only.
	mappingFamily0 = 0
	// mappingFamily1 is the surround family with a mapping table (RFC 7845 section
	// 5.1.1.2).
	mappingFamily1 = 1
	// mappingFamily2 is the ambisonics family with a mapping table (RFC 8486
	// section 3.1).
	mappingFamily2 = 2
	// mappingFamily255 is the family of unidentified channels with a mapping table
	// (RFC 7845 section 5.1.1.3).
	mappingFamily255 = 255
)

// opusHead is the parsed RFC 7845 identification header. go-opus emits channel
// mapping family 0 only; the parser additionally accepts families 1, 2 and 255 so
// it does not choke on third-party streams, retaining the mapping table for
// callers that inspect it. It rejects family 3, the reserved families, and a
// channel count the family does not allow.
type opusHead struct {
	version         byte
	channels        byte
	preSkip         uint16
	inputSampleRate uint32
	outputGain      int16
	mappingFamily   byte

	// Present only when mappingFamily != 0.
	streamCount    byte
	coupledCount   byte
	channelMapping []byte
}

// marshal serialises h as an OpusHead packet. Family 0 (the only family the
// encoder emits) is the fixed opusHeadFamily0Len bytes; a non-zero mapping family
// additionally appends the mapping table (stream count, coupled count, and one
// mapping byte per channel), the RFC 7845 section 5.1 layout parseOpusHead reads
// back, so a parsed family-1 head round-trips through marshal.
func (h opusHead) marshal() []byte {
	n := opusHeadFamily0Len
	if h.mappingFamily != mappingFamily0 {
		n += 2 + int(h.channels)
	}
	b := make([]byte, n)
	copy(b, opusHeadMagic)
	b[8] = h.version
	b[9] = h.channels
	binary.LittleEndian.PutUint16(b[10:12], h.preSkip)
	binary.LittleEndian.PutUint32(b[12:16], h.inputSampleRate)
	binary.LittleEndian.PutUint16(b[16:18], uint16(h.outputGain))
	b[18] = h.mappingFamily
	if h.mappingFamily != mappingFamily0 {
		b[19] = h.streamCount
		b[20] = h.coupledCount
		copy(b[21:21+int(h.channels)], h.channelMapping)
	}
	return b
}

// parseOpusHead decodes an OpusHead packet. It validates the magic, a supported
// major version, the channel count families 0, 1 and 2 allow, and that the mapping
// table fits the packet, and never reads out of bounds on a truncated or hostile
// packet. A packet that lacks the OpusHead magic
// (including one shorter than the magic) returns an error wrapping ErrNotOpus; an
// unsupported channel mapping family (3, or reserved 4 to 254) returns one
// wrapping opus.ErrUnsupported; every other failure is a plain error.
func parseOpusHead(b []byte) (opusHead, error) {
	if len(b) < len(opusHeadMagic) || string(b[:len(opusHeadMagic)]) != opusHeadMagic {
		return opusHead{}, fmt.Errorf("%w: bad OpusHead magic %q", ErrNotOpus, b[:min(len(b), len(opusHeadMagic))])
	}
	if len(b) < opusHeadFamily0Len {
		return opusHead{}, fmt.Errorf("oggopus: OpusHead too short (%d bytes)", len(b))
	}
	h := opusHead{
		version:         b[8],
		channels:        b[9],
		preSkip:         binary.LittleEndian.Uint16(b[10:12]),
		inputSampleRate: binary.LittleEndian.Uint32(b[12:16]),
		outputGain:      int16(binary.LittleEndian.Uint16(b[16:18])),
		mappingFamily:   b[18],
	}
	// The major version lives in the top four bits; a nonzero major version is a
	// stream this decoder cannot interpret (RFC 7845 section 5.1).
	if h.version&0xf0 != 0 {
		return opusHead{}, fmt.Errorf("oggopus: unsupported OpusHead major version %d", h.version>>4)
	}
	if h.channels == 0 {
		return opusHead{}, fmt.Errorf("oggopus: OpusHead channel count is zero")
	}
	// Family 3 carries a demixing matrix where the other families carry a mapping
	// table, and needs a projection decoder (libopus opus_projection_decoder.c)
	// that go-opus does not have. Families 4 to 254 are reserved and a demuxer
	// SHOULD NOT decode them (RFC 7845 section 5.1.1.4). Checked before the table is
	// read, so such a head is never misread as a mapping or reported as truncated.
	switch h.mappingFamily {
	case mappingFamily0, mappingFamily1, mappingFamily2, mappingFamily255:
	default:
		return opusHead{}, fmt.Errorf("oggopus: channel mapping family %d is not supported: %w", h.mappingFamily, opus.ErrUnsupported)
	}
	if h.mappingFamily == mappingFamily0 {
		if h.channels > 2 {
			return opusHead{}, fmt.Errorf("oggopus: mapping family 0 requires 1 or 2 channels, got %d", h.channels)
		}
		return h, nil
	}
	// RFC 7845 section 5.1.1.2 defines family 1 for 1 to 8 channels, and RFC 8486
	// section 3.3 limits family 2 to the ambisonic channel counts. Family 255 has no
	// count rule beyond the mapping table.
	switch {
	case h.mappingFamily == mappingFamily1 && h.channels > 8:
		return opusHead{}, fmt.Errorf("oggopus: channel mapping family 1 allows at most 8 channels, got %d (RFC 7845)", h.channels)
	case h.mappingFamily == mappingFamily2 && !ambisonicChannelCount(int(h.channels)):
		return opusHead{}, fmt.Errorf("oggopus: mapping family 2 does not allow %d channels (RFC 8486)", h.channels)
	}
	// Families 1, 2 and 255 carry a mapping table: stream count, coupled count, and one
	// mapping byte per channel.
	if len(b) < opusHeadFamily0Len+2+int(h.channels) {
		return opusHead{}, fmt.Errorf("oggopus: OpusHead mapping table truncated for family %d", h.mappingFamily)
	}
	h.streamCount = b[19]
	h.coupledCount = b[20]
	h.channelMapping = make([]byte, h.channels)
	copy(h.channelMapping, b[21:21+int(h.channels)])
	return h, nil
}

// ambisonicChannelCount reports whether n is a channel count mapping family 2
// allows: (1+k)^2 ambisonic channels plus an optional non-diegetic stereo pair,
// for k from 0 to 14 (RFC 8486 section 3.3), so 1, 3, 4, 6, 9, 11 and so on up to
// 227. libopus v1.6.1 applies the same rule when it encodes ambisonics
// (validate_ambisonics, src/opus_multistream_encoder.c:110).
func ambisonicChannelCount(n int) bool {
	for k := 0; k <= 14; k++ {
		if acn := (1 + k) * (1 + k); n == acn || n == acn+2 {
			return true
		}
	}
	return false
}

// opusTags is the parsed RFC 7845 comment header: a vendor string and an ordered
// list of "TAG=value" user comments.
type opusTags struct {
	vendor   string
	comments []string
}

// marshal serialises t as an OpusTags packet.
func (t opusTags) marshal() []byte {
	size := len(opusTagsMagic) + 4 + len(t.vendor) + 4
	for _, c := range t.comments {
		size += 4 + len(c)
	}
	b := make([]byte, 0, size)
	b = append(b, opusTagsMagic...)
	b = appendUint32(b, uint32(len(t.vendor)))
	b = append(b, t.vendor...)
	b = appendUint32(b, uint32(len(t.comments)))
	for _, c := range t.comments {
		b = appendUint32(b, uint32(len(c)))
		b = append(b, c...)
	}
	return b
}

// checkOpusTagsMagic reports an error unless b starts with the OpusTags magic.
func checkOpusTagsMagic(b []byte) error {
	if m := b[:min(len(b), len(opusTagsMagic))]; string(m) != opusTagsMagic {
		return fmt.Errorf("oggopus: bad OpusTags magic %q", m)
	}
	return nil
}

// parseOpusTags decodes an OpusTags packet. Every length field is bounds-checked
// against the remaining input so a corrupt count cannot trigger an out-of-range
// read; trailing bytes after the declared comment list are ignored (RFC 7845
// permits padding, and unlike Vorbis there is no framing bit).
func parseOpusTags(b []byte) (opusTags, error) {
	if err := checkOpusTagsMagic(b); err != nil {
		return opusTags{}, err
	}
	t, err := parseOpusTagsBody(b)
	if err != nil {
		return opusTags{}, err
	}
	return t, nil
}

// parseCutOpusTags decodes an OpusTags packet that processPage cut at
// maxHeaderPacketLen. It keeps whichever of the vendor string and the comments
// lie wholly inside b, ignoring the rest as RFC 7845 section 5.2 permits, so only
// a bad magic fails it.
func parseCutOpusTags(b []byte) (opusTags, error) {
	if err := checkOpusTagsMagic(b); err != nil {
		return opusTags{}, err
	}
	t, _ := parseOpusTagsBody(b)
	return t, nil
}

// parseOpusTagsBody decodes the fields after the magic of b. It returns what it
// parsed before the first field that does not fit in b, together with that
// field's error, so the strict and the cut parse share one reading of the
// layout.
func parseOpusTagsBody(b []byte) (opusTags, error) {
	pos := len(opusTagsMagic)
	var t opusTags
	if pos+4 > len(b) {
		return t, fmt.Errorf("oggopus: OpusTags too short (%d bytes)", len(b))
	}
	vendorLen := int(binary.LittleEndian.Uint32(b[pos : pos+4]))
	pos += 4
	if vendorLen < 0 || vendorLen > len(b)-pos {
		return t, fmt.Errorf("oggopus: OpusTags vendor length %d overruns packet", vendorLen)
	}
	t.vendor = string(b[pos : pos+vendorLen])
	pos += vendorLen

	if pos+4 > len(b) {
		return t, fmt.Errorf("oggopus: OpusTags missing comment count")
	}
	// Unsigned, so a count of 2^31 or more does not turn negative where int is 32
	// bits; the loop stops at the first comment that does not fit anyway.
	count := binary.LittleEndian.Uint32(b[pos : pos+4])
	pos += 4
	// Every comment takes at least its 4-byte length, so the bytes present bound
	// the allocation as well as the cap.
	t.comments = make([]string, 0, min((len(b)-pos)/4, int(min(count, 1024))))
	for i := range count {
		if pos+4 > len(b) {
			return t, fmt.Errorf("oggopus: OpusTags comment %d length truncated", i)
		}
		clen := int(binary.LittleEndian.Uint32(b[pos : pos+4]))
		pos += 4
		if clen < 0 || clen > len(b)-pos {
			return t, fmt.Errorf("oggopus: OpusTags comment %d length %d overruns packet", i, clen)
		}
		t.comments = append(t.comments, string(b[pos:pos+clen]))
		pos += clen
	}
	return t, nil
}

// appendUint32 appends v to b in little-endian order.
func appendUint32(b []byte, v uint32) []byte {
	return append(b, byte(v), byte(v>>8), byte(v>>16), byte(v>>24))
}
