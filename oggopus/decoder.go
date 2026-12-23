package oggopus

import (
	"bufio"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"slices"
	"strings"
)

// Decoder implements io.Reader and io.WriterTo, the go-flac pcm.Decoder shape.
var (
	_ io.Reader   = (*Decoder)(nil)
	_ io.WriterTo = (*Decoder)(nil)
)

// OutputSampleRate is the sample rate of all decoded PCM, in Hz. RFC 7845
// defines the pre-skip, every granule position, and the decode output at 48 kHz
// regardless of the informational input sample rate recorded in OpusHead, so
// Read and WriteTo always produce 48 kHz PCM. The constant is untyped so it
// compares directly with Info.OutputSampleRate (uint32) and with int sample
// rates. Label decoded PCM with this, never with Info.InputSampleRate.
const OutputSampleRate = 48000

// sourceBufSize is the size of the buffer a Decoder reads a source other than a
// *bufio.Reader through. It matches the 64 KiB stream buffers of go-wav (v1.1.0)
// and go-mp3 (v0.2.0) and is larger than the biggest
// Ogg page (maxPageLen), so a page is never read around the buffer. A Decoder
// allocates it once and keeps it for its life; Reset only re-points it.
const sourceBufSize = 64 << 10

// Info reports the stream parameters parsed from OpusHead.
type Info struct {
	Channels         int    // decoded channel count (mapping family 0: 1 or 2)
	InputSampleRate  uint32 // original source rate recorded in OpusHead (informational; 0 if unspecified); NOT the decode output rate
	OutputSampleRate uint32 // rate of the decoded PCM in Hz; always 48000 (OutputSampleRate)
	PreSkip          int    // samples to discard at the start, at 48 kHz
	OutputGain       int16  // gain in units of 1/256 dB (Q7.8), already applied to the decoded PCM
}

// Tag is one OpusTags user comment: a field name and its value, carried in the
// stream as "NAME=value" (RFC 7845 section 5.2). Tags are an ordered list rather
// than a map because the comment header preserves order and permits repeated
// names (for example several ARTIST fields). Names are case-insensitive by the
// RFC but are returned in the case the stream stored them (ffmpeg writes title
// and artist in lower case), so compare them with strings.EqualFold. Values are
// the stored bytes verbatim: RFC 7845 requires UTF-8, but the decoder does not
// validate it, so a stream written by another tool may yield a value that is not
// valid UTF-8. To write comments, set Config.Comments.
type Tag struct {
	Name  string
	Value string
}

// Decoder reads an Ogg Opus stream from an io.Reader and yields interleaved
// little-endian int16 PCM at 48 kHz, implementing io.Reader and io.WriterTo. It
// is shaped like go-flac's pcm.Decoder.
//
// NewDecoder parses and validates the headers, Info reports the stream
// parameters, and Vendor and Tags return the OpusTags vendor string and comments
// (of an OpusTags over 61,440 bytes, only those wholly within its first 61,440
// bytes).
// The packet->PCM conversion goes through the codec seam (codec.go), which wraps
// the public opus.Decoder. Output is always 48 kHz, the rate RFC 7845
// defines the pre-skip and every granule position at, whatever OpusHead's
// informational input-sample-rate field says. A Decoder is not safe for
// concurrent use.
//
// # Length and seeking
//
// When the reader given to NewDecoder or Reset is an io.ReadSeeker whose Seek
// works (the position is queried when the Decoder is bound to the source),
// Length reports the exact sample count of a well-formed stream (Length describes
// malformed ones), and SeekToSample and SeekToSampleExact reposition the decoder
// at a sample index. All three cover the first logical
// stream only, matching sequential decoding, which stops at the first end-of-stream
// page; links are told apart by serial number, as described for Length. For any
// other source they return ErrSeekUnsupported and the Decoder decodes sequentially
// as before. Callers that never call them see no change.
//
// Both seek methods land on the exact sample, but SeekToSample rebuilds the codec
// state from a short stretch of audio before the target, so its output can differ
// slightly from sequential decoding. SeekToSampleExact yields exactly the samples
// sequential decoding does, at a cost linear in the distance it decodes.
type Decoder struct {
	cr   *containerReader
	dec  frameDecoder // nil until init succeeds, and after a failed Reset
	info Info

	pcmBuf      []byte        // backing array fill writes into; kept across Reset, grown by init when a stream needs more
	pcm         []byte        // view of pcmBuf awaiting delivery
	br          *bufio.Reader // source read buffer, kept across Reset and re-pointed at each source
	preSkipLeft int           // pre-skip samples per channel still to drop
	delivered   int64         // per-channel index of the next sample: the samples produced so far, counted from where a seek landed; saturates at the largest int64, and once limit is known never passes it unless it was already past it
	limit       int64         // total output samples per channel, or -1 until known; SeekToSample presets it to Length when Length comes from an end trim, and fill may lower it

	// Seeking state. rs is nil unless the source is a working io.ReadSeeker. idx is
	// built lazily by Length or the first seek and is valid only for the bound
	// source (Reset clears it). scan is the scratch window for page scans, kept
	// across Reset and rebound to each source.
	rs      io.ReadSeeker
	idx     seekIndex
	scan    *pageScanner
	skipTo  int64 // per-channel index below which decoded samples are discarded
	atEnd   bool  // a seek positioned the decoder at end of stream
	err     error // sticky error latched by a failed seek, cleared by the next successful one
	tagsBad bool  // audio data shares the OpusTags page (RFC 7845 section 3 violation)
	// inSequence is true only while the codec and container state equal those of
	// a sequential decode from the stream start with no error latched and not at a
	// seek's end of stream. SeekToSampleExact decodes forward from the current
	// position only while it holds. Every path that latches d.err or sets atEnd
	// clears it.
	inSequence bool
}

// NewDecoder reads and validates the OpusHead and OpusTags headers from r and
// returns a Decoder positioned at the first audio packet. A stream whose first
// packet is not an OpusHead returns an error wrapping ErrNotOpus.
//
// Whether r supports Length and the seek methods is decided here: r must implement
// io.Seeker and answer Seek(0, io.SeekCurrent). Offsets are then relative to the
// position of r at this call, so a stream embedded in a larger source works.
//
// The codec state and two PCM buffers sized for the longest Opus frame are
// allocated here: about 59 KiB (mono) to 68 KiB (stereo) of codec state per Opus
// stream, about 26 KiB more per Decoder for a channel mapping family other than 0,
// and 23,040 bytes per channel. Reset describes when it reuses them and when it rebuilds them.
// The page and packet buffers, about 86 KiB, are allocated here too and kept
// between packets, across seeks and across Reset; an OpusHead or OpusTags
// packet over 8 KiB grows the packet buffers when it is read. A packet
// continued from an earlier page that is longer than 8 KiB, and than any such
// packet before it, grows the packet buffers to fit; the buffers kept stay
// under about 450 KiB. An audio packet longer than two page bodies (about 127
// KiB), which only a multistream or padded stream has, needs buffers of its own
// size until the Decoder has read past it, at most the size limit described for
// ErrPacketTooLarge. Such buffers may then be released, and the next continued
// packet allocates new ones until Reset, or a seek that starts reading at
// another page, restores the initial ones. Once the first Read has decoded a
// packet, Read and WriteTo calls that return no error allocate nothing for a
// CELT, SILK or hybrid stream, also after SeekToSample or SeekToSampleExact
// reposition it, except when a continued packet grows the buffers as above.
// Seeks that return no error allocate nothing either, whether or not they land
// on a page, once Length or an earlier seek has built the stream's index (Reset
// discards it), except when a continued packet grows the buffers as above.
// OpusHead and OpusTags are cut as the package documentation describes, which
// also covers the header packet size and the channel mapping families that make
// NewDecoder fail.
// Length and the seek methods read through a further window of about 128 KiB,
// allocated by the first such call and kept across Reset.
//
// Unless r is a *bufio.Reader, it is also read through a 64 KiB buffer that the
// Decoder allocates once and that Reset reuses, so a program holding many Decoders
// should budget that much more for each. That buffer reads ahead: the Decoder may
// take up to 64 KiB from r beyond the pages it has parsed, including bytes after
// the end of the stream. To decode a stream that other data follows in r, such as
// a chained stream for a later Reset, pass a *bufio.Reader: the Decoder reads it
// page by page, so once it has decoded a stream that ends with an end-of-stream
// page, the bytes after that page are still in the reader. Without that page the
// Decoder may read into whatever follows. A NewDecoder or Reset that fails may
// already have consumed bytes from r.
func NewDecoder(r io.Reader) (*Decoder, error) {
	d := &Decoder{}
	if err := d.init(r, nil, nil); err != nil {
		return nil, err
	}
	return d, nil
}

// Reset rebinds the Decoder to a new source r, re-parsing its OpusHead and
// OpusTags headers, so one Decoder can decode many independent streams. Its source
// read buffer (used when r is not a *bufio.Reader), its decoded-PCM buffer (grown
// when the new stream needs more than it holds) and the container's page and packet
// buffers are reused, and so is the page-scan window that Length and the seek
// methods read through. The codec and its own PCM buffer are reset and reused
// when the new stream has the same layout (the same channel count for mapping
// family 0; the same family, channel count, stream count, coupled count and
// mapping table otherwise) and rebuilt when it does not; the output is the same as
// from a new Decoder either way. It mirrors Encoder.Reset and
// the sibling pcm.Decoder.Reset in go-wav, go-flac, and go-aac: the pooling path
// for a "many short clips" workload.
//
// The codec and container reader are cleared first, so a Reset that fails partway
// (a nil source, or headers that will not parse) leaves a Decoder that reports its
// uninitialized error on the next Read rather than one still bound to the previous
// stream, and the next Reset builds a new codec. A stream whose first packet is not
// an OpusHead returns an error wrapping ErrNotOpus.
//
// Seekability is re-evaluated for the new source and everything cached about the
// previous stream (its length and page layout) is discarded, as is any error
// latched by a failed seek.
func (d *Decoder) Reset(r io.Reader) error {
	prev, prevDec := d.cr, d.dec
	d.cr = nil
	if d.br != nil {
		d.br.Reset(nil) // drop the previous source now; init binds the new one
	}
	d.dec = nil
	d.rs = nil
	d.idx = seekIndex{}
	d.skipTo = 0
	d.atEnd = false
	d.inSequence = false
	d.err = nil
	if d.scan != nil {
		d.scan.rebind(nil) // invalidate the window and drop the previous source
	}
	d.tagsBad = false
	// Clear info too, so a Reset that fails partway does not leave Info reporting
	// the previous stream's parameters (init only repopulates it on success). This
	// matches go-flac and go-aac, whose decoders zero their info up front.
	d.info = Info{}
	d.pcm = d.pcm[:0]
	return d.init(r, prev, prevDec)
}

// release drops every reference a Decoder holds to the caller's source, so a
// Decoder parked in decoderPool does not keep a file or network buffer reachable:
// the source behind d.br, d.rs and the scan window, the caller's *bufio.Reader the
// container reader reads through, and the parsed OpusTags, which Vendor and Tags
// read but no caller can reach on a pooled Decoder, and whose strings would
// otherwise stay live. It keeps the read buffer, the PCM buffer, the codec and the container's
// page and packet buffers, with the arena and the partial-packet buffer trimmed to
// maxReusedBuf, so a call that ends right after a large multistream packet does
// not park that packet's memory in the pool.
//
// A released Decoder must be Reset before any other use. It does not latch an
// error: it is meant for a Decoder about to go back to decoderPool, which no
// caller can read from.
func (d *Decoder) release() {
	if d.br != nil {
		d.br.Reset(nil)
	}
	d.rs = nil
	if d.scan != nil {
		d.scan.rebind(nil)
	}
	if d.cr != nil {
		d.cr.br = nil
		d.cr.tags = opusTags{}
		d.cr.resetArena()
		d.cr.resetPartial()
	}
}

// init parses and validates the container headers from r and populates the
// decoder's per-stream state. It backs both NewDecoder and Reset, so the two agree
// on header handling and on rejecting a nil source before any read. It sizes
// d.pcmBuf for the longest Opus frame of the stream's channel count, keeping a
// larger one, so Reset retains that buffer across streams, and binds d.br
// (allocated on first use) to r unless r is already a *bufio.Reader. reuse, when
// not nil, is the previous stream's container reader, whose buffers the new one
// recycles; reuseDec, when not nil, is the previous stream's codec, which is reset
// and kept when the new stream has the same layout.
//
// It also decides seekability: r is kept for Length and the seek methods only when it
// is an io.ReadSeeker that reports its position, and the first audio page's offset
// is recorded from the header pages the container reader consumed.
func (d *Decoder) init(r io.Reader, reuse *containerReader, reuseDec frameDecoder) error {
	// Reject a nil source up front; otherwise the first container read dereferences
	// a nil io.Reader and panics.
	if r == nil {
		return errNilReader
	}
	// Capture seekability from r itself, before it may be wrapped in the Decoder's
	// read buffer.
	// An io.Seeker that cannot report its position (a pipe behind *os.File) is not
	// seekable for our purposes.
	var rs io.ReadSeeker
	var base int64
	if s, ok := r.(io.ReadSeeker); ok {
		if pos, err := s.Seek(0, io.SeekCurrent); err == nil {
			rs, base = s, pos
		}
	}
	// A caller's *bufio.Reader is read directly, so page reads stop after the
	// end-of-stream page and whatever follows stays in the caller's reader (a chained
	// stream, a trailer). Any other source is read through d.br. It is made with a
	// nil source and pointed at r by Reset, so it is always the Decoder's own:
	// bufio.NewReaderSize(r, n) would hand back a caller's *bufio.Reader that is
	// already large enough, and a later Reset would rebind it.
	src, ok := r.(*bufio.Reader)
	if ok && src == nil {
		return errNilReader
	}
	if !ok {
		if d.br == nil {
			d.br = bufio.NewReaderSize(nil, sourceBufSize)
		}
		d.br.Reset(r)
		src = d.br
	}
	cr, err := newContainerReader(src, reuse)
	if err != nil {
		if src == d.br {
			d.br.Reset(nil) // do not keep a source the Decoder failed to bind reachable
		}
		return err
	}
	dec, err := frameDecoderFor(reuseDec, cr.head)
	if err != nil {
		if src == d.br {
			d.br.Reset(nil)
		}
		return err
	}
	dec.setGain(cr.head.outputGain) // zero too: a reused codec still has the previous stream's gain
	// 120 ms of decoded PCM, so fill never grows pcmBuf once decoding has started.
	if need := 2 * maxFrameSamples48k * int(cr.head.channels); cap(d.pcmBuf) < need {
		d.pcmBuf = make([]byte, 0, need)
	}
	d.rs = rs
	if d.scan != nil {
		d.scan.rebind(rs)
	}
	d.idx = seekIndex{audioStart: base + cr.consumed}
	// Audio packets sharing the OpusTags page break the granule arithmetic the
	// seek path relies on (RFC 7845 section 3 requires the comment header to end
	// its page). Sequential decoding is unaffected.
	d.tagsBad = cr.qi < len(cr.queue) || len(cr.partial) > 0
	d.skipTo = 0
	d.atEnd = false
	d.inSequence = true
	d.err = nil
	d.cr = cr
	d.dec = dec
	d.preSkipLeft = int(cr.head.preSkip)
	d.delivered = 0
	d.limit = -1
	d.info = Info{
		Channels:         int(cr.head.channels),
		InputSampleRate:  cr.head.inputSampleRate,
		OutputSampleRate: OutputSampleRate,
		PreSkip:          int(cr.head.preSkip),
		OutputGain:       cr.head.outputGain,
	}
	return nil
}

// Info returns the stream parameters parsed from OpusHead.
func (d *Decoder) Info() Info { return d.info }

// Vendor returns the OpusTags vendor string, verbatim and not validated as UTF-8.
// It returns "" when the stream declared an empty vendor, when the vendor of a
// cut OpusTags does not fit in its first 61,440 bytes, on a zero Decoder and after
// a failed Reset.
func (d *Decoder) Vendor() string {
	if d.cr == nil {
		return ""
	}
	return d.cr.tags.vendor
}

// Tags returns the OpusTags user comments in stream order, duplicates included,
// each split at its first '=' into a Tag. A comment without '=' yields its whole
// text as Name and an empty Value. Values are verbatim (see Tag).
//
// An OpusTags longer than 61,440 bytes, usually because of embedded cover art
// (METADATA_BLOCK_PICTURE), keeps only the comments wholly inside its first
// 61,440 bytes, as RFC 7845 section 5.2 permits. Tags returns nil when the stream
// has no comments (a vendor-only OpusTags), when no comment of a cut OpusTags
// fits in those bytes, on a zero Decoder and after a failed Reset.
//
// Each call returns a new slice, so changing it does not change the Decoder. The
// tags do not change as the Decoder reads or seeks; Reset replaces them.
func (d *Decoder) Tags() []Tag {
	if d.cr == nil || len(d.cr.tags.comments) == 0 {
		return nil
	}
	tags := make([]Tag, len(d.cr.tags.comments))
	for i, c := range d.cr.tags.comments {
		tags[i].Name, tags[i].Value, _ = strings.Cut(c, "=")
	}
	return tags
}

// Read fills p with interleaved little-endian int16 PCM at 48 kHz, applying the
// pre-skip drop, the end-trim, and the OpusHead output gain. It returns io.EOF
// when the stream is exhausted.
//
// The end trim cuts the packets of the end-of-stream page to that page's granule
// position. Nothing is trimmed when the stream has no such page, when no packet
// ends on it, or when its position is negative (-1 means none) or below the initial
// granule position plus the pre-skip. An empty audio packet, which RFC 7845
// section 3 makes malformed, is dropped.
//
// The output rate is always 48000 (OutputSampleRate), whatever OpusHead's
// informational input rate says; label decoded PCM with Info().OutputSampleRate,
// never with Info().InputSampleRate.
//
// After a failed seek, Read returns the error that seek latched until the next
// successful SeekToSample, SeekToSampleExact or Reset. After a seek to the end of
// the stream it returns io.EOF. After Read returns an error wrapping
// ErrPacketTooLarge it keeps returning it until a successful seek or Reset.
func (d *Decoder) Read(p []byte) (int, error) {
	if d.dec == nil {
		return 0, errUninitialized
	}
	if d.err != nil {
		return 0, d.err
	}
	for len(d.pcm) == 0 {
		done, err := d.fill()
		if err != nil {
			return 0, err
		}
		if done {
			return 0, io.EOF
		}
	}
	n := copy(p, d.pcm)
	d.pcm = d.pcm[n:]
	return n, nil
}

// WriteTo streams the whole decoded output to w, implementing io.WriterTo so a
// caller can io.Copy a Decoder to a sink. The PCM written to w is interleaved
// little-endian int16 at 48 kHz (OutputSampleRate); see Read, which also describes
// the error a failed seek leaves behind. It never issues a zero-length
// Write: a packet whose samples are all dropped is skipped.
func (d *Decoder) WriteTo(w io.Writer) (int64, error) {
	if d.dec == nil {
		return 0, errUninitialized
	}
	if d.err != nil {
		return 0, d.err
	}
	var written int64
	for {
		for len(d.pcm) == 0 {
			done, err := d.fill()
			if err != nil {
				return written, err
			}
			if done {
				return written, nil
			}
		}
		n, err := w.Write(d.pcm)
		written += int64(n)
		d.pcm = d.pcm[n:]
		if err != nil {
			return written, err
		}
	}
}

// fill decodes the next packet into d.pcm, applying the pre-skip drop at the
// start and the granule end-trim at the end. After a seek it also discards the
// pre-roll samples before the target index (skipTo); the end trim runs first, so
// samples past the limit are neither dropped as pre-roll nor counted in
// d.delivered. It reports done when the stream is fully consumed or a seek
// positioned the decoder at its end. It latches an ErrPacketTooLarge in d.err.
func (d *Decoder) fill() (done bool, err error) {
	if d.atEnd {
		return true, nil
	}
	pkt, err := d.cr.nextPacket()
	if err != nil {
		if errors.Is(err, io.EOF) {
			return true, nil
		}
		// A packet that failed leaves state a fresh sequential decode would not reach
		// without hitting the same failure, so an exact seek must restart.
		d.inSequence = false
		if errors.Is(err, ErrPacketTooLarge) {
			// Latched: the next call would drop the rest of the packet and carry on
			// with the one after it, a silent gap in the audio, or read on through
			// another maxAudioSpan bytes of pages without audio.
			d.err = err
		}
		return false, err
	}
	samples, err := d.dec.decodeFrame(pkt)
	if err != nil {
		d.inSequence = false
		return false, err
	}
	// The limit is learned at the end-of-stream page. A SeekToSample preset
	// (Length) is lowered to a smaller nonnegative total, the end trim of an
	// earlier end-of-stream page of a same-serial chain, where sequential decoding
	// stops. It is never raised, and never lowered to a negative total, which
	// means no trim: SeekToSample still stops at Length.
	if total, ok := d.cr.totalSamples(); ok && (d.limit < 0 || (total >= 0 && total < d.limit)) {
		d.limit = total
	}
	perChan := len(samples) / d.info.Channels

	// Drop leading pre-skip samples spread across the first packets.
	if d.preSkipLeft > 0 {
		drop := min(d.preSkipLeft, perChan)
		samples = samples[drop*d.info.Channels:]
		perChan -= drop
		d.preSkipLeft -= drop
	}
	// End-trim so the total delivered equals finalGranule minus the initial granule
	// and the pre-skip. It runs before the pre-roll drop, so a sample past the limit
	// is neither dropped as pre-roll nor counted in delivered. The floor is taken in
	// int64 before converting: a limit learned only at the EOS page can sit further
	// below delivered than a 32-bit int holds. The test compares the room left under
	// the limit, not delivered plus the packet: after a seek delivered starts at a
	// position taken from a granule, which the stream chooses, so that sum can pass
	// the largest int64.
	if d.limit >= 0 && int64(perChan) > d.limit-d.delivered {
		keep := int(max(d.limit-d.delivered, 0))
		samples = samples[:keep*d.info.Channels]
		perChan = keep
	}
	// Discard the pre-roll after a seek: decoded samples before the target index
	// only warm the codec up. The minimum is taken in int64 before converting.
	if d.delivered < d.skipTo {
		drop := int(min(d.skipTo-d.delivered, int64(perChan)))
		samples = samples[drop*d.info.Channels:]
		perChan -= drop
		d.delivered += int64(drop)
	}
	// Saturate: delivered can start at a granule position near the largest int64,
	// a stream with no end-of-stream page is never trimmed, and a count that wrapped
	// negative would sit below skipTo again.
	d.delivered += min(int64(perChan), math.MaxInt64-d.delivered)

	// Build the bytes from the start of pcmBuf, not of d.pcm: Read and WriteTo
	// advance d.pcm, which would shrink its capacity to the undelivered tail and
	// reallocate on every packet. init sizes pcmBuf for the longest frame, so this
	// Grow does not allocate.
	buf := slices.Grow(d.pcmBuf[:0], 2*len(samples))
	for _, s := range samples {
		buf = binary.LittleEndian.AppendUint16(buf, uint16(s))
	}
	d.pcmBuf = buf
	d.pcm = buf
	return false, nil
}
