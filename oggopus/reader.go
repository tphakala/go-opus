package oggopus

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"slices"
)

// containerReader parses an Ogg Opus stream from an io.Reader: it reassembles
// packets across page boundaries, exposes the OpusHead and OpusTags, and tracks
// the granule accounting needed for pre-skip and end-trim. It is
// codec-independent; turning packets into PCM is the decoder's job.
type containerReader struct {
	br *bufio.Reader

	serial    uint32
	serialSet bool
	head      opusHead
	tags      opusTags

	partial []byte // bytes of a packet still spanning pages
	// seq is the sequence number of the last page processPage took. It is read only
	// while partial holds a fragment, and only processPage fills partial, from a page
	// of the same pass: newContainerReader, repositionAt (so restart too) and
	// auxReader start with partial empty, so seq needs no reset when the reader is
	// rebuilt or moved.
	seq uint32
	// queue holds the packets completed on the current page. An audio packet whose
	// bytes all lie on the page aliases pg.body; a header packet or one completed
	// from earlier pages aliases arena.
	queue [][]byte
	qi    int // index of the next packet to serve from queue

	pg page // readPage scratch, reused for every page
	// arena holds owned copies of the packets in queue that pg.body cannot serve:
	// the header packets and a packet completed from earlier pages. It is
	// rewritten for every page.
	arena []byte

	// finalGranule is the granule position of the end-of-stream page when an audio
	// packet ends on it, and -1 otherwise. The end trim cuts the packets of that page
	// to it; a negative one (-1 means none) trims nothing.
	finalGranule int64
	sawEOS       bool

	// initialGranule is the granule position of the stream's first sample before the
	// pre-skip (RFC 7845 section 4.5), zero until initialKnown. processPage learns
	// it once, from the first audio page that completes a packet, and repositionAt
	// and restart keep it, so a reader moved by a seek still trims against the
	// stream's own start. setInitialGranule seeds it from the seek index, so a
	// landing page is never mistaken for the first one. Only newContainerReader
	// clears it.
	initialGranule int64
	initialKnown   bool

	// limit is the largest audio packet processPage assembles. newContainerReader
	// starts it at one stream's limit, which no single page reaches, and raises it
	// from OpusHead. Zero rejects every non-empty packet, so a reader built without
	// it fails rather than growing without bound.
	limit int
	// headers counts the header packets (OpusHead, then OpusTags) still to
	// complete. processPage keeps at most maxHeaderPacketLen bytes of each and drops
	// the rest, up to maxHeaderSpan, instead of failing. Zero means every packet is
	// audio.
	headers int
	// headerSpan counts the header bytes seen, kept or dropped, since the previous
	// header packet completed, plus the header of every page without segments. It is
	// reset only on completion, not when a page that does not continue the packet
	// drops a dangling fragment: resetting there would let pages that each drop the
	// last restart the count forever.
	headerSpan int
	// partialCut records that the header packet in partial lost bytes to the
	// maxHeaderPacketLen cut. resetPartial clears it with partial, so neither an
	// earlier header packet nor a dropped fragment passes it on.
	partialCut bool
	// tagsCut records that OpusTags lost bytes to the cut, so newContainerReader
	// parses it with parseCutOpusTags. processPage latches it from partialCut
	// where the second header packet completes.
	tagsCut bool

	// consumed counts the bytes of every page read so far (header, segment table
	// and body). After newContainerReader it is the length of the header pages, so
	// the first audio page begins at the stream's starting offset plus consumed.
	consumed int64

	// headerEOS records that a header page carried the end-of-stream flag, so the
	// stream ends before its first audio page. restart restores sawEOS from it.
	headerEOS bool
}

// Packet size limits. An Opus packet without padding is at most 61,298*N - 2
// bytes for N streams (RFC 7845 section 6): per stream, 48 frames of at most 1275
// bytes (internal/packet/parse.go:226, :330), a TOC byte, a code-3 count byte, 47
// two-byte frame lengths and a two-byte self-delimited last length. Section 6 also
// says a demuxer should treat a packet over rfcPacketLen bytes per stream as
// invalid unless it has a specific reason to allow extra padding. Code-3 padding
// is otherwise unbounded (internal/packet/parse.go:251-271), so the audio limit
// allows as much padding again.
const (
	rfcPacketLen = 61440
	// streamPacketLimit is the audio packet limit per Opus stream.
	streamPacketLimit = 2 * rfcPacketLen
	// maxHeaderPacketLen is how much of OpusHead or OpusTags is kept; the rest of
	// a longer one is read and dropped, up to maxHeaderSpan. RFC 7845 section 5.2
	// lets a reader ignore comments not fully inside the first 61,440 bytes of the
	// comment header.
	maxHeaderPacketLen = rfcPacketLen
	// maxHeaderSpan is how many bytes one header packet may span before reading
	// fails. It bounds read time, not memory (memory stays at maxHeaderPacketLen):
	// without it a header continued by endless full pages is read forever. Cover
	// art in OpusTags is a base64 METADATA_BLOCK_PICTURE, and a FLAC picture block
	// has a 24-bit length (under 16 MiB), which base64-encodes to under 22.4 MB, so
	// a picture copied from a FLAC file fits. opusfile and ffmpeg set no fixed
	// ceiling (ffmpeg libavformat/oggdec.c:306-314 doubles a buffer up to
	// UINT_MAX/2), so this is a policy bound above realistic tags. Dropped fragments
	// of a truncated header count toward it (see containerReader.headerSpan).
	maxHeaderSpan = 32 << 20
	// maxAudioSpan is how many bytes of whole pages, headers and segment tables
	// included, may go by without an audio packet ending before reading fails. Like
	// maxHeaderSpan it bounds read time: a page without segments, one with only empty
	// packets, one of a tail that is skipped and one that drops the fragment before it
	// all queue nothing, so a source that never stops sending them would be read
	// forever. On full pages the longest run a stream cut out of a longer one can hold
	// is the tail of a packet at the audio limit followed by another such packet:
	// 62,940,590 bytes for the 255 streams OpusHead can declare.
	maxAudioSpan = 64 << 20
)

// audioPacketLimit returns the largest audio packet processPage accepts for a
// stream with the given OpusHead: streamPacketLimit per Opus stream. A multistream
// packet is the concatenation of one sub-packet per stream, so the bound scales
// with the stream count. parseOpusHead leaves the count at zero for mapping family
// 0, which has one stream; the max also keeps a malformed head with a count of
// zero from producing a zero limit before newFrameDecoder rejects it.
func audioPacketLimit(h opusHead) int {
	return max(int(h.streamCount), 1) * streamPacketLimit
}

// maxReusedBuf is the largest capacity of the packet arena or the partial-packet
// buffer that a containerReader keeps. Each holds at most one audio packet at a
// time (partial the packet still spanning pages, the arena the one completed from
// them), so the limit keeps a buffer for a packet of up to two page bodies, which
// covers an unpadded packet of up to two Opus streams (at most 61,298*2 - 2 =
// 122,594 bytes, see the packet size limits above). Growing a slice can overshoot
// its need by a quarter plus 192 bytes (nextslicecap, runtime/slice.go:341, Go
// 1.27.3) and a large allocation is then rounded up to an 8 KiB page
// (roundupsize, runtime/msize.go:31), so the limit adds that headroom and such a
// buffer is never dropped. A larger one comes from a multistream or padded audio
// packet. processPage drops it once that packet is done, repositionAt drops it
// when a seek moves the reader, and newContainerReader does not carry it over from
// a previous reader, so one such packet does not pin its memory for the rest of
// the stream or in a pooled Decoder.
const maxReusedBuf = 2*maxPageBodyLen + 2*maxPageBodyLen/4 + 16<<10

// minPacketBuf is the capacity a containerReader gives its arena and its
// partial-packet buffer up front. Only header packets and packets continued from
// an earlier page are copied into them, and 8 KiB holds every packet this
// package's encoder writes (at most maxPacketBytes, 7656 bytes, codec.go:66), so
// reading the audio of such a stream does not grow them. A longer packet grows
// them as needed.
const minPacketBuf = 8 << 10

// newContainerReader reads and validates the OpusHead and OpusTags header
// packets, leaving the reader positioned at the first audio packet. A first
// packet without the OpusHead magic returns an error wrapping ErrNotOpus. A header
// packet spanning more than maxHeaderSpan bytes returns an error wrapping
// ErrPacketTooLarge. An OpusTags cut at maxHeaderPacketLen keeps whichever of its
// vendor and comments lie wholly inside the kept bytes, and fails only on a bad
// magic.
//
// br is the buffered source. The reader's buffers are sized here for the largest
// page, the most packets a page can complete and minPacketBuf bytes of carried
// packet (see presize). reuse, when not nil, is a reader of an earlier stream
// whose page, packet and queue buffers are recycled when they are within
// maxReusedBuf and whose struct is overwritten; the caller must not use it
// afterwards.
func newContainerReader(br *bufio.Reader, reuse *containerReader) (*containerReader, error) {
	cr := reuse
	if cr == nil {
		cr = new(containerReader)
	}
	cr.resetArena()
	cr.resetPartial()
	*cr = containerReader{br: br, finalGranule: granuleNone, pg: page{raw: cr.pg.raw}, arena: cr.arena, queue: cr.queue[:0], partial: cr.partial,
		limit: streamPacketLimit, headers: 2}
	cr.presize()
	hp, err := cr.nextRawPacket()
	if err != nil {
		return nil, headerErr("OpusHead", err)
	}
	head, err := parseOpusHead(hp)
	if err != nil {
		return nil, err
	}
	// Set before OpusTags is read, so audio sharing its page (which RFC 7845
	// section 3 forbids) is held to the audio limit too.
	cr.limit = audioPacketLimit(head)
	tp, err := cr.nextRawPacket()
	if err != nil {
		return nil, headerErr("OpusTags", err)
	}
	var tags opusTags
	if cr.tagsCut {
		// RFC 7845 section 5.2 lets a reader ignore the comments not wholly inside
		// the first 61,440 bytes, so a cut OpusTags keeps the rest and needs only
		// its magic.
		tags, err = parseCutOpusTags(tp)
	} else {
		tags, err = parseOpusTags(tp)
	}
	if err != nil {
		return nil, err
	}
	cr.head = head
	cr.tags = tags
	cr.headerEOS = cr.sawEOS
	return cr, nil
}

// presize grows the reader's buffers, which must be empty, so that reading pages
// does not grow them: the page buffer to the largest page, the queue to the most
// packets one page completes (each ends at a lacing value below 255, so at most
// one per segment), and the arena and partial to minPacketBuf. slices.Grow keeps
// a buffer that is already large enough.
func (cr *containerReader) presize() {
	cr.pg.raw = slices.Grow(cr.pg.raw[:0], maxPageLen)
	cr.queue = slices.Grow(cr.queue[:0], maxPageSegments)
	cr.arena = slices.Grow(cr.arena[:0], minPacketBuf)
	cr.partial = slices.Grow(cr.partial[:0], minPacketBuf)
}

// resetPartial empties partial, dropping it when a packet that spanned several
// pages grew it past maxReusedBuf, and clears partialCut with it.
func (cr *containerReader) resetPartial() {
	cr.partialCut = false
	if cap(cr.partial) > maxReusedBuf {
		cr.partial = nil
	} else {
		cr.partial = cr.partial[:0]
	}
}

// resetArena empties the arena, dropping it when a packet that spanned several
// pages grew it past maxReusedBuf. Queue slots past the current length may still
// alias a dropped arena, so they are cleared too.
func (cr *containerReader) resetArena() {
	if cap(cr.arena) > maxReusedBuf {
		clear(cr.queue[:cap(cr.queue)])
		cr.arena = nil
	} else {
		cr.arena = cr.arena[:0]
	}
}

// restart rebinds the reader to r, which must be positioned at the first audio
// page, in the state newContainerReader left it in. That state has no queued
// packet, no partial one and no granule position only when the header pages hold no
// audio, which the callers guarantee: seeking, the only caller, refuses a stream
// whose OpusTags page carries audio (Decoder.tagsBad). The initial granule is kept.
func (cr *containerReader) restart(r io.Reader) {
	cr.repositionAt(r)
	cr.sawEOS = cr.headerEOS
}

// nextPacket returns the next audio packet, or io.EOF when the stream ends. The
// packet aliases the reader's page buffer or arena and is valid until the next
// call to nextPacket or nextRawPacket, which may read a page into them.
func (cr *containerReader) nextPacket() ([]byte, error) {
	return cr.nextRawPacket()
}

// totalSamples reports the playable sample count per channel at 48 kHz derived
// from the granule accounting (final granule minus the initial granule and the
// pre-skip). Once processPage has read the end-of-stream page, before the packets
// on it are returned (so fill can trim them), the boolean is true unless the final
// granule is negative.
// A final granule below the initial granule has no meaningful count: the total is
// negative, which fill reads as no end trim.
func (cr *containerReader) totalSamples() (int64, bool) {
	if !cr.sawEOS || cr.finalGranule < 0 {
		return 0, false
	}
	if cr.finalGranule < cr.initialGranule {
		return -1, true
	}
	return cr.finalGranule - cr.initialGranule - int64(cr.head.preSkip), true
}

// setInitialGranule records the initial granule the seek index measured.
func (cr *containerReader) setInitialGranule(g0 int64) {
	cr.initialGranule, cr.initialKnown = g0, true
}

// nextRawPacket returns the next reassembled packet from the logical stream,
// reading pages as needed and adding the size of each page read to consumed. It
// serves the OpusHead and OpusTags packets too; newContainerReader consumes those
// before returning. Like nextPacket, the returned packet is valid only until the
// next call. It fails with ErrPacketTooLarge once it has read more than maxAudioSpan
// bytes of pages without queuing a packet; a header packet fails at maxHeaderSpan
// first (processPage). After an error the reader is not resumable: a later call
// could read on from the middle of the failed page or packet.
func (cr *containerReader) nextRawPacket() ([]byte, error) {
	start := cr.consumed
	for {
		if cr.qi < len(cr.queue) {
			p := cr.queue[cr.qi]
			cr.qi++
			return p, nil
		}
		if cr.sawEOS {
			return nil, io.EOF
		}
		if cr.consumed-start > maxAudioSpan {
			cr.partial = nil // released as in packetTooLarge
			return nil, fmt.Errorf("%w: no audio packet ends within %d bytes of pages", ErrPacketTooLarge, maxAudioSpan)
		}
		pg := &cr.pg
		if err := readPage(cr.br, pg); err != nil {
			return nil, err // io.EOF here means a clean end with no EOS page
		}
		cr.consumed += int64(pageHeaderFixedLen + len(pg.segTable) + len(pg.body))
		if err := cr.processPage(pg); err != nil {
			return nil, err
		}
	}
}

// repositionAt rebinds the reader to r, which must be positioned at a page
// boundary, and drops all packet state and the granule position seen so far, so
// the next page read starts clean. It keeps the parsed headers and serial. It also
// releases packet buffers grown past maxReusedBuf and restores the sizes
// newContainerReader gave the buffers.
func (cr *containerReader) repositionAt(r io.Reader) {
	cr.br.Reset(r)
	cr.queue = cr.queue[:0]
	cr.qi = 0
	cr.resetPartial()
	cr.resetArena()
	cr.presize()
	cr.sawEOS = false
	cr.finalGranule = granuleNone
}

// processPage reassembles the packets that complete on one page into the queue
// and updates the granule and end-of-stream accounting. The tail of an audio packet
// whose start was never read (a page that continues a packet when none is pending)
// is dropped, not queued. An audio packet still pending when the next page does not
// follow the previous one in sequence (pages are missing or repeated) is dropped
// too, and that page's continued bytes are skipped, so bytes of different packets
// are never joined. An audio packet whose bytes all lie on pg aliases pg.body, so
// pg must not be rewritten while the queue is in use; the packet that continues to
// the next page is copied into partial. An audio packet longer than cr.limit fails
// with ErrPacketTooLarge; a header packet is cut to maxHeaderPacketLen instead
// (recorded in partialCut), and fails with ErrPacketTooLarge only once it spans
// more than maxHeaderSpan. A page without segments carries nothing: a packet pending
// before it is still pending after it, unless the sequence number shows a gap. An
// empty audio packet is dropped. pageScanner.carriesPosition reads the rules for a
// pending audio packet backwards; keep the two in step.
func (cr *containerReader) processPage(pg *page) error {
	if !cr.serialSet {
		cr.serial = pg.serial
		cr.serialSet = true
		if pg.flags&flagBOS == 0 {
			return errors.New("oggopus: first page missing BOS flag")
		}
	} else if pg.serial != cr.serial {
		return fmt.Errorf("oggopus: unexpected serial %#08x (chained or multiplexed streams are unsupported)", pg.serial)
	}

	gap := pg.sequence != cr.seq+1
	cr.seq = pg.sequence

	// A packet was left dangling and this page does not continue it: the previous
	// packet was truncated. Or, for audio, the sequence number does not follow the
	// previous page's, so pages between are missing or this one repeats one, and the
	// bytes that open this page belong to a packet whose start is gone or to the rest
	// of a packet whose middle is gone. Either way drop the fragment rather than fuse
	// across the gap. A repeated page counts as a gap: the tail it brings of a packet
	// begun on an earlier page is skipped, and the packets that start and complete
	// on it are queued again. A header packet is left to the header handling, as for
	// skip below: it is joined across the gap and its parse decides, so a joined
	// OpusTags that lost no bytes is parsed strictly, and one whose lengths no longer
	// fit fails NewDecoder with a plain error; one longer than 61,440 bytes is cut to
	// that size, needs only its magic, and keeps the comments wholly inside the kept
	// bytes.
	truncated := pg.flags&flagContinued == 0 && len(pg.segTable) > 0
	if len(cr.partial) > 0 && (truncated || (gap && cr.headers == 0)) {
		cr.resetPartial()
	}
	// The opposite mismatch: the page continues a packet but none is pending, so it
	// begins with the tail of a packet whose start was never read. The stream was
	// cut out of a longer one (RFC 7845 section 4.5), or pages before this one are
	// missing, which includes a fragment the check above just dropped. Those bytes
	// are not a packet, so the lacing values up to the end of that packet are
	// skipped. A header packet is left to the header handling.
	skip := pg.flags&flagContinued != 0 && len(cr.partial) == 0 && cr.headers == 0

	if cr.headers > 0 && len(pg.segTable) == 0 {
		// The loop below counts segment bytes only, so without this endless pages
		// without segments ahead of a header packet's end would be read forever.
		if err := cr.spanHeader(pageHeaderFixedLen); err != nil {
			return err
		}
	}

	hdrs := cr.headers
	cr.queue = cr.queue[:0]
	cr.qi = 0
	// The arena is rewritten for every page. One that a packet spanning several
	// pages grew far larger than a page is dropped rather than held for the rest
	// of the stream.
	cr.resetArena()
	// An audio packet whose bytes all lie on this page is queued as a slice of
	// pg.body, which stays valid until the next readPage. Header packets and a
	// packet completed from earlier pages are assembled in partial and copied
	// into the arena. start is the first body byte not yet in partial or the
	// queue.
	off, start := 0, 0
	for _, l := range pg.segTable {
		seg := pg.body[off : off+int(l)]
		off += int(l)
		if skip {
			// A lacing value below 255 ends the packet; a page of 255s leaves it
			// open, and the next page, continued again, is skipped the same way.
			start = off
			skip = l == maxSegmentLen
			continue
		}
		// The check runs on the packet's length so far, partial plus its bytes on
		// this page, before anything is kept, so partial never exceeds the limit.
		// Acceptance of an audio packet depends on its length alone, not on how pages
		// split it; a header packet is cut instead, and only its total span
		// (headerSpan) can fail it.
		limit := cr.limit
		if cr.headers > 0 {
			limit = maxHeaderPacketLen
			if err := cr.spanHeader(len(seg)); err != nil {
				return err
			}
		}
		if len(cr.partial) > limit-(off-start) {
			if cr.headers == 0 {
				return cr.packetTooLarge()
			}
			seg = seg[:limit-len(cr.partial)] // a header packet is cut; only its span can fail it
			cr.partialCut = true
		}
		if cr.headers == 0 && len(cr.partial) == 0 {
			// An audio packet that started on this page.
			if l < maxSegmentLen {
				// An empty packet is malformed (RFC 7845 section 3). It is dropped
				// because decoding it would insert loss concealment.
				if off > start {
					cr.queue = append(cr.queue, pg.body[start:off:off])
				}
				start = off
			}
			continue
		}
		cr.partial = append(cr.partial, seg...)
		start = off
		if l < maxSegmentLen {
			if cr.headers > 0 {
				if cr.headers == 1 {
					// The second header packet is OpusTags (newContainerReader starts
					// headers at 2); resetPartial below clears partialCut.
					cr.tagsCut = cr.partialCut
				}
				cr.headers--
				cr.headerSpan = 0
			}
			// Copied, not aliased: a packet that starts later on this page and
			// continues to the next is written into partial.
			n := len(cr.arena)
			cr.arena = append(cr.arena, cr.partial...)
			cr.queue = append(cr.queue, cr.arena[n:len(cr.arena):len(cr.arena)])
			cr.resetPartial() // the multi-page packet it held is complete
		}
	}
	// The packet that started on this page and continues to the next moves to
	// partial, because the next readPage overwrites pg.body. Its length passed the
	// limit check above.
	if start < len(pg.body) {
		cr.partial = append(cr.partial, pg.body[start:]...)
	}

	cr.endPage(pg, hdrs)
	return nil
}

// spanHeader adds n bytes to headerSpan and fails with ErrPacketTooLarge once the
// header packet being read spans more than maxHeaderSpan bytes.
func (cr *containerReader) spanHeader(n int) error {
	cr.headerSpan += n
	if cr.headerSpan > maxHeaderSpan {
		return fmt.Errorf("%w: a header packet spans more than %d bytes", ErrPacketTooLarge, maxHeaderSpan)
	}
	return nil
}

// endPage updates the granule and end-of-stream accounting once the packets of pg
// are queued. hdrs is the number of header packets that were pending before pg.
func (cr *containerReader) endPage(pg *page, hdrs int) {
	// The queue also holds the header packets this page completed: all hdrs that were
	// pending, ahead of the audio, when an audio packet ends on it.
	audioEnded := len(cr.queue) > hdrs
	if !cr.initialKnown && audioEnded {
		// The first page that completes an audio packet. Any failure leaves the
		// initial granule 0, so sequential decoding accepts what it accepted before:
		// the seek index reports these streams.
		cr.initialKnown = true
		if g0, _, fault := initialGranule(pg.granule, pg.flags&flagEOS != 0, cr.queue[hdrs:]); fault == initOK {
			cr.initialGranule = g0
		}
	}
	// Read trims only the packets of the end-of-stream page, so only that page's
	// position is kept, and only when it has packets. An earlier one must not trim the
	// packets of an end-of-stream page that has no position.
	if pg.flags&flagEOS != 0 {
		cr.sawEOS = true
		if audioEnded {
			cr.finalGranule = pg.granule
		}
	}
}

// auxReader returns a reader over br for the same logical stream as cr, for a pass
// that must not disturb cr's buffers or position. It holds audio packets to cr's
// limit and expects br to start at an audio page. It does not learn the initial
// granule: the passes that need it call initialGranule themselves.
func (cr *containerReader) auxReader(br *bufio.Reader) *containerReader {
	return &containerReader{br: br, serial: cr.serial, serialSet: true, finalGranule: granuleNone, limit: cr.limit, initialKnown: true}
}

// packetTooLarge returns the limit error and releases the partial packet, so a
// pooled Decoder does not pin it. The Decoder latches the error, so the reader is
// not read on from the middle of the packet.
func (cr *containerReader) packetTooLarge() error {
	cr.partial = nil
	return fmt.Errorf("%w: a packet spanning pages exceeds %d bytes", ErrPacketTooLarge, cr.limit)
}

// headerErr wraps an error from reading a header packet, mapping a premature EOF
// to a clearer "truncated" message.
func headerErr(which string, err error) error {
	if errors.Is(err, io.EOF) {
		return fmt.Errorf("oggopus: stream ended before %s", which)
	}
	return fmt.Errorf("oggopus: reading %s: %w", which, err)
}
