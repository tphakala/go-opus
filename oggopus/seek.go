package oggopus

import (
	"bufio"
	"bytes"
	"errors"
	"fmt"
	"io"
	"math"
)

const (
	// maxPageLen is the largest possible encoded page: fixed header, a full segment
	// table and a full body.
	maxPageLen = pageHeaderFixedLen + maxPageSegments + maxPageBodyLen
	// scanWindow is the size of the scratch window page scans read through. It
	// holds at least one whole page wherever a page starts inside its first half.
	scanWindow = 2 * maxPageLen
	// seekPreRoll is the number of samples per channel the codec decodes and
	// discards before the target: 1.28 s. RFC 7845 section 4.6 recommends at least
	// 80 ms, but the codec state rebuilt from 80 ms is still far from the sequential
	// state on tonal content. Measured on this library's CELT output, the residual
	// stops shrinking at about 1.28 s, so a longer pre-roll only costs time.
	seekPreRoll = 61440
)

// seekIndex is what the first Length or seek call learns about the bound
// stream. It is valid only for the source passed to the latest NewDecoder or Reset.
type seekIndex struct {
	ready      bool
	audioStart int64 // absolute offset of the first audio page
	linkEnd    int64 // absolute offset just past the last page of the first logical stream
	length     int64 // samples per channel, as the Decoder.Length doc defines it
	start      int64 // initial granule position (RFC 7845 section 4.5): granules minus start count samples from the first decoded one
	trimmed    bool  // the last page that carries a granule position is an end-of-stream page: Read end-trims to it and length comes from it; false when length was counted
	err        error // a deterministic rejection of the stream, returned on every call
}

// pageRef locates one CRC-valid page in the source.
type pageRef struct {
	off, end   int64
	granule    int64
	serial     uint32
	sequence   uint32
	hasGranule bool // granule >= 0 and at least one packet completes on the page
	tailOnly   bool // the only packet that completes on the page began on an earlier one
	open       bool // a packet is unfinished at the end of the page; valid when openKnown
	openKnown  bool // false when only the pages before this one tell (page.leavesOpen)
	eos        bool // the page carries the end-of-stream flag
}

// pageScanner reads and parses pages from the raw source through one reused
// window, remembering the last window so neighbouring pages cost no extra reads.
type pageScanner struct {
	rs    io.ReadSeeker
	buf   []byte
	off   int64
	n     int
	eof   bool // the window reaches the end of the source
	valid bool
}

// rebind points s at a new source and drops everything it cached but the buffer.
// The window is keyed on offset alone, so any cached bytes would be served for the
// new stream, even when rs is the same reader re-pointed at different data.
func (s *pageScanner) rebind(rs io.ReadSeeker) { *s = pageScanner{rs: rs, buf: s.buf} }

func (d *Decoder) scanner() *pageScanner {
	if d.scan == nil {
		d.scan = &pageScanner{rs: d.rs}
	}
	return d.scan
}

// window returns the bytes starting at off: up to scanWindow of them, and at least
// maxPageLen unless the source ends first.
func (s *pageScanner) window(off int64) ([]byte, error) {
	if s.valid && off >= s.off && off < s.off+int64(s.n) {
		if rem := s.off + int64(s.n) - off; rem >= maxPageLen || s.eof {
			return s.buf[off-s.off : s.n], nil
		}
	}
	if s.buf == nil {
		s.buf = make([]byte, scanWindow)
	}
	s.valid = false
	if _, err := s.rs.Seek(off, io.SeekStart); err != nil {
		return nil, err
	}
	n, err := io.ReadFull(s.rs, s.buf)
	switch {
	case err == nil:
		s.eof = false
	case errors.Is(err, io.EOF), errors.Is(err, io.ErrUnexpectedEOF):
		s.eof = true
	default:
		return nil, err
	}
	s.off, s.n, s.valid = off, n, true
	return s.buf[:n], nil
}

func refOf(pg *page, off int64, n int) pageRef {
	open, openKnown := pg.leavesOpen()
	return pageRef{
		off:        off,
		end:        off + int64(n),
		granule:    pg.granule,
		serial:     pg.serial,
		sequence:   pg.sequence,
		hasGranule: pg.hasGranule(),
		tailOnly:   pg.tailOnly(),
		open:       open,
		openKnown:  openKnown,
		eos:        pg.flags&flagEOS != 0,
	}
}

// pageAt parses the page that starts exactly at off. It reports ok false, with a
// nil error, when no valid page starts there.
func (s *pageScanner) pageAt(off int64) (ref pageRef, ok bool, err error) {
	buf, err := s.window(off)
	if err != nil {
		return pageRef{}, false, err
	}
	pg, n, perr := parsePage(buf)
	if perr != nil {
		return pageRef{}, false, nil //nolint:nilerr // not a page at this offset is a result, not a failure
	}
	return refOf(&pg, off, n), true, nil
}

var capture = []byte(capturePattern)

// findForward returns the first CRC-valid page whose start offset is in
// [from, bound), or ok false. The page itself may extend past bound.
func (s *pageScanner) findForward(from, bound int64) (ref pageRef, ok bool, err error) {
	pos := from
	for pos < bound {
		buf, err := s.window(pos)
		if err != nil {
			return pageRef{}, false, err
		}
		if len(buf) == 0 {
			return pageRef{}, false, nil
		}
		lim := len(buf)
		if int64(lim) > bound-pos {
			lim = int(bound - pos)
		}
		i := 0
		moved := false
		for i < lim {
			j := bytes.Index(buf[i:min(len(buf), lim+len(capture)-1)], capture)
			if j < 0 {
				break
			}
			c := i + j
			if c >= lim {
				break
			}
			pg, n, perr := parsePage(buf[c:])
			if perr == nil {
				return refOf(&pg, pos+int64(c), n), true, nil
			}
			if errors.Is(perr, errShortPage) && c > 0 && len(buf)-c < maxPageLen && !s.eof {
				// The page may fit once the window starts here.
				pos += int64(c)
				moved = true
				break
			}
			i = c + 1
		}
		if !moved {
			adv := lim
			if lim == len(buf) && !s.eof {
				// A capture pattern may start in the last bytes of a full window and
				// end in the next one, so the next window starts a pattern early.
				adv = max(lim-(len(capture)-1), 1)
			}
			pos += int64(adv)
		}
	}
	return pageRef{}, false, nil
}

// findBackward returns the last CRC-valid page that starts at or after floor and
// ends at or before end, or ok false. It searches the cached window first when that
// covers the bytes before end, so stepping back over pages one by one reads each
// part of the source about once.
func (s *pageScanner) findBackward(floor, end int64) (ref pageRef, ok bool, err error) {
	start := max(floor, end-scanWindow)
	if s.valid && s.off < end && end <= s.off+int64(s.n) {
		start = max(floor, s.off)
	} else {
		s.valid = false // it does not reach end, so read afresh from start
	}
	for end > floor {
		buf, err := s.window(start)
		if err != nil {
			return pageRef{}, false, err
		}
		n := min(int64(len(buf)), end-start)
		buf = buf[:n]
		i := len(buf)
		for i >= len(capture) {
			c := bytes.LastIndex(buf[:i], capture)
			if c < 0 {
				break
			}
			if pg, pn, perr := parsePage(buf[c:]); perr == nil {
				return refOf(&pg, start+int64(c), pn), true, nil
			}
			i = c + len(capture) - 1
		}
		if start == floor {
			return pageRef{}, false, nil
		}
		// Step back, overlapping by the largest page so a page straddling the
		// window edge is seen whole by the next window. end never grows: a cached
		// window can start less than a page before it. The new start is below the
		// old one, so every step but the first reads a new window.
		end = min(end, start+maxPageLen-1)
		start = max(floor, end-scanWindow)
	}
	return pageRef{}, false, nil
}

// carriesPosition reports whether p carries a granule position as Decoder.Length
// defines it: one of zero or more on a page where the reader ends a packet. The
// page alone settles that unless the only packet that ends on it was continued from
// an earlier page. The reader has such a packet when it saw the start and no page is
// missing or repeated since, so the pages before p are read back to the nearest one
// that tells whether a packet was left open; for a packet the reader has, that is the
// page it starts on. floor is the first audio page: a packet continued there has no
// start. This is processPage's rule for a pending packet, read backwards; keep the
// two in step.
//
// The reader fails before it reaches p when damaged data or a page of another
// stream lies in between. It then has no say about p, and the position is trusted
// like that of any page Length does not read up to.
//
// The pages read back over end no packet, so no two calls for different pages read
// the same ones, and measuring a link stays linear in its size.
func (s *pageScanner) carriesPosition(p pageRef, floor int64) (bool, error) {
	if !p.hasGranule || !p.tailOnly {
		return p.hasGranule, nil
	}
	for p.off > floor {
		q, ok, err := s.findBackward(floor, p.off)
		switch {
		case err != nil:
			return false, err
		case !ok || q.end != p.off || q.serial != p.serial:
			return true, nil // damaged data or another stream's page before p
		case p.sequence != q.sequence+1:
			return false, nil
		case q.openKnown:
			return q.open, nil
		}
		p = q // q cannot tell either
	}
	return false, nil
}

// Length returns the number of samples per channel at 48 kHz that Read and WriteTo
// yield over the whole first logical stream: the pre-skip is excluded and the
// granule end-trim applied, so the result equals the sequential decode length
// exactly. For a stream with several chained links only the first counts, as in
// sequential decoding. Links are told apart by serial number: the first link ends
// at the first page of a different serial. A chain whose links share one serial is
// treated as one stream and measured over every link, from its last pages as
// described below. Read still stops at the first end-of-stream page, and seeks can
// land in a later link, so on such a chain Length can differ from what Read yields.
// A stream whose first end-of-stream page comes before the end of any audio
// packet, for example one with the flag on the OpusTags page, has length 0 (unless
// the OpusTags page holds audio data, which is refused as described below).
//
// It needs the reader given to NewDecoder or Reset to be an io.ReadSeeker whose
// Seek works, including Seek relative to the end; otherwise it returns an error
// wrapping ErrSeekUnsupported. It also returns ErrSeekUnsupported for a stream
// with audio data on the OpusTags page, for one whose final granule position is
// below the initial granule position plus the pre-skip (in a stream that ends with
// an end-of-stream page, a granule position below -1 on a page after the last one
// that carries a position counts as the final one, so such a stream is refused),
// for one in which no audio page carries a granule position of zero or more
// although the first audio page passes its check (it carries the end-of-stream
// flag and a negative position), for one whose length is counted (see below) and
// whose granule positions fall below the initial one or overflow the sample count,
// and for one in which a packet that Length has to measure has no readable duration
// (opus.PacketDuration fails on it): a packet on the first audio page that
// completes one, or a packet counted as described below. A stream that starts at a
// nonzero granule position (cropped or joined, RFC 7845 section 4.5) is supported:
// sample indexes count from the first sample after the pre-skip. A first audio
// page that section 4.5 forbids (a packet completes on it but it has no granule
// position, or its granule position is below its samples without the
// end-of-stream flag) returns an error that does not wrap ErrSeekUnsupported; the
// Decoder stays usable for sequential decoding. The first audio page is checked
// after the source and the OpusTags page and before the rest of the stream, for a
// missing granule position (-1), then an unreadable packet, then a granule
// position below its samples: its error is the one returned even when a condition
// about later pages also holds. A zero-value Decoder returns an error.
//
// The first call finds the last page of the stream with a CRC-verified backward
// scan, through the source directly: the read position is restored afterwards (a
// failed restore is latched as described for SeekToSample), so Read output is the
// same whether or not Length was called. The result is cached for the bound stream;
// a source that grows afterwards is not re-measured.
//
// A page carries a granule position when a packet ends on it and the position is
// zero or more (RFC 7845 section 4.4). One of zero or more on a page where no
// packet ends, such as an end-of-stream page without content, is ignored, by Read
// too. An empty packet does not count, and neither does one whose start is missing
// or whose pages are not numbered in sequence, because Read drops both. Where Read
// fails inside a packet, on damaged data or a page of another stream, the position
// of the page the packet ends on is trusted.
//
// When the last page that carries a position also has the end-of-stream flag, that
// position is the final one and gives the length (unless a position below -1
// follows it, as described above); on a single link it is also the position Read
// end-trims to. Length trusts it, so a malformed stream whose granule exceeds what
// it can decode reports more than sequential decoding yields, and one whose final
// granule position is below what its earlier pages hold reports less: Read and
// SeekToSampleExact have delivered those pages before they reach it, while
// SeekToSample stops at Length.
//
// Otherwise, with the same exception, nothing is trimmed and the length is counted:
// the stream has no end-of-stream page, or that page has no position (-1), or no
// packet ends on it. The count is the granule position of the next-to-last page
// that carries one, less the initial granule position, plus the packets that
// complete after that page, or every packet when only one page carries one, and in
// both cases less the pre-skip (not below zero). The position the count starts from
// is trusted in the same way as a final one. Neither sequential decoding nor
// SeekToSample end-trims such a stream, except at an end-of-stream page earlier in
// it (the chain described above).
//
// When a packet completes but no audio page carries a granule position of zero or
// more, Length returns the first audio page's error described above (a missing
// position, an unreadable packet, or a position below its samples without the
// end-of-stream flag), or, when that page carries a negative position and the
// end-of-stream flag, an error wrapping ErrSeekUnsupported. When no packet
// completes on the link's audio pages (a fragment the reader drops does not
// count, nor does an empty packet), Length returns 0, or the error it meets while
// reading them. Length does not read every page: it checks the first audio page
// that completes a packet and measures from the end of the link, so a stream that
// is damaged in between can report a length and still fail in Read.
func (d *Decoder) Length() (int64, error) {
	if d.dec == nil {
		return 0, errUninitialized
	}
	if d.rs == nil {
		return 0, ErrSeekUnsupported
	}
	if err := d.ensureIndex(); err != nil {
		return 0, err
	}
	return d.idx.length, nil
}

// SeekToSample positions the decoder so the next Read returns the sample at index
// sampleIndex (per channel, counted from the first sample after the pre-skip) and
// returns that index. A sampleIndex at or past Length lands at the end of the
// stream and returns Length; the next Read returns io.EOF.
//
// It bisects the stream's pages by granule position (RFC 7845 section 4.6), lands
// on the last page that ends at least 1.28 s (61440 samples) before the target,
// resets the codec and decodes and discards up to the target, all before
// returning. The next Read starts at exactly sampleIndex, unless decoding ends
// before it as described below. For a target too close to the start for such a
// page to exist, the decoder restarts at the first audio page and the output is
// bit-identical to sequential decoding. A restart does not read the header pages
// again: they were read when the source was bound.
//
// Otherwise the codec state is rebuilt from the pre-roll alone. The output usually
// equals sequential decoding exactly, but this is not guaranteed: on some
// stationary content (steady tones, stereo especially) small differences can
// persist for as long as the stream is read. Use SeekToSampleExact when the output
// must match sequential decoding exactly. Streams written by this package use
// large pages (up to about 255 packets), so a seek can decode and discard up to a
// page of audio beyond the pre-roll, for example 5 s for a 64 kbps mono stream of
// 20 ms frames and 30.6 s for a 16 kbps constant-bitrate mono stream of 120 ms
// frames.
//
// It needs a seekable source as described for Length and returns the same errors
// for the same reasons; a negative sampleIndex returns ErrInvalidSeek. Those
// errors, and any error from reading the stream's tail while indexing it, leave
// the decoder unchanged, except that a failure to restore the read position is
// latched like the failures below. A failure after the source has been
// repositioned (an I/O error, a corrupt page or packet, a limit described for
// ErrPacketTooLarge) is latched: Read and WriteTo return it until the next
// successful SeekToSample, SeekToSampleExact or Reset. Seeks trust the stream's
// granule positions; a malformed stream can land on the wrong sample. When
// decoding ends before sampleIndex although Length is larger (granule positions
// that claim more audio than the stream holds, or, on a same-serial chain, an
// end-of-stream page that decoding reaches before the target), the seek returns the
// index decoding ended at, below sampleIndex, with a nil error, and the next Read
// returns io.EOF.
// On such a chain a target far enough past the first link can land in a later
// link instead, past the end-of-stream page where sequential decoding stops, so
// the seek can return the target and Read go on with audio sequential decoding
// never yields. The index a seek returns where decoding ended counts from the
// position of the page it landed on, so when positions jump or fall it can lie
// above or below the end that sequential decoding reaches. Only the first logical
// stream is covered, and links are told apart by serial as described for Length.
func (d *Decoder) SeekToSample(sampleIndex int64) (int64, error) {
	if err := d.seekCheck(sampleIndex); err != nil {
		return 0, err
	}
	d.inSequence = false
	if sampleIndex >= d.idx.length {
		return d.seekToEnd(d.idx.length), nil
	}
	// Sequential decoding trims only the packets of an end-of-stream page. When
	// Length comes from such a trim, the limit starts at Length, so the seek stops
	// there; fill may lower it at an earlier end-of-stream page. A counted Length
	// is no limit: it can be below what Read yields.
	limit := int64(-1)
	if d.idx.trimmed {
		limit = d.idx.length
	}

	var land pageRef
	var haveLanding bool
	if pre := sampleIndex - seekPreRoll; pre >= 0 {
		var err error
		if land, haveLanding, err = d.chooseLanding(pre); err != nil {
			return d.seekFailed(err)
		}
	}
	if !haveLanding {
		// Decode from the start, applying the pre-skip, exactly as sequential
		// decoding does.
		if err := d.rewind(); err != nil {
			return d.seekFailed(err)
		}
		d.resetForSeek(sampleIndex, d.info.PreSkip, 0, limit)
	} else {
		if _, err := d.rs.Seek(land.off, io.SeekStart); err != nil {
			return d.seekFailed(err)
		}
		d.cr.repositionAt(d.rs)
		if err := readPage(d.cr.br, &d.cr.pg); err != nil {
			return d.seekFailed(err)
		}
		if err := d.cr.processPage(&d.cr.pg); err != nil {
			return d.seekFailed(err)
		}
		// The packets that complete on this page start before its granule; the
		// partial packet at its end is the first one the decoder needs.
		d.cr.queue = d.cr.queue[:0]
		d.cr.qi = 0
		d.resetForSeek(sampleIndex, 0, d.samplePos(land.granule), limit)
	}

	return d.decodeToTarget(sampleIndex)
}

// SeekToSampleExact positions the decoder so the next Read returns the sample at
// index sampleIndex, as SeekToSample does, but the bytes Read and WriteTo yield
// from there on are identical to those of decoding the stream sequentially from
// its start. It returns that index. A sampleIndex at or past Length lands at the
// end of the stream and returns Length; the next Read returns io.EOF.
//
// It decodes forward from the current position when sampleIndex is at or after the
// next whole sample Read would return (a sample the caller has partly read counts
// as behind it) and nothing has disturbed the codec state since the decoder was
// bound or last seeked exactly: no SeekToSample, no seek to the end of the stream,
// no failed seek and no read error. Otherwise it restarts at the first audio page
// and decodes from there. Either way the cost is
// linear in the samples decoded, up to everything before sampleIndex, unlike
// SeekToSample, which decodes a bounded pre-roll. The result, whether output,
// error or position, does not depend on earlier calls.
//
// It needs a seekable source as described for Length and returns the same errors
// for the same reasons; a negative sampleIndex returns ErrInvalidSeek and leaves
// the decoder unchanged. A failure after the decoder has started moving (an I/O
// error, a corrupt page or packet) is latched like those of SeekToSample. When
// decoding ends before sampleIndex although Length is larger, it returns the index
// decoding ended at with a nil error, as SeekToSample does, and the next Read
// returns io.EOF. Only the first logical stream is covered, and a Decoder must not
// be used concurrently.
func (d *Decoder) SeekToSampleExact(sampleIndex int64) (int64, error) {
	if err := d.seekCheck(sampleIndex); err != nil {
		return 0, err
	}
	if sampleIndex >= d.idx.length {
		return d.seekToEnd(d.idx.length), nil
	}

	// delivered is the index just past the samples in d.pcm. A Read that stopped
	// inside a sample leaves its tail first in d.pcm; the whole samples after it
	// start at delivered-whole, so earlier indexes are out of reach.
	frame := int64(2 * d.info.Channels)
	whole := int64(len(d.pcm)) / frame
	if d.inSequence && sampleIndex >= d.delivered-whole {
		if sampleIndex <= d.delivered {
			// Inside the buffered samples: drop the bytes before sampleIndex.
			d.pcm = d.pcm[int64(len(d.pcm))-(d.delivered-sampleIndex)*frame:]
			return sampleIndex, nil
		}
		d.pcm = d.pcm[:0]
		d.skipTo = sampleIndex
	} else {
		if err := d.rewind(); err != nil {
			return d.seekFailed(err)
		}
		// A limit of -1 lets fill learn the end trim from the container, as
		// sequential decoding does, so the decoder is in sequence again.
		d.resetForSeek(sampleIndex, d.info.PreSkip, 0, -1)
		d.inSequence = true
	}

	return d.decodeToTarget(sampleIndex)
}

// rewind points the container reader at the first audio page of the bound source,
// as a decoder that has just been bound to it. It restarts d.cr in place: the
// header pages were read and validated when the source was bound, so they are not
// read again, and the source sees one Seek to the first audio page. d.cr keeps
// its parsed headers whatever fails, so a later seek recovers from a failed one.
//
// A restart at sample 0 decodes nothing before the seek returns, so rewind reads
// the start of the first audio page itself: a source that cannot be read there
// fails the seek, which latches the error, instead of failing the next Read.
// io.EOF is left for the next Read to report, as sequential decoding does.
func (d *Decoder) rewind() error {
	if _, err := d.rs.Seek(d.idx.audioStart, io.SeekStart); err != nil {
		return err
	}
	d.cr.restart(d.rs)
	if _, err := d.cr.br.Peek(1); err != nil && !errors.Is(err, io.EOF) {
		return err
	}
	return nil
}

// seekCheck returns the error a seek reports before it moves anything: no codec,
// a source that cannot seek, a negative index, or a failure to index the stream.
func (d *Decoder) seekCheck(sampleIndex int64) error {
	if d.dec == nil {
		return errUninitialized
	}
	if d.rs == nil {
		return ErrSeekUnsupported
	}
	if sampleIndex < 0 {
		return ErrInvalidSeek
	}
	return d.ensureIndex()
}

// decodeToTarget decodes and discards until the next sample is d.skipTo and
// returns the index the next Read starts at: sampleIndex, or the decoded end when
// the stream ends first: its granules over-claimed, or an end-of-stream page ends
// it before a later page of the same serial.
func (d *Decoder) decodeToTarget(sampleIndex int64) (int64, error) {
	for d.delivered < d.skipTo {
		done, err := d.fill()
		if err != nil {
			return d.seekFailed(err)
		}
		if done {
			return d.seekToEnd(d.delivered), nil
		}
	}
	return sampleIndex, nil
}

// resetForSeek puts every piece of decode state in the condition of a decoder
// that has just been bound to the stream and is about to decode from the packet
// at sample index delivered, with preSkip samples still to drop. limit is the
// end-trim limit, or -1 for fill to learn it from the container; fill may lower
// a limit of zero or more.
func (d *Decoder) resetForSeek(target int64, preSkip int, delivered, limit int64) {
	d.dec.reset()
	d.preSkipLeft = preSkip
	d.delivered = delivered
	d.skipTo = target
	d.limit = limit
	d.pcm = d.pcm[:0]
	d.atEnd = false
	d.err = nil
}

// seekToEnd positions the decoder at end of stream and returns n.
func (d *Decoder) seekToEnd(n int64) int64 {
	d.inSequence = false
	d.atEnd = true
	d.pcm = d.pcm[:0]
	d.err = nil
	return n
}

// seekFailed latches err, which Read and WriteTo return until the next successful
// seek, because the source and container reader are no longer in step.
func (d *Decoder) seekFailed(err error) (int64, error) {
	d.inSequence = false
	d.err = err
	d.pcm = d.pcm[:0]
	return 0, err
}

// ensureIndex builds the stream index on first use. The build moves the source,
// so it records the position first and restores it on every path. A deterministic
// rejection is cached; an I/O error is not, and the next call retries.
func (d *Decoder) ensureIndex() error {
	if d.idx.ready {
		return d.idx.err
	}
	cur, err := d.rs.Seek(0, io.SeekCurrent)
	if err != nil {
		return fmt.Errorf("%w: %w", ErrSeekUnsupported, err)
	}
	idx, cache, buildErr := d.buildIndex()
	if _, err := d.rs.Seek(cur, io.SeekStart); err != nil {
		d.err = fmt.Errorf("oggopus: restoring the read position: %w", err)
		d.pcm = d.pcm[:0]
		d.inSequence = false
		return d.err
	}
	if buildErr != nil {
		if cache {
			idx.ready, idx.err = true, buildErr
			d.idx = idx
		}
		return buildErr
	}
	idx.ready = true
	d.idx = idx
	// Every seek passes through here before it moves the source, so a landing page
	// is never the first one the container reader sees, and a later restart trims
	// against the start the index measured.
	d.cr.setInitialGranule(idx.start)
	return nil
}

// buildIndex measures the first logical stream. cache reports whether a returned
// error is a property of the stream (and so worth remembering) rather than of the
// I/O. A stream sequential decoding cannot be described by a length (audio on the
// OpusTags page, a final granule below the initial granule plus the pre-skip)
// returns a cached error wrapping ErrSeekUnsupported. A stream whose header pages
// carry the end-of-stream flag has length 0, since Read ends there. The first audio
// page is checked (initialOffset) before the rest of the link is walked
// (measureLength); a link in which no packet completes up to its last whole page,
// or up to an earlier end-of-stream page, has length 0.
func (d *Decoder) buildIndex() (idx seekIndex, cache bool, err error) {
	idx = d.idx
	if d.tagsBad {
		return idx, true, fmt.Errorf("%w: audio data shares the OpusTags page (RFC 7845 section 3)", ErrSeekUnsupported)
	}
	sc := d.scanner()
	serial := d.cr.serial

	size, err := d.rs.Seek(0, io.SeekEnd)
	if err != nil {
		return idx, false, fmt.Errorf("%w: %w", ErrSeekUnsupported, err)
	}
	if size <= idx.audioStart || d.cr.headerEOS {
		idx.linkEnd = idx.audioStart
		return idx, false, nil
	}
	last, found, err := sc.findBackward(idx.audioStart, size)
	if err != nil {
		return idx, false, err
	}
	if !found {
		return idx, true, errors.New("oggopus: no complete audio page found after the headers")
	}

	if last.serial == serial {
		idx.linkEnd = last.end
	} else {
		// A chained file: find the first page of another stream. Pages of the
		// first stream come first, so bisect on the serial.
		lo, hi := idx.audioStart, last.off
		for hi-lo >= scanWindow {
			mid := lo + (hi-lo)/2
			p, ok, err := sc.findForward(mid, hi)
			if err != nil {
				return idx, false, err
			}
			if !ok || p.serial != serial {
				// A page of ours that starts before mid may still extend past it,
				// so mid bounds starts only; the walk below settles the boundary.
				hi = mid
				continue
			}
			lo = p.end
		}
		off := lo
		for off < size {
			p, ok, err := sc.pageAt(off)
			if err != nil {
				return idx, false, err
			}
			if !ok || p.serial != serial {
				break
			}
			off = p.end
		}
		idx.linkEnd = off
	}

	start, found, cache, err := d.initialOffset(idx)
	if err != nil {
		return idx, cache, err
	}
	if !found {
		return idx, false, nil // no packet completes up to the last whole page: Length is 0
	}
	idx.start = start
	return d.measureLength(idx)
}

// measureLength sets idx.length and idx.trimmed for a link in which a packet
// completes; buildIndex has set idx.start and idx.linkEnd. It walks back to the
// last page that carries a granule position (carriesPosition). Read end-trims only
// the packets of an end-of-stream page, so that position gives the length when its
// page has the flag. Otherwise the packets of that page have been delivered whole,
// and the length is counted from the page with a position before it (decodedTotal).
// In a link whose last page has the end-of-stream flag, a position below -1 on a
// page after the last granule-bearing one is the final one, and so refused. A link
// with no page that carries a position of zero or more is refused as well: its
// first page passed its check with a negative position and the end-of-stream flag.
// cache has the meaning it has for buildIndex.
func (d *Decoder) measureLength(idx seekIndex) (_ seekIndex, cache bool, err error) {
	sc := d.scanner()
	var final int64
	var prev pageRef // the granule-bearing page before the final one
	haveFinal, havePrev := false, false
	endsEOS := false // the link's last page carries the end-of-stream flag
	for end := idx.linkEnd; end > idx.audioStart && !idx.trimmed && !havePrev; {
		p, ok, err := sc.findBackward(idx.audioStart, end)
		if err != nil {
			return idx, false, err
		}
		if !ok {
			break
		}
		end = p.off
		if p.serial != d.cr.serial {
			continue
		}
		if p.end == idx.linkEnd {
			endsEOS = p.eos
		}
		carries, err := sc.carriesPosition(p, idx.audioStart)
		if err != nil {
			return idx, false, err
		}
		switch {
		case carries && haveFinal:
			prev, havePrev = p, true
		case carries || (endsEOS && !haveFinal && p.granule < granuleNone):
			// A position below -1 counts as trimmed only to reach the refusal below.
			final, haveFinal = p.granule, true
			idx.trimmed = p.eos || p.granule < granuleNone
		}
	}
	if !haveFinal {
		// initialOffset accepted the first page, so it carries a negative granule
		// position and the end-of-stream flag, and no later page carries one.
		return idx, true, fmt.Errorf("%w: no audio page carries a granule position of zero or more", ErrSeekUnsupported)
	}

	preSkip := int64(d.info.PreSkip)
	start := idx.start
	if !idx.trimmed {
		// The final granule is not used, since it may disagree with the samples (a
		// malformed stream); the earlier one is taken as given.
		total, c, err := d.decodedTotal(idx, prev, havePrev)
		if err != nil {
			return idx, c, err
		}
		idx.length = max(total-preSkip, 0)
		return idx, false, nil
	}
	if final < start || final-start < preSkip {
		// Sequential decoding does not trim when the end-trim limit is negative, so
		// no length can describe what it yields for this stream.
		if start == 0 {
			return idx, true, fmt.Errorf("%w: final granule position %d is below the pre-skip %d", ErrSeekUnsupported, final, preSkip)
		}
		return idx, true, fmt.Errorf("%w: final granule position %d is below the initial granule position %d plus the pre-skip %d", ErrSeekUnsupported, final, start, preSkip)
	}
	idx.length = final - start - preSkip
	return idx, false, nil
}

// decodedTotal counts the samples per channel at 48 kHz of the first link, before
// the pre-skip is dropped, for a stream that ends without an end trim. It starts
// from the granule of prev (the last granule-bearing page before the final one),
// taken as given, minus the initial granule, or from zero at the first audio page
// when there is none, and adds the duration of every packet that completes after
// that point. A granule of prev below the initial granule, or a total that would
// pass MaxInt64, returns a cached error wrapping ErrSeekUnsupported: the granule
// positions do not describe the audio, so no length matches what sequential
// decoding yields. cache has the meaning it has for buildIndex.
func (d *Decoder) decodedTotal(idx seekIndex, prev pageRef, havePrev bool) (total int64, cache bool, err error) {
	start := idx.audioStart
	if havePrev {
		if prev.granule < idx.start {
			return 0, true, fmt.Errorf("%w: granule position %d is below the initial granule position %d", ErrSeekUnsupported, prev.granule, idx.start)
		}
		start = prev.off
	}
	if _, err := d.rs.Seek(start, io.SeekStart); err != nil {
		return 0, false, err
	}
	// This pass and initialOffset read through their own small buffers, not
	// d.br: d.br holds the sequential read-ahead that ensureIndex must leave intact.
	br := bufio.NewReader(io.LimitReader(d.rs, idx.linkEnd-start))
	cr := d.cr.auxReader(br)
	if havePrev {
		total = prev.granule - idx.start
	}
	for first := true; ; first = false {
		pg := &cr.pg
		if err := readPage(br, pg); err != nil {
			if errors.Is(err, io.EOF) {
				return total, false, nil
			}
			return 0, false, err
		}
		if err := cr.processPage(pg); err != nil {
			return 0, false, err
		}
		if first && havePrev {
			// The packets completing on prev are already in its granule; the tail
			// fragment it leaves in cr.partial belongs to the next page.
			cr.queue = cr.queue[:0]
			continue
		}
		for _, pkt := range cr.queue {
			n, err := packetSamples48k(pkt)
			if err != nil {
				return 0, true, fmt.Errorf("%w: %w", ErrSeekUnsupported, err)
			}
			if total > math.MaxInt64-int64(n) {
				return 0, true, fmt.Errorf("%w: granule positions overflow the sample count", ErrSeekUnsupported)
			}
			total += int64(n)
		}
	}
}

// initialOffset returns the initial granule position of the first logical stream
// (RFC 7845 section 4.5), from the first audio page that completes a packet, as
// initialGranule defines it. A page without a granule position, or a granule below
// the page's samples without end-of-stream, is an invalid stream and returns a
// cached plain error; a packet of unreadable duration returns a cached error
// wrapping ErrSeekUnsupported. cache has the meaning it has for buildIndex. found
// reports that a packet completes on some page of the link, as the reader sees it
// (a fragment or an empty packet it drops does not count); a link with none up to
// its first end-of-stream page, where Read stops, returns found false and no error.
func (d *Decoder) initialOffset(idx seekIndex) (g0 int64, found, cache bool, err error) {
	if _, err := d.rs.Seek(idx.audioStart, io.SeekStart); err != nil {
		return 0, false, false, err
	}
	br := bufio.NewReader(io.LimitReader(d.rs, idx.linkEnd-idx.audioStart))
	cr := d.cr.auxReader(br)
	// Reading the first packet leaves every packet of its page in the queue.
	if _, err := cr.nextPacket(); err != nil {
		if errors.Is(err, io.EOF) {
			return 0, false, false, nil
		}
		return 0, false, false, err
	}
	pg := &cr.pg
	g0, sum, fault := initialGranule(pg.granule, pg.flags&flagEOS != 0, cr.queue)
	switch fault {
	case initOK:
	case initNoGranule:
		return 0, true, true, errors.New("oggopus: first audio page completes a packet but has no granule position")
	case initBadPacket:
		for _, pkt := range cr.queue {
			if _, err := packetSamples48k(pkt); err != nil {
				return 0, true, true, fmt.Errorf("%w: %w", ErrSeekUnsupported, err)
			}
		}
		return 0, true, true, fmt.Errorf("%w: a packet on the first audio page has no readable duration", ErrSeekUnsupported)
	case initBelowSamples:
		return 0, true, true, fmt.Errorf("oggopus: invalid initial granule position %d for %d samples on the first audio page (RFC 7845 section 4.5)", pg.granule, sum)
	}
	return g0, true, false, nil
}

// samplePos converts the granule position g of a granule-bearing page into the
// index of the first sample that completes after it, counting from the first sample
// after the pre-skip. It is -1 for a g below the initial granule position; callers
// pass granules of at least 0, so the subtractions stay within int64.
func (d *Decoder) samplePos(g int64) int64 {
	if g < d.idx.start {
		return -1
	}
	return g - d.idx.start - int64(d.info.PreSkip)
}

// findGranulePage returns the first page of the stream that starts in [from, bound)
// and carries a granule position.
func (d *Decoder) findGranulePage(from, bound int64) (ref pageRef, ok bool, err error) {
	sc := d.scanner()
	for from < bound {
		p, ok, err := sc.findForward(from, bound)
		if err != nil || !ok {
			return pageRef{}, false, err
		}
		if p.serial == d.cr.serial && p.hasGranule {
			return p, true, nil
		}
		from = p.end
	}
	return pageRef{}, false, nil
}

// chooseLanding returns the last page of the stream whose first new sample, the
// granule position minus the initial granule position and the pre-skip, lies in
// [0, pre], or nil when there is none and decoding must restart at the beginning.
func (d *Decoder) chooseLanding(pre int64) (best pageRef, have bool, err error) {
	sc := d.scanner()
	lo, hi := d.idx.audioStart, d.idx.linkEnd
	for hi-lo >= scanWindow {
		mid := lo + (hi-lo)/2
		p, ok, err := d.findGranulePage(mid, hi)
		if err != nil {
			return pageRef{}, false, err
		}
		if !ok {
			hi = mid
			continue
		}
		pos := d.samplePos(p.granule)
		if pos > pre {
			hi = mid
			continue
		}
		if pos >= 0 {
			best, have = p, true
		}
		lo = p.end
	}
	for off := lo; off < hi; {
		p, found, err := sc.pageAt(off)
		if err != nil {
			return pageRef{}, false, err
		}
		if !found {
			return pageRef{}, false, fmt.Errorf("oggopus: no valid page at offset %d", off)
		}
		if p.serial != d.cr.serial {
			return pageRef{}, false, fmt.Errorf("oggopus: unexpected serial %#08x (chained or multiplexed streams are unsupported)", p.serial)
		}
		if p.hasGranule {
			pos := d.samplePos(p.granule)
			if pos > pre {
				break
			}
			if pos >= 0 {
				best, have = p, true
			}
		}
		off = p.end
	}
	return best, have, nil
}
