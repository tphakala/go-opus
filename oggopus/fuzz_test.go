package oggopus

import (
	"bufio"
	"bytes"
	"errors"
	"io"
	"slices"
	"strings"
	"testing"
)

// The fuzz targets assert the never-panic invariant on the page reader, the
// header parsers, and the whole container reader: hostile or truncated input
// must return an error, never crash. This mirrors go-flac's parser fuzzing.

func FuzzReadPage(f *testing.F) {
	f.Add(goldenHeadPage())
	f.Add([]byte("OggS"))
	f.Add([]byte{})
	// Valid pages of different sizes back to back, so the reused page buffer
	// regrows and shrinks within one input.
	var pages bytes.Buffer
	for _, n := range []int{10, 3000, 20, 40000, 5} {
		_ = writePage(&pages, 0, 0, 1, 0, lacing(n), make([]byte, n))
	}
	f.Add(pages.Bytes())
	f.Add(slices.Concat(goldenHeadPage(), emptyPage(0, granuleNone, 1, 1), emptyPage(flagEOS, 0, 1, 2)))
	f.Fuzz(func(t *testing.T, data []byte) {
		br := bufio.NewReader(bytes.NewReader(data))
		// One page across iterations, so pages of different sizes exercise the
		// reuse of its buffer.
		var pg page
		for range 64 {
			if err := readPage(br, &pg); err != nil {
				return
			}
			// Sanity: a returned page must have a consistent body length.
			sum := 0
			for _, l := range pg.segTable {
				sum += int(l)
			}
			if sum != len(pg.body) {
				t.Fatalf("inconsistent page: segsum %d body %d", sum, len(pg.body))
			}
		}
	})
}

func FuzzParseOpusHead(f *testing.F) {
	f.Add(testHead(1, 312).marshal())
	f.Add([]byte("OpusHead"))
	f.Add([]byte("Opus"))
	f.Add(vorbisIdentHeader())
	f.Add(oggFLACMappingHeader())
	f.Add(opusHead{version: opusHeadVersion, channels: 4, inputSampleRate: 48000, mappingFamily: 3, streamCount: 1,
		channelMapping: []byte{0, 1, 2, 3}}.marshal())
	// Family 2 with an allowed (4) and a disallowed (5) channel count.
	f.Add(opusHead{version: opusHeadVersion, channels: 4, inputSampleRate: 48000, mappingFamily: 2, streamCount: 4,
		channelMapping: []byte{0, 1, 2, 3}}.marshal())
	f.Add(opusHead{version: opusHeadVersion, channels: 5, inputSampleRate: 48000, mappingFamily: 2, streamCount: 5,
		channelMapping: []byte{0, 1, 2, 3, 4}}.marshal())
	f.Fuzz(func(t *testing.T, data []byte) {
		h, err := parseOpusHead(data)
		if err == nil {
			switch h.mappingFamily {
			case mappingFamily0, mappingFamily1, mappingFamily2, mappingFamily255:
			default:
				t.Fatalf("parseOpusHead accepted unsupported mapping family %d", h.mappingFamily)
			}
			if h.mappingFamily == mappingFamily2 && !slices.Contains(family2Channels, int(h.channels)) {
				t.Fatalf("parseOpusHead accepted family 2 with %d channels, which RFC 8486 does not allow", h.channels)
			}
		}
		hasMagic := len(data) >= len(opusHeadMagic) && string(data[:len(opusHeadMagic)]) == opusHeadMagic
		isNotOpus := errors.Is(err, ErrNotOpus)
		if !hasMagic && !isNotOpus {
			t.Fatalf("no OpusHead magic but err = %v does not wrap ErrNotOpus", err)
		}
		if hasMagic && isNotOpus {
			t.Fatalf("OpusHead magic present but err = %v wraps ErrNotOpus", err)
		}
	})
}

// FuzzParseOpusTags runs the strict and the cut parse on the same bytes: the cut
// parse fails exactly when the magic is bad, and whenever the strict parse
// succeeds the two agree.
func FuzzParseOpusTags(f *testing.F) {
	full := opusTags{vendor: "go-opus", comments: []string{"A=1", "TITLE=two"}}.marshal()
	f.Add(full)
	f.Add(full[:len(full)-3]) // cut inside the last comment
	f.Add([]byte("OpusTags"))
	f.Fuzz(func(t *testing.T, data []byte) {
		strict, strictErr := parseOpusTags(data)
		cut, cutErr := parseCutOpusTags(data)
		if badMagic := checkOpusTagsMagic(data) != nil; (cutErr != nil) != badMagic {
			t.Fatalf("parseCutOpusTags error %v, bad magic %v", cutErr, badMagic)
		}
		if strictErr == nil && (cut.vendor != strict.vendor || !slices.Equal(cut.comments, strict.comments)) {
			t.Fatalf("cut parse %q %q differs from strict parse %q %q", cut.vendor, cut.comments, strict.vendor, strict.comments)
		}
	})
}

func FuzzContainerReader(f *testing.F) {
	var valid bytes.Buffer
	cw, _ := newContainerWriter(&valid, 1, testHead(1, 312), opusTags{vendor: "v"})
	_ = cw.writePacket([]byte{1, 2, 3}, 960)
	_ = cw.close(960 - 312)
	f.Add(valid.Bytes())
	f.Add(goldenHeadPage())
	f.Add([]byte("OggS garbage"))
	f.Add(oversizedPacketSeed(f))
	f.Add(oversizedTagsSeed(f))
	// Packets continued from one page and completed on the next, followed on that
	// page by a packet that continues to the page after: the completed packet must
	// not share memory with the fragment written after it.
	p := &pager{t: f, serial: 0x1234, max: maxPageSegments}
	p.add(testHead(1, 312).marshal(), 0)
	p.flush(false)
	p.add(opusTags{vendor: "v"}.marshal(), 0)
	p.flush(false)
	p.max = 3
	for i, pk := range synthPackets(60) {
		p.add(pk, int64((i+1)*960))
	}
	p.flush(true)
	f.Add(p.out.Bytes())
	f.Add(withEmptyPages(f, p.out.Bytes()))
	f.Add(pageGapSeed(f))
	f.Add(hostileStream(f, [][]byte{{1, 2, 3}, {}, {4, 5}}, []hostilePage{{1, 960}, {1, granuleNone}, {1, 1920}}, 312, true))

	f.Fuzz(func(t *testing.T, data []byte) {
		fuzzContainer(t, data)
		if signed := resignPages(data); !bytes.Equal(signed, data) {
			fuzzContainer(t, signed)
		}
	})
}

// fuzzContainer is the body of FuzzContainerReader for one stream. Each input runs
// a second time with its page checksums recomputed (resignPages), so a mutation
// inside a page reaches the reader's sequence, flag and lacing handling instead of
// failing the page check.
func fuzzContainer(t *testing.T, data []byte) {
	t.Helper()
	cr, err := newContainerReader(bufio.NewReader(bytes.NewReader(data)), nil)
	if err != nil {
		// OpusHead and OpusTags are cut for their size and fail only when one
		// spans more than maxHeaderSpan, which a shorter input cannot.
		if errors.Is(err, ErrPacketTooLarge) && len(data) <= maxHeaderSpan {
			t.Fatalf("newContainerReader: %v", err)
		}
		return
	}
	ref := refPackets(data)
	for i := range 4096 {
		p, err := cr.nextPacket()
		if errors.Is(err, io.EOF) {
			if i+2 != len(ref) {
				t.Fatalf("stream ended after %d audio packets, the reference has %d", i, len(ref)-2)
			}
			return
		}
		if err != nil {
			return
		}
		// Whatever the bytes, no packet the reader assembles is over its limit.
		if len(p) > cr.limit {
			t.Fatalf("packet of %d bytes, limit %d", len(p), cr.limit)
		}
		if i+2 >= len(ref) || !bytes.Equal(p, ref[i+2]) {
			t.Fatalf("packet %d (%d bytes) differs from the reference reassembly", i, len(p))
		}
	}
}

// refPackets reassembles the packets of the logical stream in data, OpusHead and
// OpusTags first, into owned copies, as a reference for the container reader. It
// keeps the first maxHeaderPacketLen bytes of each header packet, drops a
// fragment a page without the continued flag leaves dangling, drops an audio
// fragment when the next page's sequence number does not follow the previous
// page's, drops the tail of an audio packet a continued page brings when no
// fragment is pending, and stops after the end-of-stream page, at the first page
// that does not parse or belongs to another stream, or at the end of data. It
// applies no size limit, so it agrees with the reader only on the packets the
// reader returns without an error.
func refPackets(data []byte) [][]byte {
	var pkts [][]byte
	var cur []byte
	var serial, prev uint32
	for first := true; len(data) > 0; first = false {
		pg, n, err := parsePage(data)
		if err != nil {
			return pkts
		}
		data = data[n:]
		if first {
			if pg.flags&flagBOS == 0 {
				return pkts
			}
			serial = pg.serial
		} else if pg.serial != serial {
			return pkts
		}
		truncated := pg.flags&flagContinued == 0 && len(pg.segTable) > 0
		if len(cur) > 0 && (truncated || (len(pkts) >= 2 && pg.sequence != prev+1)) {
			cur = nil
		}
		prev = pg.sequence
		skip := pg.flags&flagContinued != 0 && len(cur) == 0 && len(pkts) >= 2
		off := 0
		for _, l := range pg.segTable {
			if skip {
				off += int(l)
				skip = l == maxSegmentLen
				continue
			}
			cur = append(cur, pg.body[off:off+int(l)]...)
			off += int(l)
			if l < maxSegmentLen {
				if len(pkts) < 2 {
					cur = cur[:min(len(cur), maxHeaderPacketLen)]
				}
				if len(cur) > 0 || len(pkts) < 2 {
					pkts = append(pkts, cur)
				}
				cur = nil
			}
		}
		if pg.flags&flagEOS != 0 {
			return pkts
		}
	}
	return pkts
}

// oversizedPacketSeed returns headers and a mono audio packet one byte over the
// audio packet limit, split over full pages, so mutations of it reach the
// continuation and limit paths.
func oversizedPacketSeed(f *testing.F) []byte {
	f.Helper()
	return limitStream(f, testHead(1, 312).marshal(), opusTags{vendor: "v"}.marshal(),
		[][]byte{filled(streamPacketLimit + 1)}, maxPageSegments, false)
}

// pageGapSeed returns a stream with the page that ends the first audio packet and
// starts the second removed, so the page after it continues a packet whose start
// is gone. The target re-signs pages, so a mutated sequence number also reaches
// the gap check; this seed starts the fuzzer with a whole page removed.
func pageGapSeed(f *testing.F) []byte {
	f.Helper()
	pk := filled(600) // lacing values 255, 255, 90
	stream := limitStream(f, testHead(1, 312).marshal(), opusTags{vendor: "v"}.marshal(),
		[][]byte{pk, pk, pk, pk}, 2, true)
	damaged, _ := withoutPage(f, stream, func(_ *page, before int) bool { return before == 1 })
	return damaged
}

// oversizedTagsSeed returns a stream whose OpusTags is longer than the header
// limit, so the fuzz target starts from the header-cut path.
func oversizedTagsSeed(f *testing.F) []byte {
	f.Helper()
	tags := opusTags{vendor: "v", comments: []string{strings.Repeat("x", maxHeaderPacketLen)}}
	return limitStream(f, testHead(1, 312).marshal(), tags.marshal(), [][]byte{filled(17)}, maxPageSegments, true)
}
