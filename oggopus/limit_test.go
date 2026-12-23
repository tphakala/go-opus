package oggopus

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"reflect"
	"slices"
	"strings"
	"testing"
)

// limitStream lays out an Ogg stream with raw header packets, then the audio
// packets with cumulative granules, on pages of at most maxSegs lacing values.
// The header packets are not validated, so a test can pass any bytes. The last
// page carries the end-of-stream flag when eos is set.
func limitStream(tb testing.TB, headPkt, tagsPkt []byte, pkts [][]byte, maxSegs int, eos bool) []byte {
	tb.Helper()
	p := &pager{t: tb, serial: 0x1234, max: maxPageSegments}
	p.add(headPkt, 0)
	p.flush(false)
	p.add(tagsPkt, 0)
	p.flush(false)
	p.max = maxSegs
	var cum int64
	for _, pk := range pkts {
		n, err := packetSamples48k(pk)
		if err != nil {
			tb.Fatalf("packetSamples48k: %v", err)
		}
		cum += int64(n)
		p.add(pk, cum)
	}
	p.flush(eos)
	return p.out.Bytes()
}

// filled returns n bytes that start with a CELT 20 ms code-0 TOC byte, so the
// packet counts as 960 samples whatever its length.
func filled(n int) []byte {
	b := bytes.Repeat([]byte{0x55}, n)
	b[0] = 0xF8
	return b
}

// TestContainerPacketLimit pins the audio packet limit at the byte: a packet of
// exactly the limit is returned intact, one byte more fails with
// ErrPacketTooLarge and releases the partial packet, and the limit scales with
// the stream count from OpusHead.
func TestContainerPacketLimit(t *testing.T) {
	for _, tc := range []struct {
		name  string
		head  opusHead
		limit int
	}{
		{"family0", testHead(1, 312), 122880},
		{"family255x3", testStreamsHead(3, 312), 368640},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := audioPacketLimit(tc.head); got != tc.limit {
				t.Fatalf("audioPacketLimit = %d, want %d", got, tc.limit)
			}
			tags := opusTags{vendor: "v"}.marshal()
			small := filled(17)

			exact := limitStream(t, tc.head.marshal(), tags, [][]byte{filled(tc.limit), small}, maxPageSegments, true)
			_, got := readContainer(t, bytes.NewReader(exact))
			if len(got) != 2 || len(got[0]) != tc.limit || !bytes.Equal(got[1], small) {
				t.Fatalf("exact-limit stream: got %d packets, want 2 with a first of %d bytes", len(got), tc.limit)
			}

			over := limitStream(t, tc.head.marshal(), tags, [][]byte{filled(tc.limit + 1), small}, maxPageSegments, true)
			cr, err := newContainerReader(bufio.NewReader(bytes.NewReader(over)), nil)
			if err != nil {
				t.Fatalf("newContainerReader: %v", err)
			}
			if p, err := cr.nextPacket(); !errors.Is(err, ErrPacketTooLarge) {
				t.Fatalf("nextPacket: got %d bytes, err %v; want ErrPacketTooLarge", len(p), err)
			}
			if c := cap(cr.partial); c != 0 {
				t.Errorf("partial capacity %d after the limit error, want it released", c)
			}
		})
	}
}

// TestDecoderPacketLimitStopsReading feeds a stream whose audio packet does not
// end within the limit: continuation pages of full 255-byte segments, far more
// of them than the limit needs. Read must stop with ErrPacketTooLarge after
// taking only about the limit from the source, and keep returning it, rather
// than read on from the middle of the packet. Without a limit the reader
// consumes the whole source.
func TestDecoderPacketLimitStopsReading(t *testing.T) {
	head := limitStream(t, testHead(1, 312).marshal(), opusTags{vendor: "v"}.marshal(), nil, maxPageSegments, false)
	segs := bytes.Repeat([]byte{maxSegmentLen}, maxPageSegments)
	body := make([]byte, maxPageBodyLen)
	var first, cont bytes.Buffer
	if err := writePage(&first, 0, granuleNone, 0x1234, 2, segs, body); err != nil {
		t.Fatal(err)
	}
	if err := writePage(&cont, flagContinued, granuleNone, 0x1234, 3, segs, body); err != nil {
		t.Fatal(err)
	}
	src := bytes.NewReader(slices.Concat(head, first.Bytes(), bytes.Repeat(cont.Bytes(), streamPacketLimit/maxPageBodyLen+8)))
	d, err := NewDecoder(src)
	if err != nil {
		t.Fatalf("NewDecoder: %v", err)
	}
	buf := make([]byte, 4096)
	for i := range 2 {
		n, err := d.Read(buf)
		if n != 0 || !errors.Is(err, ErrPacketTooLarge) {
			t.Fatalf("Read call %d = %d, %v; want 0, ErrPacketTooLarge", i+1, n, err)
		}
	}
	// The reader stores one byte per body byte read, so what it took from the
	// source bounds its memory: the limit, one page past it, and the read-ahead.
	bound := int64(len(head) + streamPacketLimit + pageHeaderFixedLen + maxPageSegments + maxPageBodyLen + sourceBufSize)
	if served := src.Size() - int64(src.Len()); served > bound {
		t.Errorf("source served %d bytes, want at most %d", served, bound)
	}
}

// TestDecoderPacketLimitLatched pins that the limit error sticks when valid
// audio follows the oversized packet: a later Read must not decode on from the
// rest of that packet or from the packets after it.
func TestDecoderPacketLimitLatched(t *testing.T) {
	_, audio := readContainer(t, bytes.NewReader(seekFixture(t, 1, 20, 48000, 64000)))
	pkts := slices.Concat([][]byte{filled(audioPacketLimit(testHead(1, 312)) + 1)}, audio)
	d, err := NewDecoder(bytes.NewReader(limitStream(t, testHead(1, 312).marshal(), opusTags{vendor: "v"}.marshal(), pkts, maxPageSegments, true)))
	if err != nil {
		t.Fatalf("NewDecoder: %v", err)
	}
	buf := make([]byte, 4096)
	for i := range 3 {
		if n, err := d.Read(buf); n != 0 || !errors.Is(err, ErrPacketTooLarge) {
			t.Fatalf("Read call %d = %d, %v; want 0, ErrPacketTooLarge", i+1, n, err)
		}
	}
	var sink bytes.Buffer
	if n, err := d.WriteTo(&sink); n != 0 || !errors.Is(err, ErrPacketTooLarge) {
		t.Fatalf("WriteTo = %d, %v; want 0, ErrPacketTooLarge", n, err)
	}
}

// TestDecoderPacketLimitLengthAndSeek pins the limit on the paths that do not
// go through sequential reads: Length with and without an end-of-stream page,
// and SeekToSample passing the packet while it fills the pre-roll.
func TestDecoderPacketLimitLengthAndSeek(t *testing.T) {
	head := testHead(1, 312).marshal()
	tags := opusTags{vendor: "v"}.marshal()
	big := filled(audioPacketLimit(testHead(1, 312)) + 1)

	_, audio := readContainer(t, bytes.NewReader(seekFixture(t, 1, 20, 2*48000, 64000)))
	for _, tc := range []struct {
		name string
		pkts [][]byte
		eos  bool
	}{
		{"Length/EOS", [][]byte{big}, true},
		{"Length/noEOS", [][]byte{big}, false},
		// The first audio page completes valid packets, so only the pass that
		// counts the tail reaches the oversized packet.
		{"Length/noEOS after audio", slices.Concat(audio, [][]byte{big}), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := seekDecoder(t, limitStream(t, head, tags, tc.pkts, maxPageSegments, tc.eos))
			if n, err := d.Length(); !errors.Is(err, ErrPacketTooLarge) {
				t.Fatalf("Length = %d, %v; want ErrPacketTooLarge", n, err)
			}
		})
	}

	t.Run("SeekToSample", func(t *testing.T) {
		pkts := slices.Insert(slices.Clone(audio), len(audio)-1, big)
		d := seekDecoder(t, limitStream(t, head, tags, pkts, 8, true))
		total, err := d.Length()
		if err != nil {
			t.Fatalf("Length: %v", err)
		}
		if _, err := d.SeekToSample(total - 1); !errors.Is(err, ErrPacketTooLarge) {
			t.Fatalf("SeekToSample = %v, want ErrPacketTooLarge", err)
		}
		if _, err := d.Read(make([]byte, 4096)); !errors.Is(err, ErrPacketTooLarge) {
			t.Fatalf("Read after the failed seek = %v, want ErrPacketTooLarge", err)
		}
	})
}

// TestContainerHeaderCut pins the header limit: an OpusTags longer than it is
// returned cut to exactly 61,440 bytes.
func TestContainerHeaderCut(t *testing.T) {
	tags := opusTags{vendor: "v", comments: []string{"COVER=" + strings.Repeat("x", 200000)}}.marshal()
	stream := limitStream(t, testHead(1, 312).marshal(), tags, [][]byte{filled(17)}, maxPageSegments, true)
	cr, err := newContainerReader(bufio.NewReader(bytes.NewReader(stream)), nil)
	if err != nil {
		t.Fatalf("newContainerReader: %v", err)
	}
	if cr.qi == 0 {
		t.Fatal("no OpusTags packet in the queue")
	}
	// RFC 7845 section 5.2 lets a reader ignore comments past the first 61,440
	// bytes; the literal pins that figure, not just the constant.
	if got := len(cr.queue[cr.qi-1]); got != 61440 {
		t.Fatalf("OpusTags kept %d bytes of %d, want 61440", got, len(tags))
	}
}

// TestDecoderCutOpusTags pins which OpusTags NewDecoder parses as cut: only one
// that lost bytes to the 61,440-byte limit, which keeps whichever of its vendor
// and comments lie wholly inside the kept bytes. A complete packet of exactly 61,440
// bytes is parsed strictly, and neither a cut OpusHead nor a dropped cut fragment
// makes the OpusTags after it count as cut.
func TestDecoderCutOpusTags(t *testing.T) {
	head := testHead(1, 312).marshal()
	audio := [][]byte{filled(17)}
	stream := func(tags []byte) []byte {
		return limitStream(t, head, tags, audio, maxPageSegments, true)
	}
	exact := opusTags{vendor: "v", comments: []string{"c=" + strings.Repeat("x", 61417)}}.marshal()
	if len(exact) != 61440 {
		t.Fatalf("exact OpusTags is %d bytes, want 61440", len(exact))
	}
	malformedExact := slices.Clone(exact)
	binary.LittleEndian.PutUint32(malformedExact[len(opusTagsMagic)+4+len("v"):], 2) // the comment count
	// An empty vendor and one comment whose length overruns the packet.
	malformed := []byte("OpusTags\x00\x00\x00\x00\x01\x00\x00\x00\xff\xff\xff\x7f")

	// OpusHead cut on the page that also completes the malformed OpusTags.
	p := &pager{t: t, serial: 0x1234, max: maxPageSegments}
	p.add(slices.Concat(head, make([]byte, 62000-len(head))), 0)
	p.add(malformed, 0)
	p.flush(false)
	p.add(filled(17), 960)
	p.flush(true)
	cutHead := p.out.Bytes()

	// An OpusTags fragment cut on its first page, then dropped because the next
	// page does not continue it; that page holds the malformed OpusTags.
	big := limitStream(t, head, opusTags{vendor: "v", comments: []string{strings.Repeat("x", 100000)}}.marshal(), nil, maxPageSegments, false)
	offs, _, _ := pageMetaOf(t, big)
	dropped := bytes.NewBuffer(slices.Clone(big[:offs[2]]))
	if err := writePage(dropped, 0, 0, 0x1234, 2, lacing(len(malformed)), malformed); err != nil {
		t.Fatal(err)
	}

	for _, tc := range []struct {
		name   string
		stream []byte
		fails  bool
		vendor string
		tags   []Tag
	}{
		{"cut keeps the comments that fit", stream(opusTags{vendor: "v", comments: []string{
			"title=Day", "artist=Night", "METADATA_BLOCK_PICTURE=" + strings.Repeat("x", 200000), "after=1",
		}}.marshal()), false, "v", []Tag{{"title", "Day"}, {"artist", "Night"}}},
		{"exactly 61,440 bytes is not cut", stream(exact), false, "v", []Tag{{"c", strings.Repeat("x", 61417)}}},
		{"61,441 bytes is cut", stream(opusTags{vendor: "v", comments: []string{"c=" + strings.Repeat("x", 61418)}}.marshal()), false, "v", nil},
		{"exactly 61,440 bytes, malformed, fails", stream(malformedExact), true, "", nil},
		{"a cut OpusHead on the same page does not make OpusTags cut", cutHead, true, "", nil},
		{"a dropped cut fragment does not make OpusTags cut", dropped.Bytes(), true, "", nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d, err := NewDecoder(bytes.NewReader(tc.stream))
			if tc.fails {
				if err == nil || errors.Is(err, ErrPacketTooLarge) || errors.Is(err, ErrNotOpus) {
					t.Fatalf("NewDecoder = %v, want an error that is neither ErrPacketTooLarge nor ErrNotOpus", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("NewDecoder: %v", err)
			}
			if got := d.Vendor(); got != tc.vendor {
				t.Fatalf("Vendor = %q, want %q", got, tc.vendor)
			}
			if got := d.Tags(); !reflect.DeepEqual(got, tc.tags) {
				t.Fatalf("Tags = %.40q, want %.40q", got, tc.tags)
			}
		})
	}
}

// TestDecoderOversizedHeaders pins that OpusHead and OpusTags under the span
// ceiling do not fail for their size: a stream never fails on the size of its
// tags, a cut OpusTags still needs its magic, and a huge first packet that is not
// an OpusHead is still reported as not Opus.
func TestDecoderOversizedHeaders(t *testing.T) {
	cr, audio := readContainer(t, bytes.NewReader(seekFixture(t, 1, 20, 24000, 32000)))
	head := cr.head.marshal()
	tags := opusTags{vendor: "v", comments: []string{"COVER=" + strings.Repeat("x", 200000)}}.marshal()

	t.Run("OpusTags cut", func(t *testing.T) {
		// The same audio behind ordinary tags, laid out the same way.
		want, err := io.ReadAll(seekDecoder(t, limitStream(t, head, opusTags{vendor: "v"}.marshal(), audio, maxPageSegments, true)))
		if err != nil {
			t.Fatal(err)
		}
		d, err := NewDecoder(bytes.NewReader(limitStream(t, head, tags, audio, maxPageSegments, true)))
		if err != nil {
			t.Fatalf("NewDecoder: %v", err)
		}
		got, err := io.ReadAll(d)
		if err != nil {
			t.Fatalf("ReadAll: %v", err)
		}
		if !bytes.Equal(got, want) || len(got) == 0 {
			t.Fatalf("decoded %d bytes after the cut OpusTags, want the %d bytes decoded behind ordinary tags", len(got), len(want))
		}
	})
	t.Run("OpusTags cut, bad magic", func(t *testing.T) {
		_, err := NewDecoder(bytes.NewReader(limitStream(t, head, filled(200000), audio, maxPageSegments, true)))
		if err == nil || errors.Is(err, ErrPacketTooLarge) {
			t.Fatalf("NewDecoder = %v, want an error that is not ErrPacketTooLarge", err)
		}
	})
	t.Run("first packet huge, not Opus", func(t *testing.T) {
		_, err := NewDecoder(bytes.NewReader(limitStream(t, filled(100000), tags, audio, maxPageSegments, true)))
		if !errors.Is(err, ErrNotOpus) {
			t.Fatalf("NewDecoder = %v, want ErrNotOpus", err)
		}
	})
}

// tagsPageAudioStream lays out OpusHead on its own page, then OpusTags and an
// audio packet of n bytes starting on the same page as OpusTags, which RFC 7845
// section 3 forbids but a reader still meets. With n above the header limit, more
// than that limit of the audio packet sits on the OpusTags page.
func tagsPageAudioStream(t *testing.T, n int) []byte {
	t.Helper()
	p := &pager{t: t, serial: 0x1234, max: maxPageSegments}
	p.add(testHead(1, 312).marshal(), 0)
	p.flush(false)
	p.add(opusTags{vendor: "v"}.marshal(), 0)
	p.add(filled(n), 960)
	p.flush(true)
	return p.out.Bytes()
}

// TestContainerAudioOnTagsPage pins that only OpusHead and OpusTags are cut: an
// audio packet that starts on the OpusTags page is held to the audio limit, so it
// comes back whole when it fits and fails with ErrPacketTooLarge when it does not,
// instead of losing its middle to the header cut.
func TestContainerAudioOnTagsPage(t *testing.T) {
	const fits = 100000
	_, got := readContainer(t, bytes.NewReader(tagsPageAudioStream(t, fits)))
	if len(got) != 1 {
		t.Fatalf("got %d packets, want 1", len(got))
	}
	if !bytes.Equal(got[0], filled(fits)) {
		t.Fatalf("got a %d-byte packet, want the %d-byte packet intact", len(got[0]), fits)
	}

	cr, err := newContainerReader(bufio.NewReader(bytes.NewReader(tagsPageAudioStream(t, 122881))), nil)
	if err != nil {
		t.Fatalf("newContainerReader: %v", err)
	}
	if p, err := cr.nextPacket(); !errors.Is(err, ErrPacketTooLarge) {
		t.Fatalf("nextPacket: got %d bytes, err %v; want ErrPacketTooLarge", len(p), err)
	}
}

// TestDecoderAudioOnHeadPage pins that audio sharing the OpusHead page (also an
// RFC 7845 section 3 violation) is read as audio, not failed: the packet must meet
// the per-stream audio limit, not a zero limit, while the headers are still being
// read.
func TestDecoderAudioOnHeadPage(t *testing.T) {
	_, audio := readContainer(t, bytes.NewReader(seekFixture(t, 1, 20, 24000, 32000)))
	p := &pager{t: t, serial: 0x1234, max: maxPageSegments}
	p.add(testHead(1, 312).marshal(), 0)
	p.add(opusTags{vendor: "v"}.marshal(), 0)
	var cum int64
	for _, pk := range audio {
		n, err := packetSamples48k(pk)
		if err != nil {
			t.Fatal(err)
		}
		cum += int64(n)
		p.add(pk, cum)
	}
	p.flush(true)
	d, err := NewDecoder(bytes.NewReader(p.out.Bytes()))
	if err != nil {
		t.Fatalf("NewDecoder: %v", err)
	}
	got, err := io.ReadAll(d)
	if err != nil {
		t.Fatalf("ReadAll: %v", err)
	}
	// The same audio behind headers on their own pages, with the same granules.
	head, tags := testHead(1, 312).marshal(), opusTags{vendor: "v"}.marshal()
	want, err := io.ReadAll(seekDecoder(t, limitStream(t, head, tags, audio, maxPageSegments, true)))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, want) || len(got) == 0 {
		t.Fatalf("decoded %d bytes with audio on the OpusHead page, want the %d bytes decoded with ordinary pages", len(got), len(want))
	}
}

// repeatReader serves page n times, then reports io.EOF, without holding n copies.
type repeatReader struct {
	page []byte
	n    int
	off  int
}

func (r *repeatReader) Read(p []byte) (int, error) {
	if r.n == 0 {
		return 0, io.EOF
	}
	c := copy(p, r.page[r.off:])
	r.off += c
	if r.off == len(r.page) {
		r.off = 0
		r.n--
	}
	return c, nil
}

// byteCountingReader counts the bytes served from r.
type byteCountingReader struct {
	r io.Reader
	n int
}

func (c *byteCountingReader) Read(p []byte) (int, error) {
	n, err := c.r.Read(p)
	c.n += n
	return n, err
}

// TestDecoderHeaderSpanLimit pins the ceiling on how long NewDecoder reads one
// header packet: a header that never ends fails with ErrPacketTooLarge after a
// bounded number of source bytes instead of reading forever, and a header packet
// of exactly maxHeaderSpan bytes still opens. The source is built lazily, so the
// test does not allocate the ceiling.
func TestDecoderHeaderSpanLimit(t *testing.T) {
	// full is a page of 255 segments of 255 bytes: it never completes a packet.
	full := func(flags headerType, magic string) []byte {
		body := bytes.Repeat([]byte{'x'}, maxPageBodyLen)
		copy(body, magic)
		segs := bytes.Repeat([]byte{maxSegmentLen}, maxPageSegments)
		var b bytes.Buffer
		if err := writePage(&b, flags, 0, 0x1234, 1, segs, body); err != nil {
			t.Fatal(err)
		}
		return b.Bytes()
	}
	headPage := func() []byte {
		var b bytes.Buffer
		pkt := testHead(1, 312).marshal()
		if err := writePage(&b, flagBOS, 0, 0x1234, 0, lacing(len(pkt)), pkt); err != nil {
			t.Fatal(err)
		}
		return b.Bytes()
	}()
	tailPage := func(rem int) []byte {
		var b bytes.Buffer
		if err := writePage(&b, flagContinued, 0, 0x1234, 2, lacing(rem), bytes.Repeat([]byte{'x'}, rem)); err != nil {
			t.Fatal(err)
		}
		return b.Bytes()
	}

	// endless is the headers' source: prefix, the first page of the header packet
	// under test, pages-1 continuation pages and an optional completing page.
	endless := func(prefix []byte, first, cont []byte, pages int, tail []byte) *byteCountingReader {
		return &byteCountingReader{r: io.MultiReader(bytes.NewReader(prefix), bytes.NewReader(first),
			&repeatReader{page: cont, n: pages - 1}, bytes.NewReader(tail))}
	}
	noSegs := emptyPage(0, granuleNone, 0x1234, 1)
	pages := maxHeaderSpan/maxPageBodyLen + 16
	atCeiling := maxHeaderSpan / maxPageBodyLen // full pages of a header packet of maxHeaderSpan bytes, less the tail
	tests := []struct {
		name   string
		src    *byteCountingReader
		prefix int // bytes of the source before the header packet under test
		tooBig bool
	}{
		{"OpusHead never ends", endless(nil, full(flagBOS, "OpusHead"), full(flagContinued, ""), pages, nil), 0, true},
		{"OpusTags never ends", endless(headPage, full(0, "OpusTags"), full(flagContinued, ""), pages, nil), len(headPage), true},
		// Without flagContinued every page drops the previous fragment; the span
		// must still add up, or this stream would restart the count forever.
		{"OpusTags never ends, pages not continued", endless(headPage, full(0, "OpusTags"), full(0, ""), pages, nil), len(headPage), true},
		{"pages without segments never end", endless(headPage, noSegs, noSegs, maxHeaderSpan/len(noSegs)+16, nil), len(headPage), true},
		{"OpusTags of maxHeaderSpan bytes", endless(headPage, full(0, "OpusTags"), full(flagContinued, ""),
			atCeiling, tailPage(maxHeaderSpan%maxPageBodyLen)), len(headPage), false},
		{"OpusTags of maxHeaderSpan+1 bytes", endless(headPage, full(0, "OpusTags"), full(flagContinued, ""),
			atCeiling, tailPage(maxHeaderSpan%maxPageBodyLen+1)), len(headPage), true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := NewDecoder(tc.src)
			if !tc.tooBig {
				if err != nil {
					t.Fatalf("NewDecoder: %v", err)
				}
				return
			}
			if !errors.Is(err, ErrPacketTooLarge) {
				t.Fatalf("NewDecoder = %v, want ErrPacketTooLarge", err)
			}
			// The ceiling, the page overhead of the pages that reach it, one page more
			// and the read-ahead buffer.
			bound := tc.prefix + maxHeaderSpan + (maxHeaderSpan/maxPageBodyLen+2)*(pageHeaderFixedLen+maxPageSegments) +
				maxPageBodyLen + sourceBufSize
			if tc.src.n > bound {
				t.Fatalf("NewDecoder read %d bytes before failing, want at most %d", tc.src.n, bound)
			}
		})
	}
}

// TestDecoderAudioSpanLimit pins the ceiling on how much Read takes from the source
// without an audio packet ending: pages that queue nothing fail with
// ErrPacketTooLarge after a bounded number of source bytes, while runs of such pages
// up to the ceiling, each followed by a packet, still decode. As in
// TestDecoderHeaderSpanLimit the source is built lazily.
func TestDecoderAudioSpanLimit(t *testing.T) {
	const span = 64 << 20 // the documented ceiling
	head := limitStream(t, testHead(1, 312).marshal(), opusTags{vendor: "v"}.marshal(), nil, maxPageSegments, false)
	page := func(flags headerType, segs, body []byte) []byte {
		var b bytes.Buffer
		if err := writePage(&b, flags, granuleNone, 0x1234, 2, segs, body); err != nil {
			t.Fatal(err)
		}
		return b.Bytes()
	}
	full := bytes.Repeat([]byte{maxSegmentLen}, maxPageSegments)
	skipped := page(flagContinued, full, make([]byte, maxPageBodyLen))
	audio := page(0, []byte{17}, filled(17))
	empty := page(0, make([]byte, maxPageSegments), nil)
	// Every page ends a skipped tail and starts a packet, which the next page drops
	// because it repeats the sequence number.
	broken := page(flagContinued, append([]byte{50}, full[1:]...), make([]byte, 50+254*maxSegmentLen))
	for _, tc := range []struct {
		name   string
		page   []byte // after the headers come two runs of n of these, each followed by a page with a packet
		n      int
		tooBig bool
	}{
		// Empty packets have no bytes, so only the page headers count.
		{"only empty packets", empty, span/len(empty) + 1000, true},
		{"a skipped tail and a dropped fragment", broken, span/len(broken) + 16, true},
		{"a packet after each run up to the ceiling", skipped, span / len(skipped), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			src := &byteCountingReader{r: io.MultiReader(bytes.NewReader(head),
				&repeatReader{page: tc.page, n: tc.n}, bytes.NewReader(audio),
				&repeatReader{page: tc.page, n: tc.n}, bytes.NewReader(audio))}
			d, err := NewDecoder(src)
			if err != nil {
				t.Fatalf("NewDecoder: %v", err)
			}
			if !tc.tooBig {
				if n := len(readAll(t, d)) / 2; n != 2*960-312 {
					t.Fatalf("Read yields %d samples, want the %d of both packets", n, 2*960-312)
				}
				return
			}
			n, err := d.Read(make([]byte, 64))
			if n != 0 || !errors.Is(err, ErrPacketTooLarge) {
				t.Fatalf("Read = %d, %v; want 0, ErrPacketTooLarge", n, err)
			}
			if bound := len(head) + span + maxPageLen + sourceBufSize; src.n > bound {
				t.Fatalf("Read took %d bytes from the source, want at most %d", src.n, bound)
			}
			if c := cap(d.cr.partial); c != 0 {
				t.Errorf("partial capacity %d after the limit error, want it released", c)
			}
		})
	}
}
