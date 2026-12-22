package oggopus

import (
	"bufio"
	"bytes"
	"errors"
	"io"
	"math/rand/v2"
	"runtime"
	"testing"
	"weak"

	"github.com/tphakala/go-opus/internal/opustest"
)

// writeOnly wraps an io.Writer while deliberately NOT implementing io.Seeker.
// It is the regression guard for the go-flac BirdWeather zero-duration bug: an
// oggopus stream written through it must still carry the correct duration,
// because the granule is written inline per page rather than backpatched.
type writeOnly struct{ w io.Writer }

func (wo writeOnly) Write(p []byte) (int, error) { return wo.w.Write(p) }

// synthPackets builds n deterministic pseudo-packets with a spread of lengths,
// including lengths that are exact multiples of 255 (which force a terminating
// zero lacing segment). Contents are arbitrary because the container is
// codec-independent; only exact byte round-tripping is asserted.
func synthPackets(n int) [][]byte {
	r := rand.New(rand.NewPCG(42, 99))
	pkts := make([][]byte, n)
	for i := range pkts {
		var length int
		switch i % 5 {
		case 0:
			length = 1 + r.IntN(60)
		case 1:
			length = 255 // exact multiple: terminating zero segment
		case 2:
			length = 510
		default:
			length = 40 + r.IntN(400)
		}
		p := make([]byte, length)
		for j := range p {
			p[j] = byte(r.Uint32())
		}
		pkts[i] = p
	}
	return pkts
}

func writeContainer(t *testing.T, w io.Writer, head opusHead, tags opusTags, pkts [][]byte, dur int, sourceSamples int64) {
	t.Helper()
	cw, err := newContainerWriter(w, 0xCAFEBABE, head, tags)
	if err != nil {
		t.Fatalf("newContainerWriter: %v", err)
	}
	for _, p := range pkts {
		if err := cw.writePacket(p, dur); err != nil {
			t.Fatalf("writePacket: %v", err)
		}
	}
	if err := cw.close(sourceSamples); err != nil {
		t.Fatalf("close: %v", err)
	}
}

// pageInfo records the structural facts of one page, so tests can assert granule
// progression and paging without re-decoding, the container-structure check the
// go-flac seekability regression argues for.
type pageInfo struct {
	granule   int64
	flags     headerType
	sequence  uint32
	packets   int  // packets that completed on this page
	continued bool // page begins with the tail of a prior packet
}

// scanPages parses every page of stream without reassembling packets.
func scanPages(t *testing.T, stream []byte) []pageInfo {
	t.Helper()
	br := bufio.NewReader(bytes.NewReader(stream))
	var pages []pageInfo
	var pg page
	for {
		if err := readPage(br, &pg); err != nil {
			if errors.Is(err, io.EOF) {
				return pages
			}
			t.Fatalf("readPage: %v", err)
		}
		packets := 0
		for _, l := range pg.segTable {
			if l < maxSegmentLen {
				packets++
			}
		}
		pages = append(pages, pageInfo{
			granule:   pg.granule,
			flags:     pg.flags,
			sequence:  pg.sequence,
			packets:   packets,
			continued: pg.flags&flagContinued != 0,
		})
	}
}

func readContainer(t *testing.T, r io.Reader) (cr *containerReader, packets [][]byte) {
	t.Helper()
	cr, err := newContainerReader(bufio.NewReader(r), nil)
	if err != nil {
		t.Fatalf("newContainerReader: %v", err)
	}
	return cr, drainPackets(t, cr)
}

// drainPackets returns copies of every remaining packet of cr. The copies are
// required: packets alias the reader's page buffer or arena, which the next page
// overwrites.
func drainPackets(t *testing.T, cr *containerReader) [][]byte {
	t.Helper()
	var got [][]byte
	for {
		p, err := cr.nextPacket()
		if errors.Is(err, io.EOF) {
			return got
		}
		if err != nil {
			t.Fatalf("nextPacket: %v", err)
		}
		got = append(got, bytes.Clone(p))
	}
}

// TestContainerRoundTrip is the core "Ogg round-trips" gate: a sequence of opus
// packets with durations goes through the writer and comes back through the
// reader byte-identical, with the granule accounting exact.
func TestContainerRoundTrip(t *testing.T) {
	const (
		n       = 37
		dur     = 960 // 20 ms at 48 kHz
		preSkip = 312
	)
	pkts := synthPackets(n)
	// Choose a source count that end-trims part of the last frame.
	source := int64(n*dur - preSkip - 137)

	var buf bytes.Buffer
	head := testHead(2, preSkip)
	writeContainer(t, &buf, head, opusTags{vendor: "go-opus", comments: []string{"A=1", "B=2"}}, pkts, dur, source)

	cr, got := readContainer(t, bytes.NewReader(buf.Bytes()))

	if len(got) != len(pkts) {
		t.Fatalf("packet count: got %d, want %d", len(got), len(pkts))
	}
	for i := range pkts {
		if !bytes.Equal(got[i], pkts[i]) {
			t.Fatalf("packet %d differs (got %d bytes, want %d)", i, len(got[i]), len(pkts[i]))
		}
	}

	// Header round-trip.
	if cr.head.channels != 2 || cr.head.preSkip != preSkip {
		t.Fatalf("head mismatch: %+v", cr.head)
	}
	if cr.tags.vendor != "go-opus" || len(cr.tags.comments) != 2 {
		t.Fatalf("tags mismatch: %+v", cr.tags)
	}

	// Granule accounting: finalGranule - preSkip == source sample count.
	total, ok := cr.totalSamples()
	if !ok {
		t.Fatalf("totalSamples not available")
	}
	if total != source {
		t.Fatalf("total samples: got %d, want %d", total, source)
	}
	if cr.finalGranule != preSkip+source {
		t.Fatalf("final granule: got %d, want %d", cr.finalGranule, preSkip+source)
	}

	assertPageStructure(t, scanPages(t, buf.Bytes()))
}

// TestContainerPacketSpanningPages exercises a packet larger than one page
// (> 255*255 bytes) plus enough packets to fill several pages, verifying the
// continuation flags and reassembly. The head has two streams, so the 200000-byte
// packet is within the audio packet limit.
func TestContainerPacketSpanningPages(t *testing.T) {
	pkts := [][]byte{
		bytes.Repeat([]byte{0x11}, 30),
		makeRamp(200000),                           // spans multiple pages
		bytes.Repeat([]byte{0x22}, maxPageBodyLen), // exactly one full page body
		bytes.Repeat([]byte{0x33}, 17),
	}
	const dur, preSkip = 960, 312
	source := int64(len(pkts)*dur - preSkip)

	var buf bytes.Buffer
	writeContainer(t, &buf, testStreamsHead(2, preSkip), opusTags{vendor: "v"}, pkts, dur, source)

	_, got := readContainer(t, bytes.NewReader(buf.Bytes()))
	if len(got) != len(pkts) {
		t.Fatalf("packet count: got %d, want %d", len(got), len(pkts))
	}
	for i := range pkts {
		if !bytes.Equal(got[i], pkts[i]) {
			t.Fatalf("spanning packet %d differs: got %d bytes want %d", i, len(got[i]), len(pkts[i]))
		}
	}
	// A continuation flag must appear because a packet spanned pages.
	sawContinued := false
	for _, pi := range scanPages(t, buf.Bytes()) {
		if pi.continued {
			sawContinued = true
		}
	}
	if !sawContinued {
		t.Fatalf("expected a continued page for the spanning packet")
	}
	assertPageStructure(t, scanPages(t, buf.Bytes()))
}

// TestContainerReleasesOversizedPacketBuffers pins that a packet spanning
// several pages does not keep the packet arena or the partial-packet buffer at
// its size for the rest of the stream: once the reader has moved past it, both
// are back within maxReusedBuf. The head has two streams, so the 200000-byte
// packet is within the audio packet limit.
func TestContainerReleasesOversizedPacketBuffers(t *testing.T) {
	pkts := [][]byte{
		bytes.Repeat([]byte{0x11}, 30),
		makeRamp(200000), // spans several pages, well over maxReusedBuf
		bytes.Repeat([]byte{0x22}, maxPageBodyLen),
		bytes.Repeat([]byte{0x33}, 17),
	}
	const dur, preSkip = 960, 312
	var buf bytes.Buffer
	writeContainer(t, &buf, testStreamsHead(2, preSkip), opusTags{vendor: "v"}, pkts, dur, int64(len(pkts)*dur-preSkip))

	cr, got := readContainer(t, bytes.NewReader(buf.Bytes()))
	if len(got) != len(pkts) {
		t.Fatalf("packet count: got %d, want %d", len(got), len(pkts))
	}
	for i := range pkts {
		if !bytes.Equal(got[i], pkts[i]) {
			t.Fatalf("packet %d differs: got %d bytes, want %d", i, len(got[i]), len(pkts[i]))
		}
	}
	if c := cap(cr.arena); c > maxReusedBuf {
		t.Errorf("arena capacity %d after the large packet, want at most %d", c, maxReusedBuf)
	}
	if c := cap(cr.partial); c > maxReusedBuf {
		t.Errorf("partial capacity %d after the large packet, want at most %d", c, maxReusedBuf)
	}

	// A packet left dangling (its next page does not continue it) is dropped, not
	// joined to the packet that page starts, and its buffer is released too.
	buf.Reset()
	writeContainer(t, &buf, testStreamsHead(2, preSkip), opusTags{vendor: "v"}, nil, dur, 0)
	cr, err := newContainerReader(bufio.NewReader(bytes.NewReader(buf.Bytes())), nil)
	if err != nil {
		t.Fatalf("newContainerReader: %v", err)
	}
	full := bytes.Repeat([]byte{maxSegmentLen}, maxPageSegments)
	for i := range 3 {
		var flags headerType
		if i > 0 {
			flags = flagContinued
		}
		pg := page{flags: flags, serial: cr.serial, sequence: uint32(i), granule: granuleNone, segTable: full, body: make([]byte, maxPageBodyLen)}
		if err := cr.processPage(&pg); err != nil {
			t.Fatalf("processPage: %v", err)
		}
	}
	if c := cap(cr.partial); c <= maxReusedBuf {
		t.Fatalf("partial capacity %d after three full pages, want it above maxReusedBuf (%d)", c, maxReusedBuf)
	}
	pg := page{serial: cr.serial, sequence: 3, granule: dur, segTable: []byte{17}, body: make([]byte, 17)}
	if err := cr.processPage(&pg); err != nil {
		t.Fatalf("processPage: %v", err)
	}
	if len(cr.queue) != 1 || len(cr.queue[0]) != 17 {
		sizes := make([]int, len(cr.queue))
		for i, q := range cr.queue {
			sizes[i] = len(q)
		}
		t.Errorf("queue after the dangling packet holds packets of %v bytes, want one of 17", sizes)
	}
	if c := cap(cr.partial); c > maxReusedBuf {
		t.Errorf("partial capacity %d after the dangling packet was dropped, want at most %d", c, maxReusedBuf)
	}
}

// TestContainerDroppedArenaIsReleased pins that a seek (repositionAt) after an
// oversized packet releases the arena that holds it and restores the buffers'
// initial capacity. The queue still holds the large packet, which aliases the
// arena, so its slots keep the old arena reachable unless they are cleared. The
// head has two streams, so the 200000-byte packet is within the audio packet
// limit. No packet is left spanning pages, so partial holds only what
// repositionAt gives it.
func TestContainerDroppedArenaIsReleased(t *testing.T) {
	pkts := [][]byte{
		makeRamp(200000),
		bytes.Repeat([]byte{0x11}, 17),
		bytes.Repeat([]byte{0x22}, 17),
	}
	const dur, preSkip = 960, 312
	var buf bytes.Buffer
	writeContainer(t, &buf, testStreamsHead(2, preSkip), opusTags{vendor: "v"}, pkts, dur, int64(len(pkts)*dur-preSkip))

	cr, err := newContainerReader(bufio.NewReader(bytes.NewReader(buf.Bytes())), nil)
	if err != nil {
		t.Fatalf("newContainerReader: %v", err)
	}
	first, err := cr.nextPacket()
	if err != nil || len(first) != len(pkts[0]) {
		t.Fatalf("first packet: %d bytes, err %v; want %d bytes", len(first), err, len(pkts[0]))
	}
	if cap(cr.arena) <= maxReusedBuf {
		t.Fatalf("arena capacity %d after the large packet, want it above maxReusedBuf (%d)", cap(cr.arena), maxReusedBuf)
	}
	old := weak.Make(&cr.arena[:1][0])
	cr.repositionAt(bytes.NewReader(nil))
	if c := cap(cr.arena); c > maxReusedBuf || c < minPacketBuf {
		t.Fatalf("arena capacity %d after repositionAt, want the oversized one dropped and at least %d", c, minPacketBuf)
	}
	if c := cap(cr.partial); c < minPacketBuf {
		t.Fatalf("partial capacity %d after repositionAt, want at least %d", c, minPacketBuf)
	}
	for range 3 {
		runtime.GC()
	}
	if old.Value() != nil {
		t.Error("the dropped arena is still reachable from the container reader")
	}
	runtime.KeepAlive(cr)
}

// TestContainerLargePacketsDoNotReallocate pins that packets up to a page body
// long, which span two pages, are reassembled in the reused arena and partial
// buffer: reading 100 of them costs about the same allocations as reading 10.
// 61200 bytes is the largest frame payload (48 frames of 1275 bytes). Each buffer
// holds one such packet at a time, whose grown and rounded-up capacity must stay
// within maxReusedBuf.
func TestContainerLargePacketsDoNotReallocate(t *testing.T) {
	// The measured difference is 2 for 61200-byte packets (3 under -race) and 0 for
	// page-body ones, on darwin/arm64, linux/amd64 and linux/386. A per-page slice
	// that doubles would add about 3 more.
	const slack = 4
	for _, size := range []int{61200, maxPageBodyLen} {
		read := func(n int) float64 {
			pkts := make([][]byte, n)
			for i := range pkts {
				pkts[i] = makeRamp(size)
			}
			var buf bytes.Buffer
			writeContainer(t, &buf, testHead(1, 312), opusTags{vendor: "v"}, pkts, 960, int64(n*960-312))
			data := buf.Bytes()
			return testing.AllocsPerRun(3, func() {
				cr, err := newContainerReader(bufio.NewReader(bytes.NewReader(data)), nil)
				if err != nil {
					t.Fatalf("newContainerReader: %v", err)
				}
				for {
					if _, err := cr.nextPacket(); err != nil {
						if !errors.Is(err, io.EOF) {
							t.Fatalf("nextPacket: %v", err)
						}
						return
					}
				}
			})
		}
		short, long := read(10), read(100)
		if long-short > slack {
			t.Errorf("%d-byte packets: 100 cost %.0f allocations, 10 cost %.0f; want a difference of at most %d", size, long, short, slack)
		}
	}
}

// TestContainerCarriedPacketsUpTo8KiBDoNotAllocate pins the documented initial
// size of the packet buffers, 8 KiB, which holds the largest packet this
// package's encoder writes: packets of 8 KiB, each continued from one page to the
// next, are read without allocating once the reader is built. The size is a
// literal so that shrinking minPacketBuf fails the test.
func TestContainerCarriedPacketsUpTo8KiBDoNotAllocate(t *testing.T) {
	const n, size = 20, 8 << 10
	pkts := make([][]byte, n)
	for i := range pkts {
		pkts[i] = makeRamp(size)
	}
	// 20 lacing values per page: a packet of 8 KiB has 33.
	data := limitStream(t, testHead(1, 312).marshal(), opusTags{vendor: "v"}.marshal(), pkts, 20, true)

	var got int
	var readErr error
	counts := opustest.MallocsUntilZero(func() func() {
		cr, err := newContainerReader(bufio.NewReader(bytes.NewReader(data)), nil)
		if err != nil {
			t.Fatalf("newContainerReader: %v", err)
		}
		got = 0
		return func() {
			for {
				pkt, err := cr.nextPacket()
				if err != nil {
					if !errors.Is(err, io.EOF) {
						readErr = err
					}
					return
				}
				if len(pkt) == size {
					got++
				}
			}
		}
	})
	if readErr != nil {
		t.Fatalf("nextPacket: %v", readErr)
	}
	if got != n {
		t.Fatalf("read %d packets of %d bytes, want %d", got, size, n)
	}
	if counts[len(counts)-1] != 0 {
		t.Errorf("reading the packets allocated %v times (one count per attempt), want 0 in at least one attempt", counts)
	}
}

// TestNonSeekableDurationGuard writes a full stream through a write-only sink
// (no io.Seeker) and asserts the recovered duration equals the exact source
// sample count. This is the structural proof that oggopus does not depend on
// seeking to record duration (the go-flac non-seekable zero-duration class).
func TestNonSeekableDurationGuard(t *testing.T) {
	if _, ok := any(writeOnly{}).(io.Seeker); ok {
		t.Fatal("writeOnly must not implement io.Seeker")
	}

	const (
		n       = 50
		dur     = 960
		preSkip = 312
	)
	pkts := synthPackets(n)
	source := int64(n*dur - preSkip - 500)

	var raw bytes.Buffer
	sink := writeOnly{w: &raw} // the encoder only ever sees an io.Writer
	writeContainer(t, sink, testHead(1, preSkip), opusTags{vendor: "go-opus"}, pkts, dur, source)

	cr, got := readContainer(t, &raw)
	if len(got) != n {
		t.Fatalf("packet count: got %d want %d", len(got), n)
	}
	total, ok := cr.totalSamples()
	if !ok {
		t.Fatalf("duration unavailable on non-seekable sink (the bug this guards against)")
	}
	if total != source {
		t.Fatalf("non-seekable duration: got %d, want %d", total, source)
	}
}

// TestTotalSamplesWithoutPacketOnEndPage pins that an end-of-stream page on which
// no audio packet ends gives no sample count, whatever position it carries: the
// packets before it are not trimmed to it.
func TestTotalSamplesWithoutPacketOnEndPage(t *testing.T) {
	stream := hostileStream(t, synthPackets(3), []hostilePage{{3, 3 * 960}}, 312, false)
	stream = append(stream, emptyPage(flagEOS, 2000, 0x1234, 3)...)
	cr, _ := readContainer(t, bytes.NewReader(stream))
	if total, ok := cr.totalSamples(); ok || !cr.sawEOS {
		t.Fatalf("totalSamples = %d, %v (end of stream seen: %v); want no count", total, ok, cr.sawEOS)
	}
}

// assertPageStructure checks the invariants the go-flac seekability lesson calls
// for: header pages at granule 0, BOS on the first page, EOS on the last, and a
// non-decreasing granule progression across audio pages.
func assertPageStructure(t *testing.T, pages []pageInfo) {
	t.Helper()
	if len(pages) < 3 {
		t.Fatalf("expected at least 3 pages (head, tags, audio), got %d", len(pages))
	}
	if pages[0].flags&flagBOS == 0 {
		t.Fatalf("first page missing BOS")
	}
	if pages[0].granule != 0 {
		t.Fatalf("OpusHead page granule = %d, want 0", pages[0].granule)
	}
	if pages[1].granule != 0 {
		t.Fatalf("OpusTags page granule = %d, want 0", pages[1].granule)
	}
	if pages[len(pages)-1].flags&flagEOS == 0 {
		t.Fatalf("last page missing EOS")
	}
	// Sequence numbers increase by one from zero.
	for i, pi := range pages {
		if pi.sequence != uint32(i) {
			t.Fatalf("page %d has sequence %d", i, pi.sequence)
		}
	}
	// Granule non-decreasing across pages that complete a packet (granuleNone
	// pages are mid-packet and excluded).
	var prev int64 = -1
	for _, pi := range pages {
		if pi.granule == granuleNone {
			continue
		}
		if pi.granule < prev {
			t.Fatalf("granule regressed: %d after %d", pi.granule, prev)
		}
		prev = pi.granule
	}
}

func makeRamp(n int) []byte {
	b := make([]byte, n)
	for i := range b {
		b[i] = byte(i * 7)
	}
	return b
}

// TestNewContainerReaderReuse pins the buffer recycling Reset relies on: a reused
// reader keeps its page buffer and normal-sized packet buffers, drops packet
// buffers above maxReusedBuf, and decodes the new stream exactly.
func TestNewContainerReaderReuse(t *testing.T) {
	stream := encodeOgg(t, Config{SampleRate: 48000, Channels: 1, Bitrate: 64000}, tone(9600, 1, 330, 48000))
	prev, _ := readContainer(t, bytes.NewReader(stream))
	pageBuf := &prev.pg.raw[:1][0]
	normalArena := &prev.arena[:1][0]

	cr, err := newContainerReader(bufio.NewReader(bytes.NewReader(stream)), prev)
	if err != nil {
		t.Fatalf("newContainerReader with reuse: %v", err)
	}
	if cr != prev {
		t.Error("reuse did not recycle the reader struct")
	}
	if &cr.pg.raw[:1][0] != pageBuf {
		t.Error("reuse reallocated the page buffer")
	}
	if &cr.arena[:1][0] != normalArena {
		t.Error("reuse dropped a normal-sized arena")
	}

	// Oversized buffers are not carried over.
	cr.arena = make([]byte, 0, maxReusedBuf+1)
	cr.partial = make([]byte, 0, maxReusedBuf+1)
	next, err := newContainerReader(bufio.NewReader(bytes.NewReader(stream)), cr)
	if err != nil {
		t.Fatalf("newContainerReader with oversized buffers: %v", err)
	}
	for i, p := range next.queue[len(next.queue):cap(next.queue)] {
		if p != nil {
			t.Errorf("recycled queue slot %d still points at the previous stream's arena", len(next.queue)+i)
			break
		}
	}
	if cap(next.arena) > maxReusedBuf || cap(next.partial) > maxReusedBuf {
		t.Errorf("oversized buffers carried over: arena cap %d, partial cap %d, limit %d", cap(next.arena), cap(next.partial), maxReusedBuf)
	}
	// Dropped buffers are replaced at their initial size, so a pooled Decoder does
	// not allocate again while reading the next stream.
	if cap(next.arena) < minPacketBuf || cap(next.partial) < minPacketBuf {
		t.Errorf("buffers after the drop: arena cap %d, partial cap %d, want at least %d", cap(next.arena), cap(next.partial), minPacketBuf)
	}
	_, want := readContainer(t, bytes.NewReader(stream))
	got := drainPackets(t, next)
	if len(got) != len(want) {
		t.Fatalf("reused reader returned %d packets, want %d", len(got), len(want))
	}
	for i := range got {
		if !bytes.Equal(got[i], want[i]) {
			t.Fatalf("packet %d differs after reuse", i)
		}
	}
}
