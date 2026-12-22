package oggopus

import (
	"bytes"
	"errors"
	"slices"
	"strings"
	"testing"
)

// findAudioPage walks stream's pages and returns where the first audio page that
// satisfies pick starts (pageOff) and how long it is (pageLen), where the first
// audio page starts (audioStart), and how many audio packets complete on the
// audio pages before it. pick sees the page and how many audio pages precede it.
// The two header pages must each hold exactly one whole header packet, so a
// caller can drop pages after them.
func findAudioPage(tb testing.TB, stream []byte, pick func(pg *page, before int) bool) (audioStart, pageOff, pageLen, completedBefore int) {
	tb.Helper()
	off, index := 0, 0
	for off < len(stream) {
		pg, n, err := parsePage(stream[off:])
		if err != nil {
			tb.Fatalf("parsePage at %d: %v", off, err)
		}
		if index < 2 {
			if len(pg.segTable) == 0 || pg.segTable[len(pg.segTable)-1] == maxSegmentLen || pg.granule != 0 {
				tb.Fatalf("page %d is not a whole header page (granule %d)", index, pg.granule)
			}
		}
		if index == 2 {
			audioStart = off
		}
		if index >= 2 {
			if pick(&pg, index-2) {
				return audioStart, off, n, completedBefore
			}
			for _, l := range pg.segTable {
				if l < maxSegmentLen {
					completedBefore++
				}
			}
		}
		off += n
		index++
	}
	tb.Fatal("no page satisfies pick")
	return 0, 0, 0, 0
}

// croppedAt returns stream with its audio pages before the first one that
// satisfies pick removed, as a cut out of a longer stream leaves it (RFC 7845
// section 4.5): the header pages, then the audio from that page on. It also
// returns how many audio packets complete on the removed pages. pick sees the
// page and how many audio pages precede it.
func croppedAt(tb testing.TB, stream []byte, pick func(pg *page, before int) bool) (cropped []byte, completedBefore int) {
	tb.Helper()
	audioStart, off, _, completedBefore := findAudioPage(tb, stream, pick)
	return append(bytes.Clone(stream[:audioStart]), stream[off:]...), completedBefore
}

// withoutPage returns stream with the first audio page that satisfies pick
// removed and every other page kept, so the pages after it keep their sequence
// numbers and the stream has a hole where the page was. It also returns how many
// audio packets complete on the audio pages before the removed one. pick sees the
// page and how many audio pages precede it.
func withoutPage(tb testing.TB, stream []byte, pick func(pg *page, before int) bool) (damaged []byte, completedBefore int) {
	tb.Helper()
	_, off, n, completedBefore := findAudioPage(tb, stream, pick)
	return slices.Concat(stream[:off], stream[off+n:]), completedBefore
}

// TestReaderDropsLeadingFragmentWithoutStart pins that a page which continues a
// packet the reader never saw the start of does not turn the leftover bytes into a
// packet. A stream cut out of a longer one can begin on such a page. The reader
// must yield exactly the packets that start after the cut. ffmpeg 9.0.2 and opusdec
// from opus-tools 0.2 decode a stream cut like the first row's to the sample count
// of those packets after the pre-skip and end trim.
func TestReaderDropsLeadingFragmentWithoutStart(t *testing.T) {
	// 256 kbps stereo packets take more than one lacing value each, so packets span
	// pages when a page holds one or two lacing values. A row whose layout has no
	// page of the kind it needs fails in croppedAt.
	base := seekFixture(t, 2, 20, 2*48000, 256000)
	rows := []struct {
		name    string
		maxSegs int
		pick    func(pg *page, before int) bool
	}{
		{
			// The fragment ends on the first kept page.
			name:    "fragment ends on the first page",
			maxSegs: 2,
			pick: func(pg *page, before int) bool {
				return before >= 20 && pg.flags&flagContinued != 0 && pg.segTable[0] < maxSegmentLen
			},
		},
		{
			// The first kept page is all fragment and the packet ends on the next
			// page, so the skip has to carry across a page.
			name:    "fragment spans the first page",
			maxSegs: 1,
			pick: func(pg *page, before int) bool {
				return before >= 20 && pg.flags&flagContinued != 0 && pg.segTable[0] == maxSegmentLen
			},
		},
	}
	for _, row := range rows {
		t.Run(row.name, func(t *testing.T) {
			stream := repage(t, base, &repageOpts{maxSegs: row.maxSegs})
			_, all := readContainer(t, bytes.NewReader(stream))
			cropped, completedBefore := croppedAt(t, stream, row.pick)

			// The packet whose start was cut away is all[completedBefore]; every
			// packet after it starts on a kept page.
			want := all[completedBefore+1:]
			_, got := readContainer(t, bytes.NewReader(cropped))
			if len(got) != len(want) {
				t.Fatalf("read %d packets from the cut stream, want %d (the first read packet is %d bytes, the first wanted one %d)",
					len(got), len(want), len(got[0]), len(want[0]))
			}
			for i := range want {
				if !bytes.Equal(got[i], want[i]) {
					t.Fatalf("packet %d of the cut stream differs from packet %d of the whole one", i, completedBefore+1+i)
				}
			}
			// The fuzz target's reference reassembly must follow the same rule, or
			// FuzzContainerReader would report the reader on a mutated stream.
			ref := refPackets(cropped)
			if len(ref) != len(want)+2 {
				t.Fatalf("refPackets yields %d audio packets, want %d", len(ref)-2, len(want))
			}
			for i := range want {
				if !bytes.Equal(ref[i+2], want[i]) {
					t.Fatalf("refPackets audio packet %d differs from the reader's", i)
				}
			}
		})
	}
}

// TestReaderDropsPacketsAcrossMissingPage pins that a page missing from the
// middle of a stream does not join the head of the packet it interrupted to the
// continued bytes of the page after it. The packets that lost bytes are dropped
// and every other packet is returned intact. The fuzz target's reference
// reassembly must follow the same rule.
func TestReaderDropsPacketsAcrossMissingPage(t *testing.T) {
	// 256 kbps stereo packets take more than one lacing value each, so packets span
	// pages when a page holds one or two lacing values. A row whose layout has no
	// page of the kind it needs fails in withoutPage.
	base := seekFixture(t, 2, 20, 2*48000, 256000)
	endsOneStartsNext := func(pg *page, before int) bool {
		return before >= 20 && pg.flags&flagContinued != 0 && len(pg.segTable) == 2 &&
			pg.segTable[0] < maxSegmentLen && pg.segTable[1] == maxSegmentLen
	}
	rows := []struct {
		name    string
		maxSegs int
		lost    int  // packets that lose bytes with the page
		empty   bool // a page without segments follows every page from OpusTags on
		pick    func(pg *page, before int) bool
	}{
		{
			// The page holds the end of one packet and the start of the next, so both
			// are lost and the page after it continues the second.
			name:    "lost page ends one packet and starts the next",
			maxSegs: 2,
			lost:    2,
			pick:    endsOneStartsNext,
		},
		{
			// The gap shows at a page without segments, which carries no part of the
			// packet but must still drop it.
			name:    "lost page before a page without segments",
			maxSegs: 2,
			lost:    2,
			empty:   true,
			pick:    endsOneStartsNext,
		},
		{
			// The page is all middle of one packet; the pages around it belong to it.
			name:    "lost page is the middle of one packet",
			maxSegs: 1,
			lost:    1,
			pick: func(pg *page, before int) bool {
				return before >= 20 && pg.flags&flagContinued != 0 && pg.segTable[0] == maxSegmentLen
			},
		},
	}
	for _, row := range rows {
		t.Run(row.name, func(t *testing.T) {
			stream := repage(t, base, &repageOpts{maxSegs: row.maxSegs})
			if row.empty {
				stream = withEmptyPages(t, stream)
				// withoutPage expects OpusTags on the second page.
				offs, _, _ := pageMetaOf(t, stream)
				stream = slices.Concat(stream[:offs[1]], stream[offs[2]:])
			}
			_, all := readContainer(t, bytes.NewReader(stream))
			damaged, completedBefore := withoutPage(t, stream, row.pick)

			want := slices.Concat(all[:completedBefore], all[completedBefore+row.lost:])
			_, got := readContainer(t, bytes.NewReader(damaged))
			if len(got) != len(want) {
				t.Fatalf("read %d packets from the damaged stream, want %d", len(got), len(want))
			}
			for i := range want {
				if !bytes.Equal(got[i], want[i]) {
					t.Fatalf("packet %d of the damaged stream is %d bytes, want %d", i, len(got[i]), len(want[i]))
				}
			}
			ref := refPackets(damaged)
			if len(ref) != len(want)+2 {
				t.Fatalf("refPackets yields %d audio packets, want %d", len(ref)-2, len(want))
			}
			for i := range want {
				if !bytes.Equal(ref[i+2], want[i]) {
					t.Fatalf("refPackets audio packet %d differs from the reader's", i)
				}
			}
		})
	}
}

// TestReaderHeaderPagesExemptFromGapRules pins that the rules for audio pages
// after a sequence gap or a continued flag with nothing pending do not apply to
// header pages: a header packet is joined across a missing page, and the bytes of
// a header page with a stray continued flag are kept. The joined OpusTags is then
// parsed as usual, so its length decides the outcome: one that lost no bytes fails
// on its comment lengths; a longer one is cut, needs only its magic and keeps the
// comments that fit (RFC 7845 section 5.2). Pages without segments between its pages
// lose no bytes. refPackets must agree with the reader on each.
func TestReaderHeaderPagesExemptFromGapRules(t *testing.T) {
	stream := func(tags []byte, contTags bool) []byte {
		p := &pager{t: t, serial: 0x1234, max: maxPageSegments}
		p.add(testHead(1, 312).marshal(), 0)
		p.flush(false)
		p.max = 100 // OpusTags pages of 100 lacing values, 25,500 bytes
		p.cont = contTags
		p.add(tags, 0)
		p.flush(false)
		p.max = maxPageSegments
		for i := range 5 {
			p.add(filled(17), int64((i+1)*960))
		}
		p.flush(true)
		return p.out.Bytes()
	}
	sameAudio := func(t *testing.T, s []byte, wantN int) {
		t.Helper()
		_, got := readContainer(t, bytes.NewReader(s))
		ref := refPackets(s)
		if len(got) != wantN || len(ref) != wantN+2 {
			t.Fatalf("reader yields %d audio packets, refPackets %d; want %d", len(got), len(ref)-2, wantN)
		}
		for i := range got {
			if !bytes.Equal(got[i], ref[i+2]) {
				t.Fatalf("audio packet %d differs from refPackets", i)
			}
		}
	}

	rows := []struct {
		name    string
		comment int  // length of the one comment
		cut     bool // the joined OpusTags is longer than 61,440 bytes, so NewDecoder parses it as cut
	}{
		{"joined OpusTags fails its parse", 60000, false},
		{"joined OpusTags is cut", 100000, true},
	}
	for _, row := range rows {
		t.Run(row.name, func(t *testing.T) {
			tags := opusTags{vendor: "v", comments: []string{strings.Repeat("x", row.comment)}}.marshal()
			whole := stream(tags, false)
			offs, _, _ := pageMetaOf(t, whole)
			damaged := slices.Concat(whole[:offs[2]], whole[offs[3]:]) // without the second OpusTags page
			joined := slices.Concat(tags[:25500], tags[2*25500:])
			joined = joined[:min(len(joined), maxHeaderPacketLen)]
			if ref := refPackets(damaged); len(ref) < 2 || !bytes.Equal(ref[1], joined) {
				t.Fatalf("refPackets does not join OpusTags across the missing page")
			}
			d, err := NewDecoder(bytes.NewReader(damaged))
			if !row.cut {
				if err == nil || errors.Is(err, ErrPacketTooLarge) || errors.Is(err, ErrNotOpus) {
					t.Fatalf("NewDecoder: %v; want a plain OpusTags error", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("NewDecoder: %v", err)
			}
			// The vendor lies on the first OpusTags page, before the gap; the one
			// comment crosses the cut.
			if got := d.Vendor(); got != "v" {
				t.Fatalf("Vendor = %q, want %q", got, "v")
			}
			if got := d.Tags(); got != nil {
				t.Fatalf("Tags = %.40q, want nil", got)
			}
			sameAudio(t, damaged, 5)
		})
	}

	t.Run("pages without segments inside OpusTags", func(t *testing.T) {
		comment := strings.Repeat("x", 40000)
		s := withEmptyPages(t, stream(opusTags{vendor: "v", comments: []string{comment}}.marshal(), false))
		d, err := NewDecoder(bytes.NewReader(s))
		if err != nil {
			t.Fatalf("NewDecoder: %v", err)
		}
		if got := d.Tags(); len(got) != 1 || got[0].Name != comment {
			t.Fatalf("Tags = %.40q, want the one comment of %d bytes", got, len(comment))
		}
		sameAudio(t, s, 5)
	})

	t.Run("continued flag on the OpusTags page", func(t *testing.T) {
		s := stream(opusTags{vendor: "v"}.marshal(), true)
		if _, err := NewDecoder(bytes.NewReader(s)); err != nil {
			t.Fatalf("NewDecoder: %v", err)
		}
		sameAudio(t, s, 5)
	})
}

// TestReaderRepeatedPage pins that a page sent twice counts as a sequence gap.
// The packet left pending when the first copy ends is dropped rather than fused
// with the tail the second copy repeats, that tail is skipped, and the packets
// that complete on the second copy are queued again. refPackets must agree.
func TestReaderRepeatedPage(t *testing.T) {
	pkts := make([][]byte, 12)
	for i := range pkts {
		pkts[i] = filled(600) // lacing [255 255 90]
		pkts[i][1] = byte(i)
	}
	stream := limitStream(t, testHead(1, 312).marshal(), opusTags{vendor: "v"}.marshal(), pkts, 5, true)
	offs, _, _ := pageMetaOf(t, stream)
	// Audio page 1 completes packet 1, holds packet 2 and starts packet 3.
	pg, _, err := parsePage(stream[offs[3]:])
	if err != nil || !bytes.Equal(pg.segTable, []byte{90, 255, 255, 90, 255}) {
		t.Fatalf("audio page 1 lacing %v, %v; want [90 255 255 90 255]", pg.segTable, err)
	}
	damaged := slices.Concat(stream[:offs[4]], stream[offs[3]:offs[4]], stream[offs[4]:])

	ids := func(pkts [][]byte) []int {
		out := make([]int, len(pkts))
		for i, p := range pkts {
			out[i] = -len(p) // a packet of another length shows as its negated length
			if len(p) == 600 {
				out[i] = int(p[1])
			}
		}
		return out
	}
	want := []int{0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
	if _, got := readContainer(t, bytes.NewReader(damaged)); !slices.Equal(ids(got), want) {
		t.Errorf("reader yields packets %v, want %v", ids(got), want)
	}
	if ref := refPackets(damaged); len(ref) < 2 || !slices.Equal(ids(ref[2:]), want) {
		t.Errorf("refPackets yields audio packets %v, want %v", ids(ref[min(2, len(ref)):]), want)
	}
}

// TestReaderPassesOverEmptyPages pins that pages without segments carry nothing:
// put after every page of a stream whose packets span pages, between the headers
// and inside packets included, they change no output, length or seek. refPackets
// must agree.
func TestReaderPassesOverEmptyPages(t *testing.T) {
	stream := repage(t, seekFixture(t, 1, 20, 3*48000, 256000), &repageOpts{maxSegs: 2, trimFinal: 100})
	padded := withEmptyPages(t, stream)
	want := streamingDecode(t, stream)
	if got := streamingDecode(t, padded); !bytes.Equal(got, want) {
		t.Fatalf("Read yields %d bytes, want the %d bytes of the stream without empty pages", len(got), len(want))
	}
	if got, want := refPackets(padded), refPackets(stream); !slices.EqualFunc(got, want, bytes.Equal) {
		t.Errorf("refPackets yields %d packets, want %d", len(got), len(want))
	}
	if n, err := seekDecoder(t, padded).Length(); err != nil || n != int64(len(want)/2) {
		t.Errorf("Length = %d, %v; want %d", n, err, len(want)/2)
	}
	const target = 100000
	requireLanding(t, seekDecoder(t, padded), target)
	for _, exact := range []bool{false, true} {
		wantAt, wantRest := seekRead(t, stream, target, exact)
		if at, rest := seekRead(t, padded, target, exact); at != wantAt || !bytes.Equal(rest, wantRest) {
			t.Errorf("seek (exact %v) = %d, then %d bytes; want %d, then %d", exact, at, len(rest), wantAt, len(wantRest))
		}
	}
}
