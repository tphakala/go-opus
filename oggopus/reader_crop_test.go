package oggopus

import (
	"bytes"
	"slices"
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
	rows := []struct {
		name    string
		maxSegs int
		lost    int // packets that lose bytes with the page
		pick    func(pg *page, before int) bool
	}{
		{
			// The page holds the end of one packet and the start of the next, so both
			// are lost and the page after it continues the second.
			name:    "lost page ends one packet and starts the next",
			maxSegs: 2,
			lost:    2,
			pick: func(pg *page, before int) bool {
				return before >= 20 && pg.flags&flagContinued != 0 && len(pg.segTable) == 2 &&
					pg.segTable[0] < maxSegmentLen && pg.segTable[1] == maxSegmentLen
			},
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
