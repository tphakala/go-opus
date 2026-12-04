package oggopus

import (
	"bytes"
	"testing"
)

// croppedAt returns stream with its audio pages before the first one that
// satisfies pick removed, as a cut out of a longer stream leaves it (RFC 7845
// section 4.5): the header pages, then the audio from that page on. It also
// returns how many audio packets complete on the removed pages. pick sees the
// page and how many audio pages precede it.
func croppedAt(t *testing.T, stream []byte, pick func(pg *page, before int) bool) (cropped []byte, completedBefore int) {
	t.Helper()
	off, audioStart, index := 0, 0, 0
	for off < len(stream) {
		pg, n, err := parsePage(stream[off:])
		if err != nil {
			t.Fatalf("parsePage at %d: %v", off, err)
		}
		if index < 2 {
			// The cut keeps the first two pages as the headers, so each must hold
			// exactly one header packet.
			if len(pg.segTable) == 0 || pg.segTable[len(pg.segTable)-1] == maxSegmentLen || pg.granule != 0 {
				t.Fatalf("page %d is not a whole header page (granule %d)", index, pg.granule)
			}
		}
		if index == 2 {
			audioStart = off
		}
		if index >= 2 {
			if pick(&pg, index-2) {
				return append(bytes.Clone(stream[:audioStart]), stream[off:]...), completedBefore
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
	t.Fatal("no page satisfies pick")
	return nil, 0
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
