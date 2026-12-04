package oggopus

import (
	"errors"
	"io"
	"slices"
	"testing"

	"github.com/tphakala/go-opus/opus"
)

// TestLengthUnreadablePacketDuration pins which packets Length has to measure. A
// packet whose duration cannot be read makes Length and the seeks return
// ErrSeekUnsupported when it lies on the first audio page, or, in a stream with no
// end-of-stream page, among the packets counted into the decoded total. Anywhere
// else Length does not read it and succeeds. Sequential decoding still works up to
// the packet either way.
func TestLengthUnreadablePacketDuration(t *testing.T) {
	const pkt = 960 // samples of one 20 ms packet
	good := []byte{0xFC, 0xFF, 0xFE}
	bad := []byte{0xFB} // frame count code 3 without its frame count byte
	if _, err := opus.PacketDuration(bad); err == nil {
		t.Fatal("the bad packet has a readable duration: the rows would test nothing")
	}

	rows := []struct {
		name   string
		pages  []hostilePage
		badAt  int // index of the unreadable packet
		eos    bool
		length int64 // the Length when it succeeds, or -1 for ErrSeekUnsupported
	}{
		{
			name:   "first audio page, end-of-stream page",
			pages:  []hostilePage{{3, 2 * pkt}, {3, 5 * pkt}},
			badAt:  1,
			eos:    true,
			length: -1,
		},
		{
			name:   "first audio page, no end-of-stream page",
			pages:  []hostilePage{{3, 2 * pkt}, {3, 5 * pkt}, {1, 6 * pkt}},
			badAt:  2,
			length: -1,
		},
		{
			// With an end-of-stream page the length is the final granule position
			// minus the pre-skip, so no packet after the first audio page is read.
			name:   "last page, end-of-stream page",
			pages:  []hostilePage{{3, 3 * pkt}, {3, 5 * pkt}},
			badAt:  5,
			eos:    true,
			length: 5*pkt - 312,
		},
		{
			// Without one the packets after the next-to-last granule position are
			// counted: here the one on the last page.
			name:   "last page, no end-of-stream page",
			pages:  []hostilePage{{3, 3 * pkt}, {3, 6 * pkt}, {1, 6 * pkt}},
			badAt:  6,
			length: -1,
		},
		{
			// The packets on the page that carries the next-to-last granule position
			// are in that position already, so they are not read.
			name:   "next-to-last page, no end-of-stream page",
			pages:  []hostilePage{{3, 3 * pkt}, {3, 5 * pkt}, {1, 6 * pkt}},
			badAt:  4,
			length: 6*pkt - 312,
		},
	}
	for _, row := range rows {
		t.Run(row.name, func(t *testing.T) {
			// hostileStream takes as many packets as the pages name, seven at most.
			pkts := slices.Repeat([][]byte{good}, 7)
			pkts[row.badAt] = bad
			d := seekDecoder(t, hostileStream(t, pkts, row.pages, 312, row.eos))

			length, err := d.Length()
			if row.length < 0 {
				if !errors.Is(err, ErrSeekUnsupported) {
					t.Fatalf("Length = %d, %v; want an error wrapping ErrSeekUnsupported", length, err)
				}
				for name, seek := range map[string]func(int64) (int64, error){"SeekToSample": d.SeekToSample, "SeekToSampleExact": d.SeekToSampleExact} {
					if _, err := seek(0); !errors.Is(err, ErrSeekUnsupported) {
						t.Fatalf("%s err = %v, want an error wrapping ErrSeekUnsupported", name, err)
					}
				}
			} else if err != nil || length != row.length {
				t.Fatalf("Length = %d, %v; want %d", length, err, row.length)
			}

			// Whatever Length said, Read yields every packet before the unreadable one:
			// 960 samples each minus the pre-skip, in mono 16-bit. ReadAll stops at
			// the error the unreadable packet raises.
			pcm, _ := io.ReadAll(d)
			if want := 2 * (row.badAt*pkt - 312); len(pcm) != want {
				t.Fatalf("read %d bytes before the unreadable packet, want %d", len(pcm), want)
			}
		})
	}
}
