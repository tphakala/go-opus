package oggopus

import (
	"bytes"
	"encoding/binary"
	"slices"
	"testing"
)

// resignPages returns a copy of data in which every structurally whole page has
// its checksum recomputed. A fuzz target runs its input through it so that a
// mutation inside a page (a granule position, a flag, a sequence number, a lacing
// value, a body byte) is not rejected by the page check. It takes the capture
// pattern at any offset as the start of a page and steps over each page it signs.
func resignPages(data []byte) []byte {
	out := bytes.Clone(data)
	for off := 0; ; {
		i := bytes.Index(out[off:], capture)
		if i < 0 {
			return out
		}
		off += i
		n := signPage(out[off:])
		if n == 0 {
			off++
			continue
		}
		off += n
	}
}

// signPage writes the checksum of the page that begins at b[0] into its header
// and returns the page's length. It returns 0 and leaves b alone when b does not
// hold a whole page: the conditions are the ones parsePage checks before the
// checksum.
func signPage(b []byte) int {
	if len(b) < pageHeaderFixedLen || string(b[:4]) != capturePattern || b[4] != pageVersion {
		return 0
	}
	hdrLen := pageHeaderFixedLen + int(b[26])
	if len(b) < hdrLen {
		return 0
	}
	segTable := b[pageHeaderFixedLen:hdrLen]
	total := hdrLen
	for _, l := range segTable {
		total += int(l)
	}
	if len(b) < total {
		return 0
	}
	binary.LittleEndian.PutUint32(b[crcFieldOffset:], pageCRC(b[:pageHeaderFixedLen], segTable, b[hdrLen:total]))
	return total
}

// withOutputGain returns a copy of stream whose OpusHead carries the output gain
// gain. The stream must start with an OpusHead page.
func withOutputGain(stream []byte, gain int16) []byte {
	out := bytes.Clone(stream)
	const gainOffset = pageHeaderFixedLen + 1 + 16 // one lacing value, then OpusHead byte 16
	binary.LittleEndian.PutUint16(out[gainOffset:], uint16(gain))
	signPage(out)
	return out
}

// TestResignPagesKeepsMutatedPagesValid pins what FuzzDecoderSeek relies on: a
// byte changed inside a page fails the page check, and after resignPages every
// page parses again with the change in place. A page that parsePage rejects
// before it reaches the checksum, and bytes that hold no page, are returned as
// they were.
func TestResignPagesKeepsMutatedPagesValid(t *testing.T) {
	pkts := [][]byte{filled(300), filled(17), filled(600)}
	stream := limitStream(t, testHead(1, 312).marshal(), opusTags{vendor: "v"}.marshal(), pkts, 2, true)
	if signed := resignPages(stream); !bytes.Equal(signed, stream) {
		t.Fatal("resignPages changed a valid stream")
	}
	offs, _, _ := pageMetaOf(t, stream)
	if len(offs) < 4 {
		t.Fatalf("fixture has %d pages, want at least 4", len(offs))
	}
	last := offs[len(offs)-1]

	for name, at := range map[string]int{
		"flags":    offs[2] + 5,
		"granule":  offs[2] + 6,
		"sequence": offs[3] + 18,
		"body":     last + pageHeaderFixedLen + int(stream[last+26]),
	} {
		t.Run(name, func(t *testing.T) {
			mutated := bytes.Clone(stream)
			mutated[at] ^= 0x40
			if got, _, _ := pageMetaOf(t, mutated); len(got) == len(offs) {
				t.Fatal("the mutated stream still parses: the mutation does not reach the page check")
			}

			signed := resignPages(mutated)
			if len(signed) != len(mutated) || signed[at] != mutated[at] {
				t.Fatal("resignPages lost the mutation")
			}
			// No row changes a lacing value, so the pages start where they did.
			if got, _, _ := pageMetaOf(t, signed); !slices.Equal(got, offs) {
				t.Fatalf("after resignPages %d of %d pages parse", len(got), len(offs))
			}
		})
	}

	noSegs := bytes.Clone(stream)
	noSegs[last+26] = 0
	if got, _, _ := pageMetaOf(t, resignPages(noSegs)); !slices.Equal(got, offs) {
		t.Fatalf("a page left without segments: %d of %d pages parse after resignPages", len(got), len(offs))
	}

	badVersion := bytes.Clone(stream)
	badVersion[last+4] = pageVersion + 1
	for name, data := range map[string][]byte{
		"last page cut short": stream[:len(stream)-1],
		"bad version":         badVersion,
		"no pages":            []byte("OggS garbage that is not a page at all"),
		"empty":               {},
	} {
		t.Run(name, func(t *testing.T) {
			if signed := resignPages(data); !bytes.Equal(signed, data) {
				t.Fatal("resignPages changed the input")
			}
		})
	}

	// signPage on a page cut inside its fixed header and inside its segment table.
	// The slices are capped at their length: behind the second, spare capacity
	// would let a missing guard read the segment table past the cut instead of
	// failing.
	if stream[last+26] < 2 {
		t.Fatalf("the last page has %d lacing values, want at least 2", stream[last+26])
	}
	for name, n := range map[string]int{
		"fixed header cut short":  pageHeaderFixedLen - 1,
		"segment table cut short": pageHeaderFixedLen + 1,
	} {
		t.Run(name, func(t *testing.T) {
			cut := bytes.Clone(stream[last : last+n])
			if got := signPage(cut[:n:n]); got != 0 {
				t.Fatalf("signPage = %d on %d bytes of a page, want 0", got, n)
			}
			if !bytes.Equal(cut, stream[last:last+n]) {
				t.Fatal("signPage wrote to a page it did not sign")
			}
		})
	}
}
