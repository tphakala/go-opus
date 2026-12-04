package oggopus

import (
	"bytes"
	"encoding/binary"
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
		i := bytes.Index(out[off:], []byte(capturePattern))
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
	if len(b) < pageHeaderFixedLen || string(b[:4]) != capturePattern || b[4] != pageVersion || b[26] == 0 {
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

// TestResignPagesKeepsMutatedPagesValid pins what the fuzz targets rely on: a
// byte changed inside a page fails the page check, and after resignPages every
// page parses again with the change in place. Bytes that hold no whole page are
// returned as they were.
func TestResignPagesKeepsMutatedPagesValid(t *testing.T) {
	pkts := [][]byte{filled(300), filled(17), filled(600)}
	stream := limitStream(t, testHead(1, 312).marshal(), opusTags{vendor: "v"}.marshal(), pkts, 2, true)
	if signed := resignPages(stream); !bytes.Equal(signed, stream) {
		t.Fatal("resignPages changed a valid stream")
	}

	// Offsets of the pages, to mutate one field in each kind of position.
	var offs []int
	for off := 0; off < len(stream); {
		_, n, err := parsePage(stream[off:])
		if err != nil {
			t.Fatalf("parsePage at %d: %v", off, err)
		}
		offs = append(offs, off)
		off += n
	}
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
			pages := 0
			for off := 0; off < len(mutated); pages++ {
				_, n, err := parsePage(mutated[off:])
				if err != nil {
					break
				}
				off += n
			}
			if pages == len(offs) {
				t.Fatal("the mutated stream still parses: the mutation does not reach the page check")
			}

			signed := resignPages(mutated)
			if len(signed) != len(mutated) || signed[at] != mutated[at] {
				t.Fatal("resignPages lost the mutation")
			}
			off := 0
			for i := range offs {
				_, n, err := parsePage(signed[off:])
				if err != nil {
					t.Fatalf("page %d after resignPages: %v", i, err)
				}
				off += n
			}
			if off != len(signed) {
				t.Fatalf("parsed %d of %d bytes", off, len(signed))
			}
		})
	}

	// A page cut short, a zero segment count and plain bytes hold no whole page.
	for name, data := range map[string][]byte{
		"truncated": stream[:len(stream)-1],
		"no pages":  []byte("OggS garbage that is not a page at all"),
		"empty":     {},
	} {
		t.Run(name, func(t *testing.T) {
			signed := resignPages(data)
			// Only the cut page may differ: everything before it is already valid.
			if !bytes.Equal(signed, data) {
				t.Fatalf("resignPages changed %q input", name)
			}
		})
	}
}
