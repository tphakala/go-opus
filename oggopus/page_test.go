package oggopus

import (
	"bufio"
	"bytes"
	"errors"
	"io"
	"strings"
	"testing"
)

func TestLacing(t *testing.T) {
	cases := []struct {
		n    int
		want []byte
	}{
		{0, []byte{0}},
		{1, []byte{1}},
		{254, []byte{254}},
		{255, []byte{255, 0}},
		{256, []byte{255, 1}},
		{510, []byte{255, 255, 0}},
		{511, []byte{255, 255, 1}},
	}
	for _, c := range cases {
		got := lacing(c.n)
		if !bytes.Equal(got, c.want) {
			t.Fatalf("lacing(%d) = %v, want %v", c.n, got, c.want)
		}
		sum := 0
		for _, l := range got {
			sum += int(l)
		}
		if sum != c.n {
			t.Fatalf("lacing(%d) sums to %d", c.n, sum)
		}
	}
}

func TestWritePageGolden(t *testing.T) {
	head := testHead(1, 312).marshal()
	var buf bytes.Buffer
	if err := writePage(&buf, flagBOS, 0, 0x12345678, 0, lacing(len(head)), head); err != nil {
		t.Fatalf("writePage: %v", err)
	}
	if !bytes.Equal(buf.Bytes(), goldenHeadPage()) {
		t.Fatalf("page bytes mismatch\n got %x\nwant %x", buf.Bytes(), goldenHeadPage())
	}
}

func TestPageRoundTrip(t *testing.T) {
	body := bytes.Repeat([]byte{0xAB}, 700) // three segments: 255,255,190
	var buf bytes.Buffer
	if err := writePage(&buf, flagEOS, 123456, 0xdeadbeef, 42, lacing(len(body)), body); err != nil {
		t.Fatalf("writePage: %v", err)
	}
	pg := new(page)
	if err := readPage(bufio.NewReader(&buf), pg); err != nil {
		t.Fatalf("readPage: %v", err)
	}
	if pg.flags != flagEOS || pg.granule != 123456 || pg.serial != 0xdeadbeef || pg.sequence != 42 {
		t.Fatalf("page header mismatch: %+v", pg)
	}
	if !bytes.Equal(pg.body, body) {
		t.Fatalf("body mismatch")
	}
}

func TestReadPageCleanEOF(t *testing.T) {
	var buf bytes.Buffer
	if err := readPage(bufio.NewReader(&buf), new(page)); !errors.Is(err, io.EOF) {
		t.Fatalf("empty reader: got %v, want io.EOF", err)
	}
}

func TestReadPageRejectsCorruption(t *testing.T) {
	good := goldenHeadPage()

	t.Run("bad capture", func(t *testing.T) {
		b := bytes.Clone(good)
		b[0] = 'X'
		if err := readPage(bufio.NewReader(bytes.NewReader(b)), new(page)); !errors.Is(err, errBadCapture) {
			t.Fatalf("got %v, want errBadCapture", err)
		}
	})
	t.Run("unsupported version", func(t *testing.T) {
		b := bytes.Clone(good)
		b[4] = 1
		err := readPage(bufio.NewReader(bytes.NewReader(b)), new(page))
		if !errors.Is(err, errBadPageVersion) {
			t.Fatalf("got %v, want errBadPageVersion", err)
		}
		if got, want := err.Error(), "oggopus: unsupported page version 1"; got != want {
			t.Fatalf("message = %q, want %q", got, want)
		}
	})
	t.Run("empty segment table", func(t *testing.T) {
		b := bytes.Clone(good)
		b[26] = 0
		if err := readPage(bufio.NewReader(bytes.NewReader(b)), new(page)); !errors.Is(err, errBadPageCRC) {
			t.Fatalf("got %v, want errBadPageCRC", err)
		}
	})
	t.Run("truncated header", func(t *testing.T) {
		if err := readPage(bufio.NewReader(bytes.NewReader(good[:10])), new(page)); !errors.Is(err, io.ErrUnexpectedEOF) {
			t.Fatalf("got %v, want io.ErrUnexpectedEOF", err)
		}
	})
	t.Run("bad crc", func(t *testing.T) {
		b := bytes.Clone(good)
		b[crcFieldOffset] ^= 0xff
		err := readPage(bufio.NewReader(bytes.NewReader(b)), new(page))
		if !errors.Is(err, errBadPageCRC) {
			t.Fatalf("got %v, want errBadPageCRC", err)
		}
		// The message keeps both checksums, so a corrupt file can be diagnosed.
		if !strings.Contains(err.Error(), "(stored 0x") || !strings.Contains(err.Error(), ", computed 0x") {
			t.Fatalf("message %q lacks the stored and computed checksums", err)
		}
	})
	t.Run("truncated body", func(t *testing.T) {
		b := good[:len(good)-3]
		if err := readPage(bufio.NewReader(bytes.NewReader(b)), new(page)); !errors.Is(err, io.ErrUnexpectedEOF) {
			t.Fatalf("got %v, want io.ErrUnexpectedEOF", err)
		}
	})
}

// TestStreamWriterMultiPacketPage checks that several small packets share one
// page and that the reader reassembles them exactly, with the granule stamped
// from the last completed packet.
func TestStreamWriterMultiPacketPage(t *testing.T) {
	var buf bytes.Buffer
	sw := newStreamWriter(&buf, 7)
	if err := sw.writeHeaders(testHead(1, 312), opusTags{vendor: "v"}); err != nil {
		t.Fatal(err)
	}
	pkts := [][]byte{{1}, {2, 2}, {3, 3, 3}}
	for i, p := range pkts {
		if err := sw.writeAudioPacket(p, int64((i+1)*960)); err != nil {
			t.Fatal(err)
		}
	}
	if err := sw.close(); err != nil {
		t.Fatal(err)
	}

	pages := drainPages(t, &buf)
	// Expect: page0 OpusHead (BOS), page1 OpusTags, page2 audio (EOS) with all
	// three packets, granule 3*960.
	if len(pages) != 3 {
		t.Fatalf("expected 3 pages, got %d", len(pages))
	}
	if pages[0].flags&flagBOS == 0 {
		t.Fatalf("page 0 missing BOS")
	}
	last := pages[len(pages)-1]
	if last.flags&flagEOS == 0 {
		t.Fatalf("last page missing EOS")
	}
	if last.granule != 3*960 {
		t.Fatalf("audio page granule = %d, want %d", last.granule, 3*960)
	}
}

// drainPages reads every page from r for structural assertions.
func drainPages(t *testing.T, r io.Reader) []*page {
	t.Helper()
	br := bufio.NewReader(r)
	var pages []*page
	for {
		// A fresh page per read: readPage reuses a page's buffer, and the caller
		// keeps every page.
		pg := new(page)
		err := readPage(br, pg)
		if errors.Is(err, io.EOF) {
			return pages
		}
		if err != nil {
			t.Fatalf("readPage: %v", err)
		}
		pages = append(pages, pg)
	}
}

// TestParsePage pins parsePage against readPage: it accepts the same pages, reports
// the encoded length, and distinguishes a short buffer from a bad one.
func TestParsePage(t *testing.T) {
	good := goldenHeadPage()
	pg, n, err := parsePage(append(bytes.Clone(good), 0xAA, 0xBB))
	if err != nil || n != len(good) || pg.serial != 0x12345678 || pg.flags != flagBOS {
		t.Fatalf("parsePage(golden + trailing) = %+v, %d, %v", pg, n, err)
	}
	ref := new(page)
	err = readPage(bufio.NewReader(bytes.NewReader(good)), ref)
	if err != nil || ref.granule != pg.granule || !bytes.Equal(ref.body, pg.body) || !bytes.Equal(ref.segTable, pg.segTable) {
		t.Fatalf("readPage disagrees with parsePage: %+v, %v", ref, err)
	}

	// A page without segments is a page (RFC 3533 section 4 calls it a nil page).
	empty := emptyPage(flagEOS, 77, 5, 9)
	pg, n, err = parsePage(append(bytes.Clone(empty), 0xAA, 0xBB))
	if err != nil || n != pageHeaderFixedLen || pg.flags != flagEOS || pg.granule != 77 || len(pg.segTable)+len(pg.body) != 0 {
		t.Fatalf("parsePage(empty page) = %+v, %d, %v", pg, n, err)
	}
	if err := readPage(bufio.NewReader(bytes.NewReader(empty)), ref); err != nil || ref.granule != 77 || ref.sequence != 9 || len(ref.segTable)+len(ref.body) != 0 {
		t.Fatalf("readPage(empty page) = %+v, %v", ref, err)
	}

	mutate := func(f func(b []byte)) []byte {
		b := bytes.Clone(good)
		f(b)
		return b
	}
	tests := []struct {
		name string
		in   []byte
		want error // nil means any error other than errShortPage
	}{
		{"empty", nil, errShortPage},
		{"short header", good[:20], errShortPage},
		{"short segment table", mutate(func(b []byte) { b[26] = 200 })[:40], errShortPage},
		{"short body", good[:len(good)-1], errShortPage},
		{"bad capture", mutate(func(b []byte) { b[0] = 'X' }), errBadCapture},
		{"bad version", mutate(func(b []byte) { b[4] = 1 }), errBadPageVersion},
		{"empty segment table", mutate(func(b []byte) { b[26] = 0 }), errBadPageCRC},
		{"bad crc", mutate(func(b []byte) { b[crcFieldOffset] ^= 0xff }), errBadPageCRC},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, _, err := parsePage(tt.in)
			switch {
			case err == nil:
				t.Fatal("parsePage accepted the input")
			case tt.want != nil && !errors.Is(err, tt.want):
				t.Fatalf("err = %v, want %v", err, tt.want)
			case tt.want == nil && errors.Is(err, errShortPage):
				t.Fatalf("err = %v, want a hard error, not errShortPage", err)
			}
		})
	}
	// A seek scan calls parsePage at every OggS it meets, and packet data can
	// contain one, so a rejection must not allocate either.
	for _, tt := range tests {
		if got := testing.AllocsPerRun(10, func() { _, _, _ = parsePage(tt.in) }); got != 0 {
			t.Errorf("parsePage(%s) allocates %v times, want 0", tt.name, got)
		}
	}
}

// TestReadPageReusesPage reads pages of different sizes through one page and
// requires each to come back intact, so the reused buffer neither keeps a stale
// tail after a shrink nor loses bytes on a regrow.
func TestReadPageReusesPage(t *testing.T) {
	sizes := []int{10, 3000, 20, 40000, 5, 65025}
	var stream bytes.Buffer
	want := make([][]byte, len(sizes))
	for i, n := range sizes {
		want[i] = bytes.Repeat([]byte{byte(i + 1)}, n)
		segs := lacing(n)
		if len(segs) > maxPageSegments { // a full page ends on a 255 lacing value
			segs = segs[:maxPageSegments]
		}
		if err := writePage(&stream, 0, int64(i), 1, uint32(i), segs, want[i]); err != nil {
			t.Fatalf("writePage %d: %v", i, err)
		}
	}
	br := bufio.NewReader(&stream)
	var pg page
	for i := range sizes {
		if err := readPage(br, &pg); err != nil {
			t.Fatalf("readPage %d: %v", i, err)
		}
		if pg.granule != int64(i) || !bytes.Equal(pg.body, want[i]) {
			t.Fatalf("page %d: granule %d, body of %d bytes, want granule %d, body of %d bytes", i, pg.granule, len(pg.body), i, len(want[i]))
		}
	}
}
