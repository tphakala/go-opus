package oggopus

import (
	"bytes"
	"io"
	"math"
	"slices"
	"testing"
)

// hostilePage is one audio page of a hostileStream: how many packets complete on
// it and the granule position it claims.
type hostilePage struct {
	packets int
	granule int64
}

// hostileStream writes mono headers with the given pre-skip and the pages in order,
// taking packets from pkts. The last page carries the end-of-stream flag when eos
// is set.
func hostileStream(tb testing.TB, pkts [][]byte, pages []hostilePage, preSkip uint16, eos bool) []byte {
	tb.Helper()
	if eos {
		return hostileChain(tb, pkts, pages, preSkip, len(pages)-1)
	}
	return hostileChain(tb, pkts, pages, preSkip)
}

// hostileChain is hostileStream with the end-of-stream flag on the pages whose
// indexes are in eosAt, so a stream can carry the flag before its last page.
func hostileChain(tb testing.TB, pkts [][]byte, pages []hostilePage, preSkip uint16, eosAt ...int) []byte {
	tb.Helper()
	var buf bytes.Buffer
	sw := newStreamWriter(&buf, 0x1234)
	if err := sw.writeHeaders(testHead(1, preSkip), opusTags{vendor: "go-opus"}); err != nil {
		tb.Fatal(err)
	}
	next := 0
	for i, pg := range pages {
		for range pg.packets {
			if err := sw.writeAudioPacket(pkts[next], pg.granule); err != nil {
				tb.Fatal(err)
			}
			next++
		}
		if err := sw.commit(slices.Contains(eosAt, i)); err != nil {
			tb.Fatal(err)
		}
	}
	return buf.Bytes()
}

// earlyEndChain is a same-serial chain of 960-sample packets with a pre-skip of
// 312, to be written with the end-of-stream flag on pages 0 and 2: sequential
// decoding stops at the first page's end trim, 2816-312 = 2504 samples, while the
// later pages claim granule positions near the largest int64.
var earlyEndChain = []hostilePage{{3, 2816}, {3, math.MaxInt64 - 100000}, {115, math.MaxInt64}}

// nearLimitLanding is the granule position of the page a seek lands on in every
// nearLimitLayouts row.
const nearLimitLanding = math.MaxInt64 - 100000

// nearLimitLayouts are streams of 960-sample packets with a pre-skip of 312 whose
// second page sits within 100000 samples of the largest int64 and is followed by
// more audio than that, with and without an end-of-stream page.
// TestSeekNearGranuleLimitDoesNotOverflow pins them and FuzzDecoderSeek seeds them.
var nearLimitLayouts = []struct {
	name   string
	pages  []hostilePage
	eos    bool
	length int64
	after  int // packets after the landing page
	// trimmed reports that the stream ends with an end-of-stream page, so the end
	// trim stops the output at Length.
	trimmed bool
}{
	{
		name:    "end-of-stream page",
		pages:   []hostilePage{{3, 3 * 960}, {3, nearLimitLanding}, {115, math.MaxInt64}},
		eos:     true,
		length:  math.MaxInt64 - 312,
		after:   115,
		trimmed: true,
	},
	{
		// Without an end-of-stream page nothing trims the output, and the length is
		// the granule of the page before the last one plus the one packet after it.
		name:   "no end-of-stream page",
		pages:  []hostilePage{{3, 3 * 960}, {3, nearLimitLanding}, {250, math.MaxInt64 - 1000}, {1, math.MaxInt64 - 40}},
		length: math.MaxInt64 - 1000 + 960 - 312,
		after:  251,
	},
}

// TestSeekNearGranuleLimitDoesNotOverflow pins that the count of delivered samples
// cannot wrap. A seek that lands on a page starts the count at that page's granule
// position, which the stream chooses, and every packet decoded after the landing
// adds its real duration. Both streams put the second page within 100000 samples of
// the largest int64 and follow it with more audio than that, so the count would pass
// the limit. Before the fix the count wrapped negative and the next packet indexed
// its samples with a negative offset.
func TestSeekNearGranuleLimitDoesNotOverflow(t *testing.T) {
	const (
		pkt     = 960 // samples of one 20 ms packet
		preSkip = 312
	)
	_, base := readContainer(t, bytes.NewReader(seekFixture(t, 1, 20, 3*48000, 64000)))

	for _, row := range nearLimitLayouts {
		t.Run(row.name, func(t *testing.T) {
			need := 0
			for _, pg := range row.pages {
				need += pg.packets
			}
			pkts := make([][]byte, need)
			for i := range pkts {
				pkts[i] = base[i%len(base)]
			}
			d := seekDecoder(t, hostileStream(t, pkts, row.pages, preSkip, row.eos))

			length, err := d.Length()
			if err != nil || length != row.length {
				t.Fatalf("Length = %d, %v; want %d", length, err, row.length)
			}
			target := length - 1
			got, err := d.SeekToSample(target)
			if err != nil || got != target {
				t.Fatalf("SeekToSample(%d) = %d, %v; want the target", target, got, err)
			}
			pcm, err := io.ReadAll(d)
			if err != nil {
				t.Fatalf("read after the seek: %v", err)
			}
			// The first sample after the landing page has index
			// nearLimitLanding-preSkip, so the seek discards the samples from there up
			// to the target.
			want := int64(row.after*pkt) - (target - (nearLimitLanding - preSkip))
			if row.trimmed {
				want = length - target
			}
			if samples := int64(len(pcm) / 2); samples != want {
				t.Errorf("read %d samples after the seek, want %d", samples, want)
			}
		})
	}
}
