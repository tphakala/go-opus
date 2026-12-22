package oggopus

import (
	"bytes"
	"cmp"
	"errors"
	"fmt"
	"io"
	"math"
	"testing"
)

// seekRead returns the index a seek to n reports and the bytes Read yields from
// there to the end of the stream.
func seekRead(t *testing.T, stream []byte, n int64, exact bool) (index int64, rest []byte) {
	t.Helper()
	d := seekDecoder(t, stream)
	if _, err := d.Length(); err != nil {
		t.Fatalf("Length: %v", err)
	}
	seek := d.SeekToSample
	if exact {
		seek = d.SeekToSampleExact
	}
	got, err := seek(n)
	if err != nil {
		t.Fatalf("seek(%d, exact %v): %v", n, exact, err)
	}
	return got, readAll(t, d)
}

// TestInitialGranuleOffsetMatchesZeroOffset pins RFC 7845 section 4.5: a stream
// whose first granule position is larger than the samples completing on the first
// audio page behaves as the same packets at granule 0, for Read, Length and both
// seeks. The base is end-trimmed, so the sequential end trim must subtract the
// initial granule. The layouts have several pages, so at offset zero the first
// page's granule equals the samples completing on it, which is what makes the two
// streams comparable (a single end-trimmed page would read as initial granule 0
// instead; TestInitialGranuleSingleEOSPage covers that).
func TestInitialGranuleOffsetMatchesZeroOffset(t *testing.T) {
	base := seekFixture(t, 1, 20, 3*48000, 64000)
	layouts := []repageOpts{
		{maxSegs: 3},
		{maxSegs: 50},
		{maxSegs: 3, noEOS: true},
		{maxSegs: 3, eosDangling: true},
		{maxSegs: 3, trimFinal: 2000},
	}
	offsets := []int64{1000, 1 << 40, math.MaxInt64 - 1<<20}
	for _, lo := range layouts {
		for _, off := range offsets {
			name := fmt.Sprintf("segs%d_eos%v_dangle%v_trim%d_off%d", lo.maxSegs, !lo.noEOS, lo.eosDangling, lo.trimFinal, off)
			t.Run(name, func(t *testing.T) {
				plainOpts, offOpts := lo, lo
				offOpts.offset = off
				plain := repage(t, base, &plainOpts)
				shifted := repage(t, base, &offOpts)

				want := streamingDecode(t, plain)
				if got := streamingDecode(t, shifted); !bytes.Equal(got, want) {
					t.Fatalf("Read of the offset stream yields %d bytes, the zero-offset stream %d", len(got), len(want))
				}

				dp, ds := seekDecoder(t, plain), seekDecoder(t, shifted)
				length, err := dp.Length()
				if err != nil {
					t.Fatalf("zero-offset Length: %v", err)
				}
				if got, err := ds.Length(); err != nil || got != length {
					t.Fatalf("offset Length = %d, %v; want %d", got, err, length)
				}

				landed := false
				for _, n := range []int64{0, 30000, 100000, length - 100, length + 5} {
					if n >= seekPreRoll {
						lp, hp, err := dp.chooseLanding(n - seekPreRoll)
						if err != nil {
							t.Fatal(err)
						}
						ls, hs, err := ds.chooseLanding(n - seekPreRoll)
						if err != nil {
							t.Fatal(err)
						}
						if hp != hs || lp.off != ls.off {
							t.Fatalf("landing for %d: offset stream has %v at %d, zero-offset stream %v at %d", n, hs, ls.off, hp, lp.off)
						}
						landed = landed || hs
					}
					for _, exact := range []bool{false, true} {
						gp, bp := seekRead(t, plain, n, exact)
						gs, bs := seekRead(t, shifted, n, exact)
						if gp != gs || !bytes.Equal(bp, bs) {
							t.Fatalf("seek(%d, exact %v): offset stream returns %d and %d bytes, zero-offset stream %d and %d bytes", n, exact, gs, len(bs), gp, len(bp))
						}
					}
				}
				if !landed {
					t.Fatal("no target had a landing page: the row would not exercise the landing arithmetic")
				}

				// A landing seek must not take the landing page for the first audio
				// page: the exact seek after it restarts and trims with the same
				// initial granule as sequential decoding.
				d := seekDecoder(t, shifted)
				if _, err := d.Length(); err != nil {
					t.Fatal(err)
				}
				if _, err := d.SeekToSample(100000); err != nil {
					t.Fatal(err)
				}
				if _, err := d.SeekToSampleExact(50000); err != nil {
					t.Fatal(err)
				}
				if got := readAll(t, d); !bytes.Equal(got, want[2*50000:]) {
					t.Fatalf("read after landing seek then exact seek: %d bytes, want %d", len(got), len(want)-2*50000)
				}
			})
		}
	}
}

// TestInitialGranuleInvalidFirstPage keeps the first-page-below-its-samples case
// (no end-of-stream flag, invalid by RFC 7845 section 4.5) as it was: Length fails
// with a plain error, and sequential decoding is not affected by the failed call.
func TestInitialGranuleInvalidFirstPage(t *testing.T) {
	base := seekFixture(t, 1, 20, 48000, 64000)
	bad := repage(t, base, &repageOpts{maxSegs: 3, offset: -5})
	d := seekDecoder(t, bad)
	_, err := d.Length()
	if err == nil || errors.Is(err, ErrSeekUnsupported) {
		t.Fatalf("Length err = %v, want a non-nil error other than ErrSeekUnsupported", err)
	}
	if !bytes.Equal(readAll(t, d), streamingDecode(t, bad)) {
		t.Fatal("a failed Length changed the sequential output")
	}
}

// TestInitialGranuleSingleEOSPage covers the end-of-stream branch of RFC 7845
// section 4.5. One audio page of 6 packets carries the end-of-stream flag. When its
// granule is below the samples it completes, the initial granule is 0 and the
// stream is end-trimmed; when it is above them, the initial granule is the
// difference and nothing is trimmed.
func TestInitialGranuleSingleEOSPage(t *testing.T) {
	base := seekFixture(t, 1, 20, 4800, 64000)
	for _, tc := range []struct {
		offset int64
		want   int64
	}{
		{0, 4800},
		{500, 5300},
		{1000, 5448},
	} {
		t.Run(fmt.Sprintf("offset%d", tc.offset), func(t *testing.T) {
			stream := repage(t, base, &repageOpts{maxSegs: 255, offset: tc.offset})
			d := seekDecoder(t, stream)
			length, err := d.Length()
			if err != nil {
				t.Fatalf("Length: %v", err)
			}
			if seq := int64(len(streamingDecode(t, stream)) / 2); length != seq || length != tc.want {
				t.Fatalf("Length = %d, sequential count %d, want %d", length, seq, tc.want)
			}
		})
	}
}

// TestInitialGranuleHostile feeds attacker-chosen granule positions to the initial
// granule arithmetic. Every row must return without a panic, report a length that
// is never negative, and leave sequential decoding alone.
func TestInitialGranuleHostile(t *testing.T) {
	_, pkts := readContainer(t, bytes.NewReader(seekFixture(t, 1, 20, 3*48000, 64000)))
	const pkt = 960 // samples of one 20 ms packet
	allDecoded := func(n int) int64 { return int64(n*pkt - 312) }

	rows := []struct {
		name    string
		pages   []hostilePage
		preSkip uint16 // 0 means 312
		eos     bool
		wantErr bool  // Length and the seeks return an error wrapping ErrSeekUnsupported
		invalid bool  // Length and the seeks return an error that is not ErrSeekUnsupported (RFC 7845 section 4.5 forbids the stream)
		length  int64 // the Length when it succeeds
		decoded int64 // samples per channel Read yields
		lands   bool  // a seek to the last sample lands on a page
	}{
		{
			// The first page puts the initial granule 2^40 above the final granule,
			// which is invalid. Read decodes everything and trims nothing.
			name:    "initial granule above the final granule",
			pages:   []hostilePage{{3, 3*pkt + 1<<40}, {3, 6*pkt + 1<<40}, {3, 5000}},
			eos:     true,
			wantErr: true,
			decoded: allDecoded(9),
		},
		{
			name:    "final granule within the pre-skip of the initial granule",
			pages:   []hostilePage{{3, 3*pkt + 1<<40}, {3, 1<<40 + 100}},
			eos:     true,
			wantErr: true,
			decoded: allDecoded(6),
		},
		{
			name:    "single end page at the largest granule",
			pages:   []hostilePage{{5, math.MaxInt64}},
			eos:     true,
			length:  allDecoded(5),
			decoded: allDecoded(5),
		},
		{
			// The first page puts the initial granule at the top of the range, so the
			// final granule trims the stream to the samples between the two.
			name:    "initial granule near the largest granule, trimmed",
			pages:   []hostilePage{{3, math.MaxInt64 - 40}, {3, math.MaxInt64}},
			eos:     true,
			length:  40 + 3*pkt - 312,
			decoded: 40 + 3*pkt - 312,
		},
		{
			name:    "initial granule near the largest granule, no end page",
			pages:   []hostilePage{{3, math.MaxInt64}, {3, math.MaxInt64}},
			length:  allDecoded(6),
			decoded: allDecoded(6),
		},
		{
			// The last earlier granule is 10 below the top of the range and 3 packets
			// complete after it.
			name:    "granule near the largest value before the final page, no end page",
			pages:   []hostilePage{{3, 3 * pkt}, {3, math.MaxInt64 - 10}, {3, 5}},
			wantErr: true,
			decoded: allDecoded(9),
		},
		{
			// Without an end page the length starts from the last earlier granule. One
			// below the initial granule cannot be turned into a count: counting only
			// the packets after it would report fewer samples than Read yields.
			name:    "granule below the initial granule before the final page, no end page",
			pages:   []hostilePage{{3, 3*pkt + 1<<40}, {3, 50}, {3, 60}},
			wantErr: true,
			decoded: allDecoded(9),
		},
		{
			// The initial granule is MaxInt64 minus one page and the last earlier
			// granule is 0, so their difference minus a large pre-skip would pass
			// MinInt64 if it were computed.
			name:    "last earlier granule far below the initial granule, large pre-skip",
			pages:   []hostilePage{{3, math.MaxInt64}, {3, 0}, {3, 0}},
			preSkip: 6000,
			wantErr: true,
			decoded: 9*pkt - 6000,
		},
		{
			name:    "smallest granule on the end page",
			pages:   []hostilePage{{5, math.MinInt64}},
			eos:     true,
			wantErr: true,
			decoded: allDecoded(5),
		},
		{
			// Read trims nothing: the reader takes the negative position as the
			// final one and the end trim needs one of zero or more.
			name:    "negative granule on the end page after a granule-bearing page",
			pages:   []hostilePage{{3, 3 * pkt}, {2, -5}},
			eos:     true,
			wantErr: true,
			decoded: allDecoded(5),
		},
		{
			name:    "negative granule on a page before an end page without one",
			pages:   []hostilePage{{3, 3 * pkt}, {2, -5}, {2, granuleNone}},
			eos:     true,
			wantErr: true,
			decoded: allDecoded(7),
		},
		{
			// -1 means no position, so nothing is trimmed.
			name:    "no granule on the end page after a granule-bearing page",
			pages:   []hostilePage{{3, 3 * pkt}, {2, granuleNone}},
			eos:     true,
			length:  allDecoded(5),
			decoded: allDecoded(5),
		},
		{
			name:    "no granule on the end page and the page before it, initial offset",
			pages:   []hostilePage{{3, 3*pkt + 1<<40}, {2, granuleNone}, {2, granuleNone}},
			eos:     true,
			length:  allDecoded(7),
			decoded: allDecoded(7),
		},
		{
			// The count starts at the first page: the second page's position does not
			// describe its packets.
			name:    "no granule on the end page after a short granule",
			pages:   []hostilePage{{3, 3 * pkt}, {3, 5000}, {2, granuleNone}},
			eos:     true,
			length:  allDecoded(8),
			decoded: allDecoded(8),
		},
		{
			// A seek to the last sample lands on the first page.
			name:    "no granule on the end page of a longer stream",
			pages:   []hostilePage{{64, 64 * pkt}, {64, 128 * pkt}, {2, granuleNone}},
			eos:     true,
			length:  allDecoded(130),
			decoded: allDecoded(130),
			lands:   true,
		},
		{
			name:    "smallest granule on the first of two pages",
			pages:   []hostilePage{{3, math.MinInt64}, {3, 6 * pkt}},
			eos:     true,
			invalid: true,
			decoded: allDecoded(6),
		},
	}
	for _, row := range rows {
		t.Run(row.name, func(t *testing.T) {
			preSkip := cmp.Or(row.preSkip, 312)
			stream := hostileStream(t, pkts, row.pages, preSkip, row.eos)
			if got := int64(len(streamingDecode(t, stream)) / 2); got != row.decoded {
				t.Fatalf("Read yields %d samples, want %d", got, row.decoded)
			}
			d := seekDecoder(t, stream)
			// Twice: a deterministic rejection is cached and reported again.
			for range 2 {
				length, err := d.Length()
				switch {
				case row.wantErr:
					if !errors.Is(err, ErrSeekUnsupported) {
						t.Fatalf("Length = %d, %v; want an error wrapping ErrSeekUnsupported", length, err)
					}
				case row.invalid:
					if err == nil || errors.Is(err, ErrSeekUnsupported) {
						t.Fatalf("Length = %d, %v; want an error other than ErrSeekUnsupported", length, err)
					}
				case err != nil:
					t.Fatalf("Length: %v", err)
				case length != row.length:
					t.Fatalf("Length = %d, want %d", length, row.length)
				}
			}
			if row.wantErr || row.invalid {
				for _, seek := range []func(int64) (int64, error){d.SeekToSample, d.SeekToSampleExact} {
					if _, err := seek(0); err == nil || errors.Is(err, ErrSeekUnsupported) != row.wantErr {
						t.Fatalf("seek err = %v, want ErrSeekUnsupported: %v", err, row.wantErr)
					}
				}
			}
			if row.lands {
				requireLanding(t, seekDecoder(t, stream), row.decoded-1)
			}
			if !row.wantErr && !row.invalid {
				for _, target := range []int64{0, row.decoded - 1} {
					for _, exact := range []bool{false, true} {
						got, rest := seekRead(t, stream, target, exact)
						if n := int64(len(rest) / 2); got != target || got+n != row.decoded {
							t.Fatalf("seek(%d, exact %v) = %d, then %d samples; want %d in all", target, exact, got, n, row.decoded)
						}
					}
				}
			}
			for _, target := range []int64{1 << 40, 1, 0} {
				if _, err := d.SeekToSample(target); err != nil && !row.wantErr && !row.invalid {
					t.Fatalf("SeekToSample(%d): %v", target, err)
				}
				if _, err := io.Copy(io.Discard, d); err != nil && !row.wantErr && !row.invalid {
					t.Fatalf("read after SeekToSample(%d): %v", target, err)
				}
			}
		})
	}
}

// TestInitialGranuleAudioOnTagsPage pins that the initial granule of a stream whose
// first audio packet shares the OpusTags page (an RFC 7845 section 3 violation) comes
// from that page: Read yields what it yields for the same packets on pages of their
// own, end trim included. Learning it from the next page instead would cut the first
// packet's samples from the tail, and leaving it at 0 would lose the end trim of a
// stream that starts at a nonzero granule position.
func TestInitialGranuleAudioOnTagsPage(t *testing.T) {
	base := seekFixture(t, 1, 20, 48000, 64000)
	for _, offset := range []int64{0, 1000} {
		want := streamingDecode(t, repage(t, base, &repageOpts{maxSegs: 3, offset: offset}))
		got := streamingDecode(t, repage(t, base, &repageOpts{maxSegs: 3, offset: offset, audioOnTags: true}))
		if !bytes.Equal(got, want) {
			t.Errorf("offset %d, audio on the OpusTags page: Read yields %d bytes, the same packets on their own pages %d", offset, len(got), len(want))
		}
	}
}

// TestInitialGranuleStreamCutMidPacket pins the usual shape of a stream cut out of a
// longer one: it starts on a page that continues a packet, so its first page begins
// with a fragment the reader drops, and every granule position is far above the
// samples the stream holds. The initial granule is then the position just after the
// dropped packet, and the length is what is left after it: every packet of the
// fixture is 960 samples, so the expectation comes from the packet count, not from
// the code under test. ffmpeg 9.0.2 and opusdec from opus-tools 0.2 decode a stream
// cut this way to the same count.
func TestInitialGranuleStreamCutMidPacket(t *testing.T) {
	const (
		pkt     = 960
		preSkip = 312
	)
	base := seekFixture(t, 2, 20, 2*48000, 256000)
	stream := repage(t, base, &repageOpts{maxSegs: 2})
	whole, _ := readContainer(t, bytes.NewReader(stream))
	cropped, completedBefore := croppedAt(t, stream, func(pg *page, before int) bool {
		return before >= 20 && pg.flags&flagContinued != 0 && pg.segTable[0] < maxSegmentLen
	})
	// The dropped packet is number completedBefore, counting from 0, so the stream
	// starts at the granule position just after it.
	want := whole.finalGranule - int64(completedBefore+1)*pkt - preSkip

	if got := int64(len(streamingDecode(t, cropped)) / 4); got != want {
		t.Errorf("Read yields %d samples per channel, want %d", got, want)
	}
	d := seekDecoder(t, cropped)
	length, err := d.Length()
	if err != nil || length != want {
		t.Fatalf("Length = %d, %v; want %d", length, err, want)
	}
	// A seek past the pre-roll lands on a page and reads to the end of the stream.
	target := want - 5000
	requireLanding(t, d, target)
	if got, err := d.SeekToSample(target); err != nil || got != target {
		t.Fatalf("SeekToSample(%d) = %d, %v", target, got, err)
	}
	if rest := int64(len(readAll(t, d)) / 4); rest != want-target {
		t.Errorf("read %d samples per channel after the seek, want %d", rest, want-target)
	}
}
