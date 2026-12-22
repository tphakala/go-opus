package oggopus

import (
	"bytes"
	"errors"
	"io"
	"math"
	"slices"
	"testing"

	"github.com/tphakala/go-opus/opus"
)

// toneBase encodes n samples per channel of a sine whose frequency is hz on
// channel 0 and 1.5*hz on channel 1. Steady tones are where the codec state
// rebuilt by an approximate seek is slowest to match a sequential decode, so
// SeekToSample output differs from it on these fixtures.
func toneBase(t *testing.T, ch, frameMS, bitrate, n int, hz float64) []byte {
	t.Helper()
	pcm := make([]int16, n*ch)
	for i := range n {
		for c := range ch {
			pcm[i*ch+c] = int16(16384 * math.Sin(2*math.Pi*hz*(1+0.5*float64(c))*float64(i)/48000))
		}
	}
	return encodeOgg(t, Config{SampleRate: 48000, Channels: ch, Bitrate: bitrate, FrameDurationMS: frameMS}, pcm)
}

// toneStream is toneBase repaged onto pages of at most 3 lacing values, so the
// seek has fine-grained landings.
func toneStream(t *testing.T, ch, frameMS, bitrate, n int, hz float64) []byte {
	t.Helper()
	return repage(t, toneBase(t, ch, frameMS, bitrate, n, hz), &repageOpts{maxSegs: 3})
}

// TestSeekToSampleExactMatchesSequential pins that SeekToSampleExact yields the
// bytes of a sequential decode from the target, after any history of reads, exact
// and approximate seeks: targets inside the pre-skip and first packet, backward and
// forward moves, partially read samples, the end of the stream, and a forward move
// after SeekToSample (which must restart, not continue from its approximate state).
//
// The discriminating targets are ones where SeekToSample from a fresh decoder
// differs from sequential decoding on these fixtures. The control below fails if
// that stops being true, so the test cannot pass by comparing two equal things.
func TestSeekToSampleExactMatchesSequential(t *testing.T) {
	fixtures := []struct {
		name                 string
		ch, frameMS, bitrate int
		hz                   float64
		disc                 [3]int64 // ascending; disc[2] above 100000, where the seek after SeekToSample goes
	}{
		{"stereo20ms", 2, 20, 128000, 1100, [3]int64{70449, 90469, 130509}},
		{"mono60ms", 1, 60, 96000, 1100, [3]int64{73879, 95203, 123635}},
	}
	for _, fx := range fixtures {
		t.Run(fx.name, func(t *testing.T) {
			stream := toneStream(t, fx.ch, fx.frameMS, fx.bitrate, 4*48000, fx.hz)
			want := streamingDecode(t, stream)
			bps := int64(2 * fx.ch)
			length := int64(len(want)) / bps

			// Control: approximate seeking is inexact at every discriminating target.
			for _, target := range fx.disc {
				d := seekDecoder(t, stream)
				if _, err := d.SeekToSample(target); err != nil {
					t.Fatal(err)
				}
				if bytes.Equal(readAll(t, d), want[target*bps:]) {
					t.Fatalf("SeekToSample(%d) equals sequential decoding: fixture no longer distinguishes exact from approximate seeking; re-measure targets", target)
				}
			}

			d := seekDecoder(t, stream)
			// exact seeks to target, reads nread bytes (all of the rest when negative)
			// and compares them with the sequential decode.
			exact := func(target int64, nread int) {
				t.Helper()
				at := min(target, length)
				got, err := d.SeekToSampleExact(target)
				if err != nil || got != at {
					t.Fatalf("SeekToSampleExact(%d) = %d, %v; want %d, nil", target, got, err, at)
				}
				tail := want[at*bps:]
				all := nread < 0 || nread >= len(tail)
				if all {
					nread = len(tail)
				}
				if nread == 0 {
					if _, err := d.Read(make([]byte, 8)); !errors.Is(err, io.EOF) {
						t.Fatalf("SeekToSampleExact(%d): Read at the end = %v, want io.EOF", target, err)
					}
					return
				}
				buf := make([]byte, nread)
				if _, err := io.ReadFull(d, buf); err != nil {
					t.Fatalf("SeekToSampleExact(%d): ReadFull(%d): %v", target, nread, err)
				}
				if !bytes.Equal(buf, tail[:nread]) {
					t.Fatalf("SeekToSampleExact(%d): %d bytes differ from sequential decoding, first at byte %d", target, nread, firstDiffByte(buf, tail[:nread]))
				}
				// Having read the whole tail, the output must end where sequential decoding
				// does, which pins the end trim after a restart.
				if all {
					if n, err := d.Read(make([]byte, 8)); n != 0 || !errors.Is(err, io.EOF) {
						t.Fatalf("SeekToSampleExact(%d): Read after the tail = %d, %v; want 0, io.EOF", target, n, err)
					}
				}
			}

			// Inside the pre-skip and the first packet; odd byte counts leave part of a
			// sample behind. Then one sample backward.
			exact(0, 7)
			exact(1, 3)
			exact(311, 1001)
			exact(312, 4)
			exact(960, 5001)
			exact(959, 11)
			// Forward across the approximate seek's landing bound; the same index again
			// after a read that left part of a sample; then the next sample after a
			// whole-sample read (served from the buffered samples).
			exact(70000, 6001)
			exact(70000, 13)
			exact(70001, 12)
			next := int64(70001) + 12/bps
			exact(next, 5)
			exact(next+5/bps+1, 9)
			// Forward steps over discriminating targets without reading the rest.
			exact(fx.disc[0], 20001)
			exact(fx.disc[1], 20001)
			// A forward move after an approximate seek must restart.
			if _, err := d.SeekToSample(100000); err != nil {
				t.Fatal(err)
			}
			exact(fx.disc[2], -1)
			// The end of the stream, past it, and back.
			exact(length-1, -1)
			exact(length, -1)
			exact(length+3, -1)
			exact(5, 21)
		})
	}
}

// TestSeekToSampleExactRestartsOnlyWhenNeeded pins when SeekToSampleExact decodes
// forward and when it restarts from the first audio page. The restart is the only
// path that seeks the source to the first audio page, so the recorded Seek calls
// show which one ran, which a content comparison cannot (both are bit-identical).
func TestSeekToSampleExactRestartsOnlyWhenNeeded(t *testing.T) {
	stream := toneStream(t, 2, 20, 128000, 4*48000, 1100)
	want := streamingDecode(t, stream)
	const bps = 4

	newDec := func(t *testing.T, stream []byte) (*Decoder, *flakySource) {
		t.Helper()
		src := newFlaky(stream)
		d, err := NewDecoder(src)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := d.Length(); err != nil { // build the index before recording
			t.Fatal(err)
		}
		return d, src
	}
	check := func(t *testing.T, d *Decoder, target int64) {
		t.Helper()
		got, err := d.SeekToSampleExact(target)
		if err != nil || got != target {
			t.Fatalf("SeekToSampleExact(%d) = %d, %v", target, got, err)
		}
		buf := make([]byte, 20001)
		if _, err := io.ReadFull(d, buf); err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(buf, want[target*bps:target*bps+int64(len(buf))]) {
			t.Fatalf("SeekToSampleExact(%d): output differs from sequential decoding", target)
		}
	}

	t.Run("forward after a read decodes forward, backward restarts", func(t *testing.T) {
		d, src := newDec(t, stream)
		if _, err := io.ReadFull(d, make([]byte, 10001)); err != nil {
			t.Fatal(err)
		}
		src.startSeek = nil
		check(t, d, 100000)
		if len(src.startSeek) != 0 {
			t.Fatalf("forward seek restarted: source seeks to %v", src.startSeek)
		}
		check(t, d, 50000)
		if !slices.Equal(src.startSeek, []int64{d.idx.audioStart}) {
			t.Fatalf("backward seek: source seeks to %v, want [%d] (the first audio page)", src.startSeek, d.idx.audioStart)
		}
	})
	t.Run("after SeekToSample restarts", func(t *testing.T) {
		d, src := newDec(t, stream)
		if _, err := d.SeekToSample(120000); err != nil {
			t.Fatal(err)
		}
		src.startSeek = nil
		check(t, d, 140000)
		if !slices.Contains(src.startSeek, d.idx.audioStart) {
			t.Fatalf("seek after SeekToSample did not restart: source seeks to %v", src.startSeek)
		}
		// The restart puts the decoder back in sequence: a later target and a sample
		// still buffered (the read from 170000 left part of sample 175000 read) decode
		// forward.
		src.startSeek = nil
		check(t, d, 170000)
		check(t, d, 175001)
		if len(src.startSeek) != 0 {
			t.Fatalf("seek after an exact restart restarted again: source seeks to %v", src.startSeek)
		}
	})
	t.Run("after a seek to the end restarts", func(t *testing.T) {
		d, src := newDec(t, stream)
		length, err := d.Length()
		if err != nil {
			t.Fatal(err)
		}
		if got, err := d.SeekToSampleExact(length + 10); err != nil || got != length {
			t.Fatalf("SeekToSampleExact past the end = %d, %v; want %d, nil", got, err, length)
		}
		src.startSeek = nil
		check(t, d, 1000)
		if !slices.Contains(src.startSeek, d.idx.audioStart) {
			t.Fatalf("seek after a seek to the end did not restart: source seeks to %v", src.startSeek)
		}
	})
	t.Run("after a failed seek restarts", func(t *testing.T) {
		d, src := newDec(t, stream)
		src.failAll = true
		if _, err := d.SeekToSample(150000); !errors.Is(err, errInjected) {
			t.Fatalf("SeekToSample = %v, want the injected failure", err)
		}
		if _, err := d.Read(make([]byte, 4)); !errors.Is(err, errInjected) {
			t.Fatalf("Read after the failed seek = %v, want the latched failure", err)
		}
		src.failAll = false
		src.startSeek = nil
		check(t, d, 100000)
		if !slices.Contains(src.startSeek, d.idx.audioStart) {
			t.Fatalf("seek after a failed seek did not restart: source seeks to %v", src.startSeek)
		}
	})
	t.Run("a failed restart is latched and the next seek recovers", func(t *testing.T) {
		d, src := newDec(t, stream)
		if _, err := io.ReadFull(d, make([]byte, 10001)); err != nil {
			t.Fatal(err)
		}
		src.failAll = true
		if _, err := d.SeekToSampleExact(100); !errors.Is(err, errInjected) {
			t.Fatalf("SeekToSampleExact = %v, want the injected failure", err)
		}
		if _, err := d.Read(make([]byte, 4)); !errors.Is(err, errInjected) {
			t.Fatalf("Read after the failed seek = %v, want the latched failure", err)
		}
		src.failAll = false
		check(t, d, 60000)
	})
	t.Run("after a read error restarts and meets the same error", func(t *testing.T) {
		mono := toneStream(t, 1, 20, 64000, 2*48000, 1000)
		cr, pkts := readContainer(t, bytes.NewReader(mono))
		const badAt = 60
		// A code 3 packet that announces one frame and padding longer than the packet
		// has a duration (it comes from the TOC and the frame count alone) but fails
		// to parse when decoded.
		pkts[badAt] = []byte{pkts[badAt][0] | 3, 0x41, 0xFF}
		var buf bytes.Buffer
		writeContainer(t, &buf, cr.head, cr.tags, pkts, 960, cr.finalGranule-int64(cr.head.preSkip))
		// A page with a bad CRC fails in the container reader instead of the codec.
		offs, _, _ := pageMetaOf(t, mono)
		damaged := bytes.Clone(mono)
		damaged[offs[len(offs)/2+1]-2] ^= 0xff

		for name, tc := range map[string]struct {
			stream  []byte
			wantErr error // nil accepts any error
		}{
			"undecodable packet": {buf.Bytes(), opus.ErrInvalidPacket},
			"damaged page":       {damaged, nil},
		} {
			t.Run(name, func(t *testing.T) {
				_, seqErr := io.ReadAll(seekDecoder(t, tc.stream))
				d := seekDecoder(t, tc.stream)
				_, err := io.ReadAll(d)
				if err == nil || (tc.wantErr != nil && !errors.Is(err, tc.wantErr)) {
					t.Fatalf("Read = %v, want an error (wrapping %v when not nil)", err, tc.wantErr)
				}
				if seqErr == nil || seqErr.Error() != err.Error() {
					t.Fatalf("sequential decode = %v, Read = %v", seqErr, err)
				}
				// Past the failure. Continuing from the state the failed packet left would
				// succeed here; a decoder built fresh fails at the same place.
				_, err = d.SeekToSampleExact(int64(badAt+10) * 960)
				if err == nil || (tc.wantErr != nil && !errors.Is(err, tc.wantErr)) {
					t.Fatalf("SeekToSampleExact past the failure = %v, want an error (wrapping %v when not nil)", err, tc.wantErr)
				}
			})
		}
	})
}

// TestSeekStopsAtEarlierEndOfStream pins that a seek on a same-serial chain whose
// first link ends with an end-of-stream page returns the end of what sequential
// decoding yields, not a position past it. The first page trims the stream to
// 2816-312 = 2504 samples, and the later pages claim more, so Length is larger
// than what Read yields. Before the fix the pre-roll drop ran before the end trim and counted
// samples past the trim as delivered, so the seek returned the target (or a
// position past 2504) and Read then returned io.EOF at once.
func TestSeekStopsAtEarlierEndOfStream(t *testing.T) {
	const end = 2816 - 312 // samples sequential decoding yields
	_, base := readContainer(t, bytes.NewReader(seekFixture(t, 1, 20, 3*48000, 64000)))
	pkts := make([][]byte, 3+3+115)
	for i := range pkts {
		pkts[i] = base[i%len(base)]
	}
	stream := hostileChain(t, pkts, earlyEndChain, 312, 0, 2)
	if got := len(streamingDecode(t, stream)) / 2; got != end {
		t.Fatalf("sequential decoding yields %d samples, want %d", got, end)
	}

	seekToEnd := func(t *testing.T, d *Decoder, target int64, when string) {
		t.Helper()
		if got, err := d.SeekToSampleExact(target); err != nil || got != end {
			t.Fatalf("%s: SeekToSampleExact(%d) = %d, %v; want %d", when, target, got, err, end)
		}
	}
	rows := []struct {
		name   string
		target int64
	}{
		{"at the end trim", end},
		{"inside the trimmed packet", 2540},
		{"near the largest int64", math.MaxInt64 - 313},
	}
	for _, row := range rows {
		t.Run(row.name, func(t *testing.T) {
			d := seekDecoder(t, stream)
			seekToEnd(t, d, row.target, "fresh decoder")
			// Again on the same decoder: a fix that only clamped the returned index
			// would leave the decoder past the end, and this call would return the
			// target from the samples already decoded.
			seekToEnd(t, d, row.target, "repeated")
			if n, err := d.Read(make([]byte, 64)); n != 0 || !errors.Is(err, io.EOF) {
				t.Fatalf("Read after the seek = %d, %v; want io.EOF", n, err)
			}

			// Forward from an earlier exact seek, without a restart.
			d = seekDecoder(t, stream)
			if got, err := d.SeekToSampleExact(1000); err != nil || got != 1000 {
				t.Fatalf("SeekToSampleExact(1000) = %d, %v", got, err)
			}
			seekToEnd(t, d, row.target, "after SeekToSampleExact(1000)")
		})
	}

	// SeekToSample on the same first link. Without a final end-of-stream page
	// Length is counted past the first link, so the seek sets no limit and learns
	// the first link's end trim at that page. With one, the seek presets the
	// limit to Length and lowers it there, also to a total of zero (the first
	// link ends at 312-312 = 0 samples) and also when Read reaches that page after
	// the seek returned (the last row: page 1 ends the first link at
	// 4816-312 = 4504 samples, 3504 of them past the target).
	early := []hostilePage{{3, 2816}, {3, 5000}, {3, 7880}}
	for _, row := range []struct {
		name   string
		pages  []hostilePage
		eosAt  []int
		target int64
		want   int64 // index SeekToSample returns
		after  int64 // samples per channel the following reads yield
	}{
		{"without a final end-of-stream page", early, []int{0}, 2540, end, 0},
		{"inside the trimmed packet, with a final end-of-stream page", early, []int{0, 2}, 2540, end, 0},
		{"past the first link, with a final end-of-stream page", early, []int{0, 2}, 2600, end, 0},
		{"at a first link that trims to nothing, with a final end-of-stream page", []hostilePage{{3, 312}, {3, 5000}, {3, 7880}}, []int{0, 2}, 100, 0, 0},
		{"before the first link's end, with a final end-of-stream page", []hostilePage{{3, 2880}, {3, 4816}, {3, 7880}}, []int{1, 2}, 1000, 1000, 4816 - 312 - 1000},
	} {
		t.Run("SeekToSample "+row.name, func(t *testing.T) {
			d := seekDecoder(t, hostileChain(t, pkts, row.pages, 312, row.eosAt...))
			if got, err := d.SeekToSample(row.target); err != nil || got != row.want {
				t.Fatalf("SeekToSample(%d) = %d, %v; want %d", row.target, got, err, row.want)
			}
			if got := int64(len(readAll(t, d)) / 2); got != row.after {
				t.Fatalf("Read after the seek yields %d samples, want %d", got, row.after)
			}
		})
	}
}

// TestSeekKeepsHeaderEndOfStream pins that a seek that restarts decodes what
// sequential decoding does when the OpusTags page carries the end-of-stream flag.
func TestSeekKeepsHeaderEndOfStream(t *testing.T) {
	stream := repage(t, seekFixture(t, 1, 20, 3*48000, 64000), &repageOpts{maxSegs: 3})
	requireLanding(t, seekDecoder(t, stream), 100000) // without the flag a seek there lands
	offs, _, _ := pageMetaOf(t, stream)
	stream[offs[1]+5] |= byte(flagEOS) // the flags byte of the OpusTags page
	stream = resignPages(stream)
	if got := streamingDecode(t, stream); len(got) != 0 {
		t.Fatalf("Read yields %d bytes, want none", len(got))
	}
	d := seekDecoder(t, stream)
	if n, err := d.Length(); err != nil || n != 0 {
		t.Fatalf("Length = %d, %v; want 0", n, err)
	}
	for _, target := range []int64{0, 100000} {
		for _, exact := range []bool{false, true} {
			if got, rest := seekRead(t, stream, target, exact); got != 0 || len(rest) != 0 {
				t.Fatalf("seek(%d, exact %v) = %d, then %d bytes; want 0 and none", target, exact, got, len(rest))
			}
		}
	}
}
