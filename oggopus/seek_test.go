package oggopus

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"strings"
	"testing"
)

// repageVariants are the page layouts every table test runs over, besides the
// encoder's native layout (nil entry).
func repageVariants() []*repageOpts {
	return []*repageOpts{
		nil,
		{maxSegs: 1},
		{maxSegs: 2},
		{maxSegs: 3},
		{maxSegs: 255},
		{maxSegs: 3, trailing: make([]byte, 5000)},
		{eosDangling: true},
		{maxSegs: 255, trimFinal: 2000},
		{maxSegs: 1, bogusGran: 50000},
		{maxSegs: 3, offset: 1000},
		{maxSegs: 1, offset: 1 << 40},
	}
}

func applyVariant(t *testing.T, stream []byte, o *repageOpts) []byte {
	t.Helper()
	if o == nil {
		return stream
	}
	return repage(t, stream, o)
}

func readAll(t *testing.T, d *Decoder) []byte {
	t.Helper()
	b, err := io.ReadAll(d)
	if err != nil {
		t.Fatalf("ReadAll: %v", err)
	}
	return b
}

// TestLengthMatchesSequentialCount pins I4: Length is exactly the per-channel
// sample count sequential decoding yields, over mono and stereo, short and long
// frames, lengths around the pre-skip and pre-roll, and every page layout.
func TestLengthMatchesSequentialCount(t *testing.T) {
	counts := []int{0, 1, 311, 312, 313, 3839, 3840, 48000, 5*48000 + 7}
	for _, ch := range []int{1, 2} {
		for _, frameMS := range []int{20, 120} {
			for _, n := range counts {
				if frameMS == 120 && n != 0 && n != 313 && n != 48000 && n != 5*48000+7 {
					continue
				}
				base := seekFixture(t, ch, frameMS, n, 128000)
				for _, o := range repageVariants() {
					if n > 48000 && o != nil && o.maxSegs != 3 && !o.eosDangling {
						continue
					}
					if o != nil && o.trimFinal != 0 && n != 48000 {
						continue // the trim must stay within the single EOS page
					}
					stream := applyVariant(t, base, o)
					name := variantName(&repageOpts{})
					if o != nil {
						name = variantName(o)
					}
					t.Run(name, func(t *testing.T) {
						want := int64(len(streamingDecode(t, stream)) / (2 * ch))
						d := seekDecoder(t, stream)
						got, err := d.Length()
						if err != nil {
							t.Fatalf("ch=%d frame=%dms n=%d: Length: %v", ch, frameMS, n, err)
						}
						if got != want {
							t.Fatalf("ch=%d frame=%dms n=%d: Length = %d, want %d", ch, frameMS, n, got, want)
						}
					})
				}
			}
		}
	}
}

// TestLengthFamily1 covers Length and seek-to-zero identity on a surround stream.
func TestLengthFamily1(t *testing.T) {
	stream := family1Stream(t, 30)
	want := streamingDecode(t, stream)
	d := seekDecoder(t, stream)
	got, err := d.Length()
	if err != nil {
		t.Fatalf("Length: %v", err)
	}
	if got != int64(len(want)/(2*3)) {
		t.Fatalf("Length = %d, want %d", got, len(want)/6)
	}
}

func family1Stream(t *testing.T, nFrames int) []byte {
	t.Helper()
	return msStream(t, 1, 3, 2, 1, []byte{0, 1, 2}, nFrames)
}

// msStream encodes nFrames 20 ms frames of a multistream layout and wraps them in
// an Ogg Opus stream whose OpusHead carries the given mapping family.
func msStream(t *testing.T, family byte, channels, streams, coupled int, mapping []byte, nFrames int) []byte {
	t.Helper()
	const (
		frameSize = 960
		preSkip   = 312
	)
	packets := encodeMultistreamSeq(t, channels, streams, coupled, mapping, frameSize, nFrames)
	head := opusHead{
		version: opusHeadVersion, channels: uint8(channels), preSkip: preSkip, inputSampleRate: 48000,
		mappingFamily: family, streamCount: uint8(streams), coupledCount: uint8(coupled), channelMapping: mapping,
	}
	var buf bytes.Buffer
	writeContainer(t, &buf, head, opusTags{vendor: "go-opus"}, packets, frameSize, int64(nFrames*frameSize-preSkip-77))
	return buf.Bytes()
}

// TestSeekToZeroBitIdentical pins the rewind path and that the codec reset equals
// a fresh codec: after reading part of the stream (dirtying decoder state), a seek
// below the pre-roll yields exactly the sequential bytes from that index.
func TestSeekToZeroBitIdentical(t *testing.T) {
	streams := map[string][]byte{
		"mono":    seekFixture(t, 1, 20, 3*48000, 64000),
		"stereo":  seekFixture(t, 2, 20, 3*48000, 96000),
		"family1": family1Stream(t, 40),
	}
	for name, stream := range streams {
		t.Run(name, func(t *testing.T) {
			d0 := seekDecoder(t, stream)
			ch := d0.Info().Channels
			want := streamingDecode(t, stream)
			for _, n := range []int64{0, 1, 312, 3839} {
				for _, dirty := range []int{0, 5000} {
					d := seekDecoder(t, stream)
					if dirty > 0 {
						if _, err := io.ReadFull(d, make([]byte, dirty)); err != nil {
							t.Fatalf("dirtying read: %v", err)
						}
					}
					got, err := d.SeekToSample(n)
					if err != nil || got != n {
						t.Fatalf("SeekToSample(%d) = %d, %v", n, got, err)
					}
					rest := readAll(t, d)
					if !bytes.Equal(rest, want[int(n)*2*ch:]) {
						t.Fatalf("n=%d dirty=%d: output differs from sequential decode from sample n (got %d bytes, want %d, first diff %d)",
							n, dirty, len(rest), len(want)-int(n)*2*ch, firstDiffByte(rest, want[int(n)*2*ch:]))
					}
				}
			}
		})
	}
}

// TestSeekSampleAligned pins I3 and I6: an impulse lands at exactly the offset
// the seek implies, the return value is the target, and the drained count is the
// rest of the stream.
func TestSeekSampleAligned(t *testing.T) {
	const total = 4 * 48000
	for _, ch := range []int{1, 2} {
		for _, k := range []int{20000, 100000, 150001} {
			pcm := impulseSignal(total, ch, k)
			base := encodeOgg(t, Config{SampleRate: 48000, Channels: ch, Bitrate: 64000}, pcm)
			for _, o := range []*repageOpts{nil, {maxSegs: 3}, {maxSegs: 2}} {
				stream := applyVariant(t, base, o)
				for _, m := range []int{0, 1, 100, 4000} {
					d := seekDecoder(t, stream)
					length, err := d.Length()
					if err != nil {
						t.Fatalf("Length: %v", err)
					}
					target := int64(k - m)
					got, err := d.SeekToSample(target)
					if err != nil || got != target {
						t.Fatalf("ch=%d k=%d m=%d: SeekToSample = %d, %v; want %d", ch, k, m, got, err, target)
					}
					out := bytesToInt16s(readAll(t, d))
					if int64(len(out)/ch) != length-target {
						t.Fatalf("ch=%d k=%d m=%d: drained %d samples, want %d", ch, k, m, len(out)/ch, length-target)
					}
					if p := peakIndex(out, ch); p != m {
						t.Fatalf("ch=%d k=%d m=%d: peak at %d, want %d", ch, k, m, p, m)
					}
				}
			}
		}
	}
}

// TestSeekStaysCloseToSequential checks that SeekToSample output stays within a few
// LSB of sequential decoding on steady tones, the content where the codec state
// rebuilt from the pre-roll is slowest to match the sequential one. It does not
// assert bit-exactness (SeekToSampleExact does that), so a one-LSB residual is not
// a failure, but a short pre-roll or a broken codec reset is: with seekPreRoll at
// 80 ms (3840) the same targets differ by thousands of LSB on a 16384 peak tone.
//
// Measured with -v at seekPreRoll = 61440, comparing everything read after the
// target: the logged maximum per fixture and page layout. The bound leaves a wide
// margin over those.
func TestSeekStaysCloseToSequential(t *testing.T) {
	const seekCloseMaxDiff = 32
	fixtures := []struct {
		name                 string
		ch, frameMS, bitrate int
		hz                   float64
	}{
		{"stereo20ms", 2, 20, 128000, 1200},
		{"mono60ms", 1, 60, 96000, 1100},
	}
	for _, fx := range fixtures {
		base := toneBase(t, fx.ch, fx.frameMS, fx.bitrate, 4*48000, fx.hz)
		want := bytesToInt16s(streamingDecode(t, base))
		for _, o := range []*repageOpts{{maxSegs: 3}, {maxSegs: 1}} {
			stream := repage(t, base, o)
			maxDiff, differing := 0, 0
			targets := []int{seekPreRoll, seekPreRoll + 1, 100001, 130017, 150000}
			for _, n := range targets {
				d := seekDecoder(t, stream)
				if _, err := d.SeekToSample(int64(n)); err != nil {
					t.Fatalf("SeekToSample(%d): %v", n, err)
				}
				got := bytesToInt16s(readAll(t, d))
				if len(got) != len(want)-n*fx.ch {
					t.Fatalf("%s n=%d: got %d samples, want %d", fx.name, n, len(got)/fx.ch, len(want)/fx.ch-n)
				}
				ref := want[n*fx.ch:]
				worst := 0
				for i := range got {
					worst = max(worst, absDiff16(got[i], ref[i]))
				}
				if worst > 0 {
					differing++
				}
				maxDiff = max(maxDiff, worst)
				if worst > seekCloseMaxDiff {
					t.Errorf("%s segs=%d n=%d: max abs difference %d from sequential decoding exceeds %d", fx.name, o.maxSegs, n, worst, seekCloseMaxDiff)
				}
			}
			t.Logf("%s segs=%d: max abs diff %d, %d of %d targets differ from sequential decoding", fx.name, o.maxSegs, maxDiff, differing, len(targets))
		}
	}
}

func absDiff16(a, b int16) int {
	d := int(a) - int(b)
	if d < 0 {
		return -d
	}
	return d
}

// TestSeekNearEndTrims pins I6: the drained count after a seek near the end is
// exactly Length-n, including when the EOS page carries no granule.
func TestSeekNearEndTrims(t *testing.T) {
	for _, ch := range []int{1, 2} {
		base := seekFixture(t, ch, 20, 2*48000+123, 64000)
		for _, o := range []*repageOpts{nil, {maxSegs: 3}, {eosDangling: true}} {
			stream := applyVariant(t, base, o)
			want := streamingDecode(t, stream)
			for _, back := range []int64{1, 960, 3841, 5000} {
				d := seekDecoder(t, stream)
				length, err := d.Length()
				if err != nil {
					t.Fatal(err)
				}
				n := length - back
				got, err := d.SeekToSample(n)
				if err != nil || got != n {
					t.Fatalf("SeekToSample(%d) = %d, %v", n, got, err)
				}
				rest := readAll(t, d)
				if int64(len(rest)) != back*int64(2*ch) {
					t.Fatalf("variant=%v back=%d: drained %d bytes, want %d", o, back, len(rest), back*int64(2*ch))
				}
				if back <= seekPreRoll && !bytes.Equal(rest, want[int(n)*2*ch:]) {
					// Not bit-identical in general (converged), only the count is exact.
					t.Logf("variant=%v back=%d: tail differs from sequential (expected after a landing)", o, back)
				}
			}
		}
	}
}

// TestSeekPastEnd pins the atEnd transition: seeks at or past the end return
// Length and read as EOF, and a following seek to 0 recovers bit-identically.
func TestSeekPastEnd(t *testing.T) {
	stream := seekFixture(t, 2, 20, 48000+5, 64000)
	want := streamingDecode(t, stream)
	d := seekDecoder(t, stream)
	length, err := d.Length()
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range []int64{length, length + 1, length + 1_000_000_000, 1 << 62} {
		got, err := d.SeekToSample(n)
		if err != nil || got != length {
			t.Fatalf("SeekToSample(%d) = %d, %v; want %d, nil", n, got, err, length)
		}
		if _, err := d.Read(make([]byte, 16)); !errors.Is(err, io.EOF) {
			t.Fatalf("Read after seek to end = %v, want io.EOF", err)
		}
	}
	if _, err := d.SeekToSample(0); err != nil {
		t.Fatal(err)
	}
	if got := readAll(t, d); !bytes.Equal(got, want) {
		t.Fatalf("decode after recovering from end differs from sequential decode")
	}
}

// TestSeekAudioOnTagsPageUnsupported covers the RFC 7845 section 3 violation.
func TestSeekAudioOnTagsPageUnsupported(t *testing.T) {
	base := seekFixture(t, 1, 20, 48000, 64000)
	stream := repage(t, base, &repageOpts{audioOnTags: true, maxSegs: 3})
	want := streamingDecode(t, stream)
	d := seekDecoder(t, stream)
	for range 2 {
		_, err := d.Length()
		if !errors.Is(err, ErrSeekUnsupported) || !strings.Contains(err.Error(), "OpusTags") {
			t.Fatalf("Length err = %v, want ErrSeekUnsupported naming the OpusTags page", err)
		}
		if _, err := d.SeekToSample(100); !errors.Is(err, ErrSeekUnsupported) {
			t.Fatalf("SeekToSample err = %v, want ErrSeekUnsupported", err)
		}
	}
	if got := readAll(t, d); !bytes.Equal(got, want) {
		t.Fatal("sequential output changed after failed Length/SeekToSample")
	}
}

type countingWriter struct {
	buf    bytes.Buffer
	empty  int
	writes int
}

func (c *countingWriter) Write(p []byte) (int, error) {
	c.writes++
	if len(p) == 0 {
		c.empty++
	}
	return c.buf.Write(p)
}

// TestWriteToNoEmptyWrites pins that WriteTo never issues a zero-length Write,
// even when whole packets are dropped by pre-skip, end trim or a seek discard.
func TestWriteToNoEmptyWrites(t *testing.T) {
	// trimFinal drops whole trailing packets via the end trim, so a packet decodes
	// to zero kept samples without the stream being over.
	stream := repage(t, seekFixture(t, 1, 20, 20000, 64000), &repageOpts{maxSegs: 255, trimFinal: 2000})
	want := streamingDecode(t, stream)
	d := seekDecoder(t, stream)
	var cw countingWriter
	if _, err := d.WriteTo(&cw); err != nil {
		t.Fatal(err)
	}
	if cw.empty != 0 || !bytes.Equal(cw.buf.Bytes(), want) {
		t.Fatalf("sequential: %d empty writes, equal=%v", cw.empty, bytes.Equal(cw.buf.Bytes(), want))
	}
	d = seekDecoder(t, stream)
	length, err := d.Length()
	if err != nil || length != int64(len(want)/2) {
		t.Fatalf("Length = %d, %v; want %d", length, err, len(want)/2)
	}
	n := length - 100
	if _, err := d.SeekToSample(n); err != nil {
		t.Fatal(err)
	}
	cw = countingWriter{}
	if _, err := d.WriteTo(&cw); err != nil {
		t.Fatal(err)
	}
	if cw.empty != 0 || len(cw.buf.Bytes()) != 200 {
		t.Fatalf("after seek: %d empty writes, %d bytes (want 200)", cw.empty, cw.buf.Len())
	}
}

type onlyReader struct{ io.Reader }

// TestSeekErrors covers capability, argument and sticky-error semantics (I7).
func TestSeekErrors(t *testing.T) {
	stream := repage(t, seekFixture(t, 1, 20, 3*48000, 64000), &repageOpts{maxSegs: 3})
	want := streamingDecode(t, stream)

	t.Run("not a seeker", func(t *testing.T) {
		d, err := NewDecoder(onlyReader{bytes.NewReader(stream)})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := d.Length(); !errors.Is(err, ErrSeekUnsupported) {
			t.Fatalf("Length err = %v", err)
		}
		if _, err := d.SeekToSample(10); !errors.Is(err, ErrSeekUnsupported) {
			t.Fatalf("SeekToSample err = %v", err)
		}
		if _, err := d.SeekToSampleExact(10); !errors.Is(err, ErrSeekUnsupported) {
			t.Fatalf("SeekToSampleExact err = %v", err)
		}
		if got := readAll(t, d); !bytes.Equal(got, want) {
			t.Fatal("decode changed")
		}
	})
	t.Run("seek always fails", func(t *testing.T) {
		src := newFlaky(stream)
		src.failAll = true
		d, err := NewDecoder(src)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := d.Length(); !errors.Is(err, ErrSeekUnsupported) {
			t.Fatalf("Length err = %v", err)
		}
		if got := readAll(t, d); !bytes.Equal(got, want) {
			t.Fatal("decode changed")
		}
	})
	t.Run("seek from end fails", func(t *testing.T) {
		src := newFlaky(stream)
		src.failEnd = true
		d, err := NewDecoder(src)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := d.Length(); !errors.Is(err, ErrSeekUnsupported) {
			t.Fatalf("Length err = %v", err)
		}
		if _, err := d.SeekToSample(1); !errors.Is(err, ErrSeekUnsupported) {
			t.Fatalf("SeekToSample err = %v", err)
		}
		if _, err := d.SeekToSampleExact(1); !errors.Is(err, ErrSeekUnsupported) {
			t.Fatalf("SeekToSampleExact err = %v", err)
		}
		if got := readAll(t, d); !bytes.Equal(got, want) {
			t.Fatal("decode changed")
		}
	})
	t.Run("negative index", func(t *testing.T) {
		d := seekDecoder(t, stream)
		if _, err := io.ReadFull(d, make([]byte, 1000)); err != nil {
			t.Fatal(err)
		}
		if _, err := d.SeekToSample(-1); !errors.Is(err, ErrInvalidSeek) {
			t.Fatalf("err = %v, want ErrInvalidSeek", err)
		}
		if _, err := d.SeekToSampleExact(-1); !errors.Is(err, ErrInvalidSeek) {
			t.Fatalf("SeekToSampleExact err = %v, want ErrInvalidSeek", err)
		}
		rest := readAll(t, d)
		if !bytes.Equal(rest, want[1000:]) {
			t.Fatal("negative seek moved the decoder")
		}
	})
	t.Run("zero value", func(t *testing.T) {
		var d Decoder
		if _, err := d.Length(); !errors.Is(err, errUninitialized) {
			t.Fatalf("Length err = %v", err)
		}
		if _, err := d.SeekToSample(0); !errors.Is(err, errUninitialized) {
			t.Fatalf("SeekToSample err = %v", err)
		}
		if _, err := d.SeekToSampleExact(0); !errors.Is(err, errUninitialized) {
			t.Fatalf("SeekToSampleExact err = %v", err)
		}
	})
	t.Run("failure at every operation of a seek is sticky and recoverable", func(t *testing.T) {
		for _, target := range []int64{100, 90000, 140000} {
			failed := 0
			for failAt := 0; ; failAt++ {
				src := newFlaky(stream)
				d, err := NewDecoder(src)
				if err != nil {
					t.Fatal(err)
				}
				if _, err := d.Length(); err != nil {
					t.Fatal(err)
				}
				d.scan = nil // drop the cached window so the landing scan does real I/O
				src.armed, src.failAt = true, failAt
				_, err = d.SeekToSample(target)
				if err == nil {
					if src.ops > failAt {
						t.Fatalf("target %d: seek succeeded although operation %d failed", target, failAt)
					}
					break
				}
				failed++
				if !errors.Is(err, errInjected) {
					t.Fatalf("target %d failAt %d: err = %v, want injected", target, failAt, err)
				}
				if _, rerr := d.Read(make([]byte, 8)); !errors.Is(rerr, errInjected) {
					t.Fatalf("Read after failed seek = %v, want the latched error", rerr)
				}
				src.armed = false
				if target == 100 {
					// The rewind path failed. A landing seek recovers from it and
					// needs the parsed state of the container reader the failed
					// rebuild must not have overwritten.
					const landing = 90000
					if _, err := d.SeekToSample(landing); err != nil {
						t.Fatalf("recovering landing seek: %v", err)
					}
					if got := readAll(t, d); len(got) != len(want)-landing*2 {
						t.Fatalf("landing seek after failed rewind decoded %d bytes, want %d", len(got), len(want)-landing*2)
					}
				}
				if _, err := d.SeekToSample(0); err != nil {
					t.Fatalf("recovering seek: %v", err)
				}
				if got := readAll(t, d); !bytes.Equal(got, want) {
					t.Fatal("recovered decode differs")
				}
				if failAt > 5000 {
					t.Fatal("seek never completed")
				}
			}
			if failed == 0 {
				t.Fatalf("target %d: no operation was failed; the injection is vacuous", target)
			}
		}
	})
	t.Run("failed cursor restore latches", func(t *testing.T) {
		probe := newFlaky(stream)
		pd, _ := NewDecoder(probe)
		before := probe.seeks
		if _, err := pd.Length(); err != nil {
			t.Fatal(err)
		}
		last := probe.seeks - before
		src := newFlaky(stream)
		d, _ := NewDecoder(src)
		src.failSeek = src.seeks + last
		if _, err := d.Length(); !errors.Is(err, errInjected) {
			t.Fatalf("Length err = %v, want injected", err)
		}
		if _, err := d.Read(make([]byte, 8)); !errors.Is(err, errInjected) {
			t.Fatalf("Read err = %v, want the latched error", err)
		}
		// The source is no longer where the decoder left it, so an exact seek must
		// restart rather than decode forward over the latched error.
		if got, err := d.SeekToSampleExact(1000); err != nil || got != 1000 {
			t.Fatalf("SeekToSampleExact after the latch = %d, %v", got, err)
		}
		buf := make([]byte, 4000)
		if _, err := io.ReadFull(d, buf); err != nil {
			t.Fatalf("Read after the exact seek: %v", err)
		}
		if !bytes.Equal(buf, want[2000:6000]) {
			t.Fatal("output after the exact seek differs from sequential decoding")
		}
	})
}

// TestLengthDoesNotMovePosition pins I2.
func TestLengthDoesNotMovePosition(t *testing.T) {
	stream := repage(t, seekFixture(t, 2, 20, 2*48000, 64000), &repageOpts{maxSegs: 3})
	want := streamingDecode(t, stream)
	for _, k := range []int{0, 1, 7001, len(want) / 2, len(want)} {
		d := seekDecoder(t, stream)
		head := make([]byte, k, len(want))
		if _, err := io.ReadFull(d, head); err != nil {
			t.Fatal(err)
		}
		l1, err := d.Length()
		if err != nil {
			t.Fatal(err)
		}
		l2, err := d.Length()
		if err != nil || l1 != l2 {
			t.Fatalf("second Length = %d, %v; first %d", l2, err, l1)
		}
		got := slices.Concat(head, readAll(t, d))
		if !bytes.Equal(got, want) {
			t.Fatalf("k=%d: Length changed the decode", k)
		}
	}
}

// TestSeekHistoryIndependent pins I5 and I6 over random seek and read sequences.
func TestSeekHistoryIndependent(t *testing.T) {
	base := seekFixture(t, 2, 20, 2*48000+17, 96000)
	for _, o := range []*repageOpts{nil, {maxSegs: 3}, {maxSegs: 2}, {maxSegs: 1}} {
		stream := applyVariant(t, base, o)
		length, err := seekDecoder(t, stream).Length()
		if err != nil {
			t.Fatal(err)
		}
		rng := rand.New(rand.NewPCG(7, 11))
		for seq := range 12 {
			d := seekDecoder(t, stream)
			for step := range 6 {
				n := rng.Int64N(length + 100)
				if step%3 == 2 {
					n = length - rng.Int64N(6000)
					n = max(n, 0)
				}
				r := rng.IntN(40000)
				got, err := d.SeekToSample(n)
				if err != nil {
					t.Fatalf("seq %d step %d: SeekToSample(%d): %v", seq, step, n, err)
				}
				if got != min(n, length) {
					t.Fatalf("SeekToSample(%d) = %d, want %d", n, got, min(n, length))
				}
				buf := make([]byte, r)
				m, _ := io.ReadFull(d, buf)
				fresh := seekDecoder(t, stream)
				if _, err := fresh.SeekToSample(n); err != nil {
					t.Fatal(err)
				}
				fb := make([]byte, r)
				fm, _ := io.ReadFull(fresh, fb)
				wantN := min(int64(r), max(length-n, 0)*4)
				if int64(m) != wantN || m != fm || !bytes.Equal(buf[:m], fb[:fm]) {
					t.Fatalf("variant=%v seq %d step %d n=%d: read %d (fresh %d, want %d), equal=%v",
						o, seq, step, n, m, fm, wantN, bytes.Equal(buf[:m], fb[:fm]))
				}
			}
		}
	}
}

// TestSeekChainedFirstLinkOnly pins I9 with a second link shorter and longer than
// the scan window.
func TestSeekChainedFirstLinkOnly(t *testing.T) {
	// Link 1 is either short or longer than the scan window; link 2 likewise.
	for _, sizes := range [][2]int{{2 * 48000, 4800}, {2 * 48000, 6 * 48000}, {6 * 48000, 6 * 48000}} {
		link1 := repage(t, seekFixture(t, 1, 20, sizes[0], 510000), &repageOpts{maxSegs: 3, serial: 1})
		want := streamingDecode(t, link1)
		link2 := repage(t, seekFixture(t, 1, 20, sizes[1], 510000), &repageOpts{maxSegs: 3, serial: 2})
		if sizes[1] > 4800 && len(link2) < scanWindow+maxPageLen {
			t.Fatalf("second link only %d bytes; the test would not exceed the scan window", len(link2))
		}
		if sizes[0] > 2*48000 && len(link1) < scanWindow+maxPageLen {
			t.Fatalf("first link only %d bytes; the test would not exceed the scan window", len(link1))
		}
		stream := append(bytes.Clone(link1), link2...)
		d := seekDecoder(t, stream)
		length, err := d.Length()
		if err != nil {
			t.Fatalf("sizes %v: Length: %v", sizes, err)
		}
		if length != int64(len(want)/2) {
			t.Fatalf("sizes %v: Length = %d, want %d", sizes, length, len(want)/2)
		}
		if d.idx.linkEnd != int64(len(link1)) {
			t.Fatalf("sizes %v: first link ends at %d, want %d", sizes, d.idx.linkEnd, len(link1))
		}
		if got, err := d.SeekToSample(length + 50); err != nil || got != length {
			t.Fatalf("seek past link end = %d, %v", got, err)
		}
		n := length - 5000
		if _, err := d.SeekToSample(n); err != nil {
			t.Fatal(err)
		}
		rest := readAll(t, d)
		if int64(len(rest)) != (length-n)*2 {
			t.Fatalf("sizes %v: drained %d bytes, want %d", sizes, len(rest), (length-n)*2)
		}
	}
}

// TestSeekTrailingJunk pins that bytes after the EOS page change nothing.
func TestSeekTrailingJunk(t *testing.T) {
	base := repage(t, seekFixture(t, 1, 20, 2*48000, 64000), &repageOpts{maxSegs: 3})
	want := streamingDecode(t, base)
	rng := rand.New(rand.NewPCG(3, 4))
	rnd := make([]byte, 3000)
	for i := range rnd {
		rnd[i] = byte(rng.Uint32())
	}
	half := base[len(base)-300:]
	for name, junk := range map[string][]byte{"zeros": make([]byte, 70000), "random": rnd, "truncated page": half} {
		t.Run(name, func(t *testing.T) {
			stream := append(bytes.Clone(base), junk...)
			d := seekDecoder(t, stream)
			length, err := d.Length()
			if err != nil || length != int64(len(want)/2) {
				t.Fatalf("Length = %d, %v; want %d", length, err, len(want)/2)
			}
			n := int64(50000)
			if _, err := d.SeekToSample(n); err != nil {
				t.Fatal(err)
			}
			if rest := readAll(t, d); int64(len(rest)) != (length-n)*2 {
				t.Fatalf("drained %d bytes, want %d", len(rest), (length-n)*2)
			}
		})
	}
}

// TestResetReevaluatesSeekability pins I8.
func TestResetReevaluatesSeekability(t *testing.T) {
	a := seekFixture(t, 1, 20, 30000, 64000)
	c := seekFixture(t, 1, 20, 50000, 64000)
	wantA := int64(len(streamingDecode(t, a)) / 2)
	wantC := int64(len(streamingDecode(t, c)) / 2)
	d := seekDecoder(t, a)
	if l, err := d.Length(); err != nil || l != wantA {
		t.Fatalf("A: Length = %d, %v; want %d", l, err, wantA)
	}
	if err := d.Reset(onlyReader{bytes.NewReader(a)}); err != nil {
		t.Fatal(err)
	}
	if _, err := d.Length(); !errors.Is(err, ErrSeekUnsupported) {
		t.Fatalf("B: Length err = %v, want ErrSeekUnsupported", err)
	}
	if err := d.Reset(bytes.NewReader(c)); err != nil {
		t.Fatal(err)
	}
	if l, err := d.Length(); err != nil || l != wantC {
		t.Fatalf("C: Length = %d, %v; want %d", l, err, wantC)
	}
	if err := d.Reset(nil); err == nil {
		t.Fatal("Reset(nil) succeeded")
	}
	if _, err := d.Length(); !errors.Is(err, errUninitialized) {
		t.Fatalf("after failed Reset: Length err = %v, want errUninitialized", err)
	}
}

// TestResetReusesSeekWindow pins that Reset keeps the page-scan window but never
// serves bytes cached from the previous source: the window is keyed on offset only,
// so a re-pointed reader holding different bytes must read afresh.
func TestResetReusesSeekWindow(t *testing.T) {
	a := seekFixture(t, 1, 20, 2*48000, 64000)
	b := seekFixture(t, 1, 20, 48000, 64000)
	r := bytes.NewReader(a)
	d, err := NewDecoder(r)
	if err != nil {
		t.Fatalf("NewDecoder: %v", err)
	}
	if _, err := d.Length(); err != nil {
		t.Fatalf("Length of A: %v", err)
	}

	r.Reset(b)
	if err := d.Reset(r); err != nil {
		t.Fatalf("Reset: %v", err)
	}
	fresh := seekDecoder(t, b)
	wantLen, err := fresh.Length()
	if err != nil {
		t.Fatal(err)
	}
	if got, err := d.Length(); err != nil || got != wantLen {
		t.Fatalf("Length after Reset = %d, %v; want %d", got, err, wantLen)
	}
	const k = 30000
	if _, err := d.SeekToSample(k); err != nil {
		t.Fatalf("SeekToSample: %v", err)
	}
	if _, err := fresh.SeekToSample(k); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(readAll(t, d), readAll(t, fresh)) {
		t.Fatal("output after Reset and SeekToSample differs from a new Decoder's")
	}

	// A new window alone is scanWindow bytes, so a Reset that keeps it allocates less.
	const rounds = 5
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	for range rounds {
		r.Reset(b)
		if err := d.Reset(r); err != nil {
			t.Fatal(err)
		}
		if _, err := d.Length(); err != nil {
			t.Fatal(err)
		}
	}
	runtime.ReadMemStats(&after)
	if per := (after.TotalAlloc - before.TotalAlloc) / rounds; per >= scanWindow {
		t.Errorf("Reset + Length allocated %d bytes per round, want less than the %d-byte window", per, scanWindow)
	}
}

// TestSeekContinuedPacketLanding pins that a landing on a page whose first
// packet continues from the previous one neither emits nor loses the fragment.
func TestSeekContinuedPacketLanding(t *testing.T) {
	const k = 100000
	// Noise under the impulse keeps packets large at a high bitrate, so they span
	// several lacing values and a two-value page boundary splits them.
	pcm := make([]int16, 3*48000)
	rng := rand.New(rand.NewPCG(5, 6))
	for i := range pcm {
		pcm[i] = int16(rng.IntN(6001) - 3000)
	}
	pcm[k] = 32767
	base := encodeOgg(t, Config{SampleRate: 48000, Channels: 1, Bitrate: 510000}, pcm)
	stream := repage(t, base, &repageOpts{maxSegs: 2})
	offs, grans, _ := pageMetaOf(t, stream)
	conts := 0
	for _, off := range offs {
		if stream[off+5]&byte(flagContinued) != 0 {
			conts++
		}
	}
	if conts < 20 {
		t.Fatalf("only %d continued pages; the layout does not split packets", conts)
	}
	_ = grans
	d := seekDecoder(t, stream)
	length, _ := d.Length()
	for m := 0; m < 6000; m += 211 {
		target := int64(k - m)
		if _, err := d.SeekToSample(target); err != nil {
			t.Fatal(err)
		}
		out := bytesToInt16s(readAll(t, d))
		if int64(len(out)) != length-target || peakIndex(out, 1) != m {
			t.Fatalf("m=%d: %d samples (want %d), peak %d", m, len(out), length-target, peakIndex(out, 1))
		}
	}
}

// TestPcmFacadeSmoke is in the pcm package; this test pins Length on a decoder
// built from a bytes.Reader that has been partly consumed before NewDecoder.
func TestSeekSourceWithPriorOffset(t *testing.T) {
	stream := seekFixture(t, 1, 20, 48000, 64000)
	prefix := []byte("not part of the stream")
	r := bytes.NewReader(append(bytes.Clone(prefix), stream...))
	if _, err := r.Seek(int64(len(prefix)), io.SeekStart); err != nil {
		t.Fatal(err)
	}
	d, err := NewDecoder(r)
	if err != nil {
		t.Fatal(err)
	}
	want := streamingDecode(t, stream)
	l, err := d.Length()
	if err != nil || l != int64(len(want)/2) {
		t.Fatalf("Length = %d, %v; want %d", l, err, len(want)/2)
	}
	if _, err := d.SeekToSample(0); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(readAll(t, d), want) {
		t.Fatal("seek to 0 with a prefixed source differs from sequential decode")
	}
}

// TestSeekLandingMatchesLinearScan pins the bisection against a brute-force scan:
// for every target, the chosen landing is the last page whose granule minus the
// initial granule position and the pre-skip lies in [0, target-seekPreRoll], and none
// when there is none. The stream is longer than the scan window, so the bisection
// loop (not just the final walk) runs.
func TestSeekLandingMatchesLinearScan(t *testing.T) {
	base := seekFixture(t, 1, 20, 8*48000, 256000)
	for _, o := range []repageOpts{{maxSegs: 1}, {maxSegs: 3}, {maxSegs: 3, offset: 1 << 40}} {
		segs := o.maxSegs
		stream := repage(t, base, &o)
		if len(stream) < 2*scanWindow {
			t.Fatalf("segs=%d: stream is %d bytes, too short to exercise the bisection", segs, len(stream))
		}
		offs, grans, serials := pageMetaOf(t, stream)
		type cand struct {
			off int64
			pos int64
		}
		var cands []cand
		for i, off := range offs {
			pg, _, err := parsePage(stream[off:])
			if err != nil {
				t.Fatal(err)
			}
			if serials[i] == 0x1234 && grans[i] >= 0 && pg.completesPacket() && grans[i]-o.offset >= expectedPreSkip {
				cands = append(cands, cand{int64(off), grans[i] - o.offset - expectedPreSkip})
			}
		}
		d := seekDecoder(t, stream)
		length, err := d.Length()
		if err != nil {
			t.Fatal(err)
		}
		step := int64(97)
		if segs == 3 {
			step = 1013
		}
		bisected := 0
		for n := int64(seekPreRoll); n < length; n += step {
			pre := n - seekPreRoll
			var want *cand
			for i := range cands {
				if cands[i].pos <= pre {
					want = &cands[i]
				}
			}
			got, have, err := d.chooseLanding(pre)
			if err != nil {
				t.Fatalf("segs=%d n=%d: %v", segs, n, err)
			}
			switch {
			case want == nil && !have:
			case want == nil || !have:
				t.Fatalf("segs=%d n=%d: got %v (have %v), want %v", segs, n, got, have, want)
			case got.off != want.off:
				t.Fatalf("segs=%d n=%d: landing at %d, linear scan says %d", segs, n, got.off, want.off)
			default:
				bisected++
			}
		}
		if bisected == 0 {
			t.Fatalf("segs=%d: no target had a landing", segs)
		}
	}
}

// FuzzDecoderSeek feeds arbitrary bytes and a target through NewDecoder, Length,
// SeekToSample, SeekToSampleExact (after a Reset) and a bounded drain. It must not
// panic or hang, and when SeekToSample succeeds on a stream whose Length comes from
// an end trim the drain must not exceed what Length says remains. When
// SeekToSampleExact succeeds on a target below Length, the bytes Read yields after
// it must equal sequential decoding from the position it returned. Length and the
// container reader must also agree on the end trim (checkEndTrim). Each input
// runs a second time with its page checksums recomputed (resignPages), so a
// mutation inside a page reaches the granule arithmetic instead of failing the
// page check.
func FuzzDecoderSeek(f *testing.F) {
	var valid bytes.Buffer
	cw, _ := newContainerWriter(&valid, 1, testHead(1, 312), opusTags{vendor: "v"})
	for range 5 {
		_ = cw.writePacket([]byte{0xFC, 0xFF, 0xFE}, 960)
	}
	_ = cw.close(5*960 - 312 - 40)
	f.Add(valid.Bytes(), int64(0))
	f.Add(valid.Bytes(), int64(500))
	f.Add(valid.Bytes(), int64(1<<40))
	// Streams that start at a nonzero granule position. hostileStream takes as many
	// of pkts as its pages name.
	pkts := slices.Repeat([][]byte{{0xFC, 0xFF, 0xFE}}, 257)
	for _, pages := range [][]hostilePage{
		{{5, 5*960 + 1<<40}},
		{{3, 3*960 + math.MaxInt64 - 10000}, {2, 5*960 + math.MaxInt64 - 10000}},
		{{3, 3*960 + 1<<40}, {2, 2000}},
	} {
		for _, target := range []int64{0, 3000, 1 << 40} {
			f.Add(hostileStream(f, pkts, pages, 312, true), target)
		}
	}

	// The seeds above are too short for a seek to land on a page: a landing needs
	// seekPreRoll samples before the target. addLanding adds a longer stream with
	// each target, after checking that the seed is what its comment says: Length
	// returns length, and a seek to the first target lands on a page.
	addLanding := func(stream []byte, length int64, targets ...int64) {
		f.Helper()
		d, err := NewDecoder(bytes.NewReader(stream))
		if err != nil {
			f.Fatalf("seed: NewDecoder: %v", err)
		}
		if got, err := d.Length(); err != nil || got != length {
			f.Fatalf("seed: Length = %d, %v; want %d", got, err, length)
		}
		requireLanding(f, d, targets[0])
		for _, target := range targets {
			f.Add(stream, target)
		}
	}

	// Granule positions near the largest int64, with more audio after the page a
	// seek lands on than fits below that limit, with and without an end-of-stream
	// page: the nearLimitLayouts table that TestSeekNearGranuleLimitDoesNotOverflow
	// pins. A seek to just below Length lands on the second page, and the drain then
	// counts delivered samples up to the limit.
	for _, row := range nearLimitLayouts {
		addLanding(hostileStream(f, pkts, row.pages, 312, row.eos), row.length, row.length-1, row.length, nearLimitLanding)
	}

	// A stream cut at a page that continues a packet (RFC 7845 section 4.5), with
	// and without an end-of-stream page. Each packet is 120 ms (six CELT frames)
	// in 260 bytes, two lacing values, so with one lacing value to a page every
	// packet spans two pages. The cut removes two whole packets and the start of a
	// third, which leaves 37 of the 40.
	long := append([]byte{0xFB, 0x06}, bytes.Repeat([]byte{0x55}, 258)...)
	for _, eos := range []bool{true, false} {
		whole := limitStream(f, testHead(1, 312).marshal(), opusTags{vendor: "v"}.marshal(), slices.Repeat([][]byte{long}, 40), 1, eos)
		cut, _ := croppedAt(f, whole, func(pg *page, before int) bool {
			return before >= 4 && pg.flags&flagContinued != 0
		})
		addLanding(cut, 37*5760-312, 100000, 0, 37*5760-312-1)
	}
	// An end-of-stream page whose granule position is below what the first page
	// holds: Length is 2000-312 = 1688, and sequential decoding has delivered the
	// first page (3*960-312 = 2568 samples) before it reads that granule position.
	f.Add(hostileStream(f, pkts, []hostilePage{{3, 3 * 960}, {2, 2000}}, 312, true), int64(0))
	// Same-serial chains whose last end-of-stream page sets Length to
	// 1000-312 = 688, below the 3*960-312 = 2568 samples the first link holds.
	// The first link's own end-of-stream page claims less than the pre-skip (a
	// negative total, which means no trim) or more than Length: SeekToSample must
	// keep trimming at Length either way.
	f.Add(hostileChain(f, pkts, []hostilePage{{3, 100}, {3, 1000}}, 312, 0, 1), int64(0))
	f.Add(hostileChain(f, pkts, []hostilePage{{3, 3 * 960}, {3, 1000}}, 312, 0, 1), int64(0))
	// An end-of-stream page before the last page of a same-serial chain
	// (earlyEndChain): 1000 compares decoded bytes after an exact seek; 2540 and
	// MaxInt64-313 lie past the end of what sequential decoding yields, where an
	// exact seek must stop.
	chain := hostileChain(f, pkts, earlyEndChain, 312, 0, 2)
	for _, target := range []int64{1000, 2540, math.MaxInt64 - 313} {
		f.Add(chain, target)
	}
	// An end-of-stream page without a granule position, one without segments, one
	// that ends an empty packet, and the flag on the OpusTags page.
	unplaced := hostileStream(f, pkts, []hostilePage{{3, 3 * 960}, {3, 5000}, {2, granuleNone}}, 312, true)
	noEnd := hostileStream(f, pkts, []hostilePage{{3, 3 * 960}, {2, 4500}}, 312, false)
	f.Add(unplaced, int64(1000))
	f.Add(append(bytes.Clone(noEnd), emptyPage(flagEOS, 4000, 0x1234, 4)...), int64(1000))
	f.Add(hostileStream(f, [][]byte{pkts[0], {}}, []hostilePage{{1, 960}, {1, granuleNone}}, 312, true), int64(100))
	offs, _, _ := pageMetaOf(f, noEnd)
	noEnd[offs[1]+5] |= byte(flagEOS)
	f.Add(resignPages(noEnd), int64(1000))
	// An end-of-stream page that only ends a packet begun on the page before it, and
	// the same stream without that earlier page.
	split := limitStream(f, testHead(1, 312).marshal(), opusTags{vendor: "v"}.marshal(), slices.Repeat([][]byte{long}, 3), 1, true)
	f.Add(split, int64(1000))
	lost, _ := withoutPage(f, split, func(_ *page, before int) bool { return before == 4 })
	f.Add(lost, int64(1000))
	f.Add(goldenHeadPage(), int64(3))
	f.Add([]byte("OggS garbage"), int64(-1))

	f.Fuzz(func(t *testing.T, data []byte, target int64) {
		fuzzSeek(data, target)
		checkEndTrim(t, data)
		if signed := resignPages(data); !bytes.Equal(signed, data) {
			fuzzSeek(signed, target)
			checkEndTrim(t, signed)
		}
	})
}

// checkEndTrim fails when Length and the container reader disagree on whether the
// stream ends with an end trim, or on the count it leaves. The two find that out
// from opposite ends of the stream. A stream is compared when it is whole pages from
// end to end, none of them holding the capture pattern in its packets, where the
// backward scan could find a page of its own, and the reader reads all of it.
func checkEndTrim(t *testing.T, data []byte) {
	t.Helper()
	if offs, _, _ := pageMetaOf(t, data); len(offs) != bytes.Count(data, capture) {
		return
	}
	d, err := NewDecoder(bytes.NewReader(data))
	if err != nil {
		return
	}
	length, err := d.Length()
	if err != nil {
		return
	}
	for err == nil {
		_, err = d.cr.nextPacket()
	}
	if !errors.Is(err, io.EOF) || d.cr.consumed != int64(len(data)) {
		return
	}
	if total, trims := d.cr.totalSamples(); trims != d.idx.trimmed || trims && total != length {
		t.Fatalf("Length = %d (from an end trim: %v), the reader trims to %d (%v)", length, d.idx.trimmed, total, trims)
	}
}

// fuzzSeek is the body of FuzzDecoderSeek for one stream.
func fuzzSeek(data []byte, target int64) {
	d, err := NewDecoder(bytes.NewReader(data))
	if err != nil {
		return
	}
	for _, exact := range []bool{false, true} {
		if exact {
			if err := d.Reset(bytes.NewReader(data)); err != nil {
				return
			}
		}
		length, lerr := d.Length()
		seek := d.SeekToSample
		if exact {
			seek = d.SeekToSampleExact
		}
		got, serr := seek(target)
		if exact && lerr == nil && serr == nil && target < length {
			checkExactSeek(d, data, target, got)
			continue
		}
		buf := make([]byte, 4096)
		var drained int64
		for range 4096 {
			n, err := d.Read(buf)
			drained += int64(n)
			if err != nil {
				// The bound holds where the seek trims to Length: SeekToSample on a
				// stream whose Length comes from an end trim (idx.trimmed). When Length
				// is counted the seek sets no limit, and a stream whose granule positions claim
				// less audio than it holds yields more than Length says after a
				// landing: the second row of TestSeekNearGranuleLimitDoesNotOverflow
				// pins that count.
				// SeekToSampleExact reproduces sequential decoding, which learns the
				// limit only when it reads the end-of-stream page, too late to trim
				// what the earlier pages hold beyond it.
				if !exact && errors.Is(err, io.EOF) && lerr == nil && serr == nil && d.idx.trimmed {
					// Compared in samples: Length minus the position can be near the
					// largest int64, so a byte count of it does not fit.
					if samples := drained / int64(2*d.Info().Channels); samples > max(length-got, 0) {
						panic("drained more than Length - target")
					}
				}
				break
			}
		}
	}
}

// checkExactSeek reads d, just positioned at got by SeekToSampleExact(target),
// in step with a sequential decode of data that has skipped got samples, and
// panics when the two differ or the seek stopped short of target while the
// stream goes on.
func checkExactSeek(d *Decoder, data []byte, target, got int64) {
	if got < 0 || got > target {
		panic(fmt.Sprintf("SeekToSampleExact(%d) returned %d", target, got))
	}
	seq, err := NewDecoder(bytes.NewReader(data))
	if err != nil {
		panic("NewDecoder failed on a stream it accepted before")
	}
	frame := int64(2 * d.Info().Channels)
	if got > math.MaxInt64/frame {
		panic("position overflows a byte count")
	}
	if n, err := io.CopyN(io.Discard, seq, got*frame); err != nil {
		panic(fmt.Sprintf("SeekToSampleExact returned %d, sequential decoding ends after %d samples (%v)", got, n/frame, err))
	}
	a, b := make([]byte, 4096), make([]byte, 4096)
	for i := range 4096 {
		n, err := d.Read(a)
		// A seek may stop short of its target only where the stream ends.
		if i == 0 && got < target && !errors.Is(err, io.EOF) {
			panic(fmt.Sprintf("SeekToSampleExact(%d) returned %d, but the stream goes on", target, got))
		}
		if err != nil {
			// Read never returns bytes with an error, so both must end here, the
			// same way.
			if m, serr := seq.Read(b[:1]); m != 0 || errors.Is(serr, io.EOF) != errors.Is(err, io.EOF) {
				panic(fmt.Sprintf("after SeekToSampleExact Read ends with %v, sequential decoding with %d bytes, %v", err, m, serr))
			}
			return
		}
		if _, serr := io.ReadFull(seq, b[:n]); serr != nil || !bytes.Equal(a[:n], b[:n]) {
			panic(fmt.Sprintf("output after SeekToSampleExact differs from sequential decoding (%v)", serr))
		}
	}
}

// TestLengthFinalGranuleOnPageWithoutPacket pins what trims and measures a stream
// in which a page on which no packet completes carries a granule position, or the
// end-of-stream page has none. Read and Length ignore a position of zero or more on
// a page that completes nothing, one without segments, with only an empty packet or
// with only the end of a packet the reader does not have included, and so does a
// seek to 0, which needs no page to land on. Read trims only the packets of the
// end-of-stream page, so the length is counted when that page completes a packet but
// has no position (-1), whatever positions earlier pages carry, and when it completes
// nothing. In a stream that ends with an end-of-stream page, a position below -1
// after the last page that carries a position is still taken as the final one, which
// no length can describe, so Length and the seeks refuse the stream while Read
// decodes it untrimmed.
func TestLengthFinalGranuleOnPageWithoutPacket(t *testing.T) {
	pkt := filled(600) // lacing [255 255 90]
	type rawPage struct {
		flags headerType
		gran  int64
		segs  []byte
		body  []byte
	}
	three := rawPage{gran: 3 * 960, segs: []byte{255, 255, 90, 255, 255, 90, 255, 255, 90}, body: slices.Concat(pkt, pkt, pkt)}
	// rest continues the packet a page with lacing [255] starts, completes it and
	// one more, and ends the stream with no granule position of its own.
	rest := rawPage{flagContinued | flagEOS, granuleNone, []byte{255, 90, 255, 255, 90}, slices.Concat(pkt[255:], pkt)}
	two := rawPage{segs: three.segs[:6], body: three.body[:1200]}
	// The first two pages of a packet that takes three, with lacing [255], [255] and [90].
	start := rawPage{0, granuleNone, []byte{255}, pkt[:255]}
	middle := rawPage{flagContinued, granuleNone, []byte{255}, pkt[255:510]}
	rows := []struct {
		name        string
		pages       []rawPage
		drop        int   // when not 0, pages[drop] is missing from the stream
		unsupported bool  // Length and both seeks fail with an error wrapping ErrSeekUnsupported
		length      int64 // otherwise, samples per channel Length reports and every seek from 0 yields
		decoded     int64 // samples per channel Read yields
	}{
		{
			name:    "non-negative position on an end page that completes nothing",
			pages:   []rawPage{three, {flagEOS, 2000, []byte{255}, pkt[:255]}},
			length:  3*960 - 312,
			decoded: 3*960 - 312,
		},
		{
			name:    "non-negative position on a page that completes nothing, before the end page",
			pages:   []rawPage{three, {0, 4000, []byte{255}, pkt[:255]}, rest},
			length:  5*960 - 312,
			decoded: 5*960 - 312,
		},
		{
			name:        "negative position on a page that completes nothing, before the end page",
			pages:       []rawPage{three, {0, -2, []byte{255}, pkt[:255]}, rest},
			unsupported: true,
			decoded:     5*960 - 312,
		},
		{
			// The end page completes two packets and has no position, so the
			// position of the page before it must not trim them.
			name:    "position on a page that completes a packet and starts another",
			pages:   []rawPage{three, {0, 4000, []byte{255, 255, 90, 255}, slices.Concat(pkt, pkt[:255])}, rest},
			length:  6*960 - 312,
			decoded: 6*960 - 312,
		},
		{
			// The page continues a packet when none is pending, so its bytes are a
			// skipped tail and no packet is queued, yet a lacing value ends on it.
			// rest is continued too, so only its last packet decodes, and its lack of
			// a position leaves that packet whole: the 3500 must not trim it.
			name:    "position on a continued page whose only lacing end closes a skipped tail",
			pages:   []rawPage{three, {flagContinued, 3500, []byte{50}, filled(50)}, rest},
			length:  4*960 - 312,
			decoded: 4*960 - 312,
		},
		{
			name:    "end page without segments at a lower position",
			pages:   []rawPage{three, {gran: 2000, flags: flagEOS}},
			length:  3*960 - 312,
			decoded: 3*960 - 312,
		},
		{
			name:    "short position on the last audio page, end page without segments",
			pages:   []rawPage{three, {0, 4500, two.segs, two.body}, {gran: granuleNone, flags: flagEOS}},
			length:  5*960 - 312,
			decoded: 5*960 - 312,
		},
		{
			name:    "trimmed end page, then a page without segments",
			pages:   []rawPage{three, {flagEOS, 4500, two.segs, two.body}, {gran: granuleNone}},
			length:  4500 - 312,
			decoded: 4500 - 312,
		},
		{
			name:        "position below -1 on an end page without segments",
			pages:       []rawPage{three, {gran: -5, flags: flagEOS}},
			unsupported: true,
			decoded:     3*960 - 312,
		},
		{
			name:    "position below -1 before the last page with a position",
			pages:   []rawPage{{0, 2 * 960, two.segs, two.body}, {gran: -5}, {0, 4 * 960, two.segs, two.body}, {gran: granuleNone, flags: flagEOS}},
			length:  4*960 - 312,
			decoded: 4*960 - 312,
		},
		{
			name:    "position below -1 on the last page, no end-of-stream flag",
			pages:   []rawPage{{0, 2 * 960, two.segs, two.body}, {0, 4 * 960, two.segs, two.body}, {gran: -5}},
			length:  4*960 - 312,
			decoded: 4*960 - 312,
		},
		{
			name:    "end page that ends a packet of 255 bytes",
			pages:   []rawPage{three, {flagEOS, 3500, []byte{255, 0}, pkt[:255]}},
			length:  3500 - 312,
			decoded: 3500 - 312,
		},
		{
			name:    "end page with only the closing zero of a packet of 255 bytes",
			pages:   []rawPage{three, {0, granuleNone, []byte{255}, pkt[:255]}, {flagContinued | flagEOS, 3500, []byte{0}, nil}},
			length:  3500 - 312,
			decoded: 3500 - 312,
		},
		{
			name:    "end page with an empty packet at a lower position",
			pages:   []rawPage{three, {flagEOS, 2000, []byte{0}, nil}},
			length:  3*960 - 312,
			decoded: 3*960 - 312,
		},
		{
			name:    "empty packet before audio",
			pages:   []rawPage{three, {0, 5 * 960, slices.Concat([]byte{0}, two.segs), two.body}, {gran: granuleNone, flags: flagEOS}},
			length:  5*960 - 312,
			decoded: 5*960 - 312,
		},
		{
			name:    "end page with a skipped tail, an empty packet and an unfinished one",
			pages:   []rawPage{three, {flagContinued | flagEOS, 2000, []byte{50, 0, 255}, filled(305)}},
			length:  3*960 - 312,
			decoded: 3*960 - 312,
		},
		{
			name:    "end page with a skipped tail and a packet",
			pages:   []rawPage{three, {flagContinued | flagEOS, 3500, []byte{50, 255, 255, 90}, slices.Concat(filled(50), pkt)}},
			length:  3500 - 312,
			decoded: 3500 - 312,
		},
		{
			// 200 is below the pre-skip, so as the final position it would be refused.
			name:    "end page that ends a packet whose middle page is missing",
			pages:   []rawPage{three, start, middle, {flagContinued | flagEOS, 200, []byte{90}, pkt[510:]}},
			drop:    2,
			length:  3*960 - 312,
			decoded: 3*960 - 312,
		},
		{
			name:    "end page that ends a packet whose first page is missing",
			pages:   []rawPage{three, start, middle, {flagContinued | flagEOS, 9000, []byte{90}, pkt[510:]}},
			drop:    1,
			length:  3*960 - 312,
			decoded: 3*960 - 312,
		},
		{
			name:    "end page that ends a packet of three pages, with one without segments between",
			pages:   []rawPage{three, start, {gran: granuleNone}, middle, {flagContinued | flagEOS, 3500, []byte{90}, pkt[510:]}},
			length:  3500 - 312,
			decoded: 3500 - 312,
		},
		{
			// The length is counted, here from the start and not from the first page's 5000.
			name:    "first audio page that ends only a skipped tail",
			pages:   []rawPage{{flagContinued, 5000, []byte{50}, filled(50)}, three, {gran: granuleNone, flags: flagEOS}},
			length:  3*960 - 312,
			decoded: 3*960 - 312,
		},
	}
	for _, row := range rows {
		t.Run(row.name, func(t *testing.T) {
			// limitStream with no packets writes the two header pages only.
			out := bytes.NewBuffer(limitStream(t, testHead(1, 312).marshal(), opusTags{vendor: "v"}.marshal(), nil, maxPageSegments, false))
			for i, pg := range row.pages {
				if len(pg.segs) == 0 {
					out.Write(emptyPage(pg.flags, pg.gran, 0x1234, uint32(2+i)))
				} else if err := writePage(out, pg.flags, pg.gran, 0x1234, uint32(2+i), pg.segs, pg.body); err != nil {
					t.Fatal(err)
				}
			}
			stream := out.Bytes()
			if row.drop > 0 {
				stream, _ = withoutPage(t, stream, func(_ *page, before int) bool { return before == row.drop })
			}
			if got := int64(len(streamingDecode(t, stream)) / 2); got != row.decoded {
				t.Fatalf("Read yields %d samples, want %d", got, row.decoded)
			}
			d := seekDecoder(t, stream)
			check := func(what string, n int64, err error) {
				t.Helper()
				if row.unsupported {
					if !errors.Is(err, ErrSeekUnsupported) {
						t.Fatalf("%s = %d, %v; want an error wrapping ErrSeekUnsupported", what, n, err)
					}
				} else if err != nil || n != row.length {
					t.Fatalf("%s = %d, %v; want %d", what, n, err, row.length)
				}
			}
			n, err := d.Length()
			check("Length", n, err)
			for _, seek := range []func(int64) (int64, error){d.SeekToSample, d.SeekToSampleExact} {
				if _, err := seek(0); err != nil || row.unsupported {
					check("seek", 0, err)
					continue
				}
				n := int64(len(readAll(t, d)) / 2)
				check("Read after the seek", n, nil)
			}
		})
	}
}

// TestSeekIgnoresGranuleOnPagesWithoutPacket pins that a page on which no packet
// completes is never a landing, whatever its granule field says (RFC 7845 section
// 4 and RFC 3533 require -1 there).
func TestSeekIgnoresGranuleOnPagesWithoutPacket(t *testing.T) {
	const (
		k         = 100000
		bogusGran = 20000
	)
	// The bogus position must lie at or below every landing bound (target minus
	// pre-roll) the test uses, or the page could never be chosen and the test would
	// pass without exercising the rule.
	if bogusGran-expectedPreSkip > k-5000-seekPreRoll {
		t.Fatalf("bogus granule %d lies above the smallest landing bound %d; lower it", bogusGran-expectedPreSkip, k-5000-seekPreRoll)
	}
	pcm := make([]int16, 3*48000)
	rng := rand.New(rand.NewPCG(8, 9))
	for i := range pcm {
		pcm[i] = int16(rng.IntN(6001) - 3000)
	}
	pcm[k] = 32767
	base := encodeOgg(t, Config{SampleRate: 48000, Channels: 1, Bitrate: 510000}, pcm)
	stream := repage(t, base, &repageOpts{maxSegs: 1, bogusGran: bogusGran})
	d := seekDecoder(t, stream)
	length, err := d.Length()
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range []int{0, 100, 5000} {
		target := int64(k - m)
		if _, err := d.SeekToSample(target); err != nil {
			t.Fatal(err)
		}
		out := bytesToInt16s(readAll(t, d))
		if int64(len(out)) != length-target || peakIndex(out, 1) != m {
			t.Fatalf("m=%d: %d samples (want %d), peak %d", m, len(out), length-target, peakIndex(out, 1))
		}
	}
}

// smallPage returns one valid encoded page carrying a 10-byte packet.
func smallPage(t *testing.T, serial uint32) []byte {
	t.Helper()
	var b bytes.Buffer
	if err := writePage(&b, 0, 960, serial, 3, []byte{10}, make([]byte, 10)); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

// fakeCaptures returns n bytes of zeros with an "OggS" every 997 bytes, so every
// scan sees many candidates that are not pages.
func fakeCaptures(n int) []byte {
	b := make([]byte, n)
	for i := 0; i+4 <= n; i += 997 {
		copy(b[i:], "OggS")
	}
	return b
}

// TestScannerFindsPagesAmongJunk pins the scan primitives across window edges: a
// page that straddles the edge of a scan window is found whole, junk that looks
// like page starts is skipped, and bounds limit start offsets only.
func TestScannerFindsPagesAmongJunk(t *testing.T) {
	page := smallPage(t, 7)
	size := 5 * scanWindow
	for _, anchor := range []int{0, scanWindow, 2 * scanWindow, 3 * scanWindow, size - scanWindow} {
		for delta := -200; delta <= 200; delta += 37 {
			at := anchor + delta
			if at < 0 || at+len(page) > size {
				continue
			}
			buf := fakeCaptures(size)
			copy(buf[at:], page)
			sc := &pageScanner{rs: bytes.NewReader(buf)}

			got, ok, err := sc.findForward(0, int64(size))
			if err != nil || !ok || got.off != int64(at) || got.end != int64(at+len(page)) || got.serial != 7 {
				t.Fatalf("at %d: findForward = %+v, %v, %v", at, got, ok, err)
			}
			if _, ok, _ := sc.findForward(0, int64(at)); ok {
				t.Fatalf("at %d: findForward found a page that starts at the exclusive bound", at)
			}
			if _, ok, _ := sc.findForward(int64(at)+1, int64(size)); ok {
				t.Fatalf("at %d: findForward found a page after skipping past it", at)
			}
			got, ok, err = sc.findBackward(0, int64(size))
			if err != nil || !ok || got.off != int64(at) {
				t.Fatalf("at %d: findBackward = %+v, %v, %v", at, got, ok, err)
			}
			if _, ok, _ := sc.findBackward(0, int64(at+len(page)-1)); ok {
				t.Fatalf("at %d: findBackward returned a page that ends past the bound", at)
			}
			if _, ok, _ := sc.findBackward(int64(at)+1, int64(size)); ok {
				t.Fatalf("at %d: findBackward returned a page that starts before the floor", at)
			}
			if _, ok, _ := sc.pageAt(int64(at) + 1); ok {
				t.Fatalf("at %d: pageAt accepted an offset inside a page", at)
			}
			if p, ok, _ := sc.pageAt(int64(at)); !ok || p.serial != 7 {
				t.Fatalf("at %d: pageAt = %+v, %v", at, p, ok)
			}
		}
	}
	// No page at all.
	sc := &pageScanner{rs: bytes.NewReader(fakeCaptures(3 * scanWindow))}
	if _, ok, err := sc.findForward(0, int64(3*scanWindow)); ok || err != nil {
		t.Fatalf("findForward on junk = %v, %v", ok, err)
	}
	if _, ok, err := sc.findBackward(0, int64(3*scanWindow)); ok || err != nil {
		t.Fatalf("findBackward on junk = %v, %v", ok, err)
	}
}

// TestSeekLongTrailingJunk pins that Length and a seek see through trailing junk
// several windows long that is full of fake page starts.
func TestSeekLongTrailingJunk(t *testing.T) {
	base := repage(t, seekFixture(t, 1, 20, 2*48000, 64000), &repageOpts{maxSegs: 3})
	want := streamingDecode(t, base)
	stream := append(bytes.Clone(base), fakeCaptures(4*scanWindow)...)
	d := seekDecoder(t, stream)
	length, err := d.Length()
	if err != nil || length != int64(len(want)/2) {
		t.Fatalf("Length = %d, %v; want %d", length, err, len(want)/2)
	}
	if got, err := d.SeekToSample(length - 10); err != nil || got != length-10 {
		t.Fatalf("SeekToSample = %d, %v", got, err)
	}
	if rest := readAll(t, d); len(rest) != 20 {
		t.Fatalf("drained %d bytes, want 20", len(rest))
	}
}

// TestSeekOverClaimingGranules pins the landing at end when the stream's final
// granule promises more samples than the packets decode to.
func TestSeekOverClaimingGranules(t *testing.T) {
	base := seekFixture(t, 1, 20, 2*48000, 64000)
	claimed := int64(len(streamingDecode(t, base))/2) + 20000
	stream := repage(t, base, &repageOpts{maxSegs: 3, trimFinal: -20000})
	actual := int64(len(streamingDecode(t, stream)) / 2) // the packets decode to less than the granule claims
	d := seekDecoder(t, stream)
	length, err := d.Length()
	if err != nil || length != claimed || actual >= claimed {
		t.Fatalf("Length = %d, %v; want %d (decodable %d)", length, err, claimed, actual)
	}
	got, err := d.SeekToSample(length - 10)
	if err != nil || got != actual {
		t.Fatalf("SeekToSample = %d, %v; want the decodable end %d", got, err, actual)
	}
	if _, err := d.Read(make([]byte, 8)); !errors.Is(err, io.EOF) {
		t.Fatalf("Read after seeking to the decodable end = %v, want io.EOF", err)
	}
	d = seekDecoder(t, stream)
	got, err = d.SeekToSampleExact(length - 10)
	if err != nil || got != actual {
		t.Fatalf("SeekToSampleExact = %d, %v; want the decodable end %d", got, err, actual)
	}
	if _, err := d.Read(make([]byte, 8)); !errors.Is(err, io.EOF) {
		t.Fatalf("Read after exact seeking to the decodable end = %v, want io.EOF", err)
	}
}

// TestLengthHeaderOnlyAndTruncated covers streams with no audio page to measure.
func TestLengthHeaderOnlyAndTruncated(t *testing.T) {
	var hdr bytes.Buffer
	writeContainer(t, &hdr, testHead(1, 312), opusTags{vendor: "v"}, nil, 960, 0)
	d := seekDecoder(t, hdr.Bytes())
	if l, err := d.Length(); err != nil || l != 0 {
		t.Fatalf("header-only Length = %d, %v; want 0", l, err)
	}
	if got, err := d.SeekToSample(5); err != nil || got != 0 {
		t.Fatalf("header-only SeekToSample = %d, %v; want 0", got, err)
	}

	full := seekFixture(t, 1, 20, 48000, 64000)
	d2 := seekDecoder(t, full)
	if d2.idx.audioStart <= 0 {
		t.Fatal("audio start not recorded")
	}
	cut := full[:d2.idx.audioStart+10] // header pages plus a fragment of the first audio page
	d3 := seekDecoder(t, cut)
	for range 2 {
		if _, err := d3.Length(); err == nil || errors.Is(err, ErrSeekUnsupported) {
			t.Fatalf("truncated Length err = %v, want a non-nil error other than ErrSeekUnsupported", err)
		}
	}
}

// TestLengthRejectsBadFirstAudioPage covers a first audio page without a granule
// and one with a corrupt CRC.
func TestLengthRejectsBadFirstAudioPage(t *testing.T) {
	base := seekFixture(t, 1, 20, 48000, 64000)
	stream := repage(t, base, &repageOpts{maxSegs: 3, firstNone: true})
	d := seekDecoder(t, stream)
	if _, err := d.Length(); err == nil || errors.Is(err, ErrSeekUnsupported) || !strings.Contains(err.Error(), "no granule") {
		t.Fatalf("Length err = %v, want a no-granule error", err)
	}

	stream = repage(t, base, &repageOpts{maxSegs: 3})
	d = seekDecoder(t, stream)
	corrupt := bytes.Clone(stream)
	corrupt[d.idx.audioStart+pageHeaderFixedLen+5] ^= 0xff
	d = seekDecoder(t, corrupt)
	if _, err := d.Length(); err == nil || !strings.Contains(err.Error(), "CRC") {
		t.Fatalf("Length err = %v, want a CRC error", err)
	}
}

// TestLengthWithNothingToMeasure covers streams in which no audio page carries a
// usable granule position, or no packet completes that the reader returns. The
// first audio page is checked before anything is measured, so a stream whose pages
// lack a position gets that page's error, and only a stream in which nothing
// completes has length 0. Length is called twice, since a rejection is cached. Read
// decodes a stream whose end-of-stream page lacks a position without an end trim,
// whatever the header pages carry, also when an audio packet ends on the OpusTags
// page.
func TestLengthWithNothingToMeasure(t *testing.T) {
	_, pkts := readContainer(t, bytes.NewReader(seekFixture(t, 1, 20, 48000, 64000)))
	head, tags := testHead(1, 312).marshal(), opusTags{vendor: "v"}.marshal()
	// Lacing [255 255] then [90]: without its second page the packet never ends.
	whole := limitStream(t, head, tags, [][]byte{filled(600)}, 2, false)
	noPacket, _ := withoutPage(t, whole, func(_ *page, before int) bool { return before == 1 })
	// Lacing [255 255], [90 255], [255 90]: from the third page on, the only packet
	// that completes is the second one, whose start the cut removed, so the reader
	// drops it.
	whole = limitStream(t, head, tags, [][]byte{filled(600), filled(600)}, 2, true)
	fragmentOnly, _ := croppedAt(t, whole, func(_ *page, before int) bool { return before == 2 })
	headers := limitStream(t, head, tags, nil, maxPageSegments, false)
	// onTags writes granule on the OpusTags page and no position on the end-of-stream
	// page after it. Each page has at most segs lacing values, so the audio starts on
	// the OpusTags page when segs is above 1.
	onTags := func(granule int64, segs int, audio ...[]byte) []byte {
		p := &pager{t: t, serial: 0x1234, max: segs, bogus: granule}
		p.add(head, 0)
		p.flush(false)
		p.add(tags, granuleNone)
		for _, pkt := range audio {
			p.add(pkt, granuleNone)
		}
		p.flush(true)
		return p.out.Bytes()
	}

	rows := []struct {
		name        string
		stream      []byte
		errText     string // Length fails with an error containing it that does not wrap ErrSeekUnsupported
		unsupported bool   // Length fails with an error wrapping ErrSeekUnsupported
		decoded     int64  // samples per channel Read yields
	}{
		{
			name:    "no granule position on any page",
			stream:  hostileStream(t, pkts, []hostilePage{{5, granuleNone}}, 312, false),
			errText: "no granule position",
			decoded: 5*960 - 312,
		},
		{
			// The first page passes its check (a negative position is allowed with
			// the end-of-stream flag) and Read stops there, but no page carries a
			// position to measure from.
			name:        "negative position on an end-of-stream first page",
			stream:      hostileChain(t, pkts, []hostilePage{{3, -5}, {2, granuleNone}}, 312, 0),
			unsupported: true,
			decoded:     3*960 - 312,
		},
		{
			name:    "header pages at 0, no pre-skip",
			stream:  hostileStream(t, pkts, []hostilePage{{3, granuleNone}}, 0, true),
			errText: "no granule position",
			decoded: 3 * 960,
		},
		{name: "OpusTags page above 0", stream: onTags(812, 1, filled(100)), errText: "no granule position", decoded: 960 - 312},
		{name: "audio only starts on the OpusTags page", stream: onTags(812, 2, filled(600)), unsupported: true, decoded: 960 - 312},
		{name: "audio ends on the OpusTags page", stream: onTags(960, 2, filled(100), filled(100), filled(100)), unsupported: true, decoded: 3*960 - 312},
		{name: "no packet completes", stream: noPacket},
		{name: "position 0 on the only page, no pre-skip", stream: hostileStream(t, pkts, []hostilePage{{3, 0}}, 0, true)},
		{name: "end page without segments before the audio", stream: slices.Concat(headers, emptyPage(flagEOS, 0, 0x1234, 2), whole[len(headers):])},
		{name: "only a dropped fragment completes", stream: fragmentOnly},
	}
	for _, row := range rows {
		t.Run(row.name, func(t *testing.T) {
			if got := int64(len(streamingDecode(t, row.stream)) / 2); got != row.decoded {
				t.Fatalf("Read yields %d samples, want %d", got, row.decoded)
			}
			d := seekDecoder(t, row.stream)
			check := func(what string, n int64, err error) {
				t.Helper()
				switch {
				case row.unsupported:
					if !errors.Is(err, ErrSeekUnsupported) {
						t.Fatalf("%s = %d, %v; want an error wrapping ErrSeekUnsupported", what, n, err)
					}
				case row.errText != "":
					if err == nil || errors.Is(err, ErrSeekUnsupported) || !strings.Contains(err.Error(), row.errText) {
						t.Fatalf("%s = %d, %v; want a %q error", what, n, err, row.errText)
					}
				case err != nil || n != 0:
					t.Fatalf("%s = %d, %v; want 0", what, n, err)
				}
			}
			for range 2 {
				n, err := d.Length()
				check("Length", n, err)
			}
			for _, seek := range []struct {
				name string
				fn   func(int64) (int64, error)
			}{{"SeekToSample(0)", d.SeekToSample}, {"SeekToSampleExact(0)", d.SeekToSampleExact}} {
				n, err := seek.fn(0)
				check(seek.name, n, err)
				if err == nil {
					if rest := readAll(t, d); len(rest) != 0 {
						t.Fatalf("Read after %s yields %d bytes, want none", seek.name, len(rest))
					}
				}
			}
		})
	}
}

// TestSeekThroughDamagedMiddle pins that a corrupt page or a foreign page inside
// the stream makes a seek past it fail with a latched error, as sequential decoding
// does at the same page, while Length still reports the whole stream.
func TestSeekThroughDamagedMiddle(t *testing.T) {
	base := repage(t, seekFixture(t, 1, 20, 3*48000, 64000), &repageOpts{maxSegs: 3})
	offs, _, _ := pageMetaOf(t, base)
	mid := offs[len(offs)/2]
	pageLen := offs[len(offs)/2+1] - mid

	corrupt := bytes.Clone(base)
	corrupt[mid+pageLen-2] ^= 0xff

	var foreign bytes.Buffer
	foreign.Write(base[:mid])
	if err := writePage(&foreign, 0, 5, 99, 0, []byte{4}, make([]byte, 4)); err != nil {
		t.Fatal(err)
	}
	foreign.Write(base[mid:])

	// With one lacing value a page, the end page only ends a packet begun on an
	// earlier page. Read never gets there past the damage right before it, and Length
	// still trusts the end page's position.
	split := repage(t, seekFixture(t, 1, 20, 3*48000, 128000), &repageOpts{maxSegs: 1})
	offs, _, _ = pageMetaOf(t, split)
	end := offs[len(offs)-1]
	if pg, _, err := parsePage(split[end:]); err != nil || !pg.tailOnly() {
		t.Fatalf("the end page (%v) does not only end a packet", err)
	}
	splitCorrupt := bytes.Clone(split)
	splitCorrupt[end-2] ^= 0xff
	splitForeign := slices.Concat(split[:end], emptyPage(0, 5, 99, 0), split[end:])
	want := int64(len(streamingDecode(t, base)) / 2)

	for name, stream := range map[string][]byte{
		"corrupt page": corrupt, "foreign page": foreign.Bytes(),
		"corrupt page before the end of a packet": splitCorrupt, "foreign page before the end of a packet": splitForeign,
	} {
		t.Run(name, func(t *testing.T) {
			d := seekDecoder(t, stream)
			length, err := d.Length()
			if err != nil || length != want {
				t.Fatalf("Length = %d, %v; want %d", length, err, want)
			}
			if _, err := d.SeekToSample(length - 100); err == nil {
				t.Fatal("SeekToSample succeeded across a damaged page")
			}
			if _, err := d.Read(make([]byte, 8)); err == nil {
				t.Fatal("Read after the failed seek returned no error")
			}
			if _, err := d.SeekToSample(0); err != nil {
				t.Fatalf("recovering SeekToSample(0): %v", err)
			}
		})
	}
}

// TestLengthIOErrorsAreNotCached fails every source operation of the first Length
// call in turn. Each failure surfaces, and a later call measures correctly.
func TestLengthIOErrorsAreNotCached(t *testing.T) {
	// The end page only ends a skipped tail, at a position that would give another
	// length, and the page before the tail is further back than one scan window.
	tail := bytes.NewBuffer(limitStream(t, testHead(1, 312).marshal(), opusTags{vendor: "v"}.marshal(), slices.Repeat([][]byte{filled(600)}, 3), maxPageSegments, false))
	const tailPages = scanWindow/maxPageBodyLen + 1
	for i := range tailPages {
		if err := writePage(tail, flagContinued, granuleNone, 0x1234, uint32(3+i), bytes.Repeat([]byte{maxSegmentLen}, maxPageSegments), make([]byte, maxPageBodyLen)); err != nil {
			t.Fatal(err)
		}
	}
	if err := writePage(tail, flagContinued|flagEOS, 9000, 0x1234, 3+tailPages, []byte{50}, filled(50)); err != nil {
		t.Fatal(err)
	}
	cases := map[string][]byte{
		"plain":                             repage(t, seekFixture(t, 1, 20, 2*48000, 64000), &repageOpts{maxSegs: 3}),
		"chained":                           append(repage(t, seekFixture(t, 1, 20, 4800, 64000), &repageOpts{maxSegs: 3, serial: 1}), repage(t, seekFixture(t, 1, 20, 6*48000, 510000), &repageOpts{maxSegs: 3, serial: 2})...),
		"end page with a long skipped tail": tail.Bytes(),
	}
	for name, stream := range cases {
		t.Run(name, func(t *testing.T) {
			want := int64(len(streamingDecode(t, stream)) / 2)
			failed := 0
			for failAt := 0; ; failAt++ {
				if failAt > 200 {
					t.Fatal("Length never completed")
				}
				src := newFlaky(stream)
				d, err := NewDecoder(src)
				if err != nil {
					t.Fatal(err)
				}
				src.armed, src.failAt = true, failAt
				l, err := d.Length()
				if err == nil {
					if l != want {
						t.Fatalf("Length = %d, want %d", l, want)
					}
					if src.ops > failAt {
						t.Fatalf("Length succeeded although operation %d failed", failAt)
					}
					break
				}
				failed++
				if !errors.Is(err, errInjected) {
					t.Fatalf("failAt %d: err = %v, want the injected error", failAt, err)
				}
				src.armed = false
				if l, err := d.Length(); err != nil || l != want {
					t.Fatalf("failAt %d: retry Length = %d, %v; want %d", failAt, l, err, want)
				}
			}
			if failed == 0 {
				t.Fatal("no operation was failed; the injection is vacuous")
			}
		})
	}
}

// TestSeekRewindSeekFailure keeps the rewind path honest when the source cannot
// seek back to its start.
func TestSeekRewindSeekFailure(t *testing.T) {
	stream := repage(t, seekFixture(t, 1, 20, 48000, 64000), &repageOpts{maxSegs: 3})
	src := newFlaky(stream)
	d, err := NewDecoder(src)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := d.Length(); err != nil {
		t.Fatal(err)
	}
	src.failAll = true
	if _, err := d.SeekToSample(10); !errors.Is(err, errInjected) {
		t.Fatalf("SeekToSample err = %v, want the injected error", err)
	}
	src.failAll = false
	if _, err := d.SeekToSample(0); err != nil {
		t.Fatalf("recovering SeekToSample: %v", err)
	}
}

// TestSeekToZeroFailsOnUnreadableFirstAudioPage pins that a restart at sample
// 0, which has nothing to decode inside the seek, still reads the source before
// returning: a read error at the first audio page fails the seek and is latched,
// as it is for a later target, instead of surfacing unlatched at the next Read.
func TestSeekToZeroFailsOnUnreadableFirstAudioPage(t *testing.T) {
	stream := seekFixture(t, 1, 20, 48000, 64000)
	for _, exact := range []bool{false, true} {
		src := newFlaky(stream)
		d, err := NewDecoder(src)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := d.Length(); err != nil {
			t.Fatal(err)
		}
		// A read moves the decoder past sample 0, so the exact seek restarts too.
		if _, err := io.ReadFull(d, make([]byte, 1000)); err != nil {
			t.Fatal(err)
		}
		seek := d.SeekToSample
		if exact {
			seek = d.SeekToSampleExact
		}
		src.armed, src.failAt = true, 1 // the Seek succeeds, the first Read after it fails
		if _, err := seek(0); !errors.Is(err, errInjected) {
			t.Fatalf("exact %v: seek to 0 = %v, want the injected read error", exact, err)
		}
		src.armed = false
		if _, err := d.Read(make([]byte, 8)); !errors.Is(err, errInjected) {
			t.Fatalf("exact %v: Read after the failed seek = %v, want the latched error", exact, err)
		}
	}
}

// TestReadWriteToReturnLatchedError pins that WriteTo, like Read, refuses to run
// on a decoder whose seek failed.
func TestReadWriteToReturnLatchedError(t *testing.T) {
	stream := repage(t, seekFixture(t, 1, 20, 48000, 64000), &repageOpts{maxSegs: 3})
	src := newFlaky(stream)
	d, err := NewDecoder(src)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := d.Length(); err != nil {
		t.Fatal(err)
	}
	src.failAll = true
	if _, err := d.SeekToSample(0); err == nil {
		t.Fatal("seek succeeded")
	}
	src.failAll = false
	if n, err := d.WriteTo(io.Discard); !errors.Is(err, errInjected) || n != 0 {
		t.Fatalf("WriteTo = %d, %v; want 0 and the latched error", n, err)
	}
}

func TestPacketSamples48kRejectsEmptyPacket(t *testing.T) {
	if _, err := packetSamples48k(nil); err == nil {
		t.Fatal("packetSamples48k accepted an empty packet")
	}
	if n, err := packetSamples48k([]byte{0xFC, 0, 0}); err != nil || n != 960 {
		t.Fatalf("packetSamples48k(20 ms CELT) = %d, %v; want 960", n, err)
	}
}

// TestLengthRejectsGranuleBelowPreSkip pins that a final granule below the pre-skip
// is refused: sequential decoding keeps every decoded sample of such a stream (a
// negative end-trim limit never trims), so no Length can match it.
func TestLengthRejectsGranuleBelowPreSkip(t *testing.T) {
	base := seekFixture(t, 1, 20, 4800, 64000)
	cr, _ := readContainer(t, bytes.NewReader(base))
	stream := repage(t, base, &repageOpts{maxSegs: 255, trimFinal: cr.finalGranule - 200})
	want := streamingDecode(t, stream)
	if len(want) == 0 {
		t.Fatal("sequential decoding yields nothing; the fixture would not show the mismatch")
	}
	d := seekDecoder(t, stream)
	for range 2 {
		if _, err := d.Length(); !errors.Is(err, ErrSeekUnsupported) {
			t.Fatalf("Length err = %v, want ErrSeekUnsupported", err)
		}
		if _, err := d.SeekToSample(0); !errors.Is(err, ErrSeekUnsupported) {
			t.Fatalf("SeekToSample err = %v, want ErrSeekUnsupported", err)
		}
	}
	if got := readAll(t, d); !bytes.Equal(got, want) {
		t.Fatal("failed Length/SeekToSample changed the sequential output")
	}
}

// TestScannerWindowEdges pins two window-edge cases: a page whose capture pattern
// straddles the end of a full window is still found by findForward, including when
// the bound is exactly the window length, and findBackward does not stop at the end
// of a window left in the cache by an earlier call.
func TestScannerWindowEdges(t *testing.T) {
	page := smallPage(t, 7)
	size := 4 * scanWindow

	for _, at := range []int{scanWindow - 3, scanWindow - 2, scanWindow - 1} {
		buf := make([]byte, size) // no fake captures: they would let the scan re-anchor near the edge
		copy(buf[at:], page)
		for _, bound := range []int64{int64(scanWindow), int64(size)} {
			sc := &pageScanner{rs: bytes.NewReader(buf)}
			got, ok, err := sc.findForward(0, bound)
			if err != nil || !ok || got.off != int64(at) {
				t.Fatalf("page at %d, bound %d: findForward = %+v, %v, %v", at, bound, got, ok, err)
			}
		}
	}

	// Warm the cache with a window that ends before the span findBackward reads.
	buf := make([]byte, size)       // no fake captures: they would let the scan re-anchor near the edge
	at := size - scanWindow/4 - 100 // past the end of the cached window [2.5W, 3.5W)
	copy(buf[at:], page)
	sc := &pageScanner{rs: bytes.NewReader(buf)}
	if _, err := sc.window(int64(2*scanWindow + scanWindow/2)); err != nil {
		t.Fatal(err)
	}
	got, ok, err := sc.findBackward(0, int64(size))
	if err != nil || !ok || got.off != int64(at) {
		t.Fatalf("findBackward after a warm cache = %+v, %v, %v; want the page at %d", got, ok, err, at)
	}
}

// TestSeekLeavesAtLeastPreRoll pins the pre-roll against the literal 61440: the page
// SeekToSample lands on (the last source seek it issues, since decoding only reads)
// is the last page whose first new sample lies at most 61440 samples before the
// target, found here by walking every page of a small-page stream.
func TestSeekLeavesAtLeastPreRoll(t *testing.T) {
	stream := repage(t, seekFixture(t, 1, 20, 6*48000, 128000), &repageOpts{maxSegs: 1})
	offs, grans, _ := pageMetaOf(t, stream)
	src := newFlaky(stream)
	d, err := NewDecoder(src)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := d.Length(); err != nil {
		t.Fatal(err)
	}
	// Targets on and next to the page grid: a target whose n-61440 equals a page's
	// first new sample must land on that page, and one sample earlier on the page
	// before it.
	targets := make([]int64, 0, 12)
	targets = append(targets, 30000, 61439, 61440, 61441, 62400, 100001, 200000, 250000)
	for _, i := range []int{20, 100} {
		pos := grans[i] - expectedPreSkip
		targets = append(targets, pos+61440, pos+61440-1, pos+61440+1)
	}
	for _, n := range targets {
		src.startSeek = nil
		if _, err := d.SeekToSample(n); err != nil {
			t.Fatal(err)
		}
		want := int64(-1)
		for i, off := range offs {
			pg, _, err := parsePage(stream[off:])
			if err != nil {
				t.Fatal(err)
			}
			pos := grans[i] - expectedPreSkip
			if grans[i] >= 0 && pg.completesPacket() && pos >= 0 && pos <= n-61440 {
				want = int64(off)
			}
		}
		if want < 0 {
			// No page is far enough back: the decoder restarts at the first audio page.
			if got := src.startSeek[len(src.startSeek)-1]; got != d.idx.audioStart {
				t.Fatalf("n=%d: no landing page exists but the last seek was to %d, want the first audio page (%d)", n, got, d.idx.audioStart)
			}
			continue
		}
		if got := src.startSeek[len(src.startSeek)-1]; got != want {
			t.Fatalf("n=%d: landed at offset %d, want %d (last page at least 61440 samples before the target)", n, got, want)
		}
	}
}

// TestLengthReadsOnlyTheTail pins that Length measures a large stream by reading
// the tail, not the whole source.
func TestLengthReadsOnlyTheTail(t *testing.T) {
	stream := seekFixture(t, 1, 20, 24*48000, 510000)
	if len(stream) < 8*scanWindow {
		t.Fatalf("stream is %d bytes; the test needs more than 8 scan windows (%d)", len(stream), 8*scanWindow)
	}
	// A page after the audio without a packet makes Length count from the page before
	// the last audio page.
	emptyEnd := repage(t, stream, &repageOpts{noEOS: true, eosEmpty: true})
	for _, row := range []struct {
		name    string
		stream  []byte
		windows int
	}{{"audio on the end page", stream, 2}, {"end page without segments", emptyEnd, 3}} {
		src := newFlaky(row.stream)
		d, err := NewDecoder(src)
		if err != nil {
			t.Fatal(err)
		}
		src.bytesRead = 0
		if _, err := d.Length(); err != nil {
			t.Fatal(err)
		}
		if limit := row.windows * scanWindow; src.bytesRead > limit {
			t.Fatalf("%s: Length read %d bytes of a %d byte stream, want at most %d", row.name, src.bytesRead, len(row.stream), limit)
		}
	}
}

// TestLengthReadsSmallTrailingPagesOnce pins that a long run of tiny pages after
// the audio does not make Length read the source once per page: the backward scan
// steps over the pages it already holds.
func TestLengthReadsSmallTrailingPagesOnce(t *testing.T) {
	base := repage(t, seekFixture(t, 1, 20, 48000, 64000), &repageOpts{maxSegs: 3, noEOS: true})
	want := int64(len(streamingDecode(t, base)) / 2)
	offs, _, serials := pageMetaOf(t, base)
	for _, row := range []struct {
		name string
		add  func(b *bytes.Buffer, seq uint32) error
	}{
		{"without segments", func(b *bytes.Buffer, seq uint32) error {
			_, err := b.Write(emptyPage(0, granuleNone, serials[0], seq))
			return err
		}},
		{"with an empty packet", func(b *bytes.Buffer, seq uint32) error {
			return writePage(b, 0, granuleNone, serials[0], seq, []byte{0}, nil)
		}},
		{"that end a skipped tail at a position", func(b *bytes.Buffer, seq uint32) error {
			return writePage(b, flagContinued, 7000, serials[0], seq, []byte{1}, []byte{0})
		}},
	} {
		t.Run(row.name, func(t *testing.T) {
			var tail bytes.Buffer
			for i := range 40000 {
				if err := row.add(&tail, uint32(len(offs)+i)); err != nil {
					t.Fatal(err)
				}
			}
			stream := slices.Concat(base, tail.Bytes())
			src := newFlaky(stream)
			d, err := NewDecoder(src)
			if err != nil {
				t.Fatal(err)
			}
			src.bytesRead = 0
			if n, err := d.Length(); err != nil || n != want {
				t.Fatalf("Length = %d, %v; want %d", n, err, want)
			}
			// The backward scan and the count of the packets each pass over the tail.
			if limit := 2*len(stream) + 4*scanWindow; src.bytesRead > limit {
				t.Fatalf("Length read %d bytes of a %d byte stream, want at most %d", src.bytesRead, len(stream), limit)
			}
		})
	}
}

// TestFindBackwardIgnoresTheCache compares findBackward with the page list of a
// source that mixes tiny pages, pages of the largest size and junk, for bounds on
// and next to every page edge, starting without a cached window and with one at
// every half page length.
func TestFindBackwardIgnoresTheCache(t *testing.T) {
	var src []byte
	var pages []pageRef
	add := func(pg []byte) {
		pages = append(pages, pageRef{off: int64(len(src)), end: int64(len(src) + len(pg))})
		src = append(src, pg...)
	}
	var big bytes.Buffer
	if err := writePage(&big, 0, 960, 7, 3, bytes.Repeat([]byte{maxSegmentLen}, maxPageSegments), make([]byte, maxPageBodyLen)); err != nil {
		t.Fatal(err)
	}
	tiny := func() { add(smallPage(t, 7)) }
	largest := func() { add(big.Bytes()) }
	tiny()
	largest()
	tiny()
	tiny()
	largest()
	src = append(src, fakeCaptures(3*scanWindow)...) // longer than a window without a page
	tiny()
	largest()
	src = append(src, fakeCaptures(5000)...)
	tiny()
	largest()
	largest()
	tiny()

	size := int64(len(src))
	floors := []int64{1, pages[5].off}
	ends := make([]int64, 0, 4+5*len(pages))
	// The last of these puts the first window one byte into a page of the largest
	// size, so the next window has to reach exactly to that page's end.
	ends = append(ends, size, pages[4].end+scanWindow, pages[4].end+2*scanWindow, pages[4].off+1+scanWindow)
	for _, p := range pages {
		ends = append(ends, p.off, p.off+1, p.end-1, p.end, p.end+1)
	}
	slices.Sort(ends)
	ends = slices.Compact(ends) // adjacent pages share edges
	sc := &pageScanner{rs: bytes.NewReader(src)}
	for _, floor := range floors {
		for _, end := range ends {
			if end > size {
				continue
			}
			var want pageRef
			found := false
			for _, p := range pages {
				if p.off >= floor && p.end <= end {
					want, found = p, true
				}
			}
			for at := int64(-maxPageLen / 2); at < size; at += maxPageLen / 2 {
				sc.valid = false
				if at >= 0 {
					if _, err := sc.window(at); err != nil {
						t.Fatal(err)
					}
				}
				got, ok, err := sc.findBackward(floor, end)
				if err != nil || ok != found || got.off != want.off || got.end != want.end {
					t.Fatalf("floor %d, end %d, window cached at %d: page [%d, %d), %v, %v; want [%d, %d), %v",
						floor, end, at, got.off, got.end, ok, err, want.off, want.end, found)
				}
			}
		}
	}
}

// TestSeekStreamWithoutEOSPage covers streams that end without an end-of-stream
// page. Sequential decoding never trims them, so Length and seeking must report and
// yield the decoded total, both when the last granule agrees with the samples (an
// unclosed but well-formed stream) and when it is smaller (malformed but decodable).
func TestSeekStreamWithoutEOSPage(t *testing.T) {
	base := seekFixture(t, 2, 20, 3*48000+123, 96000)
	for name, o := range map[string]*repageOpts{
		"well-formed":        {maxSegs: 3, noEOS: true},
		"well-formed 1 seg":  {maxSegs: 1, noEOS: true},
		"short last granule": {maxSegs: 3, noEOS: true, trimFinal: 700},
		"well-formed big":    {maxSegs: 255, noEOS: true, trimFinal: 0},
	} {
		t.Run(name, func(t *testing.T) {
			stream := repage(t, base, o)
			want := streamingDecode(t, stream)
			total := int64(len(want) / 4)
			d := seekDecoder(t, stream)
			length, err := d.Length()
			if err != nil || length != total {
				t.Fatalf("Length = %d, %v; want the sequential count %d", length, err, total)
			}
			if _, err := d.SeekToSample(0); err != nil {
				t.Fatal(err)
			}
			if got := readAll(t, d); !bytes.Equal(got, want) {
				t.Fatalf("seek to 0 output differs from sequential decode: %d bytes, want %d", len(got), len(want))
			}
			for _, back := range []int64{1, 960, 5000, 60000} {
				n := total - back
				if _, err := d.SeekToSample(n); err != nil {
					t.Fatal(err)
				}
				if rest := readAll(t, d); int64(len(rest)) != back*4 {
					t.Fatalf("seek to Length-%d drained %d bytes, want %d", back, len(rest), back*4)
				}
			}
		})
	}
}
