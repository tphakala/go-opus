package oggopus

import (
	"bufio"
	"bytes"
	"errors"
	"fmt"
	"io"
	"runtime"
	"sync"
	"testing"
	"weak"

	"github.com/tphakala/go-opus/opus"
)

// streamingDecode returns exactly what the streaming decoder yields for stream,
// the reference the one-shot must match (Opus is lossy but deterministic, so the
// same stream always decodes to the same bytes).
func streamingDecode(t *testing.T, stream []byte) []byte {
	t.Helper()
	d, err := NewDecoder(bytes.NewReader(stream))
	if err != nil {
		t.Fatalf("NewDecoder: %v", err)
	}
	var buf bytes.Buffer
	if _, err := io.Copy(&buf, d); err != nil {
		t.Fatalf("streaming decode: %v", err)
	}
	return buf.Bytes()
}

func TestDecodeInterleavedMatchesStreaming(t *testing.T) {
	cfg := Config{SampleRate: 48000, Channels: 2, Bitrate: 96000}
	stream := encodeOgg(t, cfg, tone(48000, cfg.Channels, 440, 48000))
	want := streamingDecode(t, stream)

	got, info, err := DecodeInterleaved(bytes.NewReader(stream))
	if err != nil {
		t.Fatalf("DecodeInterleaved: %v", err)
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("one-shot decode differs from streaming: got %d bytes, want %d", len(got), len(want))
	}
	if info.Channels != cfg.Channels || info.OutputSampleRate != OutputSampleRate {
		t.Errorf("info = %+v, want channels %d, rate %d", info, cfg.Channels, OutputSampleRate)
	}
}

func TestDecodeInterleavedLimit(t *testing.T) {
	cfg := Config{SampleRate: 48000, Channels: 2, Bitrate: 96000}
	stream := encodeOgg(t, cfg, tone(48000, cfg.Channels, 440, 48000))
	want := streamingDecode(t, stream)
	full := len(want)

	t.Run("below output fails", func(t *testing.T) {
		got, _, err := DecodeInterleavedLimit(bytes.NewReader(stream), full-1)
		if !errors.Is(err, ErrDecodeLimit) {
			t.Fatalf("err = %v, want ErrDecodeLimit", err)
		}
		if got != nil {
			t.Errorf("got %d bytes back on limit error, want nil", len(got))
		}
	})
	t.Run("exact output succeeds", func(t *testing.T) {
		got, _, err := DecodeInterleavedLimit(bytes.NewReader(stream), full)
		if err != nil {
			t.Fatalf("DecodeInterleavedLimit(exact): %v", err)
		}
		if !bytes.Equal(got, want) {
			t.Fatalf("exact-limit decode mismatch: got %d bytes, want %d", len(got), full)
		}
	})
	t.Run("non-positive is unbounded", func(t *testing.T) {
		got, _, err := DecodeInterleavedLimit(bytes.NewReader(stream), 0)
		if err != nil {
			t.Fatalf("DecodeInterleavedLimit(0): %v", err)
		}
		if !bytes.Equal(got, want) {
			t.Fatalf("unbounded decode mismatch: got %d bytes, want %d", len(got), full)
		}
	})
}

func TestDecodeInterleavedBadStream(t *testing.T) {
	got, _, err := DecodeInterleaved(bytes.NewReader([]byte("not an ogg opus stream at all")))
	if err == nil {
		t.Fatal("DecodeInterleaved on garbage: want error, got nil")
	}
	if errors.Is(err, ErrDecodeLimit) {
		t.Errorf("garbage input reported as ErrDecodeLimit: %v", err)
	}
	if got != nil {
		t.Errorf("got %d bytes back on error, want nil", len(got))
	}
}

// TestDecoderReset rebinds a decoder from one stream to another (including a
// different channel count) and checks the reset decode matches a fresh decode,
// and that a failed Reset leaves the decoder uninitialized rather than bound to
// the previous stream.
func TestDecoderReset(t *testing.T) {
	streamA := encodeOgg(t, Config{SampleRate: 48000, Channels: 1, Bitrate: 64000}, tone(24000, 1, 330, 48000))
	streamB := encodeOgg(t, Config{SampleRate: 48000, Channels: 2, Bitrate: 96000}, tone(24000, 2, 660, 48000))

	d, err := NewDecoder(bytes.NewReader(streamA))
	if err != nil {
		t.Fatalf("NewDecoder: %v", err)
	}
	if _, err := io.Copy(io.Discard, d); err != nil {
		t.Fatalf("drain A: %v", err)
	}
	br := d.br

	if err := d.Reset(bytes.NewReader(streamB)); err != nil {
		t.Fatalf("Reset: %v", err)
	}
	if d.Info().Channels != 2 {
		t.Errorf("after Reset Channels = %d, want 2", d.Info().Channels)
	}
	var got bytes.Buffer
	if _, err := io.Copy(&got, d); err != nil {
		t.Fatalf("decode B after Reset: %v", err)
	}
	if want := streamingDecode(t, streamB); !bytes.Equal(got.Bytes(), want) {
		t.Fatal("decode after Reset differs from a fresh decode of the same stream")
	}
	if d.br != br {
		t.Error("Reset replaced the source read buffer; it must be kept and re-pointed")
	}

	// Leg C: a one-segment-page layout of the mono stream, smaller than B in every
	// buffer. The page, packet and PCM buffers that B grew are reused, and none of
	// B's bytes may show through in C's output. The PCM backing array must survive
	// the Reset because C needs less than B left in it.
	pcmBuf := &d.pcmBuf[:1][0]
	streamC := repage(t, streamA, &repageOpts{maxSegs: 1})
	if err := d.Reset(bytes.NewReader(streamC)); err != nil {
		t.Fatalf("Reset to C: %v", err)
	}
	got.Reset()
	if _, err := io.Copy(&got, d); err != nil {
		t.Fatalf("decode C after Reset: %v", err)
	}
	if want := streamingDecode(t, streamC); !bytes.Equal(got.Bytes(), want) {
		t.Fatal("decode of the smaller stream C after Reset differs from a fresh decode")
	}
	if d.br != br {
		t.Error("Reset replaced the source read buffer; it must be kept and re-pointed")
	}
	if &d.pcmBuf[:1][0] != pcmBuf {
		t.Error("Reset reallocated the PCM buffer; it must be kept across streams")
	}

	// A failed Reset must leave the decoder uninitialized, not bound to stream B.
	if err := d.Reset(nil); err == nil {
		t.Error("Reset(nil): want error, got nil")
	}
	if info := d.Info(); info != (Info{}) {
		t.Errorf("Info after a failed Reset = %+v, want zero (not the previous stream's metadata)", info)
	}
	if _, err := io.Copy(io.Discard, d); err == nil {
		t.Error("Read after a failed Reset should error, not resume the old stream")
	}
}

// TestDecodeInterleavedReleasesSource pins that the one-shot leaves no reference
// to the caller's source in the Decoder it parks in decoderPool, on success and on
// every error exit. It calls decodeInterleaved with its own Decoder, reused across
// rows, so it inspects that Decoder and never the pool.
func TestDecodeInterleavedReleasesSource(t *testing.T) {
	mono := seekFixture(t, 1, 20, 48000, 64000)
	_, monoAudio := readContainer(t, bytes.NewReader(mono))
	oversize := filled(audioPacketLimit(testHead(1, 312)) + 1)
	tags := opusTags{vendor: "v"}.marshal()
	// bytesReader and bufioReader build a source and a way to ask whether it has
	// been collected; the strong reference lives only in this closure's caller frame.
	bytesReader := func(stream []byte) func() (io.Reader, func() bool) {
		return func() (io.Reader, func() bool) {
			r := bytes.NewReader(stream)
			w := weak.Make(r)
			return r, func() bool { return w.Value() == nil }
		}
	}
	bufioReader := func(stream []byte) func() (io.Reader, func() bool) {
		return func() (io.Reader, func() bool) {
			r := bufio.NewReader(bytes.NewReader(stream))
			w := weak.Make(r)
			return r, func() bool { return w.Value() == nil }
		}
	}
	// The same large packet cut off after three of its pages, so the container
	// reader ends with it half assembled in the partial-packet buffer.
	bigPacket := limitStream(t, testStreamsHead(3, 312).marshal(), tags, [][]byte{filled(300000)}, maxPageSegments, true)
	offs, _, _ := pageMetaOf(t, bigPacket)
	cutPacket := bigPacket[:offs[5]]
	rows := []struct {
		name string
		src  func() (io.Reader, func() bool)
		max  int
		// prep runs on the Decoder before the row's decode.
		prep func(t *testing.T, d *Decoder)
		// wantErr is nil for a row that decodes, and checks the error otherwise.
		wantErr func(error) bool
		// check inspects the Decoder after the call.
		check func(t *testing.T, d *Decoder)
	}{
		{name: "success bytes.Reader", src: bytesReader(mono), check: func(t *testing.T, d *Decoder) {
			t.Helper()
			// The codec and container buffers stay for the next call, so a release
			// that works like Reset(nil) fails here; the tags must not stay reachable
			// from the pool.
			if d.dec == nil || d.cr == nil {
				t.Errorf("release dropped the codec (%v) or the container reader (%v), which the pool keeps", d.dec != nil, d.cr != nil)
			}
			if d.cr != nil && (d.cr.tags.vendor != "" || d.cr.tags.comments != nil) {
				t.Errorf("release kept the parsed OpusTags: %+v", d.cr.tags)
			}
		}},
		{name: "success caller bufio.Reader", src: bufioReader(mono)},
		{name: "after a Decoder built its scan window", src: bytesReader(mono), prep: func(t *testing.T, d *Decoder) {
			t.Helper()
			if err := d.Reset(bytes.NewReader(mono)); err != nil {
				t.Fatalf("Reset: %v", err)
			}
			if _, err := d.Length(); err != nil {
				t.Fatalf("Length: %v", err)
			}
		}},
		{name: "garbage header", src: bytesReader([]byte("not an ogg opus stream at all")),
			wantErr: func(err error) bool { return !errors.Is(err, ErrDecodeLimit) }},
		{name: "ErrDecodeLimit", src: bytesReader(mono), max: 1000,
			wantErr: func(err error) bool { return errors.Is(err, ErrDecodeLimit) }},
		{name: "latched ErrPacketTooLarge",
			src:     bytesReader(limitStream(t, testHead(1, 312).marshal(), tags, append([][]byte{oversize}, monoAudio...), maxPageSegments, true)),
			wantErr: func(err error) bool { return errors.Is(err, ErrPacketTooLarge) }},
		{name: "mid-stream decode error after a large packet",
			src:     bytesReader(limitStream(t, testStreamsHead(3, 312).marshal(), tags, [][]byte{filled(300000)}, maxPageSegments, true)),
			wantErr: func(err error) bool { return errors.Is(err, opus.ErrInvalidPacket) },
			check: func(t *testing.T, d *Decoder) {
				t.Helper()
				// The packet was assembled into the arena past maxReusedBuf; release
				// must drop it rather than park it in the pool.
				if got := cap(d.cr.arena); got > maxReusedBuf {
					t.Errorf("arena capacity %d after release, want at most maxReusedBuf (%d)", got, maxReusedBuf)
				}
			}},
		{name: "truncated inside a large packet",
			src: bytesReader(cutPacket),
			check: func(t *testing.T, d *Decoder) {
				t.Helper()
				if got := cap(d.cr.partial); got > maxReusedBuf {
					t.Errorf("partial-packet buffer capacity %d after release, want at most maxReusedBuf (%d)", got, maxReusedBuf)
				}
			}},
	}
	d := &Decoder{}
	for _, row := range rows {
		t.Run(row.name, func(t *testing.T) {
			if row.prep != nil {
				row.prep(t, d)
			}
			call := func() (func() bool, error) {
				r, collected := row.src()
				_, _, err := decodeInterleaved(d, r, row.max)
				return collected, err
			}
			collected, err := call()
			switch {
			case row.wantErr == nil && err != nil:
				t.Fatalf("decodeInterleaved: %v", err)
			case row.wantErr != nil && (err == nil || !row.wantErr(err)):
				t.Fatalf("decodeInterleaved error = %v, not the one this row expects", err)
			}
			for range 3 {
				runtime.GC()
				if collected() {
					break
				}
			}
			if !collected() {
				t.Error("the Decoder still references the caller's source after the call")
			}
			if row.check != nil {
				row.check(t, d)
			}
		})
	}
	runtime.KeepAlive(d) // d must stay reachable, or its collection would release the source too
}

// stubFrameDecoder is a frameDecoder that is neither real adapter, standing in for
// a codec a test installs through newFrameDecoder.
type stubFrameDecoder struct{}

func (stubFrameDecoder) decodeFrame([]byte) ([]int16, error) { return nil, errors.New("stub") }
func (stubFrameDecoder) setGain(int16)                       {}
func (stubFrameDecoder) reset()                              {}
func (stubFrameDecoder) fits(opusHead) bool                  { return true }
func (stubFrameDecoder) close()                              {}

// TestDecoderPoolRetentionBound pins which Decoders go back to decoderPool. A
// 1-channel family-255 head with many streams builds a codec far larger than any
// 8-channel one, so the bound covers coded channels (stream count plus coupled
// count) as well as API channels, and a codec that is not a real adapter is never
// pooled, so a test stub cannot leak into the pool.
func TestDecoderPoolRetentionBound(t *testing.T) {
	tags := opusTags{vendor: "v"}.marshal()
	family := func(fam byte, channels, streams, coupled int, mapping ...byte) opusHead {
		return opusHead{version: opusHeadVersion, channels: byte(channels), preSkip: 312, inputSampleRate: 48000,
			mappingFamily: fam, streamCount: byte(streams), coupledCount: byte(coupled), channelMapping: mapping}
	}
	rows := []struct {
		name string
		head opusHead
		stub bool
		want bool
	}{
		{"family 0 stereo", testHead(2, 312), false, true},
		{"family 1, 8 channels, 5 streams, 3 coupled", family(1, 8, 5, 3, 0, 4, 1, 2, 3, 5, 6, 7), false, true},
		{"family 255, 9 channels, 9 streams", testStreamsHead(9, 312), false, false},
		{"family 255, 9 channels, 8 streams", family(255, 9, 8, 0, 0, 1, 2, 3, 4, 5, 6, 7, 0), false, false},
		{"family 255, 1 channel, 5 streams, 4 coupled", family(255, 1, 5, 4, 0), false, false},
		{"stub codec", testHead(1, 312), true, false},
	}
	for _, row := range rows {
		t.Run(row.name, func(t *testing.T) {
			if row.stub {
				orig := newFrameDecoder
				t.Cleanup(func() { newFrameDecoder = orig })
				newFrameDecoder = func(opusHead) (frameDecoder, error) { return stubFrameDecoder{}, nil }
			}
			stream := limitStream(t, row.head.marshal(), tags, nil, maxPageSegments, true)
			d := &Decoder{}
			if _, _, err := decodeInterleaved(d, bytes.NewReader(stream), 0); err != nil {
				t.Fatalf("decodeInterleaved: %v", err)
			}
			if got := d.poolable(); got != row.want {
				t.Errorf("poolable = %v, want %v (codec %T)", got, row.want, d.dec)
			}
		})
	}
}

// pinDecoderPool makes a Put followed by a Get on this goroutine return the same
// Decoder. sync.Pool keeps a private slot per P that other Ps cannot take, so the
// test runs on one P, and it skips under -race, where Put drops one item in four
// (GOROOT/src/sync/pool.go:104-108, go1.27.4). Without that, a test that reads a
// Decoder back out of decoderPool could pass or fail by scheduling.
func pinDecoderPool(t *testing.T) {
	t.Helper()
	if raceEnabled {
		t.Skip("sync.Pool drops a quarter of Puts under -race, so a Decoder cannot be read back reliably")
	}
	prev := runtime.GOMAXPROCS(1)
	t.Cleanup(func() { runtime.GOMAXPROCS(prev) })
}

// drainDecoderPool empties decoderPool: Get returns a new zero Decoder only when
// nothing is left to take. A Decoder that has decoded anything holds a read buffer.
func drainDecoderPool() {
	for {
		if d, _ := decoderPool.Get().(*Decoder); d.br == nil && d.cr == nil && d.dec == nil && d.pcmBuf == nil {
			return
		}
	}
}

// TestDecodeInterleavedDropsUnpoolableDecoder pins that the exported one-shot
// consults poolable before returning a Decoder to decoderPool. A 1-channel head
// with 255 streams builds a codec of over 15 MB; after such a call, the next Get on
// this goroutine must not hand that codec back. The check cannot fail on a correct
// build: a Get that misses the pool just builds a new Decoder, which is poolable.
func TestDecodeInterleavedDropsUnpoolableDecoder(t *testing.T) {
	pinDecoderPool(t)
	head := testStreamsHead(255, 312)
	head.channels, head.channelMapping = 1, []byte{0}
	stream := limitStream(t, head.marshal(), opusTags{vendor: "v"}.marshal(), nil, maxPageSegments, true)
	if _, _, err := DecodeInterleaved(bytes.NewReader(stream)); err != nil {
		t.Fatalf("DecodeInterleaved: %v", err)
	}
	if d, _ := decoderPool.Get().(*Decoder); !d.poolable() {
		t.Errorf("decoderPool returned a Decoder holding an unpoolable codec (%T)", d.dec)
	}
}

// panicSource is an io.Reader whose Read panics with panicSourceValue.
type panicSource struct{}

const panicSourceValue = "oggopus test: source panic"

func (panicSource) Read([]byte) (int, error) { panic(panicSourceValue) }

// TestDecodeInterleavedPanicDropsDecoder pins that a panic inside the decode does
// not send the Decoder back to decoderPool: Put is not deferred. The marker
// Decoder is the only one in the pool, so the call takes it; the read that panics
// comes after the call has bound a read buffer to it, which shows the call did.
func TestDecodeInterleavedPanicDropsDecoder(t *testing.T) {
	pinDecoderPool(t)
	drainDecoderPool()
	marker := &Decoder{pcmBuf: make([]byte, 0, 1)}
	decoderPool.Put(marker)
	func() {
		defer func() {
			if got := recover(); got != panicSourceValue {
				t.Errorf("recovered %v, want the source's panic %q", got, panicSourceValue)
			}
		}()
		_, _, _ = DecodeInterleaved(panicSource{})
	}()
	if marker.br == nil {
		t.Fatal("the call did not take the marker Decoder from the pool, so the test checked nothing")
	}
	if d, _ := decoderPool.Get().(*Decoder); d == marker {
		t.Error("a Decoder whose decode panicked went back to decoderPool")
	}
}

// TestDecodeInterleavedAcrossLayouts runs one-shots over different layouts one
// after another on one P, so the same pooled Decoder serves each of them, and
// compares each result with the streaming decode.
func TestDecodeInterleavedAcrossLayouts(t *testing.T) {
	pinDecoderPool(t)
	mono := seekFixture(t, 1, 20, 48000, 64000)
	for i, stream := range [][]byte{mono, seekFixture(t, 2, 20, 48000, 64000), family1Stream(t, 40), mono} {
		want := streamingDecode(t, stream)
		before, _ := decoderPool.Get().(*Decoder)
		decoderPool.Put(before)
		got, _, err := DecodeInterleaved(bytes.NewReader(stream))
		if err != nil {
			t.Fatalf("stream %d: DecodeInterleaved: %v", i, err)
		}
		if !bytes.Equal(got, want) {
			t.Errorf("stream %d: decoded %d bytes that differ from the streaming decode (%d bytes)", i, len(got), len(want))
		}
		if after, _ := decoderPool.Get().(*Decoder); after != before {
			t.Errorf("stream %d: the call did not reuse the pooled Decoder", i)
		} else {
			decoderPool.Put(after)
		}
	}
}

// TestDecodeInterleavedReusesPooledDecoder pins that repeated one-shots draw from
// decoderPool: with the pool, a call builds no codec and no container buffers, so
// it allocates about a fifth of what a fresh Decoder per call does. Measured on
// darwin/arm64 with go1.27.4 for a 1 s mono stream: 11 allocations per call with
// the pool and 56 with a fresh Decoder. NOT MEASURED on linux/amd64 or 386, so the
// bound leaves slack. It skips under -race, where sync.Pool.Put drops one item in
// four at random (GOROOT/src/sync/pool.go:104-108, go1.27.4) and the count would
// flake.
func TestDecodeInterleavedReusesPooledDecoder(t *testing.T) {
	if raceEnabled {
		t.Skip("sync.Pool drops a quarter of Puts under -race, so the allocation count is not stable")
	}
	stream := seekFixture(t, 1, 20, 48000, 64000)
	if _, _, err := DecodeInterleaved(bytes.NewReader(stream)); err != nil { // warm the pool
		t.Fatalf("DecodeInterleaved: %v", err)
	}
	const bound = 16
	got := testing.AllocsPerRun(10, func() {
		if _, _, err := DecodeInterleaved(bytes.NewReader(stream)); err != nil {
			t.Errorf("DecodeInterleaved: %v", err)
		}
	})
	if got > bound {
		t.Errorf("DecodeInterleaved allocated %v times per call, want at most %d: the pool is not reusing its Decoder", got, bound)
	}
}

// TestDecodeInterleavedConcurrent runs the one-shots from several goroutines over
// different layouts and compares each result with the streaming decode. It checks
// for shared state between concurrent calls under -race; which Decoder a call draws
// is left to the pool, so TestDecodeInterleavedAcrossLayouts covers layout changes
// on one Decoder. It must not call t.Parallel: other tests
// in this package assign the package variable newFrameDecoder, which these calls
// read, so running alongside them would be a data race.
func TestDecodeInterleavedConcurrent(t *testing.T) {
	streams := [][]byte{seekFixture(t, 1, 20, 48000, 64000), seekFixture(t, 2, 20, 48000, 64000), family1Stream(t, 40)}
	want := make([][]byte, len(streams))
	for i, s := range streams {
		want[i] = streamingDecode(t, s)
	}
	errs := make([]error, len(streams))
	var wg sync.WaitGroup
	for i, s := range streams {
		wg.Go(func() {
			for range 3 {
				got, _, err := DecodeInterleaved(bytes.NewReader(s))
				if err != nil {
					errs[i] = fmt.Errorf("stream %d: %w", i, err)
					return
				}
				if !bytes.Equal(got, want[i]) {
					errs[i] = fmt.Errorf("stream %d: decoded %d bytes that differ from the streaming decode (%d bytes)", i, len(got), len(want[i]))
					return
				}
			}
		})
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			t.Error(err)
		}
	}
}
