package opus

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"
)

// This is the PUBLIC-API test for the encoder: it runs with no cgo and no build
// tag, so it is part of the default test job. It does NOT try to prove
// bit-exactness (that is the differential gate's job, against the C oracle under
// -tags refc). It proves the things the differential gate CANNOT see, because they
// never reach a packet byte:
//
//   - the accept/reject domain of NewEncoder, which is the contract that the
//     encoder never accepts a configuration it cannot code;
//   - the frame-duration domain, including the > 20 ms rejection;
//   - that Complexity's ZERO VALUE really is 10 and not the C default of 9;
//   - Lookahead, and the 48 kHz pre-skip a container derives from it;
//   - Reset's semantics, asserted on PACKETS rather than on state;
//   - that what Encode returns is a packet this package's own parser accepts and
//     this package's own Decoder decodes.

// encTestPCM is a deterministic, non-degenerate signal: a swept tone plus two
// fixed partials, so the transient, prefilter and bandwidth decisions are actually
// exercised rather than sitting on the silent-frame fast path. The channels are
// decorrelated so the stereo decisions are non-trivial. fs scales the sweep so the
// signal occupies the same fraction of the band at every rate.
func encTestPCM(n, channels, fs, seed int) []int16 {
	pcm := make([]int16, n*channels)
	phase := float64(seed) * 0.37
	for i := range n {
		t := float64(i) + float64(seed)*float64(n)
		f := float64(fs)
		v := 0.45*math.Sin(2*math.Pi*(0.0092*f+0.05*t)*t/f+phase) +
			0.18*math.Sin(2*math.Pi*0.065*f*t/f) +
			0.07*math.Sin(2*math.Pi*0.23*f*t/f)
		for c := range channels {
			s := int16(v * 22000)
			if c == 1 {
				s = int16(v*19000) - int16(v*v*3000)
			}
			pcm[i*channels+c] = s
		}
	}
	return pcm
}

// encodeSeq encodes nFrames frames of encTestPCM through one Encoder and returns
// the packets and the final range after each one. It is the workhorse of the
// tests below that compare two configurations.
func encodeSeq(t *testing.T, cfg EncoderConfig, frameSize, nFrames int) (pkts [][]byte, ranges []uint32) {
	t.Helper()
	e, err := NewEncoder(cfg)
	if err != nil {
		t.Fatalf("NewEncoder(%+v): %v", cfg, err)
	}
	pkts = make([][]byte, nFrames)
	ranges = make([]uint32, nFrames)
	buf := make([]byte, 1500)
	for i := range nFrames {
		pcm := encTestPCM(frameSize, cfg.Channels, cfg.SampleRate, i)
		n, err := e.Encode(pcm, buf)
		if err != nil {
			t.Fatalf("Encode frame %d: %v", i, err)
		}
		if n <= 0 {
			t.Fatalf("Encode frame %d returned %d bytes", i, n)
		}
		pkts[i] = bytes.Clone(buf[:n])
		ranges[i] = e.FinalRange()
	}
	return pkts, ranges
}

// encRates are the five sample rates the encoder is bit-exact at, and therefore
// the five NewEncoder must accept.
var encRates = []int{8000, 12000, 16000, 24000, 48000}

func TestNewEncoderSampleRateDomain(t *testing.T) {
	for _, fs := range encRates {
		for _, ch := range []int{1, 2} {
			e, err := NewEncoder(EncoderConfig{SampleRate: fs, Channels: ch})
			if err != nil {
				t.Errorf("NewEncoder(fs=%d, ch=%d): unexpected error %v", fs, ch, err)
				continue
			}
			if e == nil {
				t.Errorf("NewEncoder(fs=%d, ch=%d): nil encoder, nil error", fs, ch)
			}
		}
	}

	// Everything else is REJECTED, not resampled and not silently accepted. 44100
	// and 32000 are the traps: they are the rates a caller is most likely to have,
	// and libopus does not code them either.
	for _, fs := range []int{0, -48000, 1, 4000, 11025, 22050, 32000, 44100, 47999, 48001, 96000} {
		e, err := NewEncoder(EncoderConfig{SampleRate: fs, Channels: 1})
		if !errors.Is(err, ErrBadArg) {
			t.Errorf("NewEncoder(fs=%d): error %v, want ErrBadArg", fs, err)
		}
		if e != nil {
			t.Errorf("NewEncoder(fs=%d): non-nil encoder on error", fs)
		}
	}
}

func TestNewEncoderChannelDomain(t *testing.T) {
	for _, ch := range []int{-1, 0, 3, 8} {
		_, err := NewEncoder(EncoderConfig{SampleRate: 48000, Channels: ch})
		if !errors.Is(err, ErrBadArg) {
			t.Errorf("NewEncoder(channels=%d): error %v, want ErrBadArg", ch, err)
		}
	}
}

func TestNewEncoderComplexityDomain(t *testing.T) {
	// 0 (the default) through 10 are accepted.
	for c := 0; c <= 10; c++ {
		if _, err := NewEncoder(EncoderConfig{SampleRate: 48000, Channels: 1, Complexity: c}); err != nil {
			t.Errorf("NewEncoder(complexity=%d): unexpected error %v", c, err)
		}
	}
	for _, c := range []int{-1, 11, 100} {
		_, err := NewEncoder(EncoderConfig{SampleRate: 48000, Channels: 1, Complexity: c})
		if !errors.Is(err, ErrBadArg) {
			t.Errorf("NewEncoder(complexity=%d): error %v, want ErrBadArg", c, err)
		}
	}
}

// TestEncoderComplexityZeroValueIsTen is the assertion the packet gate cannot make
// for us. EncoderConfig.Complexity's zero value is documented as "the default,
// which is 10"; libopus' own default is 9 (opus_encoder.c:270), so if NewEncoder
// ever stopped issuing an explicit OPUS_SET_COMPLEXITY the zero value would
// silently become 9 and every packet would change with no test to say so.
//
// The proof is differential IN GO: complexity 0 must produce the same bytes as
// complexity 10, and it must NOT produce the same bytes as 9 or as 1. The last two
// are the non-vacuity guards: without them, a build in which complexity did
// nothing at all would pass the first assertion.
//
// THE CONFIGURATION IS CHOSEN, NOT ARBITRARY. Complexity 9 and 10 differ only
// through compute_equiv_rate's equiv = equiv*(90+complexity)/100
// (opus_encoder.c:248), a 1% shift in the equivalent rate; inside CELT the highest
// complexity threshold is >= 8 (bands.c's theta RDO), so 8, 9 and 10 take
// identical CELT branches. That 1% is only visible where it crosses a decision
// boundary in the rate chain, which it does NOT at, say, 64 kbps stereo: 9 and 10
// are byte-identical there. 24 kbps stereo 20 ms at 48 kHz is a point where it
// does. Move this configuration and the non-vacuity guard below can go quiet.
func TestEncoderComplexityZeroValueIsTen(t *testing.T) {
	const frameSize, nFrames = 960, 8
	base := EncoderConfig{SampleRate: 48000, Channels: 2, Bitrate: 24000}

	cfgWith := func(c int) EncoderConfig {
		cfg := base
		cfg.Complexity = c
		return cfg
	}

	zero, zeroRanges := encodeSeq(t, cfgWith(0), frameSize, nFrames)
	ten, tenRanges := encodeSeq(t, cfgWith(10), frameSize, nFrames)
	for i := range zero {
		if !bytes.Equal(zero[i], ten[i]) {
			t.Fatalf("frame %d: Complexity 0 packet (%d bytes) != Complexity 10 packet (%d bytes); "+
				"the zero value must map to the default, 10", i, len(zero[i]), len(ten[i]))
		}
		if zeroRanges[i] != tenRanges[i] {
			t.Fatalf("frame %d: Complexity 0 final range %#x != Complexity 10 final range %#x",
				i, zeroRanges[i], tenRanges[i])
		}
	}

	// Non-vacuity: complexity has to be OBSERVABLE, or the equality above is empty.
	// 9 is libopus' default, and it is the value the zero value would land on if the
	// explicit ctl were dropped, so it is the one that matters most.
	for _, c := range []int{1, 9} {
		other, _ := encodeSeq(t, cfgWith(c), frameSize, nFrames)
		differs := false
		for i := range zero {
			if !bytes.Equal(zero[i], other[i]) {
				differs = true
				break
			}
		}
		if !differs {
			t.Fatalf("non-vacuity: Complexity %d produced the same packets as Complexity 0 over "+
				"%d frames, so this test cannot tell 0 from 10", c, nFrames)
		}
	}
}

// setComplexityCfg is the configuration the SetComplexity tests encode with. Its low
// bitrate makes the complexities they compare give different packets.
var setComplexityCfg = EncoderConfig{SampleRate: 48000, Channels: 2, Bitrate: 24000}

// encodeFrames encodes frames [from, to) of the encTestPCM signal on e.
func encodeFrames(t *testing.T, e *Encoder, frameSize, from, to int) [][]byte {
	t.Helper()
	buf := make([]byte, 1500)
	pkts := make([][]byte, 0, to-from)
	for i := from; i < to; i++ {
		n, err := e.Encode(encTestPCM(frameSize, e.channels, e.sampleRate, i), buf)
		if err != nil {
			t.Fatalf("Encode frame %d: %v", i, err)
		}
		pkts = append(pkts, bytes.Clone(buf[:n]))
	}
	return pkts
}

// equalPackets reports whether two packet sequences are byte-identical.
func equalPackets(a, b [][]byte) bool {
	return slices.EqualFunc(a, b, bytes.Equal)
}

// newComplexityEncoder returns an encoder for setComplexityCfg at complexity c.
func newComplexityEncoder(t *testing.T, c int) *Encoder {
	t.Helper()
	cfg := setComplexityCfg
	cfg.Complexity = c
	e, err := NewEncoder(cfg)
	if err != nil {
		t.Fatalf("NewEncoder(complexity=%d): %v", c, err)
	}
	return e
}

// TestEncoderSetComplexityMatchesConfig pins the setter to the config field: set
// before the first frame, it must give exactly the packets of an encoder created
// with that complexity.
func TestEncoderSetComplexityMatchesConfig(t *testing.T) {
	const frameSize, nFrames, start = 960, 8, 2
	before := encodeFrames(t, newComplexityEncoder(t, start), frameSize, 0, nFrames)
	for _, c := range []int{1, 4, 10} {
		want := encodeFrames(t, newComplexityEncoder(t, c), frameSize, 0, nFrames)
		if equalPackets(want, before) {
			t.Fatalf("non-vacuity: complexity %d and %d must give different packets here", c, start)
		}
		e := newComplexityEncoder(t, start)
		if err := e.SetComplexity(c); err != nil {
			t.Fatalf("SetComplexity(%d): %v", c, err)
		}
		if got := encodeFrames(t, e, frameSize, 0, nFrames); !equalPackets(got, want) {
			t.Errorf("SetComplexity(%d) packets differ from EncoderConfig.Complexity %d", c, c)
		}
	}
}

// TestEncoderSetComplexityMidStream pins what a caller lowering the complexity of a
// running stream relies on: the change takes effect on the next frame, it does not
// reset the stream, and Reset keeps it.
func TestEncoderSetComplexityMidStream(t *testing.T) {
	const frameSize, at, low = 960, 5, 1
	e := newComplexityEncoder(t, 10)
	encodeFrames(t, e, frameSize, 0, at)
	if err := e.SetComplexity(low); err != nil {
		t.Fatalf("SetComplexity(%d): %v", low, err)
	}
	got := encodeFrames(t, e, frameSize, at, at+1)

	if unchanged := encodeFrames(t, newComplexityEncoder(t, 10), frameSize, 0, at+1); equalPackets(got, unchanged[at:]) {
		t.Error("the frame after SetComplexity is unchanged: the new complexity did not take effect")
	}
	if fresh := encodeFrames(t, newComplexityEncoder(t, low), frameSize, at, at+1); equalPackets(got, fresh) {
		t.Error("the frame after SetComplexity equals a fresh encoder's first frame: the stream state was reset")
	}

	e.Reset()
	want := encodeFrames(t, newComplexityEncoder(t, low), frameSize, 0, at)
	if after := encodeFrames(t, e, frameSize, 0, at); !equalPackets(after, want) {
		t.Error("Reset did not keep the complexity set by SetComplexity")
	}
}

// TestEncoderSetComplexityDomain checks that a value outside 1..10 returns ErrBadArg
// and leaves the complexity in effect as it was. 0 is rejected although
// EncoderConfig accepts it, see SetComplexity.
func TestEncoderSetComplexityDomain(t *testing.T) {
	const frameSize, nFrames = 960, 4
	e := newComplexityEncoder(t, 1)
	for _, c := range []int{-1, 0, 11, 100} {
		if err := e.SetComplexity(c); !errors.Is(err, ErrBadArg) {
			t.Errorf("SetComplexity(%d): error %v, want ErrBadArg", c, err)
		}
	}
	want := encodeFrames(t, newComplexityEncoder(t, 1), frameSize, 0, nFrames)
	if got := encodeFrames(t, e, frameSize, 0, nFrames); !equalPackets(got, want) {
		t.Error("a rejected SetComplexity changed the packets")
	}
}

// TestSetComplexityZeroValueEncoder checks that an encoder its constructor did not
// create returns a plain error rather than panicking. The argument is valid, so the
// error must not be ErrBadArg.
func TestSetComplexityZeroValueEncoder(t *testing.T) {
	for name, set := range map[string]func(int) error{
		"Encoder":            new(Encoder).SetComplexity,
		"MultistreamEncoder": new(MultistreamEncoder).SetComplexity,
	} {
		t.Run(name, func(t *testing.T) {
			if err := set(5); err == nil || errors.Is(err, ErrBadArg) {
				t.Errorf("SetComplexity(5) on a zero value: error %v, want an error other than ErrBadArg", err)
			}
		})
	}
}

func TestNewEncoderBitrateDomain(t *testing.T) {
	// The zero value is automatic (OPUS_AUTO), and it encodes.
	if _, err := NewEncoder(EncoderConfig{SampleRate: 48000, Channels: 2}); err != nil {
		t.Fatalf("NewEncoder with Bitrate 0 (automatic): %v", err)
	}
	// A negative bitrate is a mistake, not a sentinel: OPUS_AUTO is spelled 0 here.
	for _, br := range []int{-1, -1000} {
		_, err := NewEncoder(EncoderConfig{SampleRate: 48000, Channels: 2, Bitrate: br})
		if !errors.Is(err, ErrBadArg) {
			t.Errorf("NewEncoder(bitrate=%d): error %v, want ErrBadArg", br, err)
		}
	}
	// Out-of-range positive bitrates are CLAMPED, exactly as OPUS_SET_BITRATE
	// clamps them, and still encode.
	for _, br := range []int{1, 500, 6000, 510000, 2_000_000} {
		cfg := EncoderConfig{SampleRate: 48000, Channels: 2, Bitrate: br}
		e, err := NewEncoder(cfg)
		if err != nil {
			t.Fatalf("NewEncoder(bitrate=%d): %v", br, err)
		}
		buf := make([]byte, 4000)
		n, err := e.Encode(encTestPCM(960, 2, 48000, 0), buf)
		if err != nil {
			t.Fatalf("Encode at bitrate %d: %v", br, err)
		}
		if n <= 0 {
			t.Fatalf("Encode at bitrate %d returned %d bytes", br, n)
		}
	}
}

// TestNewEncoderAcceptsDTX pins that DTX is implemented: the config is accepted
// (it used to return ErrUnsupported), a long run of digital silence is coded as
// 1-byte TOC-only packets once the ~200 ms onset threshold passes, and with DTX
// off the identical silence never produces a 1-byte packet. The bit-exact vs-C
// behaviour is covered by the refc differential gate; this pins the public
// contract.
func TestNewEncoderAcceptsDTX(t *testing.T) {
	e, err := NewEncoder(EncoderConfig{SampleRate: 48000, Channels: 1, DTX: true})
	if err != nil {
		t.Fatalf("NewEncoder(DTX=true): %v", err)
	}
	const frame = 960 // 20 ms at 48 kHz
	silence := make([]int16, frame)
	buf := make([]byte, 1276)

	short := 0
	firstShort := -1
	for i := range 40 {
		n, err := e.Encode(silence, buf)
		if err != nil {
			t.Fatalf("frame %d: Encode: %v", i, err)
		}
		if n == 1 {
			short++
			if firstShort < 0 {
				firstShort = i
			}
		}
	}
	if short == 0 {
		t.Fatalf("DTX on: no 1-byte packets across 40 silent frames; DTX never fired")
	}
	// DTX cannot start before NB_SPEECH_FRAMES_BEFORE_DTX (10) x 20 ms of silence
	// have accumulated, so the first DTX frame is the 11th silent frame (index 10).
	if firstShort < 10 {
		t.Errorf("first DTX packet at frame %d, want >= 10 (~200 ms onset)", firstShort)
	}

	// Negative control: with DTX off the identical silence never yields a 1-byte
	// packet (a silent CELT frame is at least 2 bytes; here it is 3).
	e2, err := NewEncoder(EncoderConfig{SampleRate: 48000, Channels: 1})
	if err != nil {
		t.Fatalf("NewEncoder(DTX=false): %v", err)
	}
	for i := range 40 {
		n, err := e2.Encode(silence, buf)
		if err != nil {
			t.Fatalf("frame %d: Encode(DTX off): %v", i, err)
		}
		if n == 1 {
			t.Fatalf("DTX off: frame %d produced a 1-byte packet; DTX leaked", i)
		}
	}
}

// TestEncodeFrameDurationDomain sweeps the whole frame-size domain at every rate:
// the four durations this release codes, the five longer ones Opus defines and
// this release refuses, and lengths that are not Opus durations at all.
func TestEncodeFrameDurationDomain(t *testing.T) {
	for _, fs := range encRates {
		for _, ch := range []int{1, 2} {
			t.Run(fmt.Sprintf("fs%d/c%d", fs, ch), func(t *testing.T) {
				e, err := NewEncoder(EncoderConfig{SampleRate: fs, Channels: ch, Bitrate: 64000})
				if err != nil {
					t.Fatalf("NewEncoder: %v", err)
				}
				buf := make([]byte, 1500)

				// 2.5, 5, 10 and 20 ms all code.
				for _, n := range []int{fs / 400, fs / 200, fs / 100, fs / 50} {
					got, err := e.Encode(encTestPCM(n, ch, fs, 0), buf)
					if err != nil {
						t.Errorf("Encode(%d samples/channel): %v", n, err)
						continue
					}
					if got <= 0 {
						t.Errorf("Encode(%d samples/channel) returned %d bytes", n, got)
					}
				}

				// 40, 60, 80, 100 and 120 ms are coded as multiframe packets: the
				// encoder splits them into 20 ms sub-frames and repacketizes.
				for _, n := range []int{fs / 25, 3 * fs / 50, 4 * fs / 50, 5 * fs / 50, 6 * fs / 50} {
					got, err := e.Encode(encTestPCM(n, ch, fs, 0), buf)
					if err != nil {
						t.Errorf("Encode(%d samples/channel, multiframe): %v", n, err)
						continue
					}
					if got <= 0 {
						t.Errorf("Encode(%d samples/channel, multiframe) returned %d bytes", n, got)
					}
				}

				// Not an Opus frame duration at any rate.
				for _, n := range []int{1, 7, fs/400 - 1, fs/400 + 1, fs/50 + 1, 3 * fs / 100} {
					_, err := e.Encode(encTestPCM(n, ch, fs, 0), buf)
					if !errors.Is(err, ErrBadArg) {
						t.Errorf("Encode(%d samples/channel): error %v, want ErrBadArg", n, err)
					}
				}

				// An empty frame, and (for stereo) a length that is not a whole
				// number of frames.
				if _, err := e.Encode(nil, buf); !errors.Is(err, ErrBadArg) {
					t.Errorf("Encode(nil pcm): error %v, want ErrBadArg", err)
				}
				if ch == 2 {
					odd := make([]int16, fs/50*ch-1)
					if _, err := e.Encode(odd, buf); !errors.Is(err, ErrBadArg) {
						t.Errorf("Encode(len(pcm) not a multiple of channels): error %v, want ErrBadArg",
							err)
					}
				}
			})
		}
	}
}

// TestEncodeBufferTooSmall pins the ONE fatal buffer condition. Everything else is
// adaptive: libopus lowers the bitrate to fit the buffer it is given, so a small
// buffer costs quality and is not an error. A buffer with no room at all cannot
// hold even a TOC byte, and that is ErrBufferTooSmall.
func TestEncodeBufferTooSmall(t *testing.T) {
	e, err := NewEncoder(EncoderConfig{SampleRate: 48000, Channels: 2, Bitrate: 96000})
	if err != nil {
		t.Fatalf("NewEncoder: %v", err)
	}
	pcm := encTestPCM(960, 2, 48000, 0)

	for _, buf := range [][]byte{nil, {}, make([]byte, 0, 64)} {
		if _, err := e.Encode(pcm, buf); !errors.Is(err, ErrBufferTooSmall) {
			t.Errorf("Encode into a zero-length buffer: error %v, want ErrBufferTooSmall", err)
		}
	}

	// The adaptive path: a buffer far too small for 96 kbps still produces a
	// packet, and the encoder never writes past it.
	for _, size := range []int{1, 2, 8, 40} {
		buf := make([]byte, size+8)
		for i := range buf {
			buf[i] = 0xAA
		}
		n, err := e.Encode(pcm, buf[:size])
		if err != nil {
			t.Fatalf("Encode into a %d-byte buffer: %v", size, err)
		}
		if n <= 0 || n > size {
			t.Fatalf("Encode into a %d-byte buffer returned %d bytes", size, n)
		}
		for i := size; i < len(buf); i++ {
			if buf[i] != 0xAA {
				t.Fatalf("Encode into a %d-byte buffer wrote past the end (byte %d)", size, i)
			}
		}
	}
}

// TestEncoderReset asserts Reset on PACKETS, not on state: a reset Encoder fed the
// same PCM must emit the same bytes and the same final ranges as a fresh one. The
// non-vacuity guard is the second half: WITHOUT the reset, the same PCM must
// produce DIFFERENT packets, which is what proves the encoder carries cross-frame
// state at all and that the first assertion is not trivially true.
func TestEncoderReset(t *testing.T) {
	const frameSize, nFrames = 960, 5
	cfg := EncoderConfig{SampleRate: 48000, Channels: 2, Bitrate: 64000}

	e, err := NewEncoder(cfg)
	if err != nil {
		t.Fatalf("NewEncoder: %v", err)
	}
	buf := make([]byte, 1500)
	run := func() ([][]byte, []uint32) {
		t.Helper()
		pkts := make([][]byte, nFrames)
		ranges := make([]uint32, nFrames)
		for i := range nFrames {
			n, err := e.Encode(encTestPCM(frameSize, cfg.Channels, cfg.SampleRate, i), buf)
			if err != nil {
				t.Fatalf("Encode frame %d: %v", i, err)
			}
			pkts[i] = bytes.Clone(buf[:n])
			ranges[i] = e.FinalRange()
		}
		return pkts, ranges
	}

	first, firstRanges := run()

	// No reset: the encoder is now primed with five frames of history, so the same
	// input cannot give the same output.
	again, _ := run()
	same := true
	for i := range first {
		if !bytes.Equal(first[i], again[i]) {
			same = false
			break
		}
	}
	if same {
		t.Fatal("non-vacuity: re-encoding the same PCM without Reset gave identical packets, so " +
			"this test cannot tell whether Reset does anything")
	}

	e.Reset()
	after, afterRanges := run()
	for i := range first {
		if !bytes.Equal(first[i], after[i]) {
			t.Fatalf("frame %d after Reset: packet differs from the fresh-encoder packet "+
				"(%d bytes vs %d)", i, len(after[i]), len(first[i]))
		}
		if firstRanges[i] != afterRanges[i] {
			t.Fatalf("frame %d after Reset: final range %#x, want %#x",
				i, afterRanges[i], firstRanges[i])
		}
	}

	// Reset keeps the CONFIGURATION (OPUS_RESET_STATE clears only the reset
	// region), so a fresh encoder built from the same config agrees with it.
	fresh, freshRanges := encodeSeq(t, cfg, frameSize, nFrames)
	for i := range first {
		if !bytes.Equal(fresh[i], first[i]) || freshRanges[i] != firstRanges[i] {
			t.Fatalf("frame %d: a fresh encoder disagrees with the reset one", i)
		}
	}
}

// TestEncodeLookahead pins OPUS_GET_LOOKAHEAD at every rate, and with it the 48 kHz
// pre-skip a container derives from it. The value never reaches a packet byte, so
// the differential packet gate is blind to it; getting it wrong (192 instead of
// 312, which is exactly the bug this assertion exists to prevent) misaligns every
// decoded stream by 120 samples.
func TestEncodeLookahead(t *testing.T) {
	for _, fs := range encRates {
		for _, ch := range []int{1, 2} {
			e, err := NewEncoder(EncoderConfig{SampleRate: fs, Channels: ch})
			if err != nil {
				t.Fatalf("NewEncoder(fs=%d): %v", fs, err)
			}
			// Fs/400 (the CELT MDCT overlap) + Fs/250 (the delay-compensation ring).
			want := fs/400 + fs/250
			if got := e.Lookahead(); got != want {
				t.Errorf("fs=%d: Lookahead() = %d, want %d (Fs/400 + Fs/250)", fs, got, want)
			}
			// RFC 7845 defines the pre-skip at 48 kHz whatever the coding rate. Both
			// terms are proportional to Fs and divide exactly, so the answer is 312
			// at every rate.
			if got := e.Lookahead() * 48000 / fs; got != 312 {
				t.Errorf("fs=%d: pre-skip at 48 kHz = %d, want 312", fs, got)
			}
		}
	}
}

// TestEncodePreSkip pins the container-facing pre-skip accessor. PreSkip is the
// value a muxer writes into the Ogg OpusHead or the MP4 dOps box, so it must be
// the 48 kHz-domain figure (312 at every accepted rate), not the raw
// coding-rate Lookahead, and it must equal the scaling the doc promises.
func TestEncodePreSkip(t *testing.T) {
	for _, fs := range encRates {
		for _, ch := range []int{1, 2} {
			e, err := NewEncoder(EncoderConfig{SampleRate: fs, Channels: ch})
			if err != nil {
				t.Fatalf("NewEncoder(fs=%d): %v", fs, err)
			}
			if got := e.PreSkip(); got != 312 {
				t.Errorf("fs=%d: PreSkip() = %d, want 312 (the 48 kHz pre-skip)", fs, got)
			}
			// PreSkip must be exactly Lookahead scaled to 48 kHz, so the two never
			// drift apart if the lookahead math changes.
			if got, want := e.PreSkip(), e.Lookahead()*48000/fs; got != want {
				t.Errorf("fs=%d: PreSkip() = %d, want Lookahead()*48000/fs = %d", fs, got, want)
			}
		}
	}
}

// TestEncodePacketParses closes the loop inside this package: what Encode returns
// must be a packet this package's own ParseTOC / PacketFrames / PacketDuration
// accept, and that its own Decoder decodes to the frame length that went in.
func TestEncodePacketParses(t *testing.T) {
	for _, fs := range encRates {
		for _, ch := range []int{1, 2} {
			for _, n := range []int{fs / 400, fs / 200, fs / 100, fs / 50} {
				name := fmt.Sprintf("fs%d/c%d/n%d", fs, ch, n)
				t.Run(name, func(t *testing.T) {
					cfg := EncoderConfig{SampleRate: fs, Channels: ch, Bitrate: 96000}
					e, err := NewEncoder(cfg)
					if err != nil {
						t.Fatalf("NewEncoder: %v", err)
					}
					dec, err := NewDecoder(fs, ch)
					if err != nil {
						t.Fatalf("NewDecoder: %v", err)
					}
					buf := make([]byte, 1500)
					out := make([]int16, n*ch)

					for i := range 3 {
						size, err := e.Encode(encTestPCM(n, ch, fs, i), buf)
						if err != nil {
							t.Fatalf("Encode frame %d: %v", i, err)
						}
						pkt := buf[:size]

						mode, _, dur, tocChannels := ParseTOC(pkt[0])
						if mode != ModeCELTOnly {
							t.Fatalf("frame %d: TOC mode = %v, want ModeCELTOnly (v1 forces it)", i, mode)
						}
						// A stereo encoder may code a mono stream when the rate is
						// too low; it may never code MORE channels than it was given.
						if tocChannels < 1 || tocChannels > ch {
							t.Fatalf("frame %d: TOC channels = %d, want 1..%d", i, tocChannels, ch)
						}
						// PacketDuration is in 48 kHz samples, whatever the coding rate.
						want48k := n * 48000 / fs
						if got, err := PacketDuration(pkt); err != nil || got != want48k {
							t.Fatalf("frame %d: PacketDuration = %d, %v; want %d, nil", i, got, err, want48k)
						}
						if got, err := PacketFrames(pkt); err != nil || got != 1 {
							t.Fatalf("frame %d: PacketFrames = %d, %v; want 1, nil", i, got, err)
						}
						// FrameDuration is in MICROSECONDS (FrameDuration2500us == 2500).
						wantUs := n * 1_000_000 / fs
						if int(dur) != wantUs {
							t.Fatalf("frame %d: TOC frame duration = %d us, want %d us",
								i, int(dur), wantUs)
						}

						got, err := dec.Decode(pkt, out)
						if err != nil {
							t.Fatalf("frame %d: decoding our own packet: %v", i, err)
						}
						if got != n {
							t.Fatalf("frame %d: decoded %d samples/channel, want %d", i, got, n)
						}
						if dec.LastPacketDuration() != n {
							t.Fatalf("frame %d: LastPacketDuration = %d, want %d",
								i, dec.LastPacketDuration(), n)
						}
					}
				})
			}
		}
	}
}

// TestEncodeRateModes checks that the three rate modes the config can express all
// encode, and that hard CBR really is constant: every 20 ms packet at 64 kbps is
// the same size. VBR is not asserted to VARY (a pathological signal need not make
// it vary), only to encode; the differential gate is what proves the VBR bytes are
// right.
func TestEncodeRateModes(t *testing.T) {
	const frameSize, nFrames = 960, 8
	for _, mode := range []struct {
		name           string
		cbr, constrain bool
	}{
		{"vbr", false, false},
		{"cvbr", false, true},
		{"cbr", true, false},
	} {
		t.Run(mode.name, func(t *testing.T) {
			cfg := EncoderConfig{
				SampleRate: 48000, Channels: 2, Bitrate: 64000,
				CBR: mode.cbr, ConstrainedVBR: mode.constrain,
			}
			pkts, _ := encodeSeq(t, cfg, frameSize, nFrames)
			if !mode.cbr {
				return
			}
			// 64000 bps * 20 ms = 1280 bits = 160 bytes, TOC included.
			const wantBytes = 64000 / 50 / 8
			for i, p := range pkts {
				if len(p) != wantBytes {
					t.Errorf("CBR frame %d: %d bytes, want %d", i, len(p), wantBytes)
				}
			}
		})
	}
}

// TestEncoderBitrateDoesNotWrap pins the 64-bit-to-int32 narrowing in NewEncoder.
// EncoderConfig.Bitrate is an int, so a value above MaxInt32 wraps on conversion to
// the opus_int32 the ctl takes, and the wrap is silent: 4294966296 wraps to -1000,
// which is OPUS_AUTO, so the encoder quietly ignores the requested bitrate instead
// of clamping to the documented [500, 750000*Channels] maximum. Nothing in a packet
// reveals that, so no differential test can catch it.
func TestEncoderBitrateDoesNotWrap(t *testing.T) {
	const ch = 1
	maxBitrate := 750000 * ch

	ref := encodeOneFrame(t, EncoderConfig{SampleRate: 48000, Channels: ch, Bitrate: maxBitrate})
	auto := encodeOneFrame(t, EncoderConfig{SampleRate: 48000, Channels: ch})

	if bytes.Equal(ref, auto) {
		t.Fatal("vacuous: the clamped-max bitrate encodes identically to OPUS_AUTO, so " +
			"this test cannot tell a wrap from a clamp")
	}

	for _, b := range []int64{
		int64(maxBitrate) + 1, // just over the documented ceiling
		1 << 31,               // MaxInt32 + 1: the first value that wraps
		4294966296,            // wraps to -1000 == OPUS_AUTO: the silent case
		4294967396,            // wraps to 100: would clamp UP to 500, not down to the max
		math.MaxInt32 * 16,    // absurd, still must clamp rather than wrap
	} {
		if b > math.MaxInt {
			continue // a 32-bit int cannot hold the value, so it cannot wrap either
		}
		bitrate := int(b)
		got := encodeOneFrame(t, EncoderConfig{SampleRate: 48000, Channels: ch, Bitrate: bitrate})
		if !bytes.Equal(got, ref) {
			if bytes.Equal(got, auto) {
				t.Errorf("Bitrate=%d wrapped to OPUS_AUTO: the requested bitrate was "+
					"silently ignored, want a clamp to %d", bitrate, maxBitrate)
				continue
			}
			t.Errorf("Bitrate=%d did not clamp to %d (packet differs from the clamped-max "+
				"reference)", bitrate, maxBitrate)
		}
	}
}

// TestEncoderFinalRangeZeroedOnError pins a value the packet gate cannot see.
// opus_encode_native zeroes st->rangeFinal BEFORE its rejection rules
// (opus_encoder.c:1223), so in libopus a rejected call leaves OPUS_GET_FINAL_RANGE
// reading 0. Returning the previous packet's range instead would let a consumer
// compare ranges against a reference decoder and silently succeed on a frame that
// was never encoded.
func TestEncoderFinalRangeZeroedOnError(t *testing.T) {
	e, err := NewEncoder(EncoderConfig{SampleRate: 48000, Channels: 1})
	if err != nil {
		t.Fatalf("NewEncoder: %v", err)
	}
	pcm := make([]int16, 960)
	for i := range pcm {
		pcm[i] = int16(i * 7 % 4096)
	}
	buf := make([]byte, 1500)

	if _, err := e.Encode(pcm, buf); err != nil {
		t.Fatalf("Encode: %v", err)
	}
	if e.FinalRange() == 0 {
		t.Fatal("vacuous: FinalRange is 0 after a SUCCESSFUL encode, so this test cannot " +
			"detect a stale range after a failed one")
	}

	for _, tc := range []struct {
		name string
		pcm  []int16
		buf  []byte
	}{
		{"bad frame size", make([]int16, 961), buf},
		{"empty buffer", pcm, nil},
		{"empty pcm", nil, buf},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := e.Encode(tc.pcm, tc.buf); err == nil {
				t.Fatalf("Encode(%s) succeeded, want an error", tc.name)
			}
			if got := e.FinalRange(); got != 0 {
				t.Errorf("FinalRange after a rejected Encode = %#x, want 0 "+
					"(libopus zeroes rangeFinal before its rejection rules, "+
					"opus_encoder.c:1223); this is the previous packet's range", got)
			}
		})
		// Re-prime so each subtest starts from a non-zero range.
		if _, err := e.Encode(pcm, buf); err != nil {
			t.Fatalf("re-prime Encode: %v", err)
		}
	}
}

// encodeOneFrame encodes a single deterministic frame and returns the packet.
func encodeOneFrame(t *testing.T, cfg EncoderConfig) []byte {
	t.Helper()
	e, err := NewEncoder(cfg)
	if err != nil {
		t.Fatalf("NewEncoder(%+v): %v", cfg, err)
	}
	pcm := make([]int16, 960*cfg.Channels)
	for i := range pcm {
		pcm[i] = int16((int64(i)*2654435761)>>16) % 8192
	}
	buf := make([]byte, 4000)
	n, err := e.Encode(pcm, buf)
	if err != nil {
		t.Fatalf("Encode(%+v): %v", cfg, err)
	}
	return bytes.Clone(buf[:n])
}
