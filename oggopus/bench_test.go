package oggopus

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"testing"
)

// CONTAINER BENCHMARKS. The codec's own cost is measured in opus/bench_test.go (and
// that file records why the steady-state encode path is not yet 0 allocs/op: the
// transliterated CELT core heap-allocates the C's stack VARDECLs). What these measure
// is what the CONTAINER adds on top: the deinterleave, the page assembly, the CRC, and
// the per-stream setup.
//
// The shapes here are the ways a caller actually uses this package, and they answer
// different questions:
//
//   - EncodeFrame: steady-state Write of exactly one 20 ms frame. Isolates the
//     container's per-frame cost from stream setup. This is the one whose allocs/op is
//     meaningful, and the one to watch for regressions.
//   - EncodeStreamWrite: a whole 1 s stream through io.Copy-sized chunks, which is what
//     a caller piping PCM in actually does. The chunk size is deliberately NOT a frame
//     multiple, so the carry path (encoder.go:151) runs on every Write, as it does in
//     production.
//   - EncodeInterleaved: the pooled one-shot. This is the BirdNET-Go "many short clips"
//     workload the sync.Pool exists for, and the number that matters is allocs/op:
//     the pool's whole job is to keep per-clip allocation flat.
//   - DecodeStream: NewDecoder + WriteTo over a whole stream.
//   - DecodeStreamPooled: the same decode with one Decoder reused through Reset.
//   - DecodeInterleaved: the pooled one-shot decode, the mirror of EncodeInterleaved;
//     its allocs/op shows what the decoder pool saves per clip.
//   - Seek: one SeekToSample or SeekToSampleExact plus a 20 ms Read on a built index,
//     over three page layouts (5 s, 1.7 s and 30.6 s pages). The page span bounds what
//     a SeekToSample can decode and discard beyond its pre-roll, so it is reported as
//     page_s next to the time.
//
// Run them with
//
//	go test ./oggopus/ -run '^$' -bench . -benchmem

// benchSampleRate is 48 kHz: the coding rate, the granule rate, and the rate every
// real Ogg Opus stream uses.
const benchSampleRate = 48000

// benchClipSeconds is the length of the audio a stream-level benchmark op encodes or
// decodes. One second is 50 frames at the default 20 ms, enough that the
// per-stream setup (the two header pages) is a visible but not dominant share, which
// is exactly the ratio a short-clip workload sees.
const benchClipSeconds = 1

// benchAudio returns benchClipSeconds of deterministic interleaved little-endian
// int16 PCM: a swept tone plus a partial, decorrelated across channels so the stereo
// decisions are live and the encoder is not sitting on the silence fast path.
func benchAudio(channels int) []byte {
	return benchAudioSeconds(channels, benchClipSeconds)
}

// benchAudioSeconds is benchAudio for a clip of the given length. The sweep restarts
// every second, so a long clip keeps the tone in audible range instead of aliasing,
// and a one-second clip is exactly benchAudio's.
func benchAudioSeconds(channels, seconds int) []byte {
	n := benchSampleRate * seconds
	out := make([]byte, 0, n*channels*2)
	for i := range n {
		t := float64(i % benchSampleRate)
		v := 0.45*math.Sin(2*math.Pi*(440+0.05*t)*t/benchSampleRate) +
			0.18*math.Sin(2*math.Pi*3100*t/benchSampleRate)
		for c := range channels {
			s := v
			if c == 1 {
				s = 0.85*v - 0.1*v*v
			}
			out = binary.LittleEndian.AppendUint16(out, uint16(int16(s*22000)))
		}
	}
	return out
}

// benchStream encodes benchAudio into a complete Ogg Opus stream, the input for the
// decode benchmark.
func benchStream(b *testing.B, channels int) []byte {
	b.Helper()
	var buf bytes.Buffer
	cfg := Config{SampleRate: benchSampleRate, Channels: channels}
	if err := EncodeInterleaved(&buf, cfg, benchAudio(channels)); err != nil {
		b.Fatalf("EncodeInterleaved: %v", err)
	}
	return buf.Bytes()
}

// reportRealtime reports how many seconds of audio one second of CPU processes, given
// a per-op cost covering seconds of audio.
func reportRealtime(b *testing.B, seconds float64) {
	b.Helper()
	b.ReportMetric(seconds*1e9/float64(b.Elapsed().Nanoseconds())*float64(b.N), "x_realtime")
}

// BenchmarkEncodeFrame measures the steady-state per-frame cost: one Write of exactly
// one 20 ms frame into a long-lived Encoder, with no stream setup in the loop.
func BenchmarkEncodeFrame(b *testing.B) {
	for _, ch := range []int{1, 2} {
		b.Run(fmt.Sprintf("ch%d", ch), func(b *testing.B) {
			frameLen := benchSampleRate * defaultFrameDurationMS / 1000 // 960 samples
			frameBytes := frameLen * ch * 2
			audio := benchAudio(ch)
			nFrames := len(audio) / frameBytes

			e, err := NewEncoder(io.Discard, Config{SampleRate: benchSampleRate, Channels: ch})
			if err != nil {
				b.Fatalf("NewEncoder: %v", err)
			}

			b.ReportAllocs()
			b.SetBytes(int64(frameBytes))
			i := 0
			for b.Loop() {
				off := (i % nFrames) * frameBytes
				if _, err := e.Write(audio[off : off+frameBytes]); err != nil {
					b.Fatalf("Write: %v", err)
				}
				i++
			}
			reportRealtime(b, float64(defaultFrameDurationMS)/1000)
		})
	}
}

// BenchmarkEncodeStreamWrite measures a whole stream, headers to Close, fed in chunks
// that are NOT frame multiples so the carry path runs on every Write. That is what an
// io.Copy from a file or a network reader actually does, and it is the path a
// frame-aligned benchmark would never touch.
func BenchmarkEncodeStreamWrite(b *testing.B) {
	for _, ch := range []int{1, 2} {
		b.Run(fmt.Sprintf("ch%d", ch), func(b *testing.B) {
			audio := benchAudio(ch)
			const chunk = 4096 // io.Copy's default buffer; not a multiple of any frame

			b.ReportAllocs()
			b.SetBytes(int64(len(audio)))
			for b.Loop() {
				e, err := NewEncoder(io.Discard, Config{SampleRate: benchSampleRate, Channels: ch})
				if err != nil {
					b.Fatalf("NewEncoder: %v", err)
				}
				for off := 0; off < len(audio); off += chunk {
					if _, err := e.Write(audio[off:min(off+chunk, len(audio))]); err != nil {
						b.Fatalf("Write: %v", err)
					}
				}
				if err := e.Close(); err != nil {
					b.Fatalf("Close: %v", err)
				}
			}
			reportRealtime(b, benchClipSeconds)
		})
	}
}

// BenchmarkEncodeInterleaved measures the pooled one-shot: the "many short clips"
// workload EncodeInterleaved's sync.Pool exists for. Its allocs/op is the pool's
// scorecard.
func BenchmarkEncodeInterleaved(b *testing.B) {
	for _, ch := range []int{1, 2} {
		b.Run(fmt.Sprintf("ch%d", ch), func(b *testing.B) {
			audio := benchAudio(ch)
			cfg := Config{SampleRate: benchSampleRate, Channels: ch}

			b.ReportAllocs()
			b.SetBytes(int64(len(audio)))
			for b.Loop() {
				if err := EncodeInterleaved(io.Discard, cfg, audio); err != nil {
					b.Fatalf("EncodeInterleaved: %v", err)
				}
			}
			reportRealtime(b, benchClipSeconds)
		})
	}
}

// BenchmarkDecodeStream measures a whole-stream decode: header parse, page reassembly,
// CRC, packet decode, pre-skip drop and end-trim, straight to a discard sink.
func BenchmarkDecodeStream(b *testing.B) {
	for _, ch := range []int{1, 2} {
		b.Run(fmt.Sprintf("ch%d", ch), func(b *testing.B) {
			stream := benchStream(b, ch)

			b.ReportAllocs()
			b.SetBytes(int64(len(stream)))
			for b.Loop() {
				d, err := NewDecoder(bytes.NewReader(stream))
				if err != nil {
					b.Fatalf("NewDecoder: %v", err)
				}
				if _, err := d.WriteTo(io.Discard); err != nil {
					b.Fatalf("WriteTo: %v", err)
				}
			}
			reportRealtime(b, benchClipSeconds)
		})
	}
}

// BenchmarkDecodeStreamPooled is BenchmarkDecodeStream with one Decoder reused
// through Reset, the pooling path for a many-short-clips workload.
func BenchmarkDecodeStreamPooled(b *testing.B) {
	for _, ch := range []int{1, 2} {
		b.Run(fmt.Sprintf("ch%d", ch), func(b *testing.B) {
			stream := benchStream(b, ch)
			d, err := NewDecoder(bytes.NewReader(stream))
			if err != nil {
				b.Fatalf("NewDecoder: %v", err)
			}

			b.ReportAllocs()
			b.SetBytes(int64(len(stream)))
			for b.Loop() {
				if err := d.Reset(bytes.NewReader(stream)); err != nil {
					b.Fatalf("Reset: %v", err)
				}
				if _, err := d.WriteTo(io.Discard); err != nil {
					b.Fatalf("WriteTo: %v", err)
				}
			}
			reportRealtime(b, benchClipSeconds)
		})
	}
}

// BenchmarkDecodeInterleaved measures the pooled one-shot: the "many short clips"
// workload DecodeInterleaved's sync.Pool exists for. Its allocs/op is the pool's
// scorecard.
func BenchmarkDecodeInterleaved(b *testing.B) {
	for _, ch := range []int{1, 2} {
		b.Run(fmt.Sprintf("ch%d", ch), func(b *testing.B) {
			stream := benchStream(b, ch)

			b.ReportAllocs()
			b.SetBytes(int64(len(stream)))
			for b.Loop() {
				if _, _, err := DecodeInterleaved(bytes.NewReader(stream)); err != nil {
					b.Fatalf("DecodeInterleaved: %v", err)
				}
			}
			reportRealtime(b, benchClipSeconds)
		})
	}
}

// pageSeconds returns the longest stretch of audio one page of stream covers: the
// largest step between the granule positions of consecutive pages that carry one,
// starting from the header pages' granule 0, in seconds. A SeekToSample decodes and
// discards at most about this much beyond the seekPreRoll samples before its target.
func pageSeconds(b *testing.B, stream []byte) float64 {
	b.Helper()
	_, grans, _ := pageMetaOf(b, stream)
	var prev, widest int64
	for _, g := range grans {
		if g < 0 {
			continue
		}
		widest = max(widest, g-prev)
		prev = g
	}
	return float64(widest) / benchSampleRate
}

// BenchmarkSeek measures one seek plus a 20 ms Read on a decoder whose index is
// already built, over the three page layouts this package's encoder writes:
//
//   - mono/20ms/64k: pages of 5.00 s (page_s).
//   - stereo/20ms/256k: pages of 1.66 s.
//   - mono/120ms/16k-cbr: 240-byte packets of 120 ms, one lacing value each, so a
//     page holds 255 of them: 30.60 s, the longest pages the encoder writes and so
//     the worst landing cost.
//
// Each op is the seek and a Read; the Read moves the decoder past the target so the
// next SeekToSampleExact restarts instead of returning at once (the d.inSequence
// branch of SeekToSampleExact). The sub-benchmarks:
//
//   - landing: SeekToSample to two thirds of the stream, which rebuilds the codec
//     from a landing page and decodes seekPreRoll samples plus up to a page.
//   - no-landing: SeekToSample to 100000, past the pre-roll but before any page
//     ends 61440 samples earlier, so the bisection runs and decoding restarts at the
//     first audio page.
//   - exact: SeekToSampleExact to the middle, a restart and a linear decode.
//
// page_s is the longest page in seconds of audio. allocs/op was 0 on all nine
// sub-benchmarks in a -benchmem run.
func BenchmarkSeek(b *testing.B) {
	layouts := []struct {
		name    string
		cfg     Config
		seconds int
	}{
		{"mono/20ms/64k", Config{SampleRate: benchSampleRate, Channels: 1, Bitrate: 64000, FrameDurationMS: 20}, 30},
		{"stereo/20ms/256k", Config{SampleRate: benchSampleRate, Channels: 2, Bitrate: 256000, FrameDurationMS: 20}, 30},
		{"mono/120ms/16k-cbr", Config{SampleRate: benchSampleRate, Channels: 1, Bitrate: 16000, FrameDurationMS: 120, CBR: true}, 90},
	}
	for _, lay := range layouts {
		var buf bytes.Buffer
		if err := EncodeInterleaved(&buf, lay.cfg, benchAudioSeconds(lay.cfg.Channels, lay.seconds)); err != nil {
			b.Fatalf("%s: EncodeInterleaved: %v", lay.name, err)
		}
		stream := buf.Bytes()
		pageS := pageSeconds(b, stream)
		length := int64(lay.seconds * benchSampleRate)
		frame := benchSampleRate / 50 * lay.cfg.Channels * 2 // 20 ms of PCM
		rows := []struct {
			name    string
			target  int64
			exact   bool
			landing bool
		}{
			{"landing", length * 2 / 3, false, true},
			{"no-landing", 100000, false, false},
			{"exact", length / 2, true, false},
		}
		b.Run(lay.name, func(b *testing.B) {
			for _, row := range rows {
				b.Run(row.name, func(b *testing.B) {
					if !row.exact {
						requireSeekShape(b, stream, row.target, row.landing)
					}
					d, err := NewDecoder(bytes.NewReader(stream))
					if err != nil {
						b.Fatalf("NewDecoder: %v", err)
					}
					if _, err := d.Length(); err != nil {
						b.Fatalf("Length: %v", err)
					}
					out := make([]byte, frame)
					seek := d.SeekToSample
					if row.exact {
						seek = d.SeekToSampleExact
					}

					b.ReportAllocs()
					for b.Loop() {
						if _, err := seek(row.target); err != nil {
							b.Fatalf("seek to %d: %v", row.target, err)
						}
						if _, err := d.Read(out); err != nil {
							b.Fatalf("Read: %v", err)
						}
					}
					b.ReportMetric(pageS, "page_s")
				})
			}
		})
	}
}
