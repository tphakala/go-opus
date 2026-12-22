package opus

import (
	"encoding/binary"
	"hash/fnv"
	"testing"
)

// goldenSine approximates a full-scale sine of a 32-bit phase with a parabola through its
// zeros and peaks. math.Sin would not do: its last bit depends on whether the compiler fuses
// a multiply and an add, and one different sample changes the packets after it.
func goldenSine(phase uint32) int32 {
	x := int32(phase) >> 16
	a := x
	if a < 0 {
		a = -a
	}
	return x * (32768 - a) >> 13
}

// goldenPCM returns ms milliseconds of interleaved PCM at rate, in thirteen segments that
// each drive a different part of the encoder. It uses integers only, so every GOARCH gets
// the same samples.
func goldenPCM(rate, channels, ms int) []int16 {
	n := rate / 1000 * ms
	pcm := make([]int16, n*channels)
	seg := n / 13
	rng := uint32(1)
	noise := func() int32 {
		rng = rng*1664525 + 1013904223
		return int32(rng) >> 16
	}
	hz := func(f, i int) uint32 { return uint32(uint64(f) * uint64(i) << 32 / uint64(rate)) }
	var decay int32
	for i := range n {
		var l, r int32
		switch i / seg {
		case 0: // digital silence
		case 1: // pitched and voiced, for the prefilter: a decaying pulse train at 220 Hz
			if hz(220, i) < hz(220, 1) {
				decay = 24000
			}
			decay -= decay >> 5
			l = decay * goldenSine(hz(1400, i)) >> 16
			r = l>>1 + noise()>>8
		case 2: // one pure tone, right channel in antiphase
			l = goldenSine(hz(440, i)) * 3 >> 2
			r = -l
		case 3: // a low tone, which makes tone_detect retry at longer delays
			l = goldenSine(hz(70, i)) >> 1
			r = l >> 2
		case 4: // full-scale square wave, left channel only
			l = 32767
			if hz(300, i) >= 1<<31 {
				l = -32768
			}
		case 5: // full-scale noise, independent channels
			l, r = noise(), noise()
		case 6: // clicks over a very quiet background
			l = noise() >> 12
			if i%(rate/80) < 4 {
				l = noise()
			}
			r = noise() >> 13
		case 7: // DC with one-bit noise
			l = 20000 + noise()&1
			r = -20000 - noise()&1
		case 8: // chord and noise, partly correlated channels
			l = (goldenSine(hz(523, i)) + goldenSine(hz(1319, i)) + goldenSine(hz(3136, i)) + noise()>>1) >> 3
			r = l>>1 + goldenSine(hz(2093, i))>>4
		case 9: // the same pitched signal at full level in both channels
			if hz(150, i) < hz(150, 1) {
				decay = 32000
			}
			decay -= decay >> 6
			l = decay * goldenSine(hz(900, i)) >> 15
			r = l
		case 10: // fades out from noise
			l = noise() * int32(seg-i%seg) / int32(seg)
			r = l >> 3
		case 11: // near silence
			l, r = noise()>>14, noise()>>14
		default: // sweep
			k := i % seg
			l = goldenSine(hz(200+k*rate/4/seg, k)) >> 1
			r = noise() >> 4
		}
		pcm[i*channels] = int16(max(-32768, min(32767, l)))
		if channels == 2 {
			pcm[i*channels+1] = int16(max(-32768, min(32767, r)))
		}
	}
	return pcm
}

// TestGoldenPackets pins the bytes of whole encodes, and of the decode of those packets
// with every ninth one lost, on every GOARCH. The libopus gate (-tags refc) proves the
// packets equal to the C on amd64 and arm64 but cannot run on 386 or 32-bit ARM, where
// other multiplies and kernels run; there this is the only test of a whole encode. A hash
// changes only when the emitted bytes or the decoded samples do, which breaks the
// bit-exactness contract unless libopus was re-pinned.
func TestGoldenPackets(t *testing.T) {
	for _, tc := range []struct {
		name         string
		cfg          EncoderConfig
		us           int // frame duration in microseconds
		packets, pcm uint64
	}{
		{"mono 60 ms 64k c10", EncoderConfig{SampleRate: 48000, Channels: 1, Bitrate: 64000, Complexity: 10}, 60000, 0xa485827fbc39d3e6, 0xfa2adbe9cc93cda6},
		{"mono 60 ms 64k c4", EncoderConfig{SampleRate: 48000, Channels: 1, Bitrate: 64000, Complexity: 4}, 60000, 0x74d3fafba5faa66f, 0xfcdb3d3ca473c8c5},
		{"mono 20 ms 128k c10", EncoderConfig{SampleRate: 48000, Channels: 1, Bitrate: 128000, Complexity: 10}, 20000, 0x7efb9c9dd24a8041, 0xb8da9c1981d24687},
		{"mono 2.5 ms 64k c10", EncoderConfig{SampleRate: 48000, Channels: 1, Bitrate: 64000, Complexity: 10}, 2500, 0x14f4b5d5704ff1d0, 0x56e92379a8f935c9},
		{"stereo 20 ms 96k c10", EncoderConfig{SampleRate: 48000, Channels: 2, Bitrate: 96000, Complexity: 10}, 20000, 0x9834d7d1fd362af6, 0xb6088a28d11142a4},
		{"stereo 10 ms 128k CBR c4", EncoderConfig{SampleRate: 48000, Channels: 2, Bitrate: 128000, CBR: true, Complexity: 4}, 10000, 0xafd4de5dd5952f1f, 0x6d0adc1973e19048},
		{"stereo 5 ms 48k c4", EncoderConfig{SampleRate: 48000, Channels: 2, Bitrate: 48000, ConstrainedVBR: true, Complexity: 4}, 5000, 0xf83bcf73a7e74226, 0x2b92e0e53b3cd187},
		{"mono 16 kHz 20 ms 16k c10", EncoderConfig{SampleRate: 16000, Channels: 1, Bitrate: 16000, Complexity: 10}, 20000, 0x0e9edfafca99eeac, 0x9ed24bb2bbca2967},
	} {
		t.Run(tc.name, func(t *testing.T) {
			enc, err := NewEncoder(tc.cfg)
			if err != nil {
				t.Fatal(err)
			}
			dec, err := NewDecoder(48000, tc.cfg.Channels)
			if err != nil {
				t.Fatal(err)
			}
			pcm := goldenPCM(tc.cfg.SampleRate, tc.cfg.Channels, 1560)
			frame := tc.cfg.SampleRate / 100 * tc.us / 10000 * tc.cfg.Channels
			out := make([]int16, 48*tc.us/1000*tc.cfg.Channels)
			buf := make([]byte, 4000)
			packets, decoded := fnv.New64a(), fnv.New64a()
			for i := 0; len(pcm) >= frame; i++ {
				n, err := enc.Encode(pcm[:frame], buf)
				if err != nil {
					t.Fatal(err)
				}
				pcm = pcm[frame:]
				packets.Write(binary.LittleEndian.AppendUint32(nil, uint32(n)))
				packets.Write(buf[:n])
				packets.Write(binary.LittleEndian.AppendUint32(nil, enc.FinalRange()))
				pkt := buf[:n]
				if i%9 == 5 {
					pkt = nil // lost: the decoder conceals it
				}
				if _, err := dec.Decode(pkt, out); err != nil {
					t.Fatal(err)
				}
				if err := binary.Write(decoded, binary.LittleEndian, out); err != nil {
					t.Fatal(err)
				}
			}
			if p, d := packets.Sum64(), decoded.Sum64(); p != tc.packets || d != tc.pcm {
				t.Errorf("packets %#018x, decoded %#018x, want %#018x, %#018x", p, d, tc.packets, tc.pcm)
			}
		})
	}
}
