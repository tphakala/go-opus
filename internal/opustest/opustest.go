// Package opustest builds synthetic Opus packets for tests and holds the heap
// allocation counter the zero-allocation tests share, plus the short-slice probe
// (ProbeShort) that pins reslices bounded by len and the output gains the decoder
// tests use (Gains). The encoder emits CELT-only packets, so SILK and hybrid input
// for the decoder tests comes from here. It is imported only by _test.go files,
// never by library code.
package opustest

import "math/rand/v2"

// TOC configuration numbers of RFC 6716 section 3.1, Table 2.
var (
	// SILK is every SILK-only configuration: narrowband, mediumband and wideband
	// at 10, 20, 40 and 60 ms (configs 0 to 11).
	SILK = []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}

	// Hybrid is every hybrid configuration: super-wideband and fullband at 10 and
	// 20 ms (configs 12 to 15).
	Hybrid = []int{12, 13, 14, 15}

	// SILK20ms is the 20 ms SILK-only configurations: narrowband, mediumband and
	// wideband.
	SILK20ms = []int{1, 5, 9}

	// Hybrid20ms is the 20 ms hybrid configurations: super-wideband and fullband.
	Hybrid20ms = []int{13, 15}
)

// RandomPacket returns a code 0 packet whose TOC config is drawn from configs,
// with a random stereo flag and a random payload of minLen to maxLen bytes. The
// payload is arbitrary bytes, so it decodes as some SILK or hybrid frame or fails
// to; it is not valid encoder output. minLen must be at most maxLen.
//
// The draws from r are, in order: the config, the stereo flag, the payload length
// and then one per payload byte. Each is a fixed-bound IntN, so the same r state
// yields the same bytes on every architecture; tests that count on a particular
// sequence of packets (which decode paths it reaches) depend on that.
func RandomPacket(r *rand.Rand, configs []int, minLen, maxLen int) []byte {
	cfg := configs[r.IntN(len(configs))]
	stereo := r.IntN(2)
	p := make([]byte, 1+minLen+r.IntN(maxLen-minLen+1))
	p[0] = byte(cfg<<3 | stereo<<2)
	for i := 1; i < len(p); i++ {
		p[i] = byte(r.IntN(256))
	}
	return p
}
