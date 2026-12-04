package oggopus

import (
	"bytes"
	"encoding/binary"
	"io"
	"os"
	"path/filepath"
	"testing"
)

// vectorsDir is the extracted RFC 8251 bitstream set, relative to this package, the
// same directory opus/conformance_test.go reads. scripts/fetch-vectors.sh fetches it.
const vectorsDir = "../testdata/vectors/opus_newvectors"

const (
	// silkSeekWindow is how many samples per channel each target reads back.
	silkSeekWindow = 2 * 48000
	// silkSeekTargets is the number of seek targets per vector and page layout.
	silkSeekTargets = 24

	// silkSeekMaxDiff and silkSeekSettle bound how far SeekToSample output may sit
	// from sequential decoding of the same SILK and hybrid streams: the largest
	// absolute sample difference, and the number of samples after the target from
	// which no difference may remain. Measured with -v at seekPreRoll = 61440 over
	// the targets above, for both page layouts: the largest difference is 0 on vector
	// 02, 44 on 05 and 31 on 12, and the latest differing sample is 28188 samples
	// after its target (vector 05). The bounds are at least twice those maxima. At
	// seekPreRoll = 3840 (80 ms) the largest differences are 1151 (vector 02), 1581 (05)
	// and 1597 (12), and every vector still differs 48000 samples after a target.
	silkSeekMaxDiff = 128
	silkSeekSettle  = 64000
)

// vectorStream returns the named RFC 8251 vector (01..12) as an Ogg Opus stream, with
// every packet muxed at its own duration and no end trim. The vectors mix mono and
// stereo packets and frame durations from 10 to 60 ms, so the head declares two
// channels, as the stereo conformance decode does. It skips the test when the vectors
// are not fetched.
func vectorStream(t *testing.T, name string) []byte {
	t.Helper()
	path := filepath.Join(vectorsDir, "testvector"+name+".bit")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Skipf("conformance vector %s not present (%v); run task vectors", name, err)
	}
	const preSkip = 312
	var buf bytes.Buffer
	cw, err := newContainerWriter(&buf, 0xCAFEBABE, testHead(2, preSkip), opusTags{vendor: "go-opus"})
	if err != nil {
		t.Fatalf("newContainerWriter: %v", err)
	}
	var total int64
	// opus_demo records: 4-byte big-endian length, 4-byte final range, payload. A
	// zero length marks a lost frame and carries no packet.
	for off := 0; off+8 <= len(data); {
		n := int(binary.BigEndian.Uint32(data[off:]))
		off += 8
		if n == 0 {
			continue
		}
		if off+n > len(data) {
			t.Fatalf("vector %s: truncated record at offset %d", name, off)
		}
		pkt := data[off : off+n]
		off += n
		samples, err := packetSamples48k(pkt)
		if err != nil {
			t.Fatalf("vector %s: %v", name, err)
		}
		if err := cw.writePacket(pkt, samples); err != nil {
			t.Fatalf("vector %s: writePacket: %v", name, err)
		}
		total += int64(samples)
	}
	if err := cw.close(total - preSkip); err != nil {
		t.Fatalf("vector %s: close: %v", name, err)
	}
	return buf.Bytes()
}

// TestSeekConvergesOnSILKAndHybrid pins that SeekToSample, which rebuilds the codec
// state from seekPreRoll samples of pre-roll, matches sequential decoding of real
// libopus SILK and hybrid output: within silkSeekMaxDiff everywhere and exactly from
// silkSeekSettle samples after the target. The other seek accuracy tests use this
// package's own CELT-only encoder, so a pre-roll too short for SILK's LPC, LTP and
// stereo prediction state, or a codec reset that leaves hybrid or mode-transition
// state behind, would pass them. Vectors 02 (SILK NB), 05 (hybrid SWB) and 12 (SILK
// NB, MB and WB with hybrid transitions) are the SILK and hybrid streams of the RFC
// 8251 set.
func TestSeekConvergesOnSILKAndHybrid(t *testing.T) {
	if _, err := os.Stat(vectorsDir); err != nil {
		t.Skipf("conformance vectors not present (%v); run task vectors", err)
	}
	for _, name := range []string{"02", "05", "12"} {
		base := vectorStream(t, name)
		want := bytesToInt16s(streamingDecode(t, base))
		length := int64(len(want) / 2)
		for _, o := range []*repageOpts{{maxSegs: 1}, {maxSegs: 3}} {
			stream := repage(t, base, o)
			maxDiff, differing, latest := 0, 0, -1
			for k := 1; k <= silkSeekTargets; k++ {
				n := seekPreRoll + (length-seekPreRoll-silkSeekWindow)*int64(k)/silkSeekTargets
				d := seekDecoder(t, stream)
				if _, err := d.Length(); err != nil {
					t.Fatalf("vector %s segs=%d: Length: %v", name, o.maxSegs, err)
				}
				if _, have, err := d.chooseLanding(n - seekPreRoll); err != nil || !have {
					t.Fatalf("vector %s segs=%d n=%d: no landing page (have %v, err %v): the seek would rewind instead of rebuilding the pre-roll", name, o.maxSegs, n, have, err)
				}
				if _, err := d.SeekToSample(n); err != nil {
					t.Fatalf("vector %s segs=%d: SeekToSample(%d): %v", name, o.maxSegs, n, err)
				}
				got := make([]byte, 2*2*silkSeekWindow)
				if _, err := io.ReadFull(d, got); err != nil {
					t.Fatalf("vector %s segs=%d n=%d: read after seek: %v", name, o.maxSegs, n, err)
				}
				gotS, ref := bytesToInt16s(got), want[2*n:2*(n+silkSeekWindow)]
				worst := 0
				for i := range gotS {
					if diff := absDiff16(gotS[i], ref[i]); diff > 0 {
						worst = max(worst, diff)
						latest = max(latest, i/2)
						if i/2 >= silkSeekSettle {
							t.Errorf("vector %s segs=%d n=%d: sample %d after the target still differs from sequential decoding by %d, want none from %d", name, o.maxSegs, n, i/2, diff, silkSeekSettle)
							break
						}
					}
				}
				if worst > 0 {
					differing++
				}
				maxDiff = max(maxDiff, worst)
				if worst > silkSeekMaxDiff {
					t.Errorf("vector %s segs=%d n=%d: max abs difference %d from sequential decoding exceeds %d", name, o.maxSegs, n, worst, silkSeekMaxDiff)
				}
			}
			t.Logf("vector %s segs=%d: max abs diff %d, %d of %d targets differ, latest differing sample %d after its target",
				name, o.maxSegs, maxDiff, differing, silkSeekTargets, latest)
		}
	}
}
