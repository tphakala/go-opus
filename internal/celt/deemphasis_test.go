package celt

import (
	"math"
	"math/rand/v2"
	"slices"
	"strconv"
	"testing"

	"github.com/tphakala/go-opus/internal/opustest"
)

// deemphInput fills n samples of one input class. Channels are drawn from the
// same generator in turn, so a lane swap shows up as a mismatch.
func deemphInput(r *rand.Rand, class string, n int) []int32 {
	out := make([]int32, n)
	for i := range out {
		out[i] = deemphSample(r, class, i)
	}
	return out
}

func deemphSample(r *rand.Rand, class string, i int) int32 {
	switch class {
	case "random-int32":
		return int32(r.Uint32())
	case "within-sigsat":
		return int32(r.IntN(2*sigSat+1)) - sigSat
	case "small":
		return int32(r.IntN(1<<27+1)) - 1<<26
	case "near-sigsat":
		vals := [...]int32{sigSat, -sigSat, sigSat - 1, -(sigSat - 1), sigSat + 1, -(sigSat + 1), sigSat - 4096, -(sigSat - 4096)}
		return vals[r.IntN(len(vals))]
	default: // int32-extremes
		vals := [...]int32{math.MinInt32, math.MaxInt32, 0}
		return vals[(i+r.IntN(2))%len(vals)]
	}
}

// TestDeemphasisMatchesGeneric checks that the mono and stereo loops of deemphasis
// (downsample 1, accum 0) equal the general loop, in PCM and in the carried filter memory.
// Every class but "small" reaches the clamp.
func TestDeemphasisMatchesGeneric(t *testing.T) {
	classes := []string{"random-int32", "within-sigsat", "small", "near-sigsat", "int32-extremes"}
	coef := mode48000_960.preemph
	const frames = 4
	const sentinel = int16(0x5a5a)
	for _, C := range []int{1, 2} {
		for _, n := range []int{120, 240, 480, 960} {
			for _, class := range classes {
				r := rand.New(rand.NewPCG(uint64(n), 105))
				var mem [2]int32
				for c := range mem {
					mem[c] = deemphSample(r, class, c)
				}
				wantMem := mem
				for f := range frames {
					in := [][]int32{deemphInput(r, class, n), deemphInput(r, class, n)}[:C]
					got := make([]int16, C*n+8)
					for i := range got {
						got[i] = sentinel
					}
					want := slices.Clone(got)
					deemphasisGeneric(in, want, n, C, 1, coef[0], &wantMem, 0, new(scratch))
					deemphasis(in, got, n, C, 1, coef, &mem, 0, new(scratch))
					for i := range got {
						if got[i] != want[i] {
							t.Fatalf("C=%d N=%d class=%s frame=%d: pcm[%d] = %d, want %d", C, n, class, f, i, got[i], want[i])
						}
					}
					if mem != wantMem {
						t.Fatalf("C=%d N=%d class=%s frame=%d: mem = %v, want %v", C, n, class, f, mem, wantMem)
					}
				}
			}
		}
	}
}

// TestDeemphasisShortSlicePanics checks that the mono and stereo loops bound their output
// by len(pcm), not cap(pcm): a pcm one sample short must panic like the general loop's
// strided stores without writing into the spare capacity, and an exact fit must not panic
// or write past its length. The input and the sentinel are nonzero, so any stray store
// changes a spare element. The mono loop bounds its input by len as well.
func TestDeemphasisShortSlicePanics(t *testing.T) {
	const n = 120
	r := rand.New(rand.NewPCG(1, 105))
	in := [][]int32{deemphInput(r, "within-sigsat", n), deemphInput(r, "within-sigsat", n)}
	for C := 1; C <= 2; C++ {
		opustest.ProbeShort(t, "deemphasis C="+strconv.Itoa(C), C*n, C*n-1, int16(0x5a5a), func(s []int16, _ int) {
			var mem [2]int32
			deemphasis(in[:C], s, n, C, 1, mode48000_960.preemph, &mem, 0, new(scratch))
		})
	}
	opustest.ProbeShort(t, "deemphasisMono input", n, n-1, int32(1), func(s []int32, _ int) {
		var mem [2]int32
		deemphasisMono(s, make([]int16, n), n, mode48000_960.preemph[0], &mem)
	})
}

func BenchmarkDeemphasisStereo(b *testing.B) {
	coef := mode48000_960.preemph
	for _, n := range []int{120, 960} {
		b.Run("N="+strconv.Itoa(n), func(b *testing.B) {
			r := rand.New(rand.NewPCG(uint64(n), 105))
			in := [][]int32{deemphInput(r, "within-sigsat", n), deemphInput(r, "within-sigsat", n)}
			pcm := make([]int16, 2*n)
			var mem [2]int32
			sc := new(scratch)
			b.ReportAllocs()
			for b.Loop() {
				deemphasis(in, pcm, n, 2, 1, coef, &mem, 0, sc)
			}
		})
	}
}
