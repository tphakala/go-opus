package opusenc

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/tphakala/go-opus/internal/fixedmath"
)

func TestCeltMaxabs16(t *testing.T) {
	tests := []struct {
		name string
		x    []int16
		n    int
		want int32
	}{
		{"mixed sign, negative peak", []int16{3, -5, 2}, 3, 5},
		{"all positive", []int16{1, 2, 3}, 3, 3},
		{"all negative", []int16{-10, -2}, 2, 10},
		{"positive and negative equal", []int16{4, -4}, 2, 4},
		{"-32768 needs 17 bits", []int16{-32768, 5}, 2, 32768},
		{"n shorter than slice ignores tail", []int16{1, 2, 99}, 2, 2},
		{"n zero is empty window", []int16{7, 8, 9}, 0, 0},
		{"empty slice", []int16{}, 0, 0},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := celtMaxabs16(tc.x, tc.n); got != tc.want {
				t.Errorf("celtMaxabs16(%v, %d) = %d, want %d", tc.x, tc.n, got, tc.want)
			}
		})
	}
}

func TestCeltMaxabs16GuardPanics(t *testing.T) {
	tests := []struct {
		name string
		x    []int16
		n    int
	}{
		// Without spare capacity the reslice would panic even with the guard gone.
		{"n exceeds len", make([]int16, 2, 4), 3},
		{"negative n", []int16{1, 2}, -1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Errorf("celtMaxabs16(%v, %d) did not panic", tc.x, tc.n)
				}
			}()
			celtMaxabs16(tc.x, tc.n)
		})
	}
}

func TestIsDigitalSilence(t *testing.T) {
	silent := make([]int16, 960)
	if !isDigitalSilence(silent, 480, 2) {
		t.Error("all-zero frame reported as non-silent")
	}

	active := make([]int16, 960)
	active[123] = 1
	if isDigitalSilence(active, 480, 2) {
		t.Error("frame with a nonzero sample reported as silent")
	}
}

func TestComputeFrameEnergy(t *testing.T) {
	// All-zero frame has zero energy.
	if got := computeFrameEnergy(make([]int16, 960), 480, 2); got != 0 {
		t.Errorf("computeFrameEnergy(zeros) = %d, want 0", got)
	}

	// Constant amplitude with shift == 0: energy reduces to c*c exactly. For c=100,
	// length=480: shift = IMAX(0, (ilog2(101)<<1)+ilog2(480)-28) = IMAX(0, 12+8-28) = 0,
	// so energy = sum(c*c)/length = c*c = 10000. Same length, mono or stereo.
	const c = int16(100)
	const wantEnergy = int32(10000)
	for _, cfg := range []struct {
		name             string
		frameSize, chans int
	}{
		{"mono 480", 480, 1},
		{"stereo 240", 240, 2},
	} {
		t.Run(cfg.name, func(t *testing.T) {
			pcm := make([]int16, cfg.frameSize*cfg.chans)
			for i := range pcm {
				pcm[i] = c
			}
			if got := computeFrameEnergy(pcm, cfg.frameSize, cfg.chans); got != wantEnergy {
				t.Errorf("computeFrameEnergy(const %d) = %d, want %d", c, got, wantEnergy)
			}
		})
	}
}

func TestComputeFrameEnergyGuardPanics(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("computeFrameEnergy with length exceeding len(pcm) did not panic")
		}
	}()
	// frameSize*channels = 240*2 = 480 > len(pcm) = 100. The capacity covers the
	// frame, so only the guard can panic.
	computeFrameEnergy(make([]int16, 100, 480), 240, 2)
}

// TestComputeFrameEnergyMatchesScalar compares computeFrameEnergy with
// computeFrameEnergyGeneric over frame lengths from 1 to 64 and the encoder's frame
// sizes up to 120 ms of 48 kHz stereo, mono and stereo, for constant, extreme and
// random amplitudes. It fails unless every shift from 0 to 15 was reached:
// TestComputeFrameEnergy reaches only shift 0.
func TestComputeFrameEnergyMatchesScalar(t *testing.T) {
	r := rand.New(rand.NewPCG(0x85, 0x9e3779b97f4a7c15))
	lengths := []int{120, 240, 480, 960, 1920, 2880, 5760, 11520}
	for n := 1; n <= 64; n++ {
		lengths = append(lengths, n)
	}
	patterns := []struct {
		name string
		f    func(i, k int) int16
	}{
		{"constant", func(_, k int) int16 { return int16(1<<k - 1) }},
		{"random", func(_, k int) int16 { return int16(r.IntN(1<<(k+1)) - 1<<k) }},
		{"all MinInt16", func(_, _ int) int16 { return math.MinInt16 }},
		{"one MinInt16", func(i, k int) int16 {
			if i == 0 {
				return math.MinInt16
			}
			return int16(r.IntN(1<<k + 1))
		}},
		{"alternating extremes", func(i, _ int) int16 {
			if i%2 == 0 {
				return math.MinInt16
			}
			return math.MaxInt16
		}},
	}
	var shifts [16]bool
	for _, n := range lengths {
		for _, channels := range []int{1, 2} {
			if n%channels != 0 {
				continue
			}
			for _, p := range patterns {
				for k := 0; k <= 15; k++ {
					pcm := make([]int16, n)
					for i := range pcm {
						pcm[i] = p.f(i, k)
					}
					got := computeFrameEnergy(pcm, n/channels, channels)
					want := computeFrameEnergyGeneric(pcm, n/channels, channels)
					if got != want {
						t.Fatalf("n=%d channels=%d %s k=%d: got %d, want %d", n, channels, p.name, k, got, want)
					}
					peak := celtMaxabs16(pcm, n)
					shifts[max(0, (fixedmath.Celt_ilog2(1+peak)<<1)+fixedmath.Celt_ilog2(int32(n))-28)] = true
				}
			}
		}
	}
	for s, ok := range shifts {
		if !ok {
			t.Errorf("shift %d never reached", s)
		}
	}
}

// FuzzComputeFrameEnergy compares computeFrameEnergy with its scalar reference on
// fuzzed samples, read as little-endian int16, up to 120 ms of 48 kHz stereo.
func FuzzComputeFrameEnergy(f *testing.F) {
	f.Add([]byte{0x00, 0x80}, false)
	f.Add([]byte{0x00, 0x80, 0xff, 0x7f, 0x00, 0x80, 0xff, 0x7f}, true)
	f.Add(make([]byte, 960), true)
	f.Fuzz(func(t *testing.T, data []byte, stereo bool) {
		n := min(len(data)/2, 11520)
		if n == 0 {
			// Both divide by the zero length, as the C does.
			return
		}
		pcm := make([]int16, n)
		for i := range pcm {
			pcm[i] = int16(binary.LittleEndian.Uint16(data[2*i:]))
		}
		channels := 1
		if stereo && n%2 == 0 {
			channels = 2
		}
		got := computeFrameEnergy(pcm, n/channels, channels)
		want := computeFrameEnergyGeneric(pcm, n/channels, channels)
		if got != want {
			t.Fatalf("n=%d channels=%d: got %d, want %d", n, channels, got, want)
		}
	})
}
