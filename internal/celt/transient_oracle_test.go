package celt

import (
	"encoding/binary"
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/tphakala/go-opus/internal/fixedmath"
)

// This file is the no-cgo oracle for the transient analysis passes (transientHighPass,
// transientForward, transientBackward). They leave out a clamp and merge the normalization
// pass into the next one, which is exact only for the range their operands have, and on 386
// and 32-bit ARM the libopus differential gate cannot run to check that.

// transientPassesRef is the frozen reference: the first part of the channel loop of
// transient_analysis (celt_encoder.c:322-399) as the C writes it.
func transientPassesRef(in []int32, inShift, forwardShift int) (tmp []int16, mean int32, maxE int16) {
	length := len(in)
	len2 := length / 2
	tmp = make([]int16, length)
	mem0, mem1 := int32(0), int32(0)
	for i := 0; i < length; i++ {
		x := fixedmath.SHR32(in[i], inShift)
		y := fixedmath.ADD32(mem0, x)
		mem0 = mem1 + y - fixedmath.SHL32(x, 1)
		mem1 = x - fixedmath.SHR32(y, 1)
		tmp[i] = fixedmath.SROUND16(y, 2)
	}
	for i := 0; i < 12; i++ {
		tmp[i] = 0
	}
	shift := 14 - fixedmath.Celt_ilog2(fixedmath.MAX16(1, celtMaxabs16Generic(tmp, length)))
	if shift != 0 {
		for i := 0; i < length; i++ {
			tmp[i] = fixedmath.SHL16(tmp[i], shift)
		}
	}
	mem0 = 0
	for i := 0; i < len2; i++ {
		x2 := fixedmath.PSHR32(fixedmath.MULT16_16(tmp[2*i], tmp[2*i])+
			fixedmath.MULT16_16(tmp[2*i+1], tmp[2*i+1]), 4)
		mean += fixedmath.PSHR32(x2, 12)
		mem0 = mem0 + fixedmath.PSHR32(x2-mem0, forwardShift)
		tmp[i] = fixedmath.EXTRACT16(fixedmath.PSHR32(mem0, 12))
	}
	mem0 = 0
	for i := len2 - 1; i >= 0; i-- {
		mem0 = mem0 + fixedmath.PSHR32(fixedmath.SHL32(fixedmath.EXTEND32(tmp[i]), 4)-mem0, 3)
		tmp[i] = fixedmath.EXTRACT16(fixedmath.PSHR32(mem0, 4))
		maxE = fixedmath.EXTRACT16(fixedmath.MAX16(int32(maxE), int32(tmp[i])))
	}
	return tmp[:len2], mean, maxE
}

// checkTransientPasses runs the three passes the way transientAnalysis does and compares the
// envelope, mean and maxE with transientPassesRef.
func checkTransientPasses(t *testing.T, name string, in []int32, forwardShift int) {
	t.Helper()
	inShift := fixedmath.IMAX(0, fixedmath.Celt_ilog2(1+celtMaxabs32(in, 0, len(in)))-14)
	wantTmp, wantMean, wantMax := transientPassesRef(in, inShift, forwardShift)
	tmp := make([]int16, len(in))
	transientHighPass(tmp, in, inShift)
	clear(tmp[:12])
	normShl := 2 * (14 - fixedmath.Celt_ilog2(fixedmath.MAX16(1, celtMaxabs16(tmp, len(tmp)))))
	mean := transientForward(tmp, normShl, forwardShift)
	tmp = tmp[:len(tmp)/2]
	maxE := transientBackward(tmp)
	if mean != wantMean || maxE != wantMax || !slices.Equal(tmp, wantTmp) {
		t.Fatalf("%s, %d samples, forward shift %d: mean %d max %d, want %d %d, same envelope %v",
			name, len(in), forwardShift, mean, maxE, wantMean, wantMax, slices.Equal(tmp, wantTmp))
	}
}

// transientWorstCase returns the input that drives the high-pass filter to its bound, |tmp|
// 27307 at full scale: h is the impulse response of the filter, and an input whose signs
// follow it backwards drives y to the sum of |h|.
func transientWorstCase(n int, amp int32) []int32 {
	h := make([]float64, n)
	var m0, m1 float64
	for i := range h {
		x := 0.0
		if i == 0 {
			x = 1
		}
		y := m0 + x
		m0 = m1 + y - 2*x
		m1 = x - y/2
		h[i] = y
	}
	in := make([]int32, n)
	for i := range in {
		in[i] = amp
		if h[n-1-i] < 0 {
			in[i] = -amp - 1
		}
	}
	return in
}

// TestTransientPassesMatchRef compares the passes with the C-shaped reference over noise of
// every magnitude, the worst case of the filter, silence and a click, at both forward
// shifts. The lengths are the ones the encoder uses, 120 to 960 plus the overlap, and two
// that are not a multiple of 4, one of them odd.
func TestTransientPassesMatchRef(t *testing.T) {
	r := rand.New(rand.NewSource(0x7A))
	for _, n := range []int{240, 360, 600, 1080, 242, 241} {
		for _, fs := range []int{4, 5} {
			for bits := 1; bits <= 32; bits++ {
				x := fillRandI32(r, n)
				for i := range x {
					x[i] >>= 32 - bits
				}
				x[r.Intn(n)] = 0
				checkTransientPasses(t, "noise", x, fs)
				// The peak is amp+1. One more would reach the next inShift, which halves x.
				amp := max(1, int32(1)<<(bits-1)-3)
				checkTransientPasses(t, "worst case", transientWorstCase(n, amp), fs)
			}
			checkTransientPasses(t, "zero", make([]int32, n), fs)
			one := make([]int32, n)
			one[n/2] = math.MaxInt32 - 1
			checkTransientPasses(t, "click", one, fs)
		}
	}
}

// FuzzTransientPasses compares the passes with the C-shaped reference over coverage-guided
// input: the bytes are 16-bit samples, repeated to fill the frame and shifted up by shl of
// 0 to 16, which reaches every inShift up to 16. The passes exclude MinInt32, so a sample
// that comes out as one is moved up by 1.
func FuzzTransientPasses(f *testing.F) {
	f.Add([]byte{0xff, 0x7f, 0xff, 0x7f, 0, 0x80, 0, 0x80}, uint8(0), false)
	f.Add([]byte{0xff, 0x7f, 1, 0x80}, uint8(16), true)
	f.Fuzz(func(t *testing.T, data []byte, shl uint8, weak bool) {
		if len(data) < 2 {
			return
		}
		in := make([]int32, 240)
		for i := range in {
			j := 2 * i % (len(data) &^ 1)
			in[i] = max(int32(int16(binary.LittleEndian.Uint16(data[j:])))<<(shl%17), -math.MaxInt32)
		}
		fs := 4
		if weak {
			fs = 5
		}
		checkTransientPasses(t, "fuzz", in, fs)
	})
}
