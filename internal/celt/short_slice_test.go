package celt

import (
	"testing"

	"github.com/tphakala/go-opus/internal/rangecoding"
)

// TestShortSlicePanics checks that the written reslices bound their slice by
// len, not cap: a slice one element short of its count (unless the row sets a
// shorter length), with spare capacity behind it, must panic without writing
// into that capacity, and an exact fit must not panic or write past its length. Each row drives one bounded statement
// through the branch that holds it. A two-index reslice checks only capacity, so
// without the bound these calls write into the spare elements of a pooled buffer
// and nothing else notices.
func TestShortSlicePanics(t *testing.T) {
	m := &mode48000_960
	bandE := make([]int32, 2*m.nbEBands)
	for i := range bandE {
		bandE[i] = 1 << 10
	}
	window := make([]int16, 8)
	for i := range window {
		window[i] = int16(4096 * (i + 1))
	}
	pcm := make([]int16, 2*64)
	for i := range pcm {
		pcm[i] = 1000
	}
	coef := m.preemph[:]

	// coarse runs quantCoarseEnergy with s as oldEBands or as error. The intra
	// path (forceIntra) copies both back after an intra pass over every band;
	// effEnd below nbEBands keeps the loss distortion off the last element. The
	// two-pass path stops one band short so the inter pass does not index the
	// last element first, and its inputs make the intra pass win, which the
	// exact fit asserts so the row cannot stop reaching the copy back.
	coarse := func(n int, forceIntra bool, old, errS []int32) {
		s := old
		if s == nil {
			s = errS
		}
		oldPat := func(i int) int32 { return int32(i) << 20 }
		eBand := oldPat
		end, twoPass, force := n, 0, 1
		if !forceIntra {
			oldPat = func(i int) int32 {
				if i%2 == 0 {
					return 12 << 24
				}
				return -(8 << 24)
			}
			eBand = func(int) int32 { return 5 << 24 }
			end, twoPass, force = n-1, 1, 0
		}
		eBands := make([]int32, n)
		for i := range eBands {
			eBands[i] = eBand(i)
		}
		if old == nil {
			old = make([]int32, n)
		}
		for i := range old {
			old[i] = oldPat(i)
		}
		if errS == nil {
			errS = make([]int32, n)
		}
		var enc rangecoding.Encoder
		enc.Init(make([]byte, 1275))
		var delayedIntra int32
		r := quantCoarseEnergy(m, 0, end, n-1, eBands, old, 1275*8, errS, &enc, 1, 3, 1275,
			force, &delayedIntra, twoPass, 0, 0, &scratch{})
		if !forceIntra && len(s) == n && r != 1 {
			t.Errorf("quantCoarseEnergy two-pass: intra did not win, so the row no longer reaches the copy back")
		}
	}

	// stereoMerge reads Y through celtInnerProdNormShift, which does not bound
	// by len, so a short Y is read into its spare capacity before the branch is
	// chosen. Those rows use a sentinel of 100, whose square shifted by 20 is
	// 0, so the spare elements cannot move the branch. mid 0 gives El = Er = 0,
	// below the 6e-4 threshold (low-energy copy); mid q31one puts both above it.
	// The Y row gives X a nonzero value so the main loop's Y store differs
	// from the spare element it would overwrite.
	rows := []struct {
		name     string
		n        int
		short    int // short length to probe; 0 means n-1
		sentinel int32
		call     func(s []int32, n int)
	}{
		{"intensityStereo X", 16, 0, simdSentinel, func(s []int32, n int) {
			intensityStereo(m, s, make([]int32, n), bandE, 0, n)
		}},
		{"stereoSplit X", 16, 0, simdSentinel, func(s []int32, n int) {
			stereoSplit(s, make([]int32, n), n)
		}},
		{"stereoSplit Y", 16, 0, simdSentinel, func(s []int32, n int) {
			stereoSplit(make([]int32, n), s, n)
		}},
		{"stereoMerge low-energy Y", 16, 0, 100, func(s []int32, n int) {
			clear(s)
			stereoMerge(make([]int32, n), s, 0, n)
		}},
		{"stereoMerge Y", 16, 0, 100, func(s []int32, n int) {
			clear(s)
			x := make([]int32, n)
			for i := range x {
				x[i] = 1 << 14
			}
			stereoMerge(x, s, q31one, n)
		}},
		{"stereoMerge X", 16, 0, 100, func(s []int32, n int) {
			clear(s)
			stereoMerge(s, make([]int32, n), q31one, n)
		}},
		{"celtPreemphasis fast inp", 64, 0, simdSentinel, func(s []int32, n int) {
			var mem int32
			celtPreemphasis(pcm, 0, s, n, 1, 1, coef, &mem, 0)
		}},
		{"celtPreemphasis general inp", 64, 0, simdSentinel, func(s []int32, n int) {
			var mem int32
			celtPreemphasis(pcm, 0, s, n, 1, 2, coef, &mem, 0)
		}},
		{"expRotation1 X", 16, 0, simdSentinel, func(s []int32, n int) {
			expRotation1(s, n, 2, 23170, 23170)
		}},
		{"expRotation1Stride1 X", 16, 0, simdSentinel, func(s []int32, n int) {
			expRotation1Stride1(s, n, 23170, 23170)
		}},
		{"combFilter passthrough y", 32, 0, simdSentinel, func(s []int32, n int) {
			combFilter(s, 0, make([]int32, n), 0, 20, 20, n, 0, 0, 0, 0, 0, nil)
		}},
		{"combFilter constant y", 64, 0, simdSentinel, func(s []int32, n int) {
			// Equal gains, periods and tapsets drop the overlap, and a period of
			// 40 with N = 64 reaches the blocked combFilterConst path.
			const T, xb = 40, 42
			combFilter(s, 0, make([]int32, xb+n), xb, T, T, n, 16384, 16384, 0, 0, len(window), window)
		}},
		{"normaliseBands X", int(m.eBands[m.nbEBands]), 0, simdSentinel, func(s []int32, n int) {
			normaliseBands(m, make([]int32, n), s, bandE, m.nbEBands, 1, 1)
		}},
		{"combFilter g1 == 0 tail y", 32, 0, simdSentinel, func(s []int32, n int) {
			const xb = combfilterMinperiod + 2
			combFilter(s, 0, make([]int32, xb+n), xb, combfilterMinperiod, combfilterMinperiod, n,
				16384, 0, 0, 0, len(window), window)
		}},
		{"specialHybridFolding norm", 12, 0, simdSentinel, func(s []int32, n int) {
			// start 17 with M 1 gives n1 8 and n2 12 (eBands 40, 48, 60), so the
			// copy runs; clear makes the copied value differ from the sentinel.
			clear(s)
			specialHybridFolding(m, s, make([]int32, n), 17, 1, 0)
		}},
		{"specialHybridFolding norm2", 12, 0, simdSentinel, func(s []int32, n int) {
			clear(s)
			specialHybridFolding(m, make([]int32, n), s, 17, 1, 1)
		}},
		{"runPrefilter prefilterMem", combfilterMaxperiod, 0, simdSentinel, func(s []int32, n int) {
			// N 120 is below maxPeriod, so the memory update takes the move
			// branch; enabled 0 skips the pitch search.
			st := NewEncoder(48000, 1)
			var pitch, qgain int
			var gain int16
			st.runPrefilter(make([]int32, 120+m.overlap), s, 1, 120, 0, &pitch, &gain, &qgain, 0, 0, 0, 100, 0, 0)
		}},
		{"runPrefilter in", 120 + m.overlap, m.overlap - 1, simdSentinel, func(s []int32, n int) {
			// The overlap copy into in is reached before any other write past
			// len(in) only when in is shorter than the overlap itself.
			st := NewEncoder(48000, 1)
			var pitch, qgain int
			var gain int16
			st.runPrefilter(s, make([]int32, combfilterMaxperiod), 1, 120, 0, &pitch, &gain, &qgain, 0, 0, 0, 100, 0, 0)
		}},
		{"quantCoarseEnergy intra error", m.nbEBands, 0, simdSentinel, func(s []int32, n int) {
			coarse(n, true, nil, s)
		}},
		{"quantCoarseEnergy intra oldEBands", m.nbEBands, 0, simdSentinel, func(s []int32, n int) {
			coarse(n, true, s, nil)
		}},
		{"quantCoarseEnergy two-pass error", m.nbEBands, 0, simdSentinel, func(s []int32, n int) {
			coarse(n, false, nil, s)
		}},
		{"quantCoarseEnergy two-pass oldEBands", m.nbEBands, 0, simdSentinel, func(s []int32, n int) {
			// The spare element written on an unbounded copy back is the
			// sentinel read into the intra copy, so only the missing panic shows.
			coarse(n, false, s, nil)
		}},
	}
	for _, r := range rows {
		backing := make([]int32, r.n+4)
		short := r.short
		if short == 0 {
			short = r.n - 1
		}
		for _, l := range []int{short, r.n} {
			wantPanic := l < r.n
			for i := range backing {
				backing[i] = r.sentinel
			}
			panicked := panics(func() { r.call(backing[:l], r.n) })
			if panicked != wantPanic {
				t.Errorf("%s len=%d cap=%d: panic=%v, want %v", r.name, l, cap(backing), panicked, wantPanic)
			}
			for i := l; i < len(backing); i++ {
				if backing[i] != r.sentinel {
					t.Errorf("%s len=%d: spare backing[%d] written (%d)", r.name, l, i, backing[i])
					break
				}
			}
		}
	}

	// denormaliseBands clears freq from the last band end up to N, so any freq
	// shorter than N panics there. Its band windows must panic first, before a
	// freq one element short of the last band end is written into its spare
	// capacity.
	bandEnd := int(m.eBands[m.nbEBands])
	backing := make([]int32, bandEnd+4)
	for i := range backing {
		backing[i] = simdSentinel
	}
	X := make([]int32, bandEnd)
	for i := range X {
		X[i] = 1 << 10
	}
	if !panics(func() { denormaliseBands(m, X, backing[:bandEnd-1], bandE, 0, m.nbEBands, 1, 1, 0) }) {
		t.Errorf("denormaliseBands len(freq)=%d: no panic", bandEnd-1)
	}
	for i := bandEnd - 1; i < len(backing); i++ {
		if backing[i] != simdSentinel {
			t.Errorf("denormaliseBands len(freq)=%d: spare freq[%d] written (%d)", bandEnd-1, i, backing[i])
			break
		}
	}

	// Encode sets its range coder over compressed[:nbCompressedBytes], so a
	// compressed one byte short must panic instead of the coder writing its
	// spare capacity. The fill is neither the poison fill nor the zero that
	// ec_enc_done writes. A fresh encoder keeps vbr 0 and the bitrate at its
	// maximum, so neither clamp moves nbCompressedBytes off 40.
	const nbBytes = 40
	in := make([]int16, 960)
	for i := range in {
		in[i] = int16((i*97)%2000 - 1000)
	}
	packet := make([]byte, nbBytes+4)
	for _, l := range []int{nbBytes - 1, nbBytes} {
		for i := range packet {
			packet[i] = 0xA5
		}
		var ret int
		panicked := panics(func() { ret = NewEncoder(48000, 1).Encode(in, 960, packet[:l], nbBytes) })
		if wantPanic := l < nbBytes; panicked != wantPanic {
			t.Errorf("Encode len(compressed)=%d: panic=%v, want %v", l, panicked, wantPanic)
		}
		if l == nbBytes && ret != nbBytes {
			t.Errorf("Encode len(compressed)=%d: returned %d, want %d", l, ret, nbBytes)
		}
		for i := l; i < len(packet); i++ {
			if packet[i] != 0xA5 {
				t.Errorf("Encode len(compressed)=%d: spare compressed[%d] written (%#x)", l, i, packet[i])
				break
			}
		}
	}
}
