package celt

import "testing"

// TestShortSlicePanics checks that the written reslices bound their slice by
// len, not cap: a slice one element short of its count, with spare capacity
// behind it, must panic without writing into that capacity, and an exact fit must
// not panic or write past its length. Each row drives one bounded statement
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
		sentinel int32
		call     func(s []int32, n int)
	}{
		{"intensityStereo X", 16, simdSentinel, func(s []int32, n int) {
			intensityStereo(m, s, make([]int32, n), bandE, 0, n)
		}},
		{"stereoSplit X", 16, simdSentinel, func(s []int32, n int) {
			stereoSplit(s, make([]int32, n), n)
		}},
		{"stereoSplit Y", 16, simdSentinel, func(s []int32, n int) {
			stereoSplit(make([]int32, n), s, n)
		}},
		{"stereoMerge low-energy Y", 16, 100, func(s []int32, n int) {
			clear(s)
			stereoMerge(make([]int32, n), s, 0, n)
		}},
		{"stereoMerge Y", 16, 100, func(s []int32, n int) {
			clear(s)
			x := make([]int32, n)
			for i := range x {
				x[i] = 1 << 14
			}
			stereoMerge(x, s, q31one, n)
		}},
		{"stereoMerge X", 16, 100, func(s []int32, n int) {
			clear(s)
			stereoMerge(s, make([]int32, n), q31one, n)
		}},
		{"celtPreemphasis fast inp", 64, simdSentinel, func(s []int32, n int) {
			var mem int32
			celtPreemphasis(pcm, 0, s, n, 1, 1, coef, &mem, 0)
		}},
		{"celtPreemphasis general inp", 64, simdSentinel, func(s []int32, n int) {
			var mem int32
			celtPreemphasis(pcm, 0, s, n, 1, 2, coef, &mem, 0)
		}},
		{"expRotation1 X", 16, simdSentinel, func(s []int32, n int) {
			expRotation1(s, n, 2, 23170, 23170)
		}},
		{"expRotation1Stride1 X", 16, simdSentinel, func(s []int32, n int) {
			expRotation1Stride1(s, n, 23170, 23170)
		}},
		{"combFilter passthrough y", 32, simdSentinel, func(s []int32, n int) {
			combFilter(s, 0, make([]int32, n), 0, 20, 20, n, 0, 0, 0, 0, 0, nil)
		}},
		{"combFilter constant y", 64, simdSentinel, func(s []int32, n int) {
			// Equal gains, periods and tapsets drop the overlap, and a period of
			// 40 with N = 64 reaches the blocked combFilterConst path.
			const T, xb = 40, 42
			combFilter(s, 0, make([]int32, xb+n), xb, T, T, n, 16384, 16384, 0, 0, len(window), window)
		}},
		{"normaliseBands X", int(m.eBands[m.nbEBands]), simdSentinel, func(s []int32, n int) {
			normaliseBands(m, make([]int32, n), s, bandE, m.nbEBands, 1, 1)
		}},
		{"combFilter g1 == 0 tail y", 32, simdSentinel, func(s []int32, n int) {
			const xb = combfilterMinperiod + 2
			combFilter(s, 0, make([]int32, xb+n), xb, combfilterMinperiod, combfilterMinperiod, n,
				16384, 0, 0, 0, len(window), window)
		}},
	}
	for _, r := range rows {
		backing := make([]int32, r.n+4)
		for _, l := range []int{r.n - 1, r.n} {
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
}
