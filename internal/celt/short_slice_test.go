package celt

import (
	"testing"

	"github.com/tphakala/go-opus/internal/opustest"
	"github.com/tphakala/go-opus/internal/rangecoding"
)

// TestShortSlicePanics checks that reslices bound their slice by len, not cap: a
// short slice with spare capacity behind it must panic without writing into that
// capacity, and an exact fit must not panic or write past its length. Each row
// drives one bounded statement through the branch that holds it. A two-index
// reslice checks only capacity, so without the bound these calls write into the
// spare elements of a pooled buffer, or read stale samples from them, and
// nothing else notices.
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

	// coarse runs quantCoarseEnergy with s as oldEBands (asOld) or as error.
	// The intra path (forceIntra) copies both back after an intra pass over
	// every band; effEnd below nbEBands keeps the loss distortion off the last
	// element. The two-pass path stops one band short so the inter pass does
	// not index the last element first, and its inputs make the intra pass
	// win, which the exact fit asserts so the row cannot stop reaching the copy
	// back.
	coarse := func(s []int32, n int, forceIntra, asOld bool) {
		eBands, old, errS := make([]int32, n), make([]int32, n), make([]int32, n)
		if asOld {
			old = s
		} else {
			errS = s
		}
		for i := range old {
			switch {
			case forceIntra:
				old[i] = int32(i) << 20
			case i%2 == 0:
				old[i] = 12 << 24
			default:
				old[i] = -(8 << 24)
			}
		}
		for i := range eBands {
			if forceIntra {
				eBands[i] = int32(i) << 20
			} else {
				eBands[i] = 5 << 24
			}
		}
		end, twoPass, force := n, 0, 1
		if !forceIntra {
			end, twoPass, force = n-1, 1, 0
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
		{"celtPreemphasis stereo inp", 64, simdSentinel, func(s []int32, n int) {
			var mem int32
			celtPreemphasis(pcm, 1, s, n, 2, 1, coef, &mem, 0)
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
		{"expRotation X", 16, simdSentinel, func(s []int32, n int) {
			expRotation(s, n, 1, 1, 2, spreadNormal)
		}},
		{"RenormaliseVector X", 16, simdSentinel, func(s []int32, n int) {
			RenormaliseVector(s, n, q31one)
		}},
		{"normScaledown X", 16, simdSentinel, func(s []int32, n int) {
			normScaledown(s, n, normShift-14)
		}},
		{"normaliseResidual X", 16, simdSentinel, func(s []int32, n int) {
			normaliseResidual(make([]int32, n), s, n, 1, q31one)
		}},
		{"normaliseResidual iy", 16, simdSentinel, func(s []int32, n int) {
			normaliseResidual(s, make([]int32, n), n, 1, q31one)
		}},
		{"quantBand lowbandOut", 16, simdSentinel, func(s []int32, n int) {
			// Band 8 has 16 values at LM 3. Without bits and without fill the band is
			// cleared, so the folding scale writes zeros over the sentinel.
			ctx := bandCtx{resynth: 1, m: m, i: 8, spread: spreadNormal}
			quantBand(&ctx, make([]int32, n), n, 0, 1, nil, 3, s, q31one, nil, 0)
		}},
		{"opPvqSearch X", 16, simdSentinel, func(s []int32, n int) {
			opPvqSearch(s, make([]int32, n), 3, n, &scratch{})
		}},
		{"opPvqSearch iy", 16, simdSentinel, func(s []int32, n int) {
			opPvqSearch(make([]int32, n), s, 3, n, &scratch{})
		}},
		{"computeBandEnergies bandE", m.nbEBands, simdSentinel, func(s []int32, n int) {
			computeBandEnergies(m, make([]int32, m.shortMdctSize), s, n, 1, 0, 0)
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
		{"specialHybridFolding norm", 12, simdSentinel, func(s []int32, n int) {
			// start 17 with M 1 gives n1 8 and n2 12 (eBands 40, 48, 60), so the
			// copy runs; clear makes the copied value differ from the sentinel.
			clear(s)
			specialHybridFolding(m, s, make([]int32, n), 17, 1, 0)
		}},
		{"specialHybridFolding norm2", 12, simdSentinel, func(s []int32, n int) {
			clear(s)
			specialHybridFolding(m, make([]int32, n), s, 17, 1, 1)
		}},
		{"tfCopyL1 dst", 16, simdSentinel, func(s []int32, n int) {
			tfCopyL1(s, make([]int32, n))
		}},
		{"runPrefilter prefilterMem", combfilterMaxperiod, simdSentinel, func(s []int32, n int) {
			// N 120 is below maxPeriod, so the memory update takes the move
			// branch; enabled 0 skips the pitch search.
			st := NewEncoder(48000, 1)
			var pitch, qgain int
			var gain int16
			st.runPrefilter(make([]int32, 120+m.overlap), s, 1, 120, 0, &pitch, &gain, &qgain, 0, 0, 0, 100, 0, 0)
		}},
		{"runPrefilter prefilterMem N > maxPeriod", combfilterMaxperiod, simdSentinel, func(s []int32, n int) {
			// An N above maxPeriod (no mode frame is that long) takes the
			// direct copy branch of the memory update instead of the move.
			st := NewEncoder(48000, 1)
			var pitch, qgain int
			var gain int16
			st.runPrefilter(make([]int32, 1025+m.overlap), s, 1, 1025, 0, &pitch, &gain, &qgain, 0, 0, 0, 100, 0, 0)
		}},
		{"quantCoarseEnergy intra error", m.nbEBands, simdSentinel, func(s []int32, n int) {
			coarse(s, n, true, false)
		}},
		{"quantCoarseEnergy intra oldEBands", m.nbEBands, simdSentinel, func(s []int32, n int) {
			coarse(s, n, true, true)
		}},
		{"quantCoarseEnergy two-pass error", m.nbEBands, simdSentinel, func(s []int32, n int) {
			coarse(s, n, false, false)
		}},
		{"quantCoarseEnergy two-pass oldEBands", m.nbEBands, simdSentinel, func(s []int32, n int) {
			// The spare element written on an unbounded copy back is the
			// sentinel read into the intra copy, so only the missing panic shows.
			coarse(s, n, false, true)
		}},
	}
	for _, r := range rows {
		opustest.ProbeShort(t, r.name, r.n, r.n-1, r.sentinel, r.call)
	}
	opustest.ProbeShort(t, "celtFir5 x", 40, 39, int16(0x5AD), func(s []int16, n int) {
		celtFir5(s, make([]int16, 5), n)
	})
	// The fold only reads in and window, but it must not read their spare capacity either.
	opustest.ProbeShort(t, "cltMDCTForward in", 960+m.overlap, 960+m.overlap-1, simdSentinel, func(s []int32, n int) {
		cltMDCTForward(&m.mdct, s, make([]int32, 960), m.window, m.overlap, 0, 1, &scratch{})
	})
	opustest.ProbeShort(t, "cltMDCTForward window", m.overlap, m.overlap-1, int16(0x5AD), func(s []int16, n int) {
		cltMDCTForward(&m.mdct, make([]int32, 960+m.overlap), make([]int32, 960), s, n, 0, 1, &scratch{})
	})

	// Apart from the table because its slice is int16.
	opustest.ProbeShort(t, "pitchDownsample2 xLp", 180, 179, int16(0x5A5A), func(s []int16, n int) {
		pitchDownsample2(make([]int32, 240), make([]int32, 2*n-240), s, &scratch{})
	})

	// The rows below shorten a slice that is only read.
	opustest.ProbeShort(t, "celtPreemphasis mono pcmp", 64, 63, 1000, func(s []int16, n int) {
		var mem int32
		celtPreemphasis(s, 0, make([]int32, n), n, 1, 1, coef, &mem, 0)
	})
	opustest.ProbeShort(t, "celtPreemphasis stereo pcmp", 2*64, 2*64-1, 1000, func(s []int16, n int) {
		var mem int32
		celtPreemphasis(s, 1, make([]int32, n/2), n/2, 2, 1, coef, &mem, 0)
	})
	opustest.ProbeShort(t, "toneDetect mono in", 240, 239, simdSentinel, func(s []int32, n int) {
		var toneishness int32
		toneDetect(s, 1, n, &toneishness, m.Fs, &scratch{})
	})
	// Called directly: in transientAnalysis celtMaxabs32 checks in first.
	opustest.ProbeShort(t, "transientHighPass in", 240, 239, simdSentinel, func(s []int32, n int) {
		transientHighPass(make([]int16, n), s, 0)
	})
	// Called directly: in cltMDCTBackward the pre-rotation checks in as well.
	opustest.ProbeShort(t, "imdctRange in", 120, 119, simdSentinel, func(s []int32, n int) {
		imdctRange(s, n, 1)
	})
	// Called directly too: both callers settle the length of the signal first.
	opustest.ProbeShort(t, "decimate2 src", 65, 64, simdSentinel, func(s []int32, n int) {
		decimate2(make([]int16, n/2), s, 0)
	})
	opustest.ProbeShort(t, "findBestPitch xcorr", 16, 15, simdSentinel, func(s []int32, n int) {
		findBestPitch(s, make([]int16, 32+n), 32, 0, simdSentinel, []lagRange{{0, n}})
	})
	opustest.ProbeShort(t, "findBestPitch y", 32+16, 32+15, 1000, func(s []int16, n int) {
		findBestPitch(make([]int32, 16), s, 32, 0, 1, []lagRange{{0, n - 32}})
	})
	opustest.ProbeShort(t, "tfAnalysis X", int(m.eBands[m.nbEBands]), int(m.eBands[m.nbEBands])-1, simdSentinel, func(s []int32, n int) {
		nb := m.nbEBands
		tfAnalysis(m, nb, 0, make([]int, nb), 80, s, n, 0, 0, 0, make([]int, nb), &scratch{})
	})
	// enabled 0 and no gain before it leave the frame without a filter, so the memory
	// update is what reads the end of in.
	opustest.ProbeShort(t, "runPrefilter in, last sample", 120+m.overlap, 120+m.overlap-1, simdSentinel, func(s []int32, n int) {
		st := NewEncoder(48000, 1)
		var pitch, qgain int
		var gain int16
		st.runPrefilter(s, make([]int32, combfilterMaxperiod), 1, 120, 0, &pitch, &gain, &qgain, 0, 0, 0, 100, 0, 0)
	})

	// The overlap copy into in is reached before any other write past len(in)
	// only when in is shorter than the overlap itself, so this row cuts inside
	// the overlap span rather than one element short. N 120 is below maxPeriod
	// and enabled 0 skips the pitch search.
	opustest.ProbeShort(t, "runPrefilter in", 120+m.overlap, m.overlap-1, simdSentinel, func(s []int32, n int) {
		st := NewEncoder(48000, 1)
		var pitch, qgain int
		var gain int16
		st.runPrefilter(s, make([]int32, combfilterMaxperiod), 1, 120, 0, &pitch, &gain, &qgain, 0, 0, 0, 100, 0, 0)
	})

	// The move branch shifts the tail of prefilterMem forward before it appends
	// the new samples. With prefilterMem shorter than that tail, the shift must
	// panic before it writes one element past len. That element would be copied
	// from the spare capacity itself, so the spare holds distinct values to make
	// the moved one visible.
	mem := make([]int32, combfilterMaxperiod+4)
	for i := range mem {
		mem[i] = simdSentinel + int32(i)
	}
	const shiftLen = combfilterMaxperiod - 120 - 1
	if !panics(func() {
		st := NewEncoder(48000, 1)
		var pitch, qgain int
		var gain int16
		st.runPrefilter(make([]int32, 120+m.overlap), mem[:shiftLen], 1, 120, 0, &pitch, &gain, &qgain, 0, 0, 0, 100, 0, 0)
	}) {
		t.Errorf("runPrefilter len(prefilterMem)=%d: no panic", shiftLen)
	}
	for i := shiftLen; i < len(mem); i++ {
		if mem[i] != simdSentinel+int32(i) {
			t.Errorf("runPrefilter len(prefilterMem)=%d: spare prefilterMem[%d] written (%d)", shiftLen, i, mem[i])
			break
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
	in := make([]int16, 960)
	for i := range in {
		in[i] = int16((i*97)%2000 - 1000)
	}
	opustest.ProbeShort(t, "Encode compressed", 40, 39, byte(0xA5), func(s []byte, n int) {
		if ret := NewEncoder(48000, 1).Encode(in, 960, s, n); ret != n {
			t.Errorf("Encode len(compressed)=%d: returned %d, want %d", len(s), ret, n)
		}
	})
}
