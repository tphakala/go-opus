package celt

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/tphakala/go-opus/internal/fixedmath"
)

// This file is the no-cgo oracle for pitchSearch and findBestPitch. The fine search looks at
// a few lags only and computes the energy where they start, which is exact only while the
// running energy of the C cannot overflow, and on 386 and 32-bit ARM the libopus differential
// gate cannot run to check that.

// findBestPitchRef is the frozen reference: find_best_pitch (pitch.c:45) as the C writes it.
func findBestPitchRef(xcorr []int32, y []int16, len_, maxPitch, yshift int, maxcorr int32) [2]int {
	Syy := int32(1)
	xshift := fixedmath.Celt_ilog2(maxcorr) - 14
	bestNum := [2]int16{-1, -1}
	bestDen := [2]int32{0, 0}
	bestPitch := [2]int{0, 1}
	for j := 0; j < len_; j++ {
		Syy = fixedmath.ADD32(Syy, fixedmath.SHR32(fixedmath.MULT16_16(y[j], y[j]), yshift))
	}
	for i := 0; i < maxPitch; i++ {
		if xcorr[i] > 0 {
			xcorr16 := fixedmath.EXTRACT16(fixedmath.VSHR32(xcorr[i], xshift))
			num := fixedmath.EXTRACT16(fixedmath.MULT16_16_Q15(xcorr16, xcorr16))
			if fixedmath.MULT16_32_Q15(num, bestDen[1]) > fixedmath.MULT16_32_Q15(bestNum[1], Syy) {
				if fixedmath.MULT16_32_Q15(num, bestDen[0]) > fixedmath.MULT16_32_Q15(bestNum[0], Syy) {
					bestNum[1] = bestNum[0]
					bestDen[1] = bestDen[0]
					bestPitch[1] = bestPitch[0]
					bestNum[0] = num
					bestDen[0] = Syy
					bestPitch[0] = i
				} else {
					bestNum[1] = num
					bestDen[1] = Syy
					bestPitch[1] = i
				}
			}
		}
		Syy += fixedmath.SHR32(fixedmath.MULT16_16(y[i+len_], y[i+len_]), yshift) -
			fixedmath.SHR32(fixedmath.MULT16_16(y[i], y[i]), yshift)
		Syy = fixedmath.MAX32(1, Syy)
	}
	return bestPitch
}

// pitchSearchRef is the frozen reference: pitch_search (pitch.c:307) as the C writes it.
func pitchSearchRef(xLp, y []int16, len_, maxPitch int) int {
	lag := len_ + maxPitch
	xLp4 := make([]int16, len_>>2)
	yLp4 := make([]int16, lag>>2)
	xcorr := make([]int32, maxPitch>>1)
	for j := range xLp4 {
		xLp4[j] = xLp[2*j]
	}
	for j := range yLp4 {
		yLp4[j] = y[2*j]
	}
	xmax := celtMaxabs16Generic(xLp4, len_>>2)
	ymax := celtMaxabs16Generic(yLp4, lag>>2)
	shift := fixedmath.Celt_ilog2(fixedmath.MAX32(1, fixedmath.MAX32(xmax, ymax))) - 14 + fixedmath.Celt_ilog2(int32(len_))/2
	if shift > 0 {
		for j := range xLp4 {
			xLp4[j] = fixedmath.SHR16(xLp4[j], shift)
		}
		for j := range yLp4 {
			yLp4[j] = fixedmath.SHR16(yLp4[j], shift)
		}
		shift *= 2
	} else {
		shift = 0
	}
	maxcorr := int32(1)
	for i := 0; i < maxPitch>>2; i++ {
		xcorr[i] = celtInnerProdGeneric(xLp4, 0, yLp4, i, len_>>2)
		maxcorr = fixedmath.MAX32(maxcorr, xcorr[i])
	}
	bestPitch := findBestPitchRef(xcorr, yLp4, len_>>2, maxPitch>>2, 0, maxcorr)

	maxcorr = 1
	for i := 0; i < maxPitch>>1; i++ {
		xcorr[i] = 0
		if pitchIabs(i-2*bestPitch[0]) > 2 && pitchIabs(i-2*bestPitch[1]) > 2 {
			continue
		}
		sum := celtInnerProdShiftedGeneric(xLp, 0, y, i, len_>>1, shift)
		xcorr[i] = fixedmath.MAX32(-1, sum)
		maxcorr = fixedmath.MAX32(maxcorr, sum)
	}
	bestPitch = findBestPitchRef(xcorr, y, len_>>1, maxPitch>>1, shift+1, maxcorr)

	offset := 0
	if bestPitch[0] > 0 && bestPitch[0] < (maxPitch>>1)-1 {
		a, b, c := xcorr[bestPitch[0]-1], xcorr[bestPitch[0]], xcorr[bestPitch[0]+1]
		if (c - a) > fixedmath.MULT16_32_Q15(fixedmath.QCONST16(0.7, 15), b-a) {
			offset = 1
		} else if (a - c) > fixedmath.MULT16_32_Q15(fixedmath.QCONST16(0.7, 15), b-c) {
			offset = -1
		}
	}
	return 2*bestPitch[0] - offset
}

// checkPitchSearch compares pitchSearch with pitchSearchRef.
func checkPitchSearch(t *testing.T, name string, xLp, y []int16, len_, maxPitch int, sc *scratch) {
	t.Helper()
	var got int
	pitchSearch(xLp, y, len_, maxPitch, &got, sc)
	if want := pitchSearchRef(xLp, y, len_, maxPitch); got != want {
		t.Fatalf("%s: len %d, maxPitch %d: lag %d, want %d", name, len_, maxPitch, got, want)
	}
}

// encMaxPitch is the maxPitch of the encoder's search.
const encMaxPitch = combfilterMaxperiod - 3*combfilterMinperiod

// pitchSearchSizes are the len and maxPitch of the encoder at each frame size, of the
// concealment, and sizes whose ranges of lags meet the ends of the search.
var pitchSearchSizes = [][2]int{
	{120, encMaxPitch}, {240, encMaxPitch}, {480, encMaxPitch}, {960, encMaxPitch},
	{decodeBufferSize - plcPitchLagMax, plcPitchLagMax - plcPitchLagMin},
	{64, 2}, {64, 4}, {64, 7}, {64, 8}, {64, 15}, {64, 30},
}

// TestPitchSearchMatchesFrozenRef drives the search over noise at every level, over a signal
// with a clear lag, and over samples that are large at odd places only: the search takes its
// shift from the even ones, so there the running energy can overflow. All searches share one
// scratch, as those of a codec do, so what one leaves behind must not reach the next.
func TestPitchSearchMatchesFrozenRef(t *testing.T) {
	r := rand.New(rand.NewSource(86))
	noise := func(n, level int) []int16 {
		x := make([]int16, n)
		for i := range x {
			x[i] = int16(r.Intn(2*level+1) - level)
		}
		return x
	}
	sc := &scratch{}
	for _, size := range pitchSearchSizes {
		len_, maxPitch := size[0], size[1]
		for _, level := range []int{0, 1, 20, 1000, 9000, 32767} {
			for range 20 {
				y := noise((len_+maxPitch)>>1, level) // what the search reads
				checkPitchSearch(t, fmt.Sprintf("noise %d", level), noise(len_>>1, level), y, len_, maxPitch, sc)
				checkPitchSearch(t, fmt.Sprintf("shifted copy %d", level), y[r.Intn(maxPitch/2+1):], y, len_, maxPitch, sc)
				for i := 0; i < len(y); i += 2 {
					y[i] >>= 12
				}
				checkPitchSearch(t, fmt.Sprintf("odd samples %d", level), y[r.Intn(maxPitch/2+1):], y, len_, maxPitch, sc)
			}
		}
	}
}

// overflowBound is the largest level of 480 samples whose energy, shifted right by 7, cannot
// overflow: (23930*23930>>7)*480 is 2147418240, and 23931 gives 2147597760.
const overflowBound = 23930

// TestFindBestPitchOverflowBound checks on which side of the bound the ranges are kept. Its
// correlation outside the range breaks the contract of findBestPitch on purpose: only the
// whole scan finds it.
func TestFindBestPitchOverflowBound(t *testing.T) {
	const len_, n = 480, 489
	xcorr := make([]int32, n)
	xcorr[100], xcorr[200] = 1<<20, 1<<19
	for _, tc := range []struct {
		level int16
		want  [2]int
	}{
		{overflowBound, [2]int{200, 0}},
		{overflowBound + 1, [2]int{100, 200}},
	} {
		y := slices.Repeat([]int16{tc.level}, len_+n)
		if got := findBestPitch(xcorr, y, len_, 7, xcorr[100], []lagRange{{198, 203}}); got != tc.want {
			t.Errorf("level %d: %v, want %v", tc.level, got, tc.want)
		}
	}
}

// TestFindBestPitchRangesMatchFrozenRef compares both lags for any pair of coarse peaks, with
// positive correlations inside the ranges only. In all rows but the quiet one the running
// energy overflows in some trials, and there the ranges have to give way to the whole scan.
func TestFindBestPitchRangesMatchFrozenRef(t *testing.T) {
	const len_, n = 480, 489
	r := rand.New(rand.NewSource(87))
	for _, tc := range []struct {
		name          string
		level, yshift int
	}{
		{"quiet", 300, 0},
		{"just above the bound", overflowBound + 1, 7},
		{"full scale", 32768, 7},
		{"full scale, small shift", 32768, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for trial := range 2000 {
				y := make([]int16, len_+n)
				for i := range y {
					// Constant level in a part of the trials, for the largest energy.
					y[i] = int16(-tc.level)
					if trial%4 != 0 {
						y[i] = int16(r.Intn(2*tc.level) - tc.level)
					}
					// In others the first window is quiet and loud samples enter later.
					if trial%4 == 1 && i < len_ {
						y[i] >>= 8
					}
				}
				lags := fineLags([2]int{r.Intn(n / 2), r.Intn(n / 2)}, n)
				xcorr := make([]int32, n)
				maxcorr := int32(1)
				for _, lr := range lags {
					for i := lr.lo; i < lr.hi; i++ {
						xcorr[i] = max(-1, int32(r.Uint32())>>r.Intn(24))
						maxcorr = max(maxcorr, xcorr[i])
					}
				}
				got := findBestPitch(xcorr, y, len_, tc.yshift, maxcorr, lags[:])
				want := findBestPitchRef(xcorr, y, len_, n, tc.yshift, maxcorr)
				if got != want {
					t.Fatalf("trial %d, lags %v: %v, want %v", trial, lags, got, want)
				}
			}
		})
	}
}

// TestFindBestPitchEmptyRanges puts empty ranges anywhere in the list: they change neither the
// lags found in the others nor the check of the running energy, which full scale noise needs.
func TestFindBestPitchEmptyRanges(t *testing.T) {
	const len_, n = 480, 489
	r := rand.New(rand.NewSource(88))
	y := make([]int16, len_+n)
	xcorr := make([]int32, n)
	xcorr[20], xcorr[22] = 1<<20, 1<<19
	lag20 := lagRange{18, 23}
	for trial := range 200 {
		for i := range y {
			// Quiet in every other trial, where the ranges themselves are searched.
			y[i] = int16(r.Uint32()) >> (trial % 2 * 8)
		}
		want := findBestPitchRef(xcorr, y, len_, n, 1, xcorr[20])
		for _, lags := range [][]lagRange{{lag20}, {lag20, {}}, {{}, lag20}, {lag20, {23, 23}}, {{5, 5}, lag20, {}}} {
			if got := findBestPitch(xcorr, y, len_, 1, xcorr[20], lags); got != want {
				t.Fatalf("trial %d, lags %v: %v, want %v", trial, lags, got, want)
			}
		}
	}
	// Nothing to look at: neither xcorr nor y is read behind the first window.
	for _, lags := range [][]lagRange{{{}}, {{5, 5}}, {{5, 5}, {9, 9}}, {}, nil} {
		if got, want := findBestPitch(nil, y[:len_], len_, 1, 1, lags), [2]int{0, 1}; got != want {
			t.Errorf("lags %v: %v, want %v", lags, got, want)
		}
	}
}

// TestFineLags compares the ranges with the condition of the C (pitch.c:377) for every pair of
// coarse peaks.
func TestFineLags(t *testing.T) {
	for _, maxPitch := range []int{2, 4, 7, 8, 15, 30, 64} {
		n := maxPitch >> 1
		// find_best_pitch starts from the lags 0 and 1, also when it looks at fewer.
		for a := range max(2, maxPitch>>2) {
			for b := range max(2, maxPitch>>2) {
				lags := fineLags([2]int{a, b}, n)
				for i := range n {
					want := pitchIabs(i-2*a) <= 2 || pitchIabs(i-2*b) <= 2
					got := lags[0].lo <= i && i < lags[0].hi || lags[1].lo <= i && i < lags[1].hi
					if got != want {
						t.Fatalf("peaks %d and %d of %d: lag %d in %v is %v, want %v", a, b, n, i, lags, got, want)
					}
				}
				if lags[0].hi > lags[1].lo || lags[1].hi > n {
					t.Fatalf("peaks %d and %d of %d: ranges %v overlap or pass the end", a, b, n, lags)
				}
			}
		}
	}
}

// FuzzPitchSearch compares the pitch search with the C-shaped reference over fuzzed input.
func FuzzPitchSearch(f *testing.F) {
	// What the longest search, that of the concealment, reads of y. A shorter seed would
	// repeat, and an odd length would put large samples at even places.
	const n = (decodeBufferSize - plcPitchLagMin) >> 1
	tone := make([]byte, 2*n)
	odd := make([]byte, 2*n)
	for i := range n {
		v := 9000 * math.Sin(2*math.Pi*float64(i)/97)
		binary.LittleEndian.PutUint16(tone[2*i:], uint16(int16(v)))
		if i%2 == 1 {
			binary.LittleEndian.PutUint16(odd[2*i:], uint16(int16(3.6*v)))
		}
	}
	f.Add(tone, uint8(3), uint16(194))
	// At these offsets the lag is wrong without the check for an overflow.
	f.Add(odd, uint8(3), uint16(16))
	f.Add(odd, uint8(4), uint16(12))
	f.Fuzz(func(t *testing.T, data []byte, size uint8, at uint16) {
		s := pitchSearchSizes[int(size)%len(pitchSearchSizes)]
		len_, maxPitch := s[0], s[1]
		y := make([]int16, (len_+maxPitch)>>1)
		if x := fuzzI16(data, len(y)); len(x) > 0 {
			for i := range y {
				y[i] = x[i%len(x)]
			}
		}
		checkPitchSearch(t, "fuzz", y[int(at)%(maxPitch/2+1):], y, len_, maxPitch, &scratch{})
	})
}
