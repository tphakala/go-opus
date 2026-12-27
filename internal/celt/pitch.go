// Pitch analysis primitives ported from libopus celt/pitch.c, the decoder subset
// used by the CELT packet-loss concealment: pitch_downsample (48 kHz -> LP,
// decimate by `factor`, whiten with an order-4 LPC), pitch_search (coarse 4x then
// fine 2x cross-correlation search with pseudo-interpolation), celt_pitch_xcorr_c
// (the scalar reference cross-correlation), find_best_pitch, celt_fir5 and
// celt_inner_prod. The encoder (phase 4) additionally needs remove_doubling plus
// its dual_inner_prod / compute_pitch_gain helpers, ported at the bottom of this
// file; the decoder never reached them (celt_plc_pitch_search calls only
// pitch_downsample + pitch_search).
//
// These are pure functions (docs/hard-parts.md section 8); their bit-exactness
// against celt/pitch.c is proven by the function-level differential tests in
// internal/reftest/oracle (plc_test.go). Type mapping (celt/arch.h):
// opus_val16 = int16, opus_val32/celt_sig = int32.
//
// celt_inner_prod and xcorr_kernel are the two hot kernels. They are backed by
// github.com/tphakala/simd/i16 (DotProduct and XCorr) in pitch_simd.go; the
// scalar reference lives in pitch_ref.go and is proven bit-identical to the
// library path in pitch_simd_test.go. See pitch_ref.go for why reassociating a
// wrapping-int32 accumulation is exact, which is what lets the library's
// vectorized horizontal sum match the scalar loop for every input.
//
// celt_pitch_xcorr itself (pitch.c:230) stays in Go: it is just the driver loop
// around xcorr_kernel and the work is all inside the kernel.

package celt

import (
	"math"

	"github.com/tphakala/go-opus/internal/fixedmath"
)

// PLC pitch-lag search bounds (celt_decoder.c:62-65). PLC_PITCH_LAG_MAX (720)
// corresponds to a 66.67 Hz pitch, PLC_PITCH_LAG_MIN (100) to 480 Hz.
const (
	plcPitchLagMax = 720
	plcPitchLagMin = 100
)

// pitchIabs is abs() for the small int lag arithmetic in remove_doubling and run_prefilter.
func pitchIabs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

// celtPitchXcorr is celt_pitch_xcorr_c (pitch.c:230) for FIXED_POINT, the live
// (unrolled) branch: fill xcorr[i] = sum_j x[j]*y[i+j] for i in [0,maxPitch) and
// return the running max (>=1). Lags are done four at a time through xcorrKernel,
// with a scalar tail when maxPitch is not a multiple of 4. x and y are indexed from
// offset 0.
//
// The blocked loop reads y up to index (maxPitch-4)+len_+2 == maxPitch+len_-2, which
// is exactly the last index the scalar form reads, so it needs no extra slack: as in
// C, len(y) >= len_+maxPitch-1 suffices.
func celtPitchXcorr(x, y []int16, xcorr []int32, len_, maxPitch int) int32 {
	var i int
	maxcorr := int32(1)
	// celt_assert(max_pitch>0)
	for i = 0; i < maxPitch-3; i += 4 {
		sum := [4]int32{0, 0, 0, 0}
		xcorrKernel(x, y[i:], &sum, len_)
		xcorr[i] = sum[0]
		xcorr[i+1] = sum[1]
		xcorr[i+2] = sum[2]
		xcorr[i+3] = sum[3]
		sum[0] = fixedmath.MAX32(sum[0], sum[1])
		sum[2] = fixedmath.MAX32(sum[2], sum[3])
		sum[0] = fixedmath.MAX32(sum[0], sum[2])
		maxcorr = fixedmath.MAX32(maxcorr, sum[0])
	}
	// In case maxPitch isn't a multiple of 4, do the non-unrolled version.
	for ; i < maxPitch; i++ {
		sum := celtInnerProd(x, 0, y, i, len_)
		xcorr[i] = sum
		maxcorr = fixedmath.MAX32(maxcorr, sum)
	}
	return maxcorr
}

// lagRange is the lags lo to hi-1.
type lagRange struct{ lo, hi int }

// findBestPitch is find_best_pitch (pitch.c:45) for FIXED_POINT: return the two
// lags maximising xcorr[i]^2 / Syy, the best one first, where Syy is the sliding energy
// of y over a window of length len_. lags are the ranges to look at, in rising order and
// without overlap; outside them xcorr must hold no positive value. xcorr reaches the end of
// each range and y another len_ samples further. An empty range is ignored.
//
// The C carries Syy through every lag, also where xcorr rules the lag out. Each step adds
// the term that enters the window and takes off the one that leaves it, so while no sum
// overflows, Syy is 1 plus the energy of the window, the limit to 1 never acts, and a
// range can start from the energy of its own first window. Where a sum may overflow, the
// loop runs from lag 0 like the C. findBestPitchRef in pitch_oracle_test.go is the C loop.
func findBestPitch(xcorr []int32, y []int16, len_, yshift int, maxcorr int32, lags []lagRange) [2]int {
	bestNum := [2]int16{-1, -1}
	bestDen := [2]int32{0, 0}
	bestPitch := [2]int{0, 1}
	xshift := fixedmath.Celt_ilog2(maxcorr) - 14
	// yshift is 0 in the coarse search and at most 13 in the fine one; the mask lets the
	// compiler see that.
	ys := yshift & 31
	end := 0
	for _, r := range lags {
		if r.lo < r.hi {
			end = r.hi
		}
	}
	if all := (lagRange{0, end}); end > 0 && lags[0] != all {
		ymax := celtMaxabs16(y, all.hi+len_)
		if int64(ymax*ymax>>ys)*int64(len_) >= math.MaxInt32 {
			lags = []lagRange{all}
		}
	}
	for _, r := range lags {
		if r.lo >= r.hi {
			continue
		}
		Syy := 1 + celtInnerProdShifted(y, r.lo, y, r.lo, len_, yshift)
		// Bounded by len, so a short xcorr or y panics instead of being read into its spare
		// capacity.
		xc := xcorr[r.lo:r.hi:len(xcorr)]
		yOut, yIn := y[r.lo:], y[r.lo+len_:]
		yOut = yOut[:len(xc):len(yOut)]
		yIn = yIn[:len(xc):len(yIn)]
		for i := range xc {
			if xc[i] > 0 {
				xcorr16 := fixedmath.EXTRACT16(fixedmath.VSHR32(xc[i], xshift))
				num := fixedmath.EXTRACT16(fixedmath.MULT16_16_Q15(xcorr16, xcorr16))
				if fixedmath.MULT16_32_Q15(num, bestDen[1]) > fixedmath.MULT16_32_Q15(bestNum[1], Syy) {
					if fixedmath.MULT16_32_Q15(num, bestDen[0]) > fixedmath.MULT16_32_Q15(bestNum[0], Syy) {
						bestNum[1] = bestNum[0]
						bestDen[1] = bestDen[0]
						bestPitch[1] = bestPitch[0]
						bestNum[0] = num
						bestDen[0] = Syy
						bestPitch[0] = r.lo + i
					} else {
						bestNum[1] = num
						bestDen[1] = Syy
						bestPitch[1] = r.lo + i
					}
				}
			}
			a, b := int32(yIn[i]), int32(yOut[i])
			Syy = max(1, Syy+a*a>>ys-b*b>>ys)
		}
	}
	return bestPitch
}

// fineLags returns the lags below n that the fine search looks at, the ones within 2 of
// twice a peak of the coarse search, as findBestPitch takes them. The second range is
// empty when the first covers both peaks.
func fineLags(coarse [2]int, n int) [2]lagRange {
	a, b := 2*min(coarse[0], coarse[1]), 2*max(coarse[0], coarse[1])
	first := lagRange{max(0, a-2), min(n, a+3)}
	return [2]lagRange{first, {max(first.hi, b-2), min(n, b+3)}}
}

// celtFir5 is celt_fir5 (pitch.c:105): an in-place order-5 FIR whitening filter
// with a SROUND16/ROUND16 output. mem holds the last five input samples. The history is
// kept in int32: the products and the wrapping sum are those of MAC16_16. The kernels are
// exact for any samples and taps. The ones for NEON and AVX2 take 32 values or more; the
// encoder and the concealment pass at least 572. celtFir5Generic is the C loop.
func celtFir5(x []int16, num []int16, N int) {
	if hasEncoderKernels && N > 0 && N&1 == 0 {
		observeEncoderKernelDispatch(kernelCeltFir5)
		celtFir5ARMv6(x[:N:len(x)], (*[5]int16)(num))
		return
	}
	if hasEncoderKernels64 && N >= 32 {
		observeEncoderKernelDispatch(kernelCeltFir5)
		celtFir5Kernel(x[:N:len(x)], (*[5]int16)(num))
		return
	}
	n0, n1, n2, n3, n4 := int32(num[0]), int32(num[1]), int32(num[2]), int32(num[3]), int32(num[4])
	var m0, m1, m2, m3, m4 int32
	for i, v := range x[:N:len(x)] {
		sum := int32(v)<<sigShift + n0*m0 + n1*m1 + n2*m2 + n3*m3 + n4*m4
		m4, m3, m2, m1, m0 = m3, m2, m1, m0, int32(v)
		x[i] = int16((sum + 1<<(sigShift-1)) >> sigShift)
	}
}

// decimate2 is the first loop of pitch_downsample at factor 2. dst starts at x_lp[1]
// and src at x[0][1]: dst[i] = src[2*i]/4 + src[2*i+1]/2 + src[2*i+2]/4, each term
// shifted on its own as in the C. The last sample of one output is the first of the
// next, so its shifted value is kept. shift is 0 to 21. The NEON and AVX2 kernels take 16
// outputs or more; the encoder and the concealment ask for at least 59.
func decimate2(dst []int16, src []int32, shift int) {
	src = src[: 2*len(dst)+1 : len(src)]
	if hasEncoderKernels64 && len(dst) >= 16 {
		observeEncoderKernelDispatch(kernelDecimate2)
		decimate2Kernel(dst, src, shift, 0)
		return
	}
	// The shifts are at most 23; the masks let the compiler see that.
	s1, s2 := (shift+1)&31, (shift+2)&31
	prev := src[0] >> s2
	// j < len(dst) always holds; it spares the bounds check on dst[j].
	j := 0
	for i := 2; i < len(src) && j < len(dst); i += 2 {
		mid, next := src[i-1], src[i]>>s2
		dst[j] = int16(prev + next + mid>>s1)
		prev = next
		j++
	}
}

// pitchDownsample is pitch_downsample (pitch.c:140) for FIXED_POINT: downmix the
// C channels of x (48 kHz celt_sig) into the half-rate int16 x_lp with a [.25 .5
// .25] kernel, then whiten with an order-4 LPC (lag-windowed autocorrelation ->
// _celt_lpc -> celt_fir5). x[c] are the per-channel signal buffers; len_ is the
// output length; factor is the decimation factor (2 for the PLC and the encoder).
func pitchDownsample(x [][]int32, xLp []int16, len_, C, factor int, sc *scratch) {
	offset := factor / 2

	maxabs := celtMaxabs32(x[0], 0, len_*factor)
	if C == 2 {
		maxabs1 := celtMaxabs32(x[1], 0, len_*factor)
		maxabs = fixedmath.MAX32(maxabs, maxabs1)
	}
	if maxabs < 1 {
		maxabs = 1
	}
	shift := fixedmath.Celt_ilog2(maxabs) - 10
	if shift < 0 {
		shift = 0
	}
	if C == 2 {
		shift++
	}
	if factor == 2 {
		// The capacity limit makes a short xLp panic; xLp[1:len_] alone goes up to cap.
		decimate2(xLp[1:len_:len(xLp)], x[0][1:2*len_], shift)
	} else {
		// Every caller passes 2; only the test of decimate2 gets here.
		for i := 1; i < len_; i++ {
			xLp[i] = fixedmath.EXTRACT16(fixedmath.SHR32(x[0][factor*i-offset], shift+2) +
				fixedmath.SHR32(x[0][factor*i+offset], shift+2) +
				fixedmath.SHR32(x[0][factor*i], shift+1))
		}
	}
	xLp[0] = fixedmath.EXTRACT16(fixedmath.SHR32(x[0][offset], shift+2) + fixedmath.SHR32(x[0][0], shift+1))
	if C == 2 {
		if hasEncoderKernels64 && factor == 2 && len_ > 16 {
			observeEncoderKernelDispatch(kernelDecimate2)
			decimate2Kernel(xLp[1:len_:len(xLp)], x[1][1:2*len_:len(x[1])], shift, -1)
		} else {
			for i := 1; i < len_; i++ {
				xLp[i] = fixedmath.EXTRACT16(fixedmath.EXTEND32(xLp[i]) +
					fixedmath.SHR32(x[1][factor*i-offset], shift+2) +
					fixedmath.SHR32(x[1][factor*i+offset], shift+2) +
					fixedmath.SHR32(x[1][factor*i], shift+1))
			}
		}
		xLp[0] = fixedmath.EXTRACT16(fixedmath.EXTEND32(xLp[0]) +
			fixedmath.SHR32(x[1][offset], shift+2) + fixedmath.SHR32(x[1][0], shift+1))
	}

	pitchWhiten(xLp, len_, sc)
}

// pitchDownsample2 is pitchDownsample at factor 2 for one channel whose signal lies in two
// pieces, both of an even length of 2 or more and without a MinInt32: run_prefilter's
// history and its new samples, which spares the copy into pre.
func pitchDownsample2(a, b []int32, xLp []int16, sc *scratch) {
	na, nb := len(a)/2, len(b)/2
	maxabs := max(1, celtMaxabs32(a, 0, len(a)), celtMaxabs32(b, 0, len(b)))
	shift := max(0, fixedmath.Celt_ilog2(maxabs)-10)
	xLp = xLp[: na+nb : len(xLp)]
	decimate2(xLp[1:na], a[1:], shift)
	xLp[0] = int16(a[1]>>(shift+2) + a[0]>>(shift+1))
	xLp[na] = int16(a[len(a)-1]>>(shift+2) + b[1]>>(shift+2) + b[0]>>(shift+1))
	decimate2(xLp[na+1:], b[1:], shift)
	pitchWhiten(xLp, na+nb, sc)
}

// pitchWhiten is the end of pitch_downsample (pitch.c:189-221), the whitening that both
// forms of the downsampling share.
func pitchWhiten(xLp []int16, len_ int, sc *scratch) {
	var ac [5]int32
	tmp := int16(q15one)
	var lpc [4]int16
	var lpc2 [5]int16
	c1 := fixedmath.QCONST16(0.8, 15)
	celtAutocorr(xLp, ac[:], nil, 0, 4, len_, sc)

	// Noise floor -40 dB.
	ac[0] += fixedmath.SHR32(ac[0], 13)
	// Lag windowing.
	for i := 1; i <= 4; i++ {
		ac[i] -= fixedmath.MULT16_32_Q15(int16(2*i*i), ac[i])
	}

	celtLPC(lpc[:], ac[:], 4)
	for i := 0; i < 4; i++ {
		tmp = fixedmath.EXTRACT16(fixedmath.MULT16_16_Q15(fixedmath.QCONST16(0.9, 15), tmp))
		lpc[i] = fixedmath.EXTRACT16(fixedmath.MULT16_16_Q15(lpc[i], tmp))
	}
	// Add a zero.
	lpc2[0] = lpc[0] + fixedmath.QCONST16(0.8, sigShift)
	lpc2[1] = lpc[1] + fixedmath.EXTRACT16(fixedmath.MULT16_16_Q15(c1, lpc[0]))
	lpc2[2] = lpc[2] + fixedmath.EXTRACT16(fixedmath.MULT16_16_Q15(c1, lpc[1]))
	lpc2[3] = lpc[3] + fixedmath.EXTRACT16(fixedmath.MULT16_16_Q15(c1, lpc[2]))
	lpc2[4] = fixedmath.EXTRACT16(fixedmath.MULT16_16_Q15(c1, lpc[3]))
	celtFir5(xLp, lpc2[:], len_)
}

// evenSamples is the "Downsample by 2 again" loop of pitch_search (pitch.c:333): dst[j] =
// src[2*j]. Taking four at a time off the front of both leaves no bounds check inside.
func evenSamples(dst, src []int16) {
	for len(dst) >= 4 && len(src) >= 8 {
		dst[0], dst[1], dst[2], dst[3] = src[0], src[2], src[4], src[6]
		dst, src = dst[4:], src[8:]
	}
	for j := range dst {
		dst[j] = src[2*j]
	}
}

// pitchSearch is pitch_search (pitch.c:307) for FIXED_POINT: a coarse cross-
// correlation search at 4x decimation, a finer search at 2x decimation restricted
// to the coarse candidates, then pseudo-interpolation, writing the estimated
// pitch lag to *pitch. xLp is the whitened analysis signal (length >= len_>>1);
// y is the history it is correlated against (length >= lag>>1). len_ and maxPitch
// are the full-rate search parameters.
func pitchSearch(xLp []int16, y []int16, len_, maxPitch int, pitch *int, sc *scratch) {
	var offset int

	lag := len_ + maxPitch

	xLp4 := alloc(&sc.xLp4, len_>>2)            // VARDECL(opus_val16, x_lp4)
	yLp4 := alloc(&sc.yLp4, lag>>2)             // VARDECL(opus_val16, y_lp4)
	xcorr := alloc(&sc.pitchXcorr, maxPitch>>1) // VARDECL(opus_val32, xcorr)

	// Downsample by 2 again.
	evenSamples(xLp4, xLp)
	evenSamples(yLp4, y)

	xmax := celtMaxabs16(xLp4, len_>>2)
	ymax := celtMaxabs16(yLp4, lag>>2)
	shift := fixedmath.Celt_ilog2(fixedmath.MAX32(1, fixedmath.MAX32(xmax, ymax))) - 14 + fixedmath.Celt_ilog2(int32(len_))/2
	if shift > 0 {
		for j := 0; j < len_>>2; j++ {
			xLp4[j] = fixedmath.SHR16(xLp4[j], shift)
		}
		for j := 0; j < lag>>2; j++ {
			yLp4[j] = fixedmath.SHR16(yLp4[j], shift)
		}
		// Use double the shift for a MAC.
		shift *= 2
	} else {
		shift = 0
	}

	// Coarse search with 4x decimation.
	maxcorr := celtPitchXcorr(xLp4, yLp4, xcorr, len_>>2, maxPitch>>2)
	bestPitch := findBestPitch(xcorr, yLp4, len_>>2, 0, maxcorr, []lagRange{{0, maxPitch >> 2}})

	// Finer search with 2x decimation. The C walks every lag and writes 0 at the ones that
	// are not near a coarse peak. Here the clear does that: xcorr holds the coarse pass and,
	// behind it, the lags of an earlier call.
	maxcorr = 1
	clear(xcorr)
	lags := fineLags(bestPitch, maxPitch>>1)
	for _, r := range lags {
		for i := r.lo; i < r.hi; i++ {
			// pitch.c:381-382: for (j=0;j<len>>1;j++) sum += SHR32(MULT16_16(x_lp[j],y[i+j]), shift);
			sum := celtInnerProdShifted(xLp, 0, y, i, len_>>1, shift)
			xcorr[i] = fixedmath.MAX32(-1, sum)
			maxcorr = fixedmath.MAX32(maxcorr, sum)
		}
	}
	bestPitch = findBestPitch(xcorr, y, len_>>1, shift+1, maxcorr, lags[:])

	// Refine by pseudo-interpolation.
	if bestPitch[0] > 0 && bestPitch[0] < (maxPitch>>1)-1 {
		a := xcorr[bestPitch[0]-1]
		b := xcorr[bestPitch[0]]
		c := xcorr[bestPitch[0]+1]
		if (c - a) > fixedmath.MULT16_32_Q15(fixedmath.QCONST16(0.7, 15), b-a) {
			offset = 1
		} else if (a - c) > fixedmath.MULT16_32_Q15(fixedmath.QCONST16(0.7, 15), b-c) {
			offset = -1
		} else {
			offset = 0
		}
	} else {
		offset = 0
	}
	*pitch = 2*bestPitch[0] - offset
}

// dualInnerProd is dual_inner_prod_c (pitch.h:137): computes both
// sum_i x[xb+i]*x[y01b+i] and sum_i x[xb+i]*x[y02b+i] over the shared int16 buffer.
// The C does it in one scalar pass; two SIMD-backed celtInnerProd calls give the same
// wrapping int32 sums in less time.
func dualInnerProd(x []int16, xb, y01b, y02b, N int) (xy1, xy2 int32) {
	return celtInnerProd(x, xb, x, y01b, N), celtInnerProd(x, xb, x, y02b, N)
}

// computePitchGain is compute_pitch_gain (pitch.c:419) for FIXED_POINT: the
// normalized correlation xy / sqrt(xx*yy) clamped to [-1, 1] in Q15, computed with
// per-operand ilog2 normalization and celt_rsqrt_norm to keep the intermediates in
// range.
func computePitchGain(xy, xx, yy int32) int16 {
	if xy == 0 || xx == 0 || yy == 0 {
		return 0
	}
	sx := fixedmath.Celt_ilog2(xx) - 14
	sy := fixedmath.Celt_ilog2(yy) - 14
	shift := sx + sy
	x2y2 := fixedmath.SHR32(fixedmath.MULT16_16(
		int16(fixedmath.VSHR32(xx, sx)), int16(fixedmath.VSHR32(yy, sy))), 14)
	if shift&1 != 0 {
		if x2y2 < 32768 {
			x2y2 <<= 1
			shift--
		} else {
			x2y2 >>= 1
			shift++
		}
	}
	den := fixedmath.Celt_rsqrt_norm(x2y2)
	g := fixedmath.MULT16_32_Q15(den, xy)
	g = fixedmath.VSHR32(g, (shift>>1)-1)
	return fixedmath.EXTRACT16(fixedmath.MAX32(-int32(q15one), fixedmath.MIN32(g, int32(q15one))))
}

// secondCheck is second_check[16] (pitch.c:453): the alternate divisor used when
// remove_doubling probes for a strong sub-harmonic correlation.
var secondCheck = [16]int{0, 0, 3, 2, 3, 2, 5, 2, 3, 2, 3, 2, 5, 2, 3, 2}

// removeDoubling is remove_doubling (pitch.c:454) for FIXED_POINT: given the
// coarse pitch estimate *T0, look for a stronger correlation at a sub-multiple of
// the period (pitch doubling/tripling avoidance), biased against very short
// periods and toward continuity with the previous frame (prevPeriod/prevGain). It
// refines *T0 by pseudo-interpolation and returns the pitch gain in Q15. x is the
// half-rate whitened analysis buffer produced by pitch_downsample; it is advanced
// by maxperiod internally so negative indices reach the pitch history.
func removeDoubling(x []int16, maxperiod, minperiod, N int, T0 *int, prevPeriod int, prevGain int16, sc *scratch) int16 {
	var xy, xx, yy, xy2 int32
	var xcorr [3]int32
	var offset int

	minperiod0 := minperiod
	maxperiod /= 2
	minperiod /= 2
	*T0 /= 2
	prevPeriod /= 2
	N /= 2
	xb := maxperiod // x += maxperiod
	if *T0 >= maxperiod {
		*T0 = maxperiod - 1
	}

	T := *T0
	T0v := *T0
	yyLookup := alloc(&sc.yyLookup, maxperiod+1) // VARDECL(opus_val32, yy_lookup)
	xx, xy = dualInnerProd(x, xb, xb, xb-T0v, N)
	yyLookup[0] = xx
	yy = xx
	for i := 1; i <= maxperiod; i++ {
		yy = yy + fixedmath.MULT16_16(x[xb-i], x[xb-i]) - fixedmath.MULT16_16(x[xb+N-i], x[xb+N-i])
		yyLookup[i] = fixedmath.MAX32(0, yy)
	}
	yy = yyLookup[T0v]
	bestXy := xy
	bestYy := yy
	g := computePitchGain(xy, xx, yy)
	g0 := g
	// Look for any pitch at T/k.
	for k := 2; k <= 15; k++ {
		var T1, T1b int
		var g1 int16
		var cont int16
		var thresh int16
		T1 = int(fixedmath.Celt_udiv(uint32(2*T0v+k), uint32(2*k)))
		if T1 < minperiod {
			break
		}
		// Look for another strong correlation at T1b.
		if k == 2 {
			if T1+T0v > maxperiod {
				T1b = T0v
			} else {
				T1b = T0v + T1
			}
		} else {
			T1b = int(fixedmath.Celt_udiv(uint32(2*secondCheck[k]*T0v+k), uint32(2*k)))
		}
		xy, xy2 = dualInnerProd(x, xb, xb-T1, xb-T1b, N)
		xy = fixedmath.HALF32(xy + xy2)
		yy = fixedmath.HALF32(yyLookup[T1] + yyLookup[T1b])
		g1 = computePitchGain(xy, xx, yy)
		if pitchIabs(T1-prevPeriod) <= 1 {
			cont = prevGain
		} else if pitchIabs(T1-prevPeriod) <= 2 && 5*k*k < T0v {
			cont = fixedmath.HALF16(prevGain)
		} else {
			cont = 0
		}
		thresh = fixedmath.EXTRACT16(fixedmath.MAX16(int32(fixedmath.QCONST16(0.3, 15)),
			fixedmath.MULT16_16_Q15(fixedmath.QCONST16(0.7, 15), g0)-int32(cont)))
		// Bias against very high pitch (very short period) to avoid false-positives
		// due to short-term correlation.
		if T1 < 3*minperiod {
			thresh = fixedmath.EXTRACT16(fixedmath.MAX16(int32(fixedmath.QCONST16(0.4, 15)),
				fixedmath.MULT16_16_Q15(fixedmath.QCONST16(0.85, 15), g0)-int32(cont)))
		} else if T1 < 2*minperiod {
			thresh = fixedmath.EXTRACT16(fixedmath.MAX16(int32(fixedmath.QCONST16(0.5, 15)),
				fixedmath.MULT16_16_Q15(fixedmath.QCONST16(0.9, 15), g0)-int32(cont)))
		}
		if g1 > thresh {
			bestXy = xy
			bestYy = yy
			T = T1
			g = g1
		}
	}
	bestXy = fixedmath.MAX32(0, bestXy)
	var pg int16
	if bestYy <= bestXy {
		pg = int16(q15one)
	} else {
		pg = fixedmath.EXTRACT16(fixedmath.SHR32(fixedmath.Frac_div32(bestXy, bestYy+1), 16))
	}

	for k := 0; k < 3; k++ {
		xcorr[k] = celtInnerProd(x, xb, x, xb-(T+k-1), N)
	}
	if (xcorr[2] - xcorr[0]) > fixedmath.MULT16_32_Q15(fixedmath.QCONST16(0.7, 15), xcorr[1]-xcorr[0]) {
		offset = 1
	} else if (xcorr[0] - xcorr[2]) > fixedmath.MULT16_32_Q15(fixedmath.QCONST16(0.7, 15), xcorr[1]-xcorr[2]) {
		offset = -1
	} else {
		offset = 0
	}
	if pg > g {
		pg = g
	}
	*T0 = 2*T + offset

	if *T0 < minperiod0 {
		*T0 = minperiod0
	}
	return pg
}

// --- Differential-test entry points (used by internal/reftest/oracle) --------

// CeltPitchXcorr runs celtPitchXcorr and returns xcorr[0..maxPitch) plus maxcorr.
func CeltPitchXcorr(x, y []int16, len_, maxPitch int) ([]int32, int32) {
	xcorr := make([]int32, maxPitch)
	maxcorr := celtPitchXcorr(x, y, xcorr, len_, maxPitch)
	return xcorr, maxcorr
}

// PitchDownsample runs pitchDownsample over the C channel buffers and returns the
// len_ downsampled samples.
func PitchDownsample(x [][]int32, len_, C, factor int) []int16 {
	xLp := make([]int16, len_)
	var sc scratch
	pitchDownsample(x, xLp, len_, C, factor, &sc)
	return xLp
}

// PitchSearch runs pitchSearch and returns the estimated pitch lag.
func PitchSearch(xLp, y []int16, len_, maxPitch int) int {
	var pitch int
	var sc scratch
	pitchSearch(xLp, y, len_, maxPitch, &pitch, &sc)
	return pitch
}

// RemoveDoubling runs removeDoubling and returns the pitch gain and the refined
// pitch lag T0 (in/out in C).
func RemoveDoubling(x []int16, maxperiod, minperiod, N, T0, prevPeriod int, prevGain int16) (pg int16, t0Out int) {
	t := T0
	var sc scratch
	pg = removeDoubling(x, maxperiod, minperiod, N, &t, prevPeriod, prevGain, &sc)
	return pg, t
}
