package celt

import "github.com/tphakala/go-opus/internal/fixedmath"

// celtInnerProdNormShiftGeneric is celt_inner_prod_norm_shift (vq.c:65), the scalar
// reference for the simd-backed celtInnerProdNormShift in bands_math.go. Like pitch_ref.go,
// it has no build tag, so the tests always have it to compare with.
func celtInnerProdNormShiftGeneric(x, y []int32, length int) int32 {
	var sum int64
	for i := 0; i < length; i++ {
		sum += int64(x[i]) * int64(y[i])
	}
	return int32(sum >> (2 * (normShift - 14)))
}

// normScaleupGeneric is norm_scaleup (vq.c:44), the scalar reference for the
// i32.ShiftLeft calls in expRotation and RenormaliseVector (vq.go).
func normScaleupGeneric(X []int32, n, shift int) {
	if shift <= 0 {
		return
	}
	for i := 0; i < n; i++ {
		X[i] = fixedmath.SHL32(X[i], shift)
	}
}

// normScaledownGeneric is norm_scaledown (vq.c:51), the scalar reference for normScaledown
// in vq.go.
func normScaledownGeneric(X []int32, n, shift int) {
	if shift <= 0 {
		return
	}
	for i := 0; i < n; i++ {
		X[i] = fixedmath.PSHR32(X[i], shift)
	}
}

// foldScaleGeneric is the last loop of quant_band (bands.c:1372), the scalar reference for
// the i32.ScaleQ15 call in quantBand (bands.go).
func foldScaleGeneric(dst, x []int32, n int, k int16) {
	for j := 0; j < n; j++ {
		dst[j] = fixedmath.MULT16_32_Q15(k, x[j])
	}
}

// normaliseResidualGeneric is normalise_residual (vq.c:150), the scalar reference for
// normaliseResidual in vq.go.
func normaliseResidualGeneric(iy, X []int32, n int, ryy, gain int32) {
	k := fixedmath.Celt_ilog2(ryy) >> 1
	t := fixedmath.VSHR32(ryy, 2*(k-7)-15)
	g := fixedmath.MULT32_32_Q31(fixedmath.Celt_rsqrt_norm32(t), gain)
	for i := 0; i < n; i++ {
		X[i] = fixedmath.VSHR32(fixedmath.MULT16_32_Q15(int16(iy[i]), g), k+15-normShift)
	}
}

// saturateGeneric is the last loop of celt_synthesis (celt_decoder.c:508), the scalar
// reference for the i32.Clamp call in celtSynthesis (celt_decoder.go).
func saturateGeneric(x []int32) {
	for i := range x {
		x[i] = fixedmath.SATURATE(x[i], sigSat)
	}
}

// sumAbsShiftedGeneric is the loop of l1_metric (celt_encoder.c:650) with its shift as a
// parameter, the scalar reference for i32.SumAbsShifted, which l1_metric, run_prefilter and
// the scan before the inverse MDCT call, and for the tf kernels.
func sumAbsShiftedGeneric(x []int32, shift int) int32 {
	var sum int32
	for _, v := range x {
		sum = fixedmath.ADD32(sum, fixedmath.ABS32(fixedmath.SHR32(v, shift)))
	}
	return sum
}

// computeBandEnergiesGeneric is compute_band_energies (bands.c:95), the scalar reference for
// computeBandEnergies in bands.go, both its simd-backed form and its ARMv6 kernel.
func computeBandEnergiesGeneric(m *celtMode, X, bandE []int32, end, C, LM int) {
	eBands := m.eBands
	N := m.shortMdctSize << LM
	for c := range C {
		for i := 0; i < end; i++ {
			var sum int32
			maxval := celtMaxabs32Generic(X, c*N+int(eBands[i])<<LM, int(eBands[i+1]-eBands[i])<<LM)
			if maxval > 0 {
				shift := fixedmath.IMAX(0, 30-fixedmath.Celt_ilog2(maxval+(maxval>>14)+1)-((((int(m.logN[i])+7)>>bitRes)+LM+1)>>1))
				for j := int(eBands[i]) << LM; j < int(eBands[i+1])<<LM; j++ {
					x := fixedmath.SHL32(X[j+c*N], shift)
					sum = fixedmath.ADD32(sum, fixedmath.MULT32_32_Q31(x, x))
				}
				bandE[i+c*m.nbEBands] = fixedmath.MAX32(maxval, fixedmath.PSHR32(fixedmath.Celt_sqrt32(fixedmath.SHR32(sum, 1)), shift))
			} else {
				bandE[i+c*m.nbEBands] = 1 // EPSILON
			}
		}
	}
}
