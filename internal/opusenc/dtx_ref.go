package opusenc

import "github.com/tphakala/go-opus/internal/fixedmath"

// computeFrameEnergyGeneric is the scalar reference for computeFrameEnergy: the
// compute_frame_energy loop of opus_encoder.c:1080 (FIXED_POINT), with every square
// shifted before it is added, as SHR32(MULT16_16(v,v),shift). computeFrameEnergy runs
// that sum through i16.DotProductShifted, and TestComputeFrameEnergyMatchesScalar and
// FuzzComputeFrameEnergy compare the two. The peak scan still goes through
// celtMaxabs16 (i16.MaxAbs), which the celt package's maxabs tests check against its
// own scalar reference, so the comparison isolates the sum.
//
// This file carries no build tag on purpose, so the differential test always has the
// reference.
func computeFrameEnergyGeneric(pcm []int16, frameSize, channels int) int32 {
	length := frameSize * channels
	if length < 0 || length > len(pcm) {
		panic("opusenc: computeFrameEnergyGeneric: length out of range")
	}
	pcm = pcm[:length]

	sampleMax := celtMaxabs16(pcm, length)
	maxShift := fixedmath.Celt_ilog2(int32(length))
	shift := fixedmath.IMAX(0, (fixedmath.Celt_ilog2(1+sampleMax)<<1)+maxShift-28)

	var energy int32
	for _, v := range pcm {
		energy += fixedmath.SHR32(fixedmath.MULT16_16(v, v), shift)
	}

	energy /= int32(length)
	energy = fixedmath.SHL32(energy, shift)

	return energy
}
