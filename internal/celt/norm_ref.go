package celt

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
