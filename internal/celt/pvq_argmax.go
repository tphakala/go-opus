package celt

// pvqArgmaxGo finds where opPvqSearch puts its next pulse: the lowest j with the
// greatest Rxy/Ryy, where Rxy is ((xy+X[j])>>rshift)^2 in Q15 and Ryy is yy+y[j]
// (vq.c:316-351). It returns what pvqArgmaxRef, the C expression, returns, but keeps
// int32 values where the C truncates to int16.
//
// No truncation changes a value for the operands opPvqSearch passes:
//
//   - X[j] is in [0, 23170]. A larger element would on its own give the band enough
//     energy for opPvqSearch to have picked a larger shift. That needs the energy to
//     fit celtInnerProdNormShift's int32, which holds up to a band norm of 2.8 (1.0 is
//     2^normShift). normaliseBands keeps a channel at or below 1.05, and the mid/side
//     and intensity rotations add at most a factor of sqrt(2), so the search never
//     sees more than 1.49. (LFE mode lets bands 2 and up exceed that, but they get no
//     pulses.)
//   - xy+X[j] adds up X over P pulses, the new one included, and P < 2^rshift. So
//     (xy+X[j])>>rshift is in [0, 23170] too, and its square fits an int32.
//   - yy+y[j] is the sum of squares of those P pulses. P is at most 128, the largest K,
//     so it is in [1, 16384], and rshift is 1 to 8.
//
// It stays out of line on purpose. On its own, the compiler turns the update of the
// best element into conditional moves on amd64 and arm64; inside opPvqSearch it leaves
// a branch, which real bands make hard to predict. With NEON or AVX2 only bands of
// fewer than 8 values and near-silent ones get here; opPvqSearch64 takes the others. The
// compiler has no such move for 32-bit ARM, where Linux builds run the whole search in
// opPvqSearchARMv6 instead.
//
//go:noinline
func pvqArgmaxGo(X, y []int32, xy int32, yy int16, rshift int) int {
	_ = y[len(X)-1]        // a short y or an empty X panics here; y[:len(X)] could widen y
	s := uint(rshift) & 31 // the mask drops the compiler's check for a count over 31
	r := (xy + X[0]) >> s
	bestNum := r * r >> 15
	bestDen := int32(yy) + y[0]
	bestID := 0
	for j := 1; j < len(X); j++ {
		r := (xy + X[j]) >> s
		num := r * r >> 15
		den := int32(yy) + y[j]
		// num/den > bestNum/bestDen without a division. Strict, so a tie keeps the
		// earlier element.
		if bestDen*num > den*bestNum {
			bestDen, bestNum, bestID = den, num, j
		}
	}
	return bestID
}
