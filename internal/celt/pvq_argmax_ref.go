package celt

import "github.com/tphakala/go-opus/internal/fixedmath"

// pvqArgmaxRef is the position search of op_pvq_search_c as the C writes it
// (vq.c:316-351): position 0 ahead of the loop, then every position that strictly
// beats the best so far. It is the reference that the forms opPvqSearch runs,
// pvqArgmaxGo and the ARMv6 pvqArgmaxAsm, are tested against. len(X) must be at least 1.
func pvqArgmaxRef(X, y []int32, xy int32, yy int16, rshift int) int {
	var Rxy, Ryy, bestDen int16
	var bestNum int32
	var j, bestID int
	N := len(X)

	// Calculations for position 0 are out of the loop. y[j] is already multiplied by
	// two, so we don't have to do it here.
	Rxy = fixedmath.EXTRACT16(fixedmath.SHR32(fixedmath.ADD32(xy, X[0]), rshift))
	Ryy = fixedmath.ADD16(yy, fixedmath.EXTRACT16(y[0]))
	Rxy = fixedmath.EXTRACT16(fixedmath.MULT16_16_Q15(Rxy, Rxy))
	bestDen = Ryy
	bestNum = int32(Rxy)
	for j = 1; j < N; j++ {
		Rxy = fixedmath.EXTRACT16(fixedmath.SHR32(fixedmath.ADD32(xy, X[j]), rshift))
		Ryy = fixedmath.ADD16(yy, fixedmath.EXTRACT16(y[j]))
		Rxy = fixedmath.EXTRACT16(fixedmath.MULT16_16_Q15(Rxy, Rxy))
		// Check num/den >= best_num/best_den without any division.
		if fixedmath.MULT16_16(bestDen, Rxy) > fixedmath.MULT16_16(Ryy, fixedmath.EXTRACT16(bestNum)) {
			bestDen = Ryy
			bestNum = int32(Rxy)
			bestID = j
		}
	}
	return bestID
}
