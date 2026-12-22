package celt

// sumAbsShifted returns the sum of |v>>shift| over x. The absolute value is written
// without a branch: Go compiles ABS32 to one on 32-bit ARM.
func sumAbsShifted(x []int32, shift int) int32 {
	s := shift & 31
	var sum int32
	for _, v := range x {
		v >>= s
		sign := v >> 31
		sum += (v ^ sign) - sign
	}
	return sum
}
