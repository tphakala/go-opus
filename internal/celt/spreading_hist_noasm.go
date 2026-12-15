//go:build !arm64 && !amd64

package celt

// hasSpreadingHistAsm is false: this GOARCH has no spreading histogram kernel.
const hasSpreadingHistAsm = false

// spreadingHist on architectures without a hand-written kernel is the pure-Go
// reference. TestSpreadingHistMatchesGeneric skips here, but
// TestSpreadingDecisionMatchesC still pins the reference to libopus. Like the
// kernel wrappers it bounds x by len(x), so a short x panics instead of being
// read into its spare capacity.
func spreadingHist(x []int32, N int) (t0, t1, t2 int) {
	if N <= 0 {
		return 0, 0, 0
	}
	_ = x[N-1]
	return spreadingHistGeneric(x, N)
}
