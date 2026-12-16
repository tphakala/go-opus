//go:build !dispatchcount

package opusenc

// observeFrameEnergyDispatch marks the simd sum in computeFrameEnergy. In the default
// build it is empty and inlines to nothing; dispatch_count.go counts under -tags
// dispatchcount. internal/celt/dispatch_count_off.go explains why the differential
// tests cannot see this on their own.
func observeFrameEnergyDispatch() {}
