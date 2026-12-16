//go:build dispatchcount

package opusenc

import "sync/atomic"

// Dispatch observation, counting build (-tags dispatchcount); the twin of
// dispatch_count_off.go. dispatch_count_test.go asserts that computeFrameEnergy
// reaches its simd sum.
var frameEnergyDispatches atomic.Uint64

func observeFrameEnergyDispatch() { frameEnergyDispatches.Add(1) }
