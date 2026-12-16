//go:build dispatchcount

package opusenc

import "testing"

// TestFrameEnergyDispatchObserved checks that computeFrameEnergy reaches
// i16.DotProductShifted for a non-silent frame. The wrapper has no in-tree fallback
// branch, so the counter proves only that the call site is exercised, not which simd
// kernel ran.
func TestFrameEnergyDispatchObserved(t *testing.T) {
	pcm := make([]int16, 960)
	for i := range pcm {
		pcm[i] = int16(i)
	}
	before := frameEnergyDispatches.Load()
	_ = computeFrameEnergy(pcm, 480, 2)
	if got := frameEnergyDispatches.Load() - before; got != 1 {
		t.Fatalf("computeFrameEnergy reached i16.DotProductShifted %d times, want 1", got)
	}
}
