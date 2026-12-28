//go:build dispatchcount

package celt

import "sync/atomic"

// Dispatch observation, counting build (-tags dispatchcount). The twin of
// dispatch_count_off.go: each observe* call increments a package counter instead
// of doing nothing, so dispatch_count_test.go can assert that a shape which must
// take the vector path actually reached its vector kernel, and that a shape which
// must take the in-tree scalar fallback did not. See dispatch_count_off.go for why
// the differential suites cannot observe this on their own (issue #72).
//
// The counters are atomic because the pitch differential tests run t.Parallel();
// the dispatch tests read them serially (before the parallel batch resumes) and
// use a before/after delta, but atomics keep the increments race-free under -race
// regardless of which tests run alongside.
var (
	combDispatches            atomic.Uint64
	bandGainDispatches        atomic.Uint64
	innerProdDispatches       atomic.Uint64
	xcorrDispatches           atomic.Uint64
	innerProdShiftDispatches  atomic.Uint64
	maxabs32Dispatches        atomic.Uint64
	maxabs16Dispatches        atomic.Uint64
	spreadingHistDispatches   atomic.Uint64
	fftBfly4x1Dispatches      atomic.Uint64
	fftBfly2x4Dispatches      atomic.Uint64
	fftBfly3Dispatches        atomic.Uint64
	fftBfly4Dispatches        atomic.Uint64
	fftBfly5Dispatches        atomic.Uint64
	fftDownshiftDispatches    atomic.Uint64
	mdctPreRotateDispatches   atomic.Uint64
	mdctPostRotateDispatches  atomic.Uint64
	imdctPreRotateDispatches  atomic.Uint64
	imdctPostRotateDispatches atomic.Uint64
	imdctRangeDispatches      atomic.Uint64
	residualDispatches        atomic.Uint64
	encoderKernelDispatches   [numEncoderKernels]atomic.Uint64
)

func observeCombDispatch()            { combDispatches.Add(1) }
func observeBandGainDispatch()        { bandGainDispatches.Add(1) }
func observeInnerProdDispatch()       { innerProdDispatches.Add(1) }
func observeXcorrDispatch()           { xcorrDispatches.Add(1) }
func observeInnerProdShiftDispatch()  { innerProdShiftDispatches.Add(1) }
func observeMaxabs32Dispatch()        { maxabs32Dispatches.Add(1) }
func observeMaxabs16Dispatch()        { maxabs16Dispatches.Add(1) }
func observeSpreadingHistDispatch()   { spreadingHistDispatches.Add(1) }
func observeFFTBfly4x1Dispatch()      { fftBfly4x1Dispatches.Add(1) }
func observeFFTBfly2x4Dispatch()      { fftBfly2x4Dispatches.Add(1) }
func observeFFTBfly3Dispatch()        { fftBfly3Dispatches.Add(1) }
func observeFFTBfly4Dispatch()        { fftBfly4Dispatches.Add(1) }
func observeFFTBfly5Dispatch()        { fftBfly5Dispatches.Add(1) }
func observeFFTDownshiftDispatch()    { fftDownshiftDispatches.Add(1) }
func observeMDCTPreRotateDispatch()   { mdctPreRotateDispatches.Add(1) }
func observeMDCTPostRotateDispatch()  { mdctPostRotateDispatches.Add(1) }
func observeIMDCTPreRotateDispatch()  { imdctPreRotateDispatches.Add(1) }
func observeIMDCTPostRotateDispatch() { imdctPostRotateDispatches.Add(1) }
func observeIMDCTRangeDispatch()      { imdctRangeDispatches.Add(1) }
func observeResidualDispatch()        { residualDispatches.Add(1) }

func observeEncoderKernelDispatch(k encoderKernel) { encoderKernelDispatches[k].Add(1) }
