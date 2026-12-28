//go:build !dispatchcount

package celt

// Dispatch observation, default build. The observe* calls the SIMD dispatchers
// make (comb_simd.go, bandgain_simd.go, pitch_simd.go, maxabs_simd.go,
// spreading_hist_{amd64,arm64}.go, fft_kernels_{amd64,arm64,arm}.go,
// mdct_kernels_{amd64,arm64,arm}.go, the FFT downshift in kiss_fft.go, the input scan of
// the inverse MDCT in mdct.go, normaliseResidual in vq.go, and the
// encoder kernels (encoder_kernels.go lists them)) compile to these empty functions, which
// the compiler inlines to nothing, so a normal build carries no counter and no cost (the
// comb zero-alloc guarantee and the tuned hot-path codegen are unaffected). The counting
// twins in dispatch_count.go take over under -tags dispatchcount, where
// dispatch_count_test.go asserts each dispatcher actually reached its vector kernel.
//
// The gap this closes: every SIMD differential suite diffs a dispatcher against a
// scalar reference that is ALSO the dispatcher's fallback, so a green suite cannot
// tell "the vector kernel produced the right answer" from "the vector kernel never
// ran" (issue #72). For the dispatchers with a real fallback BRANCH (comb, spreading
// histogram, FFT stages, MDCT rotations, the input scan of the inverse MDCT,
// normaliseResidual, encoder kernels) the counter sits on the vector
// side of it, so a threshold retune or a lost CPU check that silently demoted every call
// into the scalar fallback drops the count to zero and turns the -tags dispatchcount test
// red.
// For the branch-free wrappers (band-gain, pitch and the shifted sum,
// maxabs, and the FFT downshift past its no-op guard) the counter proves only
// that the dispatcher is exercised; see the header of dispatch_count_test.go for
// exactly what each kind of counter does and does not guarantee.
func observeCombDispatch()      {}
func observeBandGainDispatch()  {}
func observeInnerProdDispatch() {}
func observeXcorrDispatch()     {}
func observeMaxabs32Dispatch()  {}
func observeMaxabs16Dispatch()  {}

// observeInnerProdShiftDispatch marks the simd sum in celtInnerProdShifted
// (pitch_simd.go).
func observeInnerProdShiftDispatch() {}

// observeSpreadingHistDispatch marks the in-tree spreading histogram kernel
// (spreading_hist_{amd64,arm64}.go).
func observeSpreadingHistDispatch() {}

// The FFT stage counters mark the in-tree stage kernels, one per kernel
// (fftStageKernel in fft_kernels_{amd64,arm64,arm}.go).
func observeFFTBfly4x1Dispatch() {}
func observeFFTBfly2x4Dispatch() {}
func observeFFTBfly3Dispatch()   {}
func observeFFTBfly4Dispatch()   {}
func observeFFTBfly5Dispatch()   {}

// observeFFTDownshiftDispatch marks the simd shift in fftDownshift (kiss_fft.go).
func observeFFTDownshiftDispatch() {}

// The MDCT rotation counters mark the in-tree rotation kernels, one per rotation
// (the ...Kernel functions in mdct_kernels_{amd64,arm64,arm}.go).
func observeMDCTPreRotateDispatch()   {}
func observeMDCTPostRotateDispatch()  {}
func observeIMDCTPreRotateDispatch()  {}
func observeIMDCTPostRotateDispatch() {}

// observeIMDCTRangeDispatch marks the simd scan of a contiguous input in imdctRange (mdct.go).
func observeIMDCTRangeDispatch() {}

// observeResidualDispatch marks the simd calls of a band long enough for them in
// normaliseResidual (vq.go).
func observeResidualDispatch() {}

// observeEncoderKernelDispatch marks the encoder kernels, one counter per kernel
// (encoder_kernels.go).
func observeEncoderKernelDispatch(encoderKernel) {}
