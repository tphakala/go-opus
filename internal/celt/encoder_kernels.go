package celt

// encoderKernel names a kernel of the encoder for observeEncoderKernelDispatch. The function
// that dispatches to it shows which CPUs have it: hasEncoderKernels is for ARMv6 and
// hasEncoderKernels64 for NEON and AVX2.
type encoderKernel int

const (
	kernelPvqSearch encoderKernel = iota
	kernelStereoItheta
	kernelBandEnergies
	kernelExpRotation
	kernelIcwrs
	kernelCeltFir5
	kernelTransientHighPass
	kernelTransientForward
	kernelTransientBackward
	kernelTfCopyL1
	kernelTfHaar1L1
	kernelMDCTFold
	kernelDecimate2
	kernelPreemphasis
	numEncoderKernels
)
