package celt

// encoderKernel names a kernel of the encoder for observeEncoderKernelDispatch. All are
// ARMv6 kernels; kernelPvqSearch, kernelTfHaar1L1 and kernelCeltFir5 are also NEON and AVX2
// kernels.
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
	numEncoderKernels
)
