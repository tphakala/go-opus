package celt

// encoderKernel names a kernel of the encoder for observeEncoderKernelDispatch. All are
// ARMv6 kernels; kernelTfHaar1L1 is also the NEON and AVX2 kernel.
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
