package celt

// encoderKernel names an ARMv6 kernel of the encoder for observeEncoderKernelDispatch.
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
