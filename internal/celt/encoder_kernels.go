package celt

// encoderKernel names a kernel of the encoder for observeEncoderKernelDispatch. The ones up
// to kernelMDCTFold are ARMv6 kernels, of which kernelPvqSearch, kernelTfHaar1L1,
// kernelCeltFir5 and kernelMDCTFold are also NEON and AVX2 kernels. The ones after it are
// NEON and AVX2 only.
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
