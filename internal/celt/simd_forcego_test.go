package celt

import (
	"os"
	"testing"

	"github.com/tphakala/simd/cpu"
)

// Forced-fallback guard for the simd Go path (#38).
//
// The pitch, shifted sum and DTX frame energy (i16), the peak scan (i16 and i32) and the
// haar1/band-gain/comb/FFT downshift/norm/band energy/shifted magnitude/inverse MDCT scan
// and saturation (i32) kernels are backed by github.com/tphakala/simd, which selects NEON/SSE2/AVX2
// assembly at compile time on arm64/amd64, ARMv6 assembly for some of them on
// linux/arm from GOARM=6, and a pure-Go fallback (dotGo/xcorrGo, scaleQ31Go, ...)
// everywhere else. go-opus's own differential suites (pitch_simd_test.go,
// haar1_simd_test.go, bandgain_simd_test.go, comb_simd_test.go, norm_simd_test.go,
// maxabs_simd_test.go, TestFFTDownshiftMatchesRef in fft_oracle_test.go,
// TestMDCTMatchesFrozenRef in mdct_oracle_test.go, TestSumAbsShiftedMatchesScalar in
// celt_encoder_test.go, TestBandEnergiesMatchRef in encoder_kernels_test.go and, in
// internal/opusenc, dtx_test.go) run on the amd64/arm64 CI hosts,
// so they normally exercise the assembly, never that Go fallback.
// On riscv64/ppc64le/s390x/loong64/wasm the fallback's bit-exactness would then rest
// only on the simd library's own tests, not go-opus's gate.
//
// The `forcego` CI leg closes that gap: it sets SIMD_DISABLE=all in the
// environment, which the simd cpu package honours at init() by clearing every
// detected CPU feature (cpu.applyDisable's "all" token does *f = Features{}).
// With no feature bits set, every kernel dispatch falls to its default arm, the
// exact same Go functions the exotic arches run, so the existing differential
// tests now cover the fallback on a native host. The in-tree spreading histogram,
// encoder, FFT stage and MDCT rotation kernels read the same simd flags
// (spreading_hist_{amd64,arm64}.go, encoder_kernels_{amd64,arm64}.go, band_kernels_arm.go,
// fft_kernels_{amd64,arm64,arm}.go, mdct_kernels_{amd64,arm64,arm}.go), so the forced leg runs their Go forms too.
//
// This guard exists so that leg cannot silently pass without actually forcing
// the fallback: a green run only proves coverage if the feature flags really are
// cleared. SIMD_DISABLE is read once in cpu.init(), before any package-level
// feature-var initializer, so it must be present in the environment when the
// test binary starts; os.Setenv here would be too late. The leg therefore also
// sets GOOPUS_ASSERT_SIMD_DISABLED so this assertion only fires when the fallback
// is meant to be forced, and stays a no-op in the normal (SIMD-enabled) test
// runs on developer machines and the main CI matrix. TestSIMDDispatchEnabled
// (dispatch_count_test.go) is the opposite check for the normal dispatch run.
func TestSIMDFallbackForced(t *testing.T) {
	if os.Getenv("GOOPUS_ASSERT_SIMD_DISABLED") == "" {
		t.Skip("only asserted in the CI runs that force the Go fallback (SIMD_DISABLE=all)")
	}
	var zero cpu.Features
	for arch, features := range map[string]cpu.Features{
		"x86": cpu.X86, "arm64": cpu.ARM64, "32-bit ARM": cpu.ARM,
	} {
		if features != zero {
			t.Fatalf("SIMD_DISABLE=all did not clear %s CPU features (%+v); the "+
				"forced-Go-fallback leg is exercising SIMD, not the pure-Go path", arch, features)
		}
	}
}

// TestARMv6KernelsSelected is the opposite guard, for the `test-armv6` CI leg. The
// pure-Go fallback gives the same results, so the leg would also pass on it, for
// example with GOARM=5 or without GOARCH=arm. simd's flag alone would not show an ARMv6
// build that compiled encoder_kernels_noasm.go, where the kernel tests do not exist.
func TestARMv6KernelsSelected(t *testing.T) {
	if os.Getenv("GOOPUS_ASSERT_ARMV6") == "" {
		t.Skip("only asserted in the ARMv6 CI leg (linux/arm, GOARM=6)")
	}
	if !cpu.ARM.ARMv6 || !hasEncoderKernels {
		t.Fatalf("ARMv6 kernels not selected: simd's %v, the encoder's %v (cpu.Info() = %q)",
			cpu.ARM.ARMv6, hasEncoderKernels, cpu.Info())
	}
}

// TestX86TierUnderQEMU guards the `test-x86-tiers` CI legs, which run the package under
// qemu-x86_64 CPU models below AVX2 so that a kernel reached on a CPU without its
// feature faults or fails its dispatch test. A qemu that changed a model's features
// would turn a leg into another copy of a tier already covered, so the leg names its
// tier in GOOPUS_ASSERT_X86_TIER and this test checks both the features the tier has and
// the ones it lacks.
func TestX86TierUnderQEMU(t *testing.T) {
	tier := os.Getenv("GOOPUS_ASSERT_X86_TIER")
	if tier == "" {
		t.Skip("only asserted in the CI legs that run under qemu-x86_64 CPU models")
	}
	f := cpu.X86
	type feature struct {
		name string
		set  bool
	}
	var have, lack []feature
	switch tier {
	case "Opteron_G5": // AVX, FMA3 and F16C, no AVX2
		have = []feature{{"AVX", f.AVX}, {"FMA", f.FMA}}
		lack = []feature{{"AVX2", f.AVX2}}
	case "SSE2": // qemu64 stripped to the amd64 baseline
		have = []feature{{"SSE2", f.SSE2}}
		lack = []feature{{"SSE3", f.SSE3}, {"SSSE3", f.SSSE3}, {"SSE4.1", f.SSE41}, {"SSE4.2", f.SSE42}, {"AVX", f.AVX}, {"AVX2", f.AVX2}}
	default:
		t.Fatalf("unknown GOOPUS_ASSERT_X86_TIER %q, want Opteron_G5 or SSE2", tier)
	}
	for _, x := range have {
		if !x.set {
			t.Errorf("tier %s: %s not reported (cpu.Info() = %q)", tier, x.name, cpu.Info())
		}
	}
	for _, x := range lack {
		if x.set {
			t.Errorf("tier %s: %s reported, the tier must not have it (cpu.Info() = %q)", tier, x.name, cpu.Info())
		}
	}
}
