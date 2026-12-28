# Third-party provenance

go-opus is a native Go port of the Opus audio codec. Unlike a clean-room
reimplementation, the codec logic here is a deliberate transliteration of
libopus: the decoder is specified by RFC 6716, but the encoder is not specified
by any RFC, so libopus is effectively the specification and the only sane route
is a faithful port of it. go-opus is therefore a derivative work of libopus and
is licensed under the same 3-clause BSD license (see LICENSE).

## libopus (BSD 3-clause, transliteration reference)

- Upstream: https://gitlab.xiph.org/xiph/opus (GitHub mirror: xiph/opus).
- Transliteration reference pinned at tag **v1.6.1**. Doc line numbers in docs/
  cite commit 3da9f7a6 (v1.6.1+50); expect a few lines of drift against the tag.
- Every transliterated Go file keeps the upstream libopus BSD 3-clause copyright
  header. The frozen build configuration ported is FIXED_POINT +
  DISABLE_FLOAT_API, with no QEXT/RES24/dnn/CUSTOM_MODES.
- Opus is an IETF codec with royalty-free patent grants (see LICENSE for the
  IPR links). A reimplementation/port is clean with respect to those grants.
- The pinned libopus sources live under internal/reftest as a git submodule and
  are built only by the cgo differential-test harness (build tag `refc`); they
  are never compiled into the published pure-Go module.

## SIMD

- github.com/tphakala/simd (MIT, same author) is a runtime dependency. It backs
  the two hot pitch kernels (celt_inner_prod and xcorr_kernel) through
  i16.DotProduct and i16.XCorr, the shifted sums of the pitch search, the tone
  detection and the autocorrelation and the DTX frame energy
  (compute_frame_energy) through i16.DotProductShifted, the band energy sum
  (compute_band_energies) through i32.SumSqShiftedQ31, the FFT downshift
  (fft_downshift) through i32.ShiftRight and i32.ShiftRightRound, the in-place
  Q31 scale of the haar1 transform through i32.ScaleQ31, the inner product of
  the normalised bands (celt_inner_prod_norm_shift) through i32.DotProduct,
  their scale-down (norm_scaledown) through i32.ShiftRightRound, their scale-up
  (norm_scaleup) through i32.ShiftLeft and the folding scale of quant_band
  through i32.ScaleQ15, the longer bands of normalise_residual through
  i32.GainQ31 and i32.ShiftLeft, the scan before the inverse MDCT at stride 1
  through i32.MinMax and i32.SumAbsShifted, the saturation after every inverse
  MDCT through i32.Clamp,
  the sums of shifted magnitudes in tf_analysis and run_prefilter through
  i32.SumAbsShifted, the band-gain requant on both paths (normaliseBands /
  denormaliseBands) through i32.GainQ31, the post-filter comb (combFilterConst)
  through i32.FIRSymValidQ15, and the peak scans (celt_maxabs16 and
  celt_maxabs32) through i16.MaxAbs and i32.MaxAbs, mirroring the go-flac
  scalar-reference-plus-SIMD structure. The library is pure Go plus its own
  per-arch assembly (SMLAL/SMLAL2 on arm64, PMADDWD/AVX2 on amd64, SMLAD on
  32-bit ARM Linux from ARMv6) and has no cgo; it pulls golang.org/x/sys
  (indirect, also cgo-free) for CPU-feature detection. Each kernel keeps a
  scalar reference (internal/celt/pitch_ref.go for pitch,
  internal/celt/haar1_ref.go and internal/celt/bandgain_ref.go for the i32
  kernels, internal/celt/norm_ref.go for the norm inner product, the shifts,
  the folding scale, normalise_residual, the saturation, the sums of shifted
  magnitudes and the band energies, internal/celt/comb_ref.go for the comb
  filter, internal/celt/maxabs_ref.go for the peak scans,
  internal/opusenc/dtx_ref.go for the frame energy, and the frozen
  inverseMDCTRef in internal/celt/mdct_oracle_test.go for the scan before the
  inverse MDCT and fftDownshiftRef in internal/celt/fft_oracle_test.go for the
  downshift) that the library results are asserted bit-exact against
  (internal/celt/pitch_simd_test.go, internal/celt/haar1_simd_test.go,
  internal/celt/bandgain_simd_test.go, internal/celt/norm_simd_test.go,
  internal/celt/encoder_kernels_test.go for the band energies,
  internal/celt/comb_simd_test.go, internal/celt/maxabs_simd_test.go,
  internal/celt/celt_encoder_test.go for the sums of shifted magnitudes,
  internal/celt/mdct_oracle_test.go, internal/celt/fft_oracle_test.go,
  internal/opusenc/dtx_test.go).
- The FFT stage kernels in internal/celt (fft_kernels_amd64.s, fft_kernels_arm64.s,
  fft_kernels_arm.s) are ported from github.com/tphakala/simd 45b9bce (package
  cint) by the same author and are covered by this module's license. They are
  checked bit-exact against the C-shaped kfBfly2 to kfBfly5 and the frozen
  reference in internal/celt/fft_oracle_test.go.
- The MDCT rotation kernels in internal/celt (mdct_kernels_amd64.s,
  mdct_kernels_arm64.s, mdct_kernels_arm.s; not the fold in mdct_kernels_arm.s,
  which was written here) are ported from
  github.com/tphakala/simd 45b9bce (package cint) by the same author and are
  covered by this module's license. They are checked bit-exact against the
  C-shaped loops in mdct.go and the frozen references in
  internal/celt/mdct_oracle_test.go.
- The asmcheck package of github.com/tphakala/simd checks the hand-written
  assembly in internal/celt (internal/celt/asm_check_test.go). It pulls
  golang.org/x/arch (BSD 3-clause, indirect) for its disassemblers. Only
  test files import it, so neither is compiled into the module.

## Test corpus and conformance vectors

- RFC 6716 / RFC 8251 official Opus test vectors: fetched and sha256-verified by
  scripts/fetch-vectors.sh, used for testing only, never committed (see
  .gitignore and testdata/vectors.sha256). RFC 8251 is the archive that matters;
  it only revised the .dec reference outputs.
- Local corpus (bird recordings, speech, music, sine sweeps, silence, noise) is
  used by differential tests and is not committed.

## Ruleguard DSL

- github.com/quasilyte/go-ruleguard/dsl (BSD 3-clause): build-time-only
  dependency backing the custom gocritic ruleguard matchers in rules/. Anchored
  by tools/tools.go; never compiled into the module.
