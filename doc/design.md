# Design

## A transliteration, checked against the C

go-opus is a faithful transliteration of libopus **v1.6.1**, kept honest by differential testing. A cgo test harness (build tag `refc`, in `internal/reftest`) compiles a fixed-point build of the C reference (`FIXED_POINT + DISABLE_FLOAT_API`), and every ported layer (range coder, fixed-point math, MDCT, PVQ, bit allocation, NLSF, the synthesis filters) is asserted **bit-exact** against it, usually over exhaustive or multi-second randomized sequences. The harness is test-only: the published module is pure Go with no cgo.

The internal codec packages (`internal/celt`, `internal/silk`, the range coder and the fixed-point math) carry per-file provenance references to the libopus source (for example `// celt/rate.c:249`) and keep the C names and control flow, so each function can be diffed against its original. The public packages are idiomatic Go.

## What is verified

- **Decoder.** The full Opus decoder passes RFC 6716 conformance: all 12 official test vectors decode with the per-packet range state matching libopus exactly. This covers CELT, SILK and hybrid modes, mode switching and redundancy (including the SILK and CELT crossovers), packet loss concealment, and inband FEC (LBRR).
- **Encoder.** The fixed-point encoder produces whole Opus packets byte-identical to the C reference. Its gate ran 10.3 million frame pairs: every frame of a 52-clip corpus across 16 to 128 kbps, CBR, VBR and constrained VBR, complexity 0 to 10, and 2.5, 5, 10 and 20 ms frames. That is 417 MB of packet bytes, all byte-identical, with the range state matching on every frame. Sample rates 8, 12, 16, 24 and 48 kHz are all bit-exact, mono and stereo, and encoded packets decode identically through the Go and the C decoder.
- **Container.** The Ogg writer's pre-skip and end trim are checked by decoding an impulse back to the exact sample it went in at, and its output is validated against ffmpeg, not only against the package's own reader.
- **Untrusted input.** The packet parser, the Ogg reader, the decoder and seeking are fuzzed in CI, and the SIMD kernels are tested against their scalar references, with fuzzing on amd64 and, for the ARMv6 encoder kernels, on an emulated ARM1176.

## CELT-only encoding

CELT is the only encoder mode go-opus plans to support, so the encoder always emits CELT-only packets: valid, spec-compliant Opus that any Opus decoder plays back, well suited to music and general fullband audio, and the natural fit for a fixed-point, bit-exact port. It is not the mode libopus would pick for low-bitrate speech, where it would choose SILK or hybrid. The decoder has no such limit and decodes all three modes.

## Why fixed-point

go-opus tracks the fixed-point build of libopus, not the float build, because integer arithmetic is exactly reproducible across every CPU and compiler, while float output drifts bit for bit (FMA contraction, SIMD reassociation, rounding modes). That determinism is what makes bit-exact differential testing against the C reference possible at all, and it means go-opus produces byte-identical, reproducible output on every platform, which archival and analysis pipelines need. Quality is that of the fixed-point reference; both libopus builds are RFC-conformant and perceptually equivalent (see [audio quality](quality.md)).

Fixed-point is also SIMD-friendly. Integer multiply-accumulate maps straight onto SSE, AVX2 and NEON, and because wrapping two's-complement addition is associative, lane grouping cannot change the result: an integer SIMD kernel stays bit-exact against the same tests as its scalar reference, which float SIMD cannot promise.

## SIMD kernels

Every vector kernel is an optimisation, never a behaviour: each keeps an in-tree scalar reference, is asserted bit-exact against it, and can be switched off with `SIMD_DISABLE=all`, which selects the pure-Go fallback. Output never depends on the CPU.

- Generic primitives come from [github.com/tphakala/simd](https://github.com/tphakala/simd) (assembly plus a pure-Go fallback, cgo-free): the pitch inner product and cross-correlation, the shifted inner product of the pitch search, tone detection and autocorrelation, haar1's Q31 scale, the inner product, the shifts and the folding scale of the normalised bands, the normalisation of the longer decoded bands, the input scan of the inverse MDCT of long blocks, the saturation after the inverse MDCT, the L1 norms of the time-frequency analysis and the pre-filter, the band energy sum, the band-gain requant, the post-filter comb filter, the peak scans, the FFT downshift and the encoder's DTX frame energy.
- Kernels shaped by libopus itself live in `internal/celt` as hand-written assembly: the FFT radix stages and the MDCT rotations (AVX2, NEON and ARMv6), the spreading-decision histogram (SSE2 and NEON), the haar step of the time-frequency analysis, the PVQ search, the whitening filter of the pitch analysis and the window fold of the forward MDCT (AVX2, NEON and ARMv6), the decimation of the pitch analysis and the pre-emphasis at 48 kHz (AVX2 and NEON) and, on 32-bit ARM (ARMv6), the other loops that dominate an encode.

CI runs the suite with SIMD on and off, on an emulated 32-bit ARM core, on 386, and under qemu on x86 CPUs below AVX2, and checks the assembly sources for ISA level, register use and instruction encodings.
