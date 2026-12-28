# AGENTS.md

Orientation for coding agents and automated reviewers working on this repository. README.md is the user-facing showcase, and `doc/` holds the public detail (`packages.md`, `performance.md`, `design.md`, `quality.md`); `THIRD_PARTY.md` records provenance. This file is the map for changing and reviewing the code.

## What this is

`github.com/tphakala/go-opus` is a pure-Go Opus codec (RFC 6716), a transliteration of libopus v1.6.1 built as `FIXED_POINT + DISABLE_FLOAT_API`. It is the Opus member of a family with go-wav, go-flac, go-aac, go-m4a and go-mp3, and it presents the same API shape as them (`pcm` facade, `NewX` plus `Reset`, flat `Config`, one-shot helpers). It aims to:

1. **Build anywhere Go builds.** No cgo in the published module. The runtime dependency is `github.com/tphakala/simd` (assembly plus pure-Go fallback, also cgo-free) with its indirect `golang.org/x/sys`. `golang.org/x/arch` is test-only, an indirect requirement through `simd/asmcheck`, which only `_test.go` files import. `go-ruleguard/dsl` is lint-only behind a build tag.
2. **Be bit-exact with libopus.** Every ported layer, and the encoder's whole packets, are asserted byte-identical to the pinned C reference. The decoder passes all 12 RFC 6716 / RFC 8251 test vectors. Bit-exactness is the correctness contract of the internal codec packages.
3. **Survive hostile input.** The packet parser, the Ogg readers and the decoder parse untrusted bytes. They must never panic, and allocations driven by a stream's own claims must stay bounded. Consumers are long-running services (BirdNET-Go is the main one).
4. **Stay fast and allocation-light.** Steady-state encode and decode of the `opus` codec allocate nothing per frame (benchmarked in `opus/bench_test.go`, asserted by test for the multistream encoder, for CELT decoding through `opus` and `oggopus`, for SILK, hybrid and mode-transition decoding (with loss, CNG and FEC) through `opus` and `opus.MultistreamDecoder`, for SILK and hybrid decoding through `oggopus`, and for `oggopus` seeks with and without a landing page). Encoders and decoders are poolable through `Reset`.

Packages:

| Package | Role |
|---|---|
| `opus` | Raw packet codec: `Encoder`, `Decoder`, multistream variants, packet inspection, `Version`, sentinel errors. Decoder is the full RFC 6716 decoder; encoder is CELT-only |
| `oggopus` | RFC 7845 Ogg Opus container: io-based `Encoder` and `Decoder`, unexported container reader and writer layers (`reader.go`, `writer.go`), pages, OpusHead and OpusTags, seek and `Length`, one-shot helpers |
| `pcm` | Uniform `<module>/pcm` facade over `oggopus`; its types are aliases, so the two interoperate without conversion |
| `internal/celt` | CELT codec port (decoder and CELT-only encoder), scalar references and SIMD dispatch |
| `internal/silk` | SILK decoder port |
| `internal/opusdec`, `internal/opusenc` | Top-level `opus_decoder.c` and `opus_encoder.c` ports (mode transitions, redundancy, PLC, FEC, multistream) |
| `internal/rangecoding`, `internal/fixedmath`, `internal/silkmath` | Range coder and the two fixed-point macro dialects |
| `internal/packet` | TOC, frame codes 0-3, self-delimited framing, padding, repacketizer |
| `internal/opuscompare` | Go port of `opus_compare.c`, the RFC conformance comparator |
| `internal/reftest` | cgo differential harness against pinned libopus (build tag `refc`, test-only) |
| `internal/opustest` | Synthetic SILK and hybrid packet generator for tests (the encoder is CELT-only), the shared heap-allocation counter (`MallocsUntilZero`), the short-slice probe for len-bounded reslices, written or read (`ProbeShort`), and the output gains with the factors libopus derives from them (`Gains`); imported only by `_test.go` files |
| `internal/wav` | Minimal 16-bit PCM WAV reader for the CLIs |
| `cmd/goopusdec`, `cmd/wav2opus`, `cmd/gentables` | Decoder CLI, encoder CLI and benchmark side, table generator |
| `rules`, `tools` | gocritic ruleguard matchers (build tag `ruleguard`, lint-only); pinned tool dependencies |

Non-goals: SILK-only and hybrid encoding (the encoder always emits CELT-only packets), the float API, channel mapping family 3 (no projection decoder), and the libopus options compiled out of the frozen config (QEXT, RES24, DRED, deep PLC, OSCE, custom modes).

### API stability

The module is past v1. The exported API of `opus`, `oggopus` and `pcm` is the contract: do not change a signature, remove a symbol, change an error sentinel or change emitted bytes without calling it out as breaking and a major-version discussion first. A change that breaks alignment with the sibling libraries needs the siblings considered. `opus.Version` (in `opus/opus.go`) must equal the release tag; the release workflow checks it. Bump it only through `task release VERSION=x.y.z` (`scripts/release.sh`), never by hand.

## Design rules you must not break

A change that violates one of these is wrong even if tests pass.

1. **No cgo in the module, ever.** `CGO_ENABLED=0` must build everything outside `internal/reftest`. cgo lives only in `internal/reftest/oracle` behind the `refc` tag and is never imported by library code. Do not add a runtime dependency.
2. **Fixed-point only, bit-exact with libopus v1.6.1.** The frozen config is `FIXED_POINT + DISABLE_FLOAT_API`, so `opus_res` is `int16` throughout. Do not introduce floating point into the codec path, and do not "simplify" a macro helper in `fixedmath` or `silkmath`: the exact integer expression is the contract (wrapping, truncation and shift order included). On 32-bit targets `MULT16_32_Q15` and `MULT16_32_Q16` take the form libopus uses without `OPUS_FAST_INT64`, which is exact; the int64 expression stays in each macro as the definition, and `TestMult16x32MatchesInt64Form` compares the two.
3. **Keep the mapping back to the C.** The transliteration packages keep C names, control flow and per-file provenance comments (e.g. `// celt/rate.c:249`). A refactor that makes them idiomatic at the cost of diffability against libopus is unwanted. Public packages are idiomatic Go.
4. **The libopus pin is deliberate.** v1.6.1 is a submodule at `internal/reftest/libopus`. Re-pinning is a per-release act (regenerate the oracle wrappers, rerun on amd64 and arm64), never a drive-by.
5. **SIMD is an optimisation, never a behaviour.** Each `tphakala/simd`-backed kernel (pitch, the shifted sums of the pitch search, the tone detection and the autocorrelation, haar1, band-gain, comb filter, maxabs, the norm inner product, shifts and folding scale, the residual normalisation, the saturation after the inverse MDCT, the sums of shifted magnitudes, the band energy sum, the DTX frame energy) keeps an in-tree scalar reference (`*_ref.go`; `celtInnerProdShiftedGeneric` in `pitch_ref.go`, `computeFrameEnergyGeneric` in `internal/opusenc/dtx_ref.go`), and the simd-backed FFT downshift and input scan of the inverse MDCT keep frozen copies, `fftDownshiftRef` in `fft_oracle_test.go` and the scan in `inverseMDCTRef` in `mdct_oracle_test.go`. The in-tree kernels follow the same rule, with their references in `spreading_hist.go` and, for the FFT stage kernels, the C-shaped `kfBfly2` to `kfBfly5` in `kiss_fft.go` plus the frozen `opusFFTImplRef` in `fft_oracle_test.go` and, for the MDCT rotation kernels, the C-shaped loops in `cltMDCTForward` and `cltMDCTBackward` (`mdct.go`) plus the frozen `forwardMDCTRef` and `inverseMDCTRef` in `mdct_oracle_test.go`. The kernels of `tfHaar1L1` and `tfCopyL1` (NEON and AVX2 in `encoder_kernels_{arm64,amd64}.s`, for `tfHaar1L1` only; ARMv6 in `frame_kernels_arm.s`) have `haar1Generic` and the C-shaped `sumAbsShiftedGeneric` in `norm_ref.go`. The PVQ search kernels (NEON and AVX2 in `encoder_kernels_{arm64,amd64}.s`, ARMv6 in `band_kernels_arm.s`) have `opPvqSearchGo` in `vq.go`. The kernels of `celtFir5` (NEON and AVX2 in `encoder_kernels_{arm64,amd64}.s`, ARMv6 in `frame_kernels_arm.s`) have the C loop `celtFir5Generic` in `pitch_ref.go`. Three more are NEON and AVX2 in `encoder_kernels_{arm64,amd64}.s`: the decimation of `pitchDownsample`, with the loop for factors other than 2 as reference, the 48 kHz pre-emphasis, with `celtPreemphasisGeneric` in `encoder_kernels_test.go`, and the fold of `cltMDCTForward`, with `forwardMDCTRef`. The other ARMv6 encoder kernels (`band_kernels_arm.s`, `frame_kernels_arm.s` and the fold in `mdct_kernels_arm.s`) have the Go path of their dispatcher as reference, except the band energies and the pulse index, which have `computeBandEnergiesGeneric` in `norm_ref.go` and `icwrsGeneric` in `cwrs.go`, and the transient passes and the fold also a frozen one, in `transient_oracle_test.go` and `mdct_oracle_test.go`. `pvqArgmaxGo` is Go only; its C-shaped reference is in `pvq_argmax_ref.go`. So is the table form of `bits2pulses`, which is built from its reference, the C search `bits2pulsesGeneric` in `rate.go`, and so are `icwrsGo`, with `icwrsGeneric`, and the mono and stereo loops of `deemphasis`, with `deemphasisGeneric` in `celt_decoder.go`. The pitch search, whose fine pass skips the lags without a correlation, has frozen C-shaped copies in `pitch_oracle_test.go`. The SIMD result is asserted bit-exact against each, and output must not depend on the CPU. A new or changed kernel needs a differential test and, where the input space is large, a fuzz target.
6. **The scratch zeroing contract.** C's stack `ALLOC` is uninitialised, Go's `make` zeroes, and a pooled buffer carries the previous frame's values. Every pooled buffer must be fully written before it is read. `internal/celt/scratch.go` documents the contract and the `poison` tag enforces it; read it before touching any scratch field. Decoder scratch is presized to its worst case in `celt.NewDecoder` (`presizeDecode`, plus `SetDownsample` for the sub-48 kHz deemphasis buffer); a new decode buffer needs a bound there and still goes through `alloc` at its use site. The per-frame C `ALLOC` buffers of `internal/silk` and of `opusDecodeFrame` in `internal/opusdec` are not pooled: they are fixed-size local arrays sized by the C maxima and sliced `[:n:n]`, and a new per-frame buffer there follows that pattern, with its bound commented and `go build -gcflags=-m` showing it on the stack. `internal/opusdec` does reuse buffers held on its decoders (the multistream `buf`, and the packet-parse scratch `pkt`/`pktFrames` and `valPkt`/`valFrames`); they too must be fully written before they are read, and neither the poison harness nor the CELT presizing covers them. A pooled or caller-supplied buffer can carry spare capacity, so new or changed code bounds a reslice that is written through by len (`x[:n:len(x)]`): a two-index reslice checks only capacity, and a short slice would be written past its length instead of panicking. The exception is a pool growing its own buffer after a `cap(x) >= n` check, which is meant to reach into capacity.
7. **Decoding untrusted bytes is total and bounded.** Malformed packets and Ogg input return an error, never a panic or an index error. A length or count read from the stream is checked against what is present before it drives a `make`, a loop or an offset. The one-shot `oggopus.DecodeInterleaved` stops at `DefaultMaxDecodedBytes` (1 GiB) with a wrapped `ErrDecodeLimit`, because a tiny DTX stream decodes to far more than its size; `DecodeInterleavedLimit` takes the ceiling and `NewDecoder` streams in bounded memory. A packet reassembled across Ogg pages is capped: an audio packet over 122,880 bytes per Opus stream fails with a wrapped `ErrPacketTooLarge`, latched until a successful `SeekToSample`, `SeekToSampleExact` or `Reset`; more than 64 MiB of consecutive pages that complete no audio packet fail the same way, so an endless source is not read forever; and OpusHead and OpusTags are cut at 61,440 bytes instead of failing, unless one header packet spans more than 32 MiB (pages without segments included), when `NewDecoder` and `Reset` fail with a wrapped `ErrPacketTooLarge`.
8. **Typed errors with `%w`.** Map conditions to sentinels so callers can use `errors.Is`:
   - `opus`: `ErrBadArg`, `ErrBufferTooSmall`, `ErrInvalidPacket`, `ErrInternal`, `ErrUnsupported`.
   - `oggopus`: `ErrInvalidConfig`, `ErrClosed`, `ErrNotOpus` (first packet is not an OpusHead; not returned for non-Ogg input, a corrupt OpusHead or OpusTags errors), `ErrSeekUnsupported`, `ErrInvalidSeek`, `ErrPacketTooLarge`. The `oggopus` decoder also returns a wrapped `opus.ErrUnsupported` for an OpusHead channel mapping family it cannot decode (3, reserved 4 to 254).
   - `ErrDecodeLimit` and `ErrPacketTooLarge` are resource limits, not verdicts on the stream. Keep them distinct from the corruption errors.
   - A nil sink, source or context returns a plain error rather than panicking. No method of a zero-value encoder or decoder panics in either package: the `opus` `Reset` and `SetGain` methods do nothing, the `oggopus` `Reset` methods initialize the value or return an error, any other method with an error result returns a plain error (the package's unexported `errUninitialized`), and a getter returns its zero value.
   - `EncodeInterleavedContext` returns an error wrapping `ctx.Err()` on cancellation (a caller decision, not a stream error) and may leave a partial stream, with no end-of-stream page, on the sink.
9. **Decode output is always 48 kHz interleaved little-endian `int16`.** `Info.InputSampleRate` is informational only; label decoded PCM with the output rate (`OutputSampleRate`). The encoder accepts 8, 12, 16, 24 and 48 kHz, mono or stereo; `Config.Complexity` zero means the default (10), so the useful range is 1..10; frame durations are multiples of 20 ms (20 to 120).
10. **Container timing is inline.** The Ogg writer carries duration in per-page granule positions, so no seeking is required on the sink. Pre-skip and end trim must decode back to the exact sample (impulse test), and output is validated against ffmpeg, not only the package's own reader.
11. **The version is single-sourced.** The OpusTags vendor string derives from `opus.Version`; do not restate it as a literal.
12. **Concurrency.** An `Encoder` or `Decoder` is not safe for concurrent use. There is no mutable package-level state that affects output: the only package-level mutables are the `oggopus` encoder and decoder pools and the two codec-constructor variables (`newFrameEncoder`, `newFrameDecoder`; tests substitute only `newFrameDecoder`), and the SIMD dispatch is decided once at init.
13. **Interop and the C reference are the oracle.** Encoder packets are byte-identical to libopus across the gate corpus; decoder output matches the RFC 8251 reference outputs. Do not weaken a differential assertion to make a change pass.
14. **Opus-specific kernels live in this module; `tphakala/simd` holds generic primitives only.** A kernel whose contract needs libopus's name, its table or twiddle layout, or "as libopus does it" to state it (the FFT butterflies, the MDCT pre- and post-rotations, haar1, celt_fir5, the PVQ search, the spreading histogram) belongs in `internal/celt` as an in-tree kernel, like `spreading_hist`, the FFT stages (`fft_kernels`), the MDCT rotations (`mdct_kernels`), the NEON and AVX2 encoder kernels (`encoder_kernels`) and the ARMv6 ones (`band_kernels`, `frame_kernels`): its own assembly per arch, a scalar reference, a parity test, a fuzz target, a dispatch counter, and a flag set from simd's CPU features so `SIMD_DISABLE` turns it off. A primitive whose contract can be stated without Opus (a dot product, a shifted or rounded sum, an elementwise op, a reduction) goes in simd, even when go-opus is its only user. Never add an Opus-specific kernel to simd or ask for one there; a defect or gap in a generic simd primitive is fixed in simd, not worked around here.

## Layout

```
opus/            encoder.go, decoder.go, multistream_*.go, opus.go (Version, errors), conformance_test.go,
                 golden_test.go
oggopus/         encoder.go, decoder.go, writer.go, reader.go, page.go, header.go, seek.go,
                 decode_oneshot.go, config.go, errors.go, crc.go
pcm/             facade (aliases of oggopus), one-shot helpers, example_test.go
internal/celt/   codec port; *_ref.go scalar references, *_simd.go dispatchers, scratch*.go pool,
                 spreading_hist_{amd64,arm64,noasm}.go plus .s, pvq_argmax{,_ref}.go,
                 fft_kernels_{amd64,arm64,arm,noasm}.go plus .s (FFT stages),
                 mdct_kernels_{amd64,arm64,arm,noasm}.go plus .s (MDCT rotations; on ARMv6 also the
                 forward fold),
                 band_kernels_arm.go, frame_kernels_arm.go plus .s and
                 encoder_kernels_noasm.go (ARMv6 encoder kernels),
                 encoder_kernels_{amd64,arm64}.go plus .s and encoder_kernels64_noasm.go
                 (64-bit encoder kernels), encoder_kernels.go (names of both),
                 dispatch_count*.go
internal/silk/   decoder port; internal/opusdec, internal/opusenc: top-level ports
internal/reftest/ README.md, libopus/ (submodule), oracle/ (refc cgo harness, generated w_*.c wrappers)
doc/             public documentation linked from README.md (tracked; docs/ is the ignored internal tree)
scripts/         fetch-vectors.sh, release.sh, verify-version.sh, bench-encoders.sh
testdata/        README.md, vectors.sha256 (payloads are fetched, not committed)
```

## Testing approach

- **Regression tests.** New behaviour gets a test; a bug fix gets a regression test that fails before the fix. A test must be able to fail: break the line it pins and confirm.
- **Conformance.** `opus/conformance_test.go` decodes the RFC 6716 / RFC 8251 vectors and skips without them. `task vectors` (`scripts/fetch-vectors.sh`) fetches them and verifies sha256 against `testdata/vectors.sha256`; the payloads are never committed.
- **Golden packets.** `opus/golden_test.go` hashes whole encodes, and their decode with losses, of an integer-only signal. It runs on every target and is the only whole-encode check on 386 and 32-bit ARM, where the differential gate cannot run. A changed hash is changed output: do not update one to make a change pass.
- **Differential gate.** `task reftest` (`go test -tags refc ./internal/reftest/... ./oggopus/`, the second package holds the only `refc` test outside `internal/reftest`) builds the pinned libopus oracle (needs the submodule and a C compiler) and asserts bit-exactness layer by layer and for whole encoder packets. CI runs it on amd64 and arm64, plus a nightly full-length tier (`gate-long`).
- **SIMD parity.** `*_simd_test.go` compare each dispatcher with its scalar reference over exhaustive lengths and adversarial patterns. The `forcego` CI job sets `SIMD_DISABLE=all` to exercise the pure-Go fallback (`internal/celt` and `internal/opusenc`, as do the dispatchcount steps); `test-armv6` runs the suite on an emulated ARM1176, the only CI job that executes the 32-bit ARM assembly, simd's and the in-tree ARMv6 kernels; `test-x86-tiers` runs the kernel tests under qemu-x86_64 on an AVX+FMA CPU without AVX2 (`Opteron_G5`) and on the SSE2 baseline, with `-tags dispatchcount`, so a kernel gated on too low a CPU feature faults or fails its dispatch test, and `TestX86TierUnderQEMU` checks that each model reports its tier; the `dispatchcount` tag proves the dispatchers actually reach the vector kernels (a green parity suite alone cannot tell). Under that tag, unless `GOOPUS_ASSERT_SIMD_DISABLED` is set, `TestSIMDDispatchEnabled` fails a run with `SIMD_DISABLE` set, and on amd64 or arm64 a run without SSE2 or NEON or with a `GODEBUG` `cpu.<feature>=off` field.
- **Assembly checks.** `internal/celt/asm_check_test.go` checks the package's `.s` files with `simd/asmcheck`, by pure source analysis on every host. `TestAsmWordEncodings` decodes every `WORD` directive in the `_arm64.s` and `_arm.s` files and requires a comment naming the instruction it decodes to (spelled as the disassembler prints it, with free text allowed after the operands). It fails on what asmcheck cannot read there: a `WORD` operand that is not an integer literal, another directive for raw bytes such as `DWORD`, or a block comment. `TestAmd64KernelISALevel` rejects an AVX2 or AVX-512 instruction in an `_amd64.s` kernel whose name does not declare that level (`asmcheck.DeclaredX86Level`), and a V-prefixed instruction or YMM/ZMM operand in a kernel whose name does not contain `AVX` (an `...SSE2` kernel, say). `asmcheck.ScanX86Source`, which it uses, has no class for SSE3 to SSE4.2, BMI or POPCNT, so those instructions in an `...SSE2` kernel are not caught. The test checks only these instruction classes, so no other extension (LZCNT, AES-NI, PCLMULQDQ and the rest) is caught either; it counts a hand-encoded `BYTE`, `WORD`, `LONG` or `QUAD` directive as AVX2. It does not expand macros, so keep a kernel's ISA-defining instructions outside them. `TestAsmGoroutineRegister` rejects any operand use of the register holding g (`R14` on amd64, `R28` on arm64, `R10` on arm), hand-encoded ARM `WORD`s and amd64 `BYTE`s included. `TestAmd64KernelUpperState` rejects a legacy SSE instruction or a `RET` reached while the YMM/ZMM upper halves may be dirty; it expands macros and fails closed on what it does not model. The `asmcheck.GoroutineRegisterUses` and `asmcheck.ScanX86UpperState` docs give the exact rules. `TestAsmFileNames` fails on an assembly file whose name does not end in `_amd64.s`, `_arm64.s` or `_arm.s`, which the other checks would not see. A new package with assembly copies the test and trims `asmSuffixes` and the checks to the architectures it has assembly for, since `asmSources` fails on a suffix with no file; a later file for a dropped architecture then fails `TestAsmFileNames`.
- **Poison harness.** `task test:poison` (`-tags poison`) stamps reused scratch memory to catch a read-before-write. CI also runs it on the emulated ARMv6 core, which has kernels of its own for the MDCT fold and the PVQ search.
- **Fuzzing.** CI smoke-runs `FuzzParsePacket` (`internal/packet`), `FuzzDecode` and `FuzzMultistreamDecode` (`opus`), `FuzzReadPage`, `FuzzParseOpusHead`, `FuzzParseOpusTags`, `FuzzContainerReader` and `FuzzDecoderSeek` (`oggopus`) and the celt SIMD differentials `FuzzXcorrKernel`, `FuzzCombFilterConst`, `FuzzHaar1`, `FuzzBandGainRequant`, `FuzzSpreadingHist`, `FuzzCeltInnerProd` (which also covers the shifted product), `FuzzCeltInnerProdNormShift`, `FuzzNormScales` (the shifts and the folding scale of the normalised bands, the residual normalisation and the saturation after the inverse MDCT against their C loops), `FuzzTfL1Kernels` (the haar step and L1 sum of the tf analysis against their C-shaped form), `FuzzCeltMaxabs32`, `FuzzCeltMaxabs16`, `FuzzPvqArgmax` (the Go position search against its C-shaped form), `FuzzPvqSearchKernel` (the PVQ search kernels against `opPvqSearchGo`), `FuzzFFT` (the FFT stages against the frozen reference), `FuzzMDCT` (the MDCT fold and rotations against the frozen references), `FuzzTransientPasses` (the transient analysis passes against their C-shaped form), `FuzzPitchSearch` (the pitch search against its C-shaped form), `FuzzBandEnergiesKernel` (the band energies against the C loop), `FuzzCeltFir5Kernel` (the whitening filter against the C loop), `FuzzDecimate2Kernel` (the decimation of the pitch analysis against the loop for other factors) and `FuzzPreemphasisKernel` (the 48 kHz pre-emphasis against the C loop), and `FuzzComputeFrameEnergy` (`internal/opusenc`, the DTX frame energy against its scalar reference). The ARMv6 encoder kernels exist on linux/arm only, so `test-armv6` fuzzes them under qemu, without coverage guidance: `FuzzStereoIthetaKernel` and `FuzzExpRotationKernel` against their Go forms, `FuzzIcwrsKernel` against the C loop, and `FuzzPvqSearchKernel`, `FuzzBandEnergiesKernel`, `FuzzCeltFir5Kernel`, `FuzzTfL1Kernels`, `FuzzTransientPasses` and `FuzzMDCT` again for the ARMv6 PVQ search, band energy, whitening filter, tf and transient kernels and the fold. A `-fuzz` pattern that matches nothing passes without running, so run a new target in the package that defines it. Every fuzz command in CI passes `-fuzzminimizetime=1x`, because by default Go spends most of a short run minimizing inputs that reach new code; a new one needs it too. Crashers are committed under `testdata/fuzz` as regression seeds; one found in CI is not minimized.
- **Benchmarks.** `task bench`; allocation counts matter on the hot paths. The Go-versus-C comparison lives in `internal/reftest/oracle` (`-tags refc`).

## Commands

The Go minor version (currently 1.27) is set in `go.mod` and in the workflows, which install its latest patch release (`check-latest`); never pin a patch version. The golangci-lint version is pinned in `.github/workflows/ci.yml` (`GOLANGCI_LINT_VERSION`) and must match the local toolchain.

```
task build         # go build ./...
task test          # go test -v ./...
task test:short    # go test ./...
task test:race     # go test -race ./...
task test:poison   # codec tests with the scratch poison harness
task bench         # all benchmarks with allocation counts
task reftest       # libopus differential harness (tag refc; needs submodule and C toolchain)
task vectors       # fetch and verify the RFC conformance vectors
task vet           # go vet for amd64, arm64, 386 and arm
task lint          # golangci-lint run ./...
task tidy          # go mod tidy and verify
task check         # build, vet, lint, race tests
task release VERSION=x.y.z   # bump opus.Version, verify, commit and tag (pushes nothing)
```

Run `task check` before pushing, and `task reftest` and `task test:poison` for anything under `internal/`. CI additionally runs the cross-build matrix (linux, darwin, windows on amd64 and arm64), the forced-Go-fallback job, a 386 test job and an emulated ARMv6 one (the only legs with a 32-bit int, so the only ones that run the 32-bit branch of the `internal/fixedmath` multiplies), a dispatch-count step in the test job and the ARMv6 one, qemu x86 legs below AVX2 (`test-x86-tiers`), the fuzz smoke job, govulncheck and OpenSSF Scorecard.

## Conventions

- **Lint.** Config is `.golangci.yaml`. The transliteration packages (`celt`, `silk`, `rangecoding`, `fixedmath`, `silkmath`, `opuscompare`, `opusdec`, `opusenc`) have style and complexity linters relaxed on purpose, since fidelity to the C is the metric; correctness linters (staticcheck `SA*`, govet, ineffassign, nilerr) still apply. `opus/`, `oggopus/`, `pcm/` and `cmd/` are held at full strength. `internal/reftest` is held to the idiomatic standard minus a few cgo-hostile checks.
- **No `//nolint` without a linter name and a reason.** If a linter is wrong often enough to silence globally, change `.golangci.yaml` with a comment saying why.
- **Errors.** Error strings carry the package prefix (`opus:`, `oggopus:`). Wrap with `%w`; use `errors.New` for constant messages.
- **Comments.** Explain why: the C source location, the failure being avoided, the measurement behind a constant. Match the surrounding density.
- **Docs follow code.** A behaviour change updates the package doc, the README or the `doc/` page that describes it, and the sentinel's comment in the same change. A sentence that is false for some mode or rate is a defect.
- **Commits** use an imperative subject with a type prefix (`feat:`, `fix:`, `docs:`, `build:`, `ci:`, `chore:`, `refactor:`, `perf:`, `deps:`, `test:`), optionally scoped, with `!` for a breaking change. There is no CHANGELOG file; release notes are written on the GitHub release.
- **Dependencies.** Dependabot keeps Go modules and GitHub Actions current. Workflow actions are pinned to a major version tag (not a SHA).

## Review guidance

Rate findings on what a caller of the library would see.

Flag these, they are real defects here:

- Any break of the design rules above: cgo in the module, a new runtime dependency, floating point in the codec path, a SIMD kernel without a scalar reference and parity test, an Opus-specific kernel taken from or proposed for `tphakala/simd`.
- A divergence from libopus: any change to emitted packets, range state or decoded samples that the `refc` gate or the RFC vectors would not accept.
- A panic, index error or unbounded allocation reachable from packet or Ogg bytes.
- A pooled scratch buffer read before it is written, or state that survives `Reset` when it should not.
- A resource limit reported as a corruption error, or a corrupt stream reported as a limit.
- A hand-edited `opus.Version`, or a version literal duplicated elsewhere.
- A differential or conformance assertion weakened or skipped silently, a test that cannot fail on the behaviour it names, or a doc sentence that is false for some rate, mode or container.

Intentional, do not flag:

- C-shaped code in the transliteration packages: C names, long functions, `var x T; x = e`, no `range int`, original comments. The idiomatic rewrite is the defect there.
- Macro helpers written as long exact expressions, and constants without further explanation when a provenance comment points at the C line.
- The encoder emitting CELT-only packets, and the encoder taking only 8, 12, 16, 24 and 48 kHz.
- Frame durations restricted to multiples of 20 ms in `oggopus.Config`, and complexity zero meaning the default.
- Decode output fixed at 48 kHz regardless of the stream's original rate.
- No tonality analysis (`analysis.c`) in the encoder: it is compiled out by `DISABLE_FLOAT_API`.
- The `pcm` package name colliding with its siblings; callers alias the import.
- The cgo harness under `internal/reftest` and its generated `w_*.c` wrappers.

## Things that do not belong in the repo

- Design docs, specs, plans, research notes and handoff prompts. `docs/` is gitignored on purpose; public user documentation goes in `doc/`.
- Conformance vector payloads, the local audio corpus (`testdata/corpus/`), raw captures or scratch media. Only the fetch script and checksums are tracked.
- Build outputs (`*.test`, `*.out`, `*.exe`), coverage and profile files, `.serena/`, `.claude/` and `.codegraph/`.
