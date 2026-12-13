# go-opus

[![CI](https://github.com/tphakala/go-opus/actions/workflows/ci.yml/badge.svg)](https://github.com/tphakala/go-opus/actions/workflows/ci.yml)
[![Go Reference](https://pkg.go.dev/badge/github.com/tphakala/go-opus.svg)](https://pkg.go.dev/github.com/tphakala/go-opus)
[![codecov](https://codecov.io/gh/tphakala/go-opus/branch/main/graph/badge.svg)](https://codecov.io/gh/tphakala/go-opus)
[![Go Version](https://img.shields.io/github/go-mod/go-version/tphakala/go-opus)](go.mod)
[![Latest tag](https://img.shields.io/github/v/tag/tphakala/go-opus?sort=semver&label=release)](https://github.com/tphakala/go-opus/tags)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/tphakala/go-opus/badge)](https://scorecard.dev/viewer/?uri=github.com/tphakala/go-opus)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)
[![Sponsor](https://img.shields.io/github/sponsors/tphakala?logo=githubsponsors&color=ea4aaa&label=Sponsor)](https://github.com/sponsors/tphakala)

A native Go implementation of the [Opus](https://opus-codec.org/) audio codec
(RFC 6716), built as a pure-Go port of [libopus](https://gitlab.xiph.org/xiph/opus).
No cgo. The one direct runtime dependency is github.com/tphakala/simd (pure Go plus its own assembly, also cgo-free), which backs the hot pitch, haar1, band-gain and comb-filter kernels; it pulls golang.org/x/sys (indirect, also cgo-free) for CPU-feature detection.

It is the Opus member of a family of pure-Go audio libraries that also covers
[WAV](https://github.com/tphakala/go-wav),
[FLAC](https://github.com/tphakala/go-flac),
[AAC](https://github.com/tphakala/go-aac),
[M4A](https://github.com/tphakala/go-m4a) and
[MP3](https://github.com/tphakala/go-mp3), and it presents the same API shape as
its siblings, so a program that already speaks one of them speaks this one too.

## Install

```
go get github.com/tphakala/go-opus
```

## Status

Every codec layer is validated bit-for-bit against the C reference before it
lands (see Approach), so the pieces marked done are done in the strong sense:
byte-identical to libopus.

- **Decoder: complete.** The full Opus decoder passes RFC 6716 conformance,
  decoding all 12 official test vectors with the per-packet range state matching
  libopus exactly. This covers CELT, SILK, and hybrid modes, mode switching and
  redundancy (including the SILK/CELT crossovers), packet-loss concealment, and
  inband FEC/LBRR.
- **Encoder: complete, CELT-only by design.** The fixed-point encoder produces
  whole Opus packets that are byte-identical to the C reference. Its gate ran 10.3
  million frame pairs, every frame of a 52-clip corpus across 16 to 128 kbps,
  CBR/VBR and constrained VBR, complexity 0 to 10, and 2.5/5/10/20 ms frames: 417
  MB of packet bytes, all byte-identical, with the range state matching on every
  frame. Encoded packets also decode identically through the Go and the C decoder.
  Sample rates 8, 12, 16, 24 and 48 kHz are all bit-exact, mono and stereo.

  CELT is the only encoder mode go-opus currently plans to support. SILK-only and
  hybrid encoding are not on the roadmap for now, so the encoder always emits
  CELT-only packets: valid, spec-compliant Opus that any Opus decoder plays back,
  well suited to music and general fullband audio, and the natural fit for a
  fixed-point, bit-exact port. It is not the mode libopus would pick for
  low-bitrate speech (it would choose SILK or hybrid there). The decoder is not
  limited this way: it handles all three modes, so go-opus decodes any Opus stream
  regardless of how it was encoded.

## Audio quality

go-opus tracks the reference libopus encoder closely. On real recordings the two
are within measurement noise and both effectively transparent at 128 kbps;
libopus keeps a small edge in raw SNR and in VBR file size.

Quality is measured objectively, not by ear: real 48 kHz recordings are encoded,
decoded, and scored against the original.

- ViSQOL (MOS, 1-5, higher is better): predicted listening-test score; 4.5+ is
  effectively transparent.
- PEAQ (ITU-R BS.1387 ODG, 0 to -4, closer to 0 is better): audibility of
  impairment; 0 imperceptible, -1 audible but not annoying, -2 slightly
  annoying.
- SNR and spectral distance (dB): raw fidelity. A high SNR alone does not
  guarantee good perceived quality.

Snapshot (2026-09-05), 128 kbps, decoded output scored against the source:

| Clip              | go-opus ViSQOL / PEAQ | libopus ViSQOL / PEAQ |
|-------------------|-----------------------|-----------------------|
| nature soundscape | 4.62 / -0.01          | 4.63 / -0.01          |
| pygmy owl         | 4.50 / -0.03          | 4.46 / -0.04          |

Both encoders are transparent here and the differences sit below the audible
threshold. This is a small directional sample, not a full benchmark; results
vary with material and bitrate. A corpus-based regression gate is planned (#87).

## Approach

go-opus is a faithful transliteration of libopus **v1.6.1**, kept honest by
differential testing. A cgo test harness (build tag `refc`) compiles a
fixed-point build of the C reference (`FIXED_POINT + DISABLE_FLOAT_API`), and
every ported layer, range coder, fixed-point math, MDCT, PVQ, bit allocation,
NLSF, the synthesis filters, is asserted **bit-exact** against it, usually over
exhaustive or multi-second randomized sequences. The published module itself is
pure Go with zero cgo.

The internal codec packages (`internal/celt`, `internal/silk`, the range coder,
and the fixed-point math) carry per-file provenance references to the libopus
v1.6.1 source (e.g. `// celt/rate.c:249`) and are held **bit-exact** against it
by the `refc` differential gate, which is the sole correctness contract. They
are written in idiomatic Go where that does not obscure the mapping back to the
C; the public API is idiomatic Go throughout.

## Why fixed-point

go-opus tracks the fixed-point build of libopus (`FIXED_POINT +
DISABLE_FLOAT_API`), not the float build, for one overriding reason: integer
arithmetic is exactly reproducible across every CPU and compiler, whereas float
output drifts bit-for-bit (FMA contraction, SIMD reassociation, rounding modes).
That determinism is what makes bit-exact differential testing against the C
reference possible at all, and it means go-opus produces byte-identical,
reproducible output on every platform, which is what archival and analysis
pipelines need. Quality is that of the fixed-point reference (both libopus builds
are RFC-conformant and perceptually equivalent); go-opus reproduces it exactly.
Fixed-point is also SIMD-friendly: the integer multiply-accumulate kernels map
straight onto SSE and NEON, and because integer SIMD is exact, accelerated
kernels stay bit-exact against the same test suites. The hot pitch, haar1,
band-gain and comb-filter kernels are backed by the cgo-free
github.com/tphakala/simd library (assembly plus a pure-Go fallback), and the
Opus-specific ones (the FFT stages, the MDCT rotations, the spreading histogram,
and the PVQ search on 32-bit ARM) are hand-written assembly in this module; all are verified
against the scalar reference on every build.

## Performance

go-opus encodes at **1.5x to 2.0x the time of the equivalent C**, decodes at
**1.3x to 1.5x**, and **allocates nothing per frame on either path** (the
decoder for CELT, SILK and hybrid streams alike). That is the honest headline.
There is more on the table.

The C it is measured against is the pinned v1.6.1 oracle built `FIXED_POINT +
DISABLE_FLOAT_API`, with libopus's hand-written NEON and SSE kernels switched
off. Both benchmarks live in one file and one package, driven from one PCM
generator and one config, so they cannot drift apart; and because the port is
bit-exact, the harness *asserts* that the two sides encode to byte-identical
packets before it times either of them. If they were doing different work, the
bytes would say so.

darwin/arm64 (Apple M4 Pro), Go 1.27, 48 kHz, 64 kbps per channel, median of 10.
"Before" is the pre-optimization baseline from its own run; "Go now" and "C" are
a fresh capture, so each "Go/C now" is a within-run Go/C pair.

**Encode**

| Frame | Go before | Go now | C | Go/C before | **Go/C now** | Allocs |
| ----- | --------: | -----: | ------: | ---------: | -----------: | -----: |
| mono 10 ms | 45.9 us | **31.2 us** | 15.9 us | 2.99x | **1.96x** | 94 → **0** |
| mono 20 ms | 89.0 us | **57.9 us** | 30.0 us | 2.90x | **1.93x** | 151 → **0** |
| stereo 10 ms | 108.5 us | **83.5 us** | 55.1 us | 2.02x | **1.52x** | 256 → **0** |
| stereo 20 ms | 212.5 us | **169.7 us** | 113.3 us | 2.04x | **1.50x** | 501 → **0** |

**Decode**

Pooling the decoder's per-frame scratch took decode from its old 1.5x-1.8x to:

| Frame | Go | C | **Go/C** | Allocs |
| ----- | --: | ------: | -------: | -----: |
| mono 10 ms | 10.6 us | 7.6 us | **1.39x** | 32 → **0** |
| mono 20 ms | 22.0 us | 16.9 us | **1.30x** | 46 → **0** |
| stereo 10 ms | 21.6 us | 14.7 us | **1.47x** | 43 → **0** |
| stereo 20 ms | 43.6 us | 31.3 us | **1.39x** | 70 → **0** |

The encoder runs at roughly **118x realtime** for stereo 20 ms frames and the
decoder at **460x**, so an hour of audio encodes in about half a minute.

### Where the gap comes from, and what closed it

Switching libopus's hand-written SIMD off does **not** produce scalar C, which
is the trap this benchmark first fell into. `clang -O2` auto-vectorizes the
fixed-point kernels by itself: disassembling the oracle with its exact build
flags finds NEON integer multiply-accumulate (`smlal.4s`, `addv.4s`) in 15 of
the 19 hot kernels. Go's compiler emits none, anywhere. So this was never a
language-overhead measurement; it is **scalar Go against auto-vectorized C**.

The original gap, attributed by measurement rather than assumption: **72%**
missing vectorization, 15% allocation, 11% bounds checks, 2% GC. The control
that settles it is `quant_partition`: the one hot kernel clang did *not*
vectorize, and the one kernel where **Go is faster than C**. Go's code
generation is not the problem. Its lack of vectorization is.

Four things closed most of it:

- **A transliteration bug.** `celt_pitch_xcorr` had been ported from the `#if 0`
  branch of the C (the one libopus explicitly disables) instead of the live,
  register-blocked one. Fixing that was worth 2.3x on the kernel, in pure Go.
- **Hand-written NEON and SSE2** for `celt_inner_prod` and `xcorr_kernel`, which
  the profile named as the two worst. 6x and 7.4x on those kernels. Integer SIMD
  can be bit-exact (wrapping two's-complement addition is associative, so lane
  grouping cannot change the result), which is a property float SIMD does not
  have, and a large part of why this codec is fixed-point.
- **Pooling the per-frame scratch on both paths**, taking 501 allocations per
  stereo encode frame and 70 per decode frame to zero. Worth less time than it
  looks on encode (allocation was 15% of the gap, and GC ~0%) but 5-10% on
  decode, and 145 KB of garbage per encode frame is real pressure on a *host*
  application's collector, which a benchmark loop cannot see. The contract that
  makes pooling bit-exact (every buffer written before it is read) is enforced
  on every CI run by a build-tagged allocator that poisons reused buffers.
  SILK and hybrid decoding needed no pool: their per-frame buffers have small
  compile-time bounds, so they are fixed-size stack arrays, which took the 11
  to 17 allocations per packet of the SILK and hybrid RFC vectors to zero.
- **Bounds-check elimination in the four hottest scalar kernels** (the PVQ
  search, `exp_rotation`, the norm inner product, `haar1`): overlapping window
  slices let the compiler prove the hot loops in range, removing 2-4 checks per
  element. Worth 4-5% on stereo encode. Whole-program bounds checks are bounded
  at 11% of the gap, so the remaining long tail is tracked but not urgent.

What remains is the rest of that 72%: the fused, Opus-specific kernels the
profile ranks next, and several have since landed. The FFT radix
stages and the four MDCT rotations around them run hand-written AVX2, NEON and
ARMv6 kernels in `internal/celt`, except that on AVX2 and NEON the two strided
rotations of transient short blocks stay in Go; the strided twiddle gather of the
stages is precomputed at plan time rather than looked up through a process-global
map; the spreading-decision histogram has a hand-written NEON
and SSE2 kernel; `haar1` runs its in-place Q31 scale through the `simd` `i32`
`ScaleQ31` kernel; the band-gain requant on both paths
(`normaliseBands` and `denormaliseBands`) goes through the `i32` `GainQ31`
kernel; and the post-filter comb (`combFilterConst`) runs through the `i32`
`FIRSymValidQ15` kernel above a tuned block-size threshold, with the scalar
reference below it, folding each mirror tap pair before its single truncation
exactly as the C does. The position loop of the PVQ search is a function of its
own, which lets the compiler use conditional moves on amd64 and arm64, and has an
ARMv6 kernel for 32-bit ARM Linux (`GOARM=6` and up). So the ones still on the
list are a kernel for that loop on 64-bit CPUs and `exp_rotation`.

Reproduce with:

```bash
go test -tags refc ./internal/reftest/oracle/ -run '^$' -bench 'Encode|Decode' -benchmem
```

(That needs the pinned libopus submodule and a C toolchain; the published module
itself has no cgo.)

### Against libopus as it ships

The comparison above is deliberately artificial: it holds the build constant to
isolate the language. This one is the opposite, and answers the question a user
actually has, which is what happens if they swap `opusenc` for go-opus. Encoding
a 5-minute 48 kHz stereo WAV to Ogg Opus at 96 kbps, single-threaded:

| Encoder | Wall | Peak RSS | Throughput | Achieved |
| ------- | ---: | -------: | ---------: | -------: |
| go-opus (`cmd/wav2opus`) | 1.85 s | 9.1 MB | 31.1 MB/s | 95.6 kbps |
| opusenc (opus-tools 0.2, libopus 1.6.1) | 1.29 s | 3.0 MB | 44.7 MB/s | 93.0 kbps |
| ffmpeg 8.1.2 (libopus) | 1.45 s | 18.0 MB | 39.7 MB/s | 93.0 kbps |

**go-opus is about 1.4x slower than opusenc** (it was 1.9x before the encoder
optimizations), and the comparison is genuinely mode-matched: every packet from
all three encoders was parsed back and all 15,001 of them carry TOC config 31
(CELT-only, 20 ms, fullband), so this is CELT against CELT rather than CELT
against whatever libopus felt like choosing.

Two things make this number *kinder* to go-opus than it looks, and both are
worth stating plainly:

- **libopus is doing work go-opus simply does not do.** The shipped libopus is a
  float build, and at complexity >= 7 it runs a tonality analysis pass
  (`analysis.c`) that our `DISABLE_FLOAT_API` port compiles out entirely. So the
  C is paying for a stage we skip. That, not superior Go codegen, is why 1.9x
  here looks better than the 2.25x measured against the identical fixed-point C
  above. **The 2.25x is the honest codec-core ratio; the 1.9x is the honest
  end-to-end one.** Neither supersedes the other.
- ffmpeg spends more CPU than wall time even at `-threads 1` (its demux/mux
  helpers), so it gets parallelism go-opus does not. `opusenc`, whose CPU time
  matches its wall time, is the fair reference.

Reproduce with `scripts/bench-encoders.sh`, which generates a deterministic
input, prints both caveats, and skips any comparator that is not installed.

## Packages

- `opus`: the raw packet codec, an `Encoder` and a `Decoder` operating on Opus
  packets and interleaved 16-bit PCM.
- `oggopus`: the RFC 7845 Ogg Opus container, an io-based streaming reader and
  writer whose page granules are written inline, so the output duration is
  correct even on a non-seekable sink. The writer's pre-skip and end trim are
  checked by decoding an impulse back to the exact sample it went in at, and the
  output is validated against ffmpeg rather than only against our own reader.
  For a well-formed stream the decoder reports its exact length and seeks to a
  sample index when the source is an `io.ReadSeeker`, including for streams that
  start at a nonzero granule position (RFC 7845 section 4.5); the `Length` and
  seek docs describe what malformed streams do. `SeekToSample` is fast and sample-aligned, but
  its output can differ slightly from sequential decoding; `SeekToSampleExact`
  gives output bit-identical to sequential decoding, at a cost linear in the
  distance it decodes. `Vendor` and `Tags` return the stream's OpusTags vendor
  string and comments, in stream order (of an OpusTags over 61,440 bytes, only
  those wholly within its first 61,440 bytes). The decoder bounds the memory a packet spanning pages can
  take: an audio packet over the limit fails with `ErrPacketTooLarge`, and an
  oversized OpusHead or OpusTags is cut rather than rejected, unless it spans
  more than 32 MiB. The decoder reads channel mapping families 0, 1, 2 and 255
  (family 2 returns the raw ambisonic channels and must declare a channel count
  RFC 8486 allows); family 3 and the reserved families fail with a wrapped
  `opus.ErrUnsupported`.
- `pcm`: a thin facade over `oggopus` that presents the codec under the uniform
  `<module>/pcm` import path, matching
  [go-flac](https://github.com/tphakala/go-flac)'s,
  [go-aac](https://github.com/tphakala/go-aac)'s and
  [go-mp3](https://github.com/tphakala/go-mp3)'s `pcm` packages so a consumer
  can wrap all four behind one codec interface. What a `Config` accepts stays
  specific to each codec (the sample rates differ, for one). Its types are
  aliases of the `oggopus` types, so the two packages interoperate without
  conversion.

The public API follows the conventions of its sibling project
[go-flac](https://github.com/tphakala/go-flac).

## Sponsor

go-opus is maintained in my own time. If it is useful to you or your project,
you can support continued maintenance through GitHub Sponsors; sponsorship is
entirely optional and never gates any feature.

[![Sponsor on GitHub](https://img.shields.io/github/sponsors/tphakala?logo=githubsponsors&color=ea4aaa&label=Sponsor%20%40tphakala)](https://github.com/sponsors/tphakala)

## License

BSD 3-clause. go-opus is a derivative work of libopus and is distributed under
the same license, carrying the upstream Opus copyright and the Opus
royalty-free patent grants. See [LICENSE](LICENSE) and
[THIRD_PARTY.md](THIRD_PARTY.md).
