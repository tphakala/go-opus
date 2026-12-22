# Performance

go-opus encodes and decodes at **0.75x to 1.25x the time of the identical C**, and **allocates nothing per frame** on either path after warm-up (the decoder for CELT, SILK and hybrid streams alike). At the common 20 ms frame size it encodes mono in 78% of the C's time on amd64 and arm64, encodes stereo level with the C, and decodes within 10% of it. Against libopus as it ships, it encodes a file in 12% less time than `opusenc` on amd64.

Measured 2026-12-22 at v1.6.0.

## Go against the identical C

This comparison holds everything but the language constant. The C side is the pinned libopus v1.6.1 oracle built `FIXED_POINT + DISABLE_FLOAT_API` with `-O2` and libopus's hand-written SSE and NEON switched off, so both sides run the same fixed-point algorithm. Both benchmarks live in one file and one package (`internal/reftest/oracle/bench_test.go`), driven by one PCM generator and one config, and because the port is bit-exact, `TestBenchConfigsMatch` asserts that both sides produce byte-identical packets before either is timed.

Config: 48 kHz, 64 kbps per channel, complexity 10, median of 10 runs, one core pinned. Times are per frame.

**amd64**: Intel Core i7-1260P (P-core), Linux, Go 1.27, gcc 15.2

| Frame | Encode Go | Encode C | **Go/C** | Decode Go | Decode C | **Go/C** |
| ----- | --------: | -------: | -------: | --------: | -------: | -------: |
| mono 10 ms | 27.2 us | 34.5 us | **0.79x** | 12.7 us | 12.0 us | **1.06x** |
| mono 20 ms | 47.2 us | 60.4 us | **0.78x** | 25.9 us | 24.7 us | **1.05x** |
| stereo 10 ms | 85.6 us | 83.8 us | **1.02x** | 25.3 us | 23.8 us | **1.06x** |
| stereo 20 ms | 162.3 us | 162.3 us | **1.00x** | 47.1 us | 48.6 us | **0.97x** |

**arm64**: Raspberry Pi 5 (Cortex-A76), Debian 13, Go 1.27, gcc 14.2

| Frame | Encode Go | Encode C | **Go/C** | Decode Go | Decode C | **Go/C** |
| ----- | --------: | -------: | -------: | --------: | -------: | -------: |
| mono 10 ms | 69.3 us | 84.2 us | **0.82x** | 29.8 us | 27.7 us | **1.08x** |
| mono 20 ms | 120.6 us | 154.3 us | **0.78x** | 57.3 us | 55.8 us | **1.03x** |
| stereo 10 ms | 195.1 us | 195.4 us | **1.00x** | 56.5 us | 53.3 us | **1.06x** |
| stereo 20 ms | 374.8 us | 381.6 us | **0.98x** | 108.2 us | 98.7 us | **1.10x** |

Short frames cost relatively more: at 2.5 ms the ratio is 1.02x to 1.12x for encode and 1.15x to 1.25x for decode. On amd64, stereo 20 ms frames encode at about 123x realtime and decode at about 425x, so an hour of stereo audio encodes in about 29 seconds on one core.

Reproduce (needs the libopus submodule and a C compiler; the published module itself has no cgo):

```bash
go test -tags refc ./internal/reftest/oracle/ -run '^$' -bench 'Encode|Decode' -benchmem -count 10
```

## Encoding on a Raspberry Pi

Time to encode 20 ms of 48 kHz mono at 64 kbps, and the share of one core that a live stream takes. Measured with one `Encode` call per 60 ms of an outdoor recording, mean of three link layouts.

| Board | Build | Complexity 10 | Complexity 4 |
| ----- | ----- | ------------: | -----------: |
| Pi Zero W (ARM1176) | 32-bit | 1.78 ms, 8.9% | 1.28 ms, 6.4% |
| Pi 3 B+ (Cortex-A53) | 32-bit | 0.87 ms, 4.4% | 0.58 ms, 2.9% |
| Pi 3 B+ (Cortex-A53) | arm64 | 0.84 ms, 4.2% | 0.59 ms, 3.0% |
| Pi 4 (Cortex-A72) | 32-bit | 0.27 ms, 1.3% | 0.19 ms, 1.0% |
| Pi 4 (Cortex-A72) | arm64 | 0.22 ms, 1.1% | 0.17 ms, 0.8% |
| Pi 5 (Cortex-A76) | arm64 | 0.11 ms, 0.5% | 0.08 ms, 0.4% |

The 32-bit figures are for GOARM 6. GOARM 7 builds use the same ARMv6 kernels, and GOARM 5 builds have none.

## Against libopus as it ships

This comparison answers what happens if `opusenc` is swapped for go-opus. It encodes a 5-minute 48 kHz stereo WAV to Ogg Opus at 96 kbps, complexity 10, single-threaded, on one core of an Intel Core i5-7260U (median of 5 runs):

| Encoder | Wall | Peak RSS | Throughput | Achieved |
| ------- | ---: | -------: | ---------: | -------: |
| go-opus (`cmd/wav2opus`) | 2.06 s | 6.4 MB | 28.0 MB/s | 95.6 kbps |
| opusenc (opus-tools 0.2, libopus 1.6.1) | 2.35 s | 4.4 MB | 24.5 MB/s | 93.0 kbps |
| ffmpeg 8.0.1 (libopus 1.6.1) | 2.84 s | 56.0 MB | 20.3 MB/s | 93.0 kbps |

The comparison is mode-matched: every packet from all three encoders was parsed back, and all 15,001 carry TOC config 31 (CELT-only, 20 ms, fullband). The shipped libopus is a float build with hand-written SIMD, and at complexity 7 and above it also runs a tonality analysis pass (`analysis.c`) that the `DISABLE_FLOAT_API` port compiles out, so it does per-frame work go-opus does not.

Reproduce with `scripts/bench-encoders.sh`, which generates a deterministic input and skips any comparator that is not installed.

## Where the time went, and what closed the gap

The first measurement put go-opus at 2x to 3x the C. Switching libopus's hand-written SIMD off does not produce scalar C: the compiler auto-vectorizes the fixed-point kernels on its own, while Go's compiler emits no vector instructions. Profiling attributed the original gap to missing vectorization (72%), allocation (15%), bounds checks (11%) and GC (2%). The changes that closed it:

- **A transliteration bug.** `celt_pitch_xcorr` had been ported from the disabled `#if 0` branch of the C instead of the live, register-blocked one. Fixing it was worth 2.3x on the kernel.
- **SIMD kernels** for the hot inner products, cross-correlation, scales, shifts, comb filter and peak scans (through [tphakala/simd](https://github.com/tphakala/simd)), in-tree AVX2, NEON and ARMv6 assembly for the FFT stages and the MDCT rotations, SSE2 and NEON for the spreading histogram, and ARMv6 for the PVQ search and the other loops that dominate an encode on 32-bit ARM. See [design](design.md#simd-kernels).
- **Zero allocations per frame.** Per-frame scratch is pooled and presized, and SILK's small fixed-bound buffers live on the stack. A build-tagged allocator that poisons reused buffers checks on every CI run that each buffer is written before it is read.
- **Bounds-check elimination and tighter scalar loops** in the hottest code: the PVQ search (whose position loop now compiles to conditional moves), `exp_rotation`, the norm inner product, `haar1`, the transient, tone and pitch analysis, and several smaller loops on the encode path.

What remains is mostly short frames and, on arm64, decoding. Open performance work is tracked in the issue tracker under the `performance` label.
