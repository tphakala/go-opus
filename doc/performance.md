# Performance

go-opus encodes and decodes at **0.9x to 1.6x the time of the identical C**, and **allocates nothing per frame** on either path after warm-up (the decoder for CELT, SILK and hybrid streams alike). At the common 20 ms frame size it is within 7% of the C for mono encode and all decode on amd64, and on arm64 it encodes mono faster than the C at 10 ms frames and longer. Against libopus as it ships, encoding a file with `opusenc`, it is within about 7% on amd64.

Measured 2026-12-13 at v1.5.0.

## Go against the identical C

This comparison holds everything but the language constant. The C side is the pinned libopus v1.6.1 oracle built `FIXED_POINT + DISABLE_FLOAT_API` with `-O2` and libopus's hand-written SSE and NEON switched off, so both sides run the same fixed-point algorithm. Both benchmarks live in one file and one package (`internal/reftest/oracle/bench_test.go`), driven by one PCM generator and one config, and because the port is bit-exact, `TestBenchConfigsMatch` asserts that both sides produce byte-identical packets before either is timed.

Config: 48 kHz, 64 kbps per channel, complexity 10, median of 10 runs, one core pinned. Times are per frame.

**amd64**: Intel Core i7-1260P (P-core), Linux, Go 1.27, gcc 15.2

| Frame | Encode Go | Encode C | **Go/C** | Decode Go | Decode C | **Go/C** |
| ----- | --------: | -------: | -------: | --------: | -------: | -------: |
| mono 10 ms | 33.0 us | 33.2 us | **0.99x** | 13.0 us | 12.1 us | **1.08x** |
| mono 20 ms | 58.4 us | 60.4 us | **0.97x** | 25.1 us | 24.7 us | **1.02x** |
| stereo 10 ms | 103.9 us | 83.5 us | **1.24x** | 25.3 us | 23.9 us | **1.06x** |
| stereo 20 ms | 186.5 us | 159.8 us | **1.17x** | 47.7 us | 46.7 us | **1.02x** |

**arm64**: Raspberry Pi 5 (Cortex-A76), Debian 13, Go 1.27, gcc 14.2

| Frame | Encode Go | Encode C | **Go/C** | Decode Go | Decode C | **Go/C** |
| ----- | --------: | -------: | -------: | --------: | -------: | -------: |
| mono 10 ms | 80.8 us | 83.8 us | **0.96x** | 30.3 us | 27.6 us | **1.10x** |
| mono 20 ms | 142.5 us | 153.8 us | **0.93x** | 58.5 us | 55.7 us | **1.05x** |
| stereo 10 ms | 209.1 us | 196.1 us | **1.07x** | 57.7 us | 53.3 us | **1.08x** |
| stereo 20 ms | 401.5 us | 382.0 us | **1.05x** | 110.6 us | 98.3 us | **1.13x** |

Short frames cost relatively more: at 2.5 ms the ratio is 1.15x to 1.25x for mono and decode, and stereo encode on amd64 reaches 1.59x. On amd64, stereo 20 ms frames encode at about 107x realtime and decode at about 420x, so an hour of stereo audio encodes in about 34 seconds on one core.

Reproduce (needs the libopus submodule and a C compiler; the published module itself has no cgo):

```bash
go test -tags refc ./internal/reftest/oracle/ -run '^$' -bench 'Encode|Decode' -benchmem -count 10
```

## Against libopus as it ships

This comparison answers what happens if `opusenc` is swapped for go-opus. It encodes a 5-minute 48 kHz stereo WAV to Ogg Opus at 96 kbps, complexity 10, single-threaded, on the same i7-1260P core (median of 3 runs):

| Encoder | Wall | Peak RSS | Throughput | Achieved |
| ------- | ---: | -------: | ---------: | -------: |
| go-opus (`cmd/wav2opus`) | 1.62 s | 6.3 MB | 35.6 MB/s | 95.6 kbps |
| opusenc (opus-tools 0.2, libopus 1.6.1) | 1.52 s | 4.3 MB | 37.9 MB/s | 93.0 kbps |
| ffmpeg 8.0.1 (libopus 1.6.1) | 1.67 s | 53.6 MB | 34.5 MB/s | 93.0 kbps |

The comparison is mode-matched: every packet from all three encoders was parsed back, and all 15,001 carry TOC config 31 (CELT-only, 20 ms, fullband). The shipped libopus is a float build with hand-written SIMD, and at complexity 7 and above it also runs a tonality analysis pass (`analysis.c`) that the `DISABLE_FLOAT_API` port compiles out, so it does per-frame work go-opus does not.

Reproduce with `scripts/bench-encoders.sh`, which generates a deterministic input and skips any comparator that is not installed.

## Where the time went, and what closed the gap

The first measurement put go-opus at 2x to 3x the C. Switching libopus's hand-written SIMD off does not produce scalar C: the compiler auto-vectorizes the fixed-point kernels on its own, while Go's compiler emits no vector instructions. Profiling attributed the original gap to missing vectorization (72%), allocation (15%), bounds checks (11%) and GC (2%). The changes that closed it:

- **A transliteration bug.** `celt_pitch_xcorr` had been ported from the disabled `#if 0` branch of the C instead of the live, register-blocked one. Fixing it was worth 2.3x on the kernel.
- **SIMD kernels** for the hot inner products, cross-correlation, scales, shifts, comb filter and peak scans (through [tphakala/simd](https://github.com/tphakala/simd)), and in-tree AVX2, NEON and ARMv6 assembly for the FFT stages, the MDCT rotations and the spreading histogram. See [design](design.md#simd-kernels).
- **Zero allocations per frame.** Per-frame scratch is pooled and presized, and SILK's small fixed-bound buffers live on the stack. A build-tagged allocator that poisons reused buffers checks on every CI run that each buffer is written before it is read.
- **Bounds-check elimination and tighter scalar loops** in the hottest code: the PVQ search (whose position loop now compiles to conditional moves), `exp_rotation`, the norm inner product, `haar1`, and several smaller loops on the encode path.

What remains is mostly stereo encode and short frames. Open performance work is tracked in the issue tracker under the `performance` label.
