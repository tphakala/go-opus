# go-opus

[![CI](https://github.com/tphakala/go-opus/actions/workflows/ci.yml/badge.svg)](https://github.com/tphakala/go-opus/actions/workflows/ci.yml)
[![Go Reference](https://pkg.go.dev/badge/github.com/tphakala/go-opus.svg)](https://pkg.go.dev/github.com/tphakala/go-opus)
[![codecov](https://codecov.io/gh/tphakala/go-opus/branch/main/graph/badge.svg)](https://codecov.io/gh/tphakala/go-opus)
[![Go Version](https://img.shields.io/github/go-mod/go-version/tphakala/go-opus)](go.mod)
[![Latest tag](https://img.shields.io/github/v/tag/tphakala/go-opus?sort=semver&label=release)](https://github.com/tphakala/go-opus/tags)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/tphakala/go-opus/badge)](https://scorecard.dev/viewer/?uri=github.com/tphakala/go-opus)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)
[![Sponsor](https://img.shields.io/github/sponsors/tphakala?logo=githubsponsors&color=ea4aaa&label=Sponsor)](https://github.com/sponsors/tphakala)

A pure-Go [Opus](https://opus-codec.org/) codec (RFC 6716) with Ogg Opus container support (RFC 7845). Using Opus from Go has meant cgo bindings to libopus, which complicate cross-compilation, static builds and small container images. go-opus is a transliteration of libopus v1.6.1 instead: no cgo, builds anywhere Go builds, and produces output byte-identical to the C reference.

## Why go-opus

- **Bit-exact with libopus.** Every codec layer and every encoded packet is checked against the pinned C reference, and the decoder passes all 12 RFC 6716 / RFC 8251 conformance vectors.
- **Complete decoder.** CELT, SILK and hybrid modes, packet loss concealment, FEC and multistream: it decodes any Opus stream.
- **CELT encoder.** 8 to 48 kHz, mono or stereo, CBR or VBR. It always emits CELT-only packets, which suit music and general audio; SILK and hybrid encoding are not planned.
- **Fast and allocation-free.** Hand-written AVX2, NEON and ARMv6 kernels for the hot paths, and no per-frame allocations on encode or decode after warm-up. See [performance](doc/performance.md).
- **Safe on untrusted input.** The packet parser, the Ogg reader and the decoder return errors instead of panicking, and allocations driven by stream contents are bounded. All are fuzzed in CI.
- **Part of a family.** go-opus sits beside [go-wav](https://github.com/tphakala/go-wav), [go-flac](https://github.com/tphakala/go-flac), [go-aac](https://github.com/tphakala/go-aac), [go-m4a](https://github.com/tphakala/go-m4a) and [go-mp3](https://github.com/tphakala/go-mp3), and its `pcm` package has the same shape as the `pcm` packages of go-flac, go-aac and go-mp3, so one codec interface can wrap them all.

## Install

```
go get github.com/tphakala/go-opus
```

The one runtime dependency is [github.com/tphakala/simd](https://github.com/tphakala/simd), which is also cgo-free.

## Example

Encode interleaved 16-bit PCM to an Ogg Opus file and decode it back:

```go
import "github.com/tphakala/go-opus/pcm"

// samples holds interleaved little-endian int16 PCM, 48 kHz stereo.
var buf bytes.Buffer
cfg := pcm.Config{SampleRate: 48000, Channels: 2, Bitrate: 128000}
if err := pcm.EncodeInterleaved(&buf, cfg, samples); err != nil {
	return err
}

decoded, info, err := pcm.DecodeInterleaved(&buf)
if err != nil {
	return err
}
// decoded is interleaved int16 PCM at info.OutputSampleRate, which is always 48000.
```

For streaming, seeking and tags use `pcm.NewEncoder` and `pcm.NewDecoder`; for raw Opus packets use the `opus` package.

## Documentation

- [Packages and API overview](doc/packages.md): `opus`, `oggopus` and `pcm`, seeking, tags and limits
- [Performance](doc/performance.md): benchmarks against libopus and where the time goes
- [Design](doc/design.md): how the port is kept bit-exact, and why fixed-point
- [Audio quality](doc/quality.md): objective scores against libopus
- [API reference](https://pkg.go.dev/github.com/tphakala/go-opus) on pkg.go.dev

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
