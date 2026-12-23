# Packages

go-opus has three public packages. The full API reference is on [pkg.go.dev](https://pkg.go.dev/github.com/tphakala/go-opus).

## opus

The raw packet codec, operating on Opus packets and interleaved 16-bit PCM.

- `Decoder` and `MultistreamDecoder` decode any Opus packet (CELT, SILK or hybrid) at 8, 12, 16, 24 or 48 kHz, with packet loss concealment (`Decode` with a nil packet) and inband FEC (`DecodeFEC`). `SetGain` sets an output gain in units of 1/256 dB, as `OPUS_SET_GAIN` does in libopus. The multistream decoder takes an explicit stream count, coupled count and channel mapping table.
- `Encoder` and `MultistreamEncoder` encode CELT-only packets from 8, 12, 16, 24 or 48 kHz input, mono or stereo per stream, with CBR, VBR or constrained VBR, DTX, and every Opus frame duration from 2.5 to 120 ms. `SetComplexity` changes the complexity between frames.
- `ParseTOC`, `PacketFrames` and `PacketDuration` inspect a packet without decoding it.
- Errors wrap the sentinels `ErrBadArg`, `ErrBufferTooSmall`, `ErrInvalidPacket`, `ErrInternal` and `ErrUnsupported`, for use with `errors.Is`.

Encoders and decoders are poolable through `Reset`, and steady-state encode and decode allocate nothing per frame. A codec value is not safe for concurrent use.

## oggopus

The RFC 7845 Ogg Opus container: an io-based streaming `Encoder` and `Decoder`, plus the one-shot `EncodeInterleaved`, `EncodeInterleavedContext`, `DecodeInterleaved` and `DecodeInterleavedLimit`.

**Encoding.** Page granule positions are written inline, so the output duration is correct even on a non-seekable sink. `Config` takes the sample rate, channel count, bitrate, CBR or VBR, complexity, DTX, a frame duration of 20 to 120 ms, and the OpusTags vendor and comments.

**Decoding.** Output is always 48 kHz interleaved int16: label decoded PCM with `Info().OutputSampleRate`, not the informational `InputSampleRate`. The OpusHead output gain is already applied; R128 gain tags are left to the caller. `Vendor` and `Tags` return the stream's OpusTags vendor string and comments in stream order. The decoder reads channel mapping families 0, 1, 2 and 255 (family 2 returns the raw ambisonic channels and must declare a channel count RFC 8486 allows); family 3 and the reserved families fail with a wrapped `opus.ErrUnsupported`.

**Seeking.** When the source is an `io.ReadSeeker`, `Length` reports the exact length of a well-formed stream and the decoder seeks to a sample index, including in streams that start at a nonzero granule position (RFC 7845 section 4.5). `SeekToSample` is fast and sample-aligned, but its output can differ slightly from sequential decoding; `SeekToSampleExact` gives output bit-identical to sequential decoding, at a cost linear in the distance it decodes. The `Length` and seek docs describe what malformed streams do.

**Limits.** An audio packet spanning pages over 122,880 bytes per Opus stream fails with `ErrPacketTooLarge`, and so do more than 64 MiB of consecutive pages that complete no audio packet. An oversized OpusHead or OpusTags is cut at 61,440 bytes rather than rejected (the comments wholly inside the kept bytes are still returned), unless one header packet spans more than 32 MiB, pages without segments included. The one-shot `DecodeInterleaved` stops at 1 GiB of output with `ErrDecodeLimit`, since a small DTX stream can decode to far more than its size; `DecodeInterleavedLimit` takes a different ceiling, and `NewDecoder` streams in bounded memory. These limits are resource errors, distinct from the corruption errors.

## pcm

A thin facade over `oggopus` under the uniform `<module>/pcm` import path, matching the `pcm` packages of [go-flac](https://github.com/tphakala/go-flac), [go-aac](https://github.com/tphakala/go-aac) and [go-mp3](https://github.com/tphakala/go-mp3), so a consumer can wrap all four behind one codec interface. What a `Config` accepts stays specific to each codec (the sample rates differ, for one). Its types are aliases of the `oggopus` types, so the two packages interoperate without conversion.

## Command-line tools

`cmd/wav2opus` encodes a 16-bit PCM WAV file to Ogg Opus, and `cmd/goopusdec` decodes opus_demo `.bit` files to raw PCM, optionally checking each packet's final range. They exist for benchmarking and conformance runs.
