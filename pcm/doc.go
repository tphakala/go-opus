// Package pcm is the uniform <module>/pcm PCM codec facade for go-opus, matching
// github.com/tphakala/go-flac/pcm, github.com/tphakala/go-aac/pcm and
// github.com/tphakala/go-mp3/pcm so the four codec libraries present the same
// import path and the same API shape, and a consumer can wrap all four behind one
// interface. What a Config accepts stays specific to each codec: the supported
// sample rates differ, for one.
//
// It is a thin facade over the oggopus package: interleaved little-endian int16
// PCM goes in, an RFC 7845 Ogg Opus stream comes out, and back. Every type here
// (Config, Encoder, Decoder, Info, Tag) is a type ALIAS of its oggopus counterpart, so
// the two packages interoperate with zero conversion: a *pcm.Encoder is an
// *oggopus.Encoder and a pcm.Config is an oggopus.Config. The container-level
// documentation (the Ogg pages and the OpusHead details) lives in oggopus; this
// package only re-presents the codec under the shared name.
//
// The package name deliberately collides with go-flac/pcm, go-aac/pcm and
// go-mp3/pcm. Import it under an alias when using more than one:
//
//	import opuspcm "github.com/tphakala/go-opus/pcm"
//
// # Encoding
//
// NewEncoder wraps any io.Writer; no seeking is ever required, because per-page
// granule positions carry the duration inline. Reset rebinds an encoder to a new
// sink for pooling, and EncodeInterleaved is the one-shot helper for a complete
// in-memory buffer. EncodeInterleavedContext is its cancellable form; a canceled
// call can leave a partial stream on the sink, to be discarded.
//
// # Decoding
//
// NewDecoder reads an Ogg Opus stream and yields interleaved little-endian int16
// PCM through io.Reader and io.WriterTo. Decode output is always 48 kHz
// (OutputSampleRate); label the decoded PCM with Info().OutputSampleRate, never
// with Info().InputSampleRate, which is the informational original source rate
// recorded in OpusHead. Vendor and Tags return the stream's OpusTags vendor
// string and comments (of an OpusTags over 61,440 bytes, only those wholly
// within its first 61,440 bytes).
//
// When the source is an io.ReadSeeker, Decoder.Length reports the exact number of
// per-channel samples a well-formed stream decodes to (oggopus.Decoder.Length
// describes malformed ones) and Decoder.SeekToSample repositions the decoder at
// a sample index. SeekToSample has the same signature as in
// go-flac's and go-mp3's pcm decoders. It lands on the exact sample and is fast,
// but the audio after it can differ slightly from sequential decoding;
// Decoder.SeekToSampleExact gives output identical to sequential decoding, at a
// cost linear in the distance it decodes. Other sources return ErrSeekUnsupported
// from all three and decode sequentially as before.
package pcm
