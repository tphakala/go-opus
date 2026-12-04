package oggopus

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"sync"
)

// DefaultMaxDecodedBytes is the ceiling DecodeInterleaved applies to its output.
// An Ogg Opus stream's decoded length is not proportional to its size: a two-byte
// packet of zero-length DTX frames decodes to 120 ms of silence, so a small
// crafted stream can decode to far more than its bytes suggest. The one-shot
// helpers hold the whole decode in memory, so they stop at this ceiling rather
// than let a tiny input drive an unbounded allocation. It is 1 GiB, about 101
// minutes of 48 kHz stereo int16.
//
// A caller decoding a stream it did not produce, or one legitimately longer than
// this, should use NewDecoder and stream the audio instead, which does not hold
// the decoded audio in memory.
const DefaultMaxDecodedBytes = 1 << 30

// ErrDecodeLimit reports that a one-shot decode was stopped because its output
// would exceed the byte ceiling in effect. Test for it with errors.Is. See
// DefaultMaxDecodedBytes for why the limit exists.
var ErrDecodeLimit = errors.New("oggopus: decoded size limit exceeded")

// DecodeInterleaved reads an entire Ogg Opus stream from r and returns the decoded
// interleaved little-endian int16 PCM at 48 kHz together with the stream info. It
// is the one-shot mirror of EncodeInterleaved, and of the sibling one-shot
// decoders in the go-audio family (go-wav's pcm.DecodeInterleaved, go-flac's,
// go-m4a's opusm4a).
//
// It stops at DefaultMaxDecodedBytes and returns a wrapped ErrDecodeLimit if the
// output would exceed it. For a different ceiling use DecodeInterleavedLimit; for
// a stream of unknown or unbounded length use NewDecoder, which streams the audio
// without holding it in memory.
//
// It draws a Decoder from an internal sync.Pool, so repeated calls reuse the codec
// and buffers instead of building them per call, and it is safe for concurrent
// use.
//
// A stream whose first packet is not an OpusHead returns an error wrapping
// ErrNotOpus.
func DecodeInterleaved(r io.Reader) ([]byte, Info, error) {
	return DecodeInterleavedLimit(r, DefaultMaxDecodedBytes)
}

// DecodeInterleavedLimit is DecodeInterleaved with a caller-chosen ceiling.
// maxBytes is the largest decoded output it will return; a decode that would
// exceed it stops and returns a wrapped ErrDecodeLimit. A maxBytes of zero or
// less removes the ceiling, which is only safe for a stream the caller produced
// or has otherwise bounded. It shares DecodeInterleaved's pool and is safe for
// concurrent use.
func DecodeInterleavedLimit(r io.Reader, maxBytes int) ([]byte, Info, error) {
	d, _ := decoderPool.Get().(*Decoder)
	out, info, err := decodeInterleaved(d, r, maxBytes)
	// Put is not deferred: a panic inside the decode must not recycle a Decoder
	// whose state is unknown. Every other exit, error returns included, goes back
	// when poolable allows it, because the next call's Reset makes it decode like a
	// new Decoder whatever the last stream did.
	if d.poolable() {
		decoderPool.Put(d)
	}
	return out, info, err
}

// decoderPool backs DecodeInterleaved and DecodeInterleavedLimit so repeated calls
// reuse a Decoder's codec and buffers, mirroring encoderPool. An entry keeps the
// codec, the read, page and PCM buffers and the packet buffers, up to the bound
// poolable enforces. After a call, the last frame, page and packet of the previous
// stream may stay in a pooled Decoder's memory until it is reused or collected;
// they are rewritten before they are read, so they never reach another caller's
// output. A test that installs a newFrameDecoder stub must call decodeInterleaved
// with its own Decoder, not the exported one-shots: a pooled Decoder whose codec
// fits would never reach the stub.
var decoderPool = sync.Pool{New: func() any { return new(Decoder) }}

// maxPooledChannels bounds what poolable keeps, both in API channels and in coded
// channels (stream count plus coupled count). It is the largest family-1 layout:
// 8 channels, at most 5 streams and 3 coupled, so 8 coded channels (RFC 7845
// section 5.1.1.2).
const maxPooledChannels = 8

// poolable reports whether d may go back to decoderPool. It bounds the memory a
// hostile OpusHead can park in the pool. The codec size follows the stream count
// as well as the channel count: parseOpusHead puts no stream-count rule on mapping
// family 255, so a 1-channel head with 255 streams builds a codec of about 15.4
// MB, where the largest layout kept here, 8 channels and 8 mono streams, retains
// about 0.61 MB (both measured on darwin/arm64, go1.27.4). The PCM buffer needs no
// check of its own: Decoder.init grows it only after the codec is built and
// nothing after that can fail, and a pooled Decoder starts within the bound. A
// codec that is neither real adapter, which only a test stub is, is never pooled.
func (d *Decoder) poolable() bool {
	switch c := d.dec.(type) {
	case nil, *opusFrameDecoder:
		return true
	case *opusMSFrameDecoder:
		return c.channels <= maxPooledChannels &&
			int(c.head.streamCount)+int(c.head.coupledCount) <= maxPooledChannels
	default:
		return false
	}
}

// decodeInterleaved decodes the whole stream on r through d, which Reset rebinds
// first. It releases d's references to r before returning, on every exit.
func decodeInterleaved(d *Decoder, r io.Reader, maxBytes int) ([]byte, Info, error) {
	defer d.release()
	if err := d.Reset(r); err != nil {
		return nil, Info{}, err
	}
	info := d.Info()

	var buf bytes.Buffer
	cw := &cappedWriter{buf: &buf, max: maxBytes}
	if _, err := d.WriteTo(cw); err != nil {
		return nil, info, err
	}
	return buf.Bytes(), info, nil
}

// cappedWriter accumulates into buf and refuses a write that would carry the
// total past max. It writes nothing on the failing call, so buf holds only whole
// frames worth of samples up to the point the limit was hit. A max of zero or
// less is unbounded.
type cappedWriter struct {
	buf *bytes.Buffer
	n   int
	max int
}

func (c *cappedWriter) Write(p []byte) (int, error) {
	if c.max > 0 && c.n > c.max-len(p) {
		return 0, fmt.Errorf(
			"oggopus: DecodeInterleaved: %w: output would exceed %d bytes",
			ErrDecodeLimit, c.max)
	}
	n, err := c.buf.Write(p)
	c.n += n
	return n, err
}
