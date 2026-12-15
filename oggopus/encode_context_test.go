package oggopus

import (
	"bytes"
	"context"
	"errors"
	"testing"
)

// countingCtx is a deterministic context whose Err returns cancelErr from its
// k-th call on (0-based) and counts every call, so a test can cancel at an exact
// check point of the one-shot loop.
type countingCtx struct {
	context.Context
	k         int
	cancelErr error
	calls     int
}

func (c *countingCtx) Err() error {
	n := c.calls
	c.calls++
	if n >= c.k {
		return c.cancelErr
	}
	return nil
}

// TestEncodeInterleavedContextCancel cancels at each check point of the loop.
// Input is 3 whole 20 ms frames plus 100 samples, so the checks are: 0 before
// reset, 1..3 after each whole-frame Write, 4 after the partial chunk (400 bytes
// pending in the carry) and before Close.
func TestEncodeInterleavedContextCancel(t *testing.T) {
	cfg := Config{SampleRate: 48000, Channels: 2, FrameDurationMS: 20}
	pcm := int16sToBytes(tone(3*960+100, 2, 440, 48000))

	// The reference is the streaming Encoder with one Write of the whole buffer, so
	// the one-shot's frame-sized chunking and its sub-frame tail are compared with
	// something other than themselves. Raw bytes differ by the random serial, so
	// the comparison is on decoded PCM.
	var ref bytes.Buffer
	enc, err := NewEncoder(&ref, cfg)
	if err != nil {
		t.Fatalf("NewEncoder: %v", err)
	}
	if _, err := enc.Write(pcm); err != nil {
		t.Fatalf("Write: %v", err)
	}
	if err := enc.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	want := streamingDecode(t, ref.Bytes())
	var oneShot bytes.Buffer
	if err := EncodeInterleaved(&oneShot, cfg, pcm); err != nil {
		t.Fatalf("EncodeInterleaved: %v", err)
	}
	if got := streamingDecode(t, oneShot.Bytes()); !bytes.Equal(got, want) {
		t.Fatal("EncodeInterleaved decodes differently from one streaming Write of the same PCM")
	}

	tests := []struct {
		name  string
		k     int
		cause error // nil: the call must succeed
	}{
		{"pre-canceled", 0, context.Canceled},
		{"mid-stream deadline", 2, context.DeadlineExceeded},
		{"before Close with pending carry", 4, context.Canceled},
		{"after the last check", 5, nil},
	}
	e := &Encoder{}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cause := tc.cause
			if cause == nil {
				cause = context.Canceled
			}
			ctx := &countingCtx{Context: t.Context(), k: tc.k, cancelErr: cause}
			var w bytes.Buffer
			err := encodeInterleaved(ctx, e, &w, &cfg, pcm)
			// The one-shot returns e to encoderPool, which would keep the caller's
			// sink reachable through either reference. The check is on e itself:
			// sync.Pool may drop an entry at any time, so watching the sink through
			// the pool could pass on code that still holds it.
			if e.w != nil || e.cw != nil {
				t.Fatalf("Encoder still references the sink after return (w set: %t, container writer set: %t)", e.w != nil, e.cw != nil)
			}

			if tc.cause == nil {
				if err != nil {
					t.Fatalf("err = %v, want nil: a cancel past the last check is not reported", err)
				}
				pages := scanPages(t, w.Bytes())
				if len(pages) == 0 || pages[len(pages)-1].flags&flagEOS == 0 {
					t.Fatal("complete call did not end with an end-of-stream page")
				}
			} else {
				if !errors.Is(err, tc.cause) {
					t.Fatalf("err = %v, want it to wrap %v", err, tc.cause)
				}
				if ctx.calls != tc.k+1 {
					t.Fatalf("ctx.Err called %d times, want %d (stop at the first failing check)", ctx.calls, tc.k+1)
				}
				if tc.k == 0 {
					if w.Len() != 0 {
						t.Fatalf("pre-canceled call wrote %d bytes, want 0", w.Len())
					}
				} else {
					pages := scanPages(t, w.Bytes())
					if len(pages) == 0 || pages[0].flags&flagBOS == 0 {
						t.Fatal("canceled stream does not start with a BOS page")
					}
					for i, p := range pages {
						if p.flags&flagEOS != 0 {
							t.Fatalf("page %d of a canceled stream carries the EOS flag", i)
						}
					}
				}
			}

			// The same Encoder, reused after the cancel, must encode as a fresh one.
			var again bytes.Buffer
			if err := encodeInterleaved(t.Context(), e, &again, &cfg, pcm); err != nil {
				t.Fatalf("reuse after cancel: %v", err)
			}
			if got := streamingDecode(t, again.Bytes()); !bytes.Equal(got, want) {
				t.Fatal("reused Encoder decodes differently from a fresh encode")
			}
		})
	}
}

// TestEncodeInterleavedContextCanceledExported pins the exported wrapper: it must
// pass the caller's context through (the table test above calls the unexported
// function and would not notice a Background context).
func TestEncodeInterleavedContextCanceledExported(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	var w bytes.Buffer
	err := EncodeInterleavedContext(ctx, &w, Config{SampleRate: 48000, Channels: 1}, make([]byte, 2*960))
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want it to wrap context.Canceled", err)
	}
	if w.Len() != 0 {
		t.Fatalf("pre-canceled call wrote %d bytes, want 0", w.Len())
	}
}

// errSinkFull is the error failingSink returns once it is full.
var errSinkFull = errors.New("sink full")

// failingSink accepts limit bytes, then fails every Write that would pass limit.
// With recovers set it fails only the first such Write and accepts (and counts)
// every Write after it, the sink a stream must not be continued on.
type failingSink struct {
	limit, n int
	failed   bool
	recovers bool
}

func (s *failingSink) Write(p []byte) (int, error) {
	if s.n+len(p) > s.limit && (!s.failed || !s.recovers) {
		s.failed = true
		return 0, errSinkFull
	}
	s.n += len(p)
	return len(p), nil
}

// sinkCtx reports cancellation once its sink has failed, so a sink error that is
// returned can be told apart from one hidden behind the context check after it.
type sinkCtx struct {
	context.Context
	sink *failingSink
}

func (c sinkCtx) Err() error {
	if c.sink.failed {
		return context.Canceled
	}
	return nil
}

// TestEncodeInterleavedContextSinkError pins that a sink error is returned, both
// when the OpusHead page fails inside reset and when the first audio page fails
// in the frame loop. In the frame loop a context check follows each write, and
// sinkCtx reports a cancel as soon as the sink fails, so that row also pins that
// the write error is not replaced by a cancellation; reset has no check after
// it, so there the context plays no part. Each row also pins that the Encoder
// handed back to the pool keeps nothing from the failed call: no sink and no
// latched sink error.
func TestEncodeInterleavedContextSinkError(t *testing.T) {
	cfg := Config{SampleRate: 48000, Channels: 1, FrameDurationMS: 20}
	// reset writes only the OpusHead page; OpusTags goes out with the first audio
	// packet. 7 s is 350 packets, more than one page holds, so the first audio page
	// is written by a Write in the frame loop rather than by Close.
	pcm := int16sToBytes(tone(7*48000, 1, 440, 48000))
	var whole bytes.Buffer
	if err := EncodeInterleaved(&whole, cfg, pcm); err != nil {
		t.Fatalf("EncodeInterleaved: %v", err)
	}
	headers := 0 // OpusHead and OpusTags
	for range 2 {
		_, n, err := parsePage(whole.Bytes()[headers:])
		if err != nil {
			t.Fatalf("parsing header page: %v", err)
		}
		headers += n
	}
	for _, tc := range []struct {
		name  string
		limit int
	}{
		{"OpusHead page", 0},
		{"first audio page", headers},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sink := &failingSink{limit: tc.limit}
			e := &Encoder{}
			err := encodeInterleaved(sinkCtx{Context: t.Context(), sink: sink}, e, sink, &cfg, pcm)
			if e.w != nil || e.cw != nil || e.err != nil {
				t.Fatalf("Encoder keeps state from the failed call (w set: %t, container writer set: %t, error set: %t)", e.w != nil, e.cw != nil, e.err != nil)
			}
			if !errors.Is(err, errSinkFull) {
				t.Fatalf("err = %v, want it to wrap the sink error", err)
			}
			if errors.Is(err, context.Canceled) {
				t.Fatalf("err = %v, want the sink error, not a cancellation", err)
			}
			// The sink took exactly the bytes before the page meant to fail, so the
			// failure happened where the row says.
			if sink.n != tc.limit {
				t.Fatalf("sink accepted %d bytes before failing, want %d", sink.n, tc.limit)
			}
		})
	}
}
