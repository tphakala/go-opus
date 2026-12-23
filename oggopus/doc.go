// Package oggopus implements the RFC 7845 Ogg Opus container: an io.Writer-based
// encoder and an io.Reader-based decoder wrapping the raw opus codec. This is
// the BirdNET-Go deliverable. See docs/api-design.md.
//
// Decode output is always 48 kHz interleaved little-endian int16 PCM
// (OutputSampleRate), independent of the encoded stream's original input rate;
// Info.InputSampleRate is informational only. The output gain in OpusHead is
// applied (RFC 7845 section 5.1). R128 gain tags are not; Decoder.Tags returns them.
//
// # Limits
//
// The decoder bounds the memory a packet that spans Ogg pages can take. An audio
// packet over the limit described for ErrPacketTooLarge fails with that error, and
// so does a run of more than 64 MiB of pages that complete no audio packet, which a
// source could otherwise continue forever.
// OpusHead and OpusTags are cut instead: each keeps its first 61,440 bytes and
// the rest is read and dropped, so a stream with large tags still decodes (a cut
// OpusTags keeps whichever of its vendor string and comments lie wholly within
// its first 61,440 bytes; see Decoder.Vendor and Decoder.Tags). A header packet
// that spans more than 32 MiB, pages without segments included, fails NewDecoder
// and Reset with ErrPacketTooLarge, so a header that never ends is not read
// forever. The ceiling on one-shot decoded output,
// ErrDecodeLimit, is separate.
//
// Once the first Read has decoded a packet, reading a stream of any mode (CELT,
// SILK or hybrid) that decodes without error allocates nothing, with the
// exceptions NewDecoder describes.
//
// # Channel mapping families
//
// The decoder reads family 0 (mono and stereo), family 1 (surround, up to 8
// channels), family 2 (ambisonics, whose channels are returned as stored, not
// rendered to speakers) and family 255 (unidentified channels, returned as
// stored). A channel count the family does not allow (more than 8 for family 1,
// a count outside the RFC 8486 list for family 2) fails NewDecoder and Reset with
// a plain error. Family 3 (ambisonics with a demixing matrix, which needs a
// projection decoder) and the reserved families 4 to 254 fail NewDecoder and
// Reset with an error wrapping opus.ErrUnsupported. The encoder writes family 0
// only.
package oggopus
