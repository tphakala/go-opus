package opustest

// Gain is a decoder output gain and the factor libopus scales by at that gain.
type Gain struct {
	DB256  int16 // the gain in units of 1/256 dB, as opus.Decoder.SetGain takes it
	Factor int64 // the factor in Q16
}

// Gains are the output gains the decoder tests use: the two extremes (the lowest
// mutes, the highest clips every sample other than 0 and +-1), the smallest step on
// each side of 0, a 12 dB cut and a 6 dB boost. The factors come from the C expression
// celt_exp2(MULT16_16_P15(QCONST16(6.48814081e-4f, 25), gain)) of libopus v1.6.1
// (src/opus_decoder.c:684).
var Gains = []Gain{
	{-32768, 0},
	{-3072, 16461},
	{-1, 65486},
	{1, 65576},
	{1536, 130792},
	{32767, 0x7f000000},
}

// Scale returns pcm scaled by g once, the way opus_decode_frame scales a frame:
// rounded to nearest and limited to 32767 on both sides. It is written in int64
// arithmetic and shares no code with the port, so it can check it.
func (g Gain) Scale(pcm []int16) []int16 {
	out := make([]int16, len(pcm))
	for i, s := range pcm {
		out[i] = int16(max(-32767, min(32767, (int64(s)*g.Factor+1<<15)>>16)))
	}
	return out
}
