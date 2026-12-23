//go:build arm64

#include "textflag.h"

// The haar step and L1 sum of tf_analysis (tfHaar1L1 in celt_encoder_tf.go), whole groups
// of 8 values (16 at stride 8) with no tail. The preconditions are at the declaration in
// encoder_kernels_arm64.go.
//
// The scale is MULT32_32_Q31, int32(x*k >> 31), truncated. SQDMULH returns the high half
// of the doubled product, 2*x*k >> 32, which is the same bits. It saturates only for two
// operands of MinInt32, which k never is.
//
// SQDMULH is a WORD because the Go assembler has no mnemonic for it. Each has the decoded
// GNU form in its trailing comment, checked by TestAsmWordEncodings.
//
// Each loop puts the scaled a and b of the combs in vectors of their own, and the sum takes
// the results before they go back to memory order: the order does not change a wrapping
// sum. The shift of 10 is normShift-14.

// SUML1(a, b) adds the |v>>10| of two vectors to V7. Clobbers V20, V21.
#define SUML1(a, b) \
    VSSHR $10, a.S4, V20.S4 \
    VSSHR $10, b.S4, V21.S4 \
    VABS  V20.S4, V20.S4 \
    VABS  V21.S4, V21.S4 \
    VADD  V20.S4, V21.S4, V20.S4 \
    VADD  V20.S4, V7.S4, V7.S4

// func tfHaar1L1NEON(x []int32, stride int, k int32) (l1 int32)
TEXT ·tfHaar1L1NEON(SB), NOSPLIT, $0-44
    MOVD x_base+0(FP), R0
    MOVD x_len+8(FP), R2
    MOVD stride+24(FP), R3
    MOVW k+32(FP), R4
    MOVD R0, R1
    VDUP R4, V6.S4
    VEOR V7.B16, V7.B16, V7.B16
    CMP  $2, R3
    BLT  stride1
    BEQ  stride2
    CMP  $4, R3
    BEQ  stride4

stride8:
    VLD1.P 64(R0), [V0.S4, V1.S4, V2.S4, V3.S4]
    WORD $0x4EA6B400 // SQDMULH V0.4S, V0.4S, V6.4S
    WORD $0x4EA6B421 // SQDMULH V1.4S, V1.4S, V6.4S
    WORD $0x4EA6B442 // SQDMULH V2.4S, V2.4S, V6.4S
    WORD $0x4EA6B463 // SQDMULH V3.4S, V3.4S, V6.4S
    VADD V2.S4, V0.S4, V16.S4
    VADD V3.S4, V1.S4, V17.S4
    VSUB V2.S4, V0.S4, V18.S4
    VSUB V3.S4, V1.S4, V19.S4
    VST1.P [V16.S4, V17.S4, V18.S4, V19.S4], 64(R1)
    SUML1(V16, V17)
    SUML1(V18, V19)
    SUBS $16, R2
    BNE  stride8
    B    done

stride1:
    VLD1.P 32(R0), [V0.S4, V1.S4]
    WORD $0x4EA6B400 // SQDMULH V0.4S, V0.4S, V6.4S
    WORD $0x4EA6B421 // SQDMULH V1.4S, V1.4S, V6.4S
    VTRN1 V1.S4, V0.S4, V2.S4
    VTRN2 V1.S4, V0.S4, V3.S4
    VADD V3.S4, V2.S4, V16.S4
    VSUB V3.S4, V2.S4, V17.S4
    VTRN1 V17.S4, V16.S4, V0.S4
    VTRN2 V17.S4, V16.S4, V1.S4
    VST1.P [V0.S4, V1.S4], 32(R1)
    SUML1(V16, V17)
    SUBS $8, R2
    BNE  stride1
    B    done

stride2:
    VLD1.P 32(R0), [V0.S4, V1.S4]
    WORD $0x4EA6B400 // SQDMULH V0.4S, V0.4S, V6.4S
    WORD $0x4EA6B421 // SQDMULH V1.4S, V1.4S, V6.4S
    VTRN1 V1.D2, V0.D2, V2.D2
    VTRN2 V1.D2, V0.D2, V3.D2
    VADD V3.S4, V2.S4, V16.S4
    VSUB V3.S4, V2.S4, V17.S4
    VTRN1 V17.D2, V16.D2, V0.D2
    VTRN2 V17.D2, V16.D2, V1.D2
    VST1.P [V0.S4, V1.S4], 32(R1)
    SUML1(V16, V17)
    SUBS $8, R2
    BNE  stride2
    B    done

stride4:
    VLD1.P 32(R0), [V0.S4, V1.S4]
    WORD $0x4EA6B400 // SQDMULH V0.4S, V0.4S, V6.4S
    WORD $0x4EA6B421 // SQDMULH V1.4S, V1.4S, V6.4S
    VADD V1.S4, V0.S4, V16.S4
    VSUB V1.S4, V0.S4, V17.S4
    VST1.P [V16.S4, V17.S4], 32(R1)
    SUML1(V16, V17)
    SUBS $8, R2
    BNE  stride4

done:
    VADDV V7.S4, V7
    FMOVS F7, l1+40(FP)
    RET

// The PVQ search: opPvqSearchGo (vq.go) from the scaling on, less the reciprocal, which
// opPvqSearch64 computes between the two kernels. n is at least 8.
//
// pvqScaleNEON writes |x| and then y, twice the pulses at each position, to w as halfwords,
// both padded to a multiple of 8. A padding position has x 0 and y 0x3000: its numerator is
// at most that of any position of the band and its denominator is greater, so it never wins.
//
// The arrays of n words cannot be padded. Loops over them stop short of the last vector,
// which ends at the last value, overlaps the one before it and is loaded before the first
// store.
//
// Position search, on eight halfwords at a time. With xy = h<<s + l, (xy+x)>>s is
// h + ((x+l)>>s), and x+l is at most 23170+255 for a band norm below 2.8, so the sum fits a
// halfword. SQDMULH of that value with itself is its square >> 15, the numerator. The
// denominator is yy+y. num*bestden > den*bestnum decides, in words. It is strict, so a tie
// within a lane keeps the earlier position; between lanes the lower index wins a tie.

// 8 halfwords of 0, 8 of 0x3000; 4 words of 0, 4 of -1; the indices 0 to 7.
DATA pvqTab<>+0x00(SB)/8, $0
DATA pvqTab<>+0x08(SB)/8, $0
DATA pvqTab<>+0x10(SB)/8, $0x3000300030003000
DATA pvqTab<>+0x18(SB)/8, $0x3000300030003000
DATA pvqTab<>+0x20(SB)/8, $0
DATA pvqTab<>+0x28(SB)/8, $0
DATA pvqTab<>+0x30(SB)/8, $-1
DATA pvqTab<>+0x38(SB)/8, $-1
DATA pvqTab<>+0x40(SB)/8, $0x0003000200010000
DATA pvqTab<>+0x48(SB)/8, $0x0007000600050004
GLOBL pvqTab<>(SB), RODATA|NOPTR, $0x50

// func pvqScaleNEON(x, sx, w *int32, n, shift int) (sum int32)
TEXT ·pvqScaleNEON(SB), NOSPLIT, $0-44
    MOVD x+0(FP), R0
    MOVD sx+8(FP), R1
    MOVD w+16(FP), R2
    MOVD n+24(FP), R3
    MOVD shift+32(FP), R4
    MOVD $pvqTab<>(SB), R14
    ADD  $7, R3, R5
    AND  $~7, R5                  // n rounded up to 8
    ADD  R5<<1, R2, R6            // y
    SUB  $16, R6, R7
    VEOR V31.B16, V31.B16, V31.B16
    VST1 [V31.H8], (R7)           // the last group of x, for its padding
    SUBS $8, R5, R8
    BEQ  ylast
yzero:
    VST1.P [V31.H8], 16(R6)
    SUBS $8, R8
    BNE  yzero
ylast:
    SUB  R3, R5, R7
    ADD  R7<<1, R14, R7
    VLD1 (R7), [V0.H8]
    VST1 [V0.H8], (R6)            // y of the last group, with 0x3000 in the padding

    MOVD $1, R7
    LSL  R4, R7
    LSR  $1, R7
    VDUP R7, V29.S4               // rounding bias
    NEG  R4, R7
    VDUP R7, V30.S4
    VEOR V28.B16, V28.B16, V28.B16
    SUB  $4, R3, R8               // the last four, loaded before anything is stored
    ADD  R8<<2, R0, R9
    ADD  R8<<2, R1, R10
    ADD  R8<<1, R2, R11
    VLD1 (R9), [V2.S4]
scale:
    VLD1 (R0), [V0.S4]
    VADD V29.S4, V0.S4, V0.S4
    VSSHL V30.S4, V0.S4, V0.S4
    VST1.P [V0.S4], 16(R1)
    VABS V0.S4, V0.S4
    VST1.P [V0.S4], 16(R0)
    VADD V0.S4, V28.S4, V28.S4
    VXTN V0.S4, V1.H4
    VST1.P [V1.H4], 8(R2)
    SUBS $4, R8
    BGT  scale
    // R8 is minus the number of these that the loop has done
    VADD V29.S4, V2.S4, V2.S4
    VSSHL V30.S4, V2.S4, V2.S4
    VST1 [V2.S4], (R10)
    VABS V2.S4, V2.S4
    VST1 [V2.S4], (R9)
    VXTN V2.S4, V1.H4
    VST1 [V1.H4], (R11)
    ADD  $0x30, R14
    ADD  R8<<2, R14, R7
    VLD1 (R7), [V1.S4]            // drops what the sum has already
    VAND V1.B16, V2.B16, V2.B16
    VADD V2.S4, V28.S4, V28.S4
    VADDV V28.S4, V28
    FMOVS F28, sum+40(FP)
    RET

// func pvqPulsesNEON(w, sx *int32, n, k, rcp int) (yy int32)
TEXT ·pvqPulsesNEON(SB), NOSPLIT, $0-44
    MOVD w+0(FP), R0
    MOVD n+16(FP), R2
    MOVD k+24(FP), R3
    MOVD rcp+32(FP), R4
    ADD  $7, R2, R5
    AND  $~7, R5                  // n rounded up to 8
    ADD  R5<<1, R0, R1            // y
    MOVD ZR, R6                   // xy
    MOVD ZR, R7                   // yy
    MOVD R3, R8                   // pulses left
    CBZ  R4, place

    VDUP R4, V0.H8
    VEOR V1.B16, V1.B16, V1.B16   // pulses
    VEOR V2.B16, V2.B16, V2.B16   // yy
    VEOR V3.B16, V3.B16, V3.B16   // xy
    MOVD R0, R9
    MOVD R1, R10
    MOVD R5, R11
project:
    VLD1.P 16(R9), [V4.H8]
    VLD1 (R10), [V6.H8]
    WORD $0x4E60B485 // SQDMULH V5.8H, V4.8H, V0.8H
    VADD V5.H8, V1.H8, V1.H8
    VMLA V5.H8, V5.H8, V2.H8
    VSMLAL V4.H4, V5.H4, V3.S4
    VSMLAL2 V4.H8, V5.H8, V3.S4
    VADD V5.H8, V6.H8, V6.H8
    VADD V5.H8, V6.H8, V6.H8
    VST1.P [V6.H8], 16(R10)
    SUBS $8, R11
    BNE  project
    VADDV V1.H8, V1
    VADDV V2.H8, V2
    VADDV V3.S4, V3
    VMOV V1.H[0], R9
    VMOV V2.H[0], R7
    VMOV V3.S[0], R6
    SUB  R9, R8
    ADD  $3, R2, R9
    CMP  R9, R8
    BLE  place
    // More than n+3 pulses left: all of them go to position 0.
    MOVHU (R1), R10
    ADD  R8, R10, R11
    MADD R8, R7, R11, R7          // yy += left*(left + y)
    ADD  R8<<1, R10
    MOVH R10, (R1)
    B    signs

place:
    CMP  $0, R8
    BLE  signs
    SUB  R8, R3                   // pulses placed
    MOVD $pvqTab<>+0x40(SB), R9
    VLD1 (R9), [V30.H8]
    MOVD $8, R9
    VDUP R9, V31.H8

pulse:
    ADD  $1, R3
    ADD  $1, R7
    CLZW R3, R9
    MOVD $32, R10
    SUB  R9, R10                  // rshift
    ASR  R10, R6, R11
    LSL  R10, R11, R12
    SUB  R12, R6, R12
    NEG  R10, R10
    VDUP R11, V16.H8              // xy >> rshift
    VDUP R12, V17.H8              // xy & (1<<rshift - 1)
    VDUP R10, V18.H8
    VDUP R7, V19.H8
    MOVD R0, R9
    MOVD R1, R10
    VLD1.P 16(R9), [V0.H8]
    VLD1.P 16(R10), [V22.H8]
    VADD V17.H8, V0.H8, V0.H8
    VSSHL V18.H8, V0.H8, V0.H8
    VADD V16.H8, V0.H8, V0.H8
    WORD $0x4E60B414 // SQDMULH V20.8H, V0.8H, V0.8H
    VADD V19.H8, V22.H8, V22.H8
    VORR V30.B16, V30.B16, V24.B16
    SUBS $8, R5, R11
    BEQ  reduce
    VADD V31.H8, V30.H8, V29.H8
group:
    VLD1.P 16(R9), [V0.H8]
    VLD1.P 16(R10), [V2.H8]
    VADD V17.H8, V0.H8, V0.H8
    VSSHL V18.H8, V0.H8, V0.H8
    VADD V16.H8, V0.H8, V0.H8
    WORD $0x4E60B401 // SQDMULH V1.8H, V0.8H, V0.8H
    VADD V19.H8, V2.H8, V2.H8
    VSMULL V22.H4, V1.H4, V3.S4
    VSMULL2 V22.H8, V1.H8, V4.S4
    VSMLSL V20.H4, V2.H4, V3.S4
    VSMLSL2 V20.H8, V2.H8, V4.S4
    VCMGT $0, V3.S4, V3.S4
    VCMGT $0, V4.S4, V4.S4
    VUZP1 V4.H8, V3.H8, V3.H8
    VBIT V3.B16, V1.B16, V20.B16
    VBIT V3.B16, V2.B16, V22.B16
    VBIT V3.B16, V29.B16, V24.B16
    VADD V31.H8, V29.H8, V29.H8
    SUBS $8, R11
    BNE  group

reduce:
    // eight lanes to four: num in V20, den in V22, index in V24
    VDUP V20.D[1], V21.D2
    VDUP V22.D[1], V23.D2
    VDUP V24.D[1], V25.D2
    VCMGT V25.H4, V24.H4, V26.H4
    VSXTL V26.H4, V26.S4          // -1 where a tie goes to the upper lane
    VSMULL V22.H4, V21.H4, V27.S4
    VSMLSL V20.H4, V23.H4, V27.S4
    VCMGT V26.S4, V27.S4, V27.S4
    VXTN V27.S4, V27.H4
    VBIT V27.B8, V21.B8, V20.B8
    VBIT V27.B8, V23.B8, V22.B8
    VBIT V27.B8, V25.B8, V24.B8
    VMOV V20.D[0], R16
    VMOV V22.D[0], R17
    VMOV V24.D[0], R19
    // lanes 0 and 1
    UBFX $0, R16, $16, R20
    UBFX $16, R16, $16, R21
    UBFX $0, R17, $16, R22
    UBFX $16, R17, $16, R23
    UBFX $0, R19, $16, R24
    UBFX $16, R19, $16, R25
    MULW R22, R21, R9
    MSUBW R23, R9, R20, R9
    CMPW R25, R24                 // carry when the second index is the lower one
    ADCW ZR, R9
    CMPW $0, R9
    CSELW GT, R21, R20, R20
    CSELW GT, R23, R22, R22
    CSELW GT, R25, R24, R24
    // lanes 2 and 3
    UBFX $32, R16, $16, R10
    LSR  $48, R16, R11
    UBFX $32, R17, $16, R12
    LSR  $48, R17, R13
    UBFX $32, R19, $16, R14
    LSR  $48, R19, R25
    MULW R12, R11, R9
    MSUBW R13, R9, R10, R9
    CMPW R25, R14
    ADCW ZR, R9
    CMPW $0, R9
    CSELW GT, R11, R10, R10
    CSELW GT, R13, R12, R12
    CSELW GT, R25, R14, R14
    // the two winners
    MULW R22, R10, R9
    MSUBW R12, R9, R20, R9
    CMPW R14, R24
    ADCW ZR, R9
    CMPW $0, R9
    CSELW GT, R14, R24, R9

    ADD  R9<<1, R0, R10
    ADD  R9<<1, R1, R11
    MOVHU (R10), R10
    MOVHU (R11), R12
    ADD  R10, R6
    ADD  R12, R7
    ADD  $2, R12
    MOVH R12, (R11)
    SUBS $1, R8
    BNE  pulse

signs:
    MOVW R7, yy+40(FP)
    MOVD sx+8(FP), R0
    SUB  $4, R2                   // the last four, loaded before anything is stored
    ADD  R2<<2, R0, R9
    ADD  R2<<1, R1, R10
    VLD1 (R9), [V2.S4]
    VLD1 (R10), [V3.H4]
sign:
    VLD1 (R0), [V0.S4]
    VLD1.P 8(R1), [V1.H4]
    VSSHR $31, V0.S4, V0.S4
    VUSHLL $0, V1.H4, V1.S4
    VUSHR $1, V1.S4, V1.S4
    VEOR V0.B16, V1.B16, V1.B16
    VSUB V0.S4, V1.S4, V1.S4
    VST1.P [V1.S4], 16(R0)
    SUBS $4, R2
    BGT  sign
    VSSHR $31, V2.S4, V2.S4
    VUSHLL $0, V3.H4, V3.S4
    VUSHR $1, V3.S4, V3.S4
    VEOR V2.B16, V3.B16, V3.B16
    VSUB V2.S4, V3.S4, V3.S4
    VST1 [V3.S4], (R9)
    RET

// The whitening filter (celtFir5 in pitch.go).
//
// FIR5(p, c, d) puts eight outputs of celt_fir5 in d: c holds their inputs and p the eight
// before those. V16 to V20 hold num[0] to num[4]. The products and their sum wrap in 32
// bits. SRSHR adds the 2048 without losing a carry, and only bits 12 to 27 of the sum reach
// the output, so the wrap does not show. Clobbers V21 to V27.
#define FIR5(p, c, d) \
    VEXT $14, c.B16, p.B16, V21.B16 \
    VEXT $12, c.B16, p.B16, V22.B16 \
    VEXT $10, c.B16, p.B16, V23.B16 \
    VEXT $8, c.B16, p.B16, V24.B16 \
    VEXT $6, c.B16, p.B16, V25.B16 \
    VSSHLL  $12, c.H4, V26.S4 \
    VSSHLL2 $12, c.H8, V27.S4 \
    VSMLAL  V16.H4, V21.H4, V26.S4 \
    VSMLAL2 V16.H8, V21.H8, V27.S4 \
    VSMLAL  V17.H4, V22.H4, V26.S4 \
    VSMLAL2 V17.H8, V22.H8, V27.S4 \
    VSMLAL  V18.H4, V23.H4, V26.S4 \
    VSMLAL2 V18.H8, V23.H8, V27.S4 \
    VSMLAL  V19.H4, V24.H4, V26.S4 \
    VSMLAL2 V19.H8, V24.H8, V27.S4 \
    VSMLAL  V20.H4, V25.H4, V26.S4 \
    VSMLAL2 V20.H8, V25.H8, V27.S4 \
    VSRSHR  $12, V26.S4, V26.S4 \
    VSRSHR  $12, V27.S4, V27.S4 \
    VUZP1   V27.H8, V26.H8, d.H8

// func celtFir5NEON(x []int16, num *[5]int16)
//
// The filter runs in place, so the inputs that a block needs after they are overwritten stay
// in registers: V0 holds the eight before the block. The last block ends at x[n-1] and may
// overlap the one before it; its sixteen inputs are loaded before the first store.
TEXT ·celtFir5NEON(SB), NOSPLIT, $0-32
    MOVD x_base+0(FP), R0
    MOVD x_len+8(FP), R2
    MOVD num+24(FP), R1
    VLD1R.P 2(R1), [V16.H8]
    VLD1R.P 2(R1), [V17.H8]
    VLD1R.P 2(R1), [V18.H8]
    VLD1R.P 2(R1), [V19.H8]
    VLD1R (R1), [V20.H8]
    ADD  R2<<1, R0, R3
    SUB  $32, R3
    VLD1.P 16(R3), [V6.H8]
    VLD1 (R3), [V7.H8]            // R3 is where the last block goes
    VEOR V0.B16, V0.B16, V0.B16
fir5loop:
    VLD1 (R0), [V1.H8]
    FIR5(V0, V1, V2)
    VMOV V1.B16, V0.B16
    VST1.P [V2.H8], 16(R0)
    CMP  R3, R0
    BLO  fir5loop
    FIR5(V6, V7, V2)
    VST1 [V2.H8], (R3)
    RET

// The first loop of pitch_downsample (decimate2 in pitch.go).
//
// DECIM2(d) puts eight outputs of decimate2 in d, from the sixteen values at R1, the first of
// which is odd, and V0, whose last lane holds the shifted even value before them. V7 holds
// dst or zero. Leaves the last shifted even value in V4. V30 and V31 hold the shifts, negated.
#define DECIM2(d) \
    VLD2.P 32(R1), [V1.S4, V2.S4] \
    VLD2.P 32(R1), [V3.S4, V4.S4] \
    VSSHL V30.S4, V1.S4, V1.S4 \
    VSSHL V31.S4, V2.S4, V2.S4 \
    VSSHL V30.S4, V3.S4, V3.S4 \
    VSSHL V31.S4, V4.S4, V4.S4 \
    VEXT  $12, V2.B16, V0.B16, V5.B16 \
    VEXT  $12, V4.B16, V2.B16, V6.B16 \
    VADD  V2.S4, V1.S4, V1.S4 \
    VADD  V4.S4, V3.S4, V3.S4 \
    VADD  V5.S4, V1.S4, V1.S4 \
    VADD  V6.S4, V3.S4, V3.S4 \
    VUZP1 V3.H8, V1.H8, V1.H8 \
    VADD  V7.H8, V1.H8, d.H8

// func decimate2NEON(dst []int16, src []int32, shift, keep int)
//
// The last block ends at dst[n-1] and may overlap the one before it; what it adds to is
// loaded before the first store.
TEXT ·decimate2NEON(SB), NOSPLIT, $0-64
    MOVD dst_base+0(FP), R0
    MOVD dst_len+8(FP), R2
    MOVD src_base+24(FP), R1
    MOVD shift+48(FP), R3
    MOVD keep+56(FP), R4
    MVN  R3, R5                   // -(shift+1)
    VDUP R5, V30.S4
    SUB  $1, R5
    VDUP R5, V31.S4
    VDUP R4, V29.D2
    SUB  $8, R2
    ADD  R2<<1, R0, R3            // the last block of dst
    ADD  R2<<3, R1, R4            // and of src
    VLD1 (R3), [V28.H8]
    VAND V29.B16, V28.B16, V28.B16
    CMP  R3, R0
    BHS  decimlast
    VLD1R.P 4(R1), [V0.S4]
    VSSHL V31.S4, V0.S4, V0.S4
decimloop:
    VLD1 (R0), [V7.H8]
    VAND V29.B16, V7.B16, V7.B16
    DECIM2(V1)
    VMOV V4.B16, V0.B16
    VST1.P [V1.H8], 16(R0)
    CMP  R3, R0
    BLO  decimloop
decimlast:
    MOVD R4, R1
    VLD1R.P 4(R1), [V0.S4]
    VSSHL V31.S4, V0.S4, V0.S4
    VMOV V28.B16, V7.B16
    DECIM2(V1)
    VST1 [V1.H8], (R3)
    RET

// The 48 kHz path of celt_preemphasis (celtPreemphasis in celt_encoder.go).
//
// PREEMPH(p, v, out) stores eight outputs at out, v<<12 - (p*coef >> 3): v holds the samples
// and p the ones before them. V16 holds coef. Clobbers V2 to V5.
#define PREEMPH(p, v, out) \
    VSMULL  V16.H4, p.H4, V2.S4 \
    VSMULL2 V16.H8, p.H8, V3.S4 \
    VSSHLL  $12, v.H4, V4.S4 \
    VSSHLL2 $12, v.H8, V5.S4 \
    VSSHR   $3, V2.S4, V2.S4 \
    VSSHR   $3, V3.S4, V3.S4 \
    VSUB    V2.S4, V4.S4, V4.S4 \
    VSUB    V3.S4, V5.S4, V5.S4 \
    VST1    [V4.S4, V5.S4], (out)

// func preemphMonoNEON(out []int32, pcm []int16, coef int)
TEXT ·preemphMonoNEON(SB), NOSPLIT, $0-56
    MOVD out_base+0(FP), R0
    MOVD out_len+8(FP), R2
    MOVD pcm_base+24(FP), R1
    MOVD coef+48(FP), R3
    VDUP R3, V16.H8
    ADD  $2, R1, R4
    SUB  $8, R2
    ADD  R2<<2, R0, R5            // the last block, which may overlap the one before it
    ADD  R2<<1, R1, R6
    ADD  R2<<1, R4, R7
    CMP  R5, R0
    BHS  monolast
monoloop:
    VLD1.P 16(R1), [V0.H8]
    VLD1.P 16(R4), [V1.H8]
    PREEMPH(V0, V1, R0)
    ADD  $32, R0
    CMP  R5, R0
    BLO  monoloop
monolast:
    VLD1 (R6), [V0.H8]
    VLD1 (R7), [V1.H8]
    PREEMPH(V0, V1, R5)
    RET

// The bytes of the first sample of eight pairs.
DATA preemphIdx<>+0x00(SB)/8, $0x0D0C090805040100
DATA preemphIdx<>+0x08(SB)/8, $0x1D1C191815141110
GLOBL preemphIdx<>(SB), RODATA|NOPTR, $16

// func preemphStereoNEON(out []int32, pcm []int16, coef, ch int)
//
// pcm holds pairs; the table picks the samples of channel ch out of eight pairs.
TEXT ·preemphStereoNEON(SB), NOSPLIT, $0-64
    MOVD out_base+0(FP), R0
    MOVD out_len+8(FP), R2
    MOVD pcm_base+24(FP), R1
    MOVD coef+48(FP), R3
    MOVD ch+56(FP), R4
    VDUP R3, V16.H8
    MOVD $preemphIdx<>(SB), R3
    VLD1 (R3), [V17.B16]
    LSL  $1, R4
    VDUP R4, V18.B16
    VADD V18.B16, V17.B16, V17.B16
    SUB  $8, R2
    ADD  R2<<2, R0, R5            // the last block, which may overlap the one before it
    ADD  R2<<2, R1, R6
    CMP  R5, R0
    BHS  stereolast
stereoloop:
    VLD1 (R1), [V0.B16, V1.B16]
    ADD  $4, R1, R4
    VLD1 (R4), [V6.B16, V7.B16]
    VTBL V17.B16, [V0.B16, V1.B16], V0.B16
    VTBL V17.B16, [V6.B16, V7.B16], V1.B16
    PREEMPH(V0, V1, R0)
    ADD  $32, R0
    ADD  $32, R1
    CMP  R5, R0
    BLO  stereoloop
stereolast:
    VLD1 (R6), [V0.B16, V1.B16]
    ADD  $4, R6
    VLD1 (R6), [V6.B16, V7.B16]
    VTBL V17.B16, [V0.B16, V1.B16], V0.B16
    VTBL V17.B16, [V6.B16, V7.B16], V1.B16
    PREEMPH(V0, V1, R5)
    RET

// The windowing and folding of cltMDCTForward (mdct.go).
//
// LDODDR(a, v) puts words 7, 5, 3 and 1 of the eight at a in v. Clobbers V20.
#define LDODDR(a, v) \
    VLD2   (a), [V20.S4, V21.S4] \
    VREV64 V21.S4, V21.S4 \
    VEXT   $8, V21.B16, V21.B16, v.B16

// func mdctFoldNEON(f, in []int32, window []int16, n2 int)
//
// The two windowed ends go by eights; when h is not a multiple of 8, four are left, and one
// more group overlaps the last.
//
// The samples and the window are read at every other place, up from one end and down from
// the other: LD2 separates them, and ST2 interleaves the two sequences of outputs. SQDMULH
// with a window value in the high half is MULT16_32_Q15, truncated.
//
// With h = overlap/2, w = window and k even:
//   f[k]        = in[n2+h+k]*w[h-1-k] + in[n2+h-1-k]*w[h+k]           k < h
//   f[k+1]      = in[h+k]*w[h+k] - in[h-1-k]*w[h-1-k]
//   f[h+k]      = in[n2-1-k], f[h+k+1] = in[overlap+k]                k < n2-overlap
//   f[n2-h+k]   = in[overlap-1-k]*w[overlap-1-k] - in[k]*w[k]         k < h
//   f[n2-h+k+1] = in[n2+k]*w[overlap-1-k] + in[n2+overlap-1-k]*w[k]
TEXT ·mdctFoldNEON(SB), NOSPLIT, $0-80
    MOVD f_base+0(FP), R0
    MOVD in_base+24(FP), R1
    MOVD window_base+48(FP), R2
    MOVD window_len+56(FP), R4      // overlap
    MOVD n2+72(FP), R3
    VEOR V31.B16, V31.B16, V31.B16
    ADD  R4<<1, R1, R5            // in[h]
    SUB  $32, R5, R6
    ADD  R3<<2, R5, R7            // in[n2+h]
    SUB  $32, R7, R8
    ADD  R4, R2, R9               // w[h]
    SUB  $16, R9, R10
    LSR  $1, R4, R11
foldstart:
    VLD2.P 16(R9), [V0.H4, V1.H4]
    VLD2 (R10), [V1.H4, V2.H4]
    VREV64 V2.H4, V1.H4
    VZIP1 V0.H8, V31.H8, V0.H8
    VZIP1 V1.H8, V31.H8, V1.H8
    VLD2.P 32(R7), [V2.S4, V3.S4]
    LDODDR(R8, V3)
    VLD2.P 32(R5), [V4.S4, V5.S4]
    LDODDR(R6, V5)
    WORD $0x4EA1B442 // SQDMULH V2.4S, V2.4S, V1.4S
    WORD $0x4EA0B463 // SQDMULH V3.4S, V3.4S, V0.4S
    WORD $0x4EA0B484 // SQDMULH V4.4S, V4.4S, V0.4S
    WORD $0x4EA1B4A5 // SQDMULH V5.4S, V5.4S, V1.4S
    VADD V3.S4, V2.S4, V16.S4
    VSUB V5.S4, V4.S4, V17.S4
    VST2.P [V16.S4, V17.S4], 32(R0)
    SUB  $32, R8
    SUB  $32, R6
    SUB  $16, R10
    SUBS $8, R11
    BEQ  foldstartdone
    CMP  $4, R11
    BNE  foldstart
    MOVD $8, R11                  // four left: once more, half a group back
    SUB  $8, R9
    ADD  $8, R10
    SUB  $16, R7
    ADD  $16, R8
    SUB  $16, R5
    ADD  $16, R6
    SUB  $16, R0
    B    foldstart
foldstartdone:

    ADD  R4<<2, R1, R5
    SUB  $4, R5                   // in[overlap-1]
    ADD  R3<<2, R1, R6
    SUB  $32, R6                  // in[n2-8]
    SUBS R4, R3, R11
    BEQ  foldend
foldmid:
    VLD1.P 32(R5), [V0.S4, V1.S4]
    VLD1 (R6), [V2.S4, V3.S4]
    SUB  $32, R6
    VEXT $8, V3.B16, V3.B16, V3.B16
    VEXT $8, V2.B16, V2.B16, V2.B16
    VTRN2 V0.S4, V3.S4, V4.S4
    VTRN2 V1.S4, V2.S4, V5.S4
    VST1.P [V4.S4, V5.S4], 32(R0)
    SUBS $8, R11
    BNE  foldmid

foldend:
    ADD  R4<<2, R1, R6            // in[overlap]
    SUB  $32, R6
    ADD  R3<<2, R1, R7            // in[n2]
    ADD  R3<<2, R6, R8            // in[n2+overlap-8]
    ADD  R4<<1, R2, R10
    SUB  $16, R10                 // w[overlap-8]
    LSR  $1, R4, R11
foldtail:
    VLD2.P 16(R2), [V0.H4, V1.H4]
    VLD2 (R10), [V1.H4, V2.H4]
    VREV64 V2.H4, V1.H4
    VZIP1 V0.H8, V31.H8, V0.H8
    VZIP1 V1.H8, V31.H8, V1.H8
    LDODDR(R6, V2)
    VLD2.P 32(R1), [V3.S4, V4.S4]
    VLD2.P 32(R7), [V4.S4, V5.S4]
    LDODDR(R8, V5)
    WORD $0x4EA1B442 // SQDMULH V2.4S, V2.4S, V1.4S
    WORD $0x4EA0B463 // SQDMULH V3.4S, V3.4S, V0.4S
    WORD $0x4EA1B484 // SQDMULH V4.4S, V4.4S, V1.4S
    WORD $0x4EA0B4A5 // SQDMULH V5.4S, V5.4S, V0.4S
    VSUB V3.S4, V2.S4, V16.S4
    VADD V5.S4, V4.S4, V17.S4
    VST2.P [V16.S4, V17.S4], 32(R0)
    SUB  $32, R6
    SUB  $32, R8
    SUB  $16, R10
    SUBS $8, R11
    BEQ  foldtaildone
    CMP  $4, R11
    BNE  foldtail
    MOVD $8, R11
    SUB  $8, R2
    ADD  $8, R10
    SUB  $16, R1
    ADD  $16, R6
    SUB  $16, R7
    ADD  $16, R8
    SUB  $16, R0
    B    foldtail
foldtaildone:
    RET
