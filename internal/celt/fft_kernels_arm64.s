//go:build arm64

#include "textflag.h"

// Kernels of the FFT stages of opusFFTImpl (kiss_fft.go), dispatched by fftStageKernel
// in fft_kernels_arm64.go. Ported from github.com/tphakala/simd 45b9bce (cint), same
// author.
//
// S_MUL(x, c) is SQDMULH(x, c<<16): the doubled product 2*x*c<<16 has x*c >> 15 in its high
// half, truncated. The instruction saturates for x = MinInt32 and c = -32768 alone, where
// S_MUL wraps, so no twiddle a kernel multiplies by may be -32768. The static tables hold
// none (TestStageTwiddlesPrecomputed).
//
// SQDMULH and SSHR are WORDs: the assembler of Go 1.26 has no mnemonic for them. Each has
// the decoded GNU form in its trailing comment, checked by TestAsmWordEncodings.

// TWMASK puts the mask of QMUL in V29. Clobbers R5.
#define TWMASK \
    MOVD $0xFFFF0000, R5 \
    VDUP R5, V29.S4

// QMUL forms the four S_MUL products of the data V0 (re), V1 (im) and the four twiddles
// loaded to V2 as they lie in memory, re | im<<16 in each word: V4 = rr, V5 = ii, V6 = ri,
// V7 = ir. V29 holds 0xFFFF0000 in each word. Clobbers V2, V3.
#define QMUL \
    VSHL $16, V2.S4, V3.S4 \
    VAND V29.B16, V2.B16, V2.B16 \
    WORD $0x4EA3B404 \ // SQDMULH V4.4S, V0.4S, V3.4S
    WORD $0x4EA2B425 \ // SQDMULH V5.4S, V1.4S, V2.4S
    WORD $0x4EA2B406 \ // SQDMULH V6.4S, V0.4S, V2.4S
    WORD $0x4EA3B427 // SQDMULH V7.4S, V1.4S, V3.4S

#define RE(dst) VSUB V5.S4, V4.S4, dst.S4
#define IM(dst) VADD V7.S4, V6.S4, dst.S4

// FFT stages (NEON). Four complex values per pass, split into a register of real and one
// of imaginary parts by LD2 and joined again by ST2; the formulas are at fftStage in
// kiss_fft.go and the preconditions at the declarations in fft_kernels_arm64.go. There is
// one pointer per run, moved on by the post-increment of the stores (x) and of the loads
// (tw). After a block the pointer of the last run of x is the start of the next block, and
// the pointers into tw are set back to their runs. The constants of the stages are all above -32768.

// CMUL4: re, im = 4 complex at src times the twiddles at twp, twp += 16.
#define CMUL4(src, twp, re, im) \
    VLD2 (src), [V0.S4, V1.S4]      \
    VLD1.P 16(twp), [V2.S4]         \
    QMUL                            \
    RE(re)                          \
    IM(im)

// func butterfly4x1NEON(x []int32)
// One block [a, b, c, d] per pass. With t = [a+c, b+d], u = [a-c, b-d] and v = -u, the
// table lookup gathers [b+d, -j*(b-d)] from t[2], t[3], u[3], v[2].
TEXT ·butterfly4x1NEON(SB), NOSPLIT, $0-24
    MOVD  x_base+0(FP), R0
    MOVD  x_len+8(FP), R1
    VMOVQ $0x0F0E0D0C0B0A0908, $0x2B2A29281F1E1D1C, V16
bf4x1_loop:
    VLD1 (R0), [V0.S4, V1.S4]        // [a, b], [c, d]
    VADD V1.S4, V0.S4, V2.S4         // t
    VSUB V1.S4, V0.S4, V3.S4         // u
    VSUB V0.S4, V1.S4, V4.S4         // v
    VZIP1 V3.D2, V2.D2, V5.D2        // [a+c, a-c]
    VTBL V16.B16, [V2.B16, V3.B16, V4.B16], V6.B16
    VADD V6.S4, V5.S4, V0.S4
    VSUB V6.S4, V5.S4, V1.S4
    VST1.P [V0.S4, V1.S4], 32(R0)
    SUBS $8, R1
    BNE  bf4x1_loop
    RET

// func butterfly2x4NEON(x []int32)
// One block per pass. r and i are the parts of its upper half, and V16 selects the odd
// columns, the ones that are scaled by sqrt(1/2).
TEXT ·butterfly2x4NEON(SB), NOSPLIT, $0-24
    MOVD x_base+0(FP), R0
    MOVD x_len+8(FP), R1
    ADD  R1<<2, R0, R1
    MOVD $0xFFFFFFFF00000000, R2
    VDUP R2, V16.D2
    MOVD $(23170<<16), R2
    VDUP R2, V17.S4
    VEOR V18.B16, V18.B16, V18.B16
bf2x4_loop:
    ADD  $32, R0, R2
    VLD2 (R0), [V0.S4, V1.S4]
    VLD2 (R2), [V2.S4, V3.S4]        // r, i of the upper four
    VADD V3.S4, V2.S4, V4.S4         // r + i
    VSUB V2.S4, V3.S4, V5.S4         // i - r
    VBIT V16.B16, V4.B16, V2.B16     // A = [r0, r1+i1, r2, r3+i3]
    VBIT V16.B16, V5.B16, V3.B16     // B = [i0, i1-r1, i2, i3-r3]
    VSUB V2.S4, V18.S4, V6.S4        // -A
    VMOV V3.D[1], V2.D[1]            // [r0, r1+i1, i2, i3-r3]
    VMOV V6.D[1], V3.D[1]            // [i0, i1-r1, -r2, -(r3+i3)]
    WORD $0x4EB1B444 // SQDMULH V4.4S, V2.4S, V17.4S
    WORD $0x4EB1B465 // SQDMULH V5.4S, V3.4S, V17.4S
    VBIT V16.B16, V4.B16, V2.B16     // t: only the odd columns are scaled
    VBIT V16.B16, V5.B16, V3.B16
    VSUB V2.S4, V0.S4, V6.S4
    VSUB V3.S4, V1.S4, V7.S4
    VADD V2.S4, V0.S4, V4.S4
    VADD V3.S4, V1.S4, V5.S4
    VST2.P [V4.S4, V5.S4], 32(R0)
    VST2.P [V6.S4, V7.S4], 32(R0)
    CMP  R1, R0
    BNE  bf2x4_loop
    RET

// func butterfly3NEON(x []int32, tw []int16, m int)
TEXT ·butterfly3NEON(SB), NOSPLIT, $0-56
    TWMASK
    MOVD x_base+0(FP), R0
    MOVD x_len+8(FP), R1
    MOVD tw_base+24(FP), R2
    MOVD m+48(FP), R3
    ADD  R1<<2, R0, R1
    MOVD $(-28378<<16), R4
    VDUP R4, V16.S4
bf3_block:
    ADD  R3<<3, R0, R7
    ADD  R3<<3, R7, R8
    MOVD R2, R10
    ADD  R3<<2, R2, R11
    LSR  $2, R3, R13
bf3_loop:
    CMUL4(R7, R10, V18, V19)         // s1
    CMUL4(R8, R11, V20, V21)         // s2
    VLD2 (R0), [V0.S4, V1.S4]
    VADD V20.S4, V18.S4, V22.S4      // s3
    VADD V21.S4, V19.S4, V23.S4
    VSUB V20.S4, V18.S4, V4.S4       // s1 - s2
    VSUB V21.S4, V19.S4, V5.S4
    WORD $0x4EB0B484 // SQDMULH V4.4S, V4.4S, V16.4S
    WORD $0x4EB0B4A5 // SQDMULH V5.4S, V5.4S, V16.4S
    WORD $0x4F3F06C6 // SSHR V6.4S, V22.4S, #1
    WORD $0x4F3F06E7 // SSHR V7.4S, V23.4S, #1
    VSUB V6.S4, V0.S4, V6.S4         // h = f0 - s3/2
    VSUB V7.S4, V1.S4, V7.S4
    VADD V22.S4, V0.S4, V0.S4
    VADD V23.S4, V1.S4, V1.S4
    VSUB V5.S4, V6.S4, V2.S4
    VADD V4.S4, V7.S4, V3.S4
    VADD V5.S4, V6.S4, V18.S4
    VSUB V4.S4, V7.S4, V19.S4
    VST2.P [V0.S4, V1.S4], 32(R0)
    VST2.P [V2.S4, V3.S4], 32(R7)
    VST2.P [V18.S4, V19.S4], 32(R8)
    SUBS $1, R13
    BNE  bf3_loop
    MOVD R8, R0
    CMP  R1, R0
    BNE  bf3_block
    RET

// func butterfly4NEON(x []int32, tw []int16, m int)
TEXT ·butterfly4NEON(SB), NOSPLIT, $0-56
    TWMASK
    MOVD x_base+0(FP), R0
    MOVD x_len+8(FP), R1
    MOVD tw_base+24(FP), R2
    MOVD m+48(FP), R3
    ADD  R1<<2, R0, R1
bf4_block:
    ADD  R3<<3, R0, R7
    ADD  R3<<3, R7, R8
    ADD  R3<<3, R8, R9
    MOVD R2, R10
    ADD  R3<<2, R10, R11
    ADD  R3<<2, R11, R12
    LSR  $2, R3, R13
bf4_loop:
    CMUL4(R7, R10, V18, V19)         // s1
    CMUL4(R8, R11, V20, V21)         // s2
    CMUL4(R9, R12, V22, V23)         // s3
    VLD2 (R0), [V0.S4, V1.S4]
    VADD V22.S4, V18.S4, V24.S4      // s1 + s3
    VADD V23.S4, V19.S4, V25.S4
    VSUB V22.S4, V18.S4, V26.S4      // s1 - s3
    VSUB V23.S4, V19.S4, V27.S4
    VSUB V20.S4, V0.S4, V22.S4       // f0 - s2
    VSUB V21.S4, V1.S4, V23.S4
    VADD V20.S4, V0.S4, V0.S4        // f0 + s2
    VADD V21.S4, V1.S4, V1.S4
    VSUB V24.S4, V0.S4, V20.S4       // f2
    VSUB V25.S4, V1.S4, V21.S4
    VADD V24.S4, V0.S4, V0.S4        // f0
    VADD V25.S4, V1.S4, V1.S4
    VADD V27.S4, V22.S4, V2.S4       // f1 = (f0 - s2) - j*(s1 - s3)
    VSUB V26.S4, V23.S4, V3.S4
    VSUB V27.S4, V22.S4, V4.S4       // f3 = (f0 - s2) + j*(s1 - s3)
    VADD V26.S4, V23.S4, V5.S4
    VST2.P [V0.S4, V1.S4], 32(R0)
    VST2.P [V2.S4, V3.S4], 32(R7)
    VST2.P [V20.S4, V21.S4], 32(R8)
    VST2.P [V4.S4, V5.S4], 32(R9)
    SUBS $1, R13
    BNE  bf4_loop
    MOVD R9, R0
    CMP  R1, R0
    BNE  bf4_block
    RET

// func butterfly5NEON(x []int32, tw []int16, m int)
// V16 = [ya.r, yb.r, ya.i, yb.i] << 16. s7, s8, s9 and s10 are the sums and differences of
// the outer runs, named as in kf_bfly5.
TEXT ·butterfly5NEON(SB), NOSPLIT, $0-56
    TWMASK
    MOVD x_base+0(FP), R0
    MOVD x_len+8(FP), R1
    MOVD tw_base+24(FP), R2
    MOVD m+48(FP), R3
    ADD  R1<<2, R0, R1
    VMOVQ $0x98720000278E0000, $0xB4C3000086440000, V16
bf5_block:
    ADD  R3<<3, R0, R6
    ADD  R3<<3, R6, R7
    ADD  R3<<3, R7, R8
    ADD  R3<<3, R8, R9
    MOVD R2, R10
    ADD  R3<<2, R10, R11
    ADD  R3<<2, R11, R12
    ADD  R3<<2, R12, R13
    LSR  $2, R3, R4
bf5_loop:
    CMUL4(R6, R10, V18, V19)         // s1
    CMUL4(R7, R11, V20, V21)         // s2
    CMUL4(R8, R12, V22, V23)         // s3
    CMUL4(R9, R13, V24, V25)         // s4
    VLD2 (R0), [V0.S4, V1.S4]
    VADD V24.S4, V18.S4, V2.S4       // s7 = s1 + s4
    VADD V25.S4, V19.S4, V3.S4
    VSUB V24.S4, V18.S4, V4.S4       // s10 = s1 - s4
    VSUB V25.S4, V19.S4, V5.S4
    VADD V22.S4, V20.S4, V6.S4       // s8 = s2 + s3
    VADD V23.S4, V21.S4, V7.S4
    VSUB V22.S4, V20.S4, V18.S4      // s9 = s2 - s3
    VSUB V23.S4, V21.S4, V19.S4
    WORD $0x4F90C054 // SQDMULH V20.4S, V2.4S, V16.S[0]     s7 * ya.r
    WORD $0x4F90C075 // SQDMULH V21.4S, V3.4S, V16.S[0]
    WORD $0x4FB0C0D6 // SQDMULH V22.4S, V6.4S, V16.S[1]     s8 * yb.r
    WORD $0x4FB0C0F7 // SQDMULH V23.4S, V7.4S, V16.S[1]
    WORD $0x4FB0C058 // SQDMULH V24.4S, V2.4S, V16.S[1]     s7 * yb.r
    WORD $0x4FB0C079 // SQDMULH V25.4S, V3.4S, V16.S[1]
    WORD $0x4F90C0DA // SQDMULH V26.4S, V6.4S, V16.S[0]     s8 * ya.r
    WORD $0x4F90C0FB // SQDMULH V27.4S, V7.4S, V16.S[0]
    VADD V22.S4, V20.S4, V20.S4
    VADD V23.S4, V21.S4, V21.S4
    VADD V26.S4, V24.S4, V24.S4
    VADD V27.S4, V25.S4, V25.S4
    VADD V0.S4, V20.S4, V20.S4       // s5
    VADD V1.S4, V21.S4, V21.S4
    VADD V0.S4, V24.S4, V24.S4       // s11
    VADD V1.S4, V25.S4, V25.S4
    VADD V2.S4, V0.S4, V0.S4
    VADD V3.S4, V1.S4, V1.S4
    VADD V6.S4, V0.S4, V0.S4         // f0
    VADD V7.S4, V1.S4, V1.S4
    WORD $0x4F90C882 // SQDMULH V2.4S, V4.4S, V16.S[2]      s10 * ya.i
    WORD $0x4F90C8A3 // SQDMULH V3.4S, V5.4S, V16.S[2]
    WORD $0x4FB0CA46 // SQDMULH V6.4S, V18.4S, V16.S[3]     s9 * yb.i
    WORD $0x4FB0CA67 // SQDMULH V7.4S, V19.4S, V16.S[3]
    WORD $0x4FB0C884 // SQDMULH V4.4S, V4.4S, V16.S[3]      s10 * yb.i
    WORD $0x4FB0C8A5 // SQDMULH V5.4S, V5.4S, V16.S[3]
    WORD $0x4F90CA52 // SQDMULH V18.4S, V18.4S, V16.S[2]    s9 * ya.i
    WORD $0x4F90CA73 // SQDMULH V19.4S, V19.4S, V16.S[2]
    VADD V6.S4, V2.S4, V2.S4         // G = s10*ya.i + s9*yb.i
    VADD V7.S4, V3.S4, V3.S4
    VSUB V4.S4, V18.S4, V4.S4        // H = s9*ya.i - s10*yb.i
    VSUB V5.S4, V19.S4, V5.S4
    VSUB V3.S4, V20.S4, V6.S4        // f1 = s5 + j*G
    VADD V2.S4, V21.S4, V7.S4
    VADD V3.S4, V20.S4, V22.S4       // f4 = s5 - j*G
    VSUB V2.S4, V21.S4, V23.S4
    VADD V5.S4, V24.S4, V18.S4       // f2 = s11 - j*H
    VSUB V4.S4, V25.S4, V19.S4
    VSUB V5.S4, V24.S4, V20.S4       // f3 = s11 + j*H
    VADD V4.S4, V25.S4, V21.S4
    VST2.P [V0.S4, V1.S4], 32(R0)
    VST2.P [V6.S4, V7.S4], 32(R6)
    VST2.P [V18.S4, V19.S4], 32(R7)
    VST2.P [V20.S4, V21.S4], 32(R8)
    VST2.P [V22.S4, V23.S4], 32(R9)
    SUBS $1, R4
    BNE  bf5_loop
    MOVD R9, R0
    CMP  R1, R0
    BNE  bf5_block
    RET
