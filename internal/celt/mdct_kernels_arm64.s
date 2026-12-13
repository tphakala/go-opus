//go:build arm64

#include "textflag.h"

// Kernels of the MDCT rotations of cltMDCTForward and cltMDCTBackward (mdct.go),
// dispatched by the ...Kernel functions in mdct_kernels_arm64.go. Ported from
// github.com/tphakala/simd 45b9bce (cint), same author.
//
// S_MUL(x, c) is SQDMULH(x, c<<16): the doubled product 2*x*c<<16 has x*c >> 15 in its high
// half, truncated. The instruction saturates for x = MinInt32 and c = -32768 alone, where
// S_MUL wraps, so no twiddle a kernel multiplies by may be -32768. The rotTw tables hold
// none (TestMDCTRotationTwiddlesPrecomputed).
//
// SQDMULH, SSHL, ABS and UMAXV are WORDs: the assembler of Go 1.26 has no mnemonic for
// them. Each has the decoded GNU form in its trailing comment, checked by
// TestAsmWordEncodings.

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


// MDCT rotations (NEON). Four columns per pass; the formulas are the loops in mdct.go and
// the preconditions at the declarations in mdct_kernels_arm64.go.

// SCATTER4 stores the four complex values in V0 (re) and V1 (im) to R0 + 8*index, with the
// next four indices at R3. When one of them is not below R4, it leaves through bad before
// it stores anything or moves R3, and done follows from R3. Each CCMP compares only while
// the indices before it were in range, and sets the carry otherwise. The stores are in the
// order of the columns, so that the last one wins when an index repeats.
#define SCATTER4(bad) \
    MOVH  0(R3), R6                 \ // sign-extended: unsigned, a negative index is above R4 too
    MOVH  2(R3), R7                 \
    MOVH  4(R3), R8                 \
    MOVH  6(R3), R9                 \
    CMP   R4, R6                    \
    CCMP  LO, R7, R4, $2            \
    CCMP  LO, R8, R4, $2            \
    CCMP  LO, R9, R4, $2            \
    BHS   bad                       \
    ADD   $8, R3                    \
    VZIP1 V1.S4, V0.S4, V2.S4       \
    VZIP2 V1.S4, V0.S4, V3.S4       \
    ADD   R7<<3, R0, R7             \
    ADD   R9<<3, R0, R9             \
    FMOVD F2, (R0)(R6<<3)           \
    VST1  V2.D[1], (R7)             \
    FMOVD F3, (R0)(R8<<3)           \
    VST1  V3.D[1], (R9)

// REV4 reverses the four lanes of src into dst.
#define REV4(src, dst) \
    VREV64 src.S4, dst.S4 \
    VEXT $8, dst.B16, dst.B16, dst.B16

// func mdctPreRotateNEON(dst, a []int32, tw, perm []int16, scale int16) (done int, peak int32)
// SQDMULH by scale<<15 is the product by the scale shifted right by 16. It cannot
// saturate, since scale<<15 is at least -2^30.
TEXT ·mdctPreRotateNEON(SB), NOSPLIT, $0-116
    TWMASK
    MOVD dst_base+0(FP), R0
    MOVD a_base+24(FP), R1
    MOVD tw_base+48(FP), R2
    MOVD perm_base+72(FP), R3
    MOVD perm_len+80(FP), R4
    MOVH scale+96(FP), R5
    LSLW $15, R5, R5
    VDUP R5, V30.S4
    VEOR V31.B16, V31.B16, V31.B16
    LSR  $2, R4, R10
mdctpre_loop:
    VLD2.P 32(R1), [V0.S4, V1.S4]
    VLD1.P 16(R2), [V2.S4]
    QMUL
    RE(V0)
    IM(V1)
    WORD $0x4EBEB400 // SQDMULH V0.4S, V0.4S, V30.4S
    WORD $0x4EBEB421 // SQDMULH V1.4S, V1.4S, V30.4S
    SCATTER4(mdctpre_done)
    WORD $0x4EA0B804 // ABS V4.4S, V0.4S
    WORD $0x4EA0B825 // ABS V5.4S, V1.4S
    VUMAX V4.S4, V31.S4, V31.S4
    VUMAX V5.S4, V31.S4, V31.S4
    SUBS $1, R10
    BNE  mdctpre_loop
mdctpre_done:
    MOVD perm_base+72(FP), R5
    SUB  R5, R3
    LSR  $1, R3
    MOVD R3, done+104(FP)
    WORD $0x6EB0ABFF // UMAXV S31, V31.4S
    FMOVS F31, peak+112(FP)
    RET

// func imdctPreRotateNEON(dst, a []int32, tw, perm []int16, shift int) (done int)
TEXT ·imdctPreRotateNEON(SB), NOSPLIT, $0-112
    TWMASK
    MOVD dst_base+0(FP), R0
    MOVD a_base+24(FP), R1
    MOVD tw_base+48(FP), R2
    MOVD perm_base+72(FP), R3
    MOVD perm_len+80(FP), R4
    MOVD shift+96(FP), R5
    VDUP R5, V30.S4
    ADD  R4<<3, R1, R11
    SUB  $32, R11                    // the last eight int32 of a
    LSR  $2, R4, R10
imdctpre_loop:
    VLD2.P 32(R1), [V0.S4, V1.S4]    // V0 = a[2k], a[2k+2], ..
    VLD2 (R11), [V4.S4, V5.S4]       // V5 = .., a[n-3-2k], a[n-1-2k]
    SUB  $32, R11
    REV4(V5, V1)
    WORD $0x4EBE4400 // SSHL V0.4S, V0.4S, V30.4S
    WORD $0x4EBE4421 // SSHL V1.4S, V1.4S, V30.4S
    VLD1.P 16(R2), [V2.S4]
    QMUL
    RE(V0)
    IM(V1)
    SCATTER4(imdctpre_done)
    SUBS $1, R10
    BNE  imdctpre_loop
imdctpre_done:
    MOVD perm_base+72(FP), R5
    SUB  R5, R3
    LSR  $1, R3
    MOVD R3, done+104(FP)
    RET

// POSTROT4 starts the post-rotation of the product w that QMUL left in V4 to V7: it puts
// bias - re w into mre and bias + im w into im, which are V0 and V1 in either order. V0 is
// the result for the even positions of dst and V1 that for the odd ones, shifted already.
// The bias is in V30 and -shift in V31.
#define POSTROT4(mre, im) \
    VSUB V4.S4, V5.S4, mre.S4         \
    VADD V7.S4, V6.S4, im.S4          \
    VADD V30.S4, V0.S4, V0.S4         \
    VADD V30.S4, V1.S4, V1.S4         \
    WORD $0x4EBF4421 // SSHL V1.4S, V1.4S, V31.4S

// POSTLOOP runs one direction of the post-rotation. A pass takes four columns from each
// end. Odd positions are mirrored, so the odd results of the front columns go to the back
// of dst (V20, V21), reversed, and those of the back columns to the front (V18, V19).
#define POSTLOOP(mre, im, loop, mid) \
    SUBS $16, R3                      \
    BLT  mid                          \
loop: \
    VLD2.P 32(R1), [V0.S4, V1.S4]     \
    VLD1.P 16(R2), [V2.S4]            \
    QMUL                              \
    POSTROT4(mre, im)                 \
    WORD $0x4EBF4412                  \ // SSHL V18.4S, V0.4S, V31.4S
    REV4(V1, V21)                     \
    VLD2 (R9), [V0.S4, V1.S4]         \
    VLD1 (R10), [V2.S4]               \
    SUB  $32, R9                      \
    SUB  $16, R10                     \
    QMUL                              \
    POSTROT4(mre, im)                 \
    WORD $0x4EBF4414                  \ // SSHL V20.4S, V0.4S, V31.4S
    REV4(V1, V19)                     \
    VST2.P [V18.S4, V19.S4], 32(R0)   \
    VST2 [V20.S4, V21.S4], (R8)       \
    SUB  $32, R8                      \
    SUBS $16, R3                      \
    BGE  loop                         \
mid: \
    TBZ  $3, R3, post_done            \ // four columns left in the middle
    VLD2 (R1), [V0.S4, V1.S4]         \
    VLD1 (R2), [V2.S4]                \
    QMUL                              \
    POSTROT4(mre, im)                 \
    WORD $0x4EBF4412                  \ // SSHL V18.4S, V0.4S, V31.4S
    REV4(V1, V19)                     \
    VST2 [V18.S4, V19.S4], (R0)       \
    B    post_done

// func postRotateNEON(dst, a []int32, tw []int16, shift int, inverse bool)
TEXT ·postRotateNEON(SB), NOSPLIT, $0-81
    TWMASK
    MOVD  dst_base+0(FP), R0
    MOVD  a_base+24(FP), R1
    MOVD  tw_base+48(FP), R2
    MOVD  tw_len+56(FP), R3
    MOVD  shift+72(FP), R5
    MOVBU inverse+80(FP), R11
    NEG   R5, R6
    VDUP  R6, V31.S4
    MOVD  $1, R7
    LSLW  R5, R7, R7
    ASRW  $1, R7, R7                 // int32(1) << shift >> 1, negative for shift 31
    VDUP  R7, V30.S4
    ADD   R3<<2, R0, R8
    SUB   $32, R8                    // back of dst
    ADD   R3<<2, R1, R9
    SUB   $32, R9                    // back of a
    ADD   R3<<1, R2, R10
    SUB   $16, R10                   // back of tw
    CBNZ  R11, post_inverse
    POSTLOOP(V0, V1, post_fwd_loop, post_fwd_mid)
post_inverse:
    POSTLOOP(V1, V0, post_inv_loop, post_inv_mid)
post_done:
    RET
