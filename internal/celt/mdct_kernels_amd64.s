//go:build amd64

#include "textflag.h"

// Kernels of the MDCT rotations of cltMDCTForward and cltMDCTBackward (mdct.go),
// dispatched by the ...Kernel functions in mdct_kernels_amd64.go. Ported from
// github.com/tphakala/simd 45b9bce (cint), same author.

// MDCT rotations (AVX2). Four columns per pass; the formulas are the loops in mdct.go and
// the preconditions at the declarations in mdct_kernels_amd64.go.
//
// S_MUL(x, c) is int32(x*c >> 15). AVX2 has VPMULDQ (signed 32x32 -> 64 on the even
// lanes) but no 64-bit arithmetic shift, so the products are shifted with VPSRLQ $15:
// result bit i reads product bit i+15 <= 46, a real bit for both kinds of shift, which
// differ only in bits 32 and up, discarded by the int32 store. That is exact, including
// the MinInt32 * MinInt16 = 2^46 product that wraps to MinInt32.
//
// The checks that tie a kernel to its CPU features (asm_check_test.go) do not expand
// macros. Every TEXT here has AVX2 instructions outside the macros; keep it that way.

// SCATTER4 stores the four complex values of Y0 to DX + 8*index, with the next four
// indices at BX. When one of them is not below CX, it leaves through bad before it stores
// anything or moves BX, and done follows from BX. The stores are in the order of the
// columns, so that the last one wins when an index repeats.
#define SCATTER4(bad) \
    MOVWQSX 0(BX), R8            \ // sign-extended: unsigned, a negative index is above CX too
    MOVWQSX 2(BX), R9            \
    MOVWQSX 4(BX), R10           \
    MOVWQSX 6(BX), R11           \
    CMPQ    R8, CX               \
    JAE     bad                  \
    CMPQ    R9, CX               \
    JAE     bad                  \
    CMPQ    R10, CX              \
    JAE     bad                  \
    CMPQ    R11, CX              \
    JAE     bad                  \
    ADDQ    $8, BX               \
    VEXTRACTI128 $1, Y0, X1      \
    VMOVQ   X0, (DX)(R8*8)       \
    VMOVHPS X0, (DX)(R9*8)       \
    VMOVQ   X1, (DX)(R10*8)      \
    VMOVHPS X1, (DX)(R11*8)

// PROD4 forms the S_MUL products of the 4 complex values at src and the twiddles at twp,
// all in the even lanes: rr and ii in the registers given, ri in Y0 and ir in Y2. Clobbers
// Y1 and Y3.
#define PROD4(src, twp, rr, ii) \
    VMOVDQU   src, Y0         \
    VPMOVSXWD twp, Y1         \
    VPSHUFD   $0xF5, Y0, Y2   \
    VPSHUFD   $0xF5, Y1, Y3   \
    VPMULDQ   Y1, Y0, rr      \
    VPMULDQ   Y3, Y2, ii      \
    VPMULDQ   Y3, Y0, Y0      \ // ri
    VPMULDQ   Y1, Y2, Y2      \ // ir
    VPSRLQ    $15, rr, rr     \
    VPSRLQ    $15, ii, ii     \
    VPSRLQ    $15, Y0, Y0     \
    VPSRLQ    $15, Y2, Y2

// func mdctPreRotateAVX2(dst, a []int32, tw, perm []int16, scale int16) (done int, peak int32)
// Both parts of the product stay in the even lanes for the multiply by the scale. Bits 16
// to 47 of that are the result, in the even lane for re and in the odd one for im.
TEXT ·mdctPreRotateAVX2(SB), NOSPLIT, $0-116
    MOVQ dst_base+0(FP), DX
    MOVQ a_base+24(FP), SI
    MOVQ tw_base+48(FP), DI
    MOVQ perm_base+72(FP), BX
    MOVQ perm_len+80(FP), CX
    MOVWLSX scale+96(FP), AX
    VMOVD AX, X15
    VPBROADCASTD X15, Y15
    VPXOR Y14, Y14, Y14
    MOVQ CX, AX
    SHRQ $2, AX

mdctpre_loop:
    PROD4((SI), (DI), Y5, Y6)
    VPSUBD    Y6, Y5, Y5                 // re
    VPADDD    Y2, Y0, Y1                 // im
    VPMULDQ   Y15, Y5, Y0
    VPMULDQ   Y15, Y1, Y1
    VPSRLQ    $16, Y0, Y0
    VPSLLQ    $16, Y1, Y1
    VPBLENDD  $0xAA, Y1, Y0, Y0
    SCATTER4(mdctpre_done)
    VPABSD    Y0, Y2
    VPMAXSD   Y2, Y14, Y14
    ADDQ $32, SI
    ADDQ $16, DI
    DECQ AX
    JNZ  mdctpre_loop

mdctpre_done:
    SUBQ perm_base+72(FP), BX
    SHRQ $1, BX
    MOVQ BX, done+104(FP)
    VEXTRACTI128 $1, Y14, X0
    VPMAXSD X0, X14, X0
    VPSHUFD $0x4E, X0, X1
    VPMAXSD X1, X0, X0
    VPSHUFD $0xB1, X0, X1
    VPMAXSD X1, X0, X0
    VMOVD X0, AX
    MOVL AX, peak+112(FP)
    VZEROUPPER
    RET

// func imdctPreRotateAVX2(dst, a []int32, tw, perm []int16, shift int) (done int)
// The real part a[2k] is in the even lanes of a load from the front. The imaginary part
// a[n-1-2k] gets there when the eight values from the back are reversed.
TEXT ·imdctPreRotateAVX2(SB), NOSPLIT, $0-112
    MOVQ dst_base+0(FP), DX
    MOVQ a_base+24(FP), SI
    MOVQ tw_base+48(FP), DI
    MOVQ perm_base+72(FP), BX
    MOVQ perm_len+80(FP), CX
    MOVQ shift+96(FP), AX
    VMOVQ AX, X15
    MOVQ $0x0001020304050607, AX
    VMOVQ AX, X14
    VPMOVZXBD X14, Y14                   // [7, 6, .., 0]
    LEAQ -32(SI)(CX*8), R12              // the last eight int32 of a
    MOVQ CX, AX
    SHRQ $2, AX

imdctpre_loop:
    VPERMD    (R12), Y14, Y2
    VMOVDQU   (SI), Y4
    VPSLLD    X15, Y4, Y4                // z.r, even lanes
    VPSLLD    X15, Y2, Y2                // z.i, even lanes
    VPMOVSXWD (DI), Y1
    VPSHUFD   $0xF5, Y1, Y3
    VPMULDQ   Y1, Y4, Y0                 // rr
    VPMULDQ   Y3, Y4, Y4                 // ri
    VPMULDQ   Y3, Y2, Y3                 // ii
    VPMULDQ   Y1, Y2, Y2                 // ir
    VPSRLQ    $15, Y0, Y0
    VPSRLQ    $15, Y3, Y3
    VPSLLQ    $17, Y4, Y4
    VPSLLQ    $17, Y2, Y2
    VPSUBD    Y3, Y0, Y0
    VPADDD    Y2, Y4, Y4
    VPBLENDD  $0xAA, Y4, Y0, Y0
    SCATTER4(imdctpre_done)
    ADDQ $32, SI
    SUBQ $32, R12
    ADDQ $16, DI
    DECQ AX
    JNZ  imdctpre_loop

imdctpre_done:
    SUBQ perm_base+72(FP), BX
    SHRQ $1, BX
    MOVQ BX, done+104(FP)
    VZEROUPPER
    RET

// POSTROT4 puts -re w and im w into the even lanes of mre and im, for w = 4 complex
// values at src times the twiddles at twp. Clobbers Y0 to Y3.
#define POSTROT4(src, twp, mre, im) \
    PROD4(src, twp, im, mre)  \
    VPSUBD    im, mre, mre    \ // ii - rr
    VPADDD    Y2, Y0, im

// PSHR8 is the rounding shift of eight values. The bias is in Y14, the shift in X15.
#define PSHR8(r) \
    VPADDD   Y14, r, r        \
    VPSRAD   X15, r, r

// POSTLOOP runs one direction of the post-rotation. A pass takes four columns from each
// end. Y4 = -re w and Y5 = im w are the results of the front ones, Y6 and Y7 those of the
// back ones. FE and BE are the registers among them that go to the even positions of dst,
// FO and BO those that go to the odd ones. Odd positions are mirrored, so FO goes to the
// back of dst and BO to the front: the reversal by Y13 also moves them from the even lanes
// to the odd ones.
#define POSTLOOP(FE, FO, BE, BO, loop, mid) \
    SUBQ $16, AX                    \
    JLT  mid                        \
loop: \
    POSTROT4((SI), (DI), Y4, Y5)    \
    POSTROT4((R9), (R10), Y6, Y7)   \
    VPERMD   BO, Y13, BO            \
    VPERMD   FO, Y13, FO            \
    VPBLENDD $0xAA, BO, FE, FE      \
    VPBLENDD $0xAA, FO, BE, BE      \
    PSHR8(FE)                       \
    PSHR8(BE)                       \
    VMOVDQU  FE, (DX)               \
    VMOVDQU  BE, (R8)               \
    ADDQ $32, DX                    \
    ADDQ $32, SI                    \
    ADDQ $16, DI                    \
    SUBQ $32, R8                    \
    SUBQ $32, R9                    \
    SUBQ $16, R10                   \
    SUBQ $16, AX                    \
    JGE  loop                       \
mid: \
    TESTQ $8, AX                    \ // four columns left in the middle
    JZ   post_done                  \
    POSTROT4((SI), (DI), Y4, Y5)    \
    VPERMD   FO, Y13, FO            \
    VPBLENDD $0xAA, FO, FE, FE      \
    PSHR8(FE)                       \
    VMOVDQU  FE, (DX)               \
    JMP  post_done

// func postRotateAVX2(dst, a []int32, tw []int16, shift int, inverse bool)
TEXT ·postRotateAVX2(SB), NOSPLIT, $0-81
    MOVQ  dst_base+0(FP), DX
    MOVQ  a_base+24(FP), SI
    MOVQ  tw_base+48(FP), DI
    MOVQ  tw_len+56(FP), AX
    MOVQ  shift+72(FP), CX
    MOVBLZX inverse+80(FP), BX
    VMOVQ CX, X15
    MOVL  $1, R8
    SHLL  CX, R8
    SARL  $1, R8                    // int32(1) << shift >> 1, negative for shift 31
    VMOVD R8, X14
    VPBROADCASTD X14, Y14
    MOVQ  $0x0001020304050607, R9
    VMOVQ R9, X13
    VPMOVZXBD X13, Y13              // [7, 6, .., 0]
    LEAQ  -32(DX)(AX*4), R8         // back of dst
    LEAQ  -32(SI)(AX*4), R9         // back of a
    LEAQ  -16(DI)(AX*2), R10        // back of tw
    TESTL BX, BX
    JNE   post_inverse
    POSTLOOP(Y4, Y5, Y6, Y7, post_fwd_loop, post_fwd_mid)

post_inverse:
    POSTLOOP(Y5, Y4, Y7, Y6, post_inv_loop, post_inv_mid)

post_done:
    VZEROUPPER
    RET
