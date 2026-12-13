//go:build amd64

#include "textflag.h"

// Kernels of the FFT stages of opusFFTImpl (kiss_fft.go), dispatched by fftStageKernel
// in fft_kernels_amd64.go. Ported from github.com/tphakala/simd 45b9bce (cint), same
// author.

// FFT stages (AVX2). Four complex values per pass in one register, still interleaved; the
// formulas are at fftStage in kiss_fft.go and the preconditions at the declarations in
// fft_kernels_amd64.go. j*z swaps the two parts of z and flips one sign, so a +- j*z is
// one add and one subtract of the swapped value with the lanes blended ($0xAA picks the
// imaginary ones).
//
// The checks that tie a kernel to its CPU features (asm_check_test.go) do not expand
// macros. Every TEXT here has AVX2 instructions outside the macros; keep it that way.

// CMUL4 multiplies 4 interleaved complex values at src by the twiddles at twp into R.
// Clobbers Y0 to Y3.
//
// The products are formed in the even lanes: real data in Y0, imaginary in Y2, and the
// same for the twiddles in Y1 and Y3. rr and ii are shifted right by 15, which leaves S_MUL
// in the even lanes, and ri and ir left by 17, which leaves it in the odd ones: both shifts
// put bits 15 to 46 of the product in the lane. What is in the other lanes is blended away.
#define CMUL4(src, twp, R) \
    VMOVDQU   src, Y0         \
    VPMOVSXWD twp, Y1         \
    VPSHUFD   $0xF5, Y0, Y2   \
    VPSHUFD   $0xF5, Y1, Y3   \
    VPMULDQ   Y1, Y0, R       \ // rr
    VPMULDQ   Y3, Y0, Y0      \ // ri
    VPMULDQ   Y3, Y2, Y3      \ // ii
    VPMULDQ   Y1, Y2, Y2      \ // ir
    VPSRLQ    $15, R, R       \
    VPSRLQ    $15, Y3, Y3     \
    VPSLLQ    $17, Y0, Y0     \
    VPSLLQ    $17, Y2, Y2     \
    VPSUBD    Y3, R, R        \
    VPADDD    Y2, Y0, Y0      \
    VPBLENDD  $0xAA, Y0, R, R

// CROSS stores base - j*q to P and base + j*q to M, where q comes with its real and
// imaginary part swapped. Clobbers Y0 to Y3; base and q may be any of them but Y0, and q
// not Y1 either.
#define CROSS(base, q, P, M) \
    VPADDD   q, base, Y0         \
    VPSUBD   q, base, Y1         \
    VPBLENDD $0xAA, Y1, Y0, Y2   \
    VPBLENDD $0xAA, Y0, Y1, Y3   \
    VMOVDQU  Y2, P               \
    VMOVDQU  Y3, M

// func butterfly4x1AVX2(x []int32)
// Two blocks [a, b, c, d] per pass, one in each 128-bit half, and the same instructions on
// XMM for an odd last block.
TEXT ·butterfly4x1AVX2(SB), NOSPLIT, $0-24
    MOVQ x_base+0(FP), DI
    MOVQ x_len+8(FP), CX
    SUBQ $16, CX
    JLT  bf4x1_one

bf4x1_loop2:
    VMOVDQU    (DI), Y0             // [a, b | c, d]
    VMOVDQU    32(DI), Y1
    VPERM2I128 $0x20, Y1, Y0, Y2    // [a, b | a', b']
    VPERM2I128 $0x31, Y1, Y0, Y3    // [c, d | c', d']
    VPADDD     Y3, Y2, Y4           // [a+c, b+d]
    VPSUBD     Y3, Y2, Y5           // [a-c, b-d]
    VPUNPCKLQDQ Y5, Y4, Y0          // [a+c, a-c]
    VPUNPCKHQDQ Y5, Y4, Y1          // [b+d, b-d]
    VPSHUFD    $0xB4, Y1, Y1        // [b+d, swapped b-d]
    VPADDD     Y1, Y0, Y2
    VPSUBD     Y1, Y0, Y3
    VPBLENDD   $0x88, Y3, Y2, Y0    // [out0, out1]
    VPBLENDD   $0x88, Y2, Y3, Y1    // [out2, out3]
    VPERM2I128 $0x20, Y1, Y0, Y2
    VPERM2I128 $0x31, Y1, Y0, Y3
    VMOVDQU    Y2, (DI)
    VMOVDQU    Y3, 32(DI)
    ADDQ       $64, DI
    SUBQ       $16, CX
    JGE        bf4x1_loop2

bf4x1_one:
    TESTQ $8, CX
    JZ    bf4x1_done
    VMOVDQU    (DI), X2
    VMOVDQU    16(DI), X3
    VPADDD     X3, X2, X4
    VPSUBD     X3, X2, X5
    VPUNPCKLQDQ X5, X4, X0
    VPUNPCKHQDQ X5, X4, X1
    VPSHUFD    $0xB4, X1, X1
    VPADDD     X1, X0, X2
    VPSUBD     X1, X0, X3
    VPBLENDD   $0x8, X3, X2, X0
    VPBLENDD   $0x8, X2, X3, X1
    VMOVDQU    X0, (DI)
    VMOVDQU    X1, 16(DI)

bf4x1_done:
    VZEROUPPER
    RET

// func butterfly2x4AVX2(x []int32)
// One block per pass. v is the upper half of the block and t is v times the eighth roots.
TEXT ·butterfly2x4AVX2(SB), NOSPLIT, $0-24
    MOVQ x_base+0(FP), DI
    MOVQ x_len+8(FP), CX
    MOVL $23170, AX
    VMOVD AX, X14
    VPBROADCASTD X14, Y14         // sqrt(1/2)
    MOVQ $0xFFFFFFFF00000001, AX
    VMOVQ AX, X15
    VPBROADCASTQ X15, Y15

bf2x4_loop:
    VMOVDQU  (DI), Y0
    VMOVDQU  32(DI), Y1             // v
    VPSHUFD  $0xB1, Y1, Y2
    VPSIGND  Y15, Y2, Y2            // -j*v = [i, -r]
    VPADDD   Y1, Y2, Y3             // -j*v + v, column 1 before the scale
    VPSUBD   Y1, Y2, Y4             // -j*v - v, column 3
    VPBLENDD $0xF0, Y4, Y3, Y3
    VPBLENDD $0xF0, Y2, Y1, Y1      // [v0, . | -j*v2, .]
    VPSHUFD  $0xFA, Y3, Y3          // the upper complex of each half to the even lanes
    VPMULDQ  Y14, Y3, Y3
    VPSRLQ   $15, Y3, Y3
    VPSHUFD  $0x80, Y3, Y3
    VPBLENDD $0xCC, Y3, Y1, Y1      // t
    VPADDD   Y1, Y0, Y2
    VPSUBD   Y1, Y0, Y3
    VMOVDQU  Y2, (DI)
    VMOVDQU  Y3, 32(DI)
    ADDQ     $64, DI
    SUBQ     $16, CX
    JNE      bf2x4_loop
    VZEROUPPER
    RET

// func butterfly3AVX2(x []int32, tw []int16, m int)
// DI and SI run through run 0 of x and of tw. A run of x has 8m bytes and one of tw 4m, so
// with R8 = 4m the runs of x are R8*2 apart. The other two general stages do the same.
TEXT ·butterfly3AVX2(SB), NOSPLIT, $0-56
    MOVQ x_base+0(FP), DI
    MOVQ x_len+8(FP), DX
    MOVQ tw_base+24(FP), BX
    MOVQ m+48(FP), R8
    LEAQ (DI)(DX*4), DX             // end of x
    SHLQ $2, R8                     // bytes of one run of tw
    LEAQ (BX)(R8*1), R10            // end of the first run
    MOVL $-28378, AX
    VMOVD AX, X15
    VPBROADCASTD X15, Y15

bf3_block:
    MOVQ BX, SI

bf3_loop:
    CMUL4((DI)(R8*2), (SI), Y4)          // s1
    CMUL4((DI)(R8*4), (SI)(R8*1), Y5)    // s2
    VMOVDQU  (DI), Y0
    VPADDD   Y5, Y4, Y6                  // s3
    VPSUBD   Y5, Y4, Y7                  // s1 - s2
    VPSRAD   $1, Y6, Y1
    VPSUBD   Y1, Y0, Y1                  // h = f0 - s3/2
    VPADDD   Y6, Y0, Y0
    VMOVDQU  Y0, (DI)
    VPSHUFD  $0xF5, Y7, Y2
    VPMULDQ  Y15, Y7, Y7
    VPMULDQ  Y15, Y2, Y2
    VPSLLQ   $17, Y7, Y7
    VPSRLQ   $15, Y2, Y2
    VPBLENDD $0xAA, Y7, Y2, Y2           // d = S_MUL(s1 - s2, -28378), parts swapped
    CROSS(Y1, Y2, (DI)(R8*4), (DI)(R8*2))  // f2 = h - j*d, f1 = h + j*d
    ADDQ     $32, DI
    ADDQ     $16, SI
    CMPQ     SI, R10
    JNE      bf3_loop
    LEAQ     (DI)(R8*4), DI
    CMPQ     DI, DX
    JNE      bf3_block
    VZEROUPPER
    RET

// func butterfly4AVX2(x []int32, tw []int16, m int)
TEXT ·butterfly4AVX2(SB), NOSPLIT, $0-56
    MOVQ x_base+0(FP), DI
    MOVQ x_len+8(FP), DX
    MOVQ tw_base+24(FP), BX
    MOVQ m+48(FP), R8
    LEAQ (DI)(DX*4), DX
    SHLQ $2, R8
    LEAQ (BX)(R8*1), R10
    LEAQ (R8)(R8*2), R9                  // 3 runs of tw

bf4_block:
    MOVQ BX, SI

bf4_loop:
    CMUL4((DI)(R8*2), (SI), Y4)          // s1
    CMUL4((DI)(R8*4), (SI)(R8*1), Y5)    // s2
    CMUL4((DI)(R9*2), (SI)(R8*2), Y6)    // s3
    VMOVDQU  (DI), Y0
    VPSUBD   Y5, Y0, Y1                  // f0 - s2
    VPADDD   Y5, Y0, Y0                  // f0 + s2
    VPADDD   Y6, Y4, Y2                  // s1 + s3
    VPSUBD   Y6, Y4, Y3                  // s1 - s3
    VPSHUFD  $0xB1, Y3, Y3
    VPADDD   Y2, Y0, Y4                  // f0
    VPSUBD   Y2, Y0, Y5                  // f2
    VMOVDQU  Y4, (DI)
    VMOVDQU  Y5, (DI)(R8*4)
    CROSS(Y1, Y3, (DI)(R8*2), (DI)(R9*2))  // f1 and f3 = (f0 - s2) -+ j*(s1 - s3)
    ADDQ     $32, DI
    ADDQ     $16, SI
    CMPQ     SI, R10
    JNE      bf4_loop
    LEAQ     (DI)(R9*2), DI
    CMPQ     DI, DX
    JNE      bf4_block
    VZEROUPPER
    RET

// SCALE2 computes D = S_MUL(A, ka) OP S_MUL(B, kb) for every int32 lane. AH and BH hold
// the odd lanes of A and B moved to the even ones. With A, AH and B, BH exchanged the
// real and the imaginary part of the result trade places. Clobbers Y0..Y2.
#define SCALE2(OP, A, AH, ka, B, BH, kb, D) \
    VPMULDQ  ka, A, D       \
    VPMULDQ  kb, B, Y0      \
    VPMULDQ  ka, AH, Y1     \
    VPMULDQ  kb, BH, Y2     \
    VPSRLQ   $15, D, D      \
    VPSRLQ   $15, Y0, Y0    \
    VPSLLQ   $17, Y1, Y1    \
    VPSLLQ   $17, Y2, Y2    \
    OP       Y0, D, D       \
    OP       Y2, Y1, Y1     \
    VPBLENDD $0xAA, Y1, D, D

// SCALEHI does the same for a sum of two products and constants shifted left by 17, where
// the high half of a product is the S_MUL and no shift is needed. yb.r<<17 does not fit an
// int32, so its constant is 2^32 too large and the caller subtracts the value it scaled.
// Clobbers Y0 to Y2.
#define SCALEHI(A, AH, ka, B, BH, kb, D) \
    VPMULDQ  ka, A, D       \
    VPMULDQ  kb, B, Y0      \
    VPMULDQ  ka, AH, Y1     \
    VPMULDQ  kb, BH, Y2     \
    VPADDD   Y0, D, D       \
    VPADDD   Y2, Y1, Y1     \
    VPSRLQ   $32, D, D      \
    VPBLENDD $0xAA, Y1, D, D

// func butterfly5AVX2(x []int32, tw []int16, m int)
// Y12 to Y15 hold ya.r<<17, yb.r<<17, ya.i and yb.i. s7, s8, s9 and s10 are the sums and
// differences of the outer runs, named as in kf_bfly5.
TEXT ·butterfly5AVX2(SB), NOSPLIT, $0-56
    MOVQ x_base+0(FP), DI
    MOVQ x_len+8(FP), DX
    MOVQ tw_base+24(FP), BX
    MOVQ m+48(FP), R8
    LEAQ (DI)(DX*4), DX
    SHLQ $2, R8
    LEAQ (BX)(R8*1), R10
    LEAQ (R8)(R8*2), R9
    MOVL $0x4F1C0000, AX                 // ya.r<<17
    VMOVD AX, X12
    VPBROADCASTD X12, Y12
    MOVL $0x30E40000, AX                 // yb.r<<17 + 2^32
    VMOVD AX, X13
    VPBROADCASTD X13, Y13
    MOVL $-31164, AX
    VMOVD AX, X14
    VPBROADCASTD X14, Y14
    MOVL $-19261, AX
    VMOVD AX, X15
    VPBROADCASTD X15, Y15

bf5_block:
    MOVQ BX, SI

bf5_loop:
    CMUL4((DI)(R8*2), (SI), Y4)          // s1
    CMUL4((DI)(R8*4), (SI)(R8*1), Y5)    // s2
    CMUL4((DI)(R9*2), (SI)(R8*2), Y6)    // s3
    CMUL4((DI)(R8*8), (SI)(R9*1), Y7)    // s4
    VPADDD   Y7, Y4, Y8                  // s7 = s1 + s4
    VPSUBD   Y7, Y4, Y4                  // s10 = s1 - s4
    VPADDD   Y6, Y5, Y9                  // s8 = s2 + s3
    VPSUBD   Y6, Y5, Y5                  // s9 = s2 - s3
    VPSHUFD  $0xF5, Y8, Y10
    VPSHUFD  $0xF5, Y9, Y11
    VMOVDQU  (DI), Y3
    SCALEHI(Y8, Y10, Y12, Y9, Y11, Y13, Y6)
    VPSUBD   Y9, Y6, Y6                  // s7*ya.r + s8*yb.r
    SCALEHI(Y8, Y10, Y13, Y9, Y11, Y12, Y7)
    VPSUBD   Y8, Y7, Y7                  // s7*yb.r + s8*ya.r
    VPADDD   Y3, Y6, Y6                  // s5 = f0 + s7*ya.r + s8*yb.r
    VPADDD   Y3, Y7, Y7                  // s11 = f0 + s7*yb.r + s8*ya.r
    VPADDD   Y8, Y3, Y3
    VPADDD   Y9, Y3, Y3
    VMOVDQU  Y3, (DI)
    VPSHUFD  $0xF5, Y4, Y10
    VPSHUFD  $0xF5, Y5, Y11
    SCALE2(VPADDD, Y10, Y4, Y14, Y11, Y5, Y15, Y8)  // G = s10*ya.i + s9*yb.i, swapped
    SCALE2(VPSUBD, Y11, Y5, Y14, Y10, Y4, Y15, Y9)  // H = s9*ya.i - s10*yb.i, swapped
    CROSS(Y6, Y8, (DI)(R8*8), (DI)(R8*2))           // f4, f1
    CROSS(Y7, Y9, (DI)(R8*4), (DI)(R9*2))           // f2, f3
    ADDQ     $32, DI
    ADDQ     $16, SI
    CMPQ     SI, R10
    JNE      bf5_loop
    LEAQ     (DI)(R8*8), DI
    CMPQ     DI, DX
    JNE      bf5_block
    VZEROUPPER
    RET
