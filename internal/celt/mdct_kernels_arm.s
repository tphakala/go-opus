//go:build linux && arm.6

#include "textflag.h"

// Kernels of the MDCT rotations of cltMDCTForward and cltMDCTBackward (mdct.go),
// dispatched by the ...Kernel functions in mdct_kernels_arm.go. Ported from
// github.com/tphakala/simd 45b9bce (cint), same author. mdctFoldARMv6 at the end was
// written here.


// CMUL multiplies R4 (re), R5 (im) by the twiddle pair R6 = br | bi<<16. The product is
// in R7 (re) and R9 (im). Clobbers R4, R5, R8 and R12.
//
// S_MUL(x, c) is bits 15 to 46 of x*c. MULWB and MULWT (SMULWB, SMULWT) return bits 16 to
// 47, so one bit is missing at the bottom. That is bit 15 of the low half of x times c,
// which MULBB and SMULBT compute: a left shift by 17 moves it to the carry, and ADC
// doubles the high part and adds the carry. im adds its two high parts first, then takes
// both bits.
#define CMUL \
	MULWB  R6, R4, R7     \
	MULBB  R6, R4, R8     \
	MULWT  R6, R5, R12    \
	MULWT  R6, R4, R9     \
	MOVW.S R8<<17, R8     \
	ADC    R7, R7         \
	WORD $0xE16806C5      \ // SMULBT R8, R5, R6
	MULAWB R6, R5, R9, R9 \
	WORD $0xE16406C4      \ // SMULBT R4, R4, R6
	MOVW.S R8<<17, R8     \
	ADC    R12, R12       \
	MULBB  R6, R5, R5     \
	SUB    R12, R7        \
	MOVW.S R4<<17, R4     \
	ADC    R9, R9         \
	MOVW.S R5<<17, R5     \
	ADC    $0, R9

// The MDCT rotations, one column per pass; the formulas are the loops in mdct.go and the
// preconditions at the declarations in mdct_kernels_arm.go. Like the FFT stage kernels in
// fft_kernels_arm.s they load and store with MOVW and MOVH alone, so any address will do,
// and have a frame, so that R14 is free. Indices are sign-extended and compared unsigned with the number of columns, which a
// negative one is above too. The pointer into perm is past the index it last read, so it
// goes back by one column for a bad index; the normal exit moves it on first.

// func mdctPreRotateARMv6(dst, a []int32, tw, perm []int16, scale int16) (done int, peak int32)
TEXT ·mdctPreRotateARMv6(SB), NOSPLIT, $4-60
	MOVW dst_base+0(FP), R0
	MOVW a_base+12(FP), R2
	MOVW tw_base+24(FP), R3
	MOVW tw_len+28(FP), R4
	MOVW perm_base+36(FP), R1
	ADD  R4, R1, R5
	MOVW R5, permend-4(SP)  // perm + 2*N bytes
	MOVW $0, R14             // peak
mdctpre_loop:
	MOVW.P 4(R2), R4
	MOVW.P 4(R3), R6
	MOVW.P 4(R2), R5
	CMUL
	MOVH  scale+48(FP), R4
	MOVH.P 2(R1), R8
	MOVW  perm_len+40(FP), R5
	MULWB R4, R7, R7         // re * scale >> 16
	MULWB R4, R9, R9
	CMP   R5, R8             // index against N
	BHS   mdctpre_bad
	ADD   R8<<3, R0, R8
	MOVW  R7, 0(R8)
	CMP   $0, R7
	RSB.LT $0, R7, R7
	MOVW  R9, 4(R8)
	CMP   $0, R9
	RSB.LT $0, R9, R9
	CMP   R14, R7
	MOVW.GT R7, R14
	MOVW  permend-4(SP), R4
	CMP   R14, R9
	MOVW.GT R9, R14
	CMP   R4, R1
	BNE   mdctpre_loop
	ADD   $2, R1
mdctpre_bad:
	MOVW  perm_base+36(FP), R4
	SUB   $2, R1
	SUB   R4, R1
	MOVW  R1>>1, R1
	MOVW  R1, done+52(FP)
	MOVW  R14, peak+56(FP)
	RET

// func imdctPreRotateARMv6(dst, p, q *int32, tw, perm []int16, step, shift int) (done int)
// z = (*p + j*(*q)) << shift, p += step, q -= step; dst[perm[k]] = z*tw[k]
TEXT ·imdctPreRotateARMv6(SB), NOSPLIT, $4-48
	MOVW dst+0(FP), R0
	MOVW p+4(FP), R2
	MOVW q+8(FP), R3
	MOVW tw_base+12(FP), R14
	MOVW tw_len+16(FP), R4
	MOVW perm_base+24(FP), R1
	ADD  R4, R1, R5
	MOVW R5, permend-4(SP)
imdctpre_loop:
	MOVW step+36(FP), R8
	MOVW shift+40(FP), R7
	MOVW 0(R2), R4
	ADD  R8, R2
	MOVW 0(R3), R5
	SUB  R8, R3
	MOVW R4<<R7, R4
	MOVW.P 4(R14), R6
	MOVW R5<<R7, R5
	CMUL
	MOVH.P 2(R1), R8
	MOVW perm_len+28(FP), R5
	MOVW permend-4(SP), R4
	CMP  R5, R8              // index against N
	BHS  imdctpre_bad
	ADD  R8<<3, R0, R8
	MOVW R7, 0(R8)
	MOVW R9, 4(R8)
	CMP  R4, R1
	BNE  imdctpre_loop
	ADD  $2, R1
imdctpre_bad:
	MOVW perm_base+24(FP), R4
	SUB  $2, R1
	SUB  R4, R1
	MOVW R1>>1, R1
	MOVW R1, done+44(FP)
	RET

// func postRotateARMv6(p, q, a *int32, tw []int16, step, shift int)
// w = a[k]*tw[k]; *p = (bias - re w) >> shift, p += step; *q = (bias + im w) >> shift, q -= step
TEXT ·postRotateARMv6(SB), NOSPLIT, $4-32
	MOVW p+0(FP), R0
	MOVW q+4(FP), R1
	MOVW a+8(FP), R2
	MOVW tw_base+12(FP), R3
	MOVW tw_len+16(FP), R4
	MOVW shift+28(FP), R5
	ADD  R4<<1, R3, R4
	MOVW R4, twend-4(SP)
	MOVW $1, R6
	MOVW R6<<R5, R14
	MOVW R14->1, R14        // bias = int32(1)<<shift>>1, negative at shift 31
post_loop:
	MOVW.P 4(R2), R4
	MOVW.P 4(R3), R6
	MOVW.P 4(R2), R5
	CMUL
	MOVW shift+28(FP), R4
	MOVW step+24(FP), R5
	SUB  R7, R14, R7
	ADD  R14, R9
	MOVW twend-4(SP), R6
	MOVW R7->R4, R7
	MOVW R9->R4, R9
	MOVW R7, 0(R0)
	ADD  R5, R0
	MOVW R9, 0(R1)
	SUB  R5, R1
	CMP  R6, R3
	BNE  post_loop
	RET

// SMUL15 sets d = x*w >> 15 for x in xr and w in the low half of wr. Clobbers R11.
#define SMUL15(xr, wr, d) \
	MULBB  xr, wr, R11 \
	MULWB  wr, xr, d \
	MOVW.S R11<<17, R11 \
	ADC    d, d

// func mdctFoldARMv6(f, in []int32, window []int16, n2 int)
// The window, shuffle and fold loops of cltMDCTForward; the contract is at the declaration
// in mdct_kernels_arm.go.
TEXT ·mdctFoldARMv6(SB), NOSPLIT, $12-40
	MOVW f_base+0(FP), R0
	MOVW in_base+12(FP), R1
	MOVW window_base+24(FP), R3
	MOVW window_len+28(FP), R4     // overlap
	MOVW n2+36(FP), R5
	ADD  R4<<1, R1, R2             // xp1 = in + overlap/2 (bytes: overlap*2)
	ADD  R5<<2, R2, R6
	SUB  $4, R6, R6                // xp2 = in + n2 - 1 + overlap/2
	ADD  R4, R3, R7                // wp1 = window + overlap/2 (bytes: overlap)
	SUB  $2, R7, R8                // wp2 = wp1 - 1
	MOVW R5<<2, R9                 // n2 in bytes
	MOVW R4>>2, R12                // overlap/4 passes
	MOVW R12, cnt-4(SP)
fold1:
	MOVH.P 4(R7), R14              // w[wp1]
	MOVH.P -4(R8), R3              // w[wp2]
	MOVW R9<<0(R2), R4             // in[xp1+n2]
	SMUL15(R4, R3, R5)
	MOVW (R6), R4                  // in[xp2]
	SMUL15(R4, R14, R1)
	ADD  R1, R5
	MOVW.P R5, 4(R0)
	MOVW.P 8(R2), R4               // in[xp1]
	SMUL15(R4, R14, R5)
	SUB  R9, R6, R4
	MOVW (R4), R4                  // in[xp2-n2]
	SMUL15(R4, R3, R1)
	SUB  R1, R5
	SUB  $8, R6
	MOVW.P R5, 4(R0)
	SUB.S $1, R12
	BGT  fold1

	MOVW cnt-4(SP), R12
	MOVW R9>>3, R1                 // n2/2 pairs in all
	SUB  R12<<1, R1
	SUB.S $2, R1
	BLT  copy_tail
copy2:
	MOVW.P -8(R6), R3
	MOVW.P 8(R2), R4
	MOVW.P -8(R6), R5
	MOVW.P 8(R2), R7
	SUB.S $2, R1
	MOVM.IA.W [R3, R4, R5, R7], (R0)
	BGE  copy2
copy_tail:
	CMN  $1, R1
	BNE  fold3_init
	MOVW.P -8(R6), R3
	MOVW.P 8(R2), R4
	MOVM.IA.W [R3, R4], (R0)
fold3_init:
	MOVW window_base+24(FP), R7    // wp1
	MOVW window_len+28(FP), R4
	ADD  R4<<1, R7, R8
	SUB  $2, R8                    // wp2
fold3:
	MOVH.P 4(R7), R14              // w[wp1]
	MOVH.P -4(R8), R3              // w[wp2]
	SUB  R9, R2, R4
	MOVW (R4), R4                  // in[xp1-n2]
	SMUL15(R4, R14, R5)
	MOVW (R6), R4                  // in[xp2]
	SMUL15(R4, R3, R1)
	SUB  R5, R1, R5
	MOVW.P R5, 4(R0)
	MOVW.P 8(R2), R4               // in[xp1]
	SMUL15(R4, R3, R5)
	MOVW R9<<0(R6), R4             // in[xp2+n2]
	SMUL15(R4, R14, R1)
	ADD  R1, R5
	SUB  $8, R6
	MOVW.P R5, 4(R0)
	SUB.S $1, R12
	BGT  fold3
	RET
