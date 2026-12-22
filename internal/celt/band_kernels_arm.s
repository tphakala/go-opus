//go:build linux && arm.6

#include "textflag.h"

// ARMv6 kernels of the encoder functions that run once per band, dispatched from bands.go,
// vq.go and cwrs.go. Between two calls of any of them the encoder runs more code than the
// 16 KB instruction cache of an ARM1176 holds, so most calls start with cold code. That is
// why each kernel is a whole function, why the loops are not unrolled (the position search
// takes two elements per pass), and why the arithmetic they share is in subroutines: 32
// bytes less code are worth more than a few cycles per element on bands of 8 to 24 bins.
//
// The subroutines (the <> symbols) take and return registers as each one says and are only
// called from this file. The operand ranges are at the declarations in band_kernels_arm.go.

// celtRcp<> computes the 16-bit reciprocal inside celt_rcp for R4 > 0: R5 is
// celt_rcp_norm16 of R4 with its leading one shifted out, and R3 = 31 - ilog2(R4).
// Clobbers R4 and R6.
TEXT celtRcp<>(SB), NOSPLIT, $0-0
	CLZ   R4, R3
	MOVW  R4<<R3, R4
	MOVW  R4>>16, R4
	SUB   $32768, R4              // n
	MOVW  $15420, R6
	MUL   R4, R6, R6
	MOVW  $30840, R5
	RSB   $0, R6
	ADD   R6->15, R5              // r = 30840 - 15420*n
	MULBB R5, R4, R6
	MOVW  R6->15, R6
	ADD   R5, R6
	SUB   $32768, R6
	MULBB R5, R6, R6
	SUB   R6->15, R5              // r -= r*(r*n + r-1)
	MULBB R5, R4, R6
	MOVW  R6->15, R6
	ADD   R5, R6
	SUB   $32768, R6
	MULBB R5, R6, R6
	SUB   R6->15, R5
	SUB   $1, R5
	RET

// celtSqrt32<> is celt_sqrt32: R0 = sqrt(R0) for R0 >= 0. Clobbers R1 to R5.
TEXT celtSqrt32<>(SB), NOSPLIT, $0-0
	CMP   $0, R0
	BEQ   sqrt_ret
	CMP   $0x40000000, R0
	BGE   sqrt_max
	CLZ   R0, R1
	RSB   $31, R1
	MOVW  R1>>1, R1               // k = ilog2(x) >> 1
	MOVW  R1<<1, R2
	RSB   $29, R2
	MOVW  R0<<R2, R0              // x is now in [2^29, 2^31)

	// r = celt_rsqrt_norm(x >> 15)
	MOVW  R0>>15, R2
	SUB   $32768, R2              // n
	MOVW  $6713, R3
	MULBB R2, R3, R3
	MOVW  $13490, R4
	RSB   R3->15, R4, R3
	MULBB R2, R3, R3
	MOVW  $23557, R4
	ADD   R3->15, R4, R3
	MULBB R3, R3, R4
	MOVW  R4>>15, R4              // r2 = r*r
	MULBB R4, R2, R5
	ADD   R5->15, R4
	SUB   $16384, R4
	MOVW  R4<<1, R4               // y
	MOVW  $12288, R5
	MULBB R4, R5, R5
	MOVW  R5->15, R5
	SUB   $16384, R5
	MULBB R4, R5, R5
	MOVW  R5->15, R5
	MULBB R3, R5, R5
	ADD   R5->15, R3              // r, Q14

	// celt_rsqrt_norm32. Its r is r<<15 here, which turns its products into r*r >> 2,
	// x*tmp >> 31 and r*d >> 16.
	MULBB R3, R3, R4
	MOVW  R4>>2, R4
	MOVW  R4<<1, R4
	MMUL  R0, R4, R4
	RSB   $201326592, R4
	MULWB R3, R4, R4
	MOVW  R4<<4, R4

	MULL  R4, R0, (R5, R4)
	ADD.S R4, R4
	ADC   R5, R5, R0              // x*rsqrt(x) >> 31
	SUB.S $12, R1
	MOVW.GE R0<<R1, R0
	BGE   sqrt_ret
	RSB   $0, R1
	MOVW  $1, R2
	MOVW  R2<<R1, R2
	ADD   R2>>1, R0
	MOVW  R0->R1, R0

sqrt_ret:
	RET

sqrt_max:
	MVN   $0x80000000, R0
	RET

// celtNorm<> is R0 = celt_sqrt32(sum of x*x >> 20) over the R7 >= 1 values at R6.
// Clobbers R1 to R7.
TEXT celtNorm<>(SB), NOSPLIT, $0-0
	MOVW $0, R0
	MOVW $0, R1

norm_loop:
	MOVW.P 4(R6), R2
	SUB.S  $1, R7
	MULAL  R2, R2, (R1, R0)
	BGT    norm_loop
	MOVW   R0>>20, R0
	ORR    R1<<12, R0
	B      celtSqrt32<>(SB)

// func bandEnergiesARMv6(x, bandE *int32, eBands, logN *int16, end, lm int)
TEXT ·bandEnergiesARMv6(SB), NOSPLIT, $12-24
	MOVW x+0(FP), R6
	MOVW bandE+4(FP), R9
	MOVW eBands+8(FP), R7
	MOVW logN+12(FP), R8
	MOVW end+16(FP), R11
	MOVW lm+20(FP), R12

energies_band:
	MOVH.P 2(R7), R0
	MOVH   (R7), R1
	SUB    R0, R1
	MOVW   R1<<R12, R1            // samples in this band
	MOVW   $0, R2                 // maxval
	MOVW   R6, R3
	MOVW   R1, R4

energies_peak:
	MOVW.P  4(R3), R0
	CMP     $0, R0
	RSB.LT  $0, R0
	CMP     R2, R0
	MOVW.GT R0, R2
	SUB.S   $1, R4
	BGT     energies_peak

	MOVH.P  2(R8), R4
	MOVW    $1, R0                // EPSILON, for a band of zeros
	CMP     $0, R2
	MOVW.LE R3, R6
	BLE     energies_store
	ADD     $7, R4
	MOVW    R4->3, R4
	ADD     R12, R4
	ADD     $1, R4
	MOVW    R4>>1, R4
	ADD     R2>>14, R2, R5
	ADD     $1, R5
	CLZ     R5, R5
	SUB     $1, R5                // 30 - ilog2(maxval + (maxval>>14) + 1)
	SUB.S   R4, R5
	MOVW.LT $0, R5                // shift
	MOVW    $0, R4                // sum

energies_sum:
	MOVW.P 4(R6), R0
	SUB    $1, R1
	MOVW   R0<<R5, R0
	MULL   R0, R0, (R3, R14)
	ADD.S  R14, R14
	ADC    R3<<1, R4              // sum += x*x >> 31
	CMP    $0, R1
	BGT    energies_sum

	MOVW    R2, maxval-4(SP)
	MOVW    R5, shift-8(SP)
	MOVW    R4->1, R0
	BL      celtSqrt32<>(SB)
	MOVW    shift-8(SP), R5
	MOVW    maxval-4(SP), R2
	MOVW    $1, R3
	MOVW    R3<<R5, R3
	ADD     R3>>1, R0
	MOVW    R0->R5, R0
	CMP     R2, R0
	MOVW.LT R2, R0

energies_store:
	MOVW.P R0, 4(R9)
	SUB.S  $1, R11
	BGT    energies_band
	RET

// The coefficients of celt_atan_norm, highest power first.
DATA atanCoef<>+0(SB)/4, $-598602432
DATA atanCoef<>+4(SB)/4, $1583306112
DATA atanCoef<>+8(SB)/4, $-1985085440
DATA atanCoef<>+12(SB)/4, $1682636672
DATA atanCoef<>+16(SB)/4, $-1200579328
DATA atanCoef<>+20(SB)/4, $857391616
DATA atanCoef<>+24(SB)/4, $-715791936
GLOBL atanCoef<>(SB), RODATA|NOPTR, $28

// func stereoIthetaARMv6(x, y *int32, n int) int32
TEXT ·stereoIthetaARMv6(SB), NOSPLIT, $4-16
	MOVW x+0(FP), R6
	MOVW n+8(FP), R7
	BL   celtNorm<>(SB)
	MOVW R0, R8                   // mid
	MOVW y+4(FP), R6
	MOVW n+8(FP), R7
	BL   celtNorm<>(SB)           // R0 = side

	// celt_atan2p_norm: a is the smaller of the two and b the larger, and R9 is set when
	// the angle is 1 - atan(a/b).
	MOVW    $0, R9
	CMP     R8, R0
	MOVW.LT R0, R1
	MOVW.LT R8, R2
	MOVW.GE R8, R1
	MOVW.GE R0, R2
	MOVW.GE $1, R9
	CMP     $0, R2
	BEQ     itheta_store

	// frac_div32(a, b), after a shift that puts the leading one of b at bit 29
	CLZ     R2, R3
	SUB.S   $2, R3
	MOVW.GE R1<<R3, R1
	MOVW.GE R2<<R3, R2
	MOVW.LT R1>>1, R1
	MOVW.LT R2>>1, R2
	ADD     $32768, R2, R4
	MOVW    R4>>16, R4
	BL      celtRcp<>(SB)
	SUB     $15, R3
	MOVW    R5<<R3, R5
	ADD     $4, R5
	MOVW    R5>>3, R5             // rcp
	MOVW    R1<<1, R4
	MULWB   R5, R4, R4            // result = rcp*a >> 15
	ADD     $2, R1
	MOVW    R1>>2, R1
	MOVW    R2<<1, R2
	MMUL    R4, R2, R2
	SUB     R2, R1
	MOVW    R1<<1, R1             // 2*rem
	MULWB   R5, R1, R1
	ADD     R1<<2, R4
	CMP     $0x20000000, R4
	MOVW.LT R4<<2, R4
	MVN.GE  $0x80000000, R4
	MOVW    R4->1, R4             // x, Q30

	// celt_atan_norm(x)
	MOVW R4<<1, R5
	MMUL R5, R5, R3
	MOVW R3<<1, R3                // 2*x*x
	MOVW $atanCoef<>(SB), R1
	MOVW $0, R2
	MOVW $7, R6

itheta_poly:
	MOVW.P 4(R1), R7
	SUB.S  $1, R6
	ADD    R7, R2
	MMUL   R3, R2, R2
	BGT    itheta_poly

	MOVW   R2<<1, R2
	MMUL   R5, R2, R2
	ADD    R4, R2
	MOVW   $-1560706194, R3       // 2*atanTwoOverPi - 1<<32
	MMULA  R3, R2, R2, R2         // atanTwoOverPi*x >> 31
	CMP    $0, R9
	RSB.NE $0x40000000, R2

itheta_store:
	MOVW R2, ret+12(FP)
	RET

// func opPvqSearchARMv6(x, iy, w *int32, k, n int) (yy int32)
//
// w[j] is |x[j]|<<16 | y[j], where y[j] is twice the pulses at j. iy holds the scaled input
// with its sign until the pulses replace it. The position search keeps each candidate as
// Ryy<<16 | Rxy, and the best one with the halves swapped, so that one SMUSD gives
// Rxy*bestDen - Ryy*bestNum: positive when the candidate wins, 0 for a tie, which keeps the
// earlier one as the C does. Rxy is the high half of (w>>rshift) + (xy<<(16-rshift)): the
// y in the low half of w is below 1<<(16-rshift) after the shift, so nothing carries.
TEXT ·opPvqSearchARMv6(SB), NOSPLIT, $16-24
	MOVW x+0(FP), R0
	MOVW n+16(FP), R1
	MOVW $0, R4
	MOVW $0, R5
	MOVW R1, R2

pvq_energy:
	MOVW.P 4(R0), R3
	SUB.S  $1, R2
	MULAL  R3, R3, (R5, R4)
	BGT    pvq_energy

	MOVW    R4>>20, R4
	ORR     R5<<12, R4
	ADD     $1, R4
	CLZ     R4, R4
	RSB     $32, R4
	MOVW    R4>>1, R4
	SUB.S   $4, R4
	MOVW.LT $0, R4                // shift
	MOVW    $1, R5
	MOVW    R5<<R4, R5
	MOVW    R5>>1, R5             // its rounding bias
	MOVW    x+0(FP), R0
	MOVW    iy+4(FP), R6
	MOVW    w+8(FP), R7
	MOVW    $0, R8                // sum
	MOVW    R1, R2

pvq_scale:
	MOVW   (R0), R3
	ADD    R5, R3
	MOVW   R3->R4, R3
	MOVW.P R3, 4(R6)
	CMP    $0, R3
	RSB.LT $0, R3
	MOVW.P R3, 4(R0)
	ADD    R3, R8
	MOVW   R3<<16, R3
	SUB.S  $1, R2
	MOVW.P R3, 4(R7)
	BGT    pvq_scale

	MOVW k+12(FP), R9             // pulses left
	MOVW $0, R5                   // xy
	MOVW $0, R6                   // yy
	CMP  R1>>1, R9
	BLE  pvq_pulses

	// K > N/2: project on the pyramid. A band too small for that becomes a pulse at 0.
	CMP  R9, R8
	BGT  pvq_rcp
	MOVW x+0(FP), R0
	MOVW w+8(FP), R7
	MOVW $16384, R8
	MOVW R8, R3
	MOVW R1, R2

pvq_unit:
	MOVW.P R3, 4(R0)
	MOVW   R3<<16, R3
	SUB.S  $1, R2
	MOVW.P R3, 4(R7)
	MOVW   $0, R3
	BGT    pvq_unit

pvq_rcp:
	MOVW    R8, R4
	BL      celtRcp<>(SB)
	RSB.S   $15, R3
	MOVW.GE R5->R3, R5
	RSB.LT  $0, R3
	MOVW.LT R5<<R3, R5            // celt_rcp(sum)
	MOVW    R5->16, R7
	MULBB   R7, R9, R7
	WORD $0xE6FF5075 // UXTH R5, R5
	MUL     R9, R5
	ADD     R5>>16, R7, R4        // rcp = K*celt_rcp(sum) >> 16
	MOVW    $0, R5
	MOVW    $0, R6
	MOVW    w+8(FP), R7
	MOVW    R1, R2

pvq_project:
	MOVW   (R7), R3
	WORD $0xE16804A3 // SMULTB R8, R3, R4
	SUB.S  $1, R2
	MOVW   R8->15, R8             // pulses at j
	WORD $0xE10558A3 // SMLATB R5, R3, R8, R5
	ADD    R8<<1, R3
	MULABB R8, R8, R6, R6
	MOVW.P R3, 4(R7)
	SUB    R8, R9
	BGT    pvq_project

	// The C's guard against more than N+3 pulses left. It does not run for the N and K of the
	// pulse cache; a flat band with a larger K gets here.
	ADD    $3, R1, R2
	CMP    R2, R9
	BLE    pvq_pulses
	MOVW   w+8(FP), R7
	MOVW   (R7), R3
	MULABB R9, R9, R6, R6
	MULABB R9, R3, R6, R6
	ADD    R9<<1, R3
	MOVW   R3, (R7)
	MOVW   $0, R9

pvq_pulses:
	CMP  $0, R9
	BLE  pvq_signs
	MOVW R5, xy-4(SP)
	MOVW R6, yy-8(SP)
	MOVW R9, left-12(SP)

pvq_pulse:
	MOVW  k+12(FP), R4
	MOVW  left-12(SP), R9
	MOVW  yy-8(SP), R3
	MOVW  xy-4(SP), R2
	SUB   R9, R4
	ADD   $1, R4                  // pulses placed, with this one
	CLZ   R4, R5
	ADD   $1, R3
	MOVW  R3, yy-8(SP)
	RSB   $32, R5, R1             // rshift
	SUB   $16, R5
	MOVW  w+8(FP), R0
	MOVW  R0, R7                  // the winner; position 0 if nothing wins
	MOVW  n+16(FP), R12
	MOVW  R2<<R5, R2              // xy << (16-rshift)
	MOVW  R3<<16, R3              // yy << 16
	MOVW  $0x80010000, R6         // best: num = -32767 (high), den = 0 (low)
	SUB.S $2, R12

pvq_pair:
	MOVM.IA.W (R0), [R4, R5]
	ADD       R4->R1, R2, R8
	ADD       R5->R1, R2, R9
	WORD $0xE16808E8 // SMULTT R8, R8, R8
	ADD       R4<<16, R3, R4
	WORD $0xE16909E9 // SMULTT R9, R9, R9
	ADD       R5<<16, R3, R5
	WORD $0xE68447D8 // PKHTB R4, R4, R8, ASR #15
	WORD $0xE68557D9 // PKHTB R5, R5, R9, ASR #15
	WORD $0xE708F654 // SMUSD R8, R4, R6
	SUB       $2, R12
	CMP       $0, R8
	MOVW.GT   R4@>16, R6
	SUB.GT    $8, R0, R7
	WORD $0xE709F655 // SMUSD R9, R5, R6
	CMP       $0, R9
	MOVW.GT   R5@>16, R6
	SUB.GT    $4, R0, R7
	CMP       $0, R12
	BGE       pvq_pair
	CMN       $1, R12
	BNE       pvq_place
	MOVW.P    4(R0), R4           // the last one of an odd N
	ADD       R4->R1, R2, R8
	WORD $0xE16808E8 // SMULTT R8, R8, R8
	ADD       R4<<16, R3, R4
	WORD $0xE68447D8 // PKHTB R4, R4, R8, ASR #15
	WORD $0xE708F654 // SMUSD R8, R4, R6
	CMP       $0, R8
	SUB.GT    $4, R0, R7

pvq_place:
	MOVW  (R7), R4
	MOVW  xy-4(SP), R2
	MOVW  yy-8(SP), R3
	MOVW  left-12(SP), R9
	ADD   R4->16, R2
	MOVW  R2, xy-4(SP)
	WORD $0xE6F33074 // UXTAH R3, R3, R4
	MOVW  R3, yy-8(SP)
	ADD   $2, R4
	MOVW  R4, (R7)
	SUB.S $1, R9
	MOVW  R9, left-12(SP)
	BGT   pvq_pulse
	MOVW  R3, R6

pvq_signs:
	MOVW R6, yy+20(FP)
	MOVW iy+4(FP), R0
	MOVW w+8(FP), R7
	MOVW n+16(FP), R2

pvq_sign:
	MOVW.P 4(R7), R3
	MOVW   (R0), R4
	SUB.S  $1, R2
	MOVW   R3<<16, R3
	MOVW   R4->31, R4
	EOR    R3>>17, R4, R3
	SUB    R4, R3
	MOVW.P R3, 4(R0)
	BGT    pvq_sign
	RET

// cosPi2<> is celt_cos_pi_2: R5 = cos(R4*pi/2) in Q15 for R4 in 1..32767. Clobbers R3, R6
// and R7.
TEXT cosPi2<>(SB), NOSPLIT, $0-0
	MOVW    $16384, R7
	MULABB  R4, R4, R7, R6
	MOVW    R6->15, R6            // x2
	MOVW    $-626, R5
	MULABB  R5, R6, R7, R5
	MOVW    R5->15, R5
	MOVW    $8277, R3
	ADD     R3, R5
	MULABB  R5, R6, R7, R5
	MOVW    R5->15, R5
	MOVW    $7651, R3
	SUB     R3, R5
	MULABB  R5, R6, R7, R5
	RSB     $32768, R6
	SUB     $1, R6
	ADD     R5->15, R6, R5
	MOVW    $32766, R7
	CMP     R7, R5
	MOVW.GT R7, R5
	ADD     $1, R5
	RET

// rotPass<> is exp_rotation1 over the R1 values at R0 with stride R2. R11 and R12 hold the
// coefficients (for x2, for x1) of the new x2 and the new x1, high and low half. The pair
// (x[i], x[i+R2]) is rotated for rising i and then for falling i. Clobbers R3 to R9.
TEXT rotPass<>(SB), NOSPLIT, $0-0
	MOVW  $16384, R9
	MOVW  R0, R3
	MOVW  $4, R8
	SUB.S R2, R1, R7
	BLE   rot_ret

rot_pair:
	MOVW   (R3), R4
	MOVW   R2<<2(R3), R5
	SUB.S  $1, R7
	WORD $0xE6846815 // PKHBT R6, R4, R5, LSL #16
	WORD $0xE7059B16 // SMLAD R5, R6, FP, R9
	WORD $0xE7049C16 // SMLAD R4, R6, IP, R9
	MOVW   R5->15, R5
	MOVW   R5, R2<<2(R3)
	MOVW   R4->15, R4
	MOVW   R4, (R3)
	ADD    R8, R3
	BGT    rot_pair
	CMP    $0, R8
	BLT    rot_ret
	MOVW   $-4, R8                // now down from i = R1 - 2*R2 - 1
	SUB    R2<<1, R1, R7
	ADD    R7<<2, R0, R3
	SUB    $4, R3
	CMP    $0, R7
	BGT    rot_pair

rot_ret:
	RET

// func expRotationARMv6(x *int32, n, dir, stride, kf int)
TEXT ·expRotationARMv6(SB), NOSPLIT, $32-20
	MOVW  n+4(FP), R1
	MOVW  kf+16(FP), R4
	ADD   R1, R4
	BL    celtRcp<>(SB)
	SUB   $15, R3
	MOVW  R5<<R3, R5              // celt_rcp(n + kf)
	RSB   R1<<15, R1, R4
	MOVW  R4<<1, R4               // 2*32767*n
	MMUL  R4, R5, R4              // gain
	MULBB R4, R4, R4
	MOVW  R4->16, R4              // theta
	BL    cosPi2<>(SB)
	MOVW  R5, R8                  // c
	RSB   $32768, R4
	SUB   $1, R4
	BL    cosPi2<>(SB)            // R5 = s

	// The forward rotation runs exp_rotation1(1, c, -s) and then (stride2, s, -c), the
	// inverse one (stride2, s, c) and then (1, c, s).
	MOVW   dir+8(FP), R0
	RSB    $0, R5, R6
	RSB    $0, R8, R7
	CMP    $0, R0
	BLT    exp_inverse
	WORD $0xE6862818 // PKHBT R2, R6, R8, LSL #16
	WORD $0xE6883815 // PKHBT R3, R8, R5, LSL #16
	WORD $0xE6874815 // PKHBT R4, R7, R5, LSL #16
	WORD $0xE6855818 // PKHBT R5, R5, R8, LSL #16
	B      exp_coefs

exp_inverse:
	WORD $0xE6852818 // PKHBT R2, R5, R8, LSL #16
	WORD $0xE6883816 // PKHBT R3, R8, R6, LSL #16
	WORD $0xE6884815 // PKHBT R4, R8, R5, LSL #16
	WORD $0xE6855817 // PKHBT R5, R5, R7, LSL #16

exp_coefs:
	MOVW R2, unit2-4(SP)
	MOVW R3, unit1-8(SP)
	MOVW R4, wide2-12(SP)
	MOVW R5, wide1-16(SP)
	MOVW stride+12(FP), R3
	MOVW $0, R2                   // stride2
	CMP  R3<<3, R1
	BLT  exp_strided

exp_next:
	ADD  $1, R2
	MOVW R2, R4
	MULA R2, R2, R4, R4
	MUL  R3, R4, R4
	ADD  R3>>2, R4
	CMP  R1, R4
	BLT  exp_next

exp_strided:
	MOVW R2, stride2-20(SP)
	CLZ  R3, R4
	RSB  $31, R4
	MOVW R1>>R4, R1               // block length: stride is a power of two
	MOVW R3, blocks-24(SP)
	MOVW x+0(FP), R0

exp_block:
	MOVW R0, R3
	MOVW R1, R4

exp_down:
	MOVW   (R3), R5
	SUB.S  $1, R4
	ADD    $512, R5
	MOVW   R5->10, R5
	MOVW.P R5, 4(R3)
	BGT    exp_down
	MOVW   dir+8(FP), R3
	CMP    $0, R3
	BLT    exp_wide

exp_unit:
	MOVW unit2-4(SP), R11
	MOVW unit1-8(SP), R12
	MOVW $1, R2
	BL   rotPass<>(SB)
	MOVW dir+8(FP), R3
	CMP  $0, R3
	BLT  exp_up

exp_wide:
	MOVW stride2-20(SP), R2
	MOVW wide2-12(SP), R11
	MOVW wide1-16(SP), R12
	CMP  $0, R2
	BEQ  exp_order
	BL   rotPass<>(SB)

exp_order:
	MOVW dir+8(FP), R3
	CMP  $0, R3
	BLT  exp_unit

exp_up:
	MOVW R1, R4

exp_scale:
	MOVW   (R0), R5
	SUB.S  $1, R4
	MOVW   R5<<10, R5
	MOVW.P R5, 4(R0)
	BGT    exp_scale
	MOVW   blocks-24(SP), R3
	SUB.S  $1, R3
	MOVW   R3, blocks-24(SP)
	BGT    exp_block
	RET

// func icwrsARMv6(y *int32, n int, rows *int, u *uint32) uint32
TEXT ·icwrsARMv6(SB), NOSPLIT, $4-20
	MOVW   y+0(FP), R0
	MOVW   n+4(FP), R1
	MOVW   rows+8(FP), R2
	MOVW   u+12(FP), R3
	ADD    R1<<2, R0, R0          // y is read from its end
	MOVW.W -4(R0), R6
	SUB    $1, R1
	MOVW   R6>>31, R4             // the index
	CMP    $0, R6
	RSB.LT $0, R6
	MOVW   R6, R5                 // k
	MOVW   $2, R12                // n-j

icwrs_next:
	CMP     R12, R5
	MOVW.LE R5, R7
	MOVW.GT R12, R7
	MOVW.LE R12, R8
	MOVW.GT R5, R8
	MOVW    R7<<2(R2), R9
	MOVW.W  -4(R0), R6
	ADD     R8, R9
	MOVW    R9<<2(R3), R9
	CMP     $0, R6
	ADD     R9, R4                // U(n-j, k)
	BEQ     icwrs_done
	ADD.GT  R6, R5
	BGT     icwrs_done
	SUB     R6, R5
	ADD     $1, R5, R11
	CMP     R12, R11
	MOVW.LE R11, R7
	MOVW.GT R12, R7
	MOVW.LE R12, R8
	MOVW.GT R11, R8
	MOVW    R7<<2(R2), R9
	ADD     R8, R9
	MOVW    R9<<2(R3), R9
	ADD     R9, R4                // U(n-j, k+1) for a negative one

icwrs_done:
	ADD   $1, R12
	SUB.S $1, R1
	BGT   icwrs_next
	MOVW  R4, ret+16(FP)
	RET
