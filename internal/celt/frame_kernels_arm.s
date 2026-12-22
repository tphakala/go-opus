//go:build linux && arm.6

#include "textflag.h"

// ARMv6 kernels of the encoder loops that run over whole frames, and of the level loop of
// tf_analysis, dispatched from celt_encoder.go, celt_encoder_tf.go and pitch.go. Their
// contracts are at the declarations in frame_kernels_arm.go. MOVM needs word-aligned
// addresses, so only []int32 operands use it; []int16 ones are read and written with
// single-word MOVW, which Linux allows at any address from ARMv6.

// func celtFir5ARMv6(x []int16, num *[5]int16)
//
// A pass computes the outputs i (R14) and i+1 (R11). R7 is x[i+1]:x[i] (high:low), R8, R9
// and R12 are the pairs 2, 4 and 6 samples back. The coefficients are R2 = 4096:n0,
// R3 = n1:n2 and R4 = n3:n4 for the output i+1, R5 = n0:n1 and R6 = n2:n3 for i.
TEXT ·celtFir5ARMv6(SB), NOSPLIT, $4-16
	MOVW x_base+0(FP), R0
	MOVW x_len+4(FP), R1
	MOVW num+12(FP), R7
	MOVH 0(R7), R8
	MOVH 2(R7), R9
	MOVH 4(R7), R12
	MOVH 6(R7), R11
	MOVH 8(R7), R14
	MOVW $4096, R2
	WORD $0xE6882812 // PKHBT R2, R8, R2, LSL #16
	WORD $0xE68C3819 // PKHBT R3, IP, R9, LSL #16
	WORD $0xE68E481B // PKHBT R4, LR, FP, LSL #16
	WORD $0xE6895818 // PKHBT R5, R9, R8, LSL #16
	WORD $0xE68B681C // PKHBT R6, FP, IP, LSL #16
	MOVW $0, R8                   // the history starts at 0
	MOVW $0, R9
	MOVW $0, R12

fir5_pair:
	MOVW    0(R0), R7
	WORD $0xE70BF217 // SMUAD FP, R7, R2
	WORD $0xE16E02C7 // SMULBT LR, R7, R2
	WORD $0xE70BB318 // SMLAD FP, R8, R3, FP
	WORD $0xE70EE518 // SMLAD LR, R8, R5, LR
	WORD $0xE70BB419 // SMLAD FP, R9, R4, FP
	WORD $0xE70EE619 // SMLAD LR, R9, R6, LR
	ADD     $2048, R11
	WORD $0xE10EE4AC // SMLATB LR, IP, R4, LR
	MOVW    R11<<4, R11
	ADD     $2048, R14
	WORD $0xE68BB65E // PKHTB FP, FP, LR, ASR #12
	MOVW.P  R11, 4(R0)
	MOVW    R9, R12
	MOVW    R8, R9
	MOVW    R7, R8
	SUB.S   $2, R1
	BGT     fir5_pair

	RET

// func transientHighPassARMv6(tmp []int16, in []int32, shift int)
TEXT ·transientHighPassARMv6(SB), NOSPLIT, $0-28
	MOVW tmp_base+0(FP), R0
	MOVW tmp_len+4(FP), R2
	MOVW in_base+12(FP), R1
	MOVW shift+24(FP), R3
	MOVW $0, R4                   // mem0
	MOVW $0, R5                   // mem1

highpass_pair:
	MOVM.IA.W (R1), [R6, R7]
	MOVW      R6->R3, R6          // x
	ADD       R6, R4, R8          // y
	ADD       R8, R5, R4
	SUB       R6<<1, R4
	SUB       R8->1, R6, R5
	MOVW      R7->R3, R7
	ADD       R7, R4, R9
	ADD       R9, R5, R4
	SUB       R7<<1, R4
	SUB       R9->1, R7, R5
	ADD       $2, R8
	ADD       $2, R9
	MOVW      R8>>2, R8
	SUB.S     $2, R2
	WORD $0xE6888719 // PKHBT R8, R8, R9, LSL #14  (y+2)>>2 of both
	MOVW.P    R8, 4(R0)
	BGT       highpass_pair
	RET

// func transientForwardARMv6(tmp []int16, normShl int) (mean int32)
TEXT ·transientForwardARMv6(SB), NOSPLIT, $4-20
	MOVW tmp_base+0(FP), R0
	MOVW tmp_len+4(FP), R2
	MOVW normShl+12(FP), R3
	MOVW R0, R1
	MOVW $0, R4                   // mem0
	MOVW $0, R5                   // mean
	MOVW $8, R12
	MOVW $2048, R14

forward_quad:
	MOVW.P    4(R1), R6
	MOVW.P    4(R1), R7
	WORD $0xE706F616 // SMUAD R6, R6, R6
	WORD $0xE707F717 // SMUAD R7, R7, R7
	ADD       R6<<R3, R12, R6
	MOVW      R6->4, R6           // x2
	SUB       R4, R6, R8
	ADD       R12, R8
	ADD       R8->4, R4
	ADD       R7<<R3, R12, R7
	ADD       R14, R6
	MOVW      R7->4, R7
	ADD       R6->12, R5
	ADD       R14, R4, R9
	SUB       R4, R7, R8
	ADD       R12, R8
	ADD       R8->4, R4
	ADD       R14, R7
	ADD       R14, R4, R8
	ADD       R7->12, R5
	MOVW      R9>>12, R9
	SUB.S     $4, R2
	WORD $0xE6899218 // PKHBT R9, R9, R8, LSL #4
	MOVW.P    R9, 4(R0)
	BGT       forward_quad
	MOVW      R5, mean+16(FP)
	RET

// func transientBackwardARMv6(tmp []int16) (maxE int32)
TEXT ·transientBackwardARMv6(SB), NOSPLIT, $4-16
	MOVW   tmp_base+0(FP), R0
	MOVW   tmp_len+4(FP), R2
	ADD    R2<<1, R0, R0
	MOVW   $0, R4                 // mem0
	MOVW   $0, R5                 // the maxima of the odd and of the even positions
	MOVW.W -4(R0), R6

backward_pair:
	MOVW    R6->16, R7
	RSB     R7<<4, R4, R7
	ADD     $4, R7
	ADD     R7->3, R4
	WORD $0xE6BF8076 // SXTH R8, R6
	ADD     $8, R4, R9
	RSB     R8<<4, R4, R8
	ADD     $4, R8
	ADD     R8->3, R4
	SUB.S   $2, R2
	ADD     $8, R4, R11
	MOVW    R11->4, R11
	MOVW.GT -4(R0), R6
	WORD $0xE68BB619 // PKHBT FP, FP, R9, LSL #12
	WORD    $0xE6159F7B // SSUB16 R9, R5, FP
	WORD    $0xE6855FBB // SEL R5, R5, FP
	MOVW    R11, 0(R0)
	SUB.GT  $4, R0
	BGT     backward_pair
	WORD $0xE6BF6075 // SXTH R6, R5
	MOVW    R5->16, R7
	CMP     R6, R7
	MOVW.LT R6, R7
	MOVW    R7, maxE+12(FP)
	RET

// L1ADD adds |v>>10| to R3. The flags have to be those of v.
#define L1ADD(v) \
	ADD.PL v->10, R3 \
	SUB.MI v->10, R3

// func tfCopyL1ARMv6(dst, src []int32) (l1 int32)
TEXT ·tfCopyL1ARMv6(SB), NOSPLIT, $0-28
	MOVW  dst_base+0(FP), R0
	MOVW  src_base+12(FP), R1
	MOVW  src_len+16(FP), R2
	MOVW  $0, R3
	SUB.S $4, R2
	BLT   copy_tail

copy_quad:
	MOVM.IA.W (R1), [R4-R7]
	CMP       $0, R4
	L1ADD(R4)
	CMP       $0, R5
	L1ADD(R5)
	CMP       $0, R6
	L1ADD(R6)
	CMP       $0, R7
	L1ADD(R7)
	MOVM.IA.W [R4-R7], (R0)
	SUB.S     $4, R2
	BGE       copy_quad

copy_tail:
	ADD.S $4, R2
	BEQ   copy_done

copy_one:
	MOVW.P 4(R1), R4
	CMP    $0, R4
	L1ADD(R4)
	MOVW.P R4, 4(R0)
	SUB.S  $1, R2
	BGT    copy_one

copy_done:
	MOVW R3, l1+24(FP)
	RET

// func tfHaar1L1ARMv6(x []int32, stride int, k int32) (l1 int32)
TEXT ·tfHaar1L1ARMv6(SB), NOSPLIT, $4-24
	MOVW x_base+0(FP), R0
	MOVW x_len+4(FP), R2
	MOVW stride+12(FP), R1
	MOVW k+16(FP), R12
	MOVW $0, R3
	CMP  $1, R1
	BEQ  haar_unit
	ADD  R1<<2, R0, R6

haar_comb:
	MOVW R1, R14                  // pairs left in this comb

haar_pairs:
	MOVM.IA   (R0), [R4, R5]
	MOVM.IA   (R6), [R7, R8]
	MMULA     R4, R12, R4, R4     // x/sqrt(2) = x + (x*k >> 32)
	MMULA     R7, R12, R7, R7
	MMULA     R5, R12, R5, R5
	MMULA     R8, R12, R8, R8
	ADD.S     R7, R4, R9
	L1ADD(R9)
	SUB.S     R7, R4, R4
	L1ADD(R4)
	ADD.S     R8, R5, R11
	L1ADD(R11)
	SUB.S     R8, R5, R5
	L1ADD(R5)
	MOVM.IA.W [R9, R11], (R0)
	MOVM.IA.W [R4, R5], (R6)
	SUB.S     $2, R14
	BGT       haar_pairs
	ADD       R1<<2, R0
	ADD       R1<<2, R6
	SUB.S     R1<<1, R2
	BGT       haar_comb
	MOVW      R3, l1+20(FP)
	RET

haar_unit:
	SUB.S $4, R2
	BLT   haar_last

haar_two:
	MOVM.IA   (R0), [R4-R7]
	MMULA     R4, R12, R4, R4
	MMULA     R5, R12, R5, R5
	MMULA     R6, R12, R6, R6
	MMULA     R7, R12, R7, R7
	ADD.S     R5, R4, R8
	L1ADD(R8)
	SUB.S     R5, R4, R9
	L1ADD(R9)
	ADD.S     R7, R6, R11
	L1ADD(R11)
	SUB.S     R7, R6, R14
	L1ADD(R14)
	MOVM.IA.W [R8, R9, R11, R14], (R0)
	SUB.S     $4, R2
	BGE       haar_two

haar_last:
	CMN     $2, R2
	BNE     haar_done
	MOVM.IA (R0), [R4, R5]
	MMULA   R4, R12, R4, R4
	MMULA   R5, R12, R5, R5
	ADD.S   R5, R4, R8
	L1ADD(R8)
	SUB.S   R5, R4, R9
	L1ADD(R9)
	MOVM.IA [R8, R9], (R0)

haar_done:
	MOVW R3, l1+20(FP)
	RET
