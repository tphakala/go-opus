//go:build linux && arm.6

#include "textflag.h"

// func pvqArgmaxAsm(X, y []int32, xy int32, yy int16, rshift int) int
//
// pvqArgmaxGo (pvq_argmax.go) is the same search in Go. It also gives the operand
// ranges this kernel relies on: no 16-bit lane below overflows within them. n is
// min(len(X), len(y)), so neither slice is read past its end, and the result is 0 when
// n is 0 and below n otherwise, whatever the operands are.
//
// Each element becomes one word, Ryy<<16 | Rxy. The best so far is kept with the halves
// swapped, so that one SMUSD gives Rxy*bestDen - Ryy*bestNum, which is positive when
// the element wins. A tie gives 0 and keeps the earlier element, as the C does.
//
// Rxy is taken from the high half of (xy+X[j]) << (16-rshift): one ADD with a shifted
// operand does the work of an add and a right shift. Register-controlled shifts use
// only the low byte of the register, so R3 holds that shift count below yy<<16; PKHTB
// overwrites the low half that the count would otherwise leave in Ryy<<16 | Rxy.
//
// MOVM needs word-aligned addresses, which a []int32 in this package always has.
// The WORD instructions are ARMv6 ones the Go assembler has no mnemonic for.
TEXT ·pvqArgmaxAsm(SB), NOSPLIT, $0-40
	MOVW    X_base+0(FP), R0
	MOVW    X_len+4(FP), R12
	MOVW    y_base+12(FP), R1
	MOVW    y_len+16(FP), R4
	MOVW    xy+24(FP), R2
	MOVH    yy+28(FP), R3
	MOVW    rshift+32(FP), R5
	CMP     R4, R12
	MOVW.GT R4, R12              // n = min(len(X), len(y))
	RSB     $16, R5, R5          // s = 16 - rshift
	MOVW    R2<<R5, R2           // xy << s
	ORR     R3<<16, R5, R3       // yy in the high half, s in the low byte
	MOVW    $0x80010000, R6      // best: num = -32767 (high), den = 0 (low)
	ADD     $4, R0, R7           // index 0 if nothing wins
	SUB.S   $2, R12
	BLT     one

pair:
	MOVM.IA.W (R0), [R4, R5]
	MOVM.IA.W (R1), [R8, R9]
	ADD       R4<<R3, R2, R4     // Rxy in the high half
	ADD       R5<<R3, R2, R5
	WORD      $0xE16404E4        // SMULTT R4, R4, R4
	WORD      $0xE16505E5        // SMULTT R5, R5, R5
	ADD       R8<<16, R3, R8     // Ryy in the high half
	ADD       R9<<16, R3, R9
	WORD      $0xE68887D4        // PKHTB R8, R8, R4, ASR #15
	WORD      $0xE68997D5        // PKHTB R9, R9, R5, ASR #15
	WORD      $0xE704F658        // SMUSD R4, R8, R6
	CMP       $0, R4
	MOVW.GT   R8@>16, R6
	SUB.GT    $4, R0, R7
	WORD      $0xE705F659        // SMUSD R5, R9, R6
	CMP       $0, R5
	MOVW.GT   R9@>16, R6
	MOVW.GT   R0, R7
	SUB.S     $2, R12
	BGE       pair

one:
	CMN     $1, R12              // R12 is -1 with one element left, -2 with none
	BNE     done
	MOVW.P  4(R0), R4
	MOVW    (R1), R8
	ADD     R4<<R3, R2, R4
	WORD    $0xE16404E4          // SMULTT R4, R4, R4
	ADD     R8<<16, R3, R8
	WORD    $0xE68887D4          // PKHTB R8, R8, R4, ASR #15
	WORD    $0xE704F658          // SMUSD R4, R8, R6
	CMP     $0, R4
	MOVW.GT R0, R7

done:
	MOVW X_base+0(FP), R0        // R7 is just past the winner
	SUB  R0, R7
	MOVW R7>>2, R7
	SUB  $1, R7
	MOVW R7, ret+36(FP)
	RET
