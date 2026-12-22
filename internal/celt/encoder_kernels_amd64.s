//go:build amd64

#include "textflag.h"

// The haar step and L1 sum of tf_analysis (tfHaar1L1 in celt_encoder_tf.go), whole groups
// of 8 values (16 at stride 8) with no tail. The preconditions are at the declaration in
// encoder_kernels_amd64.go.
//
// The scale is MULT32_32_Q31, int32(x*k >> 31), truncated: bits 31 to 62 of the product.
// VPMULDQ multiplies the even lanes, and VMOVSHDUP brings the odd ones there for a second
// one. The even products are shifted right by 31, where a logical shift gives the same low
// half as the arithmetic one that AVX2 lacks. The odd ones are doubled, which puts the same
// bits in the high half, and VPBLENDD joins the two halves.
//
// The shift of 10 in the sum is normShift-14.

// For strides 1, 2 and 4, a comb lies within one vector: VPERMD brings each scaled value
// next to its partner, and VPSIGND negates the b values, so that one addition gives ta+tb
// at the place of a and ta-tb at the place of b. The two tables hold the partner index and
// the sign, 32 bytes per stride, at 32*(stride>>1).
DATA tfHaarPerm<>+0x00(SB)/8, $0x0000000000000001
DATA tfHaarPerm<>+0x08(SB)/8, $0x0000000200000003
DATA tfHaarPerm<>+0x10(SB)/8, $0x0000000400000005
DATA tfHaarPerm<>+0x18(SB)/8, $0x0000000600000007
DATA tfHaarPerm<>+0x20(SB)/8, $0x0000000300000002
DATA tfHaarPerm<>+0x28(SB)/8, $0x0000000100000000
DATA tfHaarPerm<>+0x30(SB)/8, $0x0000000700000006
DATA tfHaarPerm<>+0x38(SB)/8, $0x0000000500000004
DATA tfHaarPerm<>+0x40(SB)/8, $0x0000000500000004
DATA tfHaarPerm<>+0x48(SB)/8, $0x0000000700000006
DATA tfHaarPerm<>+0x50(SB)/8, $0x0000000100000000
DATA tfHaarPerm<>+0x58(SB)/8, $0x0000000300000002
GLOBL tfHaarPerm<>(SB), RODATA|NOPTR, $96

DATA tfHaarSign<>+0x00(SB)/8, $0xFFFFFFFF00000001
DATA tfHaarSign<>+0x08(SB)/8, $0xFFFFFFFF00000001
DATA tfHaarSign<>+0x10(SB)/8, $0xFFFFFFFF00000001
DATA tfHaarSign<>+0x18(SB)/8, $0xFFFFFFFF00000001
DATA tfHaarSign<>+0x20(SB)/8, $0x0000000100000001
DATA tfHaarSign<>+0x28(SB)/8, $0xFFFFFFFFFFFFFFFF
DATA tfHaarSign<>+0x30(SB)/8, $0x0000000100000001
DATA tfHaarSign<>+0x38(SB)/8, $0xFFFFFFFFFFFFFFFF
DATA tfHaarSign<>+0x40(SB)/8, $0x0000000100000001
DATA tfHaarSign<>+0x48(SB)/8, $0x0000000100000001
DATA tfHaarSign<>+0x50(SB)/8, $0xFFFFFFFFFFFFFFFF
DATA tfHaarSign<>+0x58(SB)/8, $0xFFFFFFFFFFFFFFFF
GLOBL tfHaarSign<>(SB), RODATA|NOPTR, $96

// func tfHaar1L1AVX2(x []int32, stride int, k int32) (l1 int32)
TEXT ·tfHaar1L1AVX2(SB), NOSPLIT, $0-44
    MOVQ x_base+0(FP), SI
    MOVQ x_len+8(FP), CX
    MOVQ stride+24(FP), AX
    MOVL k+32(FP), BX
    VMOVD BX, X7
    VPBROADCASTD X7, Y7
    VPXOR X6, X6, X6
    CMPQ AX, $8
    JEQ  stride8
    SHRQ $1, AX
    SHLQ $5, AX
    LEAQ tfHaarPerm<>(SB), DX
    VMOVDQU (DX)(AX*1), Y5
    LEAQ tfHaarSign<>(SB), DX
    VMOVDQU (DX)(AX*1), Y4

stride124:
    VMOVSHDUP (SI), Y1
    VPMULDQ (SI), Y7, Y0
    VPMULDQ Y1, Y7, Y1
    VPSRLQ $31, Y0, Y0
    VPADDQ Y1, Y1, Y1
    VPBLENDD $0xAA, Y1, Y0, Y0
    VPERMD Y0, Y5, Y1
    VPSIGND Y4, Y0, Y0
    VPADDD Y1, Y0, Y0
    VMOVDQU Y0, (SI)
    VPSRAD $10, Y0, Y0
    VPABSD Y0, Y0
    VPADDD Y0, Y6, Y6
    ADDQ $32, SI
    SUBQ $8, CX
    JNE  stride124
    JMP  done

stride8:
    VMOVSHDUP (SI), Y1
    VMOVSHDUP 32(SI), Y3
    VPMULDQ (SI), Y7, Y0
    VPMULDQ 32(SI), Y7, Y2
    VPMULDQ Y1, Y7, Y1
    VPMULDQ Y3, Y7, Y3
    VPSRLQ $31, Y0, Y0
    VPSRLQ $31, Y2, Y2
    VPADDQ Y1, Y1, Y1
    VPADDQ Y3, Y3, Y3
    VPBLENDD $0xAA, Y1, Y0, Y0
    VPBLENDD $0xAA, Y3, Y2, Y2
    VPADDD Y2, Y0, Y1
    VPSUBD Y2, Y0, Y0
    VMOVDQU Y1, (SI)
    VMOVDQU Y0, 32(SI)
    VPSRAD $10, Y1, Y1
    VPSRAD $10, Y0, Y0
    VPABSD Y1, Y1
    VPABSD Y0, Y0
    VPADDD Y1, Y6, Y6
    VPADDD Y0, Y6, Y6
    ADDQ $64, SI
    SUBQ $16, CX
    JNE  stride8

done:
    VEXTRACTI128 $1, Y6, X0
    VPADDD X0, X6, X0
    VPSHUFD $0x4E, X0, X1
    VPADDD X1, X0, X0
    VPSHUFD $0xB1, X0, X1
    VPADDD X1, X0, X0
    VMOVD X0, AX
    VZEROUPPER
    MOVL AX, l1+40(FP)
    RET
