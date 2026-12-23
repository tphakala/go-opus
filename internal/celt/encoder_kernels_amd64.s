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

// The PVQ search: opPvqSearchGo (vq.go) from the scaling on, less the reciprocal, which
// opPvqSearch64 computes between the two kernels. n is at least 8.
//
// pvqScaleAVX2 writes |x| and then y<<16, where y is twice the pulses at each position, to w
// as dwords, both padded to a multiple of 8. A padding position has x 0 and y 0x3000: its
// numerator is at most that of any position of the band and its denominator is greater, so
// it never wins.
//
// The arrays of n dwords cannot be padded. Loops over them stop short of the last vector,
// which ends at the last value, overlaps the one before it and is loaded before the first
// store.
//
// Position search, on eight dwords at a time. The numerator ((xy+x)>>s)^2>>15 is at most
// 16383 for a band norm below 2.8 and the denominator yy+y at most 28672, padding included,
// so the two share a dword as num | den<<16. VPMADDWD of that with den | -num<<16 of another
// candidate is num*den' - den*num' in one step: above 0 when the first is better, 0 for a
// tie. The comparison is strict, so a tie within a lane keeps the earlier position; between
// lanes the lowest index wins a tie.
//
// Load before an immediate shift: VPSRAD $31, (DX), Y1 assembles, but only to an AVX-512
// encoding.

// Tables of the two search kernels, addressed from R10.
// 0x00: eight zeros, eight times 0x3000<<16
DATA pvqTab<>+0x00(SB)/8, $0
DATA pvqTab<>+0x08(SB)/8, $0
DATA pvqTab<>+0x10(SB)/8, $0
DATA pvqTab<>+0x18(SB)/8, $0
DATA pvqTab<>+0x20(SB)/8, $0x3000000030000000
DATA pvqTab<>+0x28(SB)/8, $0x3000000030000000
DATA pvqTab<>+0x30(SB)/8, $0x3000000030000000
DATA pvqTab<>+0x38(SB)/8, $0x3000000030000000
// 0x40: eight zeros, eight times -1
DATA pvqTab<>+0x40(SB)/8, $0
DATA pvqTab<>+0x48(SB)/8, $0
DATA pvqTab<>+0x50(SB)/8, $0
DATA pvqTab<>+0x58(SB)/8, $0
DATA pvqTab<>+0x60(SB)/8, $-1
DATA pvqTab<>+0x68(SB)/8, $-1
DATA pvqTab<>+0x70(SB)/8, $-1
DATA pvqTab<>+0x78(SB)/8, $-1
// 0x80: VPSHUFB control that swaps the halves of each dword
DATA pvqTab<>+0x80(SB)/8, $0x0504070601000302
DATA pvqTab<>+0x88(SB)/8, $0x0D0C0F0E09080B0A
DATA pvqTab<>+0x90(SB)/8, $0x0504070601000302
DATA pvqTab<>+0x98(SB)/8, $0x0D0C0F0E09080B0A
// 0xa0: 0 to 7
DATA pvqTab<>+0xa0(SB)/8, $0x0000000100000000
DATA pvqTab<>+0xa8(SB)/8, $0x0000000300000002
DATA pvqTab<>+0xb0(SB)/8, $0x0000000500000004
DATA pvqTab<>+0xb8(SB)/8, $0x0000000700000006
// 0xc0: seven zeros, 2<<16, seven zeros (and one of padding)
DATA pvqTab<>+0xc0(SB)/8, $0
DATA pvqTab<>+0xc8(SB)/8, $0
DATA pvqTab<>+0xd0(SB)/8, $0
DATA pvqTab<>+0xd8(SB)/8, $0x0002000000000000
DATA pvqTab<>+0xe0(SB)/8, $0
DATA pvqTab<>+0xe8(SB)/8, $0
DATA pvqTab<>+0xf0(SB)/8, $0
DATA pvqTab<>+0xf8(SB)/8, $0
GLOBL pvqTab<>(SB), RODATA|NOPTR, $0x100

// func pvqScaleAVX2(x, sx, w *int32, n, shift int) (sum int32)
TEXT ·pvqScaleAVX2(SB), NOSPLIT, $0-44
    MOVQ x+0(FP), SI
    MOVQ sx+8(FP), DI
    MOVQ w+16(FP), DX
    MOVQ n+24(FP), R12
    MOVQ shift+32(FP), CX
    LEAQ pvqTab<>(SB), R10
    VMOVD CX, X7
    MOVL $1, AX
    SHLL CX, AX
    SHRL $1, AX
    VMOVD AX, X6
    VPBROADCASTD X6, Y6           // rounding bias
    LEAQ 7(R12), R8
    ANDQ $~7, R8                  // n rounded up to 8
    LEAQ (DX)(R8*4), R11          // y
    MOVQ R8, R9
    SUBQ R12, R9                  // padding
    SUBQ $8, R8                   // offset of the last group
    VPXOR X5, X5, X5              // sum
    VPXOR X4, X4, X4
    VMOVDQU -32(SI)(R12*4), Y0    // the last eight, loaded before anything is stored
    VMOVDQU Y4, (DX)(R8*4)        // the padding of x
    XORL BX, BX
    TESTQ R8, R8
    JZ   last
scale:
    VPADDD (SI)(BX*4), Y6, Y1
    VPSRAD X7, Y1, Y1
    VMOVDQU Y1, (DI)(BX*4)
    VPABSD Y1, Y1
    VMOVDQU Y1, (SI)(BX*4)
    VMOVDQU Y1, (DX)(BX*4)
    VMOVDQU Y4, (R11)(BX*4)
    VPADDD Y1, Y5, Y5
    ADDQ $8, BX
    CMPQ BX, R8
    JNE  scale
last:
    VMOVDQU (R10)(R9*4), Y1
    VMOVDQU Y1, (R11)(R8*4)       // y of the last group, with 0x3000 in the padding
    VPADDD Y6, Y0, Y0
    VPSRAD X7, Y0, Y0
    VMOVDQU Y0, -32(DI)(R12*4)
    VPABSD Y0, Y0
    VMOVDQU Y0, -32(SI)(R12*4)
    VMOVDQU Y0, -32(DX)(R12*4)
    NEGQ R9
    VPAND 0x60(R10)(R9*4), Y0, Y0 // drops what the sum has already
    VPADDD Y0, Y5, Y5
    VEXTRACTI128 $1, Y5, X0
    VPADDD X0, X5, X5
    VPSHUFD $0x4E, X5, X0
    VPADDD X0, X5, X5
    VPSHUFD $0xB1, X5, X0
    VPADDD X0, X5, X5
    VMOVD X5, AX
    VZEROUPPER
    MOVL AX, sum+40(FP)
    RET

// func pvqPulsesAVX2(w, sx *int32, n, k, rcp int) (yy int32)
TEXT ·pvqPulsesAVX2(SB), NOSPLIT, $32-44
    MOVQ w+0(FP), SI
    MOVQ n+16(FP), CX
    MOVQ k+24(FP), R12            // pulses left
    MOVQ R12, R13
    MOVQ rcp+32(FP), AX
    LEAQ pvqTab<>(SB), R10
    LEAQ 7(CX), R8
    ANDQ $~7, R8                  // n rounded up to 8
    LEAQ (SI)(R8*4), DI           // y << 16
    VPXOR X15, X15, X15           // xy
    VPXOR X14, X14, X14           // yy << 16
    TESTQ AX, AX
    JZ   place

    VMOVD AX, X0
    VPBROADCASTD X0, Y0
    VPXOR X1, X1, X1              // pulses
    VPXOR X2, X2, X2              // yy
    XORL BX, BX
project:
    VMOVDQU (SI)(BX*4), Y3
    VPMADDWD Y0, Y3, Y4
    VPSRLD $15, Y4, Y4
    VPADDD Y4, Y1, Y1
    VPMADDWD Y4, Y4, Y5
    VPADDD Y5, Y2, Y2
    VPMADDWD Y4, Y3, Y5
    VPADDD Y5, Y15, Y15
    VPSLLD $17, Y4, Y4
    VPADDD (DI)(BX*4), Y4, Y4
    VMOVDQU Y4, (DI)(BX*4)
    ADDQ $8, BX
    CMPQ BX, R8
    JNE  project
    VPHADDD Y2, Y1, Y1
    VPHADDD Y15, Y15, Y15
    VPHADDD Y15, Y1, Y1           // pulses, yy, xy, xy in each half
    VEXTRACTI128 $1, Y1, X2
    VPADDD X2, X1, X1
    VMOVD X1, AX
    SUBQ AX, R12
    VPSHUFD $0xAA, X1, X15
    VPBROADCASTD X15, Y15
    VPSHUFD $0x55, X1, X14
    VPSLLD $16, X14, X14
    VPBROADCASTD X14, Y14
    LEAQ 3(CX), BX
    CMPQ R12, BX
    JGT  excess

place:
    SUBQ R12, R13                 // pulses placed
    TESTQ R12, R12
    JLE  signs
    VMOVDQU 0x80(R10), Y13
    MOVL $0xFFFF0001, AX
    VMOVD AX, X12
    VPBROADCASTD X12, Y12         // signs +1 for the low half, -1 for the high one
    MOVL $0x00010000, AX
    VMOVD AX, X11
    VPBROADCASTD X11, Y11         // 1 << 16
    VPSRLD $13, Y11, Y9           // 8
    VPXOR X8, X8, X8

pulse:
    INCL R13
    BSRL R13, AX
    INCL AX
    VMOVD AX, X10                 // rshift
    VPADDD Y11, Y14, Y14
    VPADDD (SI), Y15, Y0
    VPSRAD X10, Y0, Y0
    VPMADDWD Y0, Y0, Y0
    VPSRLD $15, Y0, Y0            // num
    VPADDD (DI), Y14, Y1
    VPOR Y1, Y0, Y0               // num | den<<16
    VPSHUFB Y13, Y0, Y1
    VPSIGNW Y12, Y1, Y1           // den | -num<<16
    CMPQ R8, $8
    JNE  groups

pairs:
    // Lane i of a product is num_i*den_j - den_i*num_j for another lane j: below 0 when j
    // is the better one.
    VPSHUFD $0x39, Y1, Y2
    VPSHUFD $0x4E, Y1, Y3
    VPSHUFD $0x93, Y1, Y4
    VPERMQ $0x4E, Y1, Y5
    VPMADDWD Y2, Y0, Y2
    VPMADDWD Y3, Y0, Y3
    VPMADDWD Y4, Y0, Y4
    VPSHUFD $0x39, Y5, Y6
    VPSHUFD $0x4E, Y5, Y7
    VPSHUFD $0x93, Y5, Y1
    VPMADDWD Y5, Y0, Y5
    VPMADDWD Y6, Y0, Y6
    VPMADDWD Y7, Y0, Y7
    VPMADDWD Y1, Y0, Y1
    VPOR Y2, Y3, Y2
    VPOR Y4, Y5, Y4
    VPOR Y6, Y7, Y6
    VPOR Y2, Y4, Y2
    VPOR Y6, Y1, Y6
    VPOR Y2, Y6, Y2
    VMOVMSKPS Y2, AX
    XORL $0xFF, AX                // the lanes that no other beats
    CMPQ R8, $8
    JNE  index
    BSFL AX, AX

update:
    VPBROADCASTD (SI)(AX*4), Y2
    VPBROADCASTD (DI)(AX*4), Y3
    VPADDD Y2, Y15, Y15
    VPADDD Y3, Y14, Y14
    // y += 2 there, as a store of the whole group: the next pulse loads it again, and a
    // load of 32 bytes would have to wait for a store of 4.
    MOVL AX, BX
    ANDL $7, BX
    SUBL BX, AX
    NEGQ BX
    VMOVDQU 0xdc(R10)(BX*4), Y2
    VPADDD (DI)(AX*4), Y2, Y2
    VMOVDQU Y2, (DI)(AX*4)
    DECL R12
    JNZ  pulse

signs:
    VPEXTRW $1, X14, AX
    MOVL AX, yy+40(FP)
    MOVQ sx+8(FP), DX
    VMOVDQU -32(DX)(CX*4), Y0     // the last eight, loaded before anything is stored
    SUBQ $8, R8
    XORL BX, BX
    TESTQ R8, R8
    JZ   signlast
sign:
    VMOVDQU (DX)(BX*4), Y1
    VPSRAD $31, Y1, Y1
    VMOVDQU (DI)(BX*4), Y2
    VPSRLD $17, Y2, Y2
    VPXOR Y1, Y2, Y2
    VPSUBD Y1, Y2, Y2
    VMOVDQU Y2, (DX)(BX*4)
    ADDQ $8, BX
    CMPQ BX, R8
    JNE  sign
signlast:
    VPSRAD $31, Y0, Y0
    VMOVDQU -32(DI)(CX*4), Y2
    VPSRLD $17, Y2, Y2
    VPXOR Y0, Y2, Y2
    VPSUBD Y0, Y2, Y2
    VMOVDQU Y2, -32(DX)(CX*4)
    VZEROUPPER
    RET

groups:
    // The best of each lane so far: den | -num<<16 in Y1, its index in Y4.
    VMOVDQU 0xa0(R10), Y4
    VPADDD Y9, Y4, Y5
    MOVL $8, BX
group:
    VPADDD (SI)(BX*4), Y15, Y2
    VPSRAD X10, Y2, Y2
    VPMADDWD Y2, Y2, Y2
    VPSRLD $15, Y2, Y2
    VPADDD (DI)(BX*4), Y14, Y3
    VPOR Y3, Y2, Y2
    VPSHUFB Y13, Y2, Y3
    VPSIGNW Y12, Y3, Y3
    VPMADDWD Y1, Y2, Y2           // num*bestden - den*bestnum
    VPCMPGTD Y8, Y2, Y2
    VPBLENDVB Y2, Y3, Y1, Y1
    VPBLENDVB Y2, Y5, Y4, Y4
    VPADDD Y9, Y5, Y5
    ADDQ $8, BX
    CMPQ BX, R8
    JNE  group
    VPSIGNW Y12, Y1, Y0
    VPSHUFB Y13, Y0, Y0           // num | den<<16
    VMOVDQU Y4, index-32(SP)
    JMP  pairs

index:
    // Of the lanes left, the one with the lowest index. More than one is a tie.
    BSFL AX, BX
    MOVL index-32(SP)(BX*4), DX
tie:
    LEAL -1(AX), R9
    ANDL R9, AX
    JZ   found
    BSFL AX, BX
    MOVL index-32(SP)(BX*4), R11
    CMPL R11, DX
    CMOVLLT R11, DX
    JMP  tie
found:
    MOVL DX, AX
    JMP  update

excess:
    // More than n+3 pulses left: all of them go to position 0.
    VPEXTRW $1, X14, AX
    MOVL (DI), DX
    SHRL $16, DX
    ADDL R12, DX
    IMULL R12, DX
    ADDL DX, AX
    SHLL $16, AX
    VMOVD AX, X14
    SHLL $17, R12
    ADDL R12, (DI)
    JMP  signs

// The whitening filter (celtFir5 in pitch.go).
//
// FIR5(p, d) puts sixteen outputs of celt_fir5 in d, for the inputs at p. The filter has six
// taps, 4096 and num, so three VPMADDWD cover an output: one at the pairs that end with the
// input itself, for the even outputs, and one a sample further, for the odd ones. Bits 12 to
// 27 of the rounded sum are the output. Clobbers Y1 to Y5.
#define FIR5(p, d) \
    VPMADDWD -10(p), Y8, d \
    VPMADDWD -6(p), Y9, Y1 \
    VPMADDWD -2(p), Y10, Y2 \
    VPMADDWD -8(p), Y8, Y3 \
    VPMADDWD -4(p), Y9, Y4 \
    VPMADDWD (p), Y10, Y5 \
    FIR5SUM(d)

// FIR5SUM(d) adds the three products of the even outputs, in d, Y1 and Y2, and those of the
// odd ones, in Y3 to Y5, and joins the two in d.
#define FIR5SUM(d) \
    VPADDD d, Y1, d \
    VPADDD Y3, Y4, Y3 \
    VPADDD Y2, Y11, Y2 \
    VPADDD Y5, Y11, Y5 \
    VPADDD d, Y2, d \
    VPADDD Y3, Y5, Y3 \
    VPSRLD $12, d, d \
    VPSLLD $4, Y3, Y3 \
    VPBLENDW $0xAA, Y3, d, d

// func celtFir5AVX2(x []int16, num *[5]int16)
//
// The filter runs in place, from the end to the start, so the inputs before a block are
// still there when it needs them. The last block ends at x[n-1] and may overlap the one
// before it: it is computed first and stored last.
TEXT ·celtFir5AVX2(SB), NOSPLIT, $0-32
    MOVQ x_base+0(FP), DI
    MOVQ x_len+8(FP), CX
    MOVQ num+24(FP), DX
    MOVL 6(DX), AX                // num[3] and num[4]
    RORL $16, AX
    VMOVD AX, X8
    VPBROADCASTD X8, Y8
    MOVL 2(DX), AX                // num[1] and num[2]
    RORL $16, AX
    VMOVD AX, X9
    VPBROADCASTD X9, Y9
    MOVWLZX (DX), AX
    ORL  $0x10000000, AX          // num[0] and 4096
    VMOVD AX, X10
    VPBROADCASTD X10, Y10
    MOVL $2048, AX
    VMOVD AX, X11
    VPBROADCASTD X11, Y11
    LEAQ -32(DI)(CX*2), R8        // the last block
    FIR5(R8, Y7)
    SUBQ $17, CX
    ANDQ $~15, CX
    LEAQ (DI)(CX*2), SI
    CMPQ SI, DI
    JEQ  fir5first
fir5loop:
    FIR5(SI, Y0)
    VMOVDQU Y0, (SI)
    SUBQ $32, SI
    CMPQ SI, DI
    JNE  fir5loop
fir5first:                        // the values before x are zero
    VMOVDQU (DI), Y0
    VPERM2I128 $0x08, Y0, Y0, Y6
    VPALIGNR $14, Y6, Y0, Y2
    VPALIGNR $12, Y6, Y0, Y4
    VPALIGNR $10, Y6, Y0, Y1
    VPALIGNR $8, Y6, Y0, Y3
    VPALIGNR $6, Y6, Y0, Y5
    VPMADDWD Y1, Y9, Y1
    VPMADDWD Y2, Y10, Y2
    VPMADDWD Y3, Y8, Y3
    VPMADDWD Y4, Y9, Y4
    VPMADDWD Y5, Y8, Y6
    VPMADDWD Y0, Y10, Y5
    VMOVDQA Y6, Y0
    FIR5SUM(Y0)
    VMOVDQU Y0, (DI)
    VMOVDQU Y7, (R8)
    VZEROUPPER
    RET

// The first loop of pitch_downsample (decimate2 in pitch.go).

// Puts the pairs of words of DECIM16 in order: dwords 0 4 1 5 2 6 3 7.
DATA decimPerm<>+0x00(SB)/8, $0x0000000400000000
DATA decimPerm<>+0x08(SB)/8, $0x0000000500000001
DATA decimPerm<>+0x10(SB)/8, $0x0000000600000002
DATA decimPerm<>+0x18(SB)/8, $0x0000000700000003
GLOBL decimPerm<>(SB), RODATA|NOPTR, $32

// DECIM8(o, d, t, u) puts eight outputs of decimate2 in the dwords of d, for the values at
// o(SI), in the order 0 1 4 5 2 3 6 7. The high half of each dword is cleared, so that
// VPACKUSDW does not saturate. Clobbers t and u.
#define DECIM8(o, d, t, u) \
    VMOVDQU o(SI), d \
    VMOVDQU (o+4)(SI), t \
    VSHUFPS $0x88, (o+32)(SI), d, d \
    VSHUFPS $0x88, (o+36)(SI), t, u \
    VSHUFPS $0xDD, (o+36)(SI), t, t \
    VPSRAVD Y9, d, d \
    VPSRAVD Y8, u, u \
    VPSRAVD Y9, t, t \
    VPADDD  u, d, d \
    VPADDD  t, d, d \
    VPAND   Y10, d, d

// DECIM16(d) puts sixteen outputs of decimate2 in d, for the values at SI. Clobbers Y1 to Y5.
#define DECIM16(d) \
    DECIM8(0, d, Y1, Y2) \
    DECIM8(64, Y3, Y4, Y5) \
    VPACKUSDW Y3, d, d \
    VPERMD d, Y11, d

// func decimate2AVX2(dst []int16, src []int32, shift, keep int)
//
// The last block ends at dst[n-1] and may overlap the one before it; what it adds to is
// loaded before the first store.
TEXT ·decimate2AVX2(SB), NOSPLIT, $0-64
    MOVQ dst_base+0(FP), DI
    MOVQ dst_len+8(FP), CX
    MOVQ src_base+24(FP), SI
    MOVQ shift+48(FP), AX
    INCL AX
    VMOVD AX, X8
    VPBROADCASTD X8, Y8
    INCL AX
    VMOVD AX, X9
    VPBROADCASTD X9, Y9
    VPCMPEQD Y10, Y10, Y10
    VPSRLD $16, Y10, Y10
    VMOVDQU decimPerm<>(SB), Y11
    VPBROADCASTQ keep+56(FP), Y12
    LEAQ -32(DI)(CX*2), R8        // the last block of dst
    LEAQ -128(SI)(CX*8), R9       // and of src
    VPAND (R8), Y12, Y7
    CMPQ DI, R8
    JAE  decimlast
decimloop:
    DECIM16(Y0)
    VPAND (DI), Y12, Y1
    VPADDW Y1, Y0, Y0
    VMOVDQU Y0, (DI)
    ADDQ $32, DI
    ADDQ $128, SI
    CMPQ DI, R8
    JB   decimloop
decimlast:
    MOVQ R9, SI
    DECIM16(Y0)
    VPADDW Y7, Y0, Y0
    VMOVDQU Y0, (R8)
    VZEROUPPER
    RET

// The 48 kHz path of celt_preemphasis (celtPreemphasis in celt_encoder.go):
// out[i] = pcm[i+1]<<12 - (pcm[i]*coef >> 3).

// func preemphMonoAVX2(out []int32, pcm []int16, coef int)
//
// VPMADDWD multiplies the low word of each widened sample, and its sign by 0.
TEXT ·preemphMonoAVX2(SB), NOSPLIT, $0-56
    MOVQ out_base+0(FP), DI
    MOVQ out_len+8(FP), CX
    MOVQ pcm_base+24(FP), SI
    MOVWLZX coef+48(FP), AX
    VMOVD AX, X8
    VPBROADCASTD X8, Y8
    LEAQ -32(DI)(CX*4), R8        // the last block, which may overlap the one before it
    LEAQ -16(SI)(CX*2), R9
    CMPQ DI, R8
    JAE  monolast
monoloop:
    VPMOVSXWD (SI), Y0
    VPMOVSXWD 2(SI), Y1
    VPMADDWD Y8, Y0, Y0
    VPSLLD $12, Y1, Y1
    VPSRAD $3, Y0, Y0
    VPSUBD Y0, Y1, Y1
    VMOVDQU Y1, (DI)
    ADDQ $16, SI
    ADDQ $32, DI
    CMPQ DI, R8
    JB   monoloop
monolast:
    VPMOVSXWD (R9), Y0
    VPMOVSXWD 2(R9), Y1
    VPMADDWD Y8, Y0, Y0
    VPSLLD $12, Y1, Y1
    VPSRAD $3, Y0, Y0
    VPSUBD Y0, Y1, Y1
    VMOVDQU Y1, (R8)
    VZEROUPPER
    RET

// func preemphStereoAVX2(out []int32, pcm []int16, coef, ch int)
//
// pcm holds pairs. VPMADDWD multiplies the sample of channel ch, and the other one by 0.
TEXT ·preemphStereoAVX2(SB), NOSPLIT, $0-64
    MOVQ out_base+0(FP), DI
    MOVQ out_len+8(FP), DX
    MOVQ pcm_base+24(FP), SI
    MOVWLZX coef+48(FP), AX
    MOVQ ch+56(FP), CX
    SHLL $4, CX
    SHLL CX, AX
    VMOVD AX, X8
    VPBROADCASTD X8, Y8
    MOVL $4096, AX
    SHLL CX, AX
    VMOVD AX, X9
    VPBROADCASTD X9, Y9
    LEAQ -32(DI)(DX*4), R8        // the last block, which may overlap the one before it
    LEAQ -32(SI)(DX*4), R9
    CMPQ DI, R8
    JAE  stereolast
stereoloop:
    VPMADDWD (SI), Y8, Y0
    VPMADDWD 4(SI), Y9, Y1
    VPSRAD $3, Y0, Y0
    VPSUBD Y0, Y1, Y1
    VMOVDQU Y1, (DI)
    ADDQ $32, SI
    ADDQ $32, DI
    CMPQ DI, R8
    JB   stereoloop
stereolast:
    VPMADDWD (R9), Y8, Y0
    VPMADDWD 4(R9), Y9, Y1
    VPSRAD $3, Y0, Y0
    VPSUBD Y0, Y1, Y1
    VMOVDQU Y1, (R8)
    VZEROUPPER
    RET

// The windowing and folding of cltMDCTForward (mdct.go).

DATA foldRev<>+0x00(SB)/8, $0x0000000600000007
DATA foldRev<>+0x08(SB)/8, $0x0000000400000005
DATA foldRev<>+0x10(SB)/8, $0x0000000200000003
DATA foldRev<>+0x18(SB)/8, $0x0000000000000001
GLOBL foldRev<>(SB), RODATA|NOPTR, $32

// func mdctFoldAVX2(f, in []int32, window []int16, n2 int)
//
// The samples and the window are read at every other place, up from one end and down from
// the other. VPMULDQ takes just these, the even dwords, once those that run down are
// reversed. A product shifted right by 15 has the output in its low half, and one shifted
// left by 17 has it in its high half, where the odd outputs go.
//
// With h = overlap/2, w = window and k even:
//   f[k]        = in[n2+h+k]*w[h-1-k] + in[n2+h-1-k]*w[h+k]           k < h
//   f[k+1]      = in[h+k]*w[h+k] - in[h-1-k]*w[h-1-k]
//   f[h+k]      = in[n2-1-k], f[h+k+1] = in[overlap+k]                k < n2-overlap
//   f[n2-h+k]   = in[overlap-1-k]*w[overlap-1-k] - in[k]*w[k]         k < h
//   f[n2-h+k+1] = in[n2+k]*w[overlap-1-k] + in[n2+overlap-1-k]*w[k]
//
// The two windowed ends go by eights, and their last group overlaps the one before it when
// h is not a multiple of 8.
TEXT ·mdctFoldAVX2(SB), NOSPLIT, $0-80
    MOVQ f_base+0(FP), DI
    MOVQ in_base+24(FP), SI
    MOVQ window_base+48(FP), DX
    MOVQ window_len+56(FP), BX    // overlap
    MOVQ n2+72(FP), CX
    VMOVDQU foldRev<>(SB), Y15
    SHRQ $1, BX                   // h
    LEAQ (SI)(BX*4), R8           // in[h]
    LEAQ (R8)(CX*4), R9           // in[n2+h]
    LEAQ (DX)(BX*2), R10          // w[h]
    LEAQ -8(BX), R12              // the last group
    XORL AX, AX
foldstart:
    MOVQ AX, R11
    NEGQ R11
    VPMOVSXWD (R10)(AX*2), Y0
    VPMOVSXWD -16(R10)(R11*2), Y1
    VPERMD Y1, Y15, Y1
    VPERMD -32(R9)(R11*4), Y15, Y3
    VPERMD -32(R8)(R11*4), Y15, Y5
    VPMULDQ (R9)(AX*4), Y1, Y2
    VPMULDQ Y3, Y0, Y3
    VPMULDQ (R8)(AX*4), Y0, Y4
    VPMULDQ Y5, Y1, Y5
    VPSRLQ $15, Y2, Y2
    VPSRLQ $15, Y3, Y3
    VPSLLQ $17, Y4, Y4
    VPSLLQ $17, Y5, Y5
    VPADDD Y3, Y2, Y2
    VPSUBD Y5, Y4, Y4
    VPBLENDD $0xAA, Y4, Y2, Y2
    VMOVDQU Y2, (DI)(AX*4)
    CMPQ AX, R12
    JGE  foldstartdone
    ADDQ $8, AX
    CMPQ AX, R12
    CMOVQGT R12, AX
    JMP  foldstart
foldstartdone:

    LEAQ (DI)(BX*4), R8           // f[h]
    LEAQ -4(SI)(BX*8), R9         // in[overlap-1]
    LEAQ -32(SI)(CX*4), R10       // in[n2-8]
    MOVQ CX, R11
    SUBQ BX, R11
    SUBQ BX, R11
    JEQ  foldmiddone
foldmid:
    VPERMD (R10), Y15, Y0
    VPBLENDD $0xAA, (R9), Y0, Y0
    VMOVDQU Y0, (R8)
    ADDQ $32, R8
    ADDQ $32, R9
    SUBQ $32, R10
    SUBQ $8, R11
    JNE  foldmid
foldmiddone:

    LEAQ (SI)(BX*8), R8           // in[overlap]
    LEAQ (SI)(CX*4), R9           // in[n2]
    LEAQ (R8)(CX*4), R10          // in[n2+overlap]
    LEAQ (DX)(BX*4), R13          // w[overlap]
    MOVQ CX, AX
    SUBQ BX, AX
    LEAQ (DI)(AX*4), DI           // f[n2-h]
    XORL AX, AX
foldtail:
    MOVQ AX, R11
    NEGQ R11
    VPMOVSXWD (DX)(AX*2), Y0
    VPMOVSXWD -16(R13)(R11*2), Y1
    VPERMD Y1, Y15, Y1
    VPERMD -32(R8)(R11*4), Y15, Y2
    VPERMD -32(R10)(R11*4), Y15, Y5
    VPMULDQ Y2, Y1, Y2
    VPMULDQ (SI)(AX*4), Y0, Y3
    VPMULDQ (R9)(AX*4), Y1, Y4
    VPMULDQ Y5, Y0, Y5
    VPSRLQ $15, Y2, Y2
    VPSRLQ $15, Y3, Y3
    VPSLLQ $17, Y4, Y4
    VPSLLQ $17, Y5, Y5
    VPSUBD Y3, Y2, Y2
    VPADDD Y5, Y4, Y4
    VPBLENDD $0xAA, Y4, Y2, Y2
    VMOVDQU Y2, (DI)(AX*4)
    CMPQ AX, R12
    JGE  foldtaildone
    ADDQ $8, AX
    CMPQ AX, R12
    CMOVQGT R12, AX
    JMP  foldtail
foldtaildone:
    VZEROUPPER
    RET
