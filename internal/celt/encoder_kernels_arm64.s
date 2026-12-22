//go:build arm64

#include "textflag.h"

// The haar step and L1 sum of tf_analysis (tfHaar1L1 in celt_encoder_tf.go), whole groups
// of 8 values (16 at stride 8) with no tail. The preconditions are at the declaration in
// encoder_kernels_arm64.go.
//
// The scale is MULT32_32_Q31, int32(x*k >> 31), truncated. SQDMULH returns the high half
// of the doubled product, 2*x*k >> 32, which is the same bits. It saturates only for two
// operands of MinInt32, and k is sqrt2Inv31.
//
// SQDMULH is a WORD because the Go assembler has no mnemonic for it. Each has the decoded
// GNU form in its trailing comment, checked by TestAsmWordEncodings.
//
// Each loop puts the scaled a and b of the combs in vectors of their own, and the sum takes
// the results before they go back to memory order: the order does not change a wrapping
// sum. The shift of 10 is normShift-14.

// SUML1(a, b) adds the |v>>10| of two vectors to V7. Clobbers V20, V21.
#define SUML1(a, b) \
    VSSHR $10, a.S4, V20.S4 \
    VSSHR $10, b.S4, V21.S4 \
    VABS  V20.S4, V20.S4 \
    VABS  V21.S4, V21.S4 \
    VADD  V20.S4, V21.S4, V20.S4 \
    VADD  V20.S4, V7.S4, V7.S4

// func tfHaar1L1NEON(x []int32, stride int, k int32) (l1 int32)
TEXT ·tfHaar1L1NEON(SB), NOSPLIT, $0-44
    MOVD x_base+0(FP), R0
    MOVD x_len+8(FP), R2
    MOVD stride+24(FP), R3
    MOVW k+32(FP), R4
    MOVD R0, R1
    VDUP R4, V6.S4
    VEOR V7.B16, V7.B16, V7.B16
    CMP  $2, R3
    BLT  stride1
    BEQ  stride2
    CMP  $4, R3
    BEQ  stride4

stride8:
    VLD1.P 64(R0), [V0.S4, V1.S4, V2.S4, V3.S4]
    WORD $0x4EA6B400 // SQDMULH V0.4S, V0.4S, V6.4S
    WORD $0x4EA6B421 // SQDMULH V1.4S, V1.4S, V6.4S
    WORD $0x4EA6B442 // SQDMULH V2.4S, V2.4S, V6.4S
    WORD $0x4EA6B463 // SQDMULH V3.4S, V3.4S, V6.4S
    VADD V2.S4, V0.S4, V16.S4
    VADD V3.S4, V1.S4, V17.S4
    VSUB V2.S4, V0.S4, V18.S4
    VSUB V3.S4, V1.S4, V19.S4
    VST1.P [V16.S4, V17.S4, V18.S4, V19.S4], 64(R1)
    SUML1(V16, V17)
    SUML1(V18, V19)
    SUBS $16, R2
    BNE  stride8
    B    done

stride1:
    VLD1.P 32(R0), [V0.S4, V1.S4]
    WORD $0x4EA6B400 // SQDMULH V0.4S, V0.4S, V6.4S
    WORD $0x4EA6B421 // SQDMULH V1.4S, V1.4S, V6.4S
    VTRN1 V1.S4, V0.S4, V2.S4
    VTRN2 V1.S4, V0.S4, V3.S4
    VADD V3.S4, V2.S4, V16.S4
    VSUB V3.S4, V2.S4, V17.S4
    VTRN1 V17.S4, V16.S4, V0.S4
    VTRN2 V17.S4, V16.S4, V1.S4
    VST1.P [V0.S4, V1.S4], 32(R1)
    SUML1(V16, V17)
    SUBS $8, R2
    BNE  stride1
    B    done

stride2:
    VLD1.P 32(R0), [V0.S4, V1.S4]
    WORD $0x4EA6B400 // SQDMULH V0.4S, V0.4S, V6.4S
    WORD $0x4EA6B421 // SQDMULH V1.4S, V1.4S, V6.4S
    VTRN1 V1.D2, V0.D2, V2.D2
    VTRN2 V1.D2, V0.D2, V3.D2
    VADD V3.S4, V2.S4, V16.S4
    VSUB V3.S4, V2.S4, V17.S4
    VTRN1 V17.D2, V16.D2, V0.D2
    VTRN2 V17.D2, V16.D2, V1.D2
    VST1.P [V0.S4, V1.S4], 32(R1)
    SUML1(V16, V17)
    SUBS $8, R2
    BNE  stride2
    B    done

stride4:
    VLD1.P 32(R0), [V0.S4, V1.S4]
    WORD $0x4EA6B400 // SQDMULH V0.4S, V0.4S, V6.4S
    WORD $0x4EA6B421 // SQDMULH V1.4S, V1.4S, V6.4S
    VADD V1.S4, V0.S4, V16.S4
    VSUB V1.S4, V0.S4, V17.S4
    VST1.P [V16.S4, V17.S4], 32(R1)
    SUML1(V16, V17)
    SUBS $8, R2
    BNE  stride4

done:
    VADDV V7.S4, V7
    FMOVS F7, l1+40(FP)
    RET
