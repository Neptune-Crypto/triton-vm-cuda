// Extension of the main table to the auxiliary table.
//
// Every column of the original tables' part of the auxiliary table is a
// "running" value: row by row, the value `v` becomes `a·v + b`, where `a`
// and `b` depend on the main table's rows and the challenges. This file has
// those maps, mirroring the `extend` functions of Triton VM's tables, and the
// kernels that turn them into columns.
//
// There are two kinds of columns:
// - Log derivatives, which are running sums of fractions. The fractions'
//   denominators are inverted in batches.
// - Everything else, described by its affine map.
#pragma once
#include "extension_constants.cuh"

struct ExtCtx {
    const u64 *main;  // trace of the main table's original tables
    u64 n;
    const u64 *chal;
    const u64 *aux;   // trace of the auxiliary table, as base field columns
    const u64 *instr; // see `instruction_table` in build_extension.rs
};

#define MV(table, column, row) c.main[(u64)(MC_##table##_##column) * c.n + (row)]
#define CHX(id) ldw(c.chal, CH_##id)

static const u64 MONT_R2 = 0xFFFFFFFE00000001ull;
__device__ __forceinline__ u64 to_mont(u64 x) { return mont_mul(x, MONT_R2); }
__device__ __forceinline__ u64 from_mont(u64 x) { return mont_mul(x, 1); }
__device__ __forceinline__ X xlift(u64 b) { return X{b, 0, 0}; }
__device__ __forceinline__ X xone() { return X{MONT_ONE, 0, 0}; }

// What `instruction_from_row` gives, as far as the extension needs it.
struct Instr {
    bool valid;
    u32 opcode;
    u32 arg;       // the argument, or 32 if it is larger than that
    int influence; // on the size of the op stack
};

__device__ __forceinline__ Instr instruction_from_row(const ExtCtx &c, u64 row) {
    Instr instruction;
    instruction.valid = false;
    u64 opcode = from_mont(MV(PROCESSOR, CI, row));
    if (opcode >= 256) return instruction;
    u64 arg = from_mont(MV(PROCESSOR, NIA, row));
    if (arg > 32) arg = 32;
    u64 entry = c.instr[opcode * 33 + arg];
    if (entry == 255) return instruction;
    instruction.valid = true;
    instruction.opcode = (u32)opcode;
    instruction.arg = (u32)arg;
    instruction.influence = (int)entry - 64;
    return instruction;
}

__device__ __forceinline__ u64 processor_st(const ExtCtx &c, int i, u64 row) {
    return c.main[(u64)(MC_PROCESSOR_ST0 + i) * c.n + row];
}
__device__ __forceinline__ u64 processor_hv(const ExtCtx &c, int i, u64 row) {
    return c.main[(u64)(MC_PROCESSOR_HV0 + i) * c.n + row];
}
__device__ __forceinline__ X stack_weight(const ExtCtx &c, int i) {
    return ldw(c.chal, CH_StackWeight0 + i);
}

// The registers of the hash table's rate part.
__device__ __forceinline__ void hash_rate_registers(const ExtCtx &c, u64 r, u64 *state) {
    u64 two_pow_16 = to_mont(1ull << 16);
    u64 two_pow_32 = to_mont(1ull << 32);
    u64 two_pow_48 = to_mont(1ull << 48);
    for (int i = 0; i < 4; i++) {
        const u64 *limbs = c.main + (u64)(MC_HASH_State0HighestLkIn + 4 * i) * c.n + r;
        u64 composed = mont_mul(limbs[0], two_pow_48);
        composed = fadd(composed, mont_mul(limbs[c.n], two_pow_32));
        composed = fadd(composed, mont_mul(limbs[2 * c.n], two_pow_16));
        composed = fadd(composed, limbs[3 * c.n]);
        state[i] = mont_mul(composed, HASH_MONTGOMERY_MODULUS_INVERSE_RAW);
    }
    for (int i = 4; i < 10; i++) state[i] = c.main[(u64)(MC_HASH_State4 + i - 4) * c.n + r];
}

__device__ __forceinline__ X hash_compressed_row(const ExtCtx &c, u64 r, int num_registers) {
    u64 state[10];
    hash_rate_registers(c, r, state);
    X sum = X::zero();
    for (int i = 0; i < num_registers; i++) sum = sum + stack_weight(c, i) * B{state[i]};
    return sum;
}

// The factor a row of the processor table contributes to the running product
// of the permutation argument with the op stack table.
__device__ __forceinline__ X processor_op_stack_factor(const ExtCtx &c, u64 r) {
    X factor = xone();
    u64 prev = r - 1;
    if (MV(PROCESSOR, IsPadding, r) == MONT_ONE) return factor;
    Instr instruction = instruction_from_row(c, prev);
    if (!instruction.valid) return factor;

    // shorter stack means relevant information is on top of stack
    u64 shorter = instruction.influence > 0 ? prev : r;
    int delta = instruction.influence < 0 ? -instruction.influence : instruction.influence;
    for (int offset = 0; offset < delta; offset++) {
        u64 underflow_element = processor_st(c, 15 - offset, shorter);
        u64 pointer = fadd(MV(PROCESSOR, OpStackPointer, shorter), to_mont(offset));
        X compressed_row = CHX(OpStackClkWeight) * B{MV(PROCESSOR, CLK, prev)}
                           + CHX(OpStackIb1Weight) * B{MV(PROCESSOR, IB1, prev)}
                           + CHX(OpStackPointerWeight) * B{pointer}
                           + CHX(OpStackFirstUnderflowElementWeight) * B{underflow_element};
        factor = factor * (CHX(OpStackIndeterminate) - compressed_row);
    }
    return factor;
}

// The factor a row of the processor table contributes to the running product
// of the permutation argument with the RAM table, if any.
__device__ __forceinline__ bool processor_ram_factor(const ExtCtx &c, u64 r, X &factor) {
    u64 prev = r - 1;
    if (MV(PROCESSOR, IsPadding, r) == MONT_ONE) return false;
    Instr instruction = instruction_from_row(c, prev);
    if (!instruction.valid) return false;

    u64 pointers[10], values[10];
    int num_accesses = 0;
    u64 instruction_type = to_mont(RAM_INSTRUCTION_TYPE_READ);
    switch (instruction.opcode) {
    case OP_ReadMem:
    case OP_WriteMem: {
        // longer stack means relevant information is on top of stack
        bool is_read = instruction.opcode == OP_ReadMem;
        if (!is_read) instruction_type = to_mont(RAM_INSTRUCTION_TYPE_WRITE);
        u64 longer = is_read ? r : prev;
        int delta = instruction.influence < 0 ? -instruction.influence : instruction.influence;
        u64 pointer = processor_st(c, 0, longer);
        for (int offset = 0; offset < delta; offset++) {
            // `read_mem` leaves the pointer in front of the last-read address
            pointers[offset] = fadd(pointer, to_mont(offset + (is_read ? 1 : 0)));
            values[offset] = processor_st(c, offset + 1, longer);
        }
        num_accesses = delta;
        break;
    }
    case OP_SpongeAbsorbMem: {
        u64 pointer = processor_st(c, 0, prev);
        for (int i = 0; i < 10; i++) pointers[i] = fadd(pointer, to_mont(i));
        for (int i = 0; i < 4; i++) values[i] = processor_st(c, i + 1, r);
        for (int i = 0; i < 6; i++) values[4 + i] = processor_hv(c, i, prev);
        num_accesses = 10;
        break;
    }
    case OP_MerkleStepMem: {
        u64 pointer = processor_st(c, 7, prev);
        for (int i = 0; i < 5; i++) {
            pointers[i] = fadd(pointer, to_mont(i));
            values[i] = processor_hv(c, i, prev);
        }
        num_accesses = 5;
        break;
    }
    case OP_XxDotStep: {
        u64 rhs = processor_st(c, 0, prev), lhs = processor_st(c, 1, prev);
        for (int i = 0; i < 3; i++) {
            pointers[i] = fadd(rhs, to_mont(i));
            pointers[3 + i] = fadd(lhs, to_mont(i));
        }
        for (int i = 0; i < 6; i++) values[i] = processor_hv(c, i, prev);
        num_accesses = 6;
        break;
    }
    case OP_XbDotStep: {
        u64 rhs = processor_st(c, 0, prev), lhs = processor_st(c, 1, prev);
        pointers[0] = rhs;
        for (int i = 0; i < 3; i++) pointers[1 + i] = fadd(lhs, to_mont(i));
        for (int i = 0; i < 4; i++) values[i] = processor_hv(c, i, prev);
        num_accesses = 4;
        break;
    }
    default: return false;
    }
    if (num_accesses == 0) return false;

    X shared = CHX(RamClkWeight) * B{MV(PROCESSOR, CLK, prev)}
               + CHX(RamInstructionTypeWeight) * B{instruction_type};
    factor = xone();
    for (int i = 0; i < num_accesses; i++) {
        X compressed_row = shared + CHX(RamPointerWeight) * B{pointers[i]}
                           + CHX(RamValueWeight) * B{values[i]};
        factor = factor * (CHX(RamIndeterminate) - compressed_row);
    }
    return true;
}

// Whether the RAM table's row `r >= 1` is no padding row and has another RAM
// pointer than the row before it.
__device__ __forceinline__ bool ram_pointer_changes(const ExtCtx &c, u64 r) {
    if (MV(RAM, InstructionType, r) == to_mont(RAM_PADDING_INDICATOR)) return false;
    return MV(RAM, RamPointer, r - 1) != MV(RAM, RamPointer, r);
}

// The map `v -> a·v + b` of the given row for the given column. Returns
// false if the row leaves the value as it is.
__device__ bool ext_affine(int column, u64 r, const ExtCtx &c, X &a, X &b) {
    b = X::zero();
    switch (column) {
    // ---- program table ----
    case AC_PROGRAM_PrepareChunkRunningEvaluation: {
        X indeterminate = CHX(ProgramAttestationPrepareChunkIndeterminate);
        u64 instruction = MV(PROGRAM, Instruction, r);
        if (MV(PROGRAM, IndexInChunk, r) == 0) {
            // the running evaluation is reset at the beginning of a chunk
            a = X::zero();
            b = indeterminate + B{instruction};
        } else {
            a = indeterminate;
            b = xlift(instruction);
        }
        return true;
    }
    case AC_PROGRAM_SendChunkRunningEvaluation: {
        if (MV(PROGRAM, IsTablePadding, r) == MONT_ONE) return false;
        if (MV(PROGRAM, IndexInChunk, r) != to_mont(TIP5_RATE - 1)) return false;
        a = CHX(ProgramAttestationSendChunkIndeterminate);
        b = ldx(c.aux, AC_PROGRAM_PrepareChunkRunningEvaluation, c.n, r);
        return true;
    }

    // ---- processor table ----
    case AC_PROCESSOR_InputTableEvalArg:
    case AC_PROCESSOR_OutputTableEvalArg: {
        if (r == 0) return false;
        bool is_input = column == AC_PROCESSOR_InputTableEvalArg;
        Instr instruction = instruction_from_row(c, r - 1);
        if (!instruction.valid) return false;
        if (instruction.opcode != (is_input ? OP_ReadIo : OP_WriteIo)) return false;
        X indeterminate =
            is_input ? CHX(StandardInputIndeterminate) : CHX(StandardOutputIndeterminate);
        a = xone();
        int num_words = (int)instruction.arg;
        for (int i = 0; i < num_words; i++) {
            // input symbols are on the stack in reverse order
            u64 symbol =
                is_input ? processor_st(c, num_words - 1 - i, r) : processor_st(c, i, r - 1);
            a = a * indeterminate;
            b = b * indeterminate + B{symbol};
        }
        return true;
    }
    case AC_PROCESSOR_OpStackTablePermArg: {
        if (r == 0) return false;
        a = processor_op_stack_factor(c, r);
        return true;
    }
    case AC_PROCESSOR_RamTablePermArg: {
        if (r == 0) return false;
        return processor_ram_factor(c, r, a);
    }
    case AC_PROCESSOR_JumpStackTablePermArg: {
        X compressed_row = CHX(JumpStackClkWeight) * B{MV(PROCESSOR, CLK, r)}
                           + CHX(JumpStackCiWeight) * B{MV(PROCESSOR, CI, r)}
                           + CHX(JumpStackJspWeight) * B{MV(PROCESSOR, JSP, r)}
                           + CHX(JumpStackJsoWeight) * B{MV(PROCESSOR, JSO, r)}
                           + CHX(JumpStackJsdWeight) * B{MV(PROCESSOR, JSD, r)};
        a = CHX(JumpStackIndeterminate) - compressed_row;
        return true;
    }
    case AC_PROCESSOR_HashInputEvalArg: {
        u64 opcode = from_mont(MV(PROCESSOR, CI, r));
        bool is_merkle_step = opcode == OP_MerkleStep || opcode == OP_MerkleStepMem;
        if (opcode != OP_Hash && !is_merkle_step) return false;
        a = CHX(HashInputIndeterminate);
        // `merkle_step` hashes the stack's top and the helper variables, in
        // an order that depends on the node being a left or a right sibling
        bool is_left_sibling = (from_mont(processor_st(c, 5, r)) & 1) == 0;
        for (int i = 0; i < 10; i++) {
            u64 element;
            if (!is_merkle_step) element = processor_st(c, i, r);
            else if ((i < 5) == is_left_sibling) element = processor_st(c, i % 5, r);
            else element = processor_hv(c, i % 5, r);
            b = b + stack_weight(c, i) * B{element};
        }
        return true;
    }
    case AC_PROCESSOR_HashDigestEvalArg: {
        if (r == 0) return false;
        u64 opcode = from_mont(MV(PROCESSOR, CI, r - 1));
        if (opcode != OP_Hash && opcode != OP_MerkleStep && opcode != OP_MerkleStepMem)
            return false;
        a = CHX(HashDigestIndeterminate);
        for (int i = 0; i < 5; i++) b = b + stack_weight(c, i) * B{processor_st(c, i, r)};
        return true;
    }
    case AC_PROCESSOR_SpongeEvalArg: {
        if (r == 0) return false;
        u64 prev = r - 1;
        u64 opcode = from_mont(MV(PROCESSOR, CI, prev));
        X ci_weight = CHX(HashCIWeight);
        switch (opcode) {
        case OP_SpongeInit: b = ci_weight * B{to_mont(OP_SpongeInit)}; break;
        case OP_SpongeAbsorb:
            b = ci_weight * B{to_mont(OP_SpongeAbsorb)};
            for (int i = 0; i < 10; i++) b = b + stack_weight(c, i) * B{processor_st(c, i, prev)};
            break;
        case OP_SpongeAbsorbMem:
            b = ci_weight * B{to_mont(OP_SpongeAbsorb)};
            for (int i = 0; i < 4; i++) b = b + stack_weight(c, i) * B{processor_st(c, i + 1, r)};
            for (int i = 0; i < 6; i++)
                b = b + stack_weight(c, 4 + i) * B{processor_hv(c, i, prev)};
            break;
        case OP_SpongeSqueeze:
            b = ci_weight * B{to_mont(OP_SpongeSqueeze)};
            for (int i = 0; i < 10; i++) b = b + stack_weight(c, i) * B{processor_st(c, i, r)};
            break;
        default: return false;
        }
        a = CHX(SpongeIndeterminate);
        return true;
    }

    // ---- op stack table ----
    case AC_OP_STACK_RunningProductPermArg: {
        if (MV(OP_STACK, IB1ShrinkStack, r) == to_mont(OP_STACK_PADDING_VALUE)) return false;
        X compressed_row =
            CHX(OpStackClkWeight) * B{MV(OP_STACK, CLK, r)}
            + CHX(OpStackIb1Weight) * B{MV(OP_STACK, IB1ShrinkStack, r)}
            + CHX(OpStackPointerWeight) * B{MV(OP_STACK, StackPointer, r)}
            + CHX(OpStackFirstUnderflowElementWeight) * B{MV(OP_STACK, FirstUnderflowElement, r)};
        a = CHX(OpStackIndeterminate) - compressed_row;
        return true;
    }

    // ---- RAM table ----
    case AC_RAM_RunningProductOfRAMP: {
        if (r > 0 && !ram_pointer_changes(c, r)) return false;
        a = CHX(RamTableBezoutRelationIndeterminate) - B{MV(RAM, RamPointer, r)};
        return true;
    }
    case AC_RAM_FormalDerivative: {
        if (r == 0 || !ram_pointer_changes(c, r)) return false;
        a = CHX(RamTableBezoutRelationIndeterminate) - B{MV(RAM, RamPointer, r)};
        b = ldx(c.aux, AC_RAM_RunningProductOfRAMP, c.n, r - 1);
        return true;
    }
    case AC_RAM_BezoutCoefficient0:
    case AC_RAM_BezoutCoefficient1: {
        // The first row sets the value: the column starts from zero.
        if (r > 0 && !ram_pointer_changes(c, r)) return false;
        a = CHX(RamTableBezoutRelationIndeterminate);
        b = xlift(column == AC_RAM_BezoutCoefficient0
                      ? MV(RAM, BezoutCoefficientPolynomialCoefficient0, r)
                      : MV(RAM, BezoutCoefficientPolynomialCoefficient1, r));
        return true;
    }
    case AC_RAM_RunningProductPermArg: {
        u64 instruction_type = MV(RAM, InstructionType, r);
        if (instruction_type == to_mont(RAM_PADDING_INDICATOR)) return false;
        X compressed_row = CHX(RamClkWeight) * B{MV(RAM, CLK, r)}
                           + CHX(RamInstructionTypeWeight) * B{instruction_type}
                           + CHX(RamPointerWeight) * B{MV(RAM, RamPointer, r)}
                           + CHX(RamValueWeight) * B{MV(RAM, RamValue, r)};
        a = CHX(RamIndeterminate) - compressed_row;
        return true;
    }

    // ---- jump stack table ----
    case AC_JUMP_STACK_RunningProductPermArg: {
        X compressed_row = CHX(JumpStackClkWeight) * B{MV(JUMP_STACK, CLK, r)}
                           + CHX(JumpStackCiWeight) * B{MV(JUMP_STACK, CI, r)}
                           + CHX(JumpStackJspWeight) * B{MV(JUMP_STACK, JSP, r)}
                           + CHX(JumpStackJsoWeight) * B{MV(JUMP_STACK, JSO, r)}
                           + CHX(JumpStackJsdWeight) * B{MV(JUMP_STACK, JSD, r)};
        a = CHX(JumpStackIndeterminate) - compressed_row;
        return true;
    }

    // ---- hash table ----
    case AC_HASH_ReceiveChunkRunningEvaluation: {
        if (MV(HASH, Mode, r) != to_mont(HASH_MODE_PROGRAM_HASHING)) return false;
        if (MV(HASH, RoundNumber, r) != 0) return false;
        // the chunk's running evaluation, starting from the default initial
        X indeterminate = CHX(ProgramAttestationPrepareChunkIndeterminate);
        u64 state[10];
        hash_rate_registers(c, r, state);
        b = xone();
        for (int i = 0; i < 10; i++) b = indeterminate * b + B{state[i]};
        a = CHX(ProgramAttestationSendChunkIndeterminate);
        return true;
    }
    case AC_HASH_HashInputRunningEvaluation: {
        if (MV(HASH, Mode, r) != to_mont(HASH_MODE_HASH)) return false;
        if (MV(HASH, RoundNumber, r) != 0) return false;
        a = CHX(HashInputIndeterminate);
        b = hash_compressed_row(c, r, 10);
        return true;
    }
    case AC_HASH_HashDigestRunningEvaluation: {
        if (MV(HASH, Mode, r) != to_mont(HASH_MODE_HASH)) return false;
        if (MV(HASH, RoundNumber, r) != to_mont(HASH_NUM_ROUNDS)) return false;
        a = CHX(HashDigestIndeterminate);
        b = hash_compressed_row(c, r, 5);
        return true;
    }
    case AC_HASH_SpongeRunningEvaluation: {
        if (MV(HASH, Mode, r) != to_mont(HASH_MODE_SPONGE)) return false;
        if (MV(HASH, RoundNumber, r) != 0) return false;
        u64 instruction = MV(HASH, CI, r);
        a = CHX(SpongeIndeterminate);
        b = CHX(HashCIWeight) * B{instruction};
        if (instruction != to_mont(OP_SpongeInit)) b = b + hash_compressed_row(c, r, 10);
        return true;
    }

    // ---- lookup table ----
    case AC_LOOKUP_PublicEvaluationArgument: {
        if (MV(LOOKUP, IsPadding, r) == MONT_ONE) return false;
        a = CHX(LookupTablePublicIndeterminate);
        b = xlift(MV(LOOKUP, LookOut, r));
        return true;
    }
    default: return false;
    }
}

// The fractions that the given row adds to the given log derivative: writes
// their denominators and numerators, and returns how many there are (at most
// two).
__device__ int ext_fractions(int column, u64 r, const ExtCtx &c, X *den, X *num) {
    num[0] = xone();
    num[1] = xone();

    // the cascade lookups of the hash table's state limbs
    if (column >= AC_HASH_CascadeState0HighestClientLogDerivative
        && column <= AC_HASH_CascadeState3LowestClientLogDerivative) {
        if (MV(HASH, Mode, r) == to_mont(HASH_MODE_PAD)) return 0;
        if (MV(HASH, RoundNumber, r) == to_mont(HASH_NUM_ROUNDS)) return 0;
        if (MV(HASH, CI, r) == to_mont(OP_SpongeInit)) return 0;
        int limb = column - AC_HASH_CascadeState0HighestClientLogDerivative;
        u64 look_in = c.main[(u64)(MC_HASH_State0HighestLkIn + limb) * c.n + r];
        u64 look_out = c.main[(u64)(MC_HASH_State0HighestLkOut + limb) * c.n + r];
        den[0] = CHX(HashCascadeLookupIndeterminate) - CHX(HashCascadeLookInWeight) * B{look_in}
                 - CHX(HashCascadeLookOutWeight) * B{look_out};
        return 1;
    }

    switch (column) {
    case AC_PROGRAM_InstructionLookupServerLogDerivative: {
        // every row records the contributions of all the rows before it
        if (r == 0) return 0;
        u64 prev = r - 1;
        if (MV(PROGRAM, IsHashInputPadding, prev) == MONT_ONE) return 0;
        X compressed_row = CHX(ProgramAddressWeight) * B{MV(PROGRAM, Address, prev)}
                           + CHX(ProgramInstructionWeight) * B{MV(PROGRAM, Instruction, prev)}
                           + CHX(ProgramNextInstructionWeight) * B{MV(PROGRAM, Instruction, r)};
        den[0] = CHX(InstructionLookupIndeterminate) - compressed_row;
        num[0] = xlift(MV(PROGRAM, LookupMultiplicity, prev));
        return 1;
    }
    case AC_PROCESSOR_InstructionLookupClientLogDerivative: {
        if (MV(PROCESSOR, IsPadding, r) == MONT_ONE) return 0;
        X compressed_row = CHX(ProgramAddressWeight) * B{MV(PROCESSOR, IP, r)}
                           + CHX(ProgramInstructionWeight) * B{MV(PROCESSOR, CI, r)}
                           + CHX(ProgramNextInstructionWeight) * B{MV(PROCESSOR, NIA, r)};
        den[0] = CHX(InstructionLookupIndeterminate) - compressed_row;
        return 1;
    }
    case AC_PROCESSOR_U32LookupClientLogDerivative: {
        if (r == 0) return 0;
        u64 prev = r - 1;
        u64 previous_ci = MV(PROCESSOR, CI, prev);
        u64 opcode = from_mont(previous_ci);
        u64 st0_prev = processor_st(c, 0, prev), st1_prev = processor_st(c, 1, prev);
        u64 st0 = processor_st(c, 0, r), st1 = processor_st(c, 1, r);
        X indeterminate = CHX(U32Indeterminate);
        X lhs_weight = CHX(U32LhsWeight), rhs_weight = CHX(U32RhsWeight);
        X ci_weight = CHX(U32CiWeight), result_weight = CHX(U32ResultWeight);
        switch (opcode) {
        case OP_Split:
            den[0] = indeterminate
                     - (lhs_weight * B{st0} + rhs_weight * B{st1} + ci_weight * B{previous_ci});
            return 1;
        case OP_Lt:
        case OP_And:
        case OP_Pow:
            den[0] = indeterminate
                     - (lhs_weight * B{st0_prev} + rhs_weight * B{st1_prev}
                        + ci_weight * B{previous_ci} + result_weight * B{st0});
            return 1;
        case OP_Xor: {
            // a ^ b = a + b - 2·(a & b): the u32 table gets the `and`
            u64 two_inverse = finv(to_mont(2));
            u64 and_result = mont_mul(fsub(fadd(st0_prev, st1_prev), st0), two_inverse);
            den[0] = indeterminate
                     - (lhs_weight * B{st0_prev} + rhs_weight * B{st1_prev}
                        + ci_weight * B{to_mont(OP_And)} + result_weight * B{and_result});
            return 1;
        }
        case OP_Log2Floor:
        case OP_PopCount:
            den[0] = indeterminate
                     - (lhs_weight * B{st0_prev} + ci_weight * B{previous_ci}
                        + result_weight * B{st0});
            return 1;
        case OP_DivMod:
            // one lookup for the `lt` check, one for the range check
            den[0] = indeterminate
                     - (lhs_weight * B{st0} + rhs_weight * B{st1_prev}
                        + ci_weight * B{to_mont(OP_Lt)} + result_weight);
            den[1] = indeterminate
                     - (lhs_weight * B{st0_prev} + rhs_weight * B{st1}
                        + ci_weight * B{to_mont(OP_Split)});
            return 2;
        case OP_MerkleStep:
        case OP_MerkleStepMem:
            den[0] = indeterminate
                     - (lhs_weight * B{processor_st(c, 5, prev)}
                        + rhs_weight * B{processor_st(c, 5, r)}
                        + ci_weight * B{to_mont(OP_Split)});
            return 1;
        default: return 0;
        }
    }
    case AC_PROCESSOR_ClockJumpDifferenceLookupServerLogDerivative: {
        u64 multiplicity = MV(PROCESSOR, ClockJumpDifferenceLookupMultiplicity, r);
        if (multiplicity == 0) return 0;
        den[0] = CHX(ClockJumpDifferenceLookupIndeterminate) - B{MV(PROCESSOR, CLK, r)};
        num[0] = xlift(multiplicity);
        return 1;
    }
    case AC_OP_STACK_ClockJumpDifferenceLookupClientLogDerivative: {
        if (r == 0) return 0;
        if (MV(OP_STACK, IB1ShrinkStack, r) == to_mont(OP_STACK_PADDING_VALUE)) return 0;
        if (MV(OP_STACK, StackPointer, r - 1) != MV(OP_STACK, StackPointer, r)) return 0;
        u64 difference = fsub(MV(OP_STACK, CLK, r), MV(OP_STACK, CLK, r - 1));
        den[0] = CHX(ClockJumpDifferenceLookupIndeterminate) - B{difference};
        return 1;
    }
    case AC_RAM_ClockJumpDifferenceLookupClientLogDerivative: {
        if (r == 0) return 0;
        if (MV(RAM, InstructionType, r) == to_mont(RAM_PADDING_INDICATOR)) return 0;
        if (MV(RAM, RamPointer, r - 1) != MV(RAM, RamPointer, r)) return 0;
        u64 difference = fsub(MV(RAM, CLK, r), MV(RAM, CLK, r - 1));
        den[0] = CHX(ClockJumpDifferenceLookupIndeterminate) - B{difference};
        return 1;
    }
    case AC_JUMP_STACK_ClockJumpDifferenceLookupClientLogDerivative: {
        if (r == 0) return 0;
        if (MV(JUMP_STACK, JSP, r - 1) != MV(JUMP_STACK, JSP, r)) return 0;
        u64 difference = fsub(MV(JUMP_STACK, CLK, r), MV(JUMP_STACK, CLK, r - 1));
        den[0] = CHX(ClockJumpDifferenceLookupIndeterminate) - B{difference};
        return 1;
    }
    case AC_CASCADE_HashTableServerLogDerivative: {
        if (MV(CASCADE, IsPadding, r) == MONT_ONE) return 0;
        u64 two_pow_8 = to_mont(1 << 8);
        u64 look_in = fadd(mont_mul(two_pow_8, MV(CASCADE, LookInHi, r)), MV(CASCADE, LookInLo, r));
        u64 look_out =
            fadd(mont_mul(two_pow_8, MV(CASCADE, LookOutHi, r)), MV(CASCADE, LookOutLo, r));
        den[0] = CHX(HashCascadeLookupIndeterminate)
                 - (CHX(HashCascadeLookInWeight) * B{look_in}
                    + CHX(HashCascadeLookOutWeight) * B{look_out});
        num[0] = xlift(MV(CASCADE, LookupMultiplicity, r));
        return 1;
    }
    case AC_CASCADE_LookupTableClientLogDerivative: {
        if (MV(CASCADE, IsPadding, r) == MONT_ONE) return 0;
        X indeterminate = CHX(CascadeLookupIndeterminate);
        X in_weight = CHX(LookupTableInputWeight), out_weight = CHX(LookupTableOutputWeight);
        den[0] = indeterminate
                 - (in_weight * B{MV(CASCADE, LookInLo, r)}
                    + out_weight * B{MV(CASCADE, LookOutLo, r)});
        den[1] = indeterminate
                 - (in_weight * B{MV(CASCADE, LookInHi, r)}
                    + out_weight * B{MV(CASCADE, LookOutHi, r)});
        return 2;
    }
    case AC_LOOKUP_CascadeTableServerLogDerivative: {
        if (MV(LOOKUP, IsPadding, r) == MONT_ONE) return 0;
        den[0] = CHX(CascadeLookupIndeterminate)
                 - (CHX(LookupTableInputWeight) * B{MV(LOOKUP, LookIn, r)}
                    + CHX(LookupTableOutputWeight) * B{MV(LOOKUP, LookOut, r)});
        num[0] = xlift(MV(LOOKUP, LookupMultiplicity, r));
        return 1;
    }
    case AC_U32_LookupServerLogDerivative: {
        if (MV(U32, CopyFlag, r) != MONT_ONE) return 0;
        den[0] = CHX(U32Indeterminate)
                 - (CHX(U32CiWeight) * B{MV(U32, CI, r)} + CHX(U32LhsWeight) * B{MV(U32, LHS, r)}
                    + CHX(U32RhsWeight) * B{MV(U32, RHS, r)}
                    + CHX(U32ResultWeight) * B{MV(U32, Result, r)});
        num[0] = xlift(MV(U32, LookupMultiplicity, r));
        return 1;
    }
    default: return 0;
    }
}

__device__ __forceinline__ void store_aux(u64 *aux, u64 column, u64 n, u64 r, X value) {
    u64 *p = aux + 3 * column * n + r;
    p[0] = value.c0;
    p[n] = value.c1;
    p[2 * n] = value.c2;
}

// The rows' terms of log derivatives: for every column in `columns`, the sum
// of the row's fractions. A thread handles a batch of rows of one column and
// inverts all their denominators at once.
//
// The batches of 32 neighboring threads interleave: together, they cover
// 1024 consecutive rows, and row `i` of each of their batches are 32
// consecutive rows. That makes the threads' reads and writes neighbors.
// `batch_sums` gets the sum of every batch's terms.
#define EXT_BATCH_ROWS 32
#define EXT_BATCH_GROUP_ROWS (32 * EXT_BATCH_ROWS)
__device__ __forceinline__ u64 ext_batch_row(u64 batch, int i, u64 n) {
    if (n < EXT_BATCH_GROUP_ROWS) return batch * EXT_BATCH_ROWS + i;
    return (batch / 32) * EXT_BATCH_GROUP_ROWS + batch % 32 + 32 * (u64)i;
}
__global__ void k_ext_terms(const u64 *columns, u64 num_columns, ExtCtx c, u64 *aux_out,
                            u64 *batch_sums) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 num_batches = (c.n + EXT_BATCH_ROWS - 1) / EXT_BATCH_ROWS;
    if (t >= num_columns * num_batches) return;
    int column = (int)columns[t / num_batches];
    u64 batch = t % num_batches;

    X den[2 * EXT_BATCH_ROWS], num[2 * EXT_BATCH_ROWS], products[2 * EXT_BATCH_ROWS];
    int counts[EXT_BATCH_ROWS];
    int total = 0;
    for (int i = 0; i < EXT_BATCH_ROWS; i++) {
        u64 r = ext_batch_row(batch, i, c.n);
        counts[i] = 0;
        if (r >= c.n) continue;
        X row_den[2], row_num[2];
        int count = ext_fractions(column, r, c, row_den, row_num);
        for (int k = 0; k < count; k++) {
            den[total] = row_den[k];
            num[total] = row_num[k];
            total++;
        }
        counts[i] = count;
    }

    // batch inversion: the denominators become their inverses
    if (total > 0) {
        products[0] = den[0];
        for (int j = 1; j < total; j++) products[j] = products[j - 1] * den[j];
        X inverse = xinv(products[total - 1]);
        for (int j = total - 1; j > 0; j--) {
            X inverse_of_den = inverse * products[j - 1];
            inverse = inverse * den[j];
            den[j] = inverse_of_den;
        }
        den[0] = inverse;
    }

    int j = 0;
    X sum = X::zero();
    for (int i = 0; i < EXT_BATCH_ROWS; i++) {
        u64 r = ext_batch_row(batch, i, c.n);
        if (r >= c.n) continue;
        X term = X::zero();
        for (int k = 0; k < counts[i]; k++, j++) term = term + num[j] * den[j];
        store_aux(aux_out, column, c.n, r, term);
        sum = sum + term;
    }
    batch_sums[3 * t] = sum.c0;
    batch_sums[3 * t + 1] = sum.c1;
    batch_sums[3 * t + 2] = sum.c2;
}

// out[column index][chunk] = the sum of the column's values in the chunk,
// from the sums of the batches of `k_ext_terms`. A chunk's batches are
// neighbors.
__global__ void k_ext_sum_batches(const u64 *batch_sums, u64 num_columns, u64 num_batches,
                                  u64 batches_per_chunk, u64 *out) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 num_chunks = num_batches / batches_per_chunk;
    if (t >= num_columns * num_chunks) return;
    u64 column_index = t / num_chunks, chunk = t % num_chunks;
    u64 first = column_index * num_batches + chunk * batches_per_chunk;
    X sum = X::zero();
    for (u64 b = first; b < first + batches_per_chunk; b++) sum = sum + ldw(batch_sums, b);
    out[3 * t] = sum.c0;
    out[3 * t + 1] = sum.c1;
    out[3 * t + 2] = sum.c2;
}

// out[column index][chunk] = the sum of the column's values in the chunk
__global__ void k_ext_sum_chunks(const u64 *columns, u64 num_columns, const u64 *aux, u64 n,
                                 u64 chunk_len, u64 *out) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 num_chunks = n / chunk_len;
    if (t >= num_columns * num_chunks) return;
    u64 column = columns[t / num_chunks];
    u64 first_row = (t % num_chunks) * chunk_len;
    X sum = X::zero();
    for (u64 r = first_row; r < first_row + chunk_len; r++) sum = sum + ldx(aux, column, n, r);
    out[3 * t] = sum.c0;
    out[3 * t + 1] = sum.c1;
    out[3 * t + 2] = sum.c2;
}

// Turns the columns' values into their running sums, given the running sum
// from before every chunk.
__global__ void k_ext_sum_fill(const u64 *columns, u64 num_columns, u64 *aux, u64 n,
                               u64 chunk_len, const u64 *initials) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 num_chunks = n / chunk_len;
    if (t >= num_columns * num_chunks) return;
    u64 column = columns[t / num_chunks];
    u64 first_row = (t % num_chunks) * chunk_len;
    X sum = ldw(initials, t);
    for (u64 r = first_row; r < first_row + chunk_len; r++) {
        sum = sum + ldx(aux, column, n, r);
        store_aux(aux, column, n, r, sum);
    }
}

// Like `k_ext_sum_fill`, for chunks of `EXT_FILL_ROWS` rows, and with all
// reads and writes coalesced: sums of extension field elements are sums of
// their coefficients, so a block of threads copies a chunk of one
// coefficient's column to shared memory, where every thread sums up its few
// rows before the block's first thread adds up the threads' sums. A block
// handles `chunks_per_block` chunks.
#define EXT_FILL_ROWS 1024
__global__ void k_ext_sum_fill_coalesced(const u64 *columns, u64 num_columns, u64 *aux, u64 n,
                                         const u64 *initials, u64 chunks_per_block) {
    const int ROWS = EXT_FILL_ROWS, ROWS_PER_THREAD = ROWS / 256;
    __shared__ u64 tile[ROWS];
    __shared__ u64 before[256];
    u64 num_chunks = n / ROWS;
    for (u64 i = 0; i < chunks_per_block; i++) {
        // chunks of all coefficients of all columns are numbered consecutively
        u64 index = blockIdx.x * chunks_per_block + i;
        u64 chunk = index % num_chunks, coefficient = (index / num_chunks) % 3;
        u64 column_index = index / (3 * num_chunks);
        u64 *global = aux + (3 * columns[column_index] + coefficient) * n + chunk * ROWS;
        for (int e = threadIdx.x; e < ROWS; e += blockDim.x) tile[e] = global[e];
        __syncthreads();

        u64 *rows = tile + ROWS_PER_THREAD * threadIdx.x;
        u64 sum = 0;
        for (int k = 0; k < ROWS_PER_THREAD; k++) {
            sum = fadd(sum, rows[k]);
            rows[k] = sum;
        }
        before[threadIdx.x] = sum;
        __syncthreads();
        // every thread's entry becomes the sum of everything before its rows
        if (threadIdx.x == 0) {
            u64 running = initials[3 * (column_index * num_chunks + chunk) + coefficient];
            for (int t = 0; t < 256; t++) {
                u64 of_thread = before[t];
                before[t] = running;
                running = fadd(running, of_thread);
            }
        }
        __syncthreads();
        for (int k = 0; k < ROWS_PER_THREAD; k++) rows[k] = fadd(rows[k], before[threadIdx.x]);
        __syncthreads();
        for (int e = threadIdx.x; e < ROWS; e += blockDim.x) global[e] = tile[e];
        __syncthreads();
    }
}

// out[column index][chunk] = the composition (a, b) of the chunk's rows' maps
__global__ void k_ext_affine_chunks(const u64 *columns, u64 num_columns, ExtCtx c, u64 chunk_len,
                                    u64 *out) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 num_chunks = c.n / chunk_len;
    if (t >= num_columns * num_chunks) return;
    int column = (int)columns[t / num_chunks];
    u64 first_row = (t % num_chunks) * chunk_len;
    X a_total = xone(), b_total = X::zero();
    for (u64 r = first_row; r < first_row + chunk_len; r++) {
        X a, b;
        if (!ext_affine(column, r, c, a, b)) continue;
        a_total = a * a_total;
        b_total = a * b_total + b;
    }
    u64 *o = out + 6 * t;
    o[0] = a_total.c0;
    o[1] = a_total.c1;
    o[2] = a_total.c2;
    o[3] = b_total.c0;
    o[4] = b_total.c1;
    o[5] = b_total.c2;
}

// Writes the columns' running values, given the running value from before
// every chunk.
__global__ void k_ext_affine_fill(const u64 *columns, u64 num_columns, ExtCtx c, u64 chunk_len,
                                  const u64 *initials, u64 *aux_out) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 num_chunks = c.n / chunk_len;
    if (t >= num_columns * num_chunks) return;
    int column = (int)columns[t / num_chunks];
    u64 first_row = (t % num_chunks) * chunk_len;
    X value = ldw(initials, t);
    for (u64 r = first_row; r < first_row + chunk_len; r++) {
        X a, b;
        if (ext_affine(column, r, c, a, b)) value = a * value + b;
        store_aux(aux_out, column, c.n, r, value);
    }
}

// Like `k_ext_affine_chunks`, but also keeps the composition of the maps of
// the chunk's rows up to and including every row: `prefixes` holds six words
// per row of every column. With those, the columns' values follow without
// evaluating the maps again; see `k_ext_affine_apply`.
__global__ void k_ext_affine_prefixes(const u64 *columns, u64 num_columns, ExtCtx c, u64 chunk_len,
                                      u64 *prefixes, u64 *out) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 num_chunks = c.n / chunk_len;
    if (t >= num_columns * num_chunks) return;
    u64 column_index = t / num_chunks;
    int column = (int)columns[column_index];
    u64 first_row = (t % num_chunks) * chunk_len;
    X a_total = xone(), b_total = X::zero();
    for (u64 r = first_row; r < first_row + chunk_len; r++) {
        X a, b;
        if (ext_affine(column, r, c, a, b)) {
            a_total = a * a_total;
            b_total = a * b_total + b;
        }
        u64 *p = prefixes + 6 * (column_index * c.n + r);
        p[0] = a_total.c0;
        p[1] = a_total.c1;
        p[2] = a_total.c2;
        p[3] = b_total.c0;
        p[4] = b_total.c1;
        p[5] = b_total.c2;
    }
    u64 *o = out + 6 * t;
    o[0] = a_total.c0;
    o[1] = a_total.c1;
    o[2] = a_total.c2;
    o[3] = b_total.c0;
    o[4] = b_total.c1;
    o[5] = b_total.c2;
}

// Writes the columns' running values, given the running value from before
// every chunk and the prefixes of `k_ext_affine_prefixes`.
__global__ void k_ext_affine_apply(const u64 *columns, u64 num_columns, u64 n, u64 chunk_len,
                                   const u64 *prefixes, const u64 *initials, u64 *aux_out) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= num_columns * n) return;
    u64 column_index = t / n, r = t % n;
    u64 num_chunks = n / chunk_len;
    X initial = ldw(initials, column_index * num_chunks + r / chunk_len);
    const u64 *p = prefixes + 6 * t;
    X value = X{p[0], p[1], p[2]} * initial + X{p[3], p[4], p[5]};
    store_aux(aux_out, columns[column_index], n, r, value);
}
