// Creation of the main table's original tables from the execution trace,
// including their padding. Mirrors the `fill` and `pad` functions of Triton
// VM's tables.
//
// The traces arrive the way the VM records them: row-major, one row per
// event, in the order of the clock. The table's columns are written to a
// column-major table with `n` rows; `out[column * n + row]`.
#pragma once
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include "extension_constants.cuh"

#define TAB_OUT(table, column, row) out[(u64)(MC_##table##_##column) * n + (row)]

// The widths of the tables' traces: their numbers of main columns.
#define PROCESSOR_WIDTH (MC_PROCESSOR_ClockJumpDifferenceLookupMultiplicity - MC_PROCESSOR_CLK + 1)
#define OP_STACK_WIDTH (MC_OP_STACK_FirstUnderflowElement - MC_OP_STACK_CLK + 1)
#define RAM_WIDTH (MC_RAM_BezoutCoefficientPolynomialCoefficient1 - MC_RAM_CLK + 1)

// out[r] = the canonical value of column `column` of row `min(r, rows - 1)`
// of a row-major trace.
__global__ void k_tab_keys(const u64 *trace, u64 rows, u64 width, u64 column, u64 len, u64 *out) {
    u64 r = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= len) return;
    u64 row = r < rows ? r : rows - 1;
    out[r] = from_mont(trace[row * width + column]);
}

// flags[r] = whether sorted row `r` has another key than sorted row `r - 1`
__global__ void k_tab_group_flags(const u64 *keys, const u64 *perm, u64 len, u64 *flags) {
    u64 r = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= len) return;
    flags[r] = r > 0 && keys[perm[r]] != keys[perm[r - 1]];
}

// Counts the clock jump differences of a table that is sorted by `keys`
// first and by the clock second: for all neighboring sorted rows with equal
// keys, both of which are among the first `num_real` rows of the trace,
// counts[difference of their clocks] goes up by one. Without `clocks`, a
// row's clock is its index in the trace.
__global__ void k_tab_clock_jump_differences(const u64 *keys, const u64 *clocks, const u64 *perm,
                                             u64 len, u64 num_real, unsigned long long *counts) {
    u64 r = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (r == 0 || r >= len) return;
    u64 previous = perm[r - 1], current = perm[r];
    if (previous >= num_real || current >= num_real) return;
    if (keys[previous] != keys[current]) return;
    u64 difference = clocks ? clocks[current] - clocks[previous] : current - previous;
    atomicAdd(counts + difference, 1ull);
}

// The processor table: the trace, with the clock jump differences'
// multiplicities, and padding.
__global__ void k_tab_processor(const u64 *trace, u64 rows, u64 n, const u64 *counts, u64 *out) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n * PROCESSOR_WIDTH) return;
    u64 r = t % n, j = t / n;
    u64 column = MC_PROCESSOR_CLK + j;
    bool is_padding = r >= rows;
    u64 value = trace[(is_padding ? rows - 1 : r) * PROCESSOR_WIDTH + j];
    if (column == MC_PROCESSOR_ClockJumpDifferenceLookupMultiplicity) {
        u64 count = is_padding ? 0 : counts[r];
        // The jump stack table looks up clock jump difference 1 once per
        // padding row.
        if (r == 1) count += n - rows;
        value = to_mont(count);
    } else if (is_padding && column == MC_PROCESSOR_IsPadding) {
        value = MONT_ONE;
    } else if (is_padding && column == MC_PROCESSOR_CLK) {
        value = to_mont(r);
    }
    out[column * n + r] = value;
}

// The op stack table: the trace's rows, sorted, and padding.
__global__ void k_tab_op_stack(const u64 *trace, const u64 *perm, u64 rows, u64 n, u64 *out) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n * OP_STACK_WIDTH) return;
    u64 r = t % n, j = t / n;
    u64 column = MC_OP_STACK_CLK + j;
    u64 value;
    if (r < rows) {
        value = trace[perm[r] * OP_STACK_WIDTH + j];
    } else {
        // padding repeats the last row, or starts from the initial stack
        value = rows > 0 ? trace[perm[rows - 1] * OP_STACK_WIDTH + j] : 0;
        if (column == MC_OP_STACK_IB1ShrinkStack) value = to_mont(OP_STACK_PADDING_VALUE);
        if (rows == 0 && column == MC_OP_STACK_StackPointer) value = to_mont(16);
    }
    out[column * n + r] = value;
}

// The RAM table without the Bézout coefficients: the trace's rows, sorted,
// the inverses of the differences of consecutive RAM pointers, and padding.
__global__ void k_tab_ram(const u64 *trace, const u64 *perm, u64 rows, u64 n, u64 *out) {
    u64 r = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    u64 source = r < rows ? r : rows - 1;
    u64 clk = 0, type = to_mont(RAM_PADDING_INDICATOR), pointer = 0, value = 0, inverse = 0;
    if (rows > 0) {
        const u64 *row = trace + perm[source] * RAM_WIDTH;
        clk = row[MC_RAM_CLK - MC_RAM_CLK];
        pointer = row[MC_RAM_RamPointer - MC_RAM_CLK];
        value = row[MC_RAM_RamValue - MC_RAM_CLK];
        if (r < rows) type = row[MC_RAM_InstructionType - MC_RAM_CLK];
        if (r + 1 < rows) {
            u64 next_pointer = trace[perm[r + 1] * RAM_WIDTH + MC_RAM_RamPointer - MC_RAM_CLK];
            if (next_pointer != pointer) inverse = finv(fsub(next_pointer, pointer));
        }
    }
    TAB_OUT(RAM, CLK, r) = clk;
    TAB_OUT(RAM, InstructionType, r) = type;
    TAB_OUT(RAM, RamPointer, r) = pointer;
    TAB_OUT(RAM, RamValue, r) = value;
    TAB_OUT(RAM, InverseOfRampDifference, r) = inverse;
}

// The RAM table's Bézout coefficients: the rows of the `k`-th group of equal
// RAM pointers hold the coefficients of degree `num_groups - 1 - k`.
// `groups[r]` is the group of sorted row `r`.
__global__ void k_tab_ram_bezout(const u64 *groups, u64 rows, u64 num_groups,
                                 const u64 *coefficients_0, const u64 *coefficients_1, u64 n,
                                 u64 *out) {
    u64 r = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    u64 coefficient_0 = 0, coefficient_1 = MONT_ONE;
    if (rows > 0) {
        u64 group = groups[r < rows ? r : rows - 1];
        coefficient_0 = coefficients_0[num_groups - 1 - group];
        coefficient_1 = coefficients_1[num_groups - 1 - group];
    }
    TAB_OUT(RAM, BezoutCoefficientPolynomialCoefficient0, r) = coefficient_0;
    TAB_OUT(RAM, BezoutCoefficientPolynomialCoefficient1, r) = coefficient_1;
}

// The jump stack table, from the processor's trace. Row `perm[r]` of the
// trace, padded to `n` rows by repeating its last row with increasing clock,
// becomes row `r`: sorting those rows by the jump stack pointer puts the
// padding where it belongs.
__global__ void k_tab_jump_stack(const u64 *trace, const u64 *perm, u64 rows, u64 n, u64 *out) {
    u64 r = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    u64 source = perm[r];
    const u64 *row = trace + (source < rows ? source : rows - 1) * PROCESSOR_WIDTH;
    TAB_OUT(JUMP_STACK, CLK, r) = to_mont(source);
    TAB_OUT(JUMP_STACK, CI, r) = row[MC_PROCESSOR_CI - MC_PROCESSOR_CLK];
    TAB_OUT(JUMP_STACK, JSP, r) = row[MC_PROCESSOR_JSP - MC_PROCESSOR_CLK];
    TAB_OUT(JUMP_STACK, JSO, r) = row[MC_PROCESSOR_JSO - MC_PROCESSOR_CLK];
    TAB_OUT(JUMP_STACK, JSD, r) = row[MC_PROCESSOR_JSD - MC_PROCESSOR_CLK];
}

// The program table. `words` are the program's `program_len` words;
// `inverses[i]` is the inverse-or-zero of `TIP5_RATE - 1 - i`.
__global__ void k_tab_program(const u64 *words, const u64 *multiplicities, u64 program_len,
                              u64 padded_program_len, const u64 *inverses, u64 n, u64 *out) {
    u64 r = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    u64 index_in_chunk = r % TIP5_RATE;
    // the program is padded with a one, followed by zeros
    u64 instruction = r < program_len ? words[r] : r == program_len ? MONT_ONE : 0;
    TAB_OUT(PROGRAM, Address, r) = to_mont(r);
    TAB_OUT(PROGRAM, Instruction, r) = instruction;
    TAB_OUT(PROGRAM, LookupMultiplicity, r) = r < program_len ? to_mont(multiplicities[r]) : 0;
    TAB_OUT(PROGRAM, IndexInChunk, r) = to_mont(index_in_chunk);
    TAB_OUT(PROGRAM, MaxMinusIndexInChunkInv, r) = inverses[index_in_chunk];
    TAB_OUT(PROGRAM, IsHashInputPadding, r) = r < program_len ? 0 : MONT_ONE;
    TAB_OUT(PROGRAM, IsTablePadding, r) = r < padded_program_len ? 0 : MONT_ONE;
}

// The hash table: the traces of program hashing, the Sponge instructions, and
// instruction `hash`, in that order in `trace`, with their modes, and
// padding rows, which are the given template.
__global__ void k_tab_hash(const u64 *trace, u64 width, u64 program_hash_rows, u64 sponge_rows,
                           u64 hash_rows, const u64 *padding_row, u64 n, u64 *out) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n * width) return;
    u64 r = t % n, j = t / n;
    u64 column = MC_HASH_Mode + j;
    u64 rows = program_hash_rows + sponge_rows + hash_rows;
    u64 value;
    if (r >= rows) {
        value = padding_row[j];
    } else if (column == MC_HASH_Mode) {
        value = to_mont(r < program_hash_rows ? HASH_MODE_PROGRAM_HASHING
                        : r < program_hash_rows + sponge_rows ? HASH_MODE_SPONGE
                        : HASH_MODE_HASH);
    } else {
        value = trace[r * width + j];
    }
    out[column * n + r] = value;
}

// The cascade table: one row per 16-bit limb that was looked up, and
// padding. `lookup[b]` is Tip5's lookup table.
__global__ void k_tab_cascade(const u64 *limbs, const u64 *multiplicities, u64 rows,
                              const u64 *lookup, u64 n, u64 *out) {
    u64 r = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    bool is_padding = r >= rows;
    u64 lo = is_padding ? 0 : limbs[r] & 0xFF, hi = is_padding ? 0 : (limbs[r] >> 8) & 0xFF;
    TAB_OUT(CASCADE, IsPadding, r) = is_padding ? MONT_ONE : 0;
    TAB_OUT(CASCADE, LookInHi, r) = is_padding ? 0 : to_mont(hi);
    TAB_OUT(CASCADE, LookInLo, r) = is_padding ? 0 : to_mont(lo);
    TAB_OUT(CASCADE, LookOutHi, r) = is_padding ? 0 : lookup[hi];
    TAB_OUT(CASCADE, LookOutLo, r) = is_padding ? 0 : lookup[lo];
    TAB_OUT(CASCADE, LookupMultiplicity, r) = is_padding ? 0 : to_mont(multiplicities[r]);
}

// The lookup table: Tip5's lookup table with its multiplicities, and
// padding.
__global__ void k_tab_lookup(const u64 *multiplicities, const u64 *lookup, u64 n, u64 *out) {
    u64 r = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    bool is_padding = r >= 256;
    TAB_OUT(LOOKUP, IsPadding, r) = is_padding ? MONT_ONE : 0;
    TAB_OUT(LOOKUP, LookIn, r) = is_padding ? 0 : to_mont(r);
    TAB_OUT(LOOKUP, LookOut, r) = is_padding ? 0 : lookup[r];
    TAB_OUT(LOOKUP, LookupMultiplicity, r) = is_padding ? 0 : to_mont(multiplicities[r]);
}

__device__ __forceinline__ u64 inverse_or_zero(u64 x) { return x == 0 ? 0 : finv(x); }

// The u32 table's sections: one per entry, starting at row `starts[e]`. A
// section's rows halve the operands until they are zero; the results are
// then computed from the last row back to the first. See
// `u32_section_next_row` in Triton VM.
__global__ void k_tab_u32(const u64 *opcodes, const u64 *lhs, const u64 *rhs,
                          const u64 *multiplicities, const u64 *starts, u64 num_entries, u64 n,
                          u64 *out) {
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_entries) return;
    const int MAX_ROWS = 34;
    u64 opcode = opcodes[e];
    bool is_pow = opcode == OP_Pow;
    // The left-hand side of `pow` is any field element and stays as it is;
    // all other operands are integers that are halved from row to row.
    u64 left_raw = lhs[e];
    u64 left[MAX_ROWS], right[MAX_ROWS];
    left[0] = is_pow ? 0 : from_mont(left_raw);
    right[0] = from_mont(rhs[e]);
    int last = 0;
    while (!((left[last] == 0 || is_pow) && right[last] == 0) && last + 1 < MAX_ROWS) {
        left[last + 1] = left[last] >> 1;
        right[last + 1] = right[last] >> 1;
        last++;
    }

    u64 first_row = starts[e];
    u64 minus_one = fsub(0, MONT_ONE);
    u64 result = 0;
    for (int k = last; k >= 0; k--) {
        u64 left_lsb = left[k] & 1, right_lsb = right[k] & 1;
        if (k == last) {
            switch (opcode) {
            case OP_Lt: result = k == 0 ? 0 : to_mont(2); break;
            case OP_Log2Floor: result = minus_one; break;
            case OP_Pow: result = MONT_ONE; break;
            default: result = 0; break; // split, and, pop_count
            }
        } else {
            u64 next = result;
            switch (opcode) {
            case OP_Lt:
                if (next == to_mont(2)) {
                    if (left_lsb == 0 && right_lsb == 1) result = MONT_ONE; // LHS < RHS
                    else if (left_lsb == 1 && right_lsb == 0) result = 0;   // LHS > RHS
                    else if (k == 0) result = 0;                            // LHS == RHS
                }
                break;
            case OP_And:
                result = fadd(fadd(next, next), to_mont(left_lsb & right_lsb));
                break;
            case OP_Log2Floor:
                if (left[k] == 0) result = minus_one;
                else if (left[k + 1] == 0) result = to_mont(k);
                break;
            case OP_Pow:
                result = mont_mul(next, next);
                if (right_lsb) result = mont_mul(result, left_raw);
                break;
            case OP_PopCount: result = fadd(next, to_mont(left_lsb)); break;
            default: break; // split
            }
        }

        u64 r = first_row + k;
        u64 left_value = is_pow ? left_raw : to_mont(left[k]);
        u64 right_value = to_mont(right[k]);
        TAB_OUT(U32, CopyFlag, r) = k == 0 ? MONT_ONE : 0;
        TAB_OUT(U32, Bits, r) = to_mont(k);
        TAB_OUT(U32, BitsMinus33Inv, r) = finv(fsub(to_mont(k), to_mont(33)));
        TAB_OUT(U32, CI, r) = to_mont(opcode);
        TAB_OUT(U32, LHS, r) = left_value;
        TAB_OUT(U32, LhsInv, r) = inverse_or_zero(left_value);
        TAB_OUT(U32, RHS, r) = right_value;
        TAB_OUT(U32, RhsInv, r) = inverse_or_zero(right_value);
        TAB_OUT(U32, Result, r) = result;
        TAB_OUT(U32, LookupMultiplicity, r) = k == 0 ? to_mont(multiplicities[e]) : 0;
    }
}

// The u32 table's padding rows, which take some values from the last row.
__global__ void k_tab_u32_padding(u64 rows, u64 n, u64 *out) {
    u64 r = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows || r >= n) return;
    u64 instruction = to_mont(OP_Split), left = 0, left_inverse = 0, result = 0;
    if (rows > 0) {
        instruction = TAB_OUT(U32, CI, rows - 1);
        left = TAB_OUT(U32, LHS, rows - 1);
        left_inverse = TAB_OUT(U32, LhsInv, rows - 1);
        result = TAB_OUT(U32, Result, rows - 1);
        // Where the copy flag is 0, the result of `lt` on equal operands is 2.
        if (instruction == to_mont(OP_Lt)) result = to_mont(2);
    }
    TAB_OUT(U32, CopyFlag, r) = 0;
    TAB_OUT(U32, Bits, r) = 0;
    TAB_OUT(U32, BitsMinus33Inv, r) = finv(fsub(0, to_mont(33)));
    TAB_OUT(U32, CI, r) = instruction;
    TAB_OUT(U32, LHS, r) = left;
    TAB_OUT(U32, LhsInv, r) = left_inverse;
    TAB_OUT(U32, RHS, r) = 0;
    TAB_OUT(U32, RhsInv, r) = 0;
    TAB_OUT(U32, Result, r) = result;
    TAB_OUT(U32, LookupMultiplicity, r) = 0;
}
