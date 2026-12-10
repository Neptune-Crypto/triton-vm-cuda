//! Creation of the main table's original tables on the GPU, from the
//! execution trace. The kernels are in `cuda/tables.cuh`.
//!
//! That includes the coefficients of the RAM table's Bézout polynomials; see
//! `cuda/bezout.cuh`.

use rayon::prelude::*;
use strum::EnumCount;
use triton_vm::aet::AlgebraicExecutionTrace;
use triton_vm::air::table::TableId;
use triton_vm::air::table::hash::HashTable;
use triton_vm::air::table::hash::HashTableMode;
use triton_vm::air::table_column::HashMainColumn;
use triton_vm::air::table_column::MasterMainColumn;
use triton_vm::air::table_column::OpStackMainColumn;
use triton_vm::air::table_column::ProcessorMainColumn;
use triton_vm::air::table_column::RamMainColumn;
use triton_vm::isa::instruction::Instruction;
use triton_vm::prelude::*;
use triton_vm::twenty_first::math::traits::PrimitiveRootOfUnity;
use triton_vm::twenty_first::prelude::Inverse;
use triton_vm::twenty_first::tip5;
use triton_vm::twenty_first::tip5::RATE;

use crate::device::Buf;
use crate::ffi;
use crate::profiler;

/// A trace's elements, row by row. The buffer is never empty.
fn upload_trace(trace: &ndarray::Array2<BFieldElement>) -> Buf {
    if trace.is_empty() {
        return Buf::from_raw(&[0]);
    }
    Buf::from_slice(trace.as_slice().expect("traces must be in row-major order"))
}

fn upload_elements(elements: &[BFieldElement]) -> Buf {
    if elements.is_empty() {
        return Buf::from_raw(&[0]);
    }
    Buf::from_slice(elements)
}

fn upload_raw(values: &[u64]) -> Buf {
    if values.is_empty() {
        return Buf::from_raw(&[0]);
    }
    Buf::from_raw(values)
}

/// A table that is sorted by some key first and by the clock second.
struct SortedTable {
    keys: Buf,

    /// The trace's rows in the table's order.
    permutation: Buf,
}

impl SortedTable {
    /// Sort the first `len` rows of the trace, padded by repeating its last
    /// row if need be, by the given column. The trace is in the order of
    /// the clock already.
    fn new(trace: &Buf, rows: usize, width: usize, key_column: usize, len: usize) -> Self {
        let keys = Buf::new(len.max(1));
        let permutation = Buf::new(len.max(1));
        // SAFETY: the buffers hold `len` elements; the trace `rows * width`.
        unsafe {
            ffi::gpu_tab_keys(
                trace.as_ptr(),
                rows as u64,
                width as u64,
                key_column as u64,
                len as u64,
                keys.as_ptr(),
            );
            ffi::gpu_tab_stable_argsort(keys.as_ptr(), len as u64, permutation.as_ptr());
        }
        Self { keys, permutation }
    }
}

/// The inverse-or-zero of what the hash table's padding rows hold in the
/// columns for the highest limbs' inverses.
fn hash_padding_row() -> Vec<BFieldElement> {
    let mut row = vec![bfe!(0); HashMainColumn::COUNT];
    let inverse_of_high_limbs = bfe!((1_u64 << 32) - 1).inverse();
    for column in [
        HashMainColumn::State0Inv,
        HashMainColumn::State1Inv,
        HashMainColumn::State2Inv,
        HashMainColumn::State3Inv,
    ] {
        row[column.main_index()] = inverse_of_high_limbs;
    }
    let round_constants = HashTable::tip5_round_constants_by_round_number(0);
    for (index, round_constant) in round_constants.into_iter().enumerate() {
        let column = HashTable::round_constant_column_by_index(index);
        row[column.main_index()] = round_constant;
    }
    row[HashMainColumn::Mode.main_index()] = HashTableMode::Pad.into();
    row[HashMainColumn::CI.main_index()] = Instruction::Hash.opcode_b();
    row
}

/// The coefficients of the RAM table's Bézout polynomials, one per group of
/// rows with equal RAM pointers. `None` if the GPU's method does not apply,
/// which practically never happens: a RAM pointer would have to be on the
/// coset the method works on.
fn bezout_coefficients(
    ram: &SortedTable,
    groups: &Buf,
    rows: usize,
    num_groups: usize,
) -> Option<(Buf, Buf)> {
    if num_groups == 0 {
        return Some((Buf::from_raw(&[0]), Buf::from_raw(&[0])));
    }
    let log_leafs = num_groups.next_power_of_two().ilog2().max(1);
    let num_leafs = 1_usize << log_leafs;
    let log_m = log_leafs + 1;
    let root_of_unity = BFieldElement::primitive_root_of_unity(1 << log_m)?;
    let twiddles = Buf::powers(root_of_unity, num_leafs);
    let inverse_twiddles = Buf::powers(root_of_unity.inverse(), num_leafs);
    let inverse_sizes = (0..=log_m)
        .map(|log_size| bfe!(1_u64 << log_size).inverse().raw_u64())
        .collect::<Vec<_>>();
    // RAM pointers tend to be small numbers. The coset must not contain any
    // of them, which is the reason for an offset that makes for a coset of
    // arbitrary-looking elements.
    let offset = BFieldElement::new(0x9e37_79b9_7f4a_7c15);

    let roots = Buf::new(num_groups);
    let coefficients_0 = Buf::new(num_groups);
    let coefficients_1 = Buf::new(num_groups);
    // SAFETY: all buffers have the lengths the kernels assume.
    let is_ok = unsafe {
        let scratch = Buf::new(ffi::gpu_bezout_scratch_len(num_groups as u64) as usize);
        ffi::gpu_bezout_coefficients(
            ram.keys.as_ptr(),
            ram.permutation.as_ptr(),
            groups.as_ptr(),
            rows as u64,
            num_groups as u64,
            roots.as_ptr(),
            scratch.as_ptr(),
            twiddles.as_ptr(),
            inverse_twiddles.as_ptr(),
            log_m as i32,
            inverse_sizes.as_ptr(),
            offset.raw_u64(),
            offset.mod_pow(num_leafs as u64).raw_u64(),
            offset.inverse().raw_u64(),
            coefficients_0.as_ptr(),
            coefficients_1.as_ptr(),
        )
    };
    (is_ok != 0).then_some((coefficients_0, coefficients_1))
}

/// The Bézout coefficients for the given roots, which must be unique and in
/// ascending order of their canonical values. For tests and benchmarks.
pub fn bezout_coefficients_for_roots(
    roots: &[BFieldElement],
) -> Option<(Vec<BFieldElement>, Vec<BFieldElement>)> {
    let keys = roots.iter().map(|root| root.value()).collect::<Vec<_>>();
    let indices = (0..roots.len() as u64).collect::<Vec<_>>();
    let table = SortedTable {
        keys: upload_raw(&keys),
        permutation: upload_raw(&indices),
    };
    let groups = upload_raw(&indices);
    let (coefficients_0, coefficients_1) =
        bezout_coefficients(&table, &groups, roots.len(), roots.len())?;
    let mut host_coefficients_0 = vec![bfe!(0); roots.len()];
    let mut host_coefficients_1 = vec![bfe!(0); roots.len()];
    coefficients_0.download(&mut host_coefficients_0);
    coefficients_1.download(&mut host_coefficients_1);
    Some((host_coefficients_0, host_coefficients_1))
}

/// Like [`bezout_coefficients`], with Triton VM's method.
fn bezout_coefficients_on_cpu(aet: &AlgebraicExecutionTrace) -> (Buf, Buf) {
    let ram_pointer = RamMainColumn::RamPointer.main_index();
    let mut ram_pointers = aet
        .ram_trace
        .column(ram_pointer)
        .iter()
        .map(|pointer| pointer.value())
        .collect::<Vec<_>>();
    ram_pointers.par_sort_unstable();
    ram_pointers.dedup();
    let ram_pointers = ram_pointers
        .into_par_iter()
        .map(BFieldElement::new)
        .collect::<Vec<_>>();
    let (coefficients_0, coefficients_1) =
        triton_vm::table::ram::bezout_coefficient_polynomials_coefficients(&ram_pointers);
    (
        upload_elements(&coefficients_0),
        upload_elements(&coefficients_1),
    )
}

/// Create the main table's original tables, padding included. The table has
/// `n` rows, is in column-major order, and holds `table_len` elements: there
/// is room for more columns.
///
/// The GPU is waited for first.
pub fn main_table(
    aet: &AlgebraicExecutionTrace,
    n: usize,
    table_len: usize,
    wait_for_gpu: impl FnOnce(),
) -> Buf {
    let n_u64 = n as u64;

    {
        profiler!(start "wait for GPU");
        wait_for_gpu();
        let table = Buf::new(table_len);
        let out = table.as_ptr();
        profiler!(stop "wait for GPU");

        profiler!(start "upload");
        let processor_rows = aet.processor_trace.nrows();
        let op_stack_rows = aet.op_stack_underflow_trace.nrows();
        let ram_rows = aet.ram_trace.nrows();
        let processor_width = ProcessorMainColumn::COUNT;
        let hash_width = HashMainColumn::COUNT;
        let program_hash_rows = aet.program_hash_trace.nrows();
        let sponge_rows = aet.sponge_trace.nrows();
        let hash_rows = aet.hash_trace.nrows();
        let processor_trace = Buf::new((processor_rows * processor_width).max(1));
        let hash_trace =
            Buf::new(((program_hash_rows + sponge_rows + hash_rows) * hash_width).max(1));

        // The long traces are uploaded while the GPU creates the tables that
        // do not depend on them.
        let row_major = "traces must be in row-major order";
        let uploading_long_traces = {
            let (processor_trace, hash_trace) = (&processor_trace, &hash_trace);
            move || {
                let trace = aet.processor_trace.as_slice().expect(row_major);
                processor_trace.upload_concurrently_at(0, trace);
                let mut hash_trace_offset = 0;
                for trace in [&aet.program_hash_trace, &aet.sponge_trace, &aet.hash_trace] {
                    let trace = trace.as_slice().expect(row_major);
                    hash_trace.upload_concurrently_at(hash_trace_offset, trace);
                    hash_trace_offset += trace.len();
                }
            }
        };
        let op_stack_trace = upload_trace(&aet.op_stack_underflow_trace);
        let ram_trace = upload_trace(&aet.ram_trace);
        std::thread::scope(|scope| {
            let uploading_long_traces = scope.spawn(uploading_long_traces);
            profiler!(stop "upload");

            profiler!(start "small tables");
            let program_words = aet.program.to_bwords();
            let instruction_multiplicities = aet
                .instruction_multiplicities
                .iter()
                .map(|&multiplicity| u64::from(multiplicity))
                .collect::<Vec<_>>();
            let inverses: [BFieldElement; RATE] =
                std::array::from_fn(|index| bfe!((RATE - 1 - index) as u64).inverse_or_zero());
            let lookup_table = tip5::LOOKUP_TABLE.map(BFieldElement::from);
            let lookup_table = Buf::from_slice(&lookup_table);
            let (cascade_limbs, cascade_multiplicities): (Vec<_>, Vec<_>) = aet
                .cascade_table_lookup_multiplicities
                .iter()
                .map(|(&limb, &multiplicity)| (u64::from(limb), multiplicity))
                .unzip();
            let hash_padding_row = hash_padding_row();
            // SAFETY: all buffers have the lengths the kernels assume.
            unsafe {
                ffi::gpu_tab_program(
                    Buf::from_slice(&program_words).as_ptr(),
                    upload_raw(&instruction_multiplicities).as_ptr(),
                    program_words.len() as u64,
                    aet.height_of_table(TableId::Program) as u64,
                    Buf::from_slice(&inverses).as_ptr(),
                    n_u64,
                    out,
                );
                ffi::gpu_tab_cascade(
                    upload_raw(&cascade_limbs).as_ptr(),
                    upload_raw(&cascade_multiplicities).as_ptr(),
                    cascade_limbs.len() as u64,
                    lookup_table.as_ptr(),
                    n_u64,
                    out,
                );
                ffi::gpu_tab_lookup(
                    Buf::from_raw(&aet.lookup_table_lookup_multiplicities).as_ptr(),
                    lookup_table.as_ptr(),
                    n_u64,
                    out,
                );
            }
            profiler!(stop "small tables");

            profiler!(start "u32 table");
            let num_entries = aet.u32_entries.len();
            let mut opcodes = Vec::with_capacity(num_entries);
            let mut left_operands = Vec::with_capacity(num_entries);
            let mut right_operands = Vec::with_capacity(num_entries);
            let mut multiplicities = Vec::with_capacity(num_entries);
            let mut section_starts = Vec::with_capacity(num_entries);
            let mut u32_rows = 0_u64;
            for (entry, &multiplicity) in &aet.u32_entries {
                opcodes.push(u64::from(entry.instruction.opcode()));
                left_operands.push(entry.left_operand);
                right_operands.push(entry.right_operand);
                multiplicities.push(multiplicity);
                section_starts.push(u32_rows);
                let dominant_operand = match entry.instruction {
                    Instruction::Pow => entry.right_operand.value(),
                    _ => entry.left_operand.value().max(entry.right_operand.value()),
                };
                u32_rows += match dominant_operand {
                    0 => 1,
                    _ => 2 + u64::from(dominant_operand.ilog2()),
                };
            }
            assert_eq!(aet.height_of_table(TableId::U32) as u64, u32_rows);
            // SAFETY: all buffers have the lengths the kernels assume.
            unsafe {
                ffi::gpu_tab_u32(
                    upload_raw(&opcodes).as_ptr(),
                    upload_elements(&left_operands).as_ptr(),
                    upload_elements(&right_operands).as_ptr(),
                    upload_raw(&multiplicities).as_ptr(),
                    upload_raw(&section_starts).as_ptr(),
                    num_entries as u64,
                    u32_rows,
                    n_u64,
                    out,
                );
            }
            profiler!(stop "u32 table");

            profiler!(start "sorted tables");
            let op_stack_width = OpStackMainColumn::COUNT;
            let ram_width = RamMainColumn::COUNT;
            let op_stack = SortedTable::new(
                &op_stack_trace,
                op_stack_rows,
                op_stack_width,
                OpStackMainColumn::StackPointer.main_index(),
                op_stack_rows,
            );
            let ram = SortedTable::new(
                &ram_trace,
                ram_rows,
                ram_width,
                RamMainColumn::RamPointer.main_index(),
                ram_rows,
            );

            let clock_jump_differences = Buf::from_raw(&vec![0; n]);
            let clocks = Buf::new(op_stack_rows.max(ram_rows).max(1));
            let ram_groups = Buf::new(ram_rows.max(1));
            // SAFETY: all buffers have the lengths the kernels assume.
            let num_ram_groups = unsafe {
                for (trace, table, rows, width, clk_column) in [
                    (
                        &op_stack_trace,
                        &op_stack,
                        op_stack_rows,
                        op_stack_width,
                        OpStackMainColumn::CLK.main_index(),
                    ),
                    (
                        &ram_trace,
                        &ram,
                        ram_rows,
                        ram_width,
                        RamMainColumn::CLK.main_index(),
                    ),
                ] {
                    ffi::gpu_tab_keys(
                        trace.as_ptr(),
                        rows as u64,
                        width as u64,
                        clk_column as u64,
                        rows as u64,
                        clocks.as_ptr(),
                    );
                    ffi::gpu_tab_clock_jump_differences(
                        table.keys.as_ptr(),
                        clocks.as_ptr(),
                        table.permutation.as_ptr(),
                        rows as u64,
                        rows as u64,
                        clock_jump_differences.as_ptr(),
                    );
                }
                ffi::gpu_tab_op_stack(
                    op_stack_trace.as_ptr(),
                    op_stack.permutation.as_ptr(),
                    op_stack_rows as u64,
                    n_u64,
                    out,
                );
                ffi::gpu_tab_ram(
                    ram_trace.as_ptr(),
                    ram.permutation.as_ptr(),
                    ram_rows as u64,
                    n_u64,
                    out,
                );
                ffi::gpu_tab_groups(
                    ram.keys.as_ptr(),
                    ram.permutation.as_ptr(),
                    ram_rows as u64,
                    ram_groups.as_ptr(),
                )
            };
            profiler!(stop "sorted tables");

            profiler!(start "Bézout coefficients");
            let num_ram_groups = num_ram_groups as usize;
            let coefficients = bezout_coefficients(&ram, &ram_groups, ram_rows, num_ram_groups)
                .unwrap_or_else(|| {
                    if std::env::var("TVM_CUDA_VERBOSE").is_ok() {
                        eprintln!("Bézout coefficients: falling back to the CPU");
                    }
                    bezout_coefficients_on_cpu(aet)
                });
            let (coefficients_0, coefficients_1) = &coefficients;
            // SAFETY: all buffers have the lengths the kernel assumes.
            unsafe {
                ffi::gpu_tab_ram_bezout(
                    ram_groups.as_ptr(),
                    ram_rows as u64,
                    num_ram_groups as u64,
                    coefficients_0.as_ptr(),
                    coefficients_1.as_ptr(),
                    n_u64,
                    out,
                );
            }
            profiler!(stop "Bézout coefficients");

            profiler!(start "wait for traces");
            uploading_long_traces
                .join()
                .expect("uploading must not panic");
            profiler!(stop "wait for traces");

            profiler!(start "tables of long traces");
            // SAFETY: all buffers have the lengths the kernels assume.
            unsafe {
                ffi::gpu_tab_hash(
                    hash_trace.as_ptr(),
                    hash_width as u64,
                    program_hash_rows as u64,
                    sponge_rows as u64,
                    hash_rows as u64,
                    Buf::from_slice(&hash_padding_row).as_ptr(),
                    n_u64,
                    out,
                );
            }
            // The jump stack table's padding rows are sorted along.
            let jump_stack = SortedTable::new(
                &processor_trace,
                processor_rows,
                processor_width,
                ProcessorMainColumn::JSP.main_index(),
                n,
            );
            // SAFETY: all buffers have the lengths the kernels assume.
            unsafe {
                ffi::gpu_tab_clock_jump_differences(
                    jump_stack.keys.as_ptr(),
                    std::ptr::null(),
                    jump_stack.permutation.as_ptr(),
                    n_u64,
                    processor_rows as u64,
                    clock_jump_differences.as_ptr(),
                );
                ffi::gpu_tab_processor(
                    processor_trace.as_ptr(),
                    processor_rows as u64,
                    n_u64,
                    clock_jump_differences.as_ptr(),
                    out,
                );
                ffi::gpu_tab_jump_stack(
                    processor_trace.as_ptr(),
                    jump_stack.permutation.as_ptr(),
                    processor_rows as u64,
                    n_u64,
                    out,
                );
            }
            profiler!(stop "tables of long traces");
        });

        table
    }
}
