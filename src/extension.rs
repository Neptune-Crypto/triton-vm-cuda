//! Extension of the main table to the auxiliary table on the GPU. The maps
//! that define the columns are in `cuda/extension.cuh`; this is the part that
//! stitches chunks of rows together.

use rayon::prelude::*;
use strum::IntoEnumIterator;
use triton_vm::air::table_column::CascadeAuxColumn;
use triton_vm::air::table_column::HashAuxColumn;
use triton_vm::air::table_column::JumpStackAuxColumn;
use triton_vm::air::table_column::LookupAuxColumn;
use triton_vm::air::table_column::MasterAuxColumn;
use triton_vm::air::table_column::OpStackAuxColumn;
use triton_vm::air::table_column::ProcessorAuxColumn;
use triton_vm::air::table_column::ProgramAuxColumn;
use triton_vm::air::table_column::RamAuxColumn;
use triton_vm::air::table_column::U32AuxColumn;
use triton_vm::prelude::*;

use crate::device::Buf;
use crate::device::flat_mut;
use crate::ffi;
use crate::profiler;
use crate::tapes::INSTRUCTION_TABLE;

/// The number of rows whose terms one thread adds up.
const MAX_CHUNK_LEN: usize = 1 << 10;

/// The number of rows whose maps one thread composes: one after the other,
/// which is what sets the pace, so few.
const MAX_RUNNING_VALUE_CHUNK_LEN: usize = 1 << 8;

/// The columns that are log derivatives: running sums of fractions, starting
/// from zero.
fn log_derivatives() -> Vec<usize> {
    let is_log_derivative = |column: &HashAuxColumn| {
        use HashAuxColumn::*;
        let other_columns = [
            ReceiveChunkRunningEvaluation,
            HashInputRunningEvaluation,
            HashDigestRunningEvaluation,
            SpongeRunningEvaluation,
        ];
        !other_columns.contains(column)
    };
    let mut columns = vec![
        ProgramAuxColumn::InstructionLookupServerLogDerivative.master_aux_index(),
        ProcessorAuxColumn::InstructionLookupClientLogDerivative.master_aux_index(),
        ProcessorAuxColumn::U32LookupClientLogDerivative.master_aux_index(),
        ProcessorAuxColumn::ClockJumpDifferenceLookupServerLogDerivative.master_aux_index(),
        OpStackAuxColumn::ClockJumpDifferenceLookupClientLogDerivative.master_aux_index(),
        RamAuxColumn::ClockJumpDifferenceLookupClientLogDerivative.master_aux_index(),
        JumpStackAuxColumn::ClockJumpDifferenceLookupClientLogDerivative.master_aux_index(),
        CascadeAuxColumn::HashTableServerLogDerivative.master_aux_index(),
        CascadeAuxColumn::LookupTableClientLogDerivative.master_aux_index(),
        LookupAuxColumn::CascadeTableServerLogDerivative.master_aux_index(),
        U32AuxColumn::LookupServerLogDerivative.master_aux_index(),
    ];
    columns.extend(
        HashAuxColumn::iter()
            .filter(is_log_derivative)
            .map(|column| column.master_aux_index()),
    );
    columns
}

/// The other columns that only depend on the main table, with the values
/// they start from.
fn running_values() -> Vec<(usize, XFieldElement)> {
    let one = xfe!(1);
    let zero = xfe!(0);
    vec![
        (
            ProgramAuxColumn::PrepareChunkRunningEvaluation.master_aux_index(),
            one,
        ),
        (
            ProcessorAuxColumn::InputTableEvalArg.master_aux_index(),
            one,
        ),
        (
            ProcessorAuxColumn::OutputTableEvalArg.master_aux_index(),
            one,
        ),
        (
            ProcessorAuxColumn::OpStackTablePermArg.master_aux_index(),
            one,
        ),
        (ProcessorAuxColumn::RamTablePermArg.master_aux_index(), one),
        (
            ProcessorAuxColumn::JumpStackTablePermArg.master_aux_index(),
            one,
        ),
        (ProcessorAuxColumn::HashInputEvalArg.master_aux_index(), one),
        (
            ProcessorAuxColumn::HashDigestEvalArg.master_aux_index(),
            one,
        ),
        (ProcessorAuxColumn::SpongeEvalArg.master_aux_index(), one),
        (
            OpStackAuxColumn::RunningProductPermArg.master_aux_index(),
            one,
        ),
        (RamAuxColumn::RunningProductOfRAMP.master_aux_index(), one),
        // the first row sets the Bézout coefficients' running evaluations
        (RamAuxColumn::BezoutCoefficient0.master_aux_index(), zero),
        (RamAuxColumn::BezoutCoefficient1.master_aux_index(), zero),
        (RamAuxColumn::RunningProductPermArg.master_aux_index(), one),
        (
            JumpStackAuxColumn::RunningProductPermArg.master_aux_index(),
            one,
        ),
        (
            HashAuxColumn::ReceiveChunkRunningEvaluation.master_aux_index(),
            one,
        ),
        (
            HashAuxColumn::HashInputRunningEvaluation.master_aux_index(),
            one,
        ),
        (
            HashAuxColumn::HashDigestRunningEvaluation.master_aux_index(),
            one,
        ),
        (
            HashAuxColumn::SpongeRunningEvaluation.master_aux_index(),
            one,
        ),
        (
            LookupAuxColumn::PublicEvaluationArgument.master_aux_index(),
            one,
        ),
    ]
}

/// The columns that depend on other columns of the auxiliary table, with the
/// values they start from.
fn dependent_running_values() -> Vec<(usize, XFieldElement)> {
    vec![
        (
            ProgramAuxColumn::SendChunkRunningEvaluation.master_aux_index(),
            xfe!(1),
        ),
        (RamAuxColumn::FormalDerivative.master_aux_index(), xfe!(1)),
    ]
}

/// The number of columns this module fills: those of the original tables.
pub fn num_columns() -> usize {
    log_derivatives().len() + running_values().len() + dependent_running_values().len()
}

/// Fills the columns of the auxiliary table that belong to the original
/// tables. Mirrors `MasterMainTable::extend_original_tables_into`.
///
/// `aux_trace` is the auxiliary table's trace, three columns of base field
/// elements per column; `main_trace` holds the main table's columns of the
/// original tables; both have `n` rows.
pub fn extend(aux_trace: &Buf, main_trace: &Buf, challenges: &Buf, n: usize) {
    let chunk_len = MAX_CHUNK_LEN.min(n);
    let num_chunks = n / chunk_len;
    let instructions = Buf::from_raw(INSTRUCTION_TABLE);

    // log derivatives
    profiler!(start "log derivatives");
    let columns = log_derivatives()
        .into_iter()
        .map(|c| c as u64)
        .collect::<Vec<_>>();
    let device_columns = Buf::from_raw(&columns);
    let sums = Buf::new(3 * columns.len() * num_chunks);
    // the kernel's batches have 32 rows
    let batch_sums = Buf::new(3 * columns.len() * n.div_ceil(32));
    // SAFETY: the buffers have the lengths the kernels assume.
    profiler!(start "terms and chunk sums");
    unsafe {
        ffi::gpu_ext_sums(
            device_columns.as_ptr(),
            columns.len() as u64,
            main_trace.as_ptr(),
            n as u64,
            challenges.as_ptr(),
            instructions.as_ptr(),
            aux_trace.as_ptr(),
            chunk_len as u64,
            batch_sums.as_ptr(),
            sums.as_ptr(),
        );
    }
    drop(batch_sums);
    profiler!(stop "terms and chunk sums");
    profiler!(start "stitch");
    let mut chunk_sums = vec![xfe!(0); columns.len() * num_chunks];
    sums.download(flat_mut(&mut chunk_sums));
    let mut initials = vec![xfe!(0); columns.len() * num_chunks];
    for (initials, chunk_sums) in initials
        .chunks_mut(num_chunks)
        .zip(chunk_sums.chunks(num_chunks))
    {
        let mut running_sum = xfe!(0);
        for (initial, &chunk_sum) in initials.iter_mut().zip(chunk_sums) {
            *initial = running_sum;
            running_sum += chunk_sum;
        }
    }
    sums.upload(flat_mut(&mut initials));
    profiler!(stop "stitch");
    profiler!(start "fill");
    // SAFETY: the buffers have the lengths the kernel assumes.
    unsafe {
        ffi::gpu_ext_sum_fill(
            device_columns.as_ptr(),
            columns.len() as u64,
            aux_trace.as_ptr(),
            n as u64,
            chunk_len as u64,
            sums.as_ptr(),
        );
    }

    profiler!(stop "fill");
    profiler!(stop "log derivatives");

    // everything else; first the columns the others depend on
    profiler!(start "running values");
    let chunk_len = MAX_RUNNING_VALUE_CHUNK_LEN.min(n);
    let num_chunks = n / chunk_len;
    for columns in [running_values(), dependent_running_values()] {
        let device_columns =
            Buf::from_raw(&columns.iter().map(|&(c, _)| c as u64).collect::<Vec<_>>());
        let maps = Buf::new(6 * columns.len() * num_chunks);

        // With memory to spare, every row's map is evaluated only once: the
        // compositions of a chunk's maps up to every row are kept.
        let prefixes_len = 6 * columns.len() * n;
        let margin = 1 << 30;
        let prefixes = (crate::device::free_bytes() > 8 * prefixes_len + margin)
            .then(|| Buf::new(prefixes_len));
        profiler!(start "prefixes");
        // SAFETY: the buffers have the lengths the kernels assume.
        unsafe {
            match &prefixes {
                Some(prefixes) => ffi::gpu_ext_affine_prefixes(
                    device_columns.as_ptr(),
                    columns.len() as u64,
                    main_trace.as_ptr(),
                    n as u64,
                    challenges.as_ptr(),
                    instructions.as_ptr(),
                    aux_trace.as_ptr(),
                    chunk_len as u64,
                    prefixes.as_ptr(),
                    maps.as_ptr(),
                ),
                None => ffi::gpu_ext_affine_chunks(
                    device_columns.as_ptr(),
                    columns.len() as u64,
                    main_trace.as_ptr(),
                    n as u64,
                    challenges.as_ptr(),
                    instructions.as_ptr(),
                    aux_trace.as_ptr(),
                    chunk_len as u64,
                    maps.as_ptr(),
                ),
            }
        }
        profiler!(stop "prefixes");
        profiler!(start "stitch");
        // per chunk: `a`, then `b`
        let mut chunk_maps = vec![xfe!(0); 2 * columns.len() * num_chunks];
        maps.download(flat_mut(&mut chunk_maps));
        let mut initials = vec![xfe!(0); columns.len() * num_chunks];
        initials
            .par_chunks_mut(num_chunks)
            .zip(chunk_maps.par_chunks(2 * num_chunks))
            .zip(&columns)
            .for_each(|((initials, chunk_maps), &(_, initial))| {
                let mut running_value = initial;
                for (initial, map) in initials.iter_mut().zip(chunk_maps.chunks(2)) {
                    *initial = running_value;
                    running_value = map[0] * running_value + map[1];
                }
            });
        let device_initials = Buf::new(3 * initials.len());
        device_initials.upload(flat_mut(&mut initials));
        profiler!(stop "stitch");
        profiler!(start "apply");
        // SAFETY: the buffers have the lengths the kernels assume.
        unsafe {
            match &prefixes {
                Some(prefixes) => ffi::gpu_ext_affine_apply(
                    device_columns.as_ptr(),
                    columns.len() as u64,
                    n as u64,
                    chunk_len as u64,
                    prefixes.as_ptr(),
                    device_initials.as_ptr(),
                    aux_trace.as_ptr(),
                ),
                None => ffi::gpu_ext_affine_fill(
                    device_columns.as_ptr(),
                    columns.len() as u64,
                    main_trace.as_ptr(),
                    n as u64,
                    challenges.as_ptr(),
                    instructions.as_ptr(),
                    aux_trace.as_ptr(),
                    chunk_len as u64,
                    device_initials.as_ptr(),
                ),
            }
        }
        profiler!(stop "apply");
    }
    profiler!(stop "running values");
}
