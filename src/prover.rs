//! The prover. Starts out as a copy of the memory-frugal code path of
//! `triton_vm::stark::Prover::prove`; its steps move to the GPU one by one.
//! With the same randomness seed, the proof is identical to the CPU prover's.

use itertools::Itertools;
use triton_vm::aet::AlgebraicExecutionTrace;
use triton_vm::challenges::Challenges;
use triton_vm::error::ProvingError;
use triton_vm::prelude::*;
use triton_vm::proof_item::ProofItem;
use triton_vm::proof_stream::ProofStream;
use triton_vm::stark::LinearCombinationWeights;
use triton_vm::stark::NUM_QUOTIENT_SEGMENTS;
use triton_vm::stark::Prover;
use triton_vm::stark::ProverDomains;
use triton_vm::table::RandQuotientSegments;
use triton_vm::table::master_table::MasterAuxTable;
use triton_vm::table::master_table::MasterMainTable;
use triton_vm::table::master_table::MasterTable;
use triton_vm::twenty_first::math::traits::ModPowU32;
use triton_vm::twenty_first::prelude::Polynomial;

use crate::device::Buf;
use crate::device::Context;
use crate::device::DerivedColumns;
use crate::device::DeviceMerkleTree;
use crate::device::DeviceTable;
use crate::device::HostBuffer;
use crate::profiler;
use crate::tail::DeepComponent;
use crate::tail::DomainContext;
use crate::tail::combination_polynomial;
use crate::tail::deep_codeword;
use crate::tail::fri_prove;
use crate::tapes::*;

/// Proves the correct execution of Triton VM programs on a GPU.
#[derive(Debug, Copy, Clone)]
pub struct GpuProver {
    pub parameters: Stark,

    /// The seed for all the randomness that goes into a proof. The proofs
    /// are zero-knowledge only as long as nobody else knows the seed, and a
    /// seed must not be used for more than one proof.
    pub randomness_seed: [u8; 32],
}

impl GpuProver {
    /// How many cosets of the main table to keep in GPU memory, how many of
    /// the auxiliary table, and whether the main table's work buffer can
    /// stay until the quotient needs it again, given the memory that is free
    /// after uploading the main table.
    fn num_cosets_to_cache(
        domains: ProverDomains,
        main_table: &DeviceTable<MasterMainTable>,
        context: &Context,
        reclaimable_bytes: usize,
        num_trace_randomizers: usize,
    ) -> (usize, usize, bool) {
        if let Some(num_cosets) = std::env::var("TVM_CUDA_CACHED_COSETS")
            .ok()
            .and_then(|num_cosets| num_cosets.parse().ok())
        {
            return (num_cosets, 0, false);
        }

        let bytes_per_element = size_of::<BFieldElement>();
        let coset_bytes = main_table.coset_len(context) * bytes_per_element;
        let num_quotient_cosets = domains.quotient.len() / domains.trace.len();

        // What else will be allocated before the quotient is done: the
        // auxiliary table's interpolants and work buffer, two Merkle trees,
        // the quotient, and some margin. Should memory get short after that,
        // cached cosets are dropped.
        let aux_table_bytes =
            domains.trace.len() * MasterAuxTable::NUM_COLUMNS * size_of::<XFieldElement>();
        let merkle_tree_bytes = 2 * domains.fri.len() * size_of::<Digest>();
        let fri_domain_codeword_bytes = domains.fri.len() * size_of::<XFieldElement>();
        let reserve =
            2 * aux_table_bytes + 2 * merkle_tree_bytes + 2 * fri_domain_codeword_bytes + (1 << 30);
        // The copy of some of the main table's columns is gone by the time
        // the auxiliary table's work buffer is needed.
        let free = (crate::device::free_bytes() + reclaimable_bytes).saturating_sub(reserve);
        if free < num_quotient_cosets * coset_bytes {
            // Not all quotient cosets fit: the quotient needs the work
            // buffer, which stays around if there is room for that.
            let work_buffer_stays = free >= coset_bytes;
            let num_cosets = free.saturating_sub(coset_bytes) / coset_bytes;
            return (num_cosets, 0, work_buffer_stays);
        }

        // On its last coset, the quotient needs few columns, if it is
        // derived there: the main table's values on that coset are not kept,
        // which can leave room for the auxiliary table's values on others.
        let is_derived =
            crate::quotient::is_derivable(domains, num_quotient_cosets, num_trace_randomizers);
        if !is_derived {
            return (num_quotient_cosets, 0, false);
        }
        let num_main_cosets = num_quotient_cosets - 1;
        let last_coset_bytes = crate::quotient::last_coset_main_columns_span()
            * domains.trace.len()
            * bytes_per_element;
        let free = free.saturating_sub(num_main_cosets * coset_bytes + last_coset_bytes);
        let num_aux_cosets = (free / aux_table_bytes).min(num_main_cosets);
        (num_quotient_cosets, num_aux_cosets, false)
    }

    /// Report where the main table that the GPU created differs from the
    /// CPU's, column by column.
    fn compare_original_main_tables(expected: &MasterMainTable, actual: &Buf) {
        let expected = expected.trace_table();
        let n = expected.nrows();
        let num_columns = triton_vm::air::table::U32_TABLE_END;
        let mut actual_table = vec![bfe!(0); num_columns * n];
        actual.download(&mut actual_table);
        let mut num_differing_columns = 0;
        for (column, actual) in actual_table.chunks(n).enumerate() {
            let expected = expected.column(column);
            let differences = (0..n).filter(|&row| expected[row] != actual[row]);
            let differences = differences.collect::<Vec<_>>();
            if let Some(&row) = differences.first() {
                num_differing_columns += 1;
                eprintln!(
                    "main column {column}: {} rows differ, first is row {row}: expected {}, got {}",
                    differences.len(),
                    expected[row],
                    actual[row],
                );
            }
        }
        eprintln!("created main table: {num_differing_columns} of {num_columns} columns differ");
    }

    /// Proves the claim about the execution with the given trace. Mirrors
    /// `Prover::prove`: for the same seed, the proof is the same.
    ///
    /// One proof is produced at a time: a call waits for those that are
    /// under way, on whatever thread.
    ///
    /// # Panics
    ///
    /// The process is aborted if the GPU reports an error, such as running
    /// out of memory.
    pub fn prove(
        self,
        claim: &Claim,
        aet: &AlgebraicExecutionTrace,
    ) -> Result<Proof, ProvingError> {
        // The proofs share the GPU and its memory. A proof that panicked
        // has dropped whatever it held.
        static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _gpu = GPU
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let cpu_prover = Prover::new(self.parameters)
            .set_randomness_seed_which_may_break_zero_knowledge(self.randomness_seed);

        profiler!(start "Fiat-Shamir: claim" ("hash"));
        let mut proof_stream = ProofStream::new();
        proof_stream.alter_fiat_shamir_state_with(claim);
        profiler!(stop "Fiat-Shamir: claim");

        profiler!(start "derive additional parameters");
        let padded_height = aet.padded_height();
        let fri = self.parameters.fri(padded_height)?;
        let domains = ProverDomains::derive(
            padded_height,
            self.parameters.num_trace_randomizers,
            fri.domain,
            self.parameters.max_degree(padded_height),
        );
        proof_stream.enqueue(ProofItem::Log2PaddedHeight(padded_height.ilog2()));
        profiler!(stop "derive additional parameters");

        // While the CPU creates the main table, the GPU gets ready. The
        // memory it sets aside suffices for the main table, its work buffer
        // and cached cosets, the auxiliary table and its work buffer, the
        // Merkle trees, and the codewords over the FRI domain.
        let main_table_len = domains.trace.len() * MasterMainTable::NUM_COLUMNS;
        let aux_table_len = domains.trace.len() * MasterAuxTable::NUM_COLUMNS * 3;
        let merkle_tree_len = 2 * domains.fri.len() * Digest::LEN;
        let num_quotient_cosets = domains.quotient.len() / domains.trace.len();
        let arena_len = (2 + num_quotient_cosets) * main_table_len
            + 2 * aux_table_len
            + 5 * merkle_tree_len
            + 30 * domains.fri.len()
            + (1 << 24);
        let prewarming = std::env::var("TVM_CUDA_NO_ARENA")
            .is_err()
            .then(|| crate::device::prewarm(arena_len));

        profiler!(start "main tables");
        profiler!(start "create" ("gen"));
        // The original tables are built on the GPU, from the execution trace,
        // and the columns of the degree-lowering table are filled there, too:
        // the CPU's table has no trace.
        //
        // With TVM_DEBUG_CHECK_DERIVED, the CPU creates the entire table,
        // too, and the two are compared.
        let debug_check = std::env::var("TVM_DEBUG_CHECK_DERIVED").is_ok();
        let master_main_table = if debug_check {
            let mut master_main_table = MasterMainTable::new(
                aet,
                domains,
                self.parameters.num_trace_randomizers,
                self.randomness_seed,
            );
            master_main_table.pad();
            master_main_table
        } else {
            MasterMainTable::new_without_trace_table(
                aet,
                domains,
                self.parameters.num_trace_randomizers,
                self.randomness_seed,
            )
        };
        let mut prewarming = prewarming;
        let mut wait_for_gpu = || {
            if let Some(prewarming) = prewarming.take() {
                prewarming.join().expect("GPU must be available");
            }
        };
        let uploaded_main_table =
            crate::create::main_table(aet, domains.trace.len(), main_table_len, &mut wait_for_gpu);
        if debug_check {
            Self::compare_original_main_tables(&master_main_table, &uploaded_main_table);
        }
        let uploaded_main_table = Some(uploaded_main_table);
        profiler!(stop "create");

        let master_main_table = std::sync::Arc::new(master_main_table);

        profiler!(start "Merkle tree");
        wait_for_gpu();
        let context = Context::new(domains.trace);
        let mut work_main = None;
        let num_original_main_columns =
            MasterMainTable::NUM_COLUMNS - DEGREE_LOWERING_MAIN_NUM_COLUMNS;
        #[allow(clippy::single_range_in_vec_init)]
        let derived_main_columns = DerivedColumns {
            uploaded_columns: vec![0..num_original_main_columns],
            tapes: DEGREE_LOWERING_MAIN_TAPES,
            main_trace: None,
            challenges: None,
            trace_columns_to_keep: DEGREE_LOWERING_AUX_MAIN_COLUMNS,
            host_first_column: 0,
            extend_main_trace: false,
            preloaded: uploaded_main_table,
        };
        // The tree gets its memory before the table does: what the table
        // sets aside for a while then leaves no hole next to the tree.
        let main_merkle_tree = DeviceMerkleTree::new(domains.fri.len());
        let mut gpu_main_table = DeviceTable::new(
            master_main_table.as_ref(),
            &context,
            &mut work_main,
            Some(derived_main_columns),
        );
        let original_main_trace = gpu_main_table.take_original_trace().unwrap();

        // The quotient is computed on some of the cosets the rows are hashed
        // on. If there is memory to spare, the main table's values there are
        // kept, which also helps when opening rows.
        let quotient_coset_offsets = crate::quotient::coset_offsets(domains);
        let (num_cached_cosets, num_cached_aux_cosets, main_work_stays) = Self::num_cosets_to_cache(
            domains,
            &gpu_main_table,
            &context,
            original_main_trace.len() * size_of::<BFieldElement>(),
            self.parameters.num_trace_randomizers,
        );
        let num_cached_cosets = num_cached_cosets.min(quotient_coset_offsets.len());
        if std::env::var("TVM_CUDA_VERBOSE").is_ok() {
            eprintln!(
                "room for {num_cached_cosets} cosets, and {num_cached_aux_cosets} of the \
                 auxiliary table; {:.1} GiB free, one coset is {:.1} GiB",
                crate::device::free_bytes() as f64 / (1u64 << 30) as f64,
                (gpu_main_table.coset_len(&context) * 8) as f64 / (1u64 << 30) as f64,
            );
        }
        // While the GPU commits to the main table, the CPU generates the batch
        // randomizers, which is all it contributes to the auxiliary table.
        let preparing_aux_table = {
            let master_main_table = master_main_table.clone();
            std::thread::spawn(move || master_main_table.prepare_batch_randomizers())
        };

        // If not all cosets for the quotient fit next to everything else,
        // memory is so short that whatever is not needed for a while makes
        // room: work buffers are allocated again when they are needed, and
        // the Merkle trees wait in host memory for the rows to be opened.
        // That memory is set up while the GPU is busy.
        let memory_is_short = num_cached_cosets < quotient_coset_offsets.len();

        // The quotient needs few columns on its last coset, see
        // `quotient::Derivation`: no point in keeping all of them.
        let num_cached_cosets = num_cached_cosets.min(quotient_coset_offsets.len().max(1) - 1);
        let mut tree_storage = Vec::new();
        if memory_is_short {
            let len = DeviceMerkleTree::host_len(domains.fri.len());
            for _ in 0..2 {
                tree_storage.push(std::thread::spawn(move || HostBuffer::new(len)));
            }
        }

        let main_merkle_tree = gpu_main_table.fri_domain_merkle_tree(
            domains.fri,
            &context,
            &mut work_main,
            &quotient_coset_offsets[..num_cached_cosets],
            // as for the auxiliary table, below
            quotient_coset_offsets.get(num_cached_cosets).copied(),
            Some(main_merkle_tree),
        );
        let main_merkle_root = main_merkle_tree.root();
        // The tree makes room while the auxiliary table is created, which
        // does not take the tree's memory yet.
        let mut main_merkle_tree = Some(main_merkle_tree);
        let moving_main_merkle_tree = tree_storage.pop().map(|storage| {
            let mut tree = main_merkle_tree.take().expect("the tree is there");
            std::thread::spawn(move || {
                tree.move_to_host(storage.join().expect("no panic"), true);
                tree
            })
        });
        // Only needed again for the quotient, if at all: then it stays, with
        // the values on the coset that the quotient starts with, if there is
        // room for it in the meantime.
        if !main_work_stays {
            work_main = None;
        }
        profiler!(stop "Merkle tree");

        profiler!(start "Fiat-Shamir" ("hash"));
        proof_stream.enqueue(ProofItem::MerkleRoot(main_merkle_root));
        let challenges = proof_stream.sample_scalars(Challenges::SAMPLE_COUNT);
        let challenges = Challenges::new(challenges, claim);
        profiler!(stop "Fiat-Shamir");

        profiler!(start "extend" ("gen"));
        // The auxiliary table is extended on the GPU: all the CPU's table
        // has are the batch randomizers.
        let master_aux_table = preparing_aux_table.join().expect("no panic");
        let master_aux_table = if debug_check {
            drop(master_aux_table);
            master_main_table.extend(&challenges)
        } else {
            master_aux_table
        };
        profiler!(stop "extend");
        profiler!(stop "main tables");

        profiler!(start "aux tables");
        profiler!(start "Merkle tree");
        const { assert!(MasterAuxTable::NUM_COLUMNS * 3 <= MasterMainTable::NUM_COLUMNS) };
        let mut work_aux = None;
        // The degree-lowering columns come after the original tables' columns
        // and before the batch randomizers.
        let first_derived_aux_column = triton_vm::air::table::AUX_U32_TABLE_END;
        assert_eq!(first_derived_aux_column, crate::extension::num_columns());
        let first_batch_randomizer_column =
            first_derived_aux_column + DEGREE_LOWERING_AUX_NUM_COLUMNS;
        #[allow(clippy::single_range_in_vec_init)]
        let derived_aux_columns = DerivedColumns {
            uploaded_columns: vec![first_batch_randomizer_column..MasterAuxTable::NUM_COLUMNS],
            tapes: DEGREE_LOWERING_AUX_TAPES,
            main_trace: Some(&original_main_trace),
            challenges: Some(&challenges),
            trace_columns_to_keep: &[],
            host_first_column: if debug_check {
                0
            } else {
                first_batch_randomizer_column
            },
            extend_main_trace: true,
            preloaded: None,
        };
        let mut gpu_aux_table = DeviceTable::new(
            &master_aux_table,
            &context,
            &mut work_aux,
            Some(derived_aux_columns),
        );
        drop(original_main_trace);
        if let Some(moving) = moving_main_merkle_tree {
            main_merkle_tree = Some(moving.join().expect("no panic"));
        }
        let main_merkle_tree = main_merkle_tree.expect("the tree is back");
        let mut aux_merkle_tree = gpu_aux_table.fri_domain_merkle_tree(
            domains.fri,
            &context,
            &mut work_aux,
            &quotient_coset_offsets[..num_cached_aux_cosets],
            // The quotient starts with the first coset whose values are not
            // kept: the work buffer stays until then.
            quotient_coset_offsets.get(num_cached_aux_cosets).copied(),
            None,
        );
        if let Some(storage) = tree_storage.pop() {
            aux_merkle_tree.move_to_host(storage.join().expect("no panic"), false);
        }
        profiler!(stop "Merkle tree");

        // The CPU's copy of the auxiliary table is not needed anymore.
        drop(master_aux_table);

        profiler!(start "Fiat-Shamir" ("hash"));
        proof_stream.enqueue(ProofItem::MerkleRoot(aux_merkle_tree.root()));

        // Get the weights with which to compress the many quotients into one.
        let quotient_combination_weights =
            proof_stream.sample_scalars(MasterAuxTable::NUM_CONSTRAINTS);
        profiler!(stop "Fiat-Shamir");
        profiler!(stop "aux tables");

        // Neither is the main table, now that the auxiliary table exists.
        drop(master_main_table);

        profiler!(start "quotient calculation");
        // The randomizer segment is what the CPU prover's randomization
        // leaves as the last segment, whatever the other segments are.
        let no_segments = [(); NUM_QUOTIENT_SEGMENTS].map(|()| Polynomial::new(vec![]));
        let [.., quotient_segment_randomizer] = cpu_prover.randomized_quotient_segment_polynomials(
            self.parameters.num_trace_randomizers,
            no_segments,
        );
        let randomized_quotient_segments = crate::quotient::quotient_segments(
            domains,
            &gpu_main_table,
            &gpu_aux_table,
            &context,
            &mut work_main,
            &mut work_aux,
            &challenges,
            &quotient_combination_weights,
            quotient_segment_randomizer.coefficients(),
            self.parameters.num_trace_randomizers,
        );
        profiler!(stop "quotient calculation");

        let fri_domain_codeword_bytes = domains.fri.len() * size_of::<XFieldElement>();
        let merkle_tree_bytes = 2 * domains.fri.len() * size_of::<Digest>();
        let tail_bytes = 8 * fri_domain_codeword_bytes + 3 * merkle_tree_bytes + (1 << 28);
        profiler!(start "free memory");
        let mut num_dropped_cosets = 0;
        while crate::device::free_bytes() < tail_bytes
            && (gpu_main_table.drop_cached_coset() || gpu_aux_table.drop_cached_coset())
        {
            num_dropped_cosets += 1;
        }
        if std::env::var("TVM_CUDA_VERBOSE").is_ok() {
            eprintln!(
                "dropped {num_dropped_cosets} cached cosets; {:.1} GiB free, tail needs {:.1} GiB",
                crate::device::free_bytes() as f64 / (1u64 << 30) as f64,
                tail_bytes as f64 / (1u64 << 30) as f64,
            );
        }

        profiler!(stop "free memory");

        profiler!(start "evaluate quotient segments");
        let fri_context = DomainContext::new(domains.fri);
        let fri_domain_randomized_quotient_segment_codewords =
            fri_context.evaluate_mixed(&[], &[&randomized_quotient_segments]);
        profiler!(stop "evaluate quotient segments");

        profiler!(start "Merkle tree" ("hash"));
        let quot_merkle_tree =
            fri_domain_randomized_quotient_segment_codewords.merkle_tree_of_rows();
        proof_stream.enqueue(ProofItem::MerkleRoot(quot_merkle_tree.root()));
        profiler!(stop "Merkle tree");

        profiler!(start "out-of-domain rows");
        let trace_domain_generator = domains.trace.generator();
        let out_of_domain_point_curr_row = proof_stream.sample_scalars(1)[0];
        let out_of_domain_point_next_row = trace_domain_generator * out_of_domain_point_curr_row;

        let out_of_domain_points = [out_of_domain_point_curr_row, out_of_domain_point_next_row];
        let [ood_main_row, ood_next_main_row] = gpu_main_table
            .out_of_domain_rows(&out_of_domain_points, &context)
            .try_into()
            .unwrap();
        let [ood_aux_row, ood_next_aux_row] = gpu_aux_table
            .out_of_domain_rows(&out_of_domain_points, &context)
            .try_into()
            .unwrap();

        let ood_main_row_values = ood_main_row.to_vec();
        let ood_next_main_row_values = ood_next_main_row.to_vec();
        let ood_aux_row_values = ood_aux_row.to_vec();
        let ood_next_aux_row_values = ood_next_aux_row.to_vec();

        let ood_main_row = MasterMainTable::try_to_main_row(ood_main_row)?;
        proof_stream.enqueue(ProofItem::OutOfDomainMainRow(Box::new(ood_main_row)));
        let ood_aux_row = MasterAuxTable::try_to_aux_row(ood_aux_row)?;
        proof_stream.enqueue(ProofItem::OutOfDomainAuxRow(Box::new(ood_aux_row)));
        let ood_next_main_row = MasterMainTable::try_to_main_row(ood_next_main_row)?;
        proof_stream.enqueue(ProofItem::OutOfDomainMainRow(Box::new(ood_next_main_row)));
        let ood_next_aux_row = MasterAuxTable::try_to_aux_row(ood_next_aux_row)?;
        proof_stream.enqueue(ProofItem::OutOfDomainAuxRow(Box::new(ood_next_aux_row)));

        // The following two out-of-domain rows help achieve zero-knowledge for
        // the quotient table. Identifiers `p` and `r` are as in the
        // specification's chapter on Zero-Knowledge.
        let ood_point_curr_row_pow_num_segments =
            out_of_domain_point_curr_row.mod_pow_u32(NUM_QUOTIENT_SEGMENTS as u32);
        let ood_point_curr_row_times_zeta_pow_num_segments =
            (out_of_domain_point_curr_row * Stark::ZETA).mod_pow_u32(NUM_QUOTIENT_SEGMENTS as u32);
        let [segment_values_for_p, segment_values_for_r] = randomized_quotient_segments
            .evaluate_in(&[
                ood_point_curr_row_pow_num_segments,
                ood_point_curr_row_times_zeta_pow_num_segments,
            ])
            .try_into()
            .unwrap();
        let randomized_quot_segment_ood_row_for_p: [XFieldElement; NUM_QUOTIENT_SEGMENTS] =
            segment_values_for_p[..NUM_QUOTIENT_SEGMENTS]
                .try_into()
                .unwrap();
        proof_stream.enqueue(ProofItem::OutOfDomainQuotientSegments(
            randomized_quot_segment_ood_row_for_p,
        ));
        let randomized_quot_segment_ood_row_for_r: [XFieldElement; NUM_QUOTIENT_SEGMENTS] =
            segment_values_for_r[1..].try_into().unwrap();
        proof_stream.enqueue(ProofItem::OutOfDomainQuotientSegments(
            randomized_quot_segment_ood_row_for_r,
        ));
        profiler!(stop "out-of-domain rows");

        profiler!(start "Fiat-Shamir" ("hash"));
        let weights = LinearCombinationWeights::sample(&mut proof_stream);
        profiler!(stop "Fiat-Shamir");

        profiler!(start "linear combination");
        profiler!(start "main and aux" ("CC"));
        let main_combination_parts =
            gpu_main_table.weighted_sum_of_columns(weights.main.as_slice().unwrap(), &context);
        let aux_combination_parts =
            gpu_aux_table.weighted_sum_of_columns(weights.aux.as_slice().unwrap(), &context);
        let main_and_aux_combination_polynomial = combination_polynomial(
            &main_combination_parts,
            &aux_combination_parts,
            context.log_n,
        );
        drop(main_combination_parts);
        drop(aux_combination_parts);
        profiler!(stop "main and aux");

        profiler!(start "quotient" ("CC"));
        // Polynomial `p` combines all randomized segments but the last,
        // polynomial `r` all but the first.
        let quot_segment_weights = weights.quot_segments.as_slice().unwrap();
        let mut weights_for_p = quot_segment_weights.to_vec();
        weights_for_p[NUM_QUOTIENT_SEGMENTS] = xfe!(0);
        let mut weights_for_r = quot_segment_weights.to_vec();
        weights_for_r[0] = xfe!(0);
        let randomized_quotient_segments_ood_poly_p =
            randomized_quotient_segments.weighted_sum(&weights_for_p);
        let randomized_quotient_segments_ood_poly_r =
            randomized_quotient_segments.weighted_sum(&weights_for_r);
        profiler!(stop "quotient");

        // The three combination polynomials are evaluated on the FRI domain
        // directly: the DEEP update is a pointwise operation.
        profiler!(start "evaluate" ("LDE"));
        let combination_codewords = fri_context.evaluate_mixed(
            &[],
            &[
                &main_and_aux_combination_polynomial,
                &randomized_quotient_segments_ood_poly_p,
                &randomized_quotient_segments_ood_poly_r,
            ],
        );
        profiler!(stop "evaluate");
        profiler!(stop "linear combination");

        // See `triton_vm::stark::Prover::prove` for the DEEP update.
        profiler!(start "DEEP");
        profiler!(start "out-of-domain values");
        // The value of a linear combination of polynomials is the linear
        // combination of their values, which are the out-of-domain rows.
        let inner_product = |values: &[XFieldElement], weights: &[XFieldElement]| {
            values
                .iter()
                .zip(weights)
                .map(|(&v, &w)| v * w)
                .sum::<XFieldElement>()
        };
        let main_weights = weights.main.as_slice().unwrap();
        let aux_weights = weights.aux.as_slice().unwrap();
        let out_of_domain_curr_row_main_and_aux_value =
            inner_product(&ood_main_row_values, main_weights)
                + inner_product(&ood_aux_row_values, aux_weights);
        let out_of_domain_next_row_main_and_aux_value =
            inner_product(&ood_next_main_row_values, main_weights)
                + inner_product(&ood_next_aux_row_values, aux_weights);

        // Likewise for `p` and `r`, which combine the segments.
        let out_of_domain_curr_row_pow_num_segments_rand_quot_segments_value =
            inner_product(&segment_values_for_p, &weights_for_p);
        let out_of_domain_curr_row_times_zeta_pow_num_segments_rand_quot_segments_value =
            inner_product(&segment_values_for_r, &weights_for_r);
        profiler!(stop "out-of-domain values");

        profiler!(start "sum" ("CC"));
        let deep_weights = weights.deep.as_slice().unwrap();
        let deep_codeword_components = [
            DeepComponent {
                codeword: 0,
                out_of_domain_point: out_of_domain_point_curr_row,
                out_of_domain_value: out_of_domain_curr_row_main_and_aux_value,
                weight: deep_weights[0],
            },
            DeepComponent {
                codeword: 0,
                out_of_domain_point: out_of_domain_point_next_row,
                out_of_domain_value: out_of_domain_next_row_main_and_aux_value,
                weight: deep_weights[1],
            },
            DeepComponent {
                codeword: 1,
                out_of_domain_point: ood_point_curr_row_pow_num_segments,
                out_of_domain_value:
                    out_of_domain_curr_row_pow_num_segments_rand_quot_segments_value,
                weight: deep_weights[2],
            },
            DeepComponent {
                codeword: 2,
                out_of_domain_point: ood_point_curr_row_times_zeta_pow_num_segments,
                out_of_domain_value:
                    out_of_domain_curr_row_times_zeta_pow_num_segments_rand_quot_segments_value,
                weight: deep_weights[3],
            },
        ];
        let fri_combination_codeword = deep_codeword(
            &fri_context,
            &combination_codewords,
            &deep_codeword_components,
        );
        drop(combination_codewords);
        profiler!(stop "sum");
        profiler!(stop "DEEP");

        profiler!(start "FRI");
        let revealed_current_row_indices =
            fri_prove(&fri, fri_combination_codeword, &mut proof_stream)?;
        assert_eq!(
            self.parameters.num_collinearity_checks,
            revealed_current_row_indices.len()
        );
        profiler!(stop "FRI");

        let in_domain_points = revealed_current_row_indices
            .iter()
            .map(|&i| domains.fri.value(u32::try_from(i).unwrap()));
        if Prover::zero_knowledge_is_violated(out_of_domain_point_curr_row, in_domain_points) {
            return Err(ProvingError::ZeroKnowledgeViolation);
        }

        profiler!(start "open trace leafs");
        // Open leafs of zipped codewords at indicated positions
        let main_row_err = |row: Vec<_>| ProvingError::TableRowConversionError {
            expected_len: MasterMainTable::NUM_COLUMNS,
            actual_len: row.len(),
        };
        let revealed_main_elems = gpu_main_table
            .reveal_rows(
                domains.fri,
                &revealed_current_row_indices,
                &context,
                &mut work_main,
            )
            .into_iter()
            .map(|row| row.try_into().map_err(main_row_err))
            .try_collect()?;
        let base_authentication_structure =
            main_merkle_tree.authentication_structure(&revealed_current_row_indices)?;
        proof_stream.enqueue(ProofItem::MasterMainTableRows(revealed_main_elems));
        proof_stream.enqueue(ProofItem::AuthenticationStructure(
            base_authentication_structure,
        ));
        drop(work_main);

        let aux_row_err = |row: Vec<_>| ProvingError::TableRowConversionError {
            expected_len: MasterAuxTable::NUM_COLUMNS,
            actual_len: row.len(),
        };
        let revealed_aux_elems = gpu_aux_table
            .reveal_rows(
                domains.fri,
                &revealed_current_row_indices,
                &context,
                &mut work_aux,
            )
            .into_iter()
            .map(|row| row.try_into().map_err(aux_row_err))
            .try_collect()?;
        let aux_authentication_structure =
            aux_merkle_tree.authentication_structure(&revealed_current_row_indices)?;
        proof_stream.enqueue(ProofItem::MasterAuxTableRows(revealed_aux_elems));
        proof_stream.enqueue(ProofItem::AuthenticationStructure(
            aux_authentication_structure,
        ));

        // Open quotient & combination codewords at the same positions as
        // main & aux codewords.
        let revealed_quotient_segments_rows = fri_domain_randomized_quotient_segment_codewords
            .rows(&revealed_current_row_indices)
            .into_iter()
            .map(|row| -> RandQuotientSegments { row.try_into().unwrap() })
            .collect_vec();
        let revealed_quotient_authentication_structure =
            quot_merkle_tree.authentication_structure(&revealed_current_row_indices)?;
        proof_stream.enqueue(ProofItem::QuotientSegmentsElements(
            revealed_quotient_segments_rows,
        ));
        proof_stream.enqueue(ProofItem::AuthenticationStructure(
            revealed_quotient_authentication_structure,
        ));
        profiler!(stop "open trace leafs");

        Ok(proof_stream.into())
    }
}
