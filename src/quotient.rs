//! The quotient segments, computed coset by coset on the GPU.

use triton_vm::challenges::Challenges;
use triton_vm::prelude::*;
use triton_vm::stark::NUM_QUOTIENT_SEGMENTS;
use triton_vm::stark::ProverDomains;
use triton_vm::table::master_table::MasterAuxTable;
use triton_vm::table::master_table::MasterMainTable;
use triton_vm::table::master_table::all_quotients_combined_in_points;
use triton_vm::twenty_first::math::x_field_element;
use triton_vm::twenty_first::prelude::Polynomial;

use crate::device::Buf;
use crate::device::Context;
use crate::device::DeviceTable;
use crate::ffi;
use crate::profiler;
use crate::tail::DevicePolys;
use crate::tapes::AIR_NUM_CONSTRAINTS;
use crate::tapes::AIR_TAPE;
use crate::tapes::AIR_TAPE_CONSTANTS;

/// The offsets of the cosets of the trace domain that make up the quotient
/// domain.
pub fn coset_offsets(domains: ProverDomains) -> Vec<BFieldElement> {
    let num_cosets = domains.quotient.len() / domains.trace.len();
    (0..num_cosets)
        .map(|i| domains.quotient.generator().mod_pow(i as u64) * domains.quotient.offset())
        .collect()
}

/// The randomized quotient segments. Mirrors
/// `Prover::compute_quotient_segments_with_jit_lde`, followed by
/// `Prover::quotient_segments_from_codeword` and
/// `Prover::randomize_quotient_segments`, given the randomizer segment.
///
#[allow(clippy::too_many_arguments)]
pub fn quotient_segments(
    domains: ProverDomains,
    gpu_main_table: &DeviceTable<MasterMainTable>,
    gpu_aux_table: &DeviceTable<MasterAuxTable>,
    context: &Context,
    work_main: &mut Option<Buf>,
    work_aux: &mut Option<Buf>,
    challenges: &Challenges,
    quotient_combination_weights: &[XFieldElement],
    quotient_segment_randomizer: &[XFieldElement],
) -> DevicePolys {
    assert_eq!(
        MasterAuxTable::NUM_CONSTRAINTS,
        quotient_combination_weights.len()
    );
    assert_eq!(MasterAuxTable::NUM_CONSTRAINTS, AIR_NUM_CONSTRAINTS);

    let quotient_domain = domains.quotient;
    let working_domain = domains.randomized_trace.pow(2).unwrap();
    let num_rows = working_domain.len();
    assert_eq!(context.n(), num_rows);
    assert_eq!(domains.trace.generator(), working_domain.generator());
    assert!(quotient_domain.len().is_multiple_of(num_rows));
    let num_cosets = quotient_domain.len() / num_rows;

    // Point `i` of the quotient domain is point `i / num_cosets` of coset
    // number `i % num_cosets`.
    let iota = quotient_domain.generator();
    let psi = quotient_domain.offset();

    let challenges_buf = Buf::from_slice(x_field_element::as_flat_slice(&challenges.challenges));
    let weights_buf = Buf::from_slice(x_field_element::as_flat_slice(quotient_combination_weights));
    let tape_buf = Buf::from_raw(AIR_TAPE);
    let tape_constants_buf = Buf::from_raw(AIR_TAPE_CONSTANTS);
    // The quotient stays while the tables' buffers come and go.
    let quotient_buf = Buf::new_at_end(3 * quotient_domain.len());

    profiler!(start "calculate quotients");
    // Two cosets are done at once, if the values of both tables on both
    // cosets can be had at the same time: evaluating on two cosets at once is
    // faster than on one after the other.
    let coset_offset = |coset_index: usize| iota.mod_pow(coset_index as u64) * psi;
    let (mut second_work_main, mut second_work_aux) = (None, None);

    // What is needed in any case gets its memory before anything that is
    // merely nice to have.
    let offsets = (0..num_cosets).map(coset_offset).collect::<Vec<_>>();
    if !offsets.iter().all(|&o| gpu_main_table.coset_is_cached(o)) {
        work_main.get_or_insert_with(|| Buf::new(gpu_main_table.coset_len(context)));
    }
    if !offsets.iter().all(|&o| gpu_aux_table.coset_is_cached(o)) {
        work_aux.get_or_insert_with(|| Buf::new(gpu_aux_table.coset_len(context)));
    }
    let mut coset_index = 0;
    while coset_index < num_cosets {
        profiler!(start "poly evaluate");
        let offsets = [coset_offset(coset_index), coset_offset(coset_index + 1)];
        let is_pair = coset_index + 1 < num_cosets
            && gpu_main_table.has_room_for_two_cosets(
                offsets,
                context,
                work_main,
                &mut second_work_main,
            )
            && gpu_aux_table.has_room_for_two_cosets(
                offsets,
                context,
                work_aux,
                &mut second_work_aux,
            );
        let values = if is_pair {
            let main =
                gpu_main_table.two_cosets(offsets, context, work_main, &mut second_work_main);
            let aux = gpu_aux_table.two_cosets(offsets, context, work_aux, &mut second_work_aux);
            vec![(main[0], aux[0]), (main[1], aux[1])]
        } else {
            let main = gpu_main_table.coset(offsets[0], context, work_main);
            let aux = gpu_aux_table.coset(offsets[0], context, work_aux);
            vec![(main, aux)]
        };
        profiler!(stop "poly evaluate");

        for (main_values, aux_values) in values {
            let working_domain = working_domain.with_offset(coset_offset(coset_index));
            profiler!(start "AIR evaluation");
            // The consistency zerofier, `X^n - 1`, is constant on the coset.
            let consistency_zerofier_inverse =
                (working_domain.offset().mod_pow(num_rows as u64) - bfe!(1)).inverse();
            // SAFETY: the buffers have the lengths the kernel assumes.
            unsafe {
                ffi::gpu_air_tape(
                    main_values,
                    aux_values,
                    num_rows as u64,
                    1,
                    challenges_buf.as_ptr(),
                    weights_buf.as_ptr(),
                    tape_buf.as_ptr(),
                    AIR_TAPE.len() as u32,
                    tape_constants_buf.as_ptr(),
                    working_domain.offset().raw_u64(),
                    context.twiddles_ptr(),
                    consistency_zerofier_inverse.raw_u64(),
                    domains.trace.generator().inverse().raw_u64(),
                    quotient_buf.as_ptr(),
                    num_cosets as u64,
                    coset_index as u64,
                );
            }
            profiler!(stop "AIR evaluation");
            coset_index += 1;
        }
    }
    drop((second_work_main, second_work_aux));
    // The quotient's segments need room, and no table's values on a coset
    // are needed again soon.
    *work_main = None;
    *work_aux = None;
    profiler!(stop "calculate quotients");

    profiler!(start "overflow domain");
    let overflow = domains.quotient_overflow.map(|overflow_domain| {
        let next_row_domain =
            overflow_domain.with_offset(overflow_domain.offset() * domains.trace.generator());
        let short_domains = [overflow_domain, next_row_domain];
        let rows_main = gpu_main_table.rows_on_short_domains(&short_domains, context);
        let rows_aux = gpu_aux_table.rows_on_short_domains(&short_domains, context);
        profiler!(start "AIR");
        let quotient_values = all_quotients_combined_in_points(
            &overflow_domain.values(),
            [rows_main[0].view(), rows_main[1].view()],
            [rows_aux[0].view(), rows_aux[1].view()],
            domains.trace,
            challenges,
            quotient_combination_weights,
        );
        profiler!(stop "AIR");
        (overflow_domain, quotient_values)
    });
    profiler!(stop "overflow domain");

    // See `Prover::quotient_segments_from_codeword` for the reasoning.
    profiler!(start "interpolate quotient segments");
    let quotient_domain_len = quotient_domain.len();
    let log_len = quotient_domain_len.ilog2() as usize;

    // The wrapped quotient: the interpolant of the values on the quotient
    // domain, with coefficients in bit-reversed order.
    let inverse_generator = quotient_domain.generator().inverse();
    let inverse_twiddles = Buf::powers(inverse_generator, quotient_domain_len / 2);
    let len_inverse = bfe!(quotient_domain_len as u64).inverse();
    // SAFETY: the buffers have the lengths the kernels assume.
    unsafe {
        ffi::gpu_ntt(
            quotient_buf.as_ptr(),
            3,
            log_len as i32,
            inverse_twiddles.as_ptr(),
            6,
        );
        ffi::gpu_scale_powers_bitrev(
            quotient_buf.as_ptr(),
            3,
            log_len as i32,
            quotient_domain.offset().inverse().raw_u64(),
            len_inverse.raw_u64(),
        );
    }

    // What to add to which coefficient of the quotient to undo the wrapping.
    let mut corrections = vec![];
    let mut num_coefficients = quotient_domain_len;
    if let Some((overflow_domain, quotient_values)) = overflow {
        let overflow_domain_len = overflow_domain.len();
        assert_eq!(overflow_domain_len, quotient_values.len());
        assert!(quotient_domain_len.is_multiple_of(overflow_domain_len));
        let log_overflow_len = overflow_domain_len.ilog2() as usize;

        let c = quotient_domain.offset().mod_pow(quotient_domain_len as u64);
        assert_eq!(
            -c,
            overflow_domain.offset().mod_pow(quotient_domain_len as u64)
        );

        // r(X) = w(X) mod (X^E - γ^E)
        let gamma_to_the_e = overflow_domain.offset().mod_pow(overflow_domain_len as u64);
        let num_terms = quotient_domain_len / overflow_domain_len;
        let natural_powers = crate::device::powers(gamma_to_the_e, num_terms);
        let shift = usize::BITS as usize - (log_len - log_overflow_len);
        let reversed_powers = (0..num_terms)
            .map(|t| {
                natural_powers[if num_terms == 1 {
                    0
                } else {
                    t.reverse_bits() >> shift
                }]
            })
            .collect::<Vec<_>>();
        let reversed_powers = Buf::from_slice(&reversed_powers);
        let remainder = Buf::new(3 * overflow_domain_len);
        // SAFETY: the buffers have the lengths the kernel assumes.
        unsafe {
            ffi::gpu_reduce_short(
                quotient_buf.as_ptr(),
                3,
                log_len as i32,
                log_overflow_len as i32,
                reversed_powers.as_ptr(),
                1,
                remainder.as_ptr(),
            );
        }
        let mut remainder_columns = vec![bfe!(0); 3 * overflow_domain_len];
        remainder.download(&mut remainder_columns);
        let wrapped_remainder = (0..overflow_domain_len)
            .map(|i| {
                XFieldElement::new(
                    [0, 1, 2].map(|k| remainder_columns[k * overflow_domain_len + i]),
                )
            })
            .collect::<Vec<_>>();
        let wrapped_values = overflow_domain.evaluate(&Polynomial::new(wrapped_remainder));

        let scale = (-c - c).inverse();
        let high_values = quotient_values
            .into_iter()
            .zip(wrapped_values)
            .map(|(quotient_value, wrapped_value)| (quotient_value - wrapped_value) * scale)
            .collect::<Vec<_>>();
        let mut high_coefficients = overflow_domain
            .interpolate(&high_values)
            .into_coefficients();
        high_coefficients.resize(overflow_domain_len, xfe!(0));

        for (i, &high_coefficient) in high_coefficients.iter().enumerate() {
            corrections.push((i, -(high_coefficient * c)));
            corrections.push((quotient_domain_len + i, high_coefficient));
        }
        num_coefficients += overflow_domain_len;
    }

    // The segments, with room for the randomizer segment: coefficient `i` of
    // segment `j` is coefficient `j + NUM_QUOTIENT_SEGMENTS·i`.
    let segment_len = num_coefficients
        .div_ceil(NUM_QUOTIENT_SEGMENTS)
        .max(quotient_segment_randomizer.len())
        .next_power_of_two();
    let log_segment_len = segment_len.ilog2() as usize;
    let segments = DevicePolys::zeros(NUM_QUOTIENT_SEGMENTS + 1, log_segment_len);
    // SAFETY: the buffers have the lengths the kernel assumes.
    unsafe {
        ffi::gpu_split_segments(
            quotient_buf.as_ptr(),
            3,
            log_len as i32,
            segments.buf.as_ptr(),
            log_segment_len as i32,
            NUM_QUOTIENT_SEGMENTS as u64,
        );
    }

    // Segment `j` of base column `k` is column `3·j + k`; coefficient `i` is
    // at the position with the bits of `i` reversed.
    let position = |segment: usize, index: usize, k: usize| {
        let reversed = match log_segment_len {
            0 => 0,
            _ => index.reverse_bits() >> (usize::BITS as usize - log_segment_len),
        };
        (((3 * segment + k) << log_segment_len) + reversed) as u64
    };
    let randomizer = quotient_segment_randomizer.iter().enumerate();
    let pokes = corrections
        .into_iter()
        .map(|(i, value)| (i % NUM_QUOTIENT_SEGMENTS, i / NUM_QUOTIENT_SEGMENTS, value))
        .chain(randomizer.map(|(i, &value)| (NUM_QUOTIENT_SEGMENTS, i, value)));
    let (positions, values): (Vec<_>, Vec<_>) = pokes
        .flat_map(|(segment, index, value)| {
            [0, 1, 2].map(|k| (position(segment, index, k), value.coefficients[k].raw_u64()))
        })
        .unzip();
    let (positions, values) = (Buf::from_raw(&positions), Buf::from_raw(&values));
    // SAFETY: the positions are within the buffer.
    unsafe {
        ffi::gpu_poke_add(
            segments.buf.as_ptr(),
            positions.as_ptr(),
            values.as_ptr(),
            positions.len() as u64,
        );
    }
    profiler!(stop "interpolate quotient segments");

    // Randomize the segments “from the right”: coefficient `j` of `s_i` is
    // coefficient `j` of `q_i` minus `ζ^i·ζ^(k·j)` times coefficient `j` of
    // `s_(i+1)`. See `Prover::randomize_quotient_segments`.
    profiler!(start "randomize quotient segments");
    let zeta_to_the_k = Stark::ZETA.mod_pow(NUM_QUOTIENT_SEGMENTS as u64);
    for i in (0..NUM_QUOTIENT_SEGMENTS).rev() {
        let minus_zeta_to_the_i = -Stark::ZETA.mod_pow(i as u64);
        // SAFETY: the segments are distinct parts of the buffer.
        unsafe {
            let segment = segments.buf.as_ptr().add((3 * i) << log_segment_len);
            ffi::gpu_add_scaled_powers_bitrev(
                segment,
                segment.add(3 << log_segment_len),
                3,
                log_segment_len as i32,
                zeta_to_the_k.raw_u64(),
                minus_zeta_to_the_i.raw_u64(),
            );
        }
    }
    profiler!(stop "randomize quotient segments");

    segments
}
