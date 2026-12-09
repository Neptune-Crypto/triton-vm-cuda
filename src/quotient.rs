//! The quotient segments, computed coset by coset on the GPU.

use ndarray::Array2;
use triton_vm::arithmetic_domain::ArithmeticDomain;
use triton_vm::challenges::Challenges;
use triton_vm::prelude::*;
use triton_vm::stark::NUM_QUOTIENT_SEGMENTS;
use triton_vm::stark::ProverDomains;
use triton_vm::table::master_table::MasterAuxTable;
use triton_vm::table::master_table::MasterMainTable;
use triton_vm::table::master_table::all_quotients_combined_in_points;
use triton_vm::twenty_first::math::traits::PrimitiveRootOfUnity;
use triton_vm::twenty_first::math::x_field_element;
use triton_vm::twenty_first::prelude::Polynomial;

use crate::device::Buf;
use crate::device::Context;
use crate::device::DeviceTable;
use crate::ffi;
use crate::profiler;
use crate::tail::DevicePolys;
use crate::tapes::AIR_EDGE_TAPE;
use crate::tapes::AIR_EDGE_TAPE_CONSTANTS;
use crate::tapes::AIR_INNER_DEGREE;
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
    num_trace_randomizers: usize,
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
    let coset_offset = |coset_index: usize| iota.mod_pow(coset_index as u64) * psi;

    // On the last coset, only the few constraints of the first and the last
    // row are evaluated, if the others' part of the quotient can be derived
    // from the other cosets; see `LastCoset`.
    let last_coset = LastCoset::new(domains, num_cosets, num_trace_randomizers);
    let edge_tape = last_coset.as_ref().map(|_| {
        let tape = Buf::from_raw(AIR_EDGE_TAPE);
        let constants = Buf::from_raw(if AIR_EDGE_TAPE_CONSTANTS.is_empty() {
            &[0]
        } else {
            AIR_EDGE_TAPE_CONSTANTS
        });
        (tape, constants)
    });

    profiler!(start "calculate quotients");
    // Two cosets are done at once, if the values of both tables on both
    // cosets can be had at the same time: evaluating on two cosets at once is
    // faster than on one after the other.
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
            let is_last = coset_index + 1 == num_cosets;
            let (tape, tape_len, constants, inner) = match (&last_coset, &edge_tape) {
                (Some(_), Some((tape, constants))) if is_last => (
                    tape.as_ptr(),
                    AIR_EDGE_TAPE.len(),
                    constants.as_ptr(),
                    std::ptr::null_mut(),
                ),
                (Some(last_coset), _) => (
                    tape_buf.as_ptr(),
                    AIR_TAPE.len(),
                    tape_constants_buf.as_ptr(),
                    last_coset.inner_values(coset_index),
                ),
                _ => (
                    tape_buf.as_ptr(),
                    AIR_TAPE.len(),
                    tape_constants_buf.as_ptr(),
                    std::ptr::null_mut(),
                ),
            };
            // SAFETY: the buffers have the lengths the kernel assumes.
            unsafe {
                ffi::gpu_air_tape(
                    main_values,
                    aux_values,
                    num_rows as u64,
                    1,
                    challenges_buf.as_ptr(),
                    weights_buf.as_ptr(),
                    tape,
                    tape_len as u32,
                    constants,
                    working_domain.offset().raw_u64(),
                    context.twiddles_ptr(),
                    consistency_zerofier_inverse.raw_u64(),
                    domains.trace.generator().inverse().raw_u64(),
                    quotient_buf.as_ptr(),
                    num_cosets as u64,
                    coset_index as u64,
                    inner,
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

    // The tables' rows in the points of the overflow domain, and in the
    // points that the last coset is derived from, with the rows that follow
    // them: all of those in one pass over the tables.
    profiler!(start "overflow domain");
    let next_row =
        |domain: ArithmeticDomain| domain.with_offset(domain.offset() * domains.trace.generator());
    let sample_domain = last_coset
        .as_ref()
        .map(|last_coset| last_coset.sample_domain(coset_offset(num_cosets - 1)));
    let short_domains = domains
        .quotient_overflow
        .into_iter()
        .chain(sample_domain)
        .flat_map(|domain| [domain, next_row(domain)])
        .collect::<Vec<_>>();
    let (mut rows_main, mut rows_aux) = (vec![], vec![]);
    if !short_domains.is_empty() {
        rows_main = gpu_main_table.rows_on_short_domains(&short_domains, context);
        rows_aux = gpu_aux_table.rows_on_short_domains(&short_domains, context);
    }
    let overflow = domains.quotient_overflow.map(|overflow_domain| {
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

    if let Some(last_coset) = last_coset {
        profiler!(start "derive last coset");
        let first_sample_rows = rows_main.len() - 2;
        last_coset.derive(
            &offsets,
            context,
            domains.trace,
            [
                &rows_main[first_sample_rows],
                &rows_main[first_sample_rows + 1],
            ],
            [
                &rows_aux[first_sample_rows],
                &rows_aux[first_sample_rows + 1],
            ],
            [
                &challenges_buf,
                &weights_buf,
                &tape_buf,
                &tape_constants_buf,
            ],
            &quotient_buf,
        );
        profiler!(stop "derive last coset");
    }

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

/// Derives the quotient's values on the last coset of the trace domain from
/// its values on the other cosets.
///
/// The quotient is a sum of four parts, one per kind of constraint. Take the
/// part `f` of the consistency and transition constraints, which is where
/// almost all of the work is: its constraints are divided by a zerofier of
/// degree about `n`, the length of the trace domain, so with constraints of
/// degree 4, `f` has only few more than `3n` coefficients, while the quotient
/// domain has `4n` points.
///
/// Write `f = Σ_j x^(jn)·f_j` with `f_j` of degree less than `n`, for `j` up
/// to `d`, the number of cosets other than the last one. On the coset with
/// offset `s`, `x^n` is the constant `c = s^n`, so the values of `f` there
/// are those of `g_c = Σ_j c^j·f_j`, whose coefficients the inverse transform
/// of the values gives. The coefficients of `g_c` are polynomials in `c` of
/// degree `d`: were it not for `f_d`, `d` cosets would determine them, and
/// with them `g_c` for the last coset, by interpolation. With the weights
/// `λ_k` of that interpolation,
///
///   g_last = Σ_k λ_k·g_k + (c_last^d - Σ_k λ_k·c_k^d)·f_d.
///
/// `f_d` has few coefficients: fewer than the overflow domain has points. It
/// follows from the values of `f` in as many points of the last coset, which
/// make for a coset of a short subgroup. Those values are cheap: the tables'
/// rows in few points come from the interpolants' coefficients.
///
/// The constraints of the first and the last row are divided by a zerofier
/// of degree 1: their part of the quotient has as many coefficients as the
/// quotient domain has points, and then some. It is evaluated on all
/// cosets; those constraints are few.
struct LastCoset {
    /// The part `f` of the quotient on all cosets but the last, coset by
    /// coset, as three columns each.
    inner: Buf,
    n: usize,
    num_known_cosets: usize,
    sample_len: usize,
}

impl LastCoset {
    /// `None` if the last coset cannot be derived, or if there is no
    /// memory for doing so.
    fn new(
        domains: ProverDomains,
        num_cosets: usize,
        num_trace_randomizers: usize,
    ) -> Option<Self> {
        let n = domains.trace.len();
        let sample_len = domains.quotient_overflow?.len();
        let num_known_cosets = num_cosets.checked_sub(1)?;

        // The constraints are over polynomials of degree `n + r - 1`; the
        // transition zerofier, which has the lower degree, has degree `n - 1`.
        let trace_polynomial_degree = (n + num_trace_randomizers).checked_sub(1)?;
        let num_coefficients = (AIR_INNER_DEGREE * trace_polynomial_degree + 2).checked_sub(n)?;
        let is_derivable = num_known_cosets >= 1
            && sample_len <= n
            && n.is_multiple_of(sample_len)
            && num_coefficients <= num_known_cosets * n + sample_len;
        if !is_derivable {
            return None;
        }
        Some(Self {
            inner: Buf::try_new(num_known_cosets * 3 * n)?,
            n,
            num_known_cosets,
            sample_len,
        })
    }

    /// Where the kernel puts the part `f` of the quotient on the given coset.
    fn inner_values(&self, coset_index: usize) -> *mut u64 {
        assert!(coset_index < self.num_known_cosets);
        // SAFETY: within the buffer.
        unsafe { self.inner.as_ptr().add(coset_index * 3 * self.n) }
    }

    /// The points of the last coset in which `f` is evaluated.
    fn sample_domain(&self, last_offset: BFieldElement) -> ArithmeticDomain {
        ArithmeticDomain::of_length(self.sample_len)
            .unwrap()
            .with_offset(last_offset)
    }

    /// Adds the part `f` of the quotient on the last coset to the quotient's
    /// values, given the tables' rows in the points of the sample domain, the
    /// rows that follow those, and what the kernel that evaluates the
    /// constraints needs: challenges, weights, tape, and the tape's
    /// constants.
    #[allow(clippy::too_many_arguments)]
    fn derive(
        self,
        offsets: &[BFieldElement],
        context: &Context,
        trace_domain: ArithmeticDomain,
        rows_main: [&Array2<BFieldElement>; 2],
        rows_aux: [&Array2<XFieldElement>; 2],
        [challenges, weights, tape, tape_constants]: [&Buf; 4],
        quotient: &Buf,
    ) {
        let (n, d, sample_len) = (self.n, self.num_known_cosets, self.sample_len);
        let log_n = context.log_n;
        let num_cosets = offsets.len();
        let last_offset = offsets[d];
        let sample_domain = self.sample_domain(last_offset);

        // The values of `f` in the sample points: the kernel sees a table
        // whose first half are the rows in those points, and whose second
        // half are the rows that follow them.
        let main_columns = (0..rows_main[0].ncols())
            .flat_map(|column| rows_main.map(|rows| rows.column(column)))
            .flat_map(|column| column.into_iter().copied())
            .collect::<Vec<_>>();
        let aux_columns = (0..rows_aux[0].ncols())
            .flat_map(|column| [0, 1, 2].map(|k| (column, k)))
            .flat_map(|(column, k)| {
                rows_aux
                    .map(|rows| rows.column(column))
                    .into_iter()
                    .flat_map(move |column| column.into_iter().map(move |x| x.coefficients[k]))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let (main_columns, aux_columns) = (
            Buf::from_slice(&main_columns),
            Buf::from_slice(&aux_columns),
        );
        let sample_generator = BFieldElement::primitive_root_of_unity(sample_len as u64).unwrap();
        let sample_points = Buf::powers(sample_generator, sample_len);
        let (total, inner) = (Buf::new(6 * sample_len), Buf::new(6 * sample_len));
        let consistency_zerofier_inverse = (last_offset.mod_pow(n as u64) - bfe!(1)).inverse();
        // SAFETY: the buffers have the lengths the kernel assumes.
        unsafe {
            ffi::gpu_air_tape(
                main_columns.as_ptr(),
                aux_columns.as_ptr(),
                2 * sample_len as u64,
                sample_len as u64,
                challenges.as_ptr(),
                weights.as_ptr(),
                tape.as_ptr(),
                AIR_TAPE.len() as u32,
                tape_constants.as_ptr(),
                last_offset.raw_u64(),
                sample_points.as_ptr(),
                consistency_zerofier_inverse.raw_u64(),
                trace_domain.generator().inverse().raw_u64(),
                total.as_ptr(),
                1,
                0,
                inner.as_ptr(),
            );
        }
        let mut sample_columns = vec![bfe!(0); 6 * sample_len];
        inner.download(&mut sample_columns);
        let sample_values = (0..sample_len)
            .map(|i| XFieldElement::new([0, 1, 2].map(|k| sample_columns[2 * k * sample_len + i])));

        // g_k for the known cosets: the inverse transform also undoes the
        // coset's offset.
        let inverse_generator = trace_domain.generator().inverse();
        let inverse_twiddles = Buf::powers(inverse_generator, (n / 2).max(1));
        let scaled_twiddles = Buf::new(n);
        let len_inverse = bfe!(n as u64).inverse();
        for (k, &offset) in offsets[..d].iter().enumerate() {
            // SAFETY: the buffers have the lengths the kernels assume.
            unsafe {
                ffi::gpu_scaled_twiddles(
                    scaled_twiddles.as_ptr(),
                    log_n as i32,
                    inverse_twiddles.as_ptr(),
                    offset.inverse().raw_u64(),
                );
                ffi::gpu_ntt_dif(
                    self.inner_values(k),
                    3,
                    log_n as i32,
                    scaled_twiddles.as_ptr(),
                    len_inverse.raw_u64(),
                );
            }
        }

        // Σ_k λ_k·g_k
        let c = offsets
            .iter()
            .map(|offset| offset.mod_pow(n as u64))
            .collect::<Vec<_>>();
        let lambda = (0..d)
            .map(|k| {
                let others = (0..d).filter(|&j| j != k);
                let numerator = others
                    .clone()
                    .fold(bfe!(1), |product, j| product * (c[d] - c[j]));
                let denominator = others.fold(bfe!(1), |product, j| product * (c[k] - c[j]));
                numerator / denominator
            })
            .collect::<Vec<_>>();
        let last = Buf::new(3 * n);
        for (k, lambda) in lambda.iter().enumerate() {
            // SAFETY: both hold three columns of `n` elements.
            unsafe {
                ffi::gpu_add_scaled(
                    last.as_ptr(),
                    self.inner_values(k),
                    3 * n as u64,
                    lambda.raw_u64(),
                    i32::from(k == 0),
                );
            }
        }
        drop(self.inner);

        // That sum's values in the sample points: those of its remainder
        // modulo `x^len - offset^len`.
        let log_sample_len = sample_len.ilog2() as usize;
        let num_terms = n / sample_len;
        let natural_powers =
            crate::device::powers(last_offset.mod_pow(sample_len as u64), num_terms);
        let shift = usize::BITS as usize - (log_n - log_sample_len);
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
        let remainder = Buf::new(3 * sample_len);
        // SAFETY: the buffers have the lengths the kernel assumes.
        unsafe {
            ffi::gpu_reduce_short(
                last.as_ptr(),
                3,
                log_n as i32,
                log_sample_len as i32,
                reversed_powers.as_ptr(),
                1,
                remainder.as_ptr(),
            );
        }
        let mut remainder_columns = vec![bfe!(0); 3 * sample_len];
        remainder.download(&mut remainder_columns);
        let remainder = (0..sample_len)
            .map(|i| XFieldElement::new([0, 1, 2].map(|k| remainder_columns[k * sample_len + i])))
            .collect::<Vec<_>>();
        let sum_values = sample_domain.evaluate(&Polynomial::new(remainder));

        // f_d, and with it g_last
        let power = |x: BFieldElement| x.mod_pow(d as u64);
        let kappa = power(c[d])
            - (0..d)
                .map(|k| lambda[k] * power(c[k]))
                .sum::<BFieldElement>();
        let kappa_inverse = kappa.inverse();
        let high_values = sample_values
            .zip(sum_values)
            .map(|(value, sum_value)| (value - sum_value) * kappa_inverse)
            .collect::<Vec<_>>();
        let high_coefficients = sample_domain.interpolate(&high_values).into_coefficients();
        let position = |index: usize, k: usize| {
            let reversed = match log_n {
                0 => 0,
                _ => index.reverse_bits() >> (usize::BITS as usize - log_n),
            };
            ((k << log_n) + reversed) as u64
        };
        let (positions, values): (Vec<_>, Vec<_>) = high_coefficients
            .iter()
            .enumerate()
            .flat_map(|(i, &coefficient)| {
                let value = coefficient * kappa;
                [0, 1, 2].map(|k| (position(i, k), value.coefficients[k].raw_u64()))
            })
            .unzip();
        if !positions.is_empty() {
            let (positions, values) = (Buf::from_raw(&positions), Buf::from_raw(&values));
            // SAFETY: the positions are within the buffer.
            unsafe {
                ffi::gpu_poke_add(
                    last.as_ptr(),
                    positions.as_ptr(),
                    values.as_ptr(),
                    positions.len() as u64,
                );
            }
        }

        // The values on the last coset join those of the other constraints.
        // SAFETY: the buffers have the lengths the kernels assume.
        unsafe {
            ffi::gpu_scaled_twiddles(
                scaled_twiddles.as_ptr(),
                log_n as i32,
                context.twiddles_ptr(),
                last_offset.raw_u64(),
            );
            ffi::gpu_ntt_dit(
                last.as_ptr(),
                last.as_ptr(),
                3,
                log_n as i32,
                scaled_twiddles.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                0,
            );
            ffi::gpu_add_columns(
                quotient.as_ptr(),
                (num_cosets * n) as u64,
                last.as_ptr(),
                n as u64,
                num_cosets as u64,
                d as u64,
            );
        }
    }
}
