//! Everything after the quotient segments: codewords over the FRI domain,
//! the DEEP update, and FRI.

use triton_vm::arithmetic_domain::ArithmeticDomain;
use triton_vm::error::ProvingError;
use triton_vm::fri::Fri;
use triton_vm::prelude::*;
use triton_vm::proof_item::FriResponse;
use triton_vm::proof_item::ProofItem;
use triton_vm::proof_stream::ProofStream;
use triton_vm::twenty_first::math::x_field_element;

use crate::device::Buf;
use crate::device::CosetScaling;
use crate::device::DeviceMerkleTree;
use crate::device::base_column_weights;
use crate::device::combine_base_columns;
use crate::device::evaluate_base_columns;
use crate::device::flat_mut;
use crate::device::ntt_radix;
use crate::ffi;

/// What evaluating polynomials on a domain needs.
#[derive(Debug)]
pub struct DomainContext {
    pub domain: ArithmeticDomain,
    log_len: usize,
    twiddles: Buf,
    scaling: CosetScaling,
}

impl DomainContext {
    pub fn new(domain: ArithmeticDomain) -> Self {
        let len = domain.len();
        let log_len = len.ilog2() as usize;
        let twiddles = Buf::powers(domain.generator(), len / 2);
        let scaling = CosetScaling::new(domain.offset(), log_len, &twiddles);
        Self {
            domain,
            log_len,
            twiddles,
            scaling,
        }
    }

    /// The values of the polynomials on the domain.
    pub fn evaluate(&self, polynomials: &[&[XFieldElement]]) -> Codewords {
        self.evaluate_mixed(polynomials, &[])
    }

    /// The values on the domain of polynomials given by their coefficients,
    /// followed by those of polynomials that are on the GPU already.
    pub fn evaluate_mixed(
        &self,
        polynomials: &[&[XFieldElement]],
        device_polynomials: &[&DevicePolys],
    ) -> Codewords {
        let len = self.domain.len();
        let num_device_polynomials = device_polynomials
            .iter()
            .map(|p| p.num_polys)
            .sum::<usize>();
        let num_base_columns = 3 * (polynomials.len() + num_device_polynomials);
        let buf = Buf::new(num_base_columns * len);
        // SAFETY: the buffers have the lengths the kernels assume.
        unsafe {
            if !polynomials.is_empty() {
                ffi::gpu_zero(buf.as_ptr(), 8 * (3 * polynomials.len() * len) as u64);
            }
            for (i, coefficients) in polynomials.iter().enumerate() {
                assert!(coefficients.len() <= len);
                let coefficients = Buf::from_slice(x_field_element::as_flat_slice(coefficients));
                ffi::gpu_scatter_poly(
                    coefficients.as_ptr(),
                    (coefficients.len() / 3) as u64,
                    buf.as_ptr().add(3 * i * len),
                    self.log_len as i32,
                );
            }
            let mut first_column = 3 * polynomials.len();
            for polys in device_polynomials {
                assert!(polys.log_len <= self.log_len);
                ffi::gpu_spread(
                    polys.buf.as_ptr(),
                    buf.as_ptr().add(first_column * len),
                    3 * polys.num_polys as u64,
                    polys.log_len as i32,
                    self.log_len as i32,
                );
                first_column += 3 * polys.num_polys;
            }
            ffi::gpu_ntt_dit(
                buf.as_ptr(),
                buf.as_ptr(),
                num_base_columns as u64,
                self.log_len as i32,
                self.scaling.twiddles(&self.twiddles),
                self.scaling.lo(),
                self.scaling.hi(),
                ntt_radix(),
            );
        }
        Codewords {
            num_base_columns,
            len,
            buf,
        }
    }
}

/// The linear combination of the trace-randomized columns of two tables,
/// given the two parts of each table's linear combination; see
/// `DeviceTable::weighted_sum_of_columns`.
pub fn combination_polynomial(
    parts_0: &(Buf, Buf),
    parts_1: &(Buf, Buf),
    log_n: usize,
) -> DevicePolys {
    let buf = Buf::new(3 << (log_n + 1));
    // SAFETY: the buffers have the lengths the kernel assumes.
    unsafe {
        ffi::gpu_combine_randomized(
            parts_0.0.as_ptr(),
            parts_1.0.as_ptr(),
            parts_0.1.as_ptr(),
            parts_1.1.as_ptr(),
            log_n as i32,
            buf.as_ptr(),
        );
    }
    DevicePolys {
        num_polys: 1,
        log_len: log_n + 1,
        buf,
    }
}

/// Polynomials over the extension field in GPU memory: three columns of
/// base field elements per polynomial, each holding 2^log_len coefficients
/// in bit-reversed order.
#[derive(Debug)]
pub struct DevicePolys {
    pub num_polys: usize,
    pub log_len: usize,
    pub(crate) buf: Buf,
}

impl DevicePolys {
    /// Polynomials that are all zero.
    pub fn zeros(num_polys: usize, log_len: usize) -> Self {
        let buf = Buf::new((3 * num_polys) << log_len);
        // SAFETY: the buffer has the length passed on.
        unsafe { ffi::gpu_zero(buf.as_ptr(), 8 * ((3 * num_polys) << log_len) as u64) };
        Self {
            num_polys,
            log_len,
            buf,
        }
    }

    /// The values of all polynomials in the given points: indexed by point,
    /// then by polynomial.
    pub fn evaluate_in(&self, points: &[XFieldElement]) -> Vec<Vec<XFieldElement>> {
        evaluate_base_columns(self.buf.as_ptr(), 3 * self.num_polys, self.log_len, points)
            .iter()
            .map(|values| combine_base_columns(values, 3))
            .collect()
    }

    /// The linear combination of the polynomials with the given weights.
    pub fn weighted_sum(&self, weights: &[XFieldElement]) -> Self {
        assert_eq!(self.num_polys, weights.len());
        let base_weights = base_column_weights(weights, 3);
        let base_weights = Buf::from_slice(x_field_element::as_flat_slice(&base_weights));
        let buf = Buf::new(3 << self.log_len);
        // SAFETY: the buffers have the lengths the kernel assumes.
        unsafe {
            ffi::gpu_weighted_sum_columns(
                self.buf.as_ptr(),
                3 * self.num_polys as u64,
                1 << self.log_len,
                base_weights.as_ptr(),
                buf.as_ptr(),
            );
        }
        Self {
            num_polys: 1,
            log_len: self.log_len,
            buf,
        }
    }
}

/// Codewords of extension field elements, each stored as three columns of
/// base field elements.
#[derive(Debug)]
pub struct Codewords {
    pub num_base_columns: usize,
    pub len: usize,
    buf: Buf,
}

impl Codewords {
    /// The Merkle tree whose leaf `i` is the hash of element `i` of all
    /// codewords.
    pub fn merkle_tree_of_rows(&self) -> DeviceMerkleTree {
        let tree = DeviceMerkleTree::new(self.len);
        // SAFETY: the buffers have the lengths the kernel assumes.
        unsafe {
            ffi::gpu_hash_rows(
                self.buf.as_ptr(),
                self.num_base_columns as i32,
                self.len as u64,
                tree.leafs_ptr(),
                bfe!(1).raw_u64(),
                1,
                0,
            );
        }
        tree.build();
        tree
    }

    /// Element `i` of all codewords, for every given `i`.
    pub fn rows(&self, indices: &[usize]) -> Vec<Vec<XFieldElement>> {
        let device_indices = indices.iter().map(|&i| i as u64).collect::<Vec<_>>();
        let device_indices = Buf::from_raw(&device_indices);
        let gathered = Buf::new(indices.len() * self.num_base_columns);
        // SAFETY: the buffers have the lengths the kernel assumes.
        unsafe {
            ffi::gpu_gather_rows(
                self.buf.as_ptr(),
                self.num_base_columns as u64,
                self.len as u64,
                device_indices.as_ptr(),
                indices.len() as u64,
                gathered.as_ptr(),
            );
        }
        let mut elements = vec![xfe!(0); indices.len() * self.num_base_columns / 3];
        gathered.download(flat_mut(&mut elements));
        elements
            .chunks(self.num_base_columns / 3)
            .map(<[_]>::to_vec)
            .collect()
    }

    fn download(&self) -> Vec<XFieldElement> {
        assert_eq!(3, self.num_base_columns);
        let mut columns = vec![bfe!(0); 3 * self.len];
        self.buf.download(&mut columns);
        (0..self.len)
            .map(|i| {
                XFieldElement::new([columns[i], columns[self.len + i], columns[2 * self.len + i]])
            })
            .collect()
    }
}

/// A codeword to apply the DEEP update to: its index among the codewords,
/// the out-of-domain point, the codeword's polynomial's value there, and the
/// weight of the result in the combination codeword.
#[derive(Debug, Copy, Clone)]
pub struct DeepComponent {
    pub codeword: usize,
    pub out_of_domain_point: XFieldElement,
    pub out_of_domain_value: XFieldElement,
    pub weight: XFieldElement,
}

/// Mirrors `Prover::deep_codeword`.
pub fn deep_codeword(
    context: &DomainContext,
    codewords: &Codewords,
    components: &[DeepComponent],
) -> Codewords {
    let len = context.domain.len();
    assert_eq!(len, codewords.len);
    let device_components = components
        .iter()
        .flat_map(|component| {
            assert!(3 * component.codeword < codewords.num_base_columns);
            let fields = [
                component.out_of_domain_point,
                component.out_of_domain_value,
                component.weight,
            ];
            let fields = fields
                .into_iter()
                .flat_map(|field| field.coefficients.map(|c| c.raw_u64()));
            [component.codeword as u64].into_iter().chain(fields)
        })
        .collect::<Vec<_>>();
    let device_components = Buf::from_raw(&device_components);
    let buf = Buf::new(3 * len);
    // SAFETY: the buffers have the lengths the kernel assumes.
    unsafe {
        ffi::gpu_deep(
            codewords.buf.as_ptr(),
            context.log_len as i32,
            context.domain.offset().raw_u64(),
            context.domain.generator().raw_u64(),
            device_components.as_ptr(),
            components.len() as i32,
            buf.as_ptr(),
        );
    }
    Codewords {
        num_base_columns: 3,
        len,
        buf,
    }
}

struct FriRound {
    domain: ArithmeticDomain,
    codeword: Codewords,
    merkle_tree: DeviceMerkleTree,
}

impl FriRound {
    fn new(domain: ArithmeticDomain, codeword: Codewords) -> Self {
        assert_eq!(domain.len(), codeword.len);
        let merkle_tree = DeviceMerkleTree::new(codeword.len);
        // SAFETY: the buffers have the lengths the kernel assumes.
        unsafe {
            ffi::gpu_xfe_leafs(
                codeword.buf.as_ptr(),
                codeword.len as u64,
                merkle_tree.leafs_ptr(),
            )
        };
        merkle_tree.build();
        Self {
            domain,
            codeword,
            merkle_tree,
        }
    }

    fn split_and_fold(&self, folding_challenge: XFieldElement) -> Codewords {
        let len = self.codeword.len;
        let challenge = Buf::from_slice(&folding_challenge.coefficients);
        let buf = Buf::new(3 * len / 2);
        // SAFETY: the buffers have the lengths the kernel assumes.
        unsafe {
            ffi::gpu_fri_fold(
                self.codeword.buf.as_ptr(),
                len as u64,
                self.domain.offset().inverse().raw_u64(),
                self.domain.generator().inverse().raw_u64(),
                challenge.as_ptr(),
                bfe!(2).inverse().raw_u64(),
                buf.as_ptr(),
            );
        }
        Codewords {
            num_base_columns: 3,
            len: len / 2,
            buf,
        }
    }

    fn reveal(
        &self,
        indices: &[usize],
        proof_stream: &mut ProofStream,
    ) -> Result<(), ProvingError> {
        let revealed_leaves = self
            .codeword
            .rows(indices)
            .into_iter()
            .map(|row| row[0])
            .collect();
        let auth_structure = self.merkle_tree.authentication_structure(indices)?;
        let fri_response = FriResponse {
            auth_structure,
            revealed_leaves,
        };
        proof_stream.enqueue(ProofItem::FriResponse(fri_response));
        Ok(())
    }
}

/// Mirrors `Fri::prove`: creates a FRI proof and returns the indices of the
/// revealed elements of the first round.
pub fn fri_prove(
    fri: &Fri,
    codeword: Codewords,
    proof_stream: &mut ProofStream,
) -> Result<Vec<usize>, ProvingError> {
    // commit
    let mut rounds = vec![FriRound::new(fri.domain, codeword)];
    proof_stream.enqueue(ProofItem::MerkleRoot(rounds[0].merkle_tree.root()));
    for _ in 0..fri.num_rounds() {
        let previous_round = rounds.last().unwrap();
        let folding_challenge = proof_stream.sample_scalars(1)[0];
        let codeword = previous_round.split_and_fold(folding_challenge);
        let domain = previous_round.domain.pow(2).unwrap();
        let round = FriRound::new(domain, codeword);
        proof_stream.enqueue(ProofItem::MerkleRoot(round.merkle_tree.root()));
        rounds.push(round);
    }
    let last_codeword = rounds.last().unwrap().codeword.download();
    let last_polynomial = ArithmeticDomain::of_length(last_codeword.len())
        .unwrap()
        .interpolate(&last_codeword);
    proof_stream.enqueue(ProofItem::FriCodeword(last_codeword));
    proof_stream.enqueue(ProofItem::FriPolynomial(last_polynomial));

    // query
    let a_indices = proof_stream.sample_indices(fri.domain.len(), fri.num_collinearity_checks);
    rounds[0].reveal(&a_indices, proof_stream)?;
    for round in &rounds[..rounds.len() - 1] {
        let domain_length = round.domain.len();
        let b_indices = a_indices
            .iter()
            .map(|&a_index| (a_index + domain_length / 2) % domain_length)
            .collect::<Vec<_>>();
        round.reveal(&b_indices, proof_stream)?;
    }

    // The verifier samples the indeterminate for its low-degree test here.
    proof_stream.sample_scalars(1);

    Ok(a_indices)
}
