//! Data that lives on the GPU.

use std::marker::PhantomData;
use std::sync::Mutex;
use std::sync::Once;

use ndarray::Array1;
use ndarray::Array2;
use rayon::prelude::*;
use triton_vm::arithmetic_domain::ArithmeticDomain;
use triton_vm::challenges::Challenges;
use triton_vm::prelude::*;
use triton_vm::table::master_table::BfeSlice;
use triton_vm::table::master_table::MasterTable;
use triton_vm::table::master_table::evaluate_randomized_interpolant_on_short_domain;
use triton_vm::twenty_first::math::traits::ModPowU64;
use triton_vm::twenty_first::math::traits::PrimitiveRootOfUnity;
use triton_vm::twenty_first::math::x_field_element;
use triton_vm::twenty_first::prelude::Polynomial;
use triton_vm::twenty_first::tip5::LOOKUP_TABLE;
use triton_vm::twenty_first::tip5::MDS_MATRIX_FIRST_COLUMN;
use triton_vm::twenty_first::tip5::ROUND_CONSTANTS;
use triton_vm::twenty_first::util_types::merkle_tree::MerkleTree;
use triton_vm::twenty_first::util_types::merkle_tree::MerkleTreeError;

use crate::ffi;
use crate::profiler;

/// One big allocation of GPU memory that buffers are carved out of:
/// allocating and freeing GPU memory directly is slow.
struct Arena {
    base: usize,

    /// The free parts as (offset, length) in elements, ordered by offset;
    /// neighboring parts are merged.
    free: Vec<(usize, usize)>,
}

static ARENA: Mutex<Option<Arena>> = Mutex::new(None);

impl Arena {
    /// Buffers start at multiples of this many elements.
    const ALIGNMENT: usize = 64;

    fn round_up(len: usize) -> usize {
        len.max(1).next_multiple_of(Self::ALIGNMENT)
    }

    /// Buffers of fewer elements than this are small.
    const SMALL_LEN: usize = 1 << 24;

    /// The smallest free part that is long enough or, for a small buffer,
    /// the first one: small buffers that stay while large ones come and go
    /// must not end up in the middle of what is free for large ones.
    fn allocate(&mut self, len: usize) -> Option<usize> {
        let mut long_enough_parts = self
            .free
            .iter()
            .enumerate()
            .filter(|&(_, &(_, part_len))| part_len >= len);
        let (position, &(offset, part_len)) = if len < Self::SMALL_LEN {
            long_enough_parts.next()?
        } else {
            long_enough_parts.min_by_key(|&(_, &(_, part_len))| part_len)?
        };
        if part_len == len {
            self.free.remove(position);
        } else {
            self.free[position] = (offset + len, part_len - len);
        }
        Some(self.base + 8 * offset)
    }

    /// The end of the last free part that is long enough: for buffers that
    /// are freed while buffers that were allocated after them stay, which
    /// would leave a hole among those.
    fn allocate_at_end(&mut self, len: usize) -> Option<usize> {
        let position = self
            .free
            .iter()
            .rposition(|&(_, part_len)| part_len >= len)?;
        let (offset, part_len) = self.free[position];
        if part_len == len {
            self.free.remove(position);
        } else {
            self.free[position] = (offset, part_len - len);
        }
        Some(self.base + 8 * (offset + part_len - len))
    }

    fn free(&mut self, ptr: usize, len: usize) {
        let offset = (ptr - self.base) / 8;
        let position = self
            .free
            .partition_point(|&(part_offset, _)| part_offset < offset);
        self.free.insert(position, (offset, len));
        if position + 1 < self.free.len() && offset + len == self.free[position + 1].0 {
            self.free[position].1 += self.free[position + 1].1;
            self.free.remove(position + 1);
        }
        if position > 0 && self.free[position - 1].0 + self.free[position - 1].1 == offset {
            self.free[position - 1].1 += self.free[position].1;
            self.free.remove(position);
        }
    }

    fn free_len(&self) -> usize {
        self.free.iter().map(|&(_, len)| len).sum()
    }
}

/// Allocates the arena that buffers are carved out of, on another thread:
/// initializing the GPU and allocating its memory takes a while, which need
/// not be spent waiting. The arena holds the given number of elements, or
/// less if not as much GPU memory is free.
pub fn prewarm(len: usize) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let start = std::time::Instant::now();
        init();
        if std::env::var("TVM_CUDA_VERBOSE").is_ok() {
            eprintln!("GPU initialized after {:?}", start.elapsed());
        }
        let mut arena = ARENA.lock().unwrap();
        if let Some(existing) = arena.as_ref() {
            // An arena that is long enough, or still in use, stays.
            let existing_len = match existing.free.as_slice() {
                &[(0, len)] => len,
                _ => return,
            };
            // Neither is it replaced by one that could not be longer anyway.
            // SAFETY: no preconditions.
            let free_bytes = unsafe { ffi::gpu_free_bytes() as usize } + 8 * existing_len;
            let free_bytes = free_bytes.min(memory_limit().unwrap_or(usize::MAX));
            let max_len = free_bytes.saturating_sub(ARENA_MARGIN) / 8;
            const SLACK: usize = 1 << 24;
            if existing_len >= len || existing_len + SLACK >= max_len {
                return;
            }
            // SAFETY: allocated by `gpu_alloc`, freed once; nothing uses it.
            unsafe { ffi::gpu_free(existing.base as *mut u64) };
            *arena = None;
        }
        // SAFETY: no preconditions.
        let actually_free = unsafe { ffi::gpu_free_bytes() as usize };
        let actually_free = actually_free.min(memory_limit().unwrap_or(usize::MAX));
        let len = Arena::round_up(len.min(actually_free.saturating_sub(ARENA_MARGIN) / 8));
        if len <= Arena::ALIGNMENT {
            return;
        }
        // SAFETY: plain allocation; aborts on failure.
        let base = unsafe { ffi::gpu_alloc(8 * len as u64) } as usize;
        if std::env::var("TVM_CUDA_VERBOSE").is_ok() {
            eprintln!("GPU memory reserved after {:?}", start.elapsed());
        }
        *arena = Some(Arena {
            base,
            free: vec![(0, len)],
        });
    })
}

/// Frees the arena. All buffers must have been dropped.
pub fn release_arena() {
    if let Some(arena) = ARENA.lock().unwrap().take() {
        // SAFETY: allocated by `gpu_alloc`, freed once.
        unsafe { ffi::gpu_free(arena.base as *mut u64) };
    }
}

/// The number of bytes of GPU memory that are free.
///
/// The margin that the arena leaves counts as free whether or not it still
/// is: the GPU's runtime takes some of it on first use and keeps that, which
/// must not make a later proof plan differently than the first.
pub fn free_bytes() -> usize {
    init();
    let arena_bytes = ARENA
        .lock()
        .unwrap()
        .as_ref()
        .map(|arena| 8 * arena.free_len());
    // SAFETY: no preconditions.
    let other_bytes = unsafe { ffi::gpu_free_bytes() as usize };
    let other_bytes = match (arena_bytes, memory_limit()) {
        (Some(_), Some(_)) => ARENA_MARGIN,
        (Some(_), None) => other_bytes.max(ARENA_MARGIN),
        (None, Some(_)) => other_bytes.min(ARENA_MARGIN),
        (None, None) => other_bytes,
    };
    other_bytes + arena_bytes.unwrap_or(0)
}

/// What is left to kernels' stacks, and to whoever else uses the GPU, when
/// the arena is allocated.
const ARENA_MARGIN: usize = 3 << 29;

/// With `TVM_CUDA_MEMORY_LIMIT_GIB` set, no more than that much GPU memory
/// is considered free, which mimics a smaller GPU. Buffers that do not fit
/// the arena are still allocated, though: `TVM_CUDA_VERBOSE` reports them.
fn memory_limit() -> Option<usize> {
    let limit = std::env::var("TVM_CUDA_MEMORY_LIMIT_GIB").ok()?;
    let limit: f64 = limit.parse().ok()?;
    Some((limit * (1u64 << 30) as f64) as usize)
}

/// Starts the GPU in the background, which takes a moment the first time a
/// process uses it. Whoever needs the GPU waits for that by itself: calling
/// this is never necessary, but it lets the start overlap with other work,
/// like executing the program that is to be proven.
pub fn warm_up() {
    std::thread::spawn(init);
}

fn init() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let round_constants = ROUND_CONSTANTS.map(|c| c.raw_u64());
        let mds = MDS_MATRIX_FIRST_COLUMN.map(|x| x as u32);
        // SAFETY: the pointers are valid for the lengths the kernel reads.
        unsafe {
            ffi::gpu_init(
                LOOKUP_TABLE.as_ptr(),
                round_constants.as_ptr(),
                mds.as_ptr(),
            )
        };
        // The root of unity that the transforms' twiddle factors are powers
        // of, for those orders that the kernels need by themselves.
        let root = BFieldElement::primitive_root_of_unity(1 << 12).unwrap();
        // SAFETY: no preconditions.
        unsafe { ffi::gpu_set_roots(root.raw_u64(), root.inverse().raw_u64()) };
    });
}

/// A buffer of field elements in GPU memory.
#[derive(Debug)]
pub struct Buf {
    ptr: *mut u64,
    len: usize,

    /// The length of the allocation.
    capacity: usize,

    /// Whether the buffer is part of the arena.
    is_in_arena: bool,

    /// No two buffers have the same number, ever: a buffer that takes the
    /// place of another one in memory is not mistaken for it.
    id: u64,
}

fn next_buffer_id() -> u64 {
    static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

impl Buf {
    pub fn new(len: usize) -> Self {
        Self::new_in_arena(len, false)
    }

    /// Like [`Self::new`], if the arena that buffers are carved out of has
    /// room for the buffer.
    pub fn try_new(len: usize) -> Option<Self> {
        init();
        let capacity = Arena::round_up(len);
        let ptr = ARENA.lock().unwrap().as_mut()?.allocate(capacity)?;
        Some(Self {
            ptr: ptr as *mut u64,
            len,
            capacity,
            is_in_arena: true,
            id: next_buffer_id(),
        })
    }

    /// Shrinks the buffer to the last `len` elements of its allocation, up
    /// to rounding, and frees what comes before them. Returns by how many
    /// elements the buffer's start has moved: whatever is to stay must be
    /// that far into the buffer beforehand. A buffer that is not part of
    /// the arena cannot shrink, and stays as it is.
    pub fn keep_end(&mut self, len: usize) -> usize {
        let capacity = Arena::round_up(len);
        if !self.is_in_arena || capacity >= self.capacity {
            return 0;
        }
        let num_freed = self.capacity - capacity;
        let mut arena = ARENA.lock().unwrap();
        let arena = arena.as_mut().expect("the arena outlives its buffers");
        arena.free(self.ptr as usize, num_freed);
        // SAFETY: still within the allocation.
        self.ptr = unsafe { self.ptr.add(num_freed) };
        self.capacity = capacity;
        self.len = len;
        num_freed
    }

    /// How far [`Self::keep_end`] would move the buffer's start.
    pub fn keep_end_offset(&self, len: usize) -> usize {
        let capacity = Arena::round_up(len);
        if !self.is_in_arena || capacity >= self.capacity {
            return 0;
        }
        self.capacity - capacity
    }

    /// Like [`Self::new`], at the end of the free memory: for a buffer that
    /// will be freed while buffers that are allocated after it stay, or that
    /// stays while buffers that are allocated before it are freed. Either
    /// would leave a hole, or be one, among the other buffers.
    pub fn new_at_end(len: usize) -> Self {
        Self::new_in_arena(len, true)
    }

    fn new_in_arena(len: usize, is_at_end: bool) -> Self {
        init();
        let capacity = Arena::round_up(len);
        if let Some(arena) = ARENA.lock().unwrap().as_mut()
            && let Some(ptr) = if is_at_end {
                arena.allocate_at_end(capacity)
            } else {
                arena.allocate(capacity)
            }
        {
            if capacity >= 1 << 25 && std::env::var("TVM_CUDA_TRACE_ARENA").is_ok() {
                eprintln!(
                    "arena: {:.2} GiB allocated at {:.2} GiB",
                    capacity as f64 / (1 << 27) as f64,
                    (ptr - arena.base) as f64 / (1u64 << 30) as f64,
                );
            }
            return Self {
                ptr: ptr as *mut u64,
                len,
                capacity,
                is_in_arena: true,
                id: next_buffer_id(),
            };
        }
        if std::env::var("TVM_CUDA_VERBOSE").is_ok()
            && let Some(arena) = ARENA.lock().unwrap().as_ref()
        {
            eprintln!(
                "no room in the arena for {:.2} GiB; {:.2} GiB of it are free, in {} parts",
                capacity as f64 / (1 << 27) as f64,
                arena.free_len() as f64 / (1 << 27) as f64,
                arena.free.len(),
            );
            for &(offset, len) in &arena.free {
                eprintln!(
                    "  free: {:.2} GiB at {:.2} GiB",
                    len as f64 / (1 << 27) as f64,
                    offset as f64 / (1 << 27) as f64,
                );
            }
        }
        // SAFETY: plain allocation; aborts on failure.
        let ptr = unsafe { ffi::gpu_alloc(8 * capacity as u64) };
        Self {
            ptr,
            len,
            capacity,
            is_in_arena: false,
            id: next_buffer_id(),
        }
    }

    pub fn from_slice(elements: &[BFieldElement]) -> Self {
        let buf = Self::new(elements.len());
        buf.upload(elements);
        buf
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn upload(&self, elements: &[BFieldElement]) {
        assert!(elements.len() <= self.len);
        // SAFETY: `BFieldElement` is `repr(transparent)` over `u64`, and the
        // buffer is long enough.
        unsafe {
            ffi::gpu_upload(
                self.ptr,
                elements.as_ptr().cast(),
                8 * elements.len() as u64,
            )
        };
    }

    pub fn from_raw(values: &[u64]) -> Self {
        let buf = Self::new(values.len());
        // SAFETY: the buffer is as long as the slice.
        unsafe { ffi::gpu_upload(buf.ptr, values.as_ptr(), 8 * values.len() as u64) };
        buf
    }

    /// The powers `base^0, …, base^(len-1)`.
    pub fn powers(base: BFieldElement, len: usize) -> Self {
        let buf = Self::new(len);
        // SAFETY: the buffer holds `len` elements.
        unsafe { ffi::gpu_powers(buf.ptr, len as u64, base.raw_u64(), bfe!(1).raw_u64()) };
        buf
    }

    /// Uploads the elements to the given offset in the buffer.
    pub fn upload_at(&self, offset: usize, elements: &[BFieldElement]) {
        assert!(offset + elements.len() <= self.len);
        // SAFETY: as in `upload`.
        unsafe {
            ffi::gpu_upload(
                self.ptr.add(offset),
                elements.as_ptr().cast(),
                8 * elements.len() as u64,
            )
        };
    }

    /// Like [`Self::upload_at`], for a thread other than the one that keeps
    /// the GPU busy in the meantime: its kernels are not held up.
    pub fn upload_concurrently_at(&self, offset: usize, elements: &[BFieldElement]) {
        assert!(offset + elements.len() <= self.len);
        // SAFETY: as in `upload`.
        unsafe {
            ffi::gpu_upload_concurrently(
                self.ptr.add(offset),
                elements.as_ptr().cast(),
                8 * elements.len() as u64,
            )
        };
    }

    pub fn download(&self, elements: &mut [BFieldElement]) {
        assert!(elements.len() <= self.len);
        // SAFETY: as in `upload`.
        unsafe {
            ffi::gpu_download(
                elements.as_mut_ptr().cast(),
                self.ptr,
                8 * elements.len() as u64,
            )
        };
    }

    pub fn as_ptr(&self) -> *mut u64 {
        self.ptr
    }
}

// SAFETY: a buffer is a piece of GPU memory, which any thread can pass to the
// GPU's functions.
unsafe impl Send for Buf {}
// SAFETY: see above; synchronizing writes is the callers' business, like for
// any other memory behind a raw pointer.
unsafe impl Sync for Buf {}

impl Drop for Buf {
    fn drop(&mut self) {
        if self.is_in_arena {
            let mut arena = ARENA.lock().unwrap();
            let arena = arena.as_mut().expect("the arena outlives its buffers");
            if self.capacity >= 1 << 25 && std::env::var("TVM_CUDA_TRACE_ARENA").is_ok() {
                eprintln!(
                    "arena: {:.2} GiB freed at {:.2} GiB",
                    self.capacity as f64 / (1 << 27) as f64,
                    (self.ptr as usize - arena.base) as f64 / (1u64 << 30) as f64,
                );
            }
            arena.free(self.ptr as usize, self.capacity);
        } else {
            // SAFETY: allocated by `gpu_alloc`, freed once.
            unsafe { ffi::gpu_free(self.ptr) };
        }
    }
}

/// The largest number of NTT layers per pass over the data, for the NTT that
/// keeps a pass's elements in registers; 0 selects the shared-memory NTT.
pub(crate) fn ntt_radix() -> i32 {
    static RADIX: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *RADIX.get_or_init(|| {
        std::env::var("TVM_NTT_RADIX")
            .ok()
            .and_then(|radix| radix.parse().ok())
            .unwrap_or(0)
            .clamp(0, 8)
    })
}

/// What moves a transform's evaluations to a coset: either twiddle factors
/// that are scaled accordingly (for the shared-memory NTT), or what scales the
/// coefficients by the powers of the coset's offset on their way in.
#[derive(Debug)]
pub(crate) struct CosetScaling {
    scaled_twiddles: Option<Buf>,
    lo: Buf,
    hi: Buf,
}

impl CosetScaling {
    /// `twiddles` are the powers of the generator of the domain of length
    /// 2^log_n, for the first half of the domain.
    pub fn new(offset: BFieldElement, log_n: usize, twiddles: &Buf) -> Self {
        if ntt_radix() == 0 {
            let scaled_twiddles = Buf::new(1 << log_n);
            // SAFETY: the buffers have the lengths the kernel assumes.
            unsafe {
                ffi::gpu_scaled_twiddles(
                    scaled_twiddles.as_ptr(),
                    log_n as i32,
                    twiddles.as_ptr(),
                    offset.raw_u64(),
                );
            }
            return Self {
                scaled_twiddles: Some(scaled_twiddles),
                lo: Buf::new(1),
                hi: Buf::new(1),
            };
        }

        // SAFETY: no preconditions.
        let first_radix = unsafe { ffi::gpu_ntt_first_radix(log_n as i32, ntt_radix()) } as usize;
        let lo = Buf::new(1 << (log_n - first_radix));
        let hi = Buf::new(1 << first_radix);
        // SAFETY: the buffers have the lengths the kernels assume.
        unsafe {
            ffi::gpu_coset_scaling(
                lo.as_ptr(),
                hi.as_ptr(),
                log_n as i32,
                ntt_radix(),
                offset.raw_u64(),
            );
        }
        Self {
            scaled_twiddles: None,
            lo,
            hi,
        }
    }

    /// The twiddle factors to pass to the NTT: scaled ones, if those exist.
    pub fn twiddles(&self, twiddles: &Buf) -> *const u64 {
        self.scaled_twiddles.as_ref().unwrap_or(twiddles).as_ptr()
    }

    pub fn lo(&self) -> *const u64 {
        self.lo.as_ptr()
    }

    pub fn hi(&self) -> *const u64 {
        self.hi.as_ptr()
    }
}

/// Extension field elements, one per base column, to one per column of `width`
/// base columns: the base columns of a column of extension field elements are
/// its coefficients.
pub(crate) fn combine_base_columns(
    per_base_column: &[XFieldElement],
    width: usize,
) -> Vec<XFieldElement> {
    let x = XFieldElement::new([bfe!(0), bfe!(1), bfe!(0)]);
    per_base_column
        .chunks(width)
        .map(|chunk| chunk.iter().rev().fold(xfe!(0), |acc, &c| acc * x + c))
        .collect()
}

/// The weights of the base columns that make up columns of extension field
/// elements with the given weights: the weight times the powers of `x`.
pub(crate) fn base_column_weights(weights: &[XFieldElement], width: usize) -> Vec<XFieldElement> {
    let x = XFieldElement::new([bfe!(0), bfe!(1), bfe!(0)]);
    weights
        .iter()
        .flat_map(|&weight| {
            let mut weight = weight;
            (0..width).map(move |_| {
                let current = weight;
                weight *= x;
                current
            })
        })
        .collect()
}

/// The powers of the given elements with exponents below 2^log_n, three
/// words per power, in the order of coefficients: bit-reversed.
pub(crate) fn powers_in_coefficient_order(log_n: usize, indeterminates: &[XFieldElement]) -> Buf {
    let n = 1 << log_n;
    let powers = Buf::new(3 * indeterminates.len() * n);
    for (point, indeterminate) in indeterminates.iter().enumerate() {
        let indeterminate = indeterminate.coefficients.map(|c| c.raw_u64());
        // SAFETY: the buffer holds `n` extension field elements per point.
        unsafe {
            ffi::gpu_xpowers_bitrev(
                powers.as_ptr().add(3 * point * n),
                log_n as i32,
                indeterminate.as_ptr(),
            );
        }
    }
    powers
}

/// The values in the given points of polynomials over the base field, given
/// as columns of 2^log_n coefficients each, in bit-reversed order. The result
/// is indexed by point, then by column.
pub(crate) fn evaluate_base_columns(
    coefficients: *const u64,
    num_base_columns: usize,
    log_n: usize,
    indeterminates: &[XFieldElement],
) -> Vec<Vec<XFieldElement>> {
    let powers = powers_in_coefficient_order(log_n, indeterminates);
    evaluate_base_columns_with_powers(
        coefficients,
        num_base_columns,
        log_n,
        indeterminates.len(),
        &powers,
    )
}

/// Like [`evaluate_base_columns`], given the points' powers; see
/// [`powers_in_coefficient_order`].
pub(crate) fn evaluate_base_columns_with_powers(
    coefficients: *const u64,
    num_base_columns: usize,
    log_n: usize,
    num_points: usize,
    powers: &Buf,
) -> Vec<Vec<XFieldElement>> {
    // A block's part of the vectors must fit into shared memory.
    const BLOCK_LEN: usize = 1 << 8;

    let n = 1 << log_n;
    assert!(num_points <= 4);
    assert_eq!(3 * num_points * n, powers.len());
    let block_len = BLOCK_LEN.min(n);
    let num_blocks = n / block_len;

    let scratch = Buf::new(3 * num_base_columns * num_blocks * num_points);
    let sums = Buf::new(3 * num_base_columns * num_points);
    // SAFETY: the caller vouches for the coefficients; the other buffers
    // have the lengths the kernel assumes.
    unsafe {
        ffi::gpu_inner_products(
            coefficients,
            num_base_columns as u64,
            n as u64,
            block_len as u64,
            powers.as_ptr(),
            num_points as i32,
            1,
            scratch.as_ptr(),
            sums.as_ptr(),
        );
    }
    let mut host_sums = vec![xfe!(0); num_base_columns * num_points];
    sums.download(flat_mut(&mut host_sums));

    (0..num_points)
        .map(|point| {
            (0..num_base_columns)
                .map(|c| host_sums[c * num_points + point])
                .collect()
        })
        .collect()
}

/// A slice of field elements as the base field elements it consists of.
pub(crate) fn flat_mut<FF>(elements: &mut [FF]) -> &mut [BFieldElement] {
    let width = size_of::<FF>() / size_of::<BFieldElement>();
    assert_eq!(size_of::<FF>(), width * size_of::<BFieldElement>());
    // SAFETY: only used for `BFieldElement`, `XFieldElement`, and `Digest`,
    // which are arrays of `BFieldElement`s.
    unsafe { std::slice::from_raw_parts_mut(elements.as_mut_ptr().cast(), width * elements.len()) }
}

/// The powers `base^0, …, base^(len-1)`.
pub(crate) fn powers(base: BFieldElement, len: usize) -> Vec<BFieldElement> {
    const CHUNK: usize = 1 << 14;
    let mut powers = vec![bfe!(0); len];
    powers
        .par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(i, chunk)| {
            let mut power = base.mod_pow_u64((i * CHUNK) as u64);
            for p in chunk {
                *p = power;
                power *= base;
            }
        });
    powers
}

/// What all tables of one proof share: the twiddle factors for the trace
/// domain and a table-sized scratch buffer.
#[derive(Debug)]
pub struct Context {
    pub log_n: usize,
    twiddles: Buf,
    /// The powers of the inverse generator, arranged by layer of the inverse
    /// transform; see `k_scaled_twiddles`.
    inverse_twiddles_by_layer: Buf,

    /// The powers of the points that polynomials were evaluated in last; see
    /// [`Self::powers_of`].
    powers: std::cell::RefCell<Option<(Vec<XFieldElement>, std::rc::Rc<Buf>)>>,
}

impl Context {
    pub fn new(trace_domain: ArithmeticDomain) -> Self {
        let n = trace_domain.len();
        assert_eq!(bfe!(1), trace_domain.offset());
        let omega = BFieldElement::primitive_root_of_unity(n as u64).unwrap();
        assert_eq!(omega, trace_domain.generator());
        Self {
            log_n: n.ilog2() as usize,
            powers: std::cell::RefCell::new(None),
            twiddles: Buf::powers(omega, n / 2),
            inverse_twiddles_by_layer: {
                let inverse_twiddles = Buf::powers(omega.inverse(), n / 2);
                let by_layer = Buf::new(n);
                // SAFETY: the buffers have the lengths the kernel assumes.
                unsafe {
                    ffi::gpu_scaled_twiddles(
                        by_layer.as_ptr(),
                        n.ilog2() as i32,
                        inverse_twiddles.as_ptr(),
                        bfe!(1).raw_u64(),
                    );
                }
                by_layer
            },
        }
    }

    pub fn n(&self) -> usize {
        1 << self.log_n
    }

    /// The powers of the given points, see [`powers_in_coefficient_order`].
    /// Both tables are evaluated in the same points, one after the other:
    /// the powers of the previous call's points are kept.
    fn powers_of(&self, indeterminates: &[XFieldElement]) -> std::rc::Rc<Buf> {
        let mut cache = self.powers.borrow_mut();
        if let Some((points, powers)) = cache.as_ref()
            && points == indeterminates
        {
            return powers.clone();
        }
        let powers = std::rc::Rc::new(powers_in_coefficient_order(self.log_n, indeterminates));
        *cache = Some((indeterminates.to_vec(), powers.clone()));
        powers
    }

    /// The trace domain's generator to the `i`, for the first half of the
    /// domain.
    pub fn twiddles_ptr(&self) -> *const u64 {
        self.twiddles.as_ptr()
    }
}

/// The columns of a table that are derived from other columns, row by row.
#[derive(Debug)]
pub struct DerivedColumns<'a> {
    /// The columns that are not derived.
    pub uploaded_columns: Vec<std::ops::Range<usize>>,

    /// What computes the derived columns: per section, a tape, its
    /// constants, and whether it looks at pairs of rows.
    pub tapes: &'static [(&'static [u64], &'static [u64], bool)],

    /// The trace of the main table's columns that the tapes read, if the table
    /// at hand is the auxiliary table. See [`Self::trace_columns_to_keep`].
    pub main_trace: Option<&'a Buf>,

    pub challenges: Option<&'a Challenges>,

    /// The columns of the trace to keep a copy of, as a table of their own.
    pub trace_columns_to_keep: &'static [usize],

    /// The index of the first column that the CPU's table has: it need not
    /// have the derived columns before the first uploaded one.
    pub host_first_column: usize,

    /// Whether the auxiliary table's columns of the original tables are
    /// derived from the main trace, too.
    pub extend_main_trace: bool,

    /// The table's buffer with the non-derived columns in place already, if
    /// those have been uploaded before.
    pub preloaded: Option<Buf>,
}

/// The trace-randomized interpolants of a master table's columns, as
/// columns of base field elements: a column of extension field elements is
/// three of them.
#[derive(Debug)]
pub struct DeviceTable<T: MasterTable>
where
    rand::distr::StandardUniform: rand::distr::Distribution<T::Field>,
    XFieldElement: std::ops::Add<T::Field, Output = XFieldElement>
        + std::ops::Add<XFieldElement, Output = XFieldElement>,
{
    pub num_base_columns: usize,

    /// Coefficients of the trace interpolants, in bit-reversed order.
    coefficients: Buf,

    /// Runs of columns whose trace randomizers have the same number of
    /// coefficients: first column, number of columns, number of coefficients,
    /// and the coefficients, column-major.
    randomizers: Vec<(usize, usize, usize, Buf)>,

    /// The values of all columns on some cosets of the trace domain, by the
    /// coset's offset. Kept if there is memory to spare.
    cached_cosets: Vec<(BFieldElement, Buf)>,

    /// The columns whose trace randomizers are as long as the trace, and
    /// those randomizers' coefficients in bit-reversed order, as base field
    /// columns.
    long_randomizers: Option<(std::ops::Range<usize>, Buf)>,

    /// Some columns of the trace, if they were asked to be kept.
    original_trace: Option<Buf>,

    /// The offset of the coset on which the values of all columns were
    /// evaluated last, and the number of the buffer that holds them: they
    /// need not be evaluated again as long as that buffer is around.
    last_coset: Mutex<Option<(BFieldElement, u64)>>,

    /// The trace randomizers of all columns.
    host_randomizers: Vec<Polynomial<'static, T::Field>>,

    trace_domain: ArithmeticDomain,

    _table: PhantomData<T>,
}

impl<T: MasterTable> DeviceTable<T>
where
    rand::distr::StandardUniform: rand::distr::Distribution<T::Field>,
    XFieldElement: std::ops::Add<T::Field, Output = XFieldElement>
        + std::ops::Add<XFieldElement, Output = XFieldElement>,
{
    /// Uploads the table's trace and interpolates it. The scratch buffer
    /// holds as many elements as the table and is allocated if needed.
    ///
    /// Derived columns, if any are declared, are computed here instead of
    /// being uploaded: the table's copy on the CPU need not have them.
    pub fn new(
        table: &T,
        context: &Context,
        scratch: &mut Option<Buf>,
        derived: Option<DerivedColumns>,
    ) -> Self
    where
        T: Sync,
        T::Field: Send,
    {
        // The CPU generates the trace randomizers while the GPU works on the
        // trace.
        std::thread::scope(|scope| {
            let randomizers = scope.spawn(|| Self::host_randomizers(table));
            let randomizers = move || randomizers.join().expect("no panic");
            Self::new_with_randomizers(table, context, scratch, derived, randomizers)
        })
    }

    /// The trace randomizers of all columns, and runs of neighboring columns
    /// with equally long randomizers: the first column's index, the number of
    /// columns, the randomizers' length, and the coefficients of the columns
    /// of base field elements, one column after the other.
    #[allow(clippy::type_complexity)]
    fn host_randomizers(
        table: &T,
    ) -> (
        Vec<Polynomial<'static, T::Field>>,
        Vec<(usize, usize, usize, Vec<BFieldElement>)>,
    ) {
        let width = size_of::<T::Field>() / size_of::<BFieldElement>();
        let all_randomizers = (0..T::NUM_COLUMNS)
            .into_par_iter()
            .map(|i| table.trace_randomizer_for_column(i).into_owned())
            .collect::<Vec<_>>();
        let mut runs = vec![];
        let mut first = 0;
        while first < T::NUM_COLUMNS {
            let len = all_randomizers[first].coefficients().len();
            let num_columns = all_randomizers[first..]
                .iter()
                .take_while(|r| r.coefficients().len() == len)
                .count();
            let mut run = vec![bfe!(0); num_columns * width * len];
            for (c, randomizer) in all_randomizers[first..first + num_columns]
                .iter()
                .enumerate()
            {
                let flat = T::Field::bfe_slice(randomizer.coefficients());
                for (i, &coefficient) in flat.iter().enumerate() {
                    run[(c * width + i % width) * len + i / width] = coefficient;
                }
            }
            runs.push((first, num_columns, len, run));
            first += num_columns;
        }
        (all_randomizers, runs)
    }

    #[allow(clippy::type_complexity)]
    fn new_with_randomizers(
        table: &T,
        context: &Context,
        scratch: &mut Option<Buf>,
        derived: Option<DerivedColumns>,
        host_randomizers: impl FnOnce() -> (
            Vec<Polynomial<'static, T::Field>>,
            Vec<(usize, usize, usize, Vec<BFieldElement>)>,
        ),
    ) -> Self {
        assert!(!table.trace_is_interpolated());
        let n = context.n();
        let width = size_of::<T::Field>() / size_of::<BFieldElement>();
        let num_base_columns = T::NUM_COLUMNS * width;

        profiler!(start "upload");
        let trace = table.trace_table();
        // Without its derived columns, the CPU's table may be narrower.
        assert_eq!(n, trace.nrows());
        assert!(trace.ncols() == T::NUM_COLUMNS || derived.is_some());
        let num_host_columns = trace.ncols();
        let trace = trace
            .as_slice_memory_order()
            .expect("trace table must be contiguous");
        let trace = T::Field::bfe_slice(trace);
        let mut derived = derived;
        let preloaded = derived
            .as_mut()
            .and_then(|derived| derived.preloaded.take());
        let uploaded_columns = match (&derived, &preloaded) {
            (_, Some(_)) => vec![],
            (Some(derived), None) => derived.uploaded_columns.clone(),
            #[allow(clippy::single_range_in_vec_init)]
            (None, None) => vec![0..T::NUM_COLUMNS],
        };
        let coefficients = preloaded.unwrap_or_else(|| Buf::new(num_base_columns * n));
        assert_eq!(num_base_columns * n, coefficients.len());
        let host_first_column = derived
            .as_ref()
            .map_or(0, |derived| derived.host_first_column);
        for columns in uploaded_columns {
            assert!(host_first_column <= columns.start);
            assert!(columns.end - host_first_column <= num_host_columns);
            let base_columns = columns.start * width..columns.end * width;
            let host_base_columns = (columns.start - host_first_column) * width
                ..(columns.end - host_first_column) * width;
            let elements = &trace[host_base_columns.start * n..host_base_columns.end * n];
            if width == 1 {
                coefficients.upload_at(base_columns.start * n, elements);
            } else {
                assert_eq!(3, width);
                // Few columns need no table-sized scratch buffer.
                let small_scratch;
                let scratch = if 2 * elements.len() <= num_base_columns * n && scratch.is_none() {
                    small_scratch = Buf::new(elements.len());
                    &small_scratch
                } else {
                    &*scratch.get_or_insert_with(|| Buf::new(num_base_columns * n))
                };
                scratch.upload(elements);
                // SAFETY: both buffers hold the columns' elements.
                unsafe {
                    ffi::gpu_deinterleave3(
                        scratch.as_ptr(),
                        coefficients.as_ptr().add(base_columns.start * n),
                        columns.len() as u64,
                        n as u64,
                    );
                }
            }
        }
        profiler!(stop "upload");

        let mut original_trace = None;
        if let Some(derived) = derived {
            profiler!(start "derived columns");
            let challenges = derived.challenges.map(|challenges| {
                Buf::from_slice(x_field_element::as_flat_slice(&challenges.challenges))
            });
            let challenges = challenges
                .as_ref()
                .map_or(std::ptr::null(), |c| c.as_ptr().cast_const());
            if derived.extend_main_trace {
                profiler!(start "extension");
                let main_trace = derived.main_trace.expect("extension needs the main trace");
                let challenges = derived.challenges.expect("extension needs the challenges");
                let challenges =
                    Buf::from_slice(x_field_element::as_flat_slice(&challenges.challenges));
                crate::extension::extend(&coefficients, main_trace, &challenges, n);
                profiler!(stop "extension");
            }
            for &(tape, constants, is_dual_row) in derived.tapes {
                if tape.is_empty() {
                    continue;
                }
                let tape_buf = Buf::from_raw(tape);
                let constants = Buf::from_raw(constants);
                // SAFETY: the buffers have the lengths the kernel assumes.
                unsafe {
                    let (main, aux, aux_out) = match derived.main_trace {
                        None => (
                            coefficients.as_ptr(),
                            std::ptr::null(),
                            std::ptr::null_mut(),
                        ),
                        Some(main_trace) => (
                            main_trace.as_ptr(),
                            coefficients.as_ptr().cast_const(),
                            coefficients.as_ptr(),
                        ),
                    };
                    ffi::gpu_fill_tape(
                        main,
                        aux,
                        aux_out,
                        n as u64,
                        challenges,
                        tape_buf.as_ptr(),
                        tape.len() as u32,
                        constants.as_ptr(),
                        i32::from(is_dual_row),
                    );
                }
            }
            if !derived.trace_columns_to_keep.is_empty() {
                assert_eq!(1, width);
                let copy = Buf::new_at_end(derived.trace_columns_to_keep.len() * n);
                for (position, &column) in derived.trace_columns_to_keep.iter().enumerate() {
                    // SAFETY: both buffers hold the column.
                    unsafe {
                        ffi::gpu_copy(
                            copy.as_ptr().add(position * n),
                            coefficients.as_ptr().add(column * n),
                            8 * n as u64,
                        );
                    }
                }
                original_trace = Some(copy);
            }
            profiler!(stop "derived columns");

            if std::env::var("TVM_DEBUG_CHECK_DERIVED").is_ok() {
                // The CPU's table is expected to have its derived columns.
                let mut device_trace = vec![bfe!(0); num_base_columns * n];
                coefficients.download(&mut device_trace);
                let mut num_mismatches = 0;
                assert_eq!(T::NUM_COLUMNS, num_host_columns);
                assert_eq!(0, host_first_column);
                for column in 0..T::NUM_COLUMNS {
                    let rows = (0..n)
                        .filter(|&row| {
                            (0..width).any(|k| {
                                device_trace[(column * width + k) * n + row]
                                    != trace[(column * n + row) * width + k]
                            })
                        })
                        .collect::<Vec<_>>();
                    if !rows.is_empty() && num_mismatches < 8 {
                        num_mismatches += 1;
                        eprintln!(
                            "column {column} of {}: {} of {n} rows differ, first {:?}, last {:?}",
                            T::NUM_COLUMNS,
                            rows.len(),
                            rows.first(),
                            rows.last(),
                        );
                    }
                }
                eprintln!("derived column check done");
            }
        }

        profiler!(start "interpolate");
        let n_inverse = bfe!(n as u64).inverse();
        // SAFETY: the buffers have the lengths the kernels assume.
        unsafe {
            ffi::gpu_ntt_dif(
                coefficients.as_ptr(),
                num_base_columns as u64,
                context.log_n as i32,
                context.inverse_twiddles_by_layer.as_ptr(),
                n_inverse.raw_u64(),
            );
        }
        profiler!(stop "interpolate");

        profiler!(start "trace randomizers");
        let (all_randomizers, runs) = host_randomizers();
        let mut randomizers = vec![];
        let mut long_randomizers = None;
        for (first, num_columns, len, run) in runs {
            let run = Buf::from_slice(&run);
            if len == n {
                // Randomizers that are as long as the trace also exist in the
                // interpolants' order: what works for interpolants then
                // works for them.
                assert!(
                    long_randomizers.is_none(),
                    "long randomizers must be neighbors"
                );
                let reversed = Buf::new(num_columns * width * n);
                // SAFETY: both buffers hold the run's columns.
                unsafe {
                    ffi::gpu_bitrev(
                        run.as_ptr(),
                        reversed.as_ptr(),
                        (num_columns * width) as u64,
                        context.log_n as i32,
                    );
                }
                long_randomizers = Some((first..first + num_columns, reversed));
            }
            randomizers.push((first * width, num_columns * width, len, run));
        }
        profiler!(stop "trace randomizers");

        Self {
            num_base_columns,
            coefficients,
            randomizers,
            cached_cosets: vec![],
            long_randomizers,
            original_trace,
            last_coset: Mutex::new(None),
            host_randomizers: all_randomizers,
            trace_domain: table.domains().trace,
            _table: PhantomData,
        }
    }

    /// Some columns of the trace, if they were asked to be kept.
    pub fn take_original_trace(&mut self) -> Option<Buf> {
        self.original_trace.take()
    }

    /// The number of elements of the table's values on one coset.
    pub fn coset_len(&self, context: &Context) -> usize {
        self.num_base_columns * context.n()
    }

    pub fn coset_is_cached(&self, offset: BFieldElement) -> bool {
        self.cached_cosets
            .iter()
            .any(|(cached, _)| *cached == offset)
    }

    /// Frees one of the cached cosets, if there is any.
    pub fn drop_cached_coset(&mut self) -> bool {
        self.cached_cosets.pop().is_some()
    }

    /// The values of all columns on the coset of the trace domain with the
    /// given offset, in natural order, column-major: either from the cache or
    /// evaluated into the work buffer, which is allocated if needed.
    pub fn coset(
        &self,
        offset: BFieldElement,
        context: &Context,
        work: &mut Option<Buf>,
    ) -> *const u64 {
        self.coset_of_columns(offset, context, work, &[(0, self.num_base_columns)])
    }

    /// Like [`Self::coset`], with only the given runs of base field columns
    /// guaranteed to hold the columns' values: a run is its first column and
    /// its end.
    pub fn coset_of_columns(
        &self,
        offset: BFieldElement,
        context: &Context,
        work: &mut Option<Buf>,
        runs: &[(usize, usize)],
    ) -> *const u64 {
        if let Some((_, values)) = self
            .cached_cosets
            .iter()
            .find(|(cached, _)| *cached == offset)
        {
            return values.as_ptr();
        }
        let work = work.get_or_insert_with(|| Buf::new(self.coset_len(context)));
        // The buffer may still hold the values from last time.
        if *self.last_coset.lock().unwrap() != Some((offset, work.id)) {
            self.evaluate_columns_on_coset(offset, context, work, runs);
        }
        work.as_ptr()
    }

    /// Like [`Self::coset_of_columns`], with a buffer of its own if the
    /// values are not kept, which the caller holds on to while the values
    /// are in use. The buffer spans no more columns than the runs do.
    pub fn coset_of_some_columns(
        &self,
        offset: BFieldElement,
        context: &Context,
        runs: &[(usize, usize)],
    ) -> (*const u64, Option<Buf>) {
        if let Some((_, values)) = self
            .cached_cosets
            .iter()
            .find(|(cached, _)| *cached == offset)
        {
            return (values.as_ptr(), None);
        }
        let n = context.n();
        let first = runs.iter().map(|&(start, _)| start).min().unwrap_or(0);
        let end = runs.iter().map(|&(_, end)| end).max().unwrap_or(0);
        let buffer = Buf::new((end - first).max(1) * n);
        // Where the first column of the table would be, if it were there.
        let values = buffer.as_ptr().wrapping_sub(first * n);
        // SAFETY: the buffer holds the columns from `first` up to `end`.
        unsafe { self.evaluate_columns_on_coset_at(offset, context, values, runs) };
        (values.cast_const(), Some(buffer))
    }

    /// Whether [`Self::two_cosets`] can have the values on both cosets at
    /// hand at the same time: that takes a second work buffer, which is
    /// allocated if there is room for it, unless the values on one of the
    /// cosets are kept anyway. The work buffer must exist already, as must
    /// everything else that is needed in any case.
    pub fn has_room_for_two_cosets(
        &self,
        offsets: [BFieldElement; 2],
        context: &Context,
        work: &mut Option<Buf>,
        second_work: &mut Option<Buf>,
    ) -> bool {
        if offsets.iter().any(|&offset| self.coset_is_cached(offset)) {
            return true;
        }
        if !self.evaluates_on_two_cosets(context) {
            return false;
        }
        if work.is_none() {
            // first things first
            return false;
        }
        if second_work.is_none() {
            *second_work = Buf::try_new(self.coset_len(context));
        }
        second_work.is_some()
    }

    /// Like [`Self::coset`], for two cosets, which must be possible, see
    /// [`Self::has_room_for_two_cosets`].
    pub fn two_cosets(
        &self,
        offsets: [BFieldElement; 2],
        context: &Context,
        work: &mut Option<Buf>,
        second_work: &mut Option<Buf>,
    ) -> [*const u64; 2] {
        match offsets.map(|offset| self.coset_is_cached(offset)) {
            [false, false] => {
                let work = work.as_ref().expect("work buffer must exist");
                let second_work = second_work.as_ref().expect("work buffer must exist");
                self.evaluate_on_two_cosets(offsets, context, [work, second_work]);
                [work.as_ptr(), second_work.as_ptr()]
            }
            _ => offsets.map(|offset| self.coset(offset, context, work)),
        }
    }

    /// Adds the given multiple of the trace randomizers to the interpolants.
    fn add_randomizers(&self, factor: BFieldElement, context: &Context) {
        for (first, num_columns, len, coefficients) in &self.randomizers {
            assert!(*len <= context.n());
            // SAFETY: the buffers have the lengths the kernel assumes.
            unsafe {
                ffi::gpu_add_randomizers(
                    self.coefficients.as_ptr(),
                    context.log_n as i32,
                    *first as u64,
                    *num_columns as u64,
                    *len as u64,
                    coefficients.as_ptr(),
                    factor.raw_u64(),
                );
            }
        }
    }

    /// The values of all columns in the points of the given domain that have
    /// the given indices, row-major, without evaluating the columns on any
    /// entire coset of the trace domain. The domain is the union of cosets
    /// of the trace domain, which has at least 32 points.
    fn evaluate_in_points(
        &self,
        domain: ArithmeticDomain,
        point_indices: &[u64],
        context: &Context,
    ) -> Vec<BFieldElement> {
        const LOG_BLOCK_LEN: usize = 5;
        const MAX_POINTS: usize = 128;

        let n = context.n();
        let width = Self::WIDTH;
        let num_cosets = domain.len() / n;
        assert!(context.log_n >= LOG_BLOCK_LEN);
        let log_num_blocks = context.log_n - LOG_BLOCK_LEN;
        let num_blocks = 1 << log_num_blocks;
        // every thread of the kernel's blocks of 128 threads has a sum
        let num_partial_sums = |num_columns: usize| {
            let log_n = context.log_n as i32;
            // SAFETY: no preconditions.
            128 * unsafe { ffi::gpu_sparse_eval_groups(log_n, num_columns as u64) } as usize
        };

        // Point `i` of the domain is point `i / num_cosets` of coset
        // `i % num_cosets`. The twiddle factors of the kernel's small
        // transforms, per coset: see `k_sparse_eval`.
        let block_len = 1 << LOG_BLOCK_LEN;
        let block_generator = BFieldElement::primitive_root_of_unity(n as u64)
            .unwrap()
            .mod_pow_u64(num_blocks as u64);
        let twiddles = (0..num_cosets)
            .flat_map(|coset| {
                let offset = domain.offset() * domain.generator().mod_pow_u64(coset as u64);
                let block_offset = offset.mod_pow_u64(num_blocks as u64);
                let mut twiddles = vec![bfe!(0); block_len];
                let mut half = 1;
                while half < block_len {
                    // blocks of `2·half` elements
                    let exponent = (block_len / (2 * half)) as u64;
                    for i in 0..half {
                        let point = block_offset * block_generator.mod_pow_u64(i as u64);
                        twiddles[half - 1 + i] = point.mod_pow_u64(exponent);
                    }
                    half *= 2;
                }
                twiddles
            })
            .collect::<Vec<_>>();
        let twiddles = Buf::from_slice(&twiddles);

        let mut rows = vec![bfe!(0); point_indices.len() * self.num_base_columns];
        let batches = point_indices
            .chunks(MAX_POINTS)
            .zip(rows.chunks_mut(MAX_POINTS * self.num_base_columns));
        for (point_indices, rows) in batches {
            // The kernel wants the points sorted by coset.
            let num_points = point_indices.len();
            let mut order = (0..num_points).collect::<Vec<_>>();
            order.sort_by_key(|&p| point_indices[p] % num_cosets as u64);
            let sorted_indices = order.iter().map(|&p| point_indices[p]).collect::<Vec<_>>();
            let starts = (0..=num_cosets as u64)
                .map(|coset| {
                    sorted_indices.partition_point(|&index| index % (num_cosets as u64) < coset)
                })
                .collect::<Vec<_>>();
            let points = sorted_indices
                .iter()
                .map(|&index| domain.offset() * domain.generator().mod_pow_u64(index))
                .collect::<Vec<_>>();
            let weights = Buf::new(num_points * num_blocks);
            for (p, point) in points.iter().enumerate() {
                // SAFETY: the buffer holds `num_blocks` elements per point.
                unsafe {
                    ffi::gpu_powers_bitrev(
                        weights.as_ptr().add(p * num_blocks),
                        log_num_blocks as i32,
                        0,
                        point.raw_u64(),
                    );
                }
            }
            // two 32-bit numbers per word
            let pack = |numbers: Vec<u64>| {
                let words = numbers
                    .chunks(2)
                    .map(|pair| pair[0] | (pair.get(1).copied().unwrap_or(0) << 32))
                    .collect::<Vec<_>>();
                Buf::from_raw(&words)
            };
            let residue = |index: u64| (index / num_cosets as u64) % (1 << LOG_BLOCK_LEN);
            let residues = pack(sorted_indices.iter().map(|&index| residue(index)).collect());
            let starts = pack(starts.iter().map(|&start| start as u64).collect());

            // column-major: the value of column `c` in point `p` is at
            // `c * num_points + p`
            let evaluate = |coefficients: &Buf, num_columns: usize| {
                let scratch = Buf::new(num_columns * num_partial_sums(num_columns) * num_points);
                let values = Buf::new(num_columns * num_points);
                // SAFETY: the buffers have the lengths the kernel assumes.
                unsafe {
                    ffi::gpu_sparse_eval(
                        coefficients.as_ptr(),
                        num_columns as u64,
                        context.log_n as i32,
                        num_cosets as i32,
                        twiddles.as_ptr(),
                        weights.as_ptr(),
                        residues.as_ptr().cast(),
                        starts.as_ptr().cast(),
                        num_points as i32,
                        scratch.as_ptr(),
                        values.as_ptr(),
                    );
                }
                let mut host_values = vec![bfe!(0); num_columns * num_points];
                values.download(&mut host_values);
                host_values
            };
            let interpolants = evaluate(&self.coefficients, self.num_base_columns);
            // Randomizers that are as long as the trace are evaluated like
            // the interpolants, the short ones on the CPU.
            let long_randomizers = self
                .long_randomizers
                .as_ref()
                .map(|(columns, coefficients)| {
                    (columns, evaluate(coefficients, columns.len() * width))
                });

            // The randomized interpolant is the interpolant plus the trace
            // zerofier times the randomizer.
            let zerofiers = points
                .iter()
                .map(|point| point.mod_pow_u64(n as u64) - bfe!(1))
                .collect::<Vec<_>>();
            let position_in_order = {
                let mut positions = vec![0; num_points];
                for (sorted_position, &p) in order.iter().enumerate() {
                    positions[p] = sorted_position;
                }
                positions
            };
            rows.par_chunks_mut(self.num_base_columns)
                .zip(position_in_order)
                .for_each(|(row, p)| {
                    for (c, cell) in row.iter_mut().enumerate() {
                        let column = c / width;
                        let randomizer = match &long_randomizers {
                            Some((columns, values)) if columns.contains(&column) => {
                                values[(c - columns.start * width) * num_points + p]
                            }
                            _ => {
                                let coefficients = self.host_randomizers[column].coefficients();
                                let coefficients = T::Field::bfe_slice(coefficients);
                                coefficients
                                    .iter()
                                    .skip(c % width)
                                    .step_by(width)
                                    .rev()
                                    .fold(bfe!(0), |value, &coefficient| {
                                        value * points[p] + coefficient
                                    })
                            }
                        };
                        *cell = interpolants[c * num_points + p] + zerofiers[p] * randomizer;
                    }
                });
        }
        rows
    }

    /// The values of all columns on the coset of the trace domain with the
    /// given offset, in natural order, column-major.
    pub fn evaluate_on_coset(&self, offset: BFieldElement, context: &Context, work: &Buf) {
        self.evaluate_columns_on_coset(offset, context, work, &[(0, self.num_base_columns)]);
    }

    /// Like [`Self::evaluate_on_coset`], for the given runs of base field
    /// columns only; see [`Self::coset_of_columns`].
    fn evaluate_columns_on_coset(
        &self,
        offset: BFieldElement,
        context: &Context,
        work: &Buf,
        runs: &[(usize, usize)],
    ) {
        assert!(work.len() >= self.num_base_columns * context.n());
        // SAFETY: the buffer holds all columns.
        unsafe { self.evaluate_columns_on_coset_at(offset, context, work.as_ptr(), runs) }
        let has_all_columns = runs == [(0, self.num_base_columns)];
        let mut last_coset = self.last_coset.lock().unwrap();
        if has_all_columns {
            *last_coset = Some((offset, work.id));
        } else if last_coset.is_some_and(|(_, id)| id == work.id) {
            *last_coset = None;
        }
    }

    /// Like [`Self::evaluate_columns_on_coset`]. Column `c` goes to
    /// `values + c * n`.
    ///
    /// # Safety
    ///
    /// For the columns of the runs, that must be memory to write to. For
    /// other columns, it need not be.
    unsafe fn evaluate_columns_on_coset_at(
        &self,
        offset: BFieldElement,
        context: &Context,
        values: *mut u64,
        runs: &[(usize, usize)],
    ) {
        let n = context.n();
        assert!(runs.iter().all(|&(_, end)| end <= self.num_base_columns));
        let scaling = CosetScaling::new(offset, context.log_n, &context.twiddles);
        // The trace zerofier, `X^n - 1`, is constant on the coset.
        let zerofier = offset.mod_pow_u64(n as u64) - bfe!(1);
        // Modulo `X^n - offset^n`, the randomized interpolant is the
        // interpolant plus `zerofier` times the randomizer. The randomizers
        // are added to the interpolants for the duration of the evaluation.
        self.add_randomizers(zerofier, context);
        for &(start, end) in runs {
            // SAFETY: the buffers have the lengths the kernel assumes.
            unsafe {
                ffi::gpu_ntt_dit(
                    self.coefficients.as_ptr().add(start * n),
                    values.wrapping_add(start * n),
                    (end - start) as u64,
                    context.log_n as i32,
                    scaling.twiddles(&context.twiddles),
                    scaling.lo(),
                    scaling.hi(),
                    ntt_radix(),
                );
            }
        }
        self.add_randomizers(-zerofier, context);
    }

    /// Whether [`Self::evaluate_on_two_cosets`] is possible and faster than
    /// evaluating on one coset after the other.
    pub fn evaluates_on_two_cosets(&self, context: &Context) -> bool {
        // SAFETY: no preconditions.
        let pays = unsafe {
            ffi::gpu_ntt_dit_twice_pays(self.num_base_columns as u64, context.log_n as i32)
        };
        ntt_radix() == 0 && pays != 0 && self.randomizers.len() <= 2
    }

    /// Like [`Self::evaluate_on_coset`], for two cosets at once, which reads
    /// the interpolants only once.
    pub fn evaluate_on_two_cosets(
        &self,
        offsets: [BFieldElement; 2],
        context: &Context,
        work: [&Buf; 2],
    ) {
        let n = context.n();
        assert!(self.evaluates_on_two_cosets(context));
        assert!(
            work.iter()
                .all(|work| work.len() >= self.num_base_columns * n)
        );
        let scalings =
            offsets.map(|offset| CosetScaling::new(offset, context.log_n, &context.twiddles));
        let zerofiers = offsets.map(|offset| offset.mod_pow_u64(n as u64) - bfe!(1));

        // See `evaluate_on_coset`. The interpolants get the randomizers for
        // the first coset; for the second coset, the difference is added to
        // what is read.
        let mut runs = [(std::ptr::null(), 0, 0, 0); 2];
        for (run, (first, num_columns, len, coefficients)) in runs.iter_mut().zip(&self.randomizers)
        {
            *run = (
                coefficients.as_ptr().cast_const(),
                *first as u64,
                *num_columns as u64,
                *len as u64,
            );
        }
        self.add_randomizers(zerofiers[0], context);
        // SAFETY: the buffers have the lengths the kernel assumes.
        unsafe {
            ffi::gpu_ntt_dit_twice(
                self.coefficients.as_ptr(),
                work[0].as_ptr(),
                work[1].as_ptr(),
                self.num_base_columns as u64,
                context.log_n as i32,
                scalings[0].twiddles(&context.twiddles),
                scalings[1].twiddles(&context.twiddles),
                runs.map(|run| run.0).as_ptr(),
                runs.map(|run| run.1).as_ptr(),
                runs.map(|run| run.2).as_ptr(),
                runs.map(|run| run.3).as_ptr(),
                (zerofiers[1] - zerofiers[0]).raw_u64(),
            );
        }
        self.add_randomizers(-zerofiers[0], context);
        let mut last_coset = self.last_coset.lock().unwrap();
        if last_coset.is_some_and(|(_, id)| work.iter().any(|buffer| buffer.id == id)) {
            *last_coset = None;
        }
    }

    /// The number of base field elements per element of the table.
    const WIDTH: usize = size_of::<T::Field>() / size_of::<BFieldElement>();

    /// Extension field elements, one per base column, to one per column: the
    /// base columns of a column of extension field elements are its
    /// coefficients.
    fn combine_base_columns(per_base_column: &[XFieldElement]) -> Vec<XFieldElement> {
        combine_base_columns(per_base_column, Self::WIDTH)
    }

    /// The two parts of the linear combination of the trace-randomized
    /// columns with the given weights (compare
    /// `MasterTable::weighted_sum_of_columns`), each as three columns of `n`
    /// base field elements:
    /// 1. the weighted sum of the interpolants, with coefficients in
    ///    bit-reversed order, and
    /// 2. the weighted sum of the trace randomizers, with coefficients in
    ///    natural order.
    ///
    /// The linear combination is the first plus `x^n - 1` times the second.
    pub fn weighted_sum_of_columns(
        &self,
        weights: &[XFieldElement],
        context: &Context,
    ) -> (Buf, Buf) {
        assert_eq!(T::NUM_COLUMNS, weights.len());
        assert_eq!(bfe!(1), self.trace_domain.offset());
        let n = context.n();

        let base_weights = base_column_weights(weights, Self::WIDTH);
        let base_weights = Buf::from_slice(x_field_element::as_flat_slice(&base_weights));
        let sums = Buf::new(3 * n);
        let randomizer_sums = Buf::new(3 * n);
        // SAFETY: the buffers have the lengths the kernels assume. A run of
        // randomizers' weights are those of its columns.
        unsafe {
            ffi::gpu_weighted_sum_columns(
                self.coefficients.as_ptr(),
                self.num_base_columns as u64,
                n as u64,
                base_weights.as_ptr(),
                sums.as_ptr(),
            );
            ffi::gpu_zero(randomizer_sums.as_ptr(), 8 * 3 * n as u64);
            for (first, num_columns, len, coefficients) in &self.randomizers {
                assert!(*len <= n);
                let run_sums = Buf::new(3 * len);
                ffi::gpu_weighted_sum_columns(
                    coefficients.as_ptr(),
                    *num_columns as u64,
                    *len as u64,
                    base_weights.as_ptr().add(3 * first),
                    run_sums.as_ptr(),
                );
                ffi::gpu_add_columns(
                    randomizer_sums.as_ptr(),
                    n as u64,
                    run_sums.as_ptr(),
                    *len as u64,
                    1,
                    0,
                );
            }
        }
        (sums, randomizer_sums)
    }

    /// Mirrors `MasterTable::out_of_domain_rows`.
    pub fn out_of_domain_rows(
        &self,
        indeterminates: &[XFieldElement],
        context: &Context,
    ) -> Vec<Array1<XFieldElement>> {
        // Long randomizers are evaluated on the GPU, like the interpolants;
        // the CPU evaluates the others in the meantime.
        let is_long = |column: usize| {
            self.long_randomizers
                .as_ref()
                .is_some_and(|(columns, _)| columns.contains(&column))
        };
        let evaluate_short_randomizers = || {
            self.host_randomizers
                .par_iter()
                .enumerate()
                .map(|(column, randomizer)| {
                    indeterminates
                        .iter()
                        .filter(|_| !is_long(column))
                        .map(|&indeterminate| {
                            randomizer.evaluate::<_, XFieldElement>(indeterminate)
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        let (numerators, powers, mut randomizer_evaluations) = std::thread::scope(|scope| {
            let randomizer_evaluations = scope.spawn(evaluate_short_randomizers);
            profiler!(start "interpolants");
            let powers = context.powers_of(indeterminates);
            let numerators = evaluate_base_columns_with_powers(
                self.coefficients.as_ptr(),
                self.num_base_columns,
                context.log_n,
                indeterminates.len(),
                &powers,
            );
            profiler!(stop "interpolants");
            let randomizer_evaluations = randomizer_evaluations.join().expect("no panic");
            (numerators, powers, randomizer_evaluations)
        });

        profiler!(start "randomizers");
        if let Some((columns, coefficients)) = &self.long_randomizers {
            let values = evaluate_base_columns_with_powers(
                coefficients.as_ptr(),
                columns.len() * Self::WIDTH,
                context.log_n,
                indeterminates.len(),
                &powers,
            );
            for values_in_point in values {
                let values_in_point = Self::combine_base_columns(&values_in_point);
                for (column, value) in columns.clone().zip(values_in_point) {
                    randomizer_evaluations[column].push(value);
                }
            }
        }

        profiler!(stop "randomizers");
        numerators
            .iter()
            .zip(indeterminates)
            .enumerate()
            .map(|(point_index, (numerators, &indeterminate))| {
                let zerofier_evaluation = self.trace_domain.evaluate_zerofier(indeterminate);
                Self::combine_base_columns(numerators)
                    .into_iter()
                    .enumerate()
                    .map(|(column_index, numerator)| {
                        numerator
                            + zerofier_evaluation
                                * randomizer_evaluations[column_index][point_index]
                    })
                    .collect::<Vec<_>>()
                    .into()
            })
            .collect()
    }

    /// Mirrors `Prover::randomized_interpolants_on_short_domain`: the values
    /// of all columns on (short) cosets of a subgroup of the trace domain,
    /// row-major. The domains must be of the same length, and there can be
    /// at most four.
    pub fn rows_on_short_domains(
        &self,
        domains: &[ArithmeticDomain],
        context: &Context,
    ) -> Vec<Array2<T::Field>> {
        self.rows_on_short_domains_later(domains, context)()
    }

    /// Like [`Self::rows_on_short_domains`], in two steps: the GPU's part of
    /// the work is done when this returns, and what is returned does the
    /// CPU's part, on any thread.
    pub fn rows_on_short_domains_later<'a>(
        &'a self,
        domains: &[ArithmeticDomain],
        context: &Context,
    ) -> impl FnOnce() -> Vec<Array2<T::Field>> + Send + use<'a, T> {
        let n = context.n();
        let len = domains[0].len();
        assert!(domains.iter().all(|domain| domain.len() == len));
        assert!(len.is_power_of_two() && len <= n);
        let log_len = len.ilog2() as usize;

        // The interpolants modulo `x^len - offset^len`, for every domain.
        profiler!(start "reduce");
        let shift = usize::BITS as usize - (context.log_n - log_len);
        let reversed_powers = domains
            .iter()
            .flat_map(|domain| {
                let offset_to_the_len = domain.offset().mod_pow_u64(len as u64);
                let natural_powers = powers(offset_to_the_len, n / len);
                (0..n / len)
                    .map(|t| {
                        natural_powers[if n == len {
                            0
                        } else {
                            t.reverse_bits() >> shift
                        }]
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let reversed_powers = Buf::from_slice(&reversed_powers);
        let remainders = Buf::new(domains.len() * self.num_base_columns * len);
        // SAFETY: the buffers have the lengths the kernel assumes.
        unsafe {
            ffi::gpu_reduce_short(
                self.coefficients.as_ptr(),
                self.num_base_columns as u64,
                context.log_n as i32,
                log_len as i32,
                reversed_powers.as_ptr(),
                domains.len() as i32,
                remainders.as_ptr(),
            );
        }
        let mut host_remainders = vec![bfe!(0); domains.len() * self.num_base_columns * len];
        remainders.download(&mut host_remainders);

        profiler!(stop "reduce");
        profiler!(start "randomizers and evaluation");
        let width = Self::WIDTH;
        let zerofiers = domains
            .iter()
            // The trace zerofier, `X^n - 1`, is constant on a domain.
            .map(|domain| domain.offset().mod_pow_u64(n as u64) - bfe!(1))
            .collect::<Vec<_>>();

        // Long randomizers are reduced on the GPU, like the interpolants, and
        // added to them: modulo `x^len - offset^len`, the randomized
        // interpolant is the interpolant plus the zerofier times the
        // randomizer.
        if let Some((columns, coefficients)) = &self.long_randomizers {
            let num_long_base_columns = columns.len() * width;
            let randomizer_remainders = Buf::new(domains.len() * num_long_base_columns * len);
            // SAFETY: the buffers have the lengths the kernel assumes.
            unsafe {
                ffi::gpu_reduce_short(
                    coefficients.as_ptr(),
                    num_long_base_columns as u64,
                    context.log_n as i32,
                    log_len as i32,
                    reversed_powers.as_ptr(),
                    domains.len() as i32,
                    randomizer_remainders.as_ptr(),
                );
            }
            let mut host_randomizer_remainders = vec![bfe!(0); randomizer_remainders.len()];
            randomizer_remainders.download(&mut host_randomizer_remainders);
            let first_long_element = columns.start * width * len;
            for ((remainders, randomizer_remainders), &zerofier) in host_remainders
                .chunks_mut(self.num_base_columns * len)
                .zip(host_randomizer_remainders.chunks(num_long_base_columns * len))
                .zip(&zerofiers)
            {
                for (remainder, &randomizer_remainder) in remainders[first_long_element..]
                    .iter_mut()
                    .zip(randomizer_remainders)
                {
                    *remainder += zerofier * randomizer_remainder;
                }
            }
        }
        profiler!(stop "randomizers and evaluation");

        let long_columns = self
            .long_randomizers
            .as_ref()
            .map(|(columns, _)| columns.clone());
        let host_randomizers = &self.host_randomizers[..];
        let num_base_columns = self.num_base_columns;
        let domains = domains.to_vec();
        move || {
            let is_long = |column: usize| {
                long_columns
                    .as_ref()
                    .is_some_and(|columns| columns.contains(&column))
            };
            let no_randomizer = Polynomial::new(vec![]);

            // all domains at once: the GPU is waiting
            host_remainders
                .par_chunks(num_base_columns * len)
                .zip(&domains)
                .zip(&zerofiers)
                .map(|((host_remainders, &domain), &zerofier)| {
                    let columns = host_remainders
                        .par_chunks(width * len)
                        .zip(host_randomizers)
                        .enumerate()
                        .map(|(column, (base_remainders, randomizer))| {
                            let mut remainder = vec![T::Field::from(bfe!(0)); len];
                            let flat = flat_mut(&mut remainder);
                            for (i, cell) in flat.iter_mut().enumerate() {
                                *cell = base_remainders[(i % width) * len + i / width];
                            }
                            // a long randomizer is part of the remainder already
                            let randomizer = if is_long(column) {
                                &no_randomizer
                            } else {
                                randomizer
                            };
                            evaluate_randomized_interpolant_on_short_domain(
                                &remainder, randomizer, zerofier, domain,
                            )
                        })
                        .collect::<Vec<_>>();
                    Array2::from_shape_fn([len, columns.len()], |(row, column)| {
                        columns[column][row]
                    })
                })
                .collect()
        }
    }

    /// The rows of the table over the FRI domain with the given indices.
    /// Drops the cached cosets, which makes room for the work buffer.
    pub fn reveal_rows(
        &mut self,
        fri_domain: ArithmeticDomain,
        row_indices: &[usize],
        context: &Context,
        work: &mut Option<Buf>,
    ) -> Vec<Vec<T::Field>> {
        let n = context.n();
        let num_cosets = fri_domain.len() / n;
        let coset_offset = |coset_index: usize| {
            fri_domain.offset() * fri_domain.generator().mod_pow_u64(coset_index as u64)
        };
        let is_cached = |index: usize| self.coset_is_cached(coset_offset(index % num_cosets));
        let mut rows = vec![vec![]; row_indices.len()];
        let mut set_rows = |positions: &[usize], elements: &[BFieldElement]| {
            for (&position, row) in positions.iter().zip(elements.chunks(self.num_base_columns)) {
                let mut typed_row = vec![T::Field::from(bfe!(0)); T::NUM_COLUMNS];
                flat_mut(&mut typed_row).copy_from_slice(row);
                rows[position] = typed_row;
            }
        };

        // Rows on cosets whose values are at hand are looked up; all others
        // are evaluated point by point, if the domain allows for that.
        let evaluates_in_points =
            context.log_n >= 5 && std::env::var("TVM_CUDA_FULL_COSET_OPENING").is_err();
        if evaluates_in_points {
            let (positions, point_indices): (Vec<_>, Vec<_>) = row_indices
                .iter()
                .enumerate()
                .filter(|&(_, &i)| !is_cached(i))
                .map(|(position, &i)| (position, i as u64))
                .unzip();
            if !positions.is_empty() {
                let elements = self.evaluate_in_points(fri_domain, &point_indices, context);
                set_rows(&positions, &elements);
            }
        }
        // Cosets whose values are at hand come first: evaluating a table on
        // another coset takes their memory.
        let (cached, uncached): (Vec<_>, Vec<_>) = (0..num_cosets)
            .partition(|&coset_index| self.coset_is_cached(coset_offset(coset_index)));
        for coset_index in cached.into_iter().chain(uncached) {
            let offset = coset_offset(coset_index);
            if evaluates_in_points && !self.coset_is_cached(offset) {
                continue;
            }
            // Point `i` of the FRI domain is point `i / num_cosets` of coset
            // `i % num_cosets`.
            let (positions, coset_rows): (Vec<_>, Vec<_>) = row_indices
                .iter()
                .enumerate()
                .filter(|&(_, &i)| i % num_cosets == coset_index)
                .map(|(position, &i)| (position, (i / num_cosets) as u64))
                .unzip();
            if positions.is_empty() {
                continue;
            }
            if !self.coset_is_cached(offset) {
                // makes room for the work buffer
                self.cached_cosets.clear();
            }
            let values = self.coset(offset, context, work);
            let coset_rows = Buf::from_raw(&coset_rows);
            let gathered = Buf::new(positions.len() * self.num_base_columns);
            // SAFETY: the buffers have the lengths the kernel assumes.
            unsafe {
                ffi::gpu_gather_rows(
                    values,
                    self.num_base_columns as u64,
                    n as u64,
                    coset_rows.as_ptr(),
                    positions.len() as u64,
                    gathered.as_ptr(),
                );
            }
            let mut elements = vec![bfe!(0); gathered.len()];
            gathered.download(&mut elements);
            set_rows(&positions, &elements);
        }
        self.cached_cosets.clear();
        rows
    }

    /// The Merkle tree of all rows of the table over the FRI domain. The
    /// values on the cosets with the given offsets are kept. The coset with
    /// `last_offset` is the last one to be evaluated, unless its values are
    /// kept anyway: they are in the work buffer afterwards, and need not be
    /// evaluated again by whoever asks for them next. The tree's nodes go to
    /// the given tree, if there is one, which allows for allocating it
    /// earlier.
    pub fn fri_domain_merkle_tree(
        &mut self,
        fri_domain: ArithmeticDomain,
        context: &Context,
        work: &mut Option<Buf>,
        offsets_to_cache: &[BFieldElement],
        last_offset: Option<BFieldElement>,
        tree: Option<DeviceMerkleTree>,
    ) -> DeviceMerkleTree {
        let n = context.n();
        let num_cosets = fri_domain.len() / n;
        assert_eq!(fri_domain.len(), num_cosets * n);
        let tree = tree.unwrap_or_else(|| DeviceMerkleTree::new(fri_domain.len()));
        assert_eq!(fri_domain.len(), tree.num_leafs);

        // The cosets to keep get their memory before the work buffer does:
        // once the work buffer is dropped, the free memory after it is in one
        // piece.
        let mut buffers_to_cache = offsets_to_cache
            .iter()
            .filter(|&&offset| !self.coset_is_cached(offset))
            .map(|&offset| (offset, Buf::new(self.coset_len(context))))
            .collect::<Vec<_>>();
        let coset_offset = |coset_index: usize| {
            fri_domain.offset() * fri_domain.generator().mod_pow_u64(coset_index as u64)
        };
        let hash_rows = |values: *const u64, coset_index: usize| {
            profiler!(start "hash rows");
            // SAFETY: the buffers have the lengths the kernel assumes.
            unsafe {
                ffi::gpu_hash_rows(
                    values,
                    self.num_base_columns as i32,
                    n as u64,
                    tree.leafs_ptr(),
                    bfe!(1).raw_u64(),
                    num_cosets as u64,
                    coset_index as u64,
                );
            }
            profiler!(stop "hash rows");
        };

        // Evaluating on two cosets at once is faster than on one after the
        // other. It takes two buffers: a coset whose values are kept is
        // paired with one whose values are not; two cosets whose values are
        // not kept take a second work buffer, if there is room for one.
        let (mut kept, mut others): (Vec<_>, Vec<_>) = (0..num_cosets)
            .partition(|&i| buffers_to_cache.iter().any(|(o, _)| *o == coset_offset(i)));
        // The cosets are taken from the end: the one to end with, whose
        // values are then still in the work buffer, goes to the front.
        if let Some(position) = others
            .iter()
            .position(|&i| Some(coset_offset(i)) == last_offset)
        {
            others[..=position].rotate_right(1);
        }
        let evaluates_on_two_cosets = self.evaluates_on_two_cosets(context);
        let mut second_work = None;
        while let Some(coset_index) = kept.pop().or_else(|| others.pop()) {
            let offset = coset_offset(coset_index);
            if self.coset_is_cached(offset) {
                hash_rows(self.coset(offset, context, work), coset_index);
                continue;
            }
            let buffer_to_cache = buffers_to_cache
                .iter()
                .position(|(o, _)| *o == offset)
                .map(|position| buffers_to_cache.swap_remove(position).1);
            let mut partner = evaluates_on_two_cosets
                .then(|| {
                    let is_candidate = |&i: &usize| !self.coset_is_cached(coset_offset(i));
                    let position = others.iter().position(is_candidate)?;
                    Some(others.swap_remove(position))
                })
                .flatten();

            profiler!(start "LDE");
            let coset_len = self.coset_len(context);
            if buffer_to_cache.is_none() || partner.is_some() {
                work.get_or_insert_with(|| Buf::new(coset_len));
            }
            if buffer_to_cache.is_none() && partner.is_some() && second_work.is_none() {
                second_work = Buf::try_new(coset_len);
                if second_work.is_none() {
                    // the partner has to wait for its turn
                    others.extend(partner.take());
                }
            }
            // The first buffer gets this coset's values, the second one the
            // partner's.
            let buffers = match &buffer_to_cache {
                Some(values) => [Some(values), work.as_ref()],
                None => [work.as_ref(), second_work.as_ref()],
            };
            let values = buffers[0].expect("buffer must exist");
            if let Some(partner) = partner {
                let partner_values = buffers[1].expect("buffer must exist");
                self.evaluate_on_two_cosets(
                    [offset, coset_offset(partner)],
                    context,
                    [values, partner_values],
                );
                profiler!(stop "LDE");
                hash_rows(partner_values.as_ptr(), partner);
            } else {
                self.evaluate_on_coset(offset, context, values);
                profiler!(stop "LDE");
            }
            hash_rows(values.as_ptr(), coset_index);
            if let Some(values) = buffer_to_cache {
                self.cached_cosets.push((offset, values));
            }
        }
        drop(second_work);

        profiler!(start "Merkle tree");
        tree.build();
        profiler!(stop "Merkle tree");
        tree
    }
}

/// A Merkle tree in GPU memory, laid out like twenty-first's: the root is
/// node 1, the children of node `i` are nodes `2i` and `2i + 1`, and the
/// leafs are the last half of the nodes.
/// Host memory for [`DeviceMerkleTree::move_to_host`].
#[derive(Debug)]
pub struct HostBuffer(Vec<u64>);

impl HostBuffer {
    /// A buffer of `len` elements whose memory is mapped already, which
    /// takes a while: copying to it does not have to wait for that anymore.
    pub fn new(len: usize) -> Self {
        let mut elements = vec![0; len];
        for element in elements.iter_mut().step_by(512) {
            *element = std::hint::black_box(1);
        }
        Self(elements)
    }
}

#[derive(Debug)]
pub struct DeviceMerkleTree {
    nodes: Buf,
    num_leafs: usize,

    /// What is left of the tree while most of it is
    /// [off the GPU](Self::move_to_host).
    parked: Option<ParkedTree>,
}

/// A Merkle tree whose leafs are in host memory, and of whose inner nodes
/// only those of the upper levels are still in GPU memory: the few nodes of
/// the levels in between that are asked for are computed from the leafs.
#[derive(Debug)]
struct ParkedTree {
    leafs: HostBuffer,

    /// The nodes with an index below this are still in GPU memory.
    num_kept_nodes: usize,
    num_leafs: usize,
}

impl ParkedTree {
    /// The inner nodes of this many levels above the leafs are not kept.
    const NUM_LEVELS_NOT_KEPT: usize = 4;

    /// A node that is not kept.
    fn node(&self, index: usize) -> Digest {
        if let Some(leaf_index) = index.checked_sub(self.num_leafs) {
            let leaf = &self.leafs.0[leaf_index * Digest::LEN..][..Digest::LEN];
            let mut digest = Digest::default();
            for (element, &word) in digest.0.iter_mut().zip(leaf) {
                *element = BFieldElement::from_raw_u64(word);
            }
            return digest;
        }
        Tip5::hash_pair(self.node(2 * index), self.node(2 * index + 1))
    }
}

impl DeviceMerkleTree {
    /// A tree whose leafs are still to be written, see [`Self::leafs_ptr`],
    /// and whose inner nodes are still to be [built](Self::build).
    pub fn new(num_leafs: usize) -> Self {
        assert!(num_leafs.is_power_of_two());
        // A tree may move to host memory while later buffers stay.
        let nodes = Buf::new_at_end(2 * num_leafs * Digest::LEN);
        Self {
            nodes,
            num_leafs,
            parked: None,
        }
    }

    pub fn from_leafs(leafs: &[Digest]) -> Self {
        let tree = Self::new(leafs.len());
        let flat = leafs
            .iter()
            .flat_map(|leaf| leaf.values())
            .collect::<Vec<_>>();
        // SAFETY: the leafs are the last half of the nodes.
        unsafe {
            ffi::gpu_upload(
                tree.leafs_ptr(),
                flat.as_ptr().cast(),
                8 * flat.len() as u64,
            )
        };
        tree.build();
        tree
    }

    pub fn leafs_ptr(&self) -> *mut u64 {
        // SAFETY: the buffer holds `2 * num_leafs` digests.
        unsafe { self.nodes.as_ptr().add(self.num_leafs * Digest::LEN) }
    }

    pub fn build(&self) {
        // SAFETY: the buffer holds `2 * num_leafs` digests.
        unsafe {
            ffi::gpu_merkle(
                self.nodes.as_ptr(),
                self.num_leafs as u64,
                bfe!(1).raw_u64(),
            )
        };
    }

    /// The number of elements of the buffer that [`Self::move_to_host`]
    /// wants for a tree with the given number of leafs.
    pub fn host_len(num_leafs: usize) -> usize {
        num_leafs * Digest::LEN
    }

    /// Frees most of the tree's GPU memory: the leafs go to the given
    /// buffer, and only the upper levels' nodes stay.
    ///
    /// If this happens on a thread other than the one that keeps the GPU
    /// busy, the leafs are to be downloaded `concurrently`: that takes
    /// longer, but does not hold up the other thread.
    pub fn move_to_host(&mut self, mut storage: HostBuffer, concurrently: bool) {
        assert!(self.parked.is_none());
        assert!(storage.0.len() >= Self::host_len(self.num_leafs));
        let num_bytes = 8 * Self::host_len(self.num_leafs) as u64;
        let download = match concurrently {
            true => ffi::gpu_download_concurrently,
            false => ffi::gpu_download,
        };
        // SAFETY: both buffers hold the leafs.
        unsafe { download(storage.0.as_mut_ptr(), self.leafs_ptr(), num_bytes) };

        // The nodes that stay move to the end of the tree's memory: what is
        // freed is then next to the memory that is free already.
        let num_kept_nodes = (self.num_leafs >> ParkedTree::NUM_LEVELS_NOT_KEPT).max(2);
        let kept_len = num_kept_nodes * Digest::LEN;
        let offset = self.nodes.keep_end_offset(kept_len);
        let num_kept_nodes = if offset >= kept_len {
            // SAFETY: the two ranges are within the buffer, and apart.
            unsafe {
                let nodes = self.nodes.as_ptr();
                ffi::gpu_copy(nodes.add(offset), nodes, 8 * kept_len as u64);
            }
            assert_eq!(offset, self.nodes.keep_end(kept_len));
            num_kept_nodes
        } else if 2 * kept_len <= self.nodes.len() {
            // The tree's memory cannot shrink: the nodes move elsewhere.
            let kept_nodes = Buf::new(kept_len);
            // SAFETY: both buffers hold the nodes that stay.
            unsafe {
                ffi::gpu_copy(
                    kept_nodes.as_ptr(),
                    self.nodes.as_ptr(),
                    8 * kept_len as u64,
                )
            };
            self.nodes = kept_nodes;
            num_kept_nodes
        } else {
            // a tree that small stays, but for its leafs
            self.num_leafs
        };
        self.parked = Some(ParkedTree {
            leafs: storage,
            num_kept_nodes,
            num_leafs: self.num_leafs,
        });
    }

    /// The nodes with the given indices, all of which are in the buffer.
    fn gather(nodes: &Buf, node_indices: &[u64]) -> Vec<Digest> {
        if node_indices.is_empty() {
            return vec![];
        }
        let indices = Buf::from_raw(node_indices);
        let gathered = Buf::new(node_indices.len() * Digest::LEN);
        // SAFETY: the buffers have the lengths the kernel assumes.
        unsafe {
            ffi::gpu_gather_digests(
                nodes.as_ptr(),
                indices.as_ptr(),
                node_indices.len() as u64,
                gathered.as_ptr(),
            );
        }
        let mut digests = vec![Digest::default(); node_indices.len()];
        gathered.download(flat_mut(&mut digests));
        digests
    }

    fn nodes(&self, node_indices: &[u64]) -> Vec<Digest> {
        let Some(parked) = &self.parked else {
            return Self::gather(&self.nodes, node_indices);
        };
        let is_kept = |index: u64| index < parked.num_kept_nodes as u64;
        let kept_indices = node_indices
            .iter()
            .copied()
            .filter(|&index| is_kept(index))
            .collect::<Vec<_>>();
        let mut kept_nodes = Self::gather(&self.nodes, &kept_indices).into_iter();
        node_indices
            .iter()
            .map(|&index| match is_kept(index) {
                true => kept_nodes.next().expect("kept nodes were gathered"),
                false => parked.node(index as usize),
            })
            .collect()
    }

    pub fn root(&self) -> Digest {
        self.nodes(&[1])[0]
    }

    /// Mirrors `MerkleTree::authentication_structure`.
    pub fn authentication_structure(
        &self,
        leaf_indices: &[usize],
    ) -> Result<Vec<Digest>, MerkleTreeError> {
        let node_indices =
            MerkleTree::authentication_structure_node_indices(self.num_leafs, leaf_indices)?
                .map(|index| index as u64)
                .collect::<Vec<_>>();
        Ok(self.nodes(&node_indices))
    }
}
