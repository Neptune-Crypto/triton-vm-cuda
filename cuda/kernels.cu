#include "field.cuh"

#include <atomic>

// A copy between host and GPU memory that another thread makes while this
// one goes on with kernels has a stream of its own, which does not hold up
// the others.
static std::atomic<int> g_num_concurrent_copies{0};
static const int NTT_MAX_STREAMS = 2;
static cudaStream_t g_ntt_streams[NTT_MAX_STREAMS];
static bool g_ntt_streams_are_created = false;

// Waits for all kernels: for everything, or, while such a copy is under way
// on another thread, for everything but that.
static cudaError_t synchronize() {
    if (g_num_concurrent_copies.load() == 0) return cudaDeviceSynchronize();
    if (g_ntt_streams_are_created) {
        for (int i = 0; i < NTT_MAX_STREAMS; i++) {
            cudaError_t error = cudaStreamSynchronize(g_ntt_streams[i]);
            if (error != cudaSuccess) return error;
        }
    }
    return cudaStreamSynchronize(0);
}

__constant__ unsigned char LUT[256];
__constant__ u64 RC[80];
__constant__ u32 MDS[16];

__device__ __forceinline__ void tip5_perm(u64 *s) {
    for (int round = 0; round < 5; round++) {
        for (int i = 0; i < 4; i++) {
            u64 x = s[i], y = 0;
            for (int b = 0; b < 8; b++) y |= (u64)LUT[(x >> (8 * b)) & 0xFF] << (8 * b);
            s[i] = y;
        }
        for (int i = 4; i < 16; i++) {
            u64 x = s[i];
            u64 x2 = mont_mul(x, x), x3 = mont_mul(x2, x), x4 = mont_mul(x2, x2);
            s[i] = mont_mul(x3, x4);
        }
        u64 lo[16], hi[16];
        for (int r = 0; r < 16; r++) { lo[r] = 0; hi[r] = 0; }
        for (int c = 0; c < 16; c++) {
            u64 xl = s[c] & 0xFFFFFFFFull, xh = s[c] >> 32;
            for (int r = 0; r < 16; r++) {
                u64 m = MDS[(r - c) & 15];
                lo[r] += m * xl;
                hi[r] += m * xh;
            }
        }
        for (int r = 0; r < 16; r++) {
            u64 hh = hi[r] >> 32, hl = hi[r] & 0xFFFFFFFFull;
            u64 t = (hl << 32) + lo[r];
            u64 c = t < lo[r];
            u64 sx = (hh + c) * 0xFFFFFFFFull;
            u64 x = t + sx;
            if (x < sx) x += 0xFFFFFFFFull;
            if (x >= P) x -= P;
            s[r] = fadd(x, RC[round * 16 + r]);
        }
    }
}

// Tip5 for the kernels below. With TVM_TIP5_INCLUDE, an external, optimized
// implementation is used (it is not part of this repository); otherwise the
// simple one above.
#ifdef TVM_TIP5_INCLUDE
#include TVM_TIP5_INCLUDE
#define TIP5_KERNEL_INIT() init_lookup_table()
#define TIP5_PERMUTE(s) tip5_permutation(s)
#define TIP5_OUT(x) canonical(x)
#else
#define TIP5_KERNEL_INIT()
#define TIP5_PERMUTE(s) tip5_perm(s)
#define TIP5_OUT(x) (x)
#endif

// Digest of row `r` goes to slot `r * out_stride + out_offset`.
__global__ void k_hash_rows(const u64 *cols, int ncols, u64 nrows, u64 *out, u64 one,
                            u64 out_stride, u64 out_offset) {
    TIP5_KERNEL_INIT();
    u64 r = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nrows) return;
    u64 s[16];
    for (int i = 0; i < 16; i++) s[i] = 0;
    int c = 0;
    while (c + 10 <= ncols) {
        for (int i = 0; i < 10; i++) s[i] = cols[(u64)(c + i) * nrows + r];
        TIP5_PERMUTE(s);
        c += 10;
    }
    int rem = ncols - c;
    for (int i = 0; i < rem; i++) s[i] = cols[(u64)(c + i) * nrows + r];
    s[rem] = one;
    for (int i = rem + 1; i < 10; i++) s[i] = 0;
    TIP5_PERMUTE(s);
    u64 *o = out + (r * out_stride + out_offset) * 5;
    for (int i = 0; i < 5; i++) o[i] = TIP5_OUT(s[i]);
}

// Merkle layer: out[i] = hash_pair(in[2i], in[2i+1]); digests are 5 u64 each.
__global__ void k_merkle_layer(const u64 *in, u64 *out, u64 n_out, u64 one) {
    TIP5_KERNEL_INIT();
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_out) return;
    u64 s[16];
    for (int k = 0; k < 10; k++) s[k] = in[i * 10 + k];
    for (int k = 10; k < 16; k++) s[k] = one;
    TIP5_PERMUTE(s);
    for (int k = 0; k < 5; k++) out[i * 5 + k] = TIP5_OUT(s[k]);
}

template <int R>
__global__ void k_ntt_pass(u64 *data, u64 ncols, int log_n, int lm, const u64 *tw) {
    const u64 n = 1ull << log_n;
    const u64 q = 1ull << (lm - R);
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 per_col = n >> R;
    if (t >= ncols * per_col) return;
    u64 col = t / per_col, idx = t % per_col;
    u64 j = idx & (q - 1);
    u64 block = idx >> (lm - R);
    u64 *a = data + col * n + (block << lm) + j;
    u64 v[1 << R];
    for (int i = 0; i < (1 << R); i++) v[i] = a[(u64)i * q];
    for (int l = 0; l < R; l++) {
        int L = (1 << R) >> l, half = L >> 1;
        int shift = log_n - (lm - l);
        for (int s = 0; s < (1 << R); s += L) {
            for (int i = 0; i < half; i++) {
                u64 pos = (u64)i * q + j;
                u64 u = v[s + i], w = v[s + i + half];
                v[s + i] = fadd(u, w);
                v[s + i + half] = mont_mul(fsub(u, w), tw[pos << shift]);
            }
        }
    }
    for (int i = 0; i < (1 << R); i++) a[(u64)i * q] = v[i];
}

// Decimation-in-time pass: the layers with block sizes 2^(lm-R+1) to 2^lm.
// Run over all layers in ascending order, this turns coefficients in
// bit-reversed order into evaluations in natural order.
//
// The pass reads from `src` and writes to `data`, which may be the same.
//
// The first pass (lm == R) can scale the coefficients on the way in, which
// moves the evaluations to a coset: coefficient `i` is scaled by
// `offset^i`. The pass's 2^R coefficients are consecutive in bit-reversed
// order, so their exponents share the bit-reversed number of their block,
// and differ in the highest R bits: the power is `lo[block] · hi[i]`.
template <int R>
__global__ void k_ntt_dit_pass(const u64 *src, u64 *data, u64 ncols, int log_n, int lm,
                               const u64 *tw, const u64 *lo, const u64 *hi) {
    const u64 n = 1ull << log_n;
    const u64 q = 1ull << (lm - R);
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 per_col = n >> R;
    if (t >= ncols * per_col) return;
    u64 col = t / per_col, idx = t % per_col;
    u64 j = idx & (q - 1);
    u64 block = idx >> (lm - R);
    u64 first = (block << lm) + j;
    const u64 *in = src + col * n + first;
    u64 v[1 << R];
    for (int i = 0; i < (1 << R); i++) v[i] = in[(u64)i * q];
    if (lo) {
        u64 block_power = lo[idx];
        for (int i = 0; i < (1 << R); i++) v[i] = mont_mul(v[i], mont_mul(block_power, hi[i]));
    }
    for (int l = 0; l < R; l++) {
        int L = 2 << l, half = L >> 1;
        int shift = log_n - (lm - R + l + 1);
        for (int s = 0; s < (1 << R); s += L) {
            for (int i = 0; i < half; i++) {
                u64 pos = (u64)i * q + j;
                u64 u = v[s + i];
                u64 w = mont_mul(v[s + i + half], tw[pos << shift]);
                v[s + i] = fadd(u, w);
                v[s + i + half] = fsub(u, w);
            }
        }
    }
    u64 *out = data + col * n + first;
    for (int i = 0; i < (1 << R); i++) out[(u64)i * q] = v[i];
}

// Adds `factor * rand[c][i]` to coefficient `i` of column `col_first + c`, for
// a run of `ncols` columns with `len` randomizer coefficients each. The
// coefficients are in bit-reversed order.
__global__ void k_add_randomizers(u64 *coefs, int log_n, u64 col_first, u64 ncols, u64 len,
                                  const u64 *rand, u64 factor) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= ncols * len) return;
    u64 c = t / len, i = t % len;
    u64 p = __brevll(i) >> (64 - log_n);
    u64 *w = coefs + ((col_first + c) << log_n) + p;
    *w = fadd(*w, mont_mul(rand[t], factor));
}

// Column-major table of `ncols` columns of extension field elements to a
// column-major table of 3 * ncols base field columns.
__global__ void k_deinterleave3(const u64 *in, u64 *out, u64 ncols, u64 n) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= ncols * n) return;
    u64 col = t / n, r = t % n;
    for (int k = 0; k < 3; k++) out[(3 * col + k) * n + r] = in[3 * t + k];
}

// Inner products of every column with `npoints` vectors of extension field
// elements, summed over blocks of `block_len` rows:
// out[(b * ncols + c) * npoints + k] = Σ_{p in block b} coefs[c][p] · vecs[k][p].
//
// The products are summed up without reducing them: a block's sum of up to
// 2^13 products of two 64-bit numbers fits into 192 bits with room to spare.
struct Sum192 {
    u64 s0, s1, s2;
};
__device__ __forceinline__ void add_product(Sum192 &sum, u64 a, u64 b) {
    asm("{\n\t"
        ".reg .u64 lo, hi;\n\t"
        "mul.lo.u64 lo, %3, %4;\n\t"
        "mul.hi.u64 hi, %3, %4;\n\t"
        "add.cc.u64 %0, %0, lo;\n\t"
        "addc.cc.u64 %1, %1, hi;\n\t"
        "addc.u64 %2, %2, 0;\n\t"
        "}"
        : "+l"(sum.s0), "+l"(sum.s1), "+l"(sum.s2)
        : "l"(a), "l"(b));
}
__device__ __forceinline__ u64 canonical_u64(u64 x) { return x >= P ? x - P : x; }
// The sum of products of elements in Montgomery form, in Montgomery form.
__device__ __forceinline__ u64 reduce(Sum192 sum) {
    // 2^128 mod P; multiplying by it the Montgomery way multiplies by 2^64.
    const u64 R2 = 0xFFFFFFFE00000001ull;
    // 2^192 = 1 (mod P): multiplying by 1 the Montgomery way, which divides
    // by 2^64, multiplies by 2^128.
    u64 r = fadd(canonical_u64(sum.s0), mont_mul(canonical_u64(sum.s1), R2));
    r = fadd(r, mont_mul(canonical_u64(sum.s2), 1));
    // A product of two elements in Montgomery form has one factor 2^64 too
    // many.
    return mont_mul(r, 1);
}

// A block of threads handles a block of `block_len` rows of all columns: it
// keeps the rows' part of the vectors in shared memory, which every thread
// then reads for one column after the other. That way, vectors and columns
// are read from global memory only once.
__global__ void k_inner_products(const u64 *coefs, u64 ncols, u64 n, u64 block_len,
                                 const u64 *vecs, int npoints, u64 *out) {
    extern __shared__ u64 sm[];
    u64 b = blockIdx.x;
    u64 first_row = b * block_len;
    int words_per_point = 3 * (int)block_len;
    for (int i = threadIdx.x; i < npoints * words_per_point; i += blockDim.x) {
        int k = i / words_per_point, word = i % words_per_point;
        sm[i] = vecs[(u64)k * 3 * n + 3 * first_row + word];
    }
    __syncthreads();
    for (u64 c = threadIdx.x; c < ncols; c += blockDim.x) {
        Sum192 acc[4][3];
        for (int k = 0; k < npoints; k++)
            for (int j = 0; j < 3; j++) acc[k][j] = Sum192{0, 0, 0};
        const u64 *column = coefs + c * n + first_row;
        for (u64 i = 0; i < block_len; i++) {
            u64 coefficient = column[i];
            for (int k = 0; k < npoints; k++)
                for (int j = 0; j < 3; j++)
                    add_product(acc[k][j], coefficient, sm[k * words_per_point + 3 * i + j]);
        }
        for (int k = 0; k < npoints; k++)
            for (int j = 0; j < 3; j++)
                out[3 * ((b * ncols + c) * npoints + k) + j] = reduce(acc[k][j]);
    }
}

// Like `k_inner_products`, for at most two vectors, and with all reads from
// global memory coalesced: a block of 256 threads copies the block's 256
// rows of 16 columns at a time to shared memory, where every thread then
// works on 16 rows of one column. Threads that follow their own column
// through global memory, as in `k_inner_products`, are several times slower
// at reading it.
//
// Shared memory: the vectors, the tile of the columns, the threads' sums.
#define INNER_TILE_COLUMNS 16
#define INNER_TILE_ROWS 256
__global__ void k_inner_products_tiled(const u64 *coefs, u64 ncols, u64 n, const u64 *vecs,
                                       int npoints, u64 *out) {
    extern __shared__ u64 sm[];
    const int ROWS = INNER_TILE_ROWS, COLUMNS = INNER_TILE_COLUMNS;
    const int ROWS_PER_THREAD = ROWS / (256 / COLUMNS);
    u64 b = blockIdx.x;
    u64 first_row = b * ROWS;
    int words_per_point = 3 * ROWS;
    u64 *vectors = sm;
    u64 *tile = vectors + 2 * words_per_point;
    u64 *sums = tile + COLUMNS * ROWS;
    for (int i = threadIdx.x; i < npoints * words_per_point; i += blockDim.x) {
        int k = i / words_per_point, word = i % words_per_point;
        vectors[i] = vecs[(u64)k * 3 * n + 3 * first_row + word];
    }
    int column_in_tile = threadIdx.x / (256 / COLUMNS);
    int first_row_in_tile = (threadIdx.x % (256 / COLUMNS)) * ROWS_PER_THREAD;
    for (u64 first_column = 0; first_column < ncols; first_column += COLUMNS) {
        for (int e = threadIdx.x; e < COLUMNS * ROWS; e += blockDim.x) {
            u64 c = first_column + e / ROWS;
            tile[e] = c < ncols ? coefs[c * n + first_row + e % ROWS] : 0;
        }
        __syncthreads();
        Sum192 acc[2][3];
        for (int k = 0; k < 2; k++)
            for (int j = 0; j < 3; j++) acc[k][j] = Sum192{0, 0, 0};
        for (int i = first_row_in_tile; i < first_row_in_tile + ROWS_PER_THREAD; i++) {
            u64 coefficient = tile[column_in_tile * ROWS + i];
            for (int k = 0; k < npoints; k++)
                for (int j = 0; j < 3; j++)
                    add_product(acc[k][j], coefficient, vectors[k * words_per_point + 3 * i + j]);
        }
        for (int k = 0; k < npoints; k++)
            for (int j = 0; j < 3; j++) sums[6 * threadIdx.x + 3 * k + j] = reduce(acc[k][j]);
        __syncthreads();
        // one thread per column, point, and coefficient adds up the sums
        if (threadIdx.x < COLUMNS * 3 * npoints) {
            int column = threadIdx.x / (3 * npoints), word = threadIdx.x % (3 * npoints);
            u64 c = first_column + column;
            if (c < ncols) {
                u64 sum = 0;
                for (int t = 0; t < 256 / COLUMNS; t++)
                    sum = fadd(sum, sums[6 * (column * (256 / COLUMNS) + t) + word]);
                out[3 * (b * ncols + c) * npoints + word] = sum;
            }
        }
        __syncthreads();
    }
}

// Like `k_inner_products`, for at most two vectors that are the powers of a
// point `z`, in the order of the coefficients, which is bit-reversed:
// `vecs[k][p]` is `z_k` to the power of the bit-reversed `p`.
//
// Split a position into its lowest `h` bits, `lo`, and the bits above,
// `hi`. The power at that position is then a product: of the power at
// position `lo`, and of the power at position `hi · 2^h`. A thread works on
// the coefficients of one column that share `lo`. It adds up their products
// with the powers for their `hi`, which come from a table that is short
// enough for the fastest cache, and multiplies the sum by the power for its
// `lo`. `table[k][hi]` is `vecs[k][hi · 2^h]`.
//
// The threads of a block work on neighboring `lo`, which makes their reads
// of the coefficients coalesced, and add up their results.
//
// The number of points is known at compile time: otherwise, the sums are
// not kept in registers, which makes the kernel several times slower.
template <int npoints>
__global__ void k_inner_products_of_powers(const u64 *coefs, u64 ncols, int log_n, int h,
                                           const u64 *table, const u64 *vecs, u64 *out) {
    __shared__ u64 sums[256 * 6];
    const u64 n = 1ull << log_n;
    const u64 table_len = n >> h;
    const u64 blocks_per_column = (1ull << h) / 256;
    const u64 c = blockIdx.x / blocks_per_column, b = blockIdx.x % blocks_per_column;
    const u64 lo = b * 256 + threadIdx.x;
    const u64 *column = coefs + c * n + lo;
    Sum192 acc[npoints][3];
    for (int k = 0; k < npoints; k++)
        for (int j = 0; j < 3; j++) acc[k][j] = Sum192{0, 0, 0};
    for (u64 hi = 0; hi < table_len; hi++) {
        u64 coefficient = column[hi << h];
        for (int k = 0; k < npoints; k++)
            for (int j = 0; j < 3; j++)
                add_product(acc[k][j], coefficient, table[3 * (k * table_len + hi) + j]);
    }
    for (int k = 0; k < npoints; k++) {
        X sum = X{reduce(acc[k][0]), reduce(acc[k][1]), reduce(acc[k][2])};
        X result = sum * ldw(vecs + (u64)k * 3 * n, lo);
        sums[6 * threadIdx.x + 3 * k] = result.c0;
        sums[6 * threadIdx.x + 3 * k + 1] = result.c1;
        sums[6 * threadIdx.x + 3 * k + 2] = result.c2;
    }
    __syncthreads();
    // one thread per point and coefficient adds up the threads' results
    if (threadIdx.x < 3 * npoints) {
        u64 sum = 0;
        for (int t = 0; t < 256; t++) sum = fadd(sum, sums[6 * t + threadIdx.x]);
        out[3 * (b * ncols + c) * npoints + threadIdx.x] = sum;
    }
}

// out[k][3 * i + j] = vecs[k][3 * (i << h) + j], for extension field elements
__global__ void k_every_nth_power(const u64 *vecs, u64 n, int h, int npoints, u64 *out) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 len = n >> h;
    if (t >= 3 * npoints * len) return;
    u64 k = t / (3 * len), word = t % (3 * len);
    out[t] = vecs[k * 3 * n + 3 * ((word / 3) << h) + word % 3];
}

// out[i] = Σ_b partials[b * count + i], for extension field elements.
__global__ void k_sum_partials(const u64 *partials, u64 num_blocks, u64 count, u64 *out) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    X acc = X::zero();
    for (u64 b = 0; b < num_blocks; b++) acc = acc + ldw(partials, b * count + i);
    out[3 * i] = acc.c0;
    out[3 * i + 1] = acc.c1;
    out[3 * i + 2] = acc.c2;
}

// Every column's polynomial modulo `x^len - c`, for coefficients in
// bit-reversed order: coefficient `j` of the remainder is the sum of the
// coefficients `j + k·len` times `c^k`. Those lie next to each other, in the
// order of the bit-reversed `k`: `cp[t]` is `c` to the power of the
// bit-reversed `t`.
//
// Several values of `c` are handled in one pass over the coefficients: `cp`
// and `out` hold one table per `c`, one after the other.
__global__ void k_reduce_short(const u64 *coefs, u64 ncols, int log_n, int log_len, const u64 *cp,
                               int num_tables, u64 *out) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 len = 1ull << log_len;
    if (t >= ncols * len) return;
    u64 c = t >> log_len, j = t & (len - 1);
    u64 first = log_len ? (__brevll(j) >> (64 - log_len)) << (log_n - log_len) : 0;
    const u64 *run = coefs + (c << log_n) + first;
    u64 num_terms = 1ull << (log_n - log_len);
    u64 acc[4] = {0, 0, 0, 0};
    for (u64 i = 0; i < num_terms; i++) {
        u64 coefficient = run[i];
        for (int k = 0; k < num_tables; k++)
            acc[k] = fadd(acc[k], mont_mul(coefficient, cp[k * num_terms + i]));
    }
    for (int k = 0; k < num_tables; k++) out[k * ncols * len + t] = acc[k];
}

// Like `k_reduce_short`, for runs of at least 256 coefficients, and with all
// reads from global memory coalesced: the threads of a block work on one run
// together, each on every 256th coefficient, and then add up their sums. A
// block handles `runs_per_block` neighboring runs.
//
// The number of tables is known at compile time, which keeps the sums in
// registers.
template <int num_tables>
__global__ void k_reduce_short_coalesced(const u64 *coefs, u64 ncols, int log_n, int log_len,
                                         const u64 *cp, u64 runs_per_block, u64 *out) {
    __shared__ u64 sums[4 * 256];
    __shared__ u64 warp_sums[4 * 8];
    u64 len = 1ull << log_len;
    u64 num_terms = 1ull << (log_n - log_len);
    for (u64 i = 0; i < runs_per_block; i++) {
        // run number `position` of column `c`
        u64 run_index = blockIdx.x * runs_per_block + i;
        u64 c = run_index >> log_len, position = run_index & (len - 1);
        const u64 *run = coefs + (c << log_n) + (position << (log_n - log_len));
        u64 acc[num_tables];
        for (int k = 0; k < num_tables; k++) acc[k] = 0;
        for (u64 term = threadIdx.x; term < num_terms; term += 256) {
            u64 coefficient = run[term];
            for (int k = 0; k < num_tables; k++)
                acc[k] = fadd(acc[k], mont_mul(coefficient, cp[k * num_terms + term]));
        }
        for (int k = 0; k < num_tables; k++) sums[4 * threadIdx.x + k] = acc[k];
        __syncthreads();
        if (threadIdx.x % 32 == 0) {
            for (int k = 0; k < num_tables; k++) {
                u64 sum = 0;
                for (int t = 0; t < 32; t++) sum = fadd(sum, sums[4 * (threadIdx.x + t) + k]);
                warp_sums[4 * (threadIdx.x / 32) + k] = sum;
            }
        }
        __syncthreads();
        if (threadIdx.x < num_tables) {
            u64 sum = 0;
            for (int w = 0; w < 8; w++) sum = fadd(sum, warp_sums[4 * w + threadIdx.x]);
            u64 j = log_len ? __brevll(position) >> (64 - log_len) : 0;
            out[threadIdx.x * ncols * len + (c << log_len) + j] = sum;
        }
        __syncthreads();
    }
}

// Like `k_reduce_short_coalesced`, for runs of at least 32 coefficients: a
// warp works on one run, each thread on every 32nd coefficient, and adds up
// its threads' sums without leaving its registers.
template <int num_tables>
__global__ void k_reduce_short_by_warp(const u64 *coefs, u64 ncols, int log_n, int log_len,
                                       const u64 *cp, u64 *out) {
    u64 len = 1ull << log_len;
    u64 num_terms = 1ull << (log_n - log_len);
    u64 run_index = ((u64)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (run_index >= ncols * len) return;
    int lane = threadIdx.x % 32;
    u64 c = run_index >> log_len, position = run_index & (len - 1);
    const u64 *run = coefs + (c << log_n) + (position << (log_n - log_len));
    u64 acc[num_tables];
    for (int k = 0; k < num_tables; k++) acc[k] = 0;
    for (u64 term = lane; term < num_terms; term += 32) {
        u64 coefficient = run[term];
        for (int k = 0; k < num_tables; k++)
            acc[k] = fadd(acc[k], mont_mul(coefficient, cp[k * num_terms + term]));
    }
    for (int k = 0; k < num_tables; k++) {
        for (int distance = 16; distance > 0; distance /= 2)
            acc[k] = fadd(acc[k], __shfl_xor_sync(0xffffffff, acc[k], distance));
    }
    if (lane < num_tables) {
        u64 j = log_len ? __brevll(position) >> (64 - log_len) : 0;
        // every lane has every sum
        u64 sum = 0;
        for (int k = 0; k < num_tables; k++) sum = lane == k ? acc[k] : sum;
        out[lane * ncols * len + (c << log_len) + j] = sum;
    }
}

// out[k] = digests[idx[k]], for digests of 5 elements each.
__global__ void k_gather_digests(const u64 *digests, const u64 *idx, u64 count, u64 *out) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count * 5) return;
    out[t] = digests[idx[t / 5] * 5 + t % 5];
}

// Coefficients of a polynomial over the extension field, in natural order,
// to three base field columns in bit-reversed order.
__global__ void k_scatter_poly(const u64 *in, u64 len, u64 *out, int log_n) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 3 * len) return;
    u64 i = t / 3, k = t % 3;
    u64 p = log_n ? __brevll(i) >> (64 - log_n) : 0;
    out[(k << log_n) + p] = in[t];
}

static const u64 MONT_ONE = 0xFFFFFFFFull;

__device__ __forceinline__ u64 fpow(u64 base, u64 exponent) {
    u64 r = MONT_ONE;
    for (int bit = 63; bit >= 0; bit--) {
        r = mont_mul(r, r);
        if ((exponent >> bit) & 1) r = mont_mul(r, base);
    }
    return r;
}
__device__ __forceinline__ u64 finv(u64 x) { return fpow(x, P - 2); }

// out[i] = scale · base^i
__global__ void k_powers(u64 *out, u64 len, u64 base, u64 scale) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    out[i] = mont_mul(scale, fpow(base, i));
}

// out[p] = z^i for an extension field element `z`, where `i` is `p` with its
// `log_n` bits reversed.
__global__ void k_xpowers_bitrev(u64 *out, int log_n, u64 z0, u64 z1, u64 z2) {
    u64 p = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= (1ull << log_n)) return;
    // Bit `k` of `p` is bit `log_n - 1 - k` of the exponent: scanning `p`
    // from its lowest bit is square-and-multiply from the exponent's highest.
    X z = X{z0, z1, z2};
    X r = X{MONT_ONE, 0, 0};
    for (int k = 0; k < log_n; k++) {
        r = r * r;
        if ((p >> k) & 1) r = r * z;
    }
    out[3 * p] = r.c0;
    out[3 * p + 1] = r.c1;
    out[3 * p + 2] = r.c2;
}

// The inverse in F_p[x] / (x^3 - x + 1): the first column of the inverse of
// the matrix of the multiplication by `a`.
__device__ __forceinline__ X xinv(X a) {
    u64 m00 = a.c0, m01 = fsub(0, a.c2), m02 = fsub(0, a.c1);
    u64 m10 = a.c1, m11 = fadd(a.c0, a.c2), m12 = fsub(a.c1, a.c2);
    u64 m20 = a.c2, m21 = a.c1, m22 = m11;
    u64 c00 = fsub(mont_mul(m11, m22), mont_mul(m12, m21));
    u64 c01 = fsub(mont_mul(m12, m20), mont_mul(m10, m22));
    u64 c02 = fsub(mont_mul(m10, m21), mont_mul(m11, m20));
    u64 det = fadd(fadd(mont_mul(m00, c00), mont_mul(m01, c01)), mont_mul(m02, c02));
    u64 det_inv = finv(det);
    return X{mont_mul(c00, det_inv), mont_mul(c01, det_inv), mont_mul(c02, det_inv)};
}

__device__ __forceinline__ X ldcw(const u64 *cols, u64 n, u64 i) {
    return X{cols[i], cols[n + i], cols[2 * n + i]};
}

// The combination codeword of DEEP-updated codewords: the sum over the
// components of (codeword[i] - value) · weight / (x_i - point). A component
// is 10 words: index of its codeword, point, value, weight.
__global__ void k_deep(const u64 *cws, int log_n, u64 offset, u64 generator, const u64 *comps,
                       int num_comps, u64 *out) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 n = 1ull << log_n;
    if (i >= n) return;
    B x = B{mont_mul(offset, fpow(generator, i))};
    X acc = X::zero();
    for (int k = 0; k < num_comps; k++) {
        const u64 *comp = comps + 10 * k;
        X point = X{comp[1], comp[2], comp[3]};
        X value = X{comp[4], comp[5], comp[6]};
        X weight = X{comp[7], comp[8], comp[9]};
        X codeword = ldcw(cws + 3 * comp[0] * n, n, i);
        acc = acc + (codeword - value) * weight * xinv(x - point);
    }
    out[i] = acc.c0;
    out[n + i] = acc.c1;
    out[2 * n + i] = acc.c2;
}

// The leafs of FRI's Merkle trees are the codeword's elements, not hashed.
__global__ void k_xfe_leafs(const u64 *cw, u64 n, u64 *leafs) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u64 *leaf = leafs + 5 * i;
    leaf[0] = cw[i];
    leaf[1] = cw[n + i];
    leaf[2] = cw[2 * n + i];
    leaf[3] = 0;
    leaf[4] = 0;
}

// FRI's split-and-fold of a codeword of length `n` over the domain with the
// given inverse offset and inverse generator.
__global__ void k_fri_fold(const u64 *cw, u64 n, u64 offset_inv, u64 generator_inv, const u64 *ch,
                           u64 two_inv, u64 *out) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 half = n / 2;
    if (i >= half) return;
    B point_inv = B{mont_mul(offset_inv, fpow(generator_inv, i))};
    X scaled = X{ch[0], ch[1], ch[2]} * point_inv;
    X one = X{MONT_ONE, 0, 0};
    X left = (one + scaled) * ldcw(cw, n, i);
    X right = (one - scaled) * ldcw(cw, n, half + i);
    X folded = (left + right) * B{two_inv};
    out[i] = folded.c0;
    out[half + i] = folded.c1;
    out[2 * half + i] = folded.c2;
}

// ---- tape machine ----------------------------------------------------------
//
// Evaluates a tape (see build_tape.rs) for every row: a linear program whose
// values live in a small per-thread memory. An operation is one word: opcode,
// destination, and two arguments, 16 bits each, lowest bits first.
//
// A loop over a tape is several times faster than the same computation as
// straight-line code, which is far too long for the instruction cache.
//
// tape_sizes.cuh, which the build script generates, has the sizes of the
// machines' memories.
#include "tape_sizes.cuh"

// An extension field element whose words are `stride` apart.
__device__ __forceinline__ X ldm(const u64 *m, u64 stride) {
    return X{m[0], m[stride], m[2 * stride]};
}
__device__ __forceinline__ void stm(u64 *m, u32 d, X v) {
    m[d] = v.c0;
    m[d + 1] = v.c1;
    m[d + 2] = v.c2;
}

// The operations that all tapes have. `TAPE_RUN` executes one operation.
//
// The results of the previous two operations are kept in the registers
// `last` and `before_last`. The flags say which operands are one of them,
// and whether the result has to go to memory at all: most results are only
// used by the next operations.
#define TAPE_RUN(body) \
    { \
        body; \
    } \
    break;
// Fetches and decodes the next operation.
#define TAPE_FETCH \
    u64 op = tape[pc++]; \
    u32 code = op & 0xFF; \
    int a_register = (op & 0x100) ? 1 : (op & 0x800) ? 2 : 0; \
    int b_register = (op & 0x200) ? 1 : (op & 0x1000) ? 2 : 0; \
    bool to_memory = op & 0x400; \
    u32 d = (op >> 16) & 0xFFFF, a = (op >> 32) & 0xFFFF, b = op >> 48;
// Where an operand that is not in a register is: in the constants, among
// the challenges, in a table, or in the thread's memory. A table operand
// says which table and row it is in, see build_tape.rs; the words of an
// element of the auxiliary table are a column apart.
#define TAPE_TABLE_OPERAND(x) \
    ((((x) & 0x1000) ? aux + 3 * (u64)((x) & 0x7FF) * n : main + (u64)((x) & 0x7FF) * n) + \
     (((x) & 0x800) ? rn : r))
#define TAPE_OPERAND(x) \
    (((x) & 0x8000)   ? consts + ((x) & 0x3FFF) \
     : ((x) & 0x4000) ? chal + ((x) & 0x3FFF) \
     : ((x) & 0x2000) ? TAPE_TABLE_OPERAND(x) \
                      : m + (x))
#define TAPE_STRIDE(x) ((((x) & 0xF000) == 0x3000) ? n : 1)
#define TAPE_BA (a_register == 1 ? last.c0 : a_register == 2 ? before_last.c0 : *TAPE_OPERAND(a))
#define TAPE_BB (b_register == 1 ? last.c0 : b_register == 2 ? before_last.c0 : *TAPE_OPERAND(b))
#define TAPE_XA \
    (a_register == 1 ? last : a_register == 2 ? before_last : ldm(TAPE_OPERAND(a), TAPE_STRIDE(a)))
#define TAPE_XB \
    (b_register == 1 ? last : b_register == 2 ? before_last : ldm(TAPE_OPERAND(b), TAPE_STRIDE(b)))
#define TAPE_SET_B(expression) \
    { \
        u64 value = (expression); \
        before_last = last; \
        last.c0 = value; \
        if (to_memory) m[d] = value; \
    }
#define TAPE_SET_X(expression) \
    { \
        X value = (expression); \
        before_last = last; \
        last = value; \
        if (to_memory) stm(m, d, value); \
    }
#define TAPE_COMMON_OPS \
        case 0: TAPE_RUN(TAPE_SET_B(main[(u64)a * n + r])) \
        case 1: TAPE_RUN(TAPE_SET_B(main[(u64)a * n + rn])) \
        case 2: TAPE_RUN(TAPE_SET_X(ldx(aux, a, n, r))) \
        case 3: TAPE_RUN(TAPE_SET_X(ldx(aux, a, n, rn))) \
        case 4: TAPE_RUN(TAPE_SET_X(ldw(chal, a))) \
        case 5: TAPE_RUN(TAPE_SET_B(consts[a])) \
        case 6: TAPE_RUN(TAPE_SET_X((X{consts[a], consts[a + 1], consts[a + 2]}))) \
        case 7: TAPE_RUN(TAPE_SET_B(fadd(TAPE_BA, TAPE_BB))) \
        case 8: TAPE_RUN(TAPE_SET_B(fsub(TAPE_BA, TAPE_BB))) \
        case 9: TAPE_RUN(TAPE_SET_B(mont_mul(TAPE_BA, TAPE_BB))) \
        case 10: TAPE_RUN(TAPE_SET_B(fsub(0, TAPE_BA))) \
        case 11: TAPE_RUN(TAPE_SET_X(TAPE_XA + TAPE_XB)) \
        case 12: TAPE_RUN(TAPE_SET_X(TAPE_XA - TAPE_XB)) \
        case 13: TAPE_RUN(TAPE_SET_X(TAPE_XA * TAPE_XB)) \
        case 14: TAPE_RUN(TAPE_SET_X(-TAPE_XA)) \
        case 15: TAPE_RUN(TAPE_SET_X(TAPE_XA + B{TAPE_BB})) \
        case 16: TAPE_RUN(TAPE_SET_X(TAPE_XA - B{TAPE_BB})) \
        case 17: TAPE_RUN(TAPE_SET_X(B{TAPE_BA} - TAPE_XB)) \
        case 18: TAPE_RUN(TAPE_SET_X(TAPE_XA * B{TAPE_BB}))

// The combined quotient value of every row of a coset of the trace domain:
// the inner products of the four constraint sections with their weights,
// each divided by its zerofier.
//
// `tw[i]` is the trace domain's generator to the `i`, for the first half of
// the domain; `cons_zinv` is the inverse of the consistency zerofier, which
// is constant on the coset; `omega_inv` is the inverse of the generator.
// The value of row `r` goes to slot `r * out_stride + out_offset` of three
// columns of `n * out_stride` base field elements.
//
// Every constraint belongs to one of four classes, see `coset_class` in
// build.rs. The part of the value that is due to the constraints of class
// `i` also goes to row `r` of the three columns `out_classes.columns[i]`,
// unless that is null.
struct ClassOutputs {
    u64 *columns[3];
};
__device__ __forceinline__ void store_row(u64 *columns, u64 n, u64 r, X value) {
    if (!columns) return;
    columns[r] = value.c0;
    columns[n + r] = value.c1;
    columns[2 * n + r] = value.c2;
}
__global__ void k_air_tape(const u64 *main, const u64 *aux, u64 n, u64 unit_distance,
                           const u64 *chal, const u64 *wt, const u64 *tape, u32 tape_len,
                           const u64 *consts, u64 coset_offset, const u64 *tw, u64 cons_zinv,
                           u64 omega_inv, u64 *out, u64 out_stride, u64 out_offset,
                           ClassOutputs out_classes) {
    u64 r = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    u64 rn = r + unit_distance;
    if (rn >= n) rn -= n;

    // the zerofiers' inverses in this row's point
    u64 half = n / 2;
    u64 generator_power = r < half ? tw[r] : fsub(0, tw[r - half]);
    u64 x = mont_mul(coset_offset, generator_power);
    u64 x_minus_last = fsub(x, omega_inv);
    u64 zinv[4];
    zinv[0] = finv(fsub(x, MONT_ONE));
    zinv[1] = cons_zinv;
    zinv[2] = mont_mul(x_minus_last, cons_zinv);
    zinv[3] = finv(x_minus_last);

    u64 m[AIR_TAPE_NUM_WORDS];
    X last = X::zero(), before_last = X::zero();
    // The classes' sums, and their sums over the sections so far. They are
    // variables of their own: an array that is indexed by an operation's
    // class would live in memory.
    X quotient_0 = X::zero(), quotient_1 = X::zero(), quotient_2 = X::zero(),
      quotient_3 = X::zero();
    X acc_0 = X::zero(), acc_1 = X::zero(), acc_2 = X::zero(), acc_3 = X::zero();
#define TAPE_ACCUMULATE(term) \
    { \
        X product = ldw(wt, b & 0xFFF) * (term); \
        switch (b >> 12) { \
        case 0: acc_0 = acc_0 + product; break; \
        case 1: acc_1 = acc_1 + product; break; \
        case 2: acc_2 = acc_2 + product; break; \
        default: acc_3 = acc_3 + product; break; \
        } \
    }
    u32 pc = 0;
    while (pc < tape_len) {
        TAPE_FETCH
        switch (code) {
        TAPE_COMMON_OPS
        case 19: TAPE_RUN(TAPE_ACCUMULATE(B{TAPE_BA}))
        case 20: TAPE_RUN(TAPE_ACCUMULATE(TAPE_XA))
        case 21:
            TAPE_RUN(B zerofier_inverse = B{zinv[a]};
                     quotient_0 = quotient_0 + acc_0 * zerofier_inverse;
                     quotient_1 = quotient_1 + acc_1 * zerofier_inverse;
                     quotient_2 = quotient_2 + acc_2 * zerofier_inverse;
                     quotient_3 = quotient_3 + acc_3 * zerofier_inverse;
                     acc_0 = acc_1 = acc_2 = acc_3 = X::zero())
        default: break;
        }
    }
    X quotient = quotient_0 + quotient_1 + quotient_2 + quotient_3;
    u64 slot = r * out_stride + out_offset;
    u64 out_len = n * out_stride;
    out[slot] = quotient.c0;
    out[out_len + slot] = quotient.c1;
    out[2 * out_len + slot] = quotient.c2;
    store_row(out_classes.columns[0], n, r, quotient_0);
    store_row(out_classes.columns[1], n, r, quotient_1);
    store_row(out_classes.columns[2], n, r, quotient_2);
}

// Fills columns that are derived from other columns of the same row, or of
// the same and the next row: `main` and `aux` are tables of trace values, and
// the tape's store operations write to `main` if `aux_out` is null, and to
// `aux_out` otherwise. Rules that look at the next row do not apply to the
// last row, where the derived columns are zero.
__global__ void k_fill_tape(u64 *main, const u64 *aux, u64 *aux_out, u64 n, const u64 *chal,
                            const u64 *tape, u32 tape_len, const u64 *consts, int is_dual_row) {
    u64 r = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    u64 rn = r + 1 < n ? r + 1 : 0;
    bool is_inapplicable = is_dual_row && r == n - 1;

    u64 m[FILL_TAPE_NUM_WORDS];
    X last = X::zero(), before_last = X::zero();
    u32 pc = 0;
    while (pc < tape_len) {
        TAPE_FETCH
        switch (code) {
        TAPE_COMMON_OPS
        case 22: TAPE_RUN(main[(u64)b * n + r] = is_inapplicable ? 0 : TAPE_BA)
        case 23:
            TAPE_RUN(X value = TAPE_XA;
                     aux_out[3 * (u64)b * n + r] = is_inapplicable ? 0 : value.c0;
                     aux_out[(3 * (u64)b + 1) * n + r] = is_inapplicable ? 0 : value.c1;
                     aux_out[(3 * (u64)b + 2) * n + r] = is_inapplicable ? 0 : value.c2)
        case 24:
            TAPE_RUN(aux_out[3 * (u64)b * n + r] = is_inapplicable ? 0 : TAPE_BA;
                     aux_out[(3 * (u64)b + 1) * n + r] = 0;
                     aux_out[(3 * (u64)b + 2) * n + r] = 0)
        default: break;
        }
    }
}

// data[c][p] *= factor · base^i, where `i` is `p` with its bits reversed.
__global__ void k_scale_powers_bitrev(u64 *data, u64 ncols, int log_n, u64 base, u64 factor) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 n = 1ull << log_n;
    if (t >= ncols * n) return;
    u64 i = log_n ? __brevll(t & (n - 1)) >> (64 - log_n) : 0;
    data[t] = mont_mul(data[t], mont_mul(factor, fpow(base, i)));
}

// Splits polynomials into segments: coefficient `i` of segment `j` is
// coefficient `j + num_segments · i` of the source, or zero beyond its end.
// Source and segments are columns of coefficients in bit-reversed order, of
// lengths 2^log_n and 2^log_l; every source column gives `num_segments`
// neighboring columns per segment: segment `j` of column `c` is column
// `j * ncols + c`.
__global__ void k_split_segments(const u64 *src, u64 ncols, int log_n, u64 *dst, int log_l,
                                 u64 num_segments) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 l = 1ull << log_l;
    if (t >= num_segments * ncols * l) return;
    u64 p = t & (l - 1), column = t >> log_l;
    u64 c = column % ncols, j = column / ncols;
    u64 i = log_l ? __brevll(p) >> (64 - log_l) : 0;
    u64 source_index = j + num_segments * i;
    u64 value = 0;
    if (source_index < (1ull << log_n))
        value = src[(c << log_n) + (log_n ? __brevll(source_index) >> (64 - log_n) : 0)];
    dst[t] = value;
}

// dst[positions[k]] += values[k]
__global__ void k_poke_add(u64 *dst, const u64 *positions, const u64 *values, u64 count) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    dst[positions[t]] = fadd(dst[positions[t]], values[t]);
}

// segment[c][p] += next[c][p] · factor · base^i, where `i` is `p` with its
// bits reversed: the randomization of a quotient segment with the next one.
__global__ void k_add_scaled_powers_bitrev(u64 *segment, const u64 *next, u64 ncols, int log_l,
                                           u64 base, u64 factor) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 l = 1ull << log_l;
    if (t >= ncols * l) return;
    u64 i = log_l ? __brevll(t & (l - 1)) >> (64 - log_l) : 0;
    segment[t] = fadd(segment[t], mont_mul(next[t], mont_mul(factor, fpow(base, i))));
}

// Zero-extends polynomials from 2^log_l to 2^log_n coefficients, both in
// bit-reversed order: position `p` becomes `p << (log_n - log_l)`.
__global__ void k_spread(const u64 *src, u64 *dst, u64 ncols, int log_l, int log_n) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 n = 1ull << log_n;
    if (t >= ncols * n) return;
    u64 p = t & (n - 1), c = t >> log_n;
    int shift = log_n - log_l;
    dst[t] = (p & ((1ull << shift) - 1)) ? 0 : src[(c << log_l) + (p >> shift)];
}

// out[k][p] = coefficient k of Σ_c wts[c] · coefs[c][p], for extension field
// elements `wts[c]`: the result is three columns, in the order of the input.
__global__ void k_weighted_sum_columns(const u64 *coefs, u64 ncols, u64 n, const u64 *wts, u64 *out) {
    u64 p = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    X acc = X::zero();
    for (u64 c = 0; c < ncols; c++) acc = acc + ldw(wts, c) * B{coefs[c * n + p]};
    out[p] = acc.c0;
    out[n + p] = acc.c1;
    out[2 * n + p] = acc.c2;
}

// The values of all columns' polynomials in a few points of several cosets
// of the trace domain, without evaluating them on entire cosets.
//
// Let a coset's offset be γ and its points γ·ω^k. A column's coefficients
// are in bit-reversed order, so the 32 coefficients of block `t` belong to the
// powers x^(e + (n/32)·j) for j < 32, where `e` is `t` with its bits reversed.
// With y = x^(n/32), the block contributes x^e · g_t(y) for the polynomial
// g_t that has the block's coefficients. In the coset's points, y only
// takes the 32 values γ^(n/32)·ω_32^r: one small transform per block and
// coset gives g_t in all of them. What remains per point is one
// multiplication per block. All cosets are handled in one pass over the
// coefficients.
//
// `twiddles[32·s + m/2 - 1 + i]` is the factor of butterfly `i` of the layer
// with blocks of `m` elements of the small transform for coset `s`:
// γ^(n/m)·ω_m^i, which takes care of the scaling by the powers of γ^(n/32),
// as in `k_scaled_twiddles`; the points are sorted by coset, and those
// of coset `s` are `starts[s]` to `starts[s + 1] - 1`; `weights[p][t]` is
// point `p` to the power of the bit-reversed `t`; `residues[p]` is `k mod 32`
// of point `p`.
//
// A block of 128 threads works on `tiles_per_group` tiles of 128 blocks of
// one column: it copies a tile to shared memory, which makes for coalesced
// reads, and every thread then handles one block, which makes the reads of
// the weights coalesced, too. Thread `i` of group `g` of column `c` writes
// the sum of its blocks' contributions to
// out[((c * num_groups + g) * 128 + i) * num_points + p].
#define SPARSE_MAX_POINTS 128
#define SPARSE_TILE_BLOCKS 128
__global__ void k_sparse_eval(const u64 *coefs, u64 ncols, int log_n, int num_cosets,
                              const u64 *twiddles, const u64 *weights,
                              const u32 *residues, const u32 *starts, int num_points,
                              u64 tiles_per_group, u64 num_groups, u64 *out) {
    const int R = 5;
    __shared__ u64 tile[SPARSE_TILE_BLOCKS << R];
    u64 num_blocks = 1ull << (log_n - R);
    u64 c = blockIdx.x / num_groups, group = blockIdx.x % num_groups;
    u64 acc[SPARSE_MAX_POINTS];
    for (int p = 0; p < num_points; p++) acc[p] = 0;
    for (u64 tile_index = 0; tile_index < tiles_per_group; tile_index++) {
        u64 first_block = (group * tiles_per_group + tile_index) * SPARSE_TILE_BLOCKS;
        const u64 *in = coefs + (c << log_n) + (first_block << R);
        u64 num_elements = num_blocks > first_block ? (num_blocks - first_block) << R : 0;
        for (u64 e = threadIdx.x; e < (SPARSE_TILE_BLOCKS << R); e += blockDim.x)
            tile[e] = e < num_elements ? in[e] : 0;
        __syncthreads();
        u64 block = first_block + threadIdx.x;
        if (block < num_blocks) {
            u64 coefficients[1 << R];
            for (int i = 0; i < (1 << R); i++) coefficients[i] = tile[(threadIdx.x << R) + i];
            for (int coset = 0; coset < num_cosets; coset++) {
                int first = starts[coset], end = starts[coset + 1];
                if (first == end) continue;
                u64 v[1 << R];
                for (int i = 0; i < (1 << R); i++) v[i] = coefficients[i];
                const u64 *coset_twiddles = twiddles + (coset << R);
                for (int l = 0; l < R; l++) {
                    int L = 2 << l, half = L >> 1;
                    for (int s = 0; s < (1 << R); s += L) {
                        for (int i = 0; i < half; i++) {
                            u64 u = v[s + i];
                            u64 w = mont_mul(v[s + i + half], coset_twiddles[half - 1 + i]);
                            v[s + i] = fadd(u, w);
                            v[s + i + half] = fsub(u, w);
                        }
                    }
                }
                for (int p = first; p < end; p++)
                    acc[p] = fadd(acc[p], mont_mul(v[residues[p]],
                                                   weights[(u64)p * num_blocks + block]));
            }
        }
        __syncthreads();
    }
    u64 slot = (blockIdx.x * SPARSE_TILE_BLOCKS + threadIdx.x) * num_points;
    for (int p = 0; p < num_points; p++) out[slot + p] = acc[p];
}

// out[c * num_points + p] = Σ_chunk partials[(c * num_chunks + chunk) * num_points + p]
__global__ void k_sum_chunks(const u64 *partials, u64 ncols, u64 num_chunks, int num_points,
                             u64 *out) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncols * num_points) return;
    u64 c = i / num_points, p = i % num_points;
    u64 acc = 0;
    for (u64 chunk = 0; chunk < num_chunks; chunk++)
        acc = fadd(acc, partials[(c * num_chunks + chunk) * num_points + p]);
    out[i] = acc;
}

// dst[k][i * stride + offset] += src[k][i] for three columns: `src` has `len`
// rows, `dst` has `dst_len`.
__global__ void k_add_columns(u64 *dst, u64 dst_len, const u64 *src, u64 len, u64 stride,
                              u64 offset) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 3 * len) return;
    u64 k = t / len, i = t % len;
    u64 *d = dst + k * dst_len + i * stride + offset;
    *d = fadd(*d, src[t]);
}

// dst[i] = factor · src[i], plus what `dst[i]` was unless `overwrites`
__global__ void k_add_scaled(u64 *dst, const u64 *src, u64 count, u64 factor, int overwrites) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    u64 product = mont_mul(src[t], factor);
    dst[t] = overwrites ? product : fadd(dst[t], product);
}

// The linear combination of the trace-randomized columns of two tables, as a
// polynomial with 2n coefficients in bit-reversed order, from the weighted
// sums of the tables' interpolants (`sums_*`, n coefficients in bit-reversed
// order) and of their trace randomizers (`rand_*`, n coefficients in natural
// order), all as three columns:
//
//   interpolants + (x^n - 1) · randomizers
//
// Coefficient `j < n` is at position `2q` and coefficient `n + j` at position
// `2q + 1`, where `q` is `j` with its bits reversed.
__global__ void k_combine_randomized(const u64 *sums_0, const u64 *sums_1, const u64 *rand_0,
                                     const u64 *rand_1, int log_n, u64 *out) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 n = 1ull << log_n;
    if (t >= 3 * n) return;
    u64 k = t >> log_n, q = t & (n - 1);
    u64 j = log_n ? __brevll(q) >> (64 - log_n) : 0;
    u64 randomizer = fadd(rand_0[k * n + j], rand_1[k * n + j]);
    u64 *o = out + k * 2 * n + 2 * q;
    o[0] = fsub(fadd(sums_0[t], sums_1[t]), randomizer);
    o[1] = randomizer;
}

#include "extension.cuh"

#include "tables.cuh"
#include "bezout.cuh"

// Row `rows[k]` of a column-major table, for all `k`, row-major.
__global__ void k_gather_rows(const u64 *table, u64 ncols, u64 n, const u64 *rows, u64 num_rows,
                              u64 *out) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= num_rows * ncols) return;
    u64 k = t / ncols, c = t % ncols;
    out[t] = table[c * n + rows[k]];
}

__global__ void k_bitrev(const u64 *in, u64 *out, u64 ncols, int log_n) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 n = 1ull << log_n;
    if (t >= ncols * n) return;
    u64 col = t >> log_n, i = t & (n - 1);
    u64 r = __brevll(i) >> (64 - log_n);
    out[col * n + r] = in[t];
}

template <int R>
static void ntt_dit_pass(const u64 *src, u64 *data, u64 ncols, int log_n, int lm, const u64 *tw,
                         const u64 *lo, const u64 *hi) {
    unsigned g = grid(ncols * ((1ull << log_n) >> R));
    k_ntt_dit_pass<R><<<g, 256>>>(src, data, ncols, log_n, lm, tw, lo, hi);
}

// The twiddle factors for evaluating on the coset with the given offset
// without scaling the coefficients first: the butterflies of the layer with
// blocks of m elements multiply by offset^(n/m) · ω_m^k for k < m/2, where
// the unscaled transform multiplies by ω_m^k. The layer's factors start at
// index m/2 - 1; `tw[i]` is ω_n^i.
//
// `scales.of_layer[l]` is offset^(n / 2^(l+1)).
struct LayerScales {
    u64 of_layer[64];
};
__global__ void k_scaled_twiddles(u64 *out, int log_n, const u64 *tw, LayerScales scales) {
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 n = 1ull << log_n;
    if (e + 1 >= n) return;
    int layer = 63 - __clzll(e + 1);
    u64 k = e + 1 - (1ull << layer);
    out[e] = mont_mul(scales.of_layer[layer], tw[k << (log_n - layer - 1)]);
}

// The powers of the root of unity of order 2^LOG_ROOTS_ORDER, and of its
// inverse, below half the order; see `smem_stage`. Set by `gpu_set_roots`.
static u64 *g_roots = nullptr, *g_inverse_roots = nullptr;

// The roots for a pass over `K` layers that ends with blocks of 2^lm
// elements, or null if the pass reads all of its twiddle factors from their
// table: that is cheaper as long as there are few of them.
static const u64 *factored_twiddle_roots(const u64 *roots, int lm, int K) {
    const int MIN_LOG_DISTANCE = 10;
    return lm - K >= MIN_LOG_DISTANCE && K <= 12 ? roots : nullptr;
}

// R layers of the shared-memory NTT, from local layer `la` on, for one set of
// 2^R elements, which are 2^la apart in their group. Like `k_ntt_dit_pass`,
// with shared memory in place of global memory.
//
// The twiddle factor of butterfly `pos` of a layer is that of butterfly
// `pos mod q` times a root of unity of low order, where `q` is how far the
// group's elements are apart. With `roots`, the stage multiplies the two,
// once per layer and twiddle factor it needs: it then reads the first `q`
// factors of a layer only, not all of them, which are as many as a column
// has elements for a transform's last layers, and take up cache accordingly.
// `roots[i]` is the `i`-th power of the root of unity of order
// 2^LOG_ROOTS_ORDER.
#define LOG_ROOTS_ORDER 12
template <int R>
__device__ __forceinline__ void smem_stage(u64 *sm, int task, int la, int K, int log_g, u64 q,
                                           u64 j0, int log_n, int lm, const u64 *tw,
                                           bool contiguous = false,
                                           const u64 *roots = nullptr) {
    int g = task & ((1 << log_g) - 1);
    int r = task >> log_g;
    int qs = 1 << la;
    int jl = r & (qs - 1);
    int base = ((r >> la) << (la + R)) + jl;
    u64 v[1 << R];
    for (int k = 0; k < (1 << R); k++) v[k] = sm[((base + k * qs) << log_g) + g];
    for (int l = 0; l < R; l++) {
        int L = 2 << l, half = L >> 1;
        // the twiddles of the layer with blocks of 2^b elements start at
        // index 2^(b-1) - 1
        u64 first_twiddle = (1ull << (lm - K + la + l)) - 1;
        u64 low = j0 + (contiguous ? 0 : g);
        u64 low_twiddle = roots ? tw[first_twiddle + low] : 0;
        for (int i = 0; i < half; i++) {
            u64 twiddle;
            if (roots) {
                // the root of unity of order 2^(la+l+1), to the `jl + i·qs`
                int root_index = (jl + i * qs) << (LOG_ROOTS_ORDER - (la + l + 1));
                twiddle = mont_mul(low_twiddle, roots[root_index]);
            } else {
                twiddle = tw[first_twiddle + (u64)(jl + i * qs) * q + low];
            }
            for (int s = 0; s < (1 << R); s += L) {
                u64 u = v[s + i];
                u64 w = mont_mul(v[s + i + half], twiddle);
                v[s + i] = fadd(u, w);
                v[s + i + half] = fsub(u, w);
            }
        }
    }
    for (int k = 0; k < (1 << R); k++) sm[((base + k * qs) << log_g) + g] = v[k];
}

// Like `k_ntt_dit_pass`, but for K layers at once, in shared memory, and with
// twiddle factors that are scaled such that the evaluations are those on a
// coset; see `k_scaled_twiddles`. A block
// of threads transforms G groups of 2^K elements each. The elements of a group
// are 2^(lm-K) apart; the G groups are neighbors, which makes for contiguous
// runs of G elements in global memory. The layers are done in two stages of
// RA and K - RA layers, each of which keeps its elements in registers.
template <int RA, int RB>
__global__ void k_ntt_dit_smem(const u64 *src, u64 *data, u64 ncols, int log_n, int lm, int log_g,
                               const u64 *tw, const u64 *roots) {
    extern __shared__ u64 sm[];
    const int K = RA + RB;
    const u64 n = 1ull << log_n;
    const int G = 1 << log_g;
    const u64 q = 1ull << (lm - K);
    const u64 per_col = n >> (K + log_g);
    const int total = (1 << K) << log_g;
    // The first pass's groups are runs of neighboring elements: a block
    // then works on G runs that follow each other.
    const bool contiguous = lm == K && log_g > 0;
    u64 col = blockIdx.x / per_col, idx = blockIdx.x % per_col;
    u64 j0 = contiguous ? 0 : (idx & ((q >> log_g) - 1)) << log_g;
    u64 block = contiguous ? 0 : idx >> (lm - K - log_g);
    u64 first = contiguous ? col * n + (idx << (K + log_g)) : col * n + (block << lm) + j0;
    if (contiguous) {
        for (int e = threadIdx.x; e < total; e += blockDim.x)
            sm[((e & ((1 << K) - 1)) << log_g) + (e >> K)] = src[first + e];
    } else {
        for (int e = threadIdx.x; e < total; e += blockDim.x) {
            u64 i = e >> log_g, g = e & (G - 1);
            sm[e] = src[first + i * q + g];
        }
    }
    __syncthreads();
    for (int task = threadIdx.x; task < (total >> RA); task += blockDim.x)
        smem_stage<RA>(sm, task, 0, K, log_g, q, j0, log_n, lm, tw, contiguous, roots);
    __syncthreads();
    if (RB > 0) {
        for (int task = threadIdx.x; task < (total >> RB); task += blockDim.x)
            smem_stage<RB>(sm, task, RA, K, log_g, q, j0, log_n, lm, tw, contiguous, roots);
        __syncthreads();
    }
    if (contiguous) {
        for (int e = threadIdx.x; e < total; e += blockDim.x)
            data[first + e] = sm[((e & ((1 << K) - 1)) << log_g) + (e >> K)];
    } else {
        for (int e = threadIdx.x; e < total; e += blockDim.x) {
            u64 i = e >> log_g, g = e & (G - 1);
            data[first + i * q + g] = sm[e];
        }
    }
}

template <int RA, int RB>
static void ntt_dit_smem(const u64 *src, u64 *data, u64 ncols, int log_n, int lm, int log_g,
                         const u64 *tw, cudaStream_t stream) {
    static bool attribute_is_set = false;
    if (!attribute_is_set) {
        CHK(cudaFuncSetAttribute(k_ntt_dit_smem<RA, RB>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, 64 << 10));
        attribute_is_set = true;
    }
    int total = (1 << (RA + RB)) << log_g;
    int tasks = total >> (RB > 0 && RB < RA ? RB : RA);
    unsigned threads = tasks >= 256 ? 256 : tasks >= 64 ? 64 : 32;
    u64 blocks = ncols * ((1ull << log_n) >> (RA + RB + log_g));
    k_ntt_dit_smem<RA, RB><<<(unsigned)blocks, threads, (size_t)total * 8, stream>>>(
        src, data, ncols, log_n, lm, log_g, tw, factored_twiddle_roots(g_roots, lm, RA + RB));
}

// The first pass of `k_ntt_dit_smem`, for two cosets at once: the
// coefficients are read once. The first K = RA + RB layers work on runs of
// 2^K neighboring elements.
//
// The coefficients may include a multiple of the trace randomizers, see
// `k_add_randomizers`, that only suits the first coset. For the second
// coset, `delta` times the randomizers is added; they come in up to two
// runs of columns.
struct RandomizerRun {
    // the coefficients of the run's columns, one column after the other
    const u64 *coefficients;
    // the first column, the number of columns, and the number of
    // coefficients per column
    u64 first, ncols, len;
};
template <int RA, int RB>
__global__ void k_ntt_dit_first_pass_twice(const u64 *src, u64 *data_a, u64 *data_b, int log_n,
                                           const u64 *tw_a, const u64 *tw_b, RandomizerRun run_0,
                                           RandomizerRun run_1, u64 delta) {
    extern __shared__ u64 sm[];
    const int K = RA + RB;
    const int total = 1 << K;
    const u64 first = (u64)blockIdx.x << K;
    const u64 col = first >> log_n;
    const u64 run = (first & ((1ull << log_n) - 1)) >> K;
    // The coefficients are in bit-reversed order: element `e` of this run is
    // the coefficient with index `run_first + rev(e) · 2^(log_n-K)`.
    const u64 run_first = log_n > K ? __brevll(run) >> (64 - (log_n - K)) : 0;
    const RandomizerRun randomizers =
        col >= run_0.first && col < run_0.first + run_0.ncols ? run_0 : run_1;
    const bool has_randomizers = randomizers.len > run_first && col >= randomizers.first &&
                                 col < randomizers.first + randomizers.ncols;
    for (int e = threadIdx.x; e < total; e += blockDim.x) {
        u64 value = src[first + e];
        sm[e] = value;
        if (has_randomizers) {
            u64 i = run_first + ((u64)(__brev((u32)e) >> (32 - K)) << (log_n - K));
            if (i < randomizers.len) {
                u64 t = (col - randomizers.first) * randomizers.len + i;
                value = fadd(value, mont_mul(randomizers.coefficients[t], delta));
            }
        }
        sm[total + e] = value;
    }
    __syncthreads();
    const int tasks_a = total >> RA;
    for (int task = threadIdx.x; task < 2 * tasks_a; task += blockDim.x) {
        bool second = task >= tasks_a;
        smem_stage<RA>(sm + (second ? total : 0), second ? task - tasks_a : task, 0, K, 0, 1, 0,
                       log_n, K, second ? tw_b : tw_a);
    }
    __syncthreads();
    if (RB > 0) {
        const int tasks_b = total >> RB;
        for (int task = threadIdx.x; task < 2 * tasks_b; task += blockDim.x) {
            bool second = task >= tasks_b;
            smem_stage<RB>(sm + (second ? total : 0), second ? task - tasks_b : task, RA, K, 0, 1,
                           0, log_n, K, second ? tw_b : tw_a);
        }
        __syncthreads();
    }
    for (int e = threadIdx.x; e < total; e += blockDim.x) {
        data_a[first + e] = sm[e];
        data_b[first + e] = sm[total + e];
    }
}

template <int RA, int RB>
static void ntt_dit_first_pass_twice(const u64 *src, u64 *data_a, u64 *data_b, u64 ncols,
                                     int log_n, const u64 *tw_a, const u64 *tw_b,
                                     RandomizerRun run_0, RandomizerRun run_1, u64 delta) {
    static bool attribute_is_set = false;
    if (!attribute_is_set) {
        CHK(cudaFuncSetAttribute(k_ntt_dit_first_pass_twice<RA, RB>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, 64 << 10));
        attribute_is_set = true;
    }
    int total = 1 << (RA + RB);
    int tasks = 2 * (total >> (RB > 0 && RB < RA ? RB : RA));
    unsigned threads = tasks >= 256 ? 256 : tasks >= 64 ? 64 : 32;
    u64 blocks = ncols * ((1ull << log_n) >> (RA + RB));
    k_ntt_dit_first_pass_twice<RA, RB><<<(unsigned)blocks, threads, (size_t)total * 16>>>(
        src, data_a, data_b, log_n, tw_a, tw_b, run_0, run_1, delta);
}

// The inverse direction of `smem_stage`: R layers of a decimation-in-frequency
// transform, from local layer `la + R - 1` down to `la`.
template <int R>
__device__ __forceinline__ void smem_stage_dif(u64 *sm, int task, int la, int K, int log_g, u64 q,
                                               u64 j0, int lm, const u64 *tw, bool contiguous,
                                               const u64 *roots) {
    int g = task & ((1 << log_g) - 1);
    int r = task >> log_g;
    int qs = 1 << la;
    int jl = r & (qs - 1);
    int base = ((r >> la) << (la + R)) + jl;
    u64 v[1 << R];
    for (int k = 0; k < (1 << R); k++) v[k] = sm[((base + k * qs) << log_g) + g];
    for (int l = R - 1; l >= 0; l--) {
        int L = 2 << l, half = L >> 1;
        u64 first_twiddle = (1ull << (lm - K + la + l)) - 1;
        u64 low = j0 + (contiguous ? 0 : g);
        u64 low_twiddle = roots ? tw[first_twiddle + low] : 0;
        for (int i = 0; i < half; i++) {
            // see `smem_stage`
            u64 twiddle;
            if (roots) {
                int root_index = (jl + i * qs) << (LOG_ROOTS_ORDER - (la + l + 1));
                twiddle = mont_mul(low_twiddle, roots[root_index]);
            } else {
                twiddle = tw[first_twiddle + (u64)(jl + i * qs) * q + low];
            }
            for (int s = 0; s < (1 << R); s += L) {
                u64 u = v[s + i], w = v[s + i + half];
                v[s + i] = fadd(u, w);
                v[s + i + half] = mont_mul(fsub(u, w), twiddle);
            }
        }
    }
    for (int k = 0; k < (1 << R); k++) sm[((base + k * qs) << log_g) + g] = v[k];
}

// Like `k_ntt_dit_smem`, in the other direction: turns values in natural
// order into the coefficients, in bit-reversed order, of the transform with
// the given twiddle factors, times `scale` if that is not zero.
template <int RA, int RB>
__global__ void k_ntt_dif_smem(u64 *data, u64 ncols, int log_n, int lm, int log_g, const u64 *tw,
                               u64 scale, const u64 *roots) {
    extern __shared__ u64 sm[];
    const int K = RA + RB;
    const u64 n = 1ull << log_n;
    const int G = 1 << log_g;
    const u64 q = 1ull << (lm - K);
    const u64 per_col = n >> (K + log_g);
    const int total = (1 << K) << log_g;
    const bool contiguous = lm == K && log_g > 0;
    u64 col = blockIdx.x / per_col, idx = blockIdx.x % per_col;
    u64 j0 = contiguous ? 0 : (idx & ((q >> log_g) - 1)) << log_g;
    u64 block = contiguous ? 0 : idx >> (lm - K - log_g);
    u64 first = contiguous ? col * n + (idx << (K + log_g)) : col * n + (block << lm) + j0;
    if (contiguous) {
        for (int e = threadIdx.x; e < total; e += blockDim.x)
            sm[((e & ((1 << K) - 1)) << log_g) + (e >> K)] = data[first + e];
    } else {
        for (int e = threadIdx.x; e < total; e += blockDim.x) {
            u64 i = e >> log_g, g = e & (G - 1);
            sm[e] = data[first + i * q + g];
        }
    }
    __syncthreads();
    if (RB > 0) {
        for (int task = threadIdx.x; task < (total >> RB); task += blockDim.x)
            smem_stage_dif<RB>(sm, task, RA, K, log_g, q, j0, lm, tw, contiguous, roots);
        __syncthreads();
    }
    for (int task = threadIdx.x; task < (total >> RA); task += blockDim.x)
        smem_stage_dif<RA>(sm, task, 0, K, log_g, q, j0, lm, tw, contiguous, roots);
    __syncthreads();
    if (contiguous) {
        for (int e = threadIdx.x; e < total; e += blockDim.x) {
            u64 value = sm[((e & ((1 << K) - 1)) << log_g) + (e >> K)];
            data[first + e] = scale ? mont_mul(value, scale) : value;
        }
    } else {
        for (int e = threadIdx.x; e < total; e += blockDim.x) {
            u64 i = e >> log_g, g = e & (G - 1);
            data[first + i * q + g] = scale ? mont_mul(sm[e], scale) : sm[e];
        }
    }
}

template <int RA, int RB>
static void ntt_dif_smem(u64 *data, u64 ncols, int log_n, int lm, int log_g, const u64 *tw,
                         u64 scale, cudaStream_t stream) {
    static bool attribute_is_set = false;
    if (!attribute_is_set) {
        CHK(cudaFuncSetAttribute(k_ntt_dif_smem<RA, RB>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, 64 << 10));
        attribute_is_set = true;
    }
    int total = (1 << (RA + RB)) << log_g;
    int tasks = total >> (RB > 0 && RB < RA ? RB : RA);
    unsigned threads = tasks >= 256 ? 256 : tasks >= 64 ? 64 : 32;
    u64 blocks = ncols * ((1ull << log_n) >> (RA + RB + log_g));
    k_ntt_dif_smem<RA, RB><<<(unsigned)blocks, threads, (size_t)total * 8, stream>>>(
        data, ncols, log_n, lm, log_g, tw, scale,
        factored_twiddle_roots(g_inverse_roots, lm, RA + RB));
}

// K layers of the shared-memory transforms: K is split into two stages that
// keep their elements in registers.
static void ntt_dit_layers(int K, const u64 *src, u64 *data, u64 ncols, int log_n, int lm,
                           int log_g, const u64 *tw, cudaStream_t stream) {
    switch (K) {
    case 1: ntt_dit_smem<1, 0>(src, data, ncols, log_n, lm, log_g, tw, stream); break;
    case 2: ntt_dit_smem<2, 0>(src, data, ncols, log_n, lm, log_g, tw, stream); break;
    case 3: ntt_dit_smem<3, 0>(src, data, ncols, log_n, lm, log_g, tw, stream); break;
    case 4: ntt_dit_smem<4, 0>(src, data, ncols, log_n, lm, log_g, tw, stream); break;
    case 5: ntt_dit_smem<5, 0>(src, data, ncols, log_n, lm, log_g, tw, stream); break;
    case 6: ntt_dit_smem<6, 0>(src, data, ncols, log_n, lm, log_g, tw, stream); break;
    case 7: ntt_dit_smem<4, 3>(src, data, ncols, log_n, lm, log_g, tw, stream); break;
    case 8: ntt_dit_smem<4, 4>(src, data, ncols, log_n, lm, log_g, tw, stream); break;
    case 9: ntt_dit_smem<5, 4>(src, data, ncols, log_n, lm, log_g, tw, stream); break;
    case 10: ntt_dit_smem<5, 5>(src, data, ncols, log_n, lm, log_g, tw, stream); break;
    case 11: ntt_dit_smem<6, 5>(src, data, ncols, log_n, lm, log_g, tw, stream); break;
    default: ntt_dit_smem<6, 6>(src, data, ncols, log_n, lm, log_g, tw, stream); break;
    }
}
static void ntt_dif_layers(int K, u64 *data, u64 ncols, int log_n, int lm, int log_g,
                           const u64 *tw, u64 scale, cudaStream_t stream) {
    switch (K) {
    case 1: ntt_dif_smem<1, 0>(data, ncols, log_n, lm, log_g, tw, scale, stream); break;
    case 2: ntt_dif_smem<2, 0>(data, ncols, log_n, lm, log_g, tw, scale, stream); break;
    case 3: ntt_dif_smem<3, 0>(data, ncols, log_n, lm, log_g, tw, scale, stream); break;
    case 4: ntt_dif_smem<4, 0>(data, ncols, log_n, lm, log_g, tw, scale, stream); break;
    case 5: ntt_dif_smem<5, 0>(data, ncols, log_n, lm, log_g, tw, scale, stream); break;
    case 6: ntt_dif_smem<6, 0>(data, ncols, log_n, lm, log_g, tw, scale, stream); break;
    case 7: ntt_dif_smem<4, 3>(data, ncols, log_n, lm, log_g, tw, scale, stream); break;
    case 8: ntt_dif_smem<4, 4>(data, ncols, log_n, lm, log_g, tw, scale, stream); break;
    case 9: ntt_dif_smem<5, 4>(data, ncols, log_n, lm, log_g, tw, scale, stream); break;
    case 10: ntt_dif_smem<5, 5>(data, ncols, log_n, lm, log_g, tw, scale, stream); break;
    case 11: ntt_dif_smem<6, 5>(data, ncols, log_n, lm, log_g, tw, scale, stream); break;
    default: ntt_dif_smem<6, 6>(data, ncols, log_n, lm, log_g, tw, scale, stream); break;
    }
}

// How the shared-memory transforms of a table go about it.
//
// The GPU's memory moves data at about a quarter of the speed of its
// cache, which holds some 64 MiB. Columns that fit the cache are therefore
// transformed a few at a time, all passes of one group of columns before
// the next group: only the first pass reads from memory then, and only the
// last one's results have to go there. With passes that cheap, three short
// ones beat two long ones, whose large blocks leave much of the GPU idle,
// unless the columns are so short that there are few blocks anyway.
// Two groups are in the works at any time, each on a stream of its own:
// the kernels of one group are too small to keep the GPU busy. The longest
// columns that fit the cache are the exception: one of them is all there
// is room for, and its kernels are large enough.
//
// Columns that do not fit the cache are transformed all at once, in as few
// passes as possible.
struct NttPlan {
    int num_passes;
    // The layers of every pass, and the binary logarithm of the number of
    // groups of 2^layers elements that a block of threads works on. The
    // first pass works on runs of neighboring elements, the others on
    // elements that are far apart; their groups are neighbors.
    int layers[8], log_g[8];
    // how many columns to transform at a time, and on how many streams
    u64 columns_per_group;
    int num_streams;
};

static cudaStream_t ntt_stream(int index) {
    if (!g_ntt_streams_are_created) {
        for (int i = 0; i < NTT_MAX_STREAMS; i++) CHK(cudaStreamCreate(&g_ntt_streams[i]));
        g_ntt_streams_are_created = true;
    }
    return g_ntt_streams[index];
}

// The layers per pass of the transforms of columns that do not fit the
// cache.
static int smem_passes(int log_n, u64 ncols, int *layers) {
    const int MAX_FIRST = 11, LATER = 10;
    // Whole tables are too large for anything but the fewest passes.
    if (log_n == MAX_FIRST + LATER + 1 && (ncols << log_n) >= (1ull << 28)) {
        layers[0] = MAX_FIRST + 1;
        layers[1] = LATER;
        return 2;
    }
    // Three passes of similar length beat a short pass followed by two long
    // ones, whose elements are far apart: shorter passes can work on longer
    // runs of neighboring elements.
    if (log_n > MAX_FIRST + LATER && log_n <= 16 + MAX_FIRST) {
        layers[0] = log_n - 16;
        layers[1] = 8;
        layers[2] = 8;
        return 3;
    }
    int num_later = 0, first = log_n;
    while (first > MAX_FIRST) {
        first -= LATER;
        num_later++;
    }
    layers[0] = first;
    for (int i = 1; i <= num_later; i++) layers[i] = LATER;
    return 1 + num_later;
}

// The longest columns that are transformed within the cache, and the
// shortest for which that is worth the many kernels. The longest that two
// streams can work on at the same time are half as long as the longest.
static const int NTT_MAX_LOG_CACHED = 22, NTT_MIN_LOG_CACHED = 16;
static const int NTT_MAX_LOG_CACHED_TWICE = NTT_MAX_LOG_CACHED - 1;

static NttPlan ntt_plan(int log_n, u64 ncols) {
    NttPlan plan;
    const bool is_cached = log_n >= NTT_MIN_LOG_CACHED && log_n <= NTT_MAX_LOG_CACHED;
    if (is_cached) {
        // Passes of at most 8 layers, as equal as possible, longest first.
        // The kernels of short columns are small: two passes of 9 layers
        // then beat three.
        const int max_layers = log_n <= 18 ? 9 : 8;
        plan.num_passes = (log_n + max_layers - 1) / max_layers;
        for (int pass = 0; pass < plan.num_passes; pass++)
            plan.layers[pass] = (log_n + plan.num_passes - 1 - pass) / plan.num_passes;
        const bool fits_twice = log_n <= NTT_MAX_LOG_CACHED_TWICE;
        plan.columns_per_group = fits_twice ? 1ull << (NTT_MAX_LOG_CACHED_TWICE - log_n) : 1;
        plan.num_streams = fits_twice ? NTT_MAX_STREAMS : 1;
    } else {
        plan.num_passes = smem_passes(log_n, ncols, plan.layers);
        plan.columns_per_group = ncols;
        plan.num_streams = 1;
    }
    int lm = 0;
    for (int pass = 0; pass < plan.num_passes; pass++) {
        const int K = plan.layers[pass];
        lm += K;
        int log_g;
        if (is_cached) {
            // blocks of 2^10 elements in the first pass, 2^12 in the others
            log_g = (pass == 0 ? 10 : 12) - K;
            if (log_g < 0) log_g = 0;
            if (pass == 0 && K + log_g > log_n) log_g = log_n - K;
        } else {
            // runs of up to 8 elements
            log_g = pass == 0 ? 0 : 3;
        }
        if (pass > 0 && log_g > lm - K) log_g = lm - K;
        // 64 KiB of shared memory
        while (K + log_g > 13) log_g--;
        plan.log_g[pass] = log_g;
    }
    if (plan.columns_per_group > ncols) plan.columns_per_group = ncols;
    return plan;
}

// Rows to columns: out[c * out_stride + out_offset + r] = in[r * ncols + c].
__global__ void k_columns_of_rows(const u64 *in, u64 nrows, u64 ncols, u64 *out, u64 out_stride,
                                  u64 out_offset) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nrows * ncols) return;
    u64 c = t / nrows, r = t % nrows;
    out[c * out_stride + out_offset + r] = in[r * ncols + c];
}

// out[t] = base^e, where `e` is `t` with its `log_len` bits reversed, shifted
// left by `shift`.
__global__ void k_powers_bitrev(u64 *out, int log_len, int shift, u64 base) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (1ull << log_len)) return;
    u64 e = log_len ? __brevll(t) >> (64 - log_len) : 0;
    out[t] = fpow(base, e << shift);
}

extern "C" {
void gpu_init(const unsigned char *lut, const u64 *rc, const u32 *mds) {
    CHK(cudaMemcpyToSymbol(LUT, lut, 256));
    CHK(cudaMemcpyToSymbol(RC, rc, 80 * 8));
    CHK(cudaMemcpyToSymbol(MDS, mds, 16 * 4));
}
u64 *gpu_alloc(u64 bytes) { void *p; CHK(cudaMalloc(&p, bytes)); return (u64 *)p; }
void gpu_free(u64 *p) { CHK(cudaFree(p)); }
void gpu_upload(u64 *dev, const u64 *host, u64 bytes) { CHK(cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice)); }
// A copy between host and GPU memory that does not hold up the kernels of
// other threads.
static void copy_concurrently(void *to, const void *from, u64 bytes, cudaMemcpyKind kind) {
    static std::atomic<cudaStream_t> stream{nullptr};
    cudaStream_t own = stream.load();
    if (!own) {
        cudaStream_t created;
        CHK(cudaStreamCreateWithFlags(&created, cudaStreamNonBlocking));
        if (stream.compare_exchange_strong(own, created)) own = created;
        else CHK(cudaStreamDestroy(created));
    }
    g_num_concurrent_copies++;
    // The driver serves one thread at a time, and a copy from or to pageable
    // memory keeps it busy: short copies let the other thread have its turn.
    const u64 CHUNK = 1 << 21;
    for (u64 done = 0; done < bytes; done += CHUNK) {
        const u64 len = bytes - done < CHUNK ? bytes - done : CHUNK;
        CHK(cudaMemcpyAsync((char *)to + done, (const char *)from + done, len, kind, own));
        CHK(cudaStreamSynchronize(own));
    }
    g_num_concurrent_copies--;
}
// Like `gpu_upload` and `gpu_download`, for a thread other than the one
// that keeps the GPU busy in the meantime.
void gpu_upload_concurrently(u64 *dev, const u64 *host, u64 bytes) {
    copy_concurrently(dev, host, bytes, cudaMemcpyHostToDevice);
}
void gpu_download_concurrently(u64 *host, const u64 *dev, u64 bytes) {
    copy_concurrently(host, dev, bytes, cudaMemcpyDeviceToHost);
}
void gpu_download(u64 *host, const u64 *dev, u64 bytes) { CHK(cudaMemcpy(host, dev, bytes, cudaMemcpyDeviceToHost)); }
u64 gpu_free_bytes() {
    size_t free_bytes, total_bytes;
    CHK(cudaMemGetInfo(&free_bytes, &total_bytes));
    return free_bytes;
}
void gpu_sync() { CHK(synchronize()); }
void gpu_columns_of_rows(const u64 *in, u64 nrows, u64 ncols, u64 *out, u64 out_stride,
                         u64 out_offset) {
    k_columns_of_rows<<<grid(nrows * ncols), 256>>>(in, nrows, ncols, out, out_stride, out_offset);
    CHK(synchronize());
}
void gpu_hash_rows(const u64 *cols, int ncols, u64 nrows, u64 *out, u64 one, u64 out_stride,
                   u64 out_offset) {
    k_hash_rows<<<grid(nrows), 256>>>(cols, ncols, nrows, out, one, out_stride, out_offset);
    CHK(synchronize());
}
// digests: buffer of 2*n_leafs*5 u64; leafs at [n_leafs, 2 n_leafs), node i = hash(2i, 2i+1)
void gpu_merkle(u64 *tree, u64 n_leafs, u64 one) {
    for (u64 n = n_leafs / 2; n >= 1; n /= 2) {
        k_merkle_layer<<<grid(n), 256>>>(tree + 2 * n * 5, tree + n * 5, n, one);
    }
    CHK(synchronize());
}
void gpu_ntt(u64 *data, u64 ncols, int log_n, const u64 *tw, int max_radix) {
    int lm = log_n;
    u64 n = 1ull << log_n;
    while (lm > 0) {
        int R = lm < max_radix ? lm : max_radix;
        unsigned g = grid(ncols * (n >> R));
        if (R == 1) k_ntt_pass<1><<<g, 256>>>(data, ncols, log_n, lm, tw);
        else if (R == 2) k_ntt_pass<2><<<g, 256>>>(data, ncols, log_n, lm, tw);
        else if (R == 3) k_ntt_pass<3><<<g, 256>>>(data, ncols, log_n, lm, tw);
        else if (R == 4) k_ntt_pass<4><<<g, 256>>>(data, ncols, log_n, lm, tw);
        else if (R == 5) k_ntt_pass<5><<<g, 256>>>(data, ncols, log_n, lm, tw);
        else k_ntt_pass<6><<<g, 256>>>(data, ncols, log_n, lm, tw);
        lm -= R;
    }
    CHK(synchronize());
}
// The number of layers of the first pass of `gpu_ntt_dit`. A `max_radix` of
// 0 selects the shared-memory NTT.
int gpu_ntt_first_radix(int log_n, int max_radix) {
    if (max_radix == 0) return ntt_plan(log_n, 1).layers[0];
    int R = log_n % max_radix;
    return R == 0 ? max_radix : R;
}
// The tables `lo` and `hi` that scale coefficients by the powers of `offset`
// in the first pass of `gpu_ntt_dit`; see `k_ntt_dit_pass`.
void gpu_coset_scaling(u64 *lo, u64 *hi, int log_n, int max_radix, u64 offset) {
    int R = gpu_ntt_first_radix(log_n, max_radix);
    k_powers_bitrev<<<grid(1ull << (log_n - R)), 256>>>(lo, log_n - R, 0, offset);
    k_powers_bitrev<<<grid(1ull << R), 256>>>(hi, R, log_n - R, offset);
    CHK(synchronize());
}
// Evaluations (natural order) of the polynomials with coefficients `src`
// (bit-reversed order), on a coset if `lo` and `hi` are given, into `data`.
// Montgomery multiplication on the host; see `mont_mul`.
static u64 host_mont_mul(u64 a, u64 b) {
    unsigned __int128 product = (unsigned __int128)a * b;
    u64 lo = (u64)product, hi = (u64)(product >> 64);
    u64 a1 = lo + (lo << 32);
    u64 e = a1 < lo;
    u64 b1 = a1 - (a1 >> 32) - e;
    u64 r = hi - b1;
    u64 c = hi < b1;
    return r - 0xFFFFFFFFull * c;
}
// `root` is the root of unity of order 2^LOG_ROOTS_ORDER that the transforms'
// twiddle factors are powers of, `inverse_root` its inverse.
void gpu_set_roots(u64 root, u64 inverse_root) {
    const size_t len = 1u << (LOG_ROOTS_ORDER - 1);
    u64 host[2][1u << (LOG_ROOTS_ORDER - 1)];
    const u64 bases[2] = {root, inverse_root};
    for (int k = 0; k < 2; k++) {
        u64 power = 0xFFFFFFFFull; // one, in Montgomery form
        for (size_t i = 0; i < len; i++) {
            host[k][i] = power;
            power = host_mont_mul(power, bases[k]);
        }
    }
    if (!g_roots) {
        CHK(cudaMalloc(&g_roots, len * 8));
        CHK(cudaMalloc(&g_inverse_roots, len * 8));
    }
    CHK(cudaMemcpy(g_roots, host[0], len * 8, cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(g_inverse_roots, host[1], len * 8, cudaMemcpyHostToDevice));
}
void gpu_scaled_twiddles(u64 *out, int log_n, const u64 *tw, u64 offset) {
    if (log_n == 0) return;
    // The last layer's factors are scaled by the offset, and every layer
    // before it by the square of what the layer after it is scaled by.
    LayerScales scales;
    u64 scale = offset;
    for (int layer = log_n - 1; layer >= 0; layer--) {
        scales.of_layer[layer] = scale;
        scale = host_mont_mul(scale, scale);
    }
    k_scaled_twiddles<<<grid(1ull << log_n), 256>>>(out, log_n, tw, scales);
    CHK(synchronize());
}
// With a `max_radix` of 0, `tw` holds the scaled twiddle factors of
// `gpu_scaled_twiddles`, and `lo` and `hi` are not used.
void gpu_ntt_dit(const u64 *src, u64 *data, u64 ncols, int log_n, const u64 *tw, const u64 *lo,
                 const u64 *hi, int max_radix) {
    if (max_radix == 0 && log_n > 0) {
        const NttPlan plan = ntt_plan(log_n, ncols);
        int group_index = 0;
        for (u64 first = 0; first < ncols; first += plan.columns_per_group, group_index++) {
            const u64 group_ncols = ncols - first < plan.columns_per_group
                                        ? ncols - first
                                        : plan.columns_per_group;
            const cudaStream_t stream =
                plan.num_streams > 1 ? ntt_stream(group_index % plan.num_streams) : 0;
            const u64 *group_src = src + (first << log_n);
            u64 *group_data = data + (first << log_n);
            int lm = 0;
            for (int pass = 0; pass < plan.num_passes; pass++) {
                lm += plan.layers[pass];
                ntt_dit_layers(plan.layers[pass], group_src, group_data, group_ncols, log_n, lm,
                               plan.log_g[pass], tw, stream);
                group_src = group_data;
            }
        }
        CHK(cudaGetLastError());
        CHK(synchronize());
        return;
    }
    int lm = 0;
    while (lm < log_n) {
        int R = lm == 0 ? gpu_ntt_first_radix(log_n, max_radix) : max_radix;
        lm += R;
        switch (R) {
        case 1: ntt_dit_pass<1>(src, data, ncols, log_n, lm, tw, lo, hi); break;
        case 2: ntt_dit_pass<2>(src, data, ncols, log_n, lm, tw, lo, hi); break;
        case 3: ntt_dit_pass<3>(src, data, ncols, log_n, lm, tw, lo, hi); break;
        case 4: ntt_dit_pass<4>(src, data, ncols, log_n, lm, tw, lo, hi); break;
        case 5: ntt_dit_pass<5>(src, data, ncols, log_n, lm, tw, lo, hi); break;
        case 6: ntt_dit_pass<6>(src, data, ncols, log_n, lm, tw, lo, hi); break;
        case 7: ntt_dit_pass<7>(src, data, ncols, log_n, lm, tw, lo, hi); break;
        default: ntt_dit_pass<8>(src, data, ncols, log_n, lm, tw, lo, hi); break;
        }
        src = data;
        lo = nullptr;
    }
    CHK(synchronize());
}

static void ntt_dit_later_passes(u64 *data, u64 ncols, int log_n, const u64 *tw,
                                 const NttPlan &plan) {
    int lm = plan.layers[0];
    for (int pass = 1; pass < plan.num_passes; pass++) {
        lm += plan.layers[pass];
        ntt_dit_layers(plan.layers[pass], data, data, ncols, log_n, lm, plan.log_g[pass], tw, 0);
    }
}
// Whether evaluating on two cosets with a common first pass is faster than
// doing so one after the other: with a long first pass, it is not.
int gpu_ntt_dit_twice_pays(u64 ncols, int log_n) {
    if (log_n == 0) return 0;
    const NttPlan plan = ntt_plan(log_n, ncols);
    // Neither is it when the columns are transformed within the cache: the
    // one read it saves is from memory, but three columns at a time do not
    // leave room in the cache for a second group.
    return plan.columns_per_group >= ncols && plan.layers[0] <= 11;
}
// Like two calls of `gpu_ntt_dit` in its shared-memory mode, for two
// cosets, whose scaled twiddle factors are `tw_a` and `tw_b`: the first pass
// reads the coefficients once for both. `rand`, `rand_first`, `rand_ncols`
// and `rand_len` describe two runs of trace randomizers, see
// `k_ntt_dit_first_pass_twice`.
void gpu_ntt_dit_twice(const u64 *src, u64 *data_a, u64 *data_b, u64 ncols, int log_n,
                       const u64 *tw_a, const u64 *tw_b, const u64 *const *rand,
                       const u64 *rand_first, const u64 *rand_ncols, const u64 *rand_len,
                       u64 delta) {
    if (log_n == 0) abort();
    const NttPlan plan = ntt_plan(log_n, ncols);
    if (plan.log_g[0] != 0) abort();
    RandomizerRun run_0{rand[0], rand_first[0], rand_ncols[0], rand_len[0]};
    RandomizerRun run_1{rand[1], rand_first[1], rand_ncols[1], rand_len[1]};
#define FIRST_PASS_TWICE(RA, RB) \
    ntt_dit_first_pass_twice<RA, RB>(src, data_a, data_b, ncols, log_n, tw_a, tw_b, run_0, \
                                     run_1, delta)
    switch (plan.layers[0]) {
    case 1: FIRST_PASS_TWICE(1, 0); break;
    case 2: FIRST_PASS_TWICE(2, 0); break;
    case 3: FIRST_PASS_TWICE(3, 0); break;
    case 4: FIRST_PASS_TWICE(4, 0); break;
    case 5: FIRST_PASS_TWICE(5, 0); break;
    case 6: FIRST_PASS_TWICE(6, 0); break;
    case 7: FIRST_PASS_TWICE(4, 3); break;
    case 8: FIRST_PASS_TWICE(4, 4); break;
    case 9: FIRST_PASS_TWICE(5, 4); break;
    case 10: FIRST_PASS_TWICE(5, 5); break;
    case 11: FIRST_PASS_TWICE(6, 5); break;
    default: FIRST_PASS_TWICE(6, 6); break;
    }
    ntt_dit_later_passes(data_a, ncols, log_n, tw_a, plan);
    ntt_dit_later_passes(data_b, ncols, log_n, tw_b, plan);
    CHK(cudaGetLastError());
    CHK(synchronize());
}
// The inverse of `gpu_ntt_dit` in its shared-memory mode: values in natural
// order to coefficients in bit-reversed order, times `scale`. `tw` holds the
// twiddle factors of `gpu_scaled_twiddles` for the inverse generator.
void gpu_ntt_dif(u64 *data, u64 ncols, int log_n, const u64 *tw, u64 scale) {
    if (log_n == 0) abort();
    const NttPlan plan = ntt_plan(log_n, ncols);
    int group_index = 0;
    for (u64 first = 0; first < ncols; first += plan.columns_per_group, group_index++) {
        const u64 group_ncols =
            ncols - first < plan.columns_per_group ? ncols - first : plan.columns_per_group;
        const cudaStream_t stream =
            plan.num_streams > 1 ? ntt_stream(group_index % plan.num_streams) : 0;
        // the layers are undone from the last to the first
        int lm = log_n;
        for (int pass = plan.num_passes - 1; pass >= 0; pass--) {
            ntt_dif_layers(plan.layers[pass], data + (first << log_n), group_ncols, log_n, lm,
                           plan.log_g[pass], tw, pass == 0 ? scale : 0, stream);
            lm -= plan.layers[pass];
        }
    }
    CHK(cudaGetLastError());
    CHK(synchronize());
}
void gpu_add_randomizers(u64 *coefs, int log_n, u64 col_first, u64 ncols, u64 len, const u64 *rand,
                         u64 factor) {
    k_add_randomizers<<<grid(ncols * len), 256>>>(coefs, log_n, col_first, ncols, len, rand, factor);
    CHK(synchronize());
}
void gpu_deinterleave3(const u64 *in, u64 *out, u64 ncols, u64 n) {
    k_deinterleave3<<<grid(ncols * n), 256>>>(in, out, ncols, n);
    CHK(synchronize());
}
// out[c * npoints + k] = Σ_p coefs[c][p] · vecs[k][p]; `scratch` holds
// 3 · (n / block_len) · ncols · npoints words.
//
// If the vectors are the powers of a point each, in the order of
// coefficients, see `k_inner_products_of_powers`, saying so makes for a
// faster kernel.
void gpu_inner_products(const u64 *coefs, u64 ncols, u64 n, u64 block_len, const u64 *vecs,
                        int npoints, int vecs_are_powers, u64 *scratch, u64 *out) {
    if (npoints > 4) abort();
    u64 num_blocks = n / block_len;
    int log_n = 0;
    while ((1ull << log_n) < n) log_n++;
    // The table of powers that `k_inner_products_of_powers` uses has up to
    // 2^10 entries, and a block of its threads something to do each.
    const int MAX_LOG_TABLE_LEN = 10, MIN_LOG_TABLE_LEN = 4;
    const int h = log_n - MAX_LOG_TABLE_LEN > 8 ? log_n - MAX_LOG_TABLE_LEN : 8;
    const u64 table_len = n >> h;
    // the table lives at the end of the scratch space, if that is large
    // enough for both
    const u64 num_blocks_of_powers = (1ull << h) / 256;
    const bool has_room = ncols * num_blocks_of_powers + table_len <= ncols * num_blocks;
    if (vecs_are_powers && npoints <= 2 && log_n >= h + MIN_LOG_TABLE_LEN && has_room) {
        num_blocks = num_blocks_of_powers;
        u64 *table = scratch + 3 * num_blocks * ncols * npoints;
        k_every_nth_power<<<grid(3 * npoints * table_len), 256>>>(vecs, n, h, npoints, table);
        if (npoints == 1)
            k_inner_products_of_powers<1><<<(unsigned)(ncols * num_blocks), 256>>>(
                coefs, ncols, log_n, h, table, vecs, scratch);
        else
            k_inner_products_of_powers<2><<<(unsigned)(ncols * num_blocks), 256>>>(
                coefs, ncols, log_n, h, table, vecs, scratch);
    } else if (npoints <= 2 && block_len == INNER_TILE_ROWS) {
        static bool attribute_is_set = false;
        size_t shared_bytes = (2 * 3 * INNER_TILE_ROWS + INNER_TILE_COLUMNS * INNER_TILE_ROWS +
                               6 * 256) * 8;
        if (!attribute_is_set) {
            CHK(cudaFuncSetAttribute(k_inner_products_tiled,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
            attribute_is_set = true;
        }
        k_inner_products_tiled<<<(unsigned)num_blocks, 256, shared_bytes>>>(coefs, ncols, n, vecs,
                                                                            npoints, scratch);
    } else {
        size_t shared_bytes = (size_t)npoints * 3 * block_len * 8;
        k_inner_products<<<(unsigned)num_blocks, 256, shared_bytes>>>(coefs, ncols, n, block_len,
                                                                      vecs, npoints, scratch);
    }
    CHK(cudaGetLastError());
    k_sum_partials<<<grid(ncols * npoints), 256>>>(scratch, num_blocks, ncols * npoints, out);
    CHK(synchronize());
}
void gpu_reduce_short(const u64 *coefs, u64 ncols, int log_n, int log_len, const u64 *cp,
                      int num_tables, u64 *out) {
    if (num_tables > 4) abort();
    // Short runs are a warp's work; longer ones keep a block busy.
    if (log_n - log_len >= 5 && log_n - log_len <= 10) {
        u64 num_threads = (ncols << log_len) * 32;
#define REDUCE_SHORT_BY_WARP(NUM_TABLES) \
    k_reduce_short_by_warp<NUM_TABLES><<<grid(num_threads), 256>>>(coefs, ncols, log_n, log_len, \
                                                                  cp, out)
        switch (num_tables) {
        case 1: REDUCE_SHORT_BY_WARP(1); break;
        case 2: REDUCE_SHORT_BY_WARP(2); break;
        case 3: REDUCE_SHORT_BY_WARP(3); break;
        default: REDUCE_SHORT_BY_WARP(4); break;
        }
    } else if (log_n - log_len >= 8) {
        u64 runs_per_block = log_len >= 4 ? 16 : 1ull << log_len;
        u64 num_blocks = (ncols << log_len) / runs_per_block;
#define REDUCE_SHORT(NUM_TABLES) \
    k_reduce_short_coalesced<NUM_TABLES><<<(unsigned)num_blocks, 256>>>( \
        coefs, ncols, log_n, log_len, cp, runs_per_block, out)
        switch (num_tables) {
        case 1: REDUCE_SHORT(1); break;
        case 2: REDUCE_SHORT(2); break;
        case 3: REDUCE_SHORT(3); break;
        default: REDUCE_SHORT(4); break;
        }
    } else {
        k_reduce_short<<<grid(ncols << log_len), 256>>>(coefs, ncols, log_n, log_len, cp,
                                                        num_tables, out);
    }
    CHK(synchronize());
}
void gpu_gather_digests(const u64 *digests, const u64 *idx, u64 count, u64 *out) {
    k_gather_digests<<<grid(count * 5), 256>>>(digests, idx, count, out);
    CHK(synchronize());
}
void gpu_zero(u64 *p, u64 bytes) { CHK(cudaMemset(p, 0, bytes)); }
void gpu_scatter_poly(const u64 *in, u64 len, u64 *out, int log_n) {
    k_scatter_poly<<<grid(3 * len), 256>>>(in, len, out, log_n);
    CHK(synchronize());
}
void gpu_deep(const u64 *cws, int log_n, u64 offset, u64 generator, const u64 *comps, int num_comps,
              u64 *out) {
    k_deep<<<grid(1ull << log_n), 256>>>(cws, log_n, offset, generator, comps, num_comps, out);
    CHK(synchronize());
}
void gpu_xfe_leafs(const u64 *cw, u64 n, u64 *leafs) {
    k_xfe_leafs<<<grid(n), 256>>>(cw, n, leafs);
    CHK(synchronize());
}
void gpu_fri_fold(const u64 *cw, u64 n, u64 offset_inv, u64 generator_inv, const u64 *ch,
                  u64 two_inv, u64 *out) {
    k_fri_fold<<<grid(n / 2), 256>>>(cw, n, offset_inv, generator_inv, ch, two_inv, out);
    CHK(synchronize());
}
void gpu_powers(u64 *out, u64 len, u64 base, u64 scale) {
    k_powers<<<grid(len), 256>>>(out, len, base, scale);
    CHK(synchronize());
}
void gpu_xpowers_bitrev(u64 *out, int log_n, const u64 *z) {
    k_xpowers_bitrev<<<grid(1ull << log_n), 256>>>(out, log_n, z[0], z[1], z[2]);
    CHK(synchronize());
}
void gpu_air_tape(const u64 *main, const u64 *aux, u64 n, u64 unit_distance, const u64 *chal,
                  const u64 *wt, const u64 *tape, u32 tape_len, const u64 *consts,
                  u64 coset_offset, const u64 *tw, u64 cons_zinv, u64 omega_inv, u64 *out,
                  u64 out_stride, u64 out_offset, u64 *const *out_classes) {
    ClassOutputs classes{{out_classes[0], out_classes[1], out_classes[2]}};
    k_air_tape<<<grid(n), 256>>>(main, aux, n, unit_distance, chal, wt, tape, tape_len, consts,
                                 coset_offset, tw, cons_zinv, omega_inv, out, out_stride,
                                 out_offset, classes);
    CHK(cudaGetLastError());
    CHK(synchronize());
}
void gpu_fill_tape(u64 *main, const u64 *aux, u64 *aux_out, u64 n, const u64 *chal,
                   const u64 *tape, u32 tape_len, const u64 *consts, int is_dual_row) {
    if (tape_len == 0) return;
    k_fill_tape<<<grid(n), 256>>>(main, aux, aux_out, n, chal, tape, tape_len, consts, is_dual_row);
    CHK(cudaGetLastError());
    CHK(synchronize());
}
void gpu_copy(u64 *dst, const u64 *src, u64 bytes) {
    CHK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice));
}
void gpu_scale_powers_bitrev(u64 *data, u64 ncols, int log_n, u64 base, u64 factor) {
    k_scale_powers_bitrev<<<grid(ncols << log_n), 256>>>(data, ncols, log_n, base, factor);
    CHK(synchronize());
}
void gpu_split_segments(const u64 *src, u64 ncols, int log_n, u64 *dst, int log_l, u64 num_segments) {
    k_split_segments<<<grid((num_segments * ncols) << log_l), 256>>>(src, ncols, log_n, dst, log_l,
                                                                     num_segments);
    CHK(synchronize());
}
void gpu_poke_add(u64 *dst, const u64 *positions, const u64 *values, u64 count) {
    if (count == 0) return;
    k_poke_add<<<grid(count), 256>>>(dst, positions, values, count);
    CHK(synchronize());
}
void gpu_add_scaled_powers_bitrev(u64 *segment, const u64 *next, u64 ncols, int log_l, u64 base,
                                  u64 factor) {
    k_add_scaled_powers_bitrev<<<grid(ncols << log_l), 256>>>(segment, next, ncols, log_l, base,
                                                              factor);
    CHK(synchronize());
}
void gpu_spread(const u64 *src, u64 *dst, u64 ncols, int log_l, int log_n) {
    k_spread<<<grid(ncols << log_n), 256>>>(src, dst, ncols, log_l, log_n);
    CHK(synchronize());
}
void gpu_weighted_sum_columns(const u64 *coefs, u64 ncols, u64 n, const u64 *wts, u64 *out) {
    k_weighted_sum_columns<<<grid(n), 256>>>(coefs, ncols, n, wts, out);
    CHK(synchronize());
}
// out[c * num_points + p] is the value of column `c` in point `p`; `scratch`
// holds ncols · num_groups · 128 · num_points words, where `num_groups` is
// what `gpu_sparse_eval_groups` says. See `k_sparse_eval`.
//
// A block of the kernel works through a group of tiles. With few columns,
// the groups are short: there must be enough blocks to keep the GPU busy.
static u64 sparse_tiles_per_group(int log_n, u64 ncols) {
    u64 num_tiles = (1ull << (log_n - 5)) / SPARSE_TILE_BLOCKS;
    u64 max_tiles_per_group = ncols >= 64 ? 64 : 4;
    return num_tiles > max_tiles_per_group ? max_tiles_per_group : num_tiles > 0 ? num_tiles : 1;
}
u64 gpu_sparse_eval_groups(int log_n, u64 ncols) {
    u64 num_tiles = (1ull << (log_n - 5)) / SPARSE_TILE_BLOCKS;
    u64 num_groups = num_tiles / sparse_tiles_per_group(log_n, ncols);
    return num_groups > 0 ? num_groups : 1;
}
void gpu_sparse_eval(const u64 *coefs, u64 ncols, int log_n, int num_cosets,
                     const u64 *twiddles, const u64 *weights, const u32 *residues,
                     const u32 *starts, int num_points, u64 *scratch, u64 *out) {
    if (num_points > SPARSE_MAX_POINTS || log_n < 5) abort();
    u64 num_groups = gpu_sparse_eval_groups(log_n, ncols);
    k_sparse_eval<<<(unsigned)(ncols * num_groups), SPARSE_TILE_BLOCKS>>>(
        coefs, ncols, log_n, num_cosets, twiddles, weights, residues, starts, num_points,
        sparse_tiles_per_group(log_n, ncols), num_groups, scratch);
    CHK(cudaGetLastError());
    k_sum_chunks<<<grid(ncols * num_points), 256>>>(scratch, ncols,
                                                    num_groups * SPARSE_TILE_BLOCKS, num_points,
                                                    out);
    CHK(synchronize());
}
void gpu_powers_bitrev(u64 *out, int log_len, int shift, u64 base) {
    k_powers_bitrev<<<grid(1ull << log_len), 256>>>(out, log_len, shift, base);
    CHK(synchronize());
}
// The log derivatives among the auxiliary table's columns, part 1: writes
// the rows' terms to the columns and the sums of chunks of rows to `sums`.
void gpu_ext_sums(const u64 *columns, u64 num_columns, const u64 *main, u64 n, const u64 *chal,
                  const u64 *instr, u64 *aux, u64 chunk_len, u64 *batch_sums, u64 *sums) {
    ExtCtx c = {main, n, chal, aux, instr};
    u64 num_batches = (n + EXT_BATCH_ROWS - 1) / EXT_BATCH_ROWS;
    k_ext_terms<<<grid(num_columns * num_batches), 256>>>(columns, num_columns, c, aux,
                                                          batch_sums);
    CHK(cudaGetLastError());
    // A chunk consists of entire batches if it consists of entire groups of
    // interleaved batches.
    if (n % EXT_BATCH_GROUP_ROWS == 0 && chunk_len % EXT_BATCH_GROUP_ROWS == 0) {
        u64 num_chunks = n / chunk_len;
        k_ext_sum_batches<<<grid(num_columns * num_chunks), 256>>>(
            batch_sums, num_columns, num_batches, chunk_len / EXT_BATCH_ROWS, sums);
    } else {
        k_ext_sum_chunks<<<grid(num_columns * (n / chunk_len)), 256>>>(columns, num_columns, aux,
                                                                      n, chunk_len, sums);
    }
    CHK(synchronize());
}
// Part 2: the running sums, given the running sum from before every chunk.
void gpu_ext_sum_fill(const u64 *columns, u64 num_columns, u64 *aux, u64 n, u64 chunk_len,
                      const u64 *initials) {
    if (chunk_len == EXT_FILL_ROWS) {
        u64 num_chunks = 3 * num_columns * (n / chunk_len);
        u64 chunks_per_block = num_chunks % 8 == 0 ? 8 : 1;
        k_ext_sum_fill_coalesced<<<(unsigned)(num_chunks / chunks_per_block), 256>>>(
            columns, num_columns, aux, n, initials, chunks_per_block);
    } else {
        k_ext_sum_fill<<<grid(num_columns * (n / chunk_len)), 256>>>(columns, num_columns, aux, n,
                                                                    chunk_len, initials);
    }
    CHK(synchronize());
}
// The other columns, part 1: the compositions of the maps of chunks of rows.
void gpu_ext_affine_chunks(const u64 *columns, u64 num_columns, const u64 *main, u64 n,
                           const u64 *chal, const u64 *instr, const u64 *aux, u64 chunk_len,
                           u64 *out) {
    ExtCtx c = {main, n, chal, aux, instr};
    k_ext_affine_chunks<<<grid(num_columns * (n / chunk_len)), 256>>>(columns, num_columns, c,
                                                                     chunk_len, out);
    CHK(cudaGetLastError());
    CHK(synchronize());
}
// Part 2: the running values, given the running value from before every
// chunk.
void gpu_ext_affine_fill(const u64 *columns, u64 num_columns, const u64 *main, u64 n,
                         const u64 *chal, const u64 *instr, u64 *aux, u64 chunk_len,
                         const u64 *initials) {
    ExtCtx c = {main, n, chal, aux, instr};
    k_ext_affine_fill<<<grid(num_columns * (n / chunk_len)), 256>>>(columns, num_columns, c,
                                                                   chunk_len, initials, aux);
    CHK(cudaGetLastError());
    CHK(synchronize());
}
void gpu_add_columns(u64 *dst, u64 dst_len, const u64 *src, u64 len, u64 stride, u64 offset) {
    if (len == 0) return;
    k_add_columns<<<grid(3 * len), 256>>>(dst, dst_len, src, len, stride, offset);
    CHK(synchronize());
}
void gpu_add_scaled(u64 *dst, const u64 *src, u64 count, u64 factor, int overwrites) {
    k_add_scaled<<<grid(count), 256>>>(dst, src, count, factor, overwrites);
    CHK(synchronize());
}
void gpu_combine_randomized(const u64 *sums_0, const u64 *sums_1, const u64 *rand_0,
                            const u64 *rand_1, int log_n, u64 *out) {
    k_combine_randomized<<<grid(3ull << log_n), 256>>>(sums_0, sums_1, rand_0, rand_1, log_n, out);
    CHK(synchronize());
}
// The same two parts, where the first keeps what the second needs in
// `prefixes` (six words per row of every column) instead of evaluating the
// rows' maps a second time.
void gpu_ext_affine_prefixes(const u64 *columns, u64 num_columns, const u64 *main, u64 n,
                             const u64 *chal, const u64 *instr, const u64 *aux, u64 chunk_len,
                             u64 *prefixes, u64 *out) {
    ExtCtx c = {main, n, chal, aux, instr};
    k_ext_affine_prefixes<<<grid(num_columns * (n / chunk_len)), 256>>>(columns, num_columns, c,
                                                                       chunk_len, prefixes, out);
    CHK(cudaGetLastError());
    CHK(synchronize());
}
void gpu_ext_affine_apply(const u64 *columns, u64 num_columns, u64 n, u64 chunk_len,
                          const u64 *prefixes, const u64 *initials, u64 *aux) {
    k_ext_affine_apply<<<grid(num_columns * n), 256>>>(columns, num_columns, n, chunk_len, prefixes,
                                                       initials, aux);
    CHK(synchronize());
}
// ---- creation of the main table; see tables.cuh ----
void gpu_tab_keys(const u64 *trace, u64 rows, u64 width, u64 column, u64 len, u64 *out) {
    if (len == 0) return;
    k_tab_keys<<<grid(len), 256>>>(trace, rows, width, column, len, out);
    CHK(synchronize());
}
// perm = the indices of the keys in ascending order of the keys; equal keys
// keep their order.
void gpu_tab_stable_argsort(const u64 *keys, u64 len, u64 *perm) {
    if (len == 0) return;
    thrust::device_ptr<u64> device_perm(perm);
    thrust::sequence(thrust::device, device_perm, device_perm + len);
    u64 *sorted_keys;
    CHK(cudaMalloc(&sorted_keys, len * 8));
    CHK(cudaMemcpy(sorted_keys, keys, len * 8, cudaMemcpyDeviceToDevice));
    thrust::device_ptr<u64> device_keys(sorted_keys);
    thrust::stable_sort_by_key(thrust::device, device_keys, device_keys + len, device_perm);
    CHK(cudaFree(sorted_keys));
    CHK(synchronize());
}
// groups[r] = the number of the group of equal keys that sorted row `r` is
// in, counting from 0. Returns the number of groups.
u64 gpu_tab_groups(const u64 *keys, const u64 *perm, u64 len, u64 *groups) {
    if (len == 0) return 0;
    k_tab_group_flags<<<grid(len), 256>>>(keys, perm, len, groups);
    thrust::device_ptr<u64> device_groups(groups);
    thrust::inclusive_scan(thrust::device, device_groups, device_groups + len, device_groups);
    u64 last_group;
    CHK(cudaMemcpy(&last_group, groups + len - 1, 8, cudaMemcpyDeviceToHost));
    return last_group + 1;
}
void gpu_tab_clock_jump_differences(const u64 *keys, const u64 *clocks, const u64 *perm, u64 len,
                                    u64 num_real, u64 *counts) {
    if (len == 0) return;
    k_tab_clock_jump_differences<<<grid(len), 256>>>(keys, clocks, perm, len, num_real,
                                                     (unsigned long long *)counts);
    CHK(synchronize());
}
void gpu_tab_processor(const u64 *trace, u64 rows, u64 n, const u64 *counts, u64 *out) {
    k_tab_processor<<<grid(n * PROCESSOR_WIDTH), 256>>>(trace, rows, n, counts, out);
    CHK(synchronize());
}
void gpu_tab_op_stack(const u64 *trace, const u64 *perm, u64 rows, u64 n, u64 *out) {
    k_tab_op_stack<<<grid(n * OP_STACK_WIDTH), 256>>>(trace, perm, rows, n, out);
    CHK(synchronize());
}
void gpu_tab_ram(const u64 *trace, const u64 *perm, u64 rows, u64 n, u64 *out) {
    k_tab_ram<<<grid(n), 256>>>(trace, perm, rows, n, out);
    CHK(synchronize());
}
void gpu_tab_ram_bezout(const u64 *groups, u64 rows, u64 num_groups, const u64 *coefficients_0,
                        const u64 *coefficients_1, u64 n, u64 *out) {
    k_tab_ram_bezout<<<grid(n), 256>>>(groups, rows, num_groups, coefficients_0, coefficients_1, n,
                                       out);
    CHK(synchronize());
}
// The coefficients of the RAM table's Bézout polynomials, for the unique
// keys of the sorted RAM table; see bezout.cuh. Returns 0 without a result if
// the coset with the given offset does not work.
u64 gpu_bezout_scratch_len(u64 num_groups) { return bezout_scratch_len(num_groups); }
int gpu_bezout_coefficients(const u64 *keys, const u64 *perm, const u64 *groups, u64 rows,
                            u64 num_groups, u64 *roots, u64 *scratch, const u64 *w,
                            const u64 *w_inverse, int log_m, const u64 *inverse_sizes, u64 offset,
                            u64 offset_to_len, u64 offset_inverse, u64 *out_a, u64 *out_b) {
    k_bz_unique_keys<<<grid(rows), 256>>>(keys, perm, groups, rows, roots);
    BezoutTransforms ntt = {w, w_inverse, log_m, inverse_sizes};
    bool is_ok = bezout_coefficients(roots, num_groups, scratch, ntt, offset, offset_to_len,
                                     offset_inverse, out_a, out_b);
    CHK(synchronize());
    return is_ok;
}
void gpu_tab_jump_stack(const u64 *trace, const u64 *perm, u64 rows, u64 n, u64 *out) {
    k_tab_jump_stack<<<grid(n), 256>>>(trace, perm, rows, n, out);
    CHK(synchronize());
}
void gpu_tab_program(const u64 *words, const u64 *multiplicities, u64 program_len,
                     u64 padded_program_len, const u64 *inverses, u64 n, u64 *out) {
    k_tab_program<<<grid(n), 256>>>(words, multiplicities, program_len, padded_program_len,
                                    inverses, n, out);
    CHK(synchronize());
}
void gpu_tab_hash(const u64 *trace, u64 width, u64 program_hash_rows, u64 sponge_rows,
                  u64 hash_rows, const u64 *padding_row, u64 n, u64 *out) {
    k_tab_hash<<<grid(n * width), 256>>>(trace, width, program_hash_rows, sponge_rows, hash_rows,
                                         padding_row, n, out);
    CHK(synchronize());
}
void gpu_tab_cascade(const u64 *limbs, const u64 *multiplicities, u64 rows, const u64 *lookup,
                     u64 n, u64 *out) {
    k_tab_cascade<<<grid(n), 256>>>(limbs, multiplicities, rows, lookup, n, out);
    CHK(synchronize());
}
void gpu_tab_lookup(const u64 *multiplicities, const u64 *lookup, u64 n, u64 *out) {
    k_tab_lookup<<<grid(n), 256>>>(multiplicities, lookup, n, out);
    CHK(synchronize());
}
void gpu_tab_u32(const u64 *opcodes, const u64 *lhs, const u64 *rhs, const u64 *multiplicities,
                 const u64 *starts, u64 num_entries, u64 rows, u64 n, u64 *out) {
    if (num_entries > 0)
        k_tab_u32<<<grid(num_entries), 256>>>(opcodes, lhs, rhs, multiplicities, starts,
                                              num_entries, n, out);
    k_tab_u32_padding<<<grid(n), 256>>>(rows, n, out);
    CHK(cudaGetLastError());
    CHK(synchronize());
}
void gpu_gather_rows(const u64 *table, u64 ncols, u64 n, const u64 *rows, u64 num_rows, u64 *out) {
    k_gather_rows<<<grid(num_rows * ncols), 256>>>(table, ncols, n, rows, num_rows, out);
    CHK(synchronize());
}
void gpu_bitrev(const u64 *in, u64 *out, u64 ncols, int log_n) {
    k_bitrev<<<grid(ncols << log_n), 256>>>(in, out, ncols, log_n);
    CHK(synchronize());
}
}
