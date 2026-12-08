// The Bézout coefficients of the RAM table: for the polynomial `rp` whose
// roots are the `k` unique RAM pointers, and its formal derivative `fd`, the
// polynomials `a` and `b` of degrees less than `k - 1` and `k` with
// `a·rp + b·fd = 1`.
//
// Like Triton VM, this uses that `b` interpolates the inverses of `fd` on the
// roots, and that `a = (1 - fd·b) / rp`:
//
//  1. The roots' subproduct tree is built from the leafs to the root, which is
//     `rp`. A node's polynomial is kept as its values on as many roots of
//     unity as it takes to multiply it with its sibling.
//  2. `fd` is evaluated in all roots by the transposed algorithm of Bostan,
//     Lecerf, and Schost: the power sums of the roots, which are the
//     coefficients of the series `rev(fd) / rev(rp)`, are pushed down the
//     tree by middle products with the siblings' polynomials. What arrives
//     at a leaf is the value of `fd` in the leaf's root.
//  3. `b` is interpolated by going up the tree with the weights `1 / fd(r)²`.
//  4. The division for `a` is exact and done on the values on a coset.
//
// The number of leafs is `k` rounded up to a power of two, `K`. A leaf
// without a root has the polynomial 1. The node `c` of level `l`, where the
// leafs are level 0, covers the leafs `c·2^l` to `(c+1)·2^l - 1`.
//
// All polynomials' coefficients are in natural order; values on roots of
// unity are in bit-reversed order.
#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>

// ---- transforms ----
//
// `w[j]` is the `j`-th power of a root of unity of order `2^log_m`, or of its
// inverse for the inverse transforms. A transform of size `2h` uses every
// `2^log_m / 2h`-th of them.

// The last `log_s <= 10` layers of the forward transforms (decimation in
// frequency), or the first of the inverse transforms (decimation in time),
// of all the polynomials in `data`: those are transforms of contiguous
// runs of `2^log_s` elements. Results are multiplied by `scale` if that is
// not zero.
template <bool INVERSE>
__global__ void k_bz_ntt_chunk(u64 *data, u64 total, int log_s, const u64 *w, int log_m,
                               u64 scale) {
    __shared__ u64 sm[1024];
    u64 base = (u64)blockIdx.x * 1024;
    int count = total - base < 1024 ? (int)(total - base) : 1024;
    for (int e = threadIdx.x; e < count; e += blockDim.x) sm[e] = data[base + e];
    __syncthreads();
    for (int layer = 0; layer < log_s; layer++) {
        int lh = INVERSE ? layer : log_s - 1 - layer;
        int h = 1 << lh;
        for (int b = threadIdx.x; b < count / 2; b += blockDim.x) {
            int j = b & (h - 1);
            int i = ((b >> lh) << (lh + 1)) | j;
            u64 twiddle = w[(u64)j << (log_m - 1 - lh)];
            u64 u = sm[i], v = sm[i + h];
            if (INVERSE) {
                u64 t = mont_mul(v, twiddle);
                sm[i] = fadd(u, t);
                sm[i + h] = fsub(u, t);
            } else {
                sm[i] = fadd(u, v);
                sm[i + h] = mont_mul(fsub(u, v), twiddle);
            }
        }
        __syncthreads();
    }
    for (int e = threadIdx.x; e < count; e += blockDim.x)
        data[base + e] = scale ? mont_mul(sm[e], scale) : sm[e];
}

// The first `num_layers <= 9` layers of the forward transforms of size
// `2^log_s`, or the last of the inverse transforms. A block of threads
// handles 8 neighboring columns of the `2^num_layers` rows that the layers
// combine.
template <bool INVERSE>
__global__ void k_bz_ntt_wide(u64 *data, int log_s, int num_layers, const u64 *w, int log_m,
                              u64 scale) {
    __shared__ u64 sm[4096];
    const int LOG_G = 3, G = 1 << LOG_G;
    int log_t = log_s - num_layers;
    int rows = 1 << num_layers;
    u64 blocks_per_transform = 1ull << (log_t - LOG_G);
    u64 base = (blockIdx.x / blocks_per_transform) << log_s;
    u64 first_column = (blockIdx.x % blocks_per_transform) << LOG_G;
    int count = rows << LOG_G;
    for (int e = threadIdx.x; e < count; e += blockDim.x)
        sm[e] = data[base + ((u64)(e >> LOG_G) << log_t) + first_column + (e & (G - 1))];
    __syncthreads();
    for (int layer = 0; layer < num_layers; layer++) {
        int lh = INVERSE ? layer : num_layers - 1 - layer;
        int h = 1 << lh;
        for (int b = threadIdx.x; b < count / 2; b += blockDim.x) {
            int g = b & (G - 1);
            int r = b >> LOG_G;
            int i = ((r >> lh) << (lh + 1)) | (r & (h - 1));
            u64 j = ((u64)(r & (h - 1)) << log_t) + first_column + g;
            u64 twiddle = w[j << (log_m - 1 - lh - log_t)];
            u64 u = sm[(i << LOG_G) + g], v = sm[((i + h) << LOG_G) + g];
            if (INVERSE) {
                u64 t = mont_mul(v, twiddle);
                sm[(i << LOG_G) + g] = fadd(u, t);
                sm[((i + h) << LOG_G) + g] = fsub(u, t);
            } else {
                sm[(i << LOG_G) + g] = fadd(u, v);
                sm[((i + h) << LOG_G) + g] = mont_mul(fsub(u, v), twiddle);
            }
        }
        __syncthreads();
    }
    for (int e = threadIdx.x; e < count; e += blockDim.x) {
        u64 value = scale ? mont_mul(sm[e], scale) : sm[e];
        data[base + ((u64)(e >> LOG_G) << log_t) + first_column + (e & (G - 1))] = value;
    }
}

struct BezoutTransforms {
    const u64 *w, *w_inverse;
    int log_m;

    // 2^-i, for the inverse transforms
    const u64 *inverse_sizes;

    // The values, in bit-reversed order, of all polynomials of `2^log_s`
    // coefficients in `data`.
    void forward(u64 *data, u64 total, int log_s) const {
        while (log_s > 10) {
            int num_layers = log_s - 10 < 9 ? log_s - 10 : 9;
            u64 blocks = total >> (num_layers + 3);
            k_bz_ntt_wide<false><<<(unsigned)blocks, 256>>>(data, log_s, num_layers, w, log_m, 0);
            log_s -= num_layers;
        }
        k_bz_ntt_chunk<false><<<(unsigned)((total + 1023) / 1024), 256>>>(data, total, log_s, w,
                                                                         log_m, 0);
    }

    // The inverse of `forward`.
    void inverse(u64 *data, u64 total, int log_s) const {
        u64 scale = inverse_sizes[log_s];
        int done = log_s < 10 ? log_s : 10;
        k_bz_ntt_chunk<true><<<(unsigned)((total + 1023) / 1024), 256>>>(
            data, total, done, w_inverse, log_m, done == log_s ? scale : 0);
        while (done < log_s) {
            int num_layers = log_s - done < 9 ? log_s - done : 9;
            done += num_layers;
            u64 blocks = total >> (num_layers + 3);
            k_bz_ntt_wide<true><<<(unsigned)blocks, 256>>>(data, done, num_layers, w_inverse,
                                                           log_m, done == log_s ? scale : 0);
        }
    }
};

// ---- the tree ----

// The number of roots among the leafs of node `c` of the level whose nodes
// cover `d` leafs each.
__device__ __forceinline__ u64 bz_degree(u64 c, u64 d, u64 k) {
    u64 first = c * d;
    return first >= k ? 0 : k - first < d ? k - first : d;
}

// The leafs' polynomials `x - root`, or 1, as their values in 1 and -1.
__global__ void k_bz_leafs(const u64 *roots, u64 k, u64 num_leafs, u64 *out) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_leafs) return;
    bool has_root = i < k;
    out[2 * i] = has_root ? fsub(MONT_ONE, roots[i]) : MONT_ONE;
    out[2 * i + 1] = has_root ? fsub(fsub(0, MONT_ONE), roots[i]) : MONT_ONE;
}

// out[e] = a[e] · b[e]
__global__ void k_bz_mul(const u64 *a, const u64 *b, u64 len, u64 *out) {
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= len) return;
    out[e] = mont_mul(a[e], b[e]);
}

// The products of the values of sibling nodes: `s` values per node.
__global__ void k_bz_mul_siblings(const u64 *children, u64 s, u64 len, u64 *out) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= len) return;
    u64 parent = t / s, e = t % s;
    out[t] = mont_mul(children[2 * parent * s + e], children[(2 * parent + 1) * s + e]);
}

// The coefficients of the parents' polynomials, `2s` per parent, from those
// of the cyclic product of their children's polynomials, `s` per parent. The
// product's leading coefficient is the only one that wraps around; it is 1
// if both children have as many roots as leafs, and 0 otherwise.
__global__ void k_bz_parents(const u64 *products, u64 s, u64 len, u64 k, u64 *out) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= len) return;
    u64 parent = t / (2 * s), i = t % (2 * s);
    bool is_monic_of_full_degree = (parent + 1) * s <= k;
    u64 value = i < s ? products[parent * s + i] : 0;
    if (is_monic_of_full_degree && i == 0) value = fsub(value, MONT_ONE);
    if (is_monic_of_full_degree && i == s) value = MONT_ONE;
    out[t] = value;
}

// fd[i] = (i + 1) · rp[i + 1]
__global__ void k_bz_derivative(const u64 *rp, u64 k, u64 len, u64 *fd) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    fd[i] = i < k ? mont_mul(to_mont(i + 1), rp[i + 1]) : 0;
}

// ---- the inverse of rev(rp) as a power series, by Newton iteration ----

// a = rev(rp) mod x^2s, b = the inverse so far, which is correct mod x^s
__global__ void k_bz_newton_load(const u64 *rp, u64 k, const u64 *inverse, u64 s, u64 *a,
                                 u64 *b) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * s) return;
    a[i] = i <= k ? rp[k - i] : 0;
    b[i] = i < s ? inverse[i] : 0;
}

// out[i] = c[s + i] for i < s, and 0 for s <= i < 2s
__global__ void k_bz_newton_middle(const u64 *c, u64 s, u64 *out) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * s) return;
    out[i] = i < s ? c[s + i] : 0;
}

// inverse[s + i] = -c[i] for i < s
__global__ void k_bz_newton_update(const u64 *c, u64 s, u64 *inverse) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s) return;
    inverse[s + i] = fsub(0, c[i]);
}

// ---- evaluation of fd in the roots ----

// a = the inverse of rev(rp) mod x^k, b = rev(fd), both with `len`
// coefficients
__global__ void k_bz_power_sums_load(const u64 *inverse, const u64 *fd, u64 k, u64 len, u64 *a,
                                     u64 *b) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    a[i] = i < k ? inverse[i] : 0;
    b[i] = i < k ? fd[k - 1 - i] : 0;
}

// What the root of the tree pushes down: the power sums, reversed.
__global__ void k_bz_root_vector(const u64 *power_sums, u64 k, u64 len, u64 *out) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    out[i] = i < k ? power_sums[k - 1 - i] : 0;
}

// The values of the product of every parent's vector, `s` values per parent,
// with the polynomials of its children's siblings, `s` values per child.
__global__ void k_bz_down_mul(const u64 *parents, const u64 *tree, u64 s, u64 len, u64 *out) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= len) return;
    u64 child = t / s, e = t % s;
    out[t] = mont_mul(parents[(child >> 1) * s + e], tree[(child ^ 1) * s + e]);
}

// The children's vectors, of `d` elements each: the middle of the products,
// which start at the degree of the sibling's polynomial.
__global__ void k_bz_down_middle(const u64 *products, u64 d, u64 len, u64 k, u64 *out) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= len) return;
    u64 child = t / d, i = t % d;
    out[t] = products[child * 2 * d + bz_degree(child ^ 1, d, k) + i];
}

// ---- interpolation ----

// The weights 1 / fd(root)² of the leafs with a root, and 0 for the others.
__global__ void k_bz_weights(const u64 *fd_in_roots, u64 k, u64 len, u64 *out) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    u64 inverse = i < k ? finv(fd_in_roots[i]) : 0;
    out[i] = mont_mul(inverse, inverse);
}

// The nodes' numerators, `d` coefficients each, with as many zeros appended.
__global__ void k_bz_up_expand(const u64 *numerators, u64 d, u64 len, u64 *out) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= len) return;
    u64 node = t / (2 * d), i = t % (2 * d);
    out[t] = i < d ? numerators[node * d + i] : 0;
}

// The values of the parents' numerators: left numerator times right
// polynomial plus right numerator times left polynomial.
__global__ void k_bz_up_combine(const u64 *numerators, const u64 *tree, u64 s, u64 len, u64 *out) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= len) return;
    u64 parent = t / s, e = t % s;
    u64 left = 2 * parent * s + e, right = left + s;
    out[t] = fadd(mont_mul(numerators[left], tree[right]), mont_mul(numerators[right], tree[left]));
}

// ---- the other coefficient ----

// The coefficients of fd, b, and rp mod (x^len - offset^len), scaled by the
// powers of `offset`: their transforms are the values on a coset.
__global__ void k_bz_coset_load(const u64 *fd, const u64 *b, const u64 *rp, u64 len, u64 offset,
                                u64 offset_to_len, u64 *out) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    u64 power = fpow(offset, i);
    u64 rp_coefficient = i == 0 ? fadd(rp[0], mont_mul(rp[len], offset_to_len)) : rp[i];
    out[i] = mont_mul(fd[i], power);
    out[len + i] = mont_mul(b[i], power);
    out[2 * len + i] = mont_mul(rp_coefficient, power);
}

// out = (1 - fd·b) / rp. Sets the flag if rp is zero somewhere.
__global__ void k_bz_coset_divide(const u64 *values, u64 len, u64 *out, int *is_singular) {
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= len) return;
    u64 rp = values[2 * len + e];
    if (rp == 0) *is_singular = 1;
    u64 numerator = fsub(MONT_ONE, mont_mul(values[e], values[len + e]));
    out[e] = rp == 0 ? 0 : mont_mul(numerator, finv(rp));
}

// The two polynomials' first `k` coefficients; those of the first one are
// still scaled by the powers of the offset.
__global__ void k_bz_store(const u64 *scaled_a, const u64 *b, u64 k, u64 offset_inverse,
                           u64 *out_a, u64 *out_b) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;
    out_a[i] = mont_mul(scaled_a[i], fpow(offset_inverse, i));
    out_b[i] = b[i];
}

// roots[g] = the key of the rows of group `g`, as a field element
__global__ void k_bz_unique_keys(const u64 *keys, const u64 *perm, const u64 *groups, u64 len,
                                 u64 *roots) {
    u64 r = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= len) return;
    if (r > 0 && groups[r] == groups[r - 1]) return;
    roots[groups[r]] = to_mont(keys[perm[r]]);
}

// The number of elements of scratch memory that `bezout_coefficients` needs.
static u64 bezout_scratch_len(u64 k) {
    int log_leafs = 1;
    while ((1ull << log_leafs) < k) log_leafs++;
    return (u64)(log_leafs + 12) << (log_leafs + 1);
}

// The Bézout coefficients' `k` coefficients each, for `k > 0` unique roots.
// Returns false, without a result, if `rp` has a root on the coset.
static bool bezout_coefficients(const u64 *roots, u64 k, u64 *scratch, const BezoutTransforms &ntt,
                                u64 offset, u64 offset_to_len, u64 offset_inverse, u64 *out_a,
                                u64 *out_b) {
    int log_leafs = 1;
    while ((1ull << log_leafs) < k) log_leafs++;
    const u64 K = 1ull << log_leafs;
    if (ntt.log_m < log_leafs + 1) abort();

    // The tree's levels below the root, of 2K values each, are followed by
    // buffers of 2K elements.
    u64 *tree = scratch;
    u64 *next_buffer = scratch + (u64)log_leafs * 2 * K;
    auto buffer = [&](int num) {
        u64 *start = next_buffer;
        next_buffer += (u64)num * 2 * K;
        return start;
    };
    u64 *rp = buffer(1), *fd = buffer(1), *series = buffer(1);
    u64 *x = buffer(2), *y = buffer(1), *z = buffer(1);
    u64 *vector = buffer(1), *other_vector = buffer(1), *b = buffer(1);
    if (next_buffer > scratch + bezout_scratch_len(k)) abort();
    auto level = [&](int l) { return tree + (u64)l * 2 * K; };

    bool verbose = getenv("TVM_CUDA_VERBOSE") != nullptr;
    auto t0 = std::chrono::steady_clock::now();
    auto lap = [&](const char *what) {
        if (!verbose) return;
        CHK(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        fprintf(stderr, "  bezout %s: %.2f ms\n", what,
                std::chrono::duration<double, std::milli>(t1 - t0).count());
        t0 = t1;
    };

    // 1. the tree
    k_bz_leafs<<<grid(K), 256>>>(roots, k, K, level(0));
    for (int l = 0; l < log_leafs; l++) {
        u64 s = 2ull << l; // values per child
        k_bz_mul_siblings<<<grid(K), 256>>>(level(l), s, K, y);
        ntt.inverse(y, K, l + 1);
        bool is_root = l + 1 == log_leafs;
        u64 *parents = is_root ? rp : level(l + 1);
        k_bz_parents<<<grid(2 * K), 256>>>(y, s, 2 * K, k, parents);
        if (!is_root) ntt.forward(parents, 2 * K, l + 2);
    }
    k_bz_derivative<<<grid(K), 256>>>(rp, k, K, fd);
    lap("tree");

    // 2. the inverse of rev(rp) mod x^K: the precision doubles per step
    const u64 one = MONT_ONE;
    CHK(cudaMemcpy(series, &one, 8, cudaMemcpyHostToDevice));
    for (int log_s = 0; log_s < log_leafs; log_s++) {
        u64 s = 1ull << log_s;
        u64 *a = x, *e = x + 2 * s;
        k_bz_newton_load<<<grid(2 * s), 256>>>(rp, k, series, s, a, e);
        ntt.forward(x, 4 * s, log_s + 1);
        k_bz_mul<<<grid(2 * s), 256>>>(a, e, 2 * s, y);
        ntt.inverse(y, 2 * s, log_s + 1);
        k_bz_newton_middle<<<grid(2 * s), 256>>>(y, s, a);
        ntt.forward(a, 2 * s, log_s + 1);
        k_bz_mul<<<grid(2 * s), 256>>>(a, e, 2 * s, y);
        ntt.inverse(y, 2 * s, log_s + 1);
        k_bz_newton_update<<<grid(s), 256>>>(y, s, series);
    }

    lap("series inverse");

    // the power sums of the roots
    k_bz_power_sums_load<<<grid(2 * K), 256>>>(series, fd, k, 2 * K, x, x + 2 * K);
    ntt.forward(x, 4 * K, log_leafs + 1);
    k_bz_mul<<<grid(2 * K), 256>>>(x, x + 2 * K, 2 * K, y);
    ntt.inverse(y, 2 * K, log_leafs + 1);
    k_bz_root_vector<<<grid(K), 256>>>(y, k, K, vector);

    lap("power sums");

    // down the tree
    for (int l = log_leafs - 1; l >= 0; l--) {
        u64 d = 1ull << l;
        ntt.forward(vector, K, l + 1);
        k_bz_down_mul<<<grid(2 * K), 256>>>(vector, level(l), 2 * d, 2 * K, y);
        ntt.inverse(y, 2 * K, l + 1);
        k_bz_down_middle<<<grid(K), 256>>>(y, d, K, k, vector);
    }

    lap("down");

    // 3. up the tree
    k_bz_weights<<<grid(K), 256>>>(vector, k, K, other_vector);
    u64 *numerators = other_vector, *parents = vector;
    for (int l = 0; l < log_leafs; l++) {
        u64 d = 1ull << l;
        k_bz_up_expand<<<grid(2 * K), 256>>>(numerators, d, 2 * K, y);
        ntt.forward(y, 2 * K, l + 1);
        k_bz_up_combine<<<grid(K), 256>>>(y, level(l), 2 * d, K, parents);
        ntt.inverse(parents, K, l + 1);
        u64 *swap = numerators;
        numerators = parents;
        parents = swap;
    }
    CHK(cudaMemcpyAsync(b, numerators, K * 8, cudaMemcpyDeviceToDevice));

    lap("up");

    // 4. the other coefficient
    int *is_singular = (int *)z;
    CHK(cudaMemsetAsync(is_singular, 0, sizeof(int)));
    k_bz_coset_load<<<grid(K), 256>>>(fd, b, rp, K, offset, offset_to_len, x);
    ntt.forward(x, 3 * K, log_leafs);
    k_bz_coset_divide<<<grid(K), 256>>>(x, K, y, is_singular);
    ntt.inverse(y, K, log_leafs);
    k_bz_store<<<grid(k), 256>>>(y, b, k, offset_inverse, out_a, out_b);
    CHK(cudaGetLastError());
    lap("other coefficient");
    int singular;
    CHK(cudaMemcpy(&singular, is_singular, sizeof(int), cudaMemcpyDeviceToHost));
    return !singular;
}
