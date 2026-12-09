#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
typedef uint64_t u64;
typedef uint32_t u32;
static const u64 P = 0xFFFFFFFF00000001ull;

#define CHK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); abort(); } } while (0)

// Montgomery multiplication: a · b · 2^-64 mod P, canonical for canonical
// inputs.
//
// With P = 2^64 - 2^32 + 1 and the product hi · 2^64 + lo, the multiple of P
// that clears `lo` has the high half u = n - (n >> 32) for the 65-bit number
// n = lo + (lo << 32), and the result is hi - u, plus P if that is negative.
// With {c, n1, l0} the limbs of n, hi - u = (hi + n1 + c) - {n1, l0}.
//
// Carries and borrows travel in the carry flag; materializing them with
// comparisons takes several instructions more. The sum can only carry if
// the difference borrows, in which case the two cancel.
__device__ __forceinline__ u64 mont_mul(u64 a, u64 b) {
#ifdef TVM_PLAIN_MONT_MUL
    u64 lo = a * b, hi = __umul64hi(a, b);
    u64 a1 = lo + (lo << 32);
    u64 e = a1 < lo;
    u64 b1 = a1 - (a1 >> 32) - e;
    u64 r = hi - b1;
    u64 c = hi < b1;
    return r - 0xFFFFFFFFull * c;
#else
    u64 result;
    asm("{\n\t"
        ".reg .u64 lo, hi;\n\t"
        ".reg .u32 l0, l1, h0, h1, n1, w0, w1, o, r0, r1, m;\n\t"
        "mul.lo.u64 lo, %1, %2;\n\t"
        "mul.hi.u64 hi, %1, %2;\n\t"
        "mov.b64 {l0, l1}, lo;\n\t"
        "mov.b64 {h0, h1}, hi;\n\t"
        "add.cc.u32 n1, l1, l0;\n\t"   // carry c
        "addc.cc.u32 w0, h0, n1;\n\t"  // w = hi + n1 + c, carry o
        "addc.cc.u32 w1, h1, 0;\n\t"
        "addc.u32 o, 0, 0;\n\t"
        "sub.cc.u32 r0, w0, l0;\n\t"   // w - {n1, l0}, borrow q
        "subc.cc.u32 r1, w1, n1;\n\t"
        "subc.u32 m, o, 0;\n\t"        // o - q: 0, or 2^32 - 1 if negative
        "sub.cc.u32 r0, r0, m;\n\t"    // adding P is subtracting 2^32 - 1
        "subc.u32 r1, r1, 0;\n\t"
        "mov.b64 %0, {r0, r1};\n\t"
        "}"
        : "=l"(result)
        : "l"(a), "l"(b));
    return result;
#endif
}
// a - b mod P, canonical for canonical inputs: if the difference borrows, P
// is added, which is the same as subtracting 2^32 - 1. The borrow travels in
// the carry flag, like the carries in `mont_mul`.
__device__ __forceinline__ u64 fsub(u64 a, u64 b) {
#ifdef TVM_PLAIN_ADD
    u64 x = a - b;
    return a < b ? x + P : x;
#else
    u64 result;
    asm("{\n\t"
        ".reg .u32 a0, a1, b0, b1, r0, r1, m;\n\t"
        "mov.b64 {a0, a1}, %1;\n\t"
        "mov.b64 {b0, b1}, %2;\n\t"
        "sub.cc.u32 r0, a0, b0;\n\t"
        "subc.cc.u32 r1, a1, b1;\n\t"
        "subc.u32 m, 0, 0;\n\t"       // 0, or 2^32 - 1 if the difference borrowed
        "sub.cc.u32 r0, r0, m;\n\t"
        "subc.u32 r1, r1, 0;\n\t"
        "mov.b64 %0, {r0, r1};\n\t"
        "}"
        : "=l"(result)
        : "l"(a), "l"(b));
    return result;
#endif
}
// a + b mod P: a - (P - b), where P - b is b's negative.
__device__ __forceinline__ u64 fadd(u64 a, u64 b) {
#ifdef TVM_PLAIN_ADD
    u64 t = P - b;
    u64 x = a - t;
    return a < t ? x + P : x;
#else
    return fsub(a, P - b);
#endif
}


// ---- typed field elements, used by the generated constraint code ----------
struct B {
    u64 v;
    static __device__ __forceinline__ B zero() { return B{0}; }
};
__device__ __forceinline__ B operator+(B a, B b) { return B{fadd(a.v, b.v)}; }
__device__ __forceinline__ B operator-(B a, B b) { return B{fsub(a.v, b.v)}; }
__device__ __forceinline__ B operator-(B a) { return B{fsub(0, a.v)}; }
__device__ __forceinline__ B operator*(B a, B b) { return B{mont_mul(a.v, b.v)}; }

// Element of the extension field F_p[x] / (x^3 - x + 1).
struct X {
    u64 c0, c1, c2;
    static __device__ __forceinline__ X zero() { return X{0, 0, 0}; }
};
__device__ __forceinline__ X operator+(X a, X b) { return X{fadd(a.c0, b.c0), fadd(a.c1, b.c1), fadd(a.c2, b.c2)}; }
__device__ __forceinline__ X operator-(X a, X b) { return X{fsub(a.c0, b.c0), fsub(a.c1, b.c1), fsub(a.c2, b.c2)}; }
__device__ __forceinline__ X operator-(X a) { return X{fsub(0, a.c0), fsub(0, a.c1), fsub(0, a.c2)}; }
__device__ __forceinline__ X operator+(X a, B b) { return X{fadd(a.c0, b.v), a.c1, a.c2}; }
__device__ __forceinline__ X operator+(B a, X b) { return b + a; }
__device__ __forceinline__ X operator-(X a, B b) { return X{fsub(a.c0, b.v), a.c1, a.c2}; }
__device__ __forceinline__ X operator-(B a, X b) { return X{fsub(a.v, b.c0), fsub(0, b.c1), fsub(0, b.c2)}; }
__device__ __forceinline__ X operator*(X a, B b) { return X{mont_mul(a.c0, b.v), mont_mul(a.c1, b.v), mont_mul(a.c2, b.v)}; }
__device__ __forceinline__ X operator*(B a, X b) { return b * a; }
__device__ __forceinline__ X operator*(X a, X b) {
    u64 p00 = mont_mul(a.c0, b.c0), p01 = mont_mul(a.c0, b.c1), p02 = mont_mul(a.c0, b.c2);
    u64 p10 = mont_mul(a.c1, b.c0), p11 = mont_mul(a.c1, b.c1), p12 = mont_mul(a.c1, b.c2);
    u64 p20 = mont_mul(a.c2, b.c0), p21 = mont_mul(a.c2, b.c1), p22 = mont_mul(a.c2, b.c2);
    u64 c3 = fadd(p12, p21);
    u64 r0 = fsub(p00, c3);
    u64 r1 = fsub(fadd(fadd(p01, p10), c3), p22);
    u64 r2 = fadd(fadd(fadd(p02, p11), p20), p22);
    return X{r0, r1, r2};
}

// Column-major tables: column `col` of a table with `n` rows.
__device__ __forceinline__ B ldb(const u64 *t, u64 col, u64 n, u64 r) { return B{t[col * n + r]}; }
// Column `col` of a table of extension field elements, stored as three
// columns of base field elements.
__device__ __forceinline__ X ldx(const u64 *t, u64 col, u64 n, u64 r) {
    const u64 *p = t + 3 * col * n + r;
    return X{p[0], p[n], p[2 * n]};
}
__device__ __forceinline__ X ldw(const u64 *t, u64 i) { return X{t[3 * i], t[3 * i + 1], t[3 * i + 2]}; }

static inline unsigned grid(u64 threads) { return (unsigned)((threads + 255) / 256); }
