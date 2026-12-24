"""The array primitives of `summit.core.products` on an NVIDIA GPU, through CuPy.

Two-bit genotype codes cross the bus; everything else is formed on the GPU. The rounded columns are split into balanced
base-256 digits, x'q is one int8 x int8 -> int32 matrix product per run of people (cuBLAS), and one kernel joins the
digits in 64-bit integers, checks them and standardizes. Missing calls are summed by a kernel that visits only them, or
by extra rows of the matrix product where a variant misses many people.

Every product is checked with integers and no tolerance, against sums that other kernels form from the two-bit codes,
so that decoding is covered too. With random odd 64-bit weights u and modulo 2^64,

    transpose   u'(X'q) = (Xu)'q        forward   u'(q X') = (X (q'u))'        counts   u'(X'Y) = (Xu)'Y

and one wrong sum always shows. Sums of squares are fixed-point integers too, whose total over people follows from the
genotype counts. What fails is computed again once and then stops the run.

The checks cover the integers, from the codes on the GPU on; the few float64 operations that standardize a sum are not
checked. Of the codes and their counts, one variant in EVERY is compared with what the CPU gets from the same bytes, a
different one from block to block. That finds a kernel or a copy that fails for a run of variants, not a single wrong bit.

Kernels round with a fused multiply-add: b * scale is exact (scale is a power of two), and adding 1.5 * 2^23 (2^52 in
float64) leaves its nearest integer, ties to even, in the low bits. That is rint without the slow conversions.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Sequence

import numpy as np

from .devices import DeviceError
from .products import FINE, STANDARD, Block, Columns, ProductError, Products, factor_type, word_bits

DENSE_MISSING = 0.05                    # missing calls above this share are summed by the matrix product
SQUARE_BITS = 62                        # the word that holds one person's sum of squares
SPAN = 16                               # right-hand columns one form_digits block handles
SPREAD = 8                              # columns one thread of the sums over missing calls handles
RUNS = 256                              # people whose products add up in single precision
HELD = 1536                             # values of people a block of missing_grams copies to shared memory
PIECE = 1 << 26                         # bytes copied to the GPU at a time
EVERY = 128                             # one variant in EVERY is read on the CPU too
WIDEST = 65535                          # variants per block: a kernel launch has at most 65535 rows of blocks
ROWS = 16                               # cuBLAS is 4 times slower when an output column is not a multiple of 16 long
INSTALL = ("GPU runs need CuPy for the installed CUDA version: python -m pip install 'cupy-cuda12x[ctk]' (or "
           "cupy-cuda13x[ctk]), or conda install -c conda-forge cupy")

SOURCE = r"""
typedef unsigned int u32; typedef unsigned long long u64; typedef long long i64;
#define LOW 0x55555555u
#define TWO(w)  (~((w) | ((w) >> 1)) & LOW)
#define HET(w)  (((w) >> 1) & ~(w) & LOW)
#define MISS(w) ((w) & ~((w) >> 1) & LOW)
__device__ __forceinline__ u64 warp_sum(u64 v) {
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

// PLINK bytes -> words of the codes of 16 retained people, padded with code 3 (no column-5 allele).
extern "C" __global__ void load_codes(const unsigned char* raw, i64 stride, const int* rows, int whole, int n, int words,
                                      const int* order, i64 total, u32* out) {
    i64 id = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total) return;
    int j = id / words, k = id % words; u32 w = 0;
    const unsigned char* g = raw + (i64)order[j] * stride;
    for (int t = 0; t < 16; ++t) {
        int i = 16 * k + t; u32 c = 3;
        if (i < n) { int r = whole ? i : rows[i]; c = (g[r >> 2] >> (2 * (r & 3))) & 3; }
        w |= c << (2 * t);
    }
    out[id] = w;
}

// Missing, heterozygous and two-allele people of each variant.
extern "C" __global__ void count_codes(const u32* packed, int words, int* out) {
    int j = blockIdx.y, miss = 0, het = 0, two = 0;
    for (int k = (blockIdx.x * blockDim.x + threadIdx.x) * 8, e = k + 8; k < e && k < words; ++k) {
        u32 w = packed[(i64)j * words + k];
        miss += __popc(MISS(w)); het += __popc(HET(w)); two += __popc(TWO(w));
    }
    u64 a = warp_sum(((u64)miss << 32) | (u32)het), b = warp_sum((u64)two);
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(out + 3 * j, (int)(a >> 32)); atomicAdd(out + 3 * j + 1, (int)a); atomicAdd(out + 3 * j + 2, (int)b);
    }
}

// Allele counts (what = 0) or missing calls (what = 1) as bytes, one row per listed variant.
extern "C" __global__ void decode(const u32* packed, int words, int first, int count, const int* variants, i64 total,
                                  int what, u32* out) {
    i64 id = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total) return;
    u32 w = packed[(i64)variants[id / count] * words + first + id % count];
    u32 v = what ? MISS(w) : (TWO(w) << 1) | HET(w);
    for (int q = 0; q < 4; ++q) {
        u32 b = (v >> (8 * q)) & 0xff;
        b = (b | (b << 12)) & 0x000f000fu;
        out[4 * id + q] = (b | (b << 6)) & 0x03030303u;
    }
}

// one + sum_j (u_j x_ij + v_j missing_ij) modulo 2^64 over the listed variants, for the people of `count` words.
extern "C" __global__ void person_check(const u32* packed, int words, int first, int count, const int* variants,
                                        int listed, const u64* u, const u64* v, u64 one, u64* out) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count) return;
    u64 a[16];
    for (int t = 0; t < 16; ++t) a[t] = one;
    for (int j = 0; j < listed; ++j) {
        u32 w = packed[(i64)variants[j] * words + first + k], two = TWO(w), het = HET(w), miss = MISS(w);
        u64 uj = u[j], vj = v[j];
        for (int t = 0; t < 16; ++t) {
            u32 b = 1u << (2 * t);
            if (two & b) a[t] += 2 * uj; else if (het & b) a[t] += uj; else if (miss & b) a[t] += vj;
        }
    }
    for (int t = 0; t < 16; ++t) out[16 * k + t] = a[t];
}

// sum_i c_i x_ij and, after those of all variants, sum_i c_i missing_ij, modulo 2^64.
extern "C" __global__ void variant_check(const u32* packed, int words, int variants, const u64* c, u64* out) {
    int j = blockIdx.y; u64 sum = 0, lost = 0;
    for (int k = (blockIdx.x * blockDim.x + threadIdx.x) * 4, e = k + 4; k < e && k < words; ++k) {
        u32 w = packed[(i64)j * words + k], two = TWO(w), het = HET(w), miss = MISS(w);
        for (int t = 0; t < 16; ++t) {
            u32 b = 1u << (2 * t); u64 value = c[16 * k + t];
            if (two & b) sum += 2 * value; else if (het & b) sum += value; else if (miss & b) lost += value;
        }
    }
    sum = warp_sum(sum); lost = warp_sum(lost);
    if ((threadIdx.x & 31) == 0) { atomicAdd(out + j, sum); atomicAdd(out + variants + j, lost); }
}

// sum_j table_j[code] over the listed variants, for every person.
extern "C" __global__ void person_squares(const u32* packed, int words, int n, const int* variants, int count,
                                          const i64* table, i64* out) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= words) return;
    i64 a[16];
    for (int t = 0; t < 16; ++t) a[t] = 0;
    for (int j = 0; j < count; ++j) {
        u32 w = packed[(i64)variants[j] * words + k];
        const i64* value = table + 4 * j;
        for (int t = 0; t < 16; ++t) a[t] += value[(w >> (2 * t)) & 3];
    }
    for (int t = 0; t < 16; ++t) if (16 * k + t < n) out[16 * k + t] = a[t];
}

// Cholesky factors of symmetric matrices, and L^-1 of the sides appended to them. Matrix b lies in a[b], K x height:
// column p of the matrix, then row p of its sides. A column whose pivot is not above least[b mod kinds] becomes 0. The
// entries of a column below the pivot are divided among the threads; each barrier makes the writes before it visible.
extern "C" __global__ void factor_solve(double* a, int K, int height, const double* least, int kinds, int* lost) {
    double* m = a + (i64)blockIdx.x * K * height; const double* bound = least + (i64)(blockIdx.x % kinds) * K;
    int left_out = 0;
    for (int j = 0; j < K; ++j) {
        double* column = m + (i64)j * height;
        for (int i = j + threadIdx.x; i < height; i += blockDim.x) {
            double s = column[i];
            for (int p = 0; p < j; ++p) s = fma(-m[(i64)p * height + i], m[(i64)p * height + j], s);
            column[i] = s;
        }
        __syncthreads();
        double pivot = column[j]; bool keep = pivot > bound[j];
        double scale = keep ? 1.0 / sqrt(pivot) : 0.0;
        left_out += !keep;
        __syncthreads();
        for (int i = j + threadIdx.x; i < height; i += blockDim.x) column[i] *= scale;
        __syncthreads();
    }
    if (threadIdx.x == 0) lost[blockIdx.x] = left_out;
}

// out[r, i] += values[r, code of person i at variant variants[r]].
extern "C" __global__ void add_genotypes(const u32* packed, int words, int n, const int* variants, const double* values,
                                         double* out) {
    int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[(i64)r * n + i] += values[4 * r + ((packed[(i64)variants[r] * words + (i >> 4)] >> (2 * (i & 15))) & 3)];
}

__device__ __forceinline__ u64 join(const int* parts, i64 stride, int row, int rows, int digits, i64 column) {
    u64 v = 0;                                                      // rows of digit 0, then of digit 1, ...
    for (int d = 0; d < digits; ++d) v += (u64)(i64)parts[((i64)d * rows + row) * stride + column] << (8 * d);
    return v;
}

// g_j'b of one column and every variant from the digit products, with one * (sum of q) + sum_j (u_j x_j'q + v_j times
// the sum of q over missing calls) modulo 2^64 for the check. Columns of `parts`: variants, all people, and the
// missing calls of the variants whose `dense` is not negative.
extern "C" __global__ void join_transpose(const int* parts, i64 stride, int columns, int digits, int variants,
                                          const i64* missing, int sparse, const int* dense, const double* mean,
                                          const double* inverse, const double* unit, const u64* u, const u64* v, u64 one,
                                          double* out, u64* found) {
    int c = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    i64 all = (i64)join(parts, stride, c, columns, digits, variants);
    u64 check = j == 0 ? (u64)all * one : 0;
    if (j < variants) {
        i64 sum = (i64)join(parts, stride, c, columns, digits, j), lost = 0;
        if (dense[j] >= 0) lost = (i64)join(parts, stride, c, columns, digits, variants + 1 + dense[j]);
        else if (sparse) lost = missing[(i64)c * variants + j];
        double value = (double)(all - lost) * mean[j];
        value = (double)sum - value;
        value *= inverse[j];
        out[(i64)c * variants + j] = value * unit[c];
        check += (u64)sum * u[j] + (u64)lost * v[j];
    }
    check = warp_sum(check);
    if ((threadIdx.x & 31) == 0) atomicAdd(found + c, check);
}

// (joined digits - base) * unit for every column and person; `bad` is set where sum_c u_c times the joined digits is
// not the person's check.
extern "C" __global__ void join_forward(const int* parts, i64 stride, int columns, int digits, int people, const i64* base,
                                        const double* unit, const u64* u, const u64* check, double* out, int* bad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= people) return;
    u64 sum = 0;
    for (int c = 0; c < columns; ++c) {
        u64 v = join(parts, stride, c, columns, digits, i);
        sum += u[c] * v;
        out[(i64)c * people + i] = (double)((i64)v - base[c]) * unit[c];
    }
    if (sum != check[i]) *bad = 1;
}

#ifdef DIGITS
#if DIGITS == 3
typedef float real; typedef int word; typedef u32 uword;
#define BITS(b, scale) __float_as_int(fmaf(b, scale, 12582912.f))
#define ZERO 0x4B400000                                             // BITS of zero
#define BIAS 0x808080
#define ROUND(b) (fmaf(b, 1.f, 12582912.f) - 12582912.f)
#define FINER 4194304.f                                             // 2^W
#define RUN 448                                                     // words that add up in 32 bits
#else
typedef double real; typedef i64 word; typedef u64 uword;
#define BITS(b, scale) __double_as_longlong(fma(b, scale, 6755399441055744.0))
#define ZERO 0x4338000000000000LL
#define BIAS 0x8080808080LL
#define ROUND(b) (fma(b, 1.0, 6755399441055744.0) - 6755399441055744.0)
#define FINER 274877906944.0
#define RUN 4096
#endif

// ZERO + the word of b: rint(b * scale) or, in the second part, FINER times what that rounding leaves, rounded.
__device__ __forceinline__ word bits_of(real b, real scale) {
#if PART
    b *= scale; b -= ROUND(b);                                      // exact: scale is a power of two
    return BITS(b, FINER);
#else
    return BITS(b, scale);
#endif
}

// The balanced base-256 digits of the words q of left_if * right_is: rows [digit][s][f], one byte per person,
// and sum_i check_i q_i modulo 2^64 per column.
extern "C" __global__ void form_digits(const real* left, const real* right, int F, int S, int first, int people, int padded,
                                       int s0, int columns, const real* scale, const u64* check, signed char* out,
                                       u64* sums) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; bool on = i < people, write = i < padded;
    const real* l = left + (i64)(first + (on ? i : 0)) * F; const real* r = right + (i64)(first + (on ? i : 0)) * S + s0;
    u64 c = on ? check[first + i] : 0;
    i64 plane = (i64)columns * F * padded;
    for (int s = blockIdx.y * SPAN; s < (int)(blockIdx.y + 1) * SPAN && s < columns; ++s) {
        real value = r[s];
        for (int f = 0; f < F; ++f) {
            int column = s * F + f;
            real b = l[f] * value;
            word q = on ? bits_of(b, scale[column]) - ZERO : 0;
            word d = (q + BIAS) ^ BIAS;
            if (write) {
                signed char* o = out + (i64)column * padded + i;
                for (int g = 0; g < DIGITS; ++g) o[g * plane] = (signed char)(d >> (8 * g));
            }
            u64 part = warp_sum(c * (u64)(i64)q);
            if ((threadIdx.x & 31) == 0) atomicAdd(sums + column, part);
        }
    }
}

// Sum of q over the missing calls of each variant: `where` lists the words with a missing call, variant after variant.
// A thread keeps one right-hand column and SPREAD left-hand columns, so that only the person's factors are read inside
// the loop.
extern "C" __global__ void missing_sums(const u32* packed, int words, const int* where, const i64* offsets, int variants,
                                        const real* left, const real* right, int F, int S, int s0, int columns,
                                        const real* scale, i64* out) {
    int j = blockIdx.x, id = blockIdx.y * blockDim.x + threadIdx.x, s = id % columns, f0 = id / columns * SPREAD;
    if (offsets[j] == offsets[j + 1] || f0 >= F) return;
    int width = F - f0 < SPREAD ? F - f0 : SPREAD, calls = 0;
    real c[SPREAD]; uword a[SPREAD]; i64 whole[SPREAD];
    for (int f = 0; f < SPREAD; ++f) { c[f] = f < width ? scale[s * F + f0 + f] : 0; a[f] = 0; whole[f] = 0; }
    for (i64 p = offsets[j]; p < offsets[j + 1]; ++p) {
        int k = where[p];
        for (u32 m = MISS(packed[(i64)j * words + k]); m; m &= m - 1, ++calls) {
            i64 i = 16 * k + (__ffs(m) - 1) / 2;
            real value = right[i * S + s0 + s]; const real* l = left + i * F + f0;
            for (int f = 0; f < SPREAD; ++f) if (f < width) a[f] += (uword)bits_of(l[f] * value, c[f]);
        }
        if (calls > RUN - 16 || p + 1 == offsets[j + 1]) {
            for (int f = 0; f < SPREAD; ++f) { whole[f] += (i64)(word)(a[f] - (uword)calls * ZERO); a[f] = 0; }
            calls = 0;
        }
    }
    for (int f = 0; f < SPREAD; ++f) if (f < width) out[(i64)(s * F + f0 + f) * variants + j] = whole[f];
}

// out[j, p, b] = the sum over the people of variant j, people[offsets[j]] on, of left[first[p]] left[second[p]] right[b],
// without the second factor where second[p] < 0. A thread keeps one pair p and SPREAD columns b. T is the type of the
// products, added up in float64 RUNS people at a time.
__device__ __forceinline__ float fused(float a, float b, float c) { return fmaf(a, b, c); }
__device__ __forceinline__ double fused(double a, double b, double c) { return fma(a, b, c); }
template <typename T>
__device__ __forceinline__ void add_products(const int* people, const i64* offsets, const real* left, int A, const int* first,
                                             const int* second, int pairs, const real* right, int B, double* out) {
    int j = blockIdx.x, id = blockIdx.y * blockDim.x + threadIdx.x, p = id % pairs, b0 = id / pairs * SPREAD;
    if (b0 >= B) return;
    int width = B - b0 < SPREAD ? B - b0 : SPREAD, one = first[p], other = second[p];
    T a[SPREAD]; double whole[SPREAD];
    for (int b = 0; b < SPREAD; ++b) { a[b] = 0; whole[b] = 0; }
    for (i64 q = offsets[j], e = offsets[j + 1]; q < e; ) {
        for (i64 stop = q + RUNS < e ? q + RUNS : e; q < stop; ++q) {
            const real* l = left + (i64)people[q] * A; const real* r = right + (i64)people[q] * B + b0;
            T value = other < 0 ? (T)l[one] : (T)l[one] * (T)l[other];
            for (int b = 0; b < SPREAD; ++b) if (b < width) a[b] = fused(value, (T)r[b], a[b]);
        }
        for (int b = 0; b < SPREAD; ++b) { whole[b] += (double)a[b]; a[b] = 0; }
    }
    for (int b = 0; b < SPREAD; ++b) if (b < width) out[((i64)j * pairs + p) * B + b0 + b] = whole[b];
}

// out[j] = the K x K sums over the people of list j, people[offsets[j]] on, of left[a] left[b]. The rows of a few people at
// a time are copied to shared memory, where every thread adds up EACH pairs a >= b.
#define EACH 8
extern "C" __global__ void missing_grams(const int* people, const i64* offsets, const real* left, int K, double* out) {
    __shared__ real held[HELD];
    int j = blockIdx.x, rows = HELD / K, first[EACH], second[EACH]; double sum[EACH]; bool mine[EACH];
    for (int q = 0; q < EACH; ++q) {
        i64 p = ((i64)blockIdx.y * blockDim.x + threadIdx.x) * EACH + q;
        int a = (int)((sqrt(8.0 * p + 1.0) - 1.0) / 2.0);
        while ((i64)a * (a + 1) / 2 > p) --a;
        while ((i64)(a + 1) * (a + 2) / 2 <= p) ++a;
        mine[q] = a < K; first[q] = mine[q] ? a : 0; second[q] = mine[q] ? (int)(p - (i64)a * (a + 1) / 2) : 0; sum[q] = 0;
    }
    for (i64 q0 = offsets[j], e = offsets[j + 1]; q0 < e; q0 += rows) {
        int count = e - q0 < rows ? (int)(e - q0) : rows;
        for (int c = threadIdx.x; c < count * K; c += blockDim.x) held[c] = left[(i64)people[q0 + c / K] * K + c % K];
        __syncthreads();
        for (int t = 0; t < count * K; t += K)
            for (int q = 0; q < EACH; ++q) sum[q] = fma((double)held[t + first[q]], (double)held[t + second[q]], sum[q]);
        __syncthreads();
    }
    double* o = out + (i64)j * K * K;
    for (int q = 0; q < EACH; ++q) if (mine[q]) o[(i64)first[q] * K + second[q]] = o[(i64)second[q] * K + first[q]] = sum[q];
}
#define PRODUCTS (const int* people, const i64* offsets, const real* left, int A, const int* first, const int* second, \
                  int pairs, const real* right, int B, double* out)
extern "C" __global__ void missing_products PRODUCTS
{ add_products<real>(people, offsets, left, A, first, second, pairs, right, B, out); }
extern "C" __global__ void missing_products_wide PRODUCTS
{ add_products<double>(people, offsets, left, A, first, second, pairs, right, B, out); }
#endif
"""


def _padded(count: int, multiple: int) -> int:
    return -(-count // multiple) * multiple


def _cupy():
    try:
        import cupy
        import cupy_backends.cuda.libs.cublas  # noqa: F401
    except ImportError as error:
        raise DeviceError(f"{INSTALL} ({error})") from None
    return cupy


@lru_cache(maxsize=None)
def _module(digits: int, part: int):
    options = ("-std=c++14", "-fmad=false")
    if digits:
        options += (f"-DDIGITS={digits}", f"-DPART={part}", f"-DSPAN={SPAN}", f"-DSPREAD={SPREAD}", f"-DRUNS={RUNS}", f"-DHELD={HELD}")
    return _cupy().RawModule(code=SOURCE, options=options)


def gpu_count(required: bool = False) -> int:
    """GPUs CuPy can use. Without CuPy, a driver or a GPU the count is 0, or a DeviceError when one is `required`."""
    try:
        count = int(_cupy().cuda.runtime.getDeviceCount())
    except DeviceError:
        if required:
            raise
        count = 0
    except Exception as error:                                            # CuPy without a driver or a device
        if required:
            raise DeviceError(f"no usable NVIDIA GPU was found ({error})") from None
        count = 0
    if required and not count:
        raise DeviceError("no usable NVIDIA GPU was found")
    return count


def free_memory(number: int) -> int:
    """Free bytes of one GPU, after returning what CuPy keeps from earlier work in this process."""
    cp = _cupy()

    def read() -> int:
        gpu = cp.cuda.Device(number)
        gpu.use()
        cp.get_default_memory_pool().free_all_blocks()
        return int(gpu.mem_info[0])
    # On a thread of its own: `with Device(...)` ends by selecting the previous GPU, which starts a context there.
    with ThreadPoolExecutor(1) as thread:
        return thread.submit(read).result()


class CudaProducts(Products):
    def __init__(self, n_total: int, rows=None, *, device: str = "cuda", **options) -> None:
        gpu_count(required=True)
        cp = self.xp = _cupy()
        self.gpu = cp.cuda.Device(int(device.partition(":")[2] or 0))
        self.device = f"cuda:{self.gpu.id}"
        super().__init__(n_total, rows, **options)

    # ------------------------------------------------------------------------------------------------ primitives
    def _setup(self) -> None:
        cp = self.xp
        self.gpu.use()
        if self.n >= 1 << 23:
            raise ProductError("the GPU products add up to 8,388,607 people in 32 bits; this cohort is larger")
        self.words = (self.n + 15) // 16
        self.row_words = self.words
        self._rows = cp.asarray(self.rows if not self.whole else np.zeros(1), dtype=cp.int32)
        rng = np.random.default_rng(20261222)                             # weights of the integrity checks
        self._weights = lambda size: cp.asarray(rng.integers(0, 1 << 64, size, dtype=np.uint64) | np.uint64(1))
        self._blocks = 0

    def activate(self) -> None:
        """Make this GPU the current one of the calling thread."""
        self.gpu.use()

    def finish(self) -> None:
        self.xp.cuda.get_current_stream().synchronize()

    def free_memory(self) -> int:
        return free_memory(self.gpu.id)

    def to_host(self, values, out: np.ndarray | None = None) -> np.ndarray:
        return self.xp.ascontiguousarray(values).get(out=out)

    def host_buffer(self, shape, kind) -> np.ndarray:
        size = int(np.prod(shape))
        memory = self.xp.cuda.alloc_pinned_memory(size * np.dtype(kind).itemsize)
        return np.frombuffer(memory, dtype=kind, count=size).reshape(shape)

    def _run(self, name: str, items: int, group: int, *args, tasks: int = 1, digits: int = 0, part: int = 0) -> None:
        """Launch a kernel on `tasks` rows (blockIdx.y) of enough blocks of `group` threads to cover `items`."""
        _module(digits, part).get_function(name)(((items + group - 1) // group, tasks), (group, 1), args)

    def _place(self, values, kind):
        cp = self.xp
        if isinstance(values, cp.ndarray):
            return cp.array(values.reshape(values.shape[0], -1), dtype=kind, order="C", copy=True)
        # In pieces that are contiguous on the host: CuPy copies each through pinned memory of its size.
        values = np.asarray(values)
        values = values.reshape(values.shape[0], -1)
        out = cp.empty(values.shape, dtype=kind)
        source, target = (values.T, out.T) if values.flags.f_contiguous else (values, out)
        step = max(1, PIECE // max(1, source.itemsize * source.shape[1]))
        for a in range(0, len(source), step):
            target[a: a + step] = cp.asarray(source[a: a + step])
        return out

    def _read(self, packed: np.ndarray, order: np.ndarray):
        if order.size > WIDEST:
            raise ValueError(f"a GPU takes blocks of up to {WIDEST:,} variants, not {order.size:,}; give a smaller block size")
        some = np.arange(self._blocks % min(EVERY, order.size), order.size, EVERY)
        self._blocks += 1
        codes = Products._load(self, packed, order[some])
        counts = np.stack(Products._count(self, codes))
        for _ in range(2):
            found, found_counts = super()._read(packed, order)
            rows = self.xp.asnumpy(found[self.xp.asarray(some)]).view(np.uint8)              # both padded with code 3
            if (np.array_equal(rows[:, : codes.shape[1]], codes) and (rows[:, codes.shape[1]:] == 0xFF).all()
                    and np.array_equal(np.stack(found_counts)[:, some], counts)):
                return found, found_counts
            self.checks["recomputed_products"] += 1
        raise self._unreliable("reading a block of genotypes")

    def _load(self, packed: np.ndarray, order: np.ndarray):
        cp = self.xp
        width = order.size
        raw = cp.empty(packed.shape, dtype=cp.uint8)
        raw.set(np.ascontiguousarray(packed))
        order = cp.asarray(order, dtype=cp.int32)
        out = cp.empty((width, self.words), dtype=cp.uint32)
        self._run("load_codes", width * self.words, 256, raw, np.int64(packed.shape[1]), self._rows,
                  np.int32(self.whole), np.int32(self.n), np.int32(self.words), order, np.int64(out.size), out)
        return out

    def _count(self, packed):                                             # waits, so `packed` of _load is free again
        cp = self.xp
        out = cp.zeros((packed.shape[0], 3), dtype=cp.int32)
        self._run("count_codes", (self.words + 7) // 8, 256, packed, np.int32(self.words), out, tasks=packed.shape[0])
        return tuple(cp.asnumpy(out).astype(np.int64).T)

    def _codes_as_bytes(self, block: Block, variants, lo: int, hi: int, missing: bool, out) -> None:
        count = (hi - lo + 15) // 16
        self._run("decode", variants.size * count, 256, block.packed, np.int32(self.words), np.int32(lo // 16),
                  np.int32(count), variants, np.int64(variants.size * count), np.int32(missing), out)

    def _multiply(self, a, b, out, *, transpose: bool, add: bool) -> None:
        """int32 matrix product of byte rows: out[c, j] = sum_i a[j, i] b[c, i], or out[c, i] = sum_j a[j, i] b[c, j]."""
        from cupy.cuda import device
        from cupy_backends.cuda.libs import cublas
        one, beta = np.array(1, np.int32), np.array(int(add), np.int32)
        rows, inner = (a.shape[0], a.shape[1]) if transpose else (a.shape[1], a.shape[0])
        cublas.gemmEx(device.get_cublas_handle(), int(transpose), 0, rows, b.shape[0], inner, one.ctypes.data,
                      a.data.ptr, 3, a.shape[1], b.data.ptr, 3, b.shape[1], beta.ctypes.data, out.data.ptr, 10,
                      out.shape[1], cublas.CUBLAS_COMPUTE_32I, -1)

    def _missing_words(self, block: Block, skip: np.ndarray):
        """The code words with a missing call, as positions in their variant's row, variant after variant, and where
        those of each variant begin. The variants of `skip` are left out. Takes at most 4 bytes a word."""
        name = "missing", bool(skip.any())
        if name not in block.extra:
            cp = self.xp
            lost = np.where(skip, 0, self.n - block.observed)
            where = cp.empty(int(np.minimum(lost, self.words).sum()), dtype=cp.int32)
            offsets, step = np.zeros(block.width + 1, dtype=np.int64), max(1, (1 << 22) // self.words)
            for a in range(0, block.width, step):
                e = min(block.width, a + step)
                bits = block.packed[a:e]
                bits = bits & ~(bits >> 1) & 0x55555555
                if skip[a:e].any():
                    bits[cp.asarray(np.flatnonzero(skip[a:e]))] = 0
                at = cp.flatnonzero(bits) if lost[a:e].any() else np.empty(0)
                offsets[a + 1: e + 1] = offsets[a]
                if at.size:
                    where[offsets[a]: offsets[a] + at.size] = at % self.words
                    offsets[a + 1: e + 1] += cp.asnumpy(cp.searchsorted(at, cp.arange(1, e - a + 1) * self.words))
            block.extra[name] = where, cp.asarray(offsets)
        return block.extra[name]

    def _sparse_sums(self, block: Block, columns: Columns, a: int, e: int, part: int, scale, skip: np.ndarray):
        """The integer sums of the words over the missing calls of the variants outside `skip`: columns x variants."""
        width, left = block.width, columns.shape[1]
        out = self.xp.zeros(((e - a) * left, width), dtype=self.xp.int64)
        where, offsets = self._missing_words(block, skip)
        self._run("missing_sums", width * 128, 128, block.packed, np.int32(self.words), where, offsets, np.int32(width),
                  columns.left, columns.right, np.int32(left), np.int32(columns.shape[0]), np.int32(a), np.int32(e - a),
                  scale, out, tasks=((e - a) * -(-left // SPREAD) + 127) // 128, digits=columns.digits, part=part)
        return out

    def _scale(self, columns: Columns, a: int, e: int):
        cp = self.xp
        scale = cp.ldexp(cp.ones((), columns.right.dtype), word_bits(columns.digits) - columns.exponent[a:e])
        return cp.ascontiguousarray(scale.astype(columns.right.dtype))

    def _missing(self, block: Block, columns: Columns, s0: int, s1: int, part: int):
        """As on the CPU. With random odd weights v, sum_j v_j lost_jc = sum_i q_ic sum_j v_j missing_ij modulo 2^64."""
        cp = self.xp
        width, scale, none = block.width, self._scale(columns, s0, s1), np.zeros(block.width, dtype=bool)
        v = self._weights(width)
        for _ in range(2):
            check = self._person_check(block, cp.arange(width, dtype=cp.int32), cp.zeros(width, dtype=cp.uint64), v, 0, 0, self.n)
            expected = cp.zeros((s1 - s0) * columns.shape[1], dtype=cp.uint64)
            self._run("form_digits", self.n, 256, columns.left, columns.right, np.int32(columns.shape[1]),
                      np.int32(columns.shape[0]), np.int32(0), np.int32(self.n), np.int32(0), np.int32(s0), np.int32(s1 - s0),
                      scale, check, cp.empty(1, dtype=cp.int8), expected, tasks=(s1 - s0 + SPAN - 1) // SPAN,
                      digits=columns.digits, part=part)                   # the sums only: no digit is written
            out = self._sparse_sums(block, columns, s0, s1, part, scale, none)
            self.checks["checked_products"] += 1
            if bool(((out.view(cp.uint64) * v).sum(axis=1) == expected).all()):
                return out
            self.checks["recomputed_products"] += 1
            block.extra.clear()
        raise self._unreliable("a sum over missing calls")

    def _missing_products(self, people, offsets, left, first, second, right, wide: bool):
        cp = self.xp
        second = np.full(first.size, -1) if second is None else second
        out = cp.empty((offsets.size - 1, first.size, right.shape[1]))
        self._run("missing_products_wide" if wide else "missing_products", len(out) * 128, 128, people.astype(cp.int32),
                  cp.asarray(offsets), left, np.int32(left.shape[1]), cp.asarray(first, dtype=cp.int32),
                  cp.asarray(second, dtype=cp.int32), np.int32(first.size), right, np.int32(right.shape[1]), out,
                  tasks=(first.size * -(-right.shape[1] // SPREAD) + 127) // 128, digits=STANDARD if left.dtype == cp.float32 else FINE)
        return out

    def _missing_grams(self, people, offsets, left):
        cp, size = self.xp, left.shape[1]
        if size > HELD:
            raise ValueError(f"a GPU takes up to {HELD} covariate columns, not {size}")
        out = cp.empty((offsets.size - 1, size, size))
        self._run("missing_grams", len(out) * 256, 256, people.astype(cp.int32), cp.asarray(offsets), left, np.int32(size), out,
                  tasks=-(-size * (size + 1) // 2 // 2048), digits=STANDARD if left.dtype == cp.float32 else FINE)
        return out

    def _factor_solve(self, gram, sides, least):
        cp = self.xp
        m, size, columns = sides.shape
        held = cp.concatenate([gram, sides], axis=2)
        lost = cp.empty(m, dtype=cp.int32)
        self._run("factor_solve", m * 128, 128, held, np.int32(size), np.int32(size + columns), least, np.int32(len(least)), lost)
        return held[:, :, size:], lost

    def _person_check(self, block: Block, variants, u, v, one, lo: int, hi: int):
        """one + sum_j (u_j x_ij + v_j missing_ij) modulo 2^64 over `variants` for people lo..hi-1; the last word is padded
        with people who have no copies."""
        cp = self.xp
        count = (hi - lo + 15) // 16
        out = cp.empty(count * 16, dtype=cp.uint64)
        self._run("person_check", count, 256, block.packed, np.int32(self.words), np.int32(lo // 16), np.int32(count),
                  variants, np.int32(variants.size), u, v, np.uint64(one), out)
        return out

    def _transpose(self, block: Block, requests: Sequence[tuple[Columns, int, int, int]], repeated: bool = False):
        cp = self.xp
        width = block.width
        lost = self.n - block.observed
        dense = np.flatnonzero(lost > DENSE_MISSING * self.n)
        used = width + 1 + dense.size                                   # allele counts, ones, missing calls
        height = _padded(used, ROWS)
        place = np.full(width, -1, dtype=np.int32)
        place[dense] = np.arange(dense.size)
        every = cp.arange(width, dtype=cp.int32)
        u, v, one = self._weights(width), self._weights(width), np.uint64(int(self._weights(1)[0]))
        shared = dict(sparse=bool((lost[lost <= DENSE_MISSING * self.n] > 0).any()), dense=cp.asarray(place),
                      mean=cp.asarray(block.mean), inverse=cp.asarray(block.inverse_sd), u=u, v=v, one=one)
        check = self._person_check(block, every, u, v, one, 0, self.n)
        tiles = []
        for number, (columns, s0, s1, part) in enumerate(requests):
            step = max(1, self.scratch_bytes // (columns.digits * columns.shape[1] * self.chunk))
            for a in range(s0, s1, step):
                e = min(s1, a + step)
                count = (e - a) * columns.shape[1]
                tiles.append((number, columns, a, e, part, self._scale(columns, a, e),
                              cp.zeros((columns.digits * count, height), dtype=cp.int32), cp.zeros(count, dtype=cp.uint64)))
        dense_rows = cp.asarray(dense, dtype=cp.int32)
        for lo in range(0, self.n, self.chunk):
            hi = min(self.n, lo + self.chunk)
            padded = _padded(hi - lo, 16)
            plane = cp.empty((height, padded), dtype=cp.int8)
            self._codes_as_bytes(block, every, lo, hi, False, plane)
            plane[width] = 1
            plane[used:] = 0
            if dense.size:
                self._codes_as_bytes(block, dense_rows, lo, hi, True, plane[width + 1:])
            for _, columns, a, e, part, scale, product, sums in tiles:
                digits = cp.empty((product.shape[0], padded), dtype=cp.int8)
                self._run("form_digits", padded, 256, columns.left, columns.right,
                          np.int32(columns.shape[1]), np.int32(columns.shape[0]), np.int32(lo), np.int32(hi - lo),
                          np.int32(padded), np.int32(a), np.int32(e - a), scale, check, digits, sums,
                          tasks=(e - a + SPAN - 1) // SPAN, digits=columns.digits, part=part)
                self._multiply(plane, digits, product, transpose=True, add=True)
        del plane, digits, check
        for number, request in enumerate(requests):
            parts = []
            for index, tile in enumerate(tiles):
                if tile is not None and tile[0] == number:
                    parts.append(self._joined(block, tile, **shared))
                    tiles[index] = tile = None                          # frees the digit products
            self.checks["checked_products"] += len(parts)
            if not all(bool(part[1]) for part in parts):
                if repeated:
                    raise self._unreliable("a genotype product")
                self.checks["recomputed_products"] += 1
                block.extra.clear()
                yield from self._transpose(block, [request], repeated=True)
                continue
            yield parts[0][0] if len(parts) == 1 else cp.concatenate([part[0] for part in parts])

    def _unreliable(self, what: str) -> ProductError:
        return ProductError(f"{self.device}: {what} failed its integrity check twice; the GPU or its memory is not reliable")

    def _joined(self, block: Block, tile, *, sparse: bool, dense, mean, inverse, u, v, one):
        """g_j'b of one tile (columns x variants), and whether its check holds."""
        cp = self.xp
        width = block.width
        _, columns, a, e, part, scale, product, sums = tile
        missing = (self._sparse_sums(block, columns, a, e, part, scale, self.n - block.observed > DENSE_MISSING * self.n)
                   if sparse else cp.zeros(1, dtype=cp.int64))
        out, found = cp.empty((sums.size, width)), cp.zeros(sums.size, dtype=cp.uint64)
        self._run("join_transpose", width, 256, product, np.int64(product.shape[1]), np.int32(sums.size),
                  np.int32(columns.digits), np.int32(width), missing, np.int32(sparse), dense, mean, inverse,
                  self._units(columns, a, e, part), u, v, one, out, found, tasks=sums.size)
        return out, (found == sums).all()

    def _digits(self, words, digits: int, columns: int):
        """Balanced base-256 digits of int64 words (rows x columns), digit after digit, padded to `columns`."""
        cp = self.xp
        bias = sum(128 << 8 * d for d in range(digits))
        shifted = (words + bias) ^ bias
        out = cp.zeros((digits * words.shape[0], columns), dtype=cp.int8)
        for d in range(digits):
            out[d * words.shape[0]: (d + 1) * words.shape[0], : words.shape[1]] = (shifted >> 8 * d).astype(cp.int8)
        return out

    def _forward(self, block: Block, variants: np.ndarray, gaps: np.ndarray, words, base, unit):
        cp = self.xp
        count, used = words.shape
        height = _padded(used, ROWS)
        right = self._digits(words, FINE, height)
        u = self._weights(count)
        weights = (words.view(cp.uint64) * u[:, None]).sum(axis=0)
        absent = cp.zeros(variants.size, dtype=cp.uint64)
        listed, lacking = cp.asarray(variants, dtype=cp.int32), cp.asarray(variants[gaps], dtype=cp.int32)
        if gaps.size:
            absent[cp.asarray(gaps)] = weights[variants.size:]
        weights = weights[: variants.size]
        check = self._person_check(block, listed, weights, absent, 0, 0, self.n)
        for lo in range(0, self.n, self.chunk):
            hi = min(self.n, lo + self.chunk)
            for repeated in (False, True):
                if repeated:
                    self.checks["recomputed_products"] += 1
                expected = self._person_check(block, listed, weights, absent, 0, lo, hi) if repeated else check[lo:]
                plane = cp.empty((height, _padded(hi - lo, 16)), dtype=cp.int8)
                self._codes_as_bytes(block, listed, lo, hi, False, plane)
                if gaps.size:
                    self._codes_as_bytes(block, lacking, lo, hi, True, plane[variants.size:])
                plane[used:] = 0
                parts = cp.empty((right.shape[0], plane.shape[1]), dtype=cp.int32)
                self._multiply(plane, right, parts, transpose=False, add=False)
                out, bad = cp.empty((count, hi - lo)), cp.zeros(1, dtype=cp.int32)
                self._run("join_forward", hi - lo, 256, parts, np.int64(parts.shape[1]), np.int32(count), np.int32(FINE),
                          np.int32(hi - lo), base, unit, u, expected, out, bad)
                self.checks["checked_products"] += 1
                if not int(bad[0]):
                    break
            else:
                raise self._unreliable("a genotype product")
            yield lo, hi, out

    def _square_sums(self, block: Block, table: np.ndarray, weights: np.ndarray):
        cp = self.xp
        out = cp.zeros((weights.shape[0], self.n))
        people = np.stack([block.homozygous, self.n - block.observed, block.heterozygous,
                           block.observed - block.heterozygous - block.homozygous], axis=1)       # by two-bit code
        for k, weight in enumerate(weights):
            used = np.flatnonzero(weight)
            if not used.size:
                continue
            values = np.where(people[used] > 0, table[used] * weight[used, None], 0.0)
            scale = SQUARE_BITS - int(np.frexp(np.abs(values).max(axis=1).sum())[1])
            words = np.rint(np.ldexp(values, scale)).astype(np.int64)
            expected = int((people[used].astype(np.uint64) * words.astype(np.uint64)).sum())
            for _ in range(2):
                sums = cp.empty(self.n, dtype=cp.int64)
                self._run("person_squares", self.words, 256, block.packed, np.int32(self.words), np.int32(self.n),
                          cp.asarray(used, dtype=cp.int32), np.int32(used.size), cp.asarray(words), sums)
                self.checks["checked_products"] += 1
                if int(sums.view(cp.uint64).sum()) == expected:
                    break
                self.checks["recomputed_products"] += 1
            else:
                raise self._unreliable("a genotype product")
            out[k] = sums.astype(cp.float64) * np.ldexp(1.0, -scale)
        return out

    def _add_genotypes(self, block: Block, variants: np.ndarray, values: np.ndarray, out) -> None:
        cp = self.xp
        self._run("add_genotypes", self.n, 256, block.packed, np.int32(self.words), np.int32(self.n),
                  cp.asarray(variants, dtype=cp.int32), cp.asarray(values), out, tasks=variants.size)

    def _count_products(self, first: Block, second: Block, gaps_first: np.ndarray, gaps_second: np.ndarray):
        """As on the CPU."""
        cp = self.xp
        rows, width = first.width + gaps_first.size, second.width + gaps_second.size
        u = self._weights(rows)
        absent = cp.zeros(first.width, dtype=cp.uint64)
        if gaps_first.size:
            absent[cp.asarray(gaps_first)] = u[first.width:]
        for _ in range(2):
            person = self._person_check(first, cp.arange(first.width, dtype=cp.int32), u[: first.width], absent, 0, 0, self.n)
            expected = cp.zeros(2 * second.width, dtype=cp.uint64)
            self._run("variant_check", (self.words + 3) // 4, 256, second.packed, np.int32(self.words),
                      np.int32(second.width), person, expected, tasks=second.width)
            out = cp.zeros((_padded(rows, ROWS), _padded(width, ROWS)), dtype=cp.int32)
            for lo in range(0, self.n, self.chunk):
                hi = min(self.n, lo + self.chunk)
                a = self._counts(first, gaps_first, lo, hi)
                b = a if second is first else self._counts(second, gaps_second, lo, hi)
                self._multiply(b, a, out, transpose=True, add=True)
            found = cp.zeros(width, dtype=cp.uint64)
            for a in range(0, rows, 1024):
                e = min(rows, a + 1024)
                found += (out[a:e, :width].astype(cp.uint64) * u[a:e, None]).sum(axis=0)
            columns = cp.asarray(np.r_[np.arange(second.width), second.width + gaps_second])
            self.checks["checked_products"] += 1
            if bool((expected[columns] == found).all()):
                return out[:rows, :width]
            self.checks["recomputed_products"] += 1
        raise self._unreliable("a genotype product")

    def _counts(self, block: Block, gaps: np.ndarray, lo: int, hi: int):
        """Allele counts of every variant and missing calls of the variants `gaps`, then rows of zeros."""
        cp = self.xp
        used = block.width + gaps.size
        out = cp.empty((_padded(used, ROWS), _padded(hi - lo, 16)), dtype=cp.int8)
        out[used:] = 0
        self._codes_as_bytes(block, cp.arange(block.width, dtype=cp.int32), lo, hi, False, out)
        if gaps.size:
            self._codes_as_bytes(block, cp.asarray(gaps, dtype=cp.int32), lo, hi, True, out[block.width:])
        return out
