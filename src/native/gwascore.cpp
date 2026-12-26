// gwascore: kernels for `summit sumstats`, association tests on PLINK 1 .bed genotypes.
//
// Conventions shared with src/summit/gwas:
// - Analysis positions 0..n-1 are the people analysed, in the engine's order; row_byte[i] and row_shift[i] locate
//   person i in a variant's packed bytes. BED codes: 0 = homozygous A1 (.bim column 5), 1 = missing, 2 = heterozygous,
//   3 = homozygous A2.
// - x counts the minor allele of the analysed people (flip[j] = 1 when A1 is the major allele); missing calls are 0 in
//   decoded rows and listed separately, so that callers either drop them exactly or impute them.
// - Matrices are C-contiguous (row-major). Products accumulate in double.
#include "nb_utils.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <map>
#include <vector>

#ifdef GWLDCORE_USE_OPENMP
#include <omp.h>
#endif
#if defined(__GNUC__) && defined(__x86_64__)
#include <immintrin.h>
#endif

namespace {

inline int thread_count(int requested) { return requested < 1 ? 1 : requested; }

inline float minor_table(uint8_t code, bool flip) {
    // code: 0 hom A1, 1 missing, 2 het, 3 hom A2. Count A1 unless flipped.
    switch (code) {
        case 0: return flip ? 0.f : 2.f;
        case 2: return 1.f;
        case 3: return flip ? 2.f : 0.f;
        default: return 0.f;
    }
}

// ----------------------------------------------------------------------------------------------- decode
void count_block(nb_mat2c_ro<uint8_t> packed, nb_vec1_ro<uint32_t> row_byte, nb_vec1_ro<uint8_t> row_shift,
                 nb_vec1_ro<int32_t> atom_start, nb::ndarray<int32_t, nb::ndim<3>, nb::c_contig, nb::device::cpu> counts,
                 nb_vec1_rw<uint8_t> flip, int threads) {
    const int64_t b = static_cast<int64_t>(packed.shape(0));
    const int64_t bpv = static_cast<int64_t>(packed.shape(1));
    const int64_t n = static_cast<int64_t>(row_byte.shape(0));
    const int64_t A = static_cast<int64_t>(atom_start.shape(0)) - 1;
    if (row_shift.shape(0) != static_cast<size_t>(n) || A < 1 || atom_start(A) != n)
        throw std::invalid_argument("count_block: sample maps and atom boundaries disagree");
    if (counts.shape(0) != static_cast<size_t>(b) || counts.shape(1) != static_cast<size_t>(A) || counts.shape(2) != 4
        || flip.shape(0) != static_cast<size_t>(b))
        throw std::invalid_argument("count_block: output shapes");
    const uint8_t* P = packed.data();
    const uint32_t* RB = row_byte.data();
    const uint8_t* RS = row_shift.data();
    const int32_t* AS = atom_start.data();
    int32_t* C = counts.data();
    uint8_t* F = flip.data();
    for (int64_t i = 0; i < n; ++i)
        if (static_cast<int64_t>(RB[i]) >= bpv) throw std::invalid_argument("count_block: sample beyond the packed row");
    nb::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic, 4) num_threads(thread_count(threads))
    for (int64_t v = 0; v < b; ++v) {
        const uint8_t* bytes = P + v * bpv;
        int32_t* cnt = C + v * A * 4;
        int64_t tot_a1 = 0, tot_obs = 0;
        for (int64_t a = 0; a < A; ++a) {
            int32_t het = 0, hom = 0, mis = 0;
            for (int64_t i = AS[a]; i < AS[a + 1]; ++i) {
                const uint8_t c = (bytes[RB[i]] >> RS[i]) & 3u;
                het += (c == 2u);
                hom += (c == 0u);
                mis += (c == 1u);
            }
            const int32_t nn = AS[a + 1] - AS[a];
            cnt[a * 4 + 0] = nn - mis;
            cnt[a * 4 + 1] = het;
            cnt[a * 4 + 2] = hom;
            cnt[a * 4 + 3] = mis;
            tot_a1 += 2 * static_cast<int64_t>(hom) + het;
            tot_obs += nn - mis;
        }
        F[v] = static_cast<uint8_t>(tot_a1 > tot_obs);  // frequency of A1 above 0.5: count A2 instead
    }
}

void fill_block(nb_mat2c_ro<uint8_t> packed, nb_vec1_ro<uint32_t> row_byte, nb_vec1_ro<uint8_t> row_shift,
                nb_vec1_ro<uint8_t> flip, nb_vec1_ro<int32_t> dense_slot, nb_mat2c_rw<float> dense,
                nb_vec1_ro<int64_t> car_ptr, nb_vec1_rw<int32_t> car_idx, nb_vec1_rw<uint8_t> car_val,
                nb_vec1_ro<int64_t> mis_ptr, nb_vec1_rw<int32_t> mis_idx, int threads) {
    const int64_t b = static_cast<int64_t>(packed.shape(0));
    const int64_t n = static_cast<int64_t>(row_byte.shape(0));
    if (flip.shape(0) != static_cast<size_t>(b) || dense_slot.shape(0) != static_cast<size_t>(b)
        || car_ptr.shape(0) != static_cast<size_t>(b + 1) || mis_ptr.shape(0) != static_cast<size_t>(b + 1))
        throw std::invalid_argument("fill_block: shapes");
    if (dense.shape(1) != static_cast<size_t>(n) && dense.shape(0) > 0)
        throw std::invalid_argument("fill_block: dense rows must have one column per person");
    if (car_idx.shape(0) < static_cast<size_t>(car_ptr(b)) || car_val.shape(0) < static_cast<size_t>(car_ptr(b))
        || mis_idx.shape(0) < static_cast<size_t>(mis_ptr(b)))
        throw std::invalid_argument("fill_block: list buffers too small");
    const int64_t nd = static_cast<int64_t>(dense.shape(0));
    const uint8_t* P = packed.data();
    const int64_t bpv = static_cast<int64_t>(packed.shape(1));
    const uint32_t* RB = row_byte.data();
    const uint8_t* RS = row_shift.data();
    const uint8_t* FL = flip.data();
    const int32_t* DS = dense_slot.data();
    float* D = dense.data();
    const int64_t* CP = car_ptr.data();
    int32_t* CI = car_idx.data();
    uint8_t* CV = car_val.data();
    const int64_t* MP = mis_ptr.data();
    int32_t* MI = mis_idx.data();
    for (int64_t v = 0; v < b; ++v)
        if (DS[v] >= nd) throw std::invalid_argument("fill_block: dense slot out of range");
    bool bad = false;
    {
        nb::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic, 4) num_threads(thread_count(threads)) reduction(|| : bad)
        for (int64_t v = 0; v < b; ++v) {
            const uint8_t* bytes = P + v * bpv;
            const bool f = FL[v] != 0;
            float* row = DS[v] >= 0 ? D + static_cast<int64_t>(DS[v]) * n : nullptr;
            const bool carriers = CP[v + 1] > CP[v];
            int64_t cq = CP[v], mq = MP[v];
            for (int64_t i = 0; i < n; ++i) {
                const uint8_t c = (bytes[RB[i]] >> RS[i]) & 3u;
                const float x = minor_table(c, f);
                if (row) row[i] = x;
                if (carriers && x > 0.f) {
                    if (cq < CP[v + 1]) { CI[cq] = static_cast<int32_t>(i); CV[cq] = static_cast<uint8_t>(x); }
                    ++cq;
                }
                if (c == 1u) {
                    if (mq < MP[v + 1]) MI[mq] = static_cast<int32_t>(i);
                    ++mq;
                }
            }
            if ((carriers && cq != CP[v + 1]) || mq != MP[v + 1]) bad = true;
        }
    }
    if (bad) throw std::runtime_error("fill_block: carrier or missing-call counts differ from the count pass");
}

// ----------------------------------------------------------------------------------------- sparse products
// out[v, g, :] += sum over listed people i of variant v in group g of val * W[i, :]. Lists are sorted by person.
// Threads take chunks of variants; inside a chunk the person axis is walked in tiles so that W rows stay in cache.
// W is float (partial sums over a tile in float, flushed to double) or double (double throughout).
template <typename T>
void csr_product(nb_vec1_ro<int64_t> ptr, nb_vec1_ro<int32_t> idx, nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig,
                 nb::device::cpu> val, bool squared, nb_mat2c_ro<T> W, nb_vec1_ro<int32_t> group_start,
                 nb::ndarray<double, nb::ndim<3>, nb::c_contig, nb::device::cpu> out, int64_t tile, int threads) {
    const int64_t b = static_cast<int64_t>(ptr.shape(0)) - 1;
    const int64_t n = static_cast<int64_t>(W.shape(0));
    const int64_t C = static_cast<int64_t>(W.shape(1));
    const int64_t G = static_cast<int64_t>(group_start.shape(0)) - 1;
    const bool has_val = val.shape(0) > 0;
    if (G < 1 || group_start(0) != 0 || group_start(G) != n)
        throw std::invalid_argument("csr_product: groups must cover the people");
    if (out.shape(0) != static_cast<size_t>(b) || out.shape(1) != static_cast<size_t>(G)
        || out.shape(2) != static_cast<size_t>(C))
        throw std::invalid_argument("csr_product: output shape");
    if (has_val && val.shape(0) < static_cast<size_t>(ptr(b))) throw std::invalid_argument("csr_product: values");
    if (idx.shape(0) < static_cast<size_t>(ptr(b))) throw std::invalid_argument("csr_product: indices");
    const int64_t* PT = ptr.data();
    const int32_t* IX = idx.data();
    const uint8_t* VL = has_val ? val.data() : nullptr;
    const T* Wd = W.data();
    const int32_t* GS = group_start.data();
    double* O = out.data();
    for (int64_t q = 0; q < PT[b]; ++q)
        if (IX[q] < 0 || IX[q] >= n) throw std::invalid_argument("csr_product: index out of range");
    if (tile < 64) tile = 64;
    const int64_t chunk = 32;
    nb::gil_scoped_release release;
#pragma omp parallel num_threads(thread_count(threads))
    {
        std::vector<int64_t> cur(chunk), grp(chunk);
        std::vector<T> acc(static_cast<size_t>(chunk * C));
#pragma omp for schedule(dynamic, 1)
        for (int64_t v0 = 0; v0 < b; v0 += chunk) {
            const int64_t v1 = std::min(b, v0 + chunk);
            for (int64_t v = v0; v < v1; ++v) { cur[v - v0] = PT[v]; grp[v - v0] = 0; }
            for (int64_t r0 = 0; r0 < n; r0 += tile) {
                const int64_t r1 = std::min(n, r0 + tile);
                for (int64_t v = v0; v < v1; ++v) {
                    int64_t q = cur[v - v0];
                    const int64_t e = PT[v + 1];
                    if (q >= e || IX[q] >= r1) continue;
                    int64_t g = grp[v - v0];
                    T* a = acc.data() + (v - v0) * C;
                    std::fill(a, a + C, T(0));
                    for (; q < e && IX[q] < r1; ++q) {
                        const int64_t i = IX[q];
                        if (i >= GS[g + 1]) {
                            double* o = O + (v * G + g) * C;
                            for (int64_t k = 0; k < C; ++k) { o[k] += a[k]; a[k] = T(0); }
                            while (i >= GS[g + 1]) ++g;
                        }
                        T s = VL ? static_cast<T>(VL[q]) : T(1);
                        if (squared) s *= s;
                        const T* w = Wd + i * C;
#pragma omp simd
                        for (int64_t k = 0; k < C; ++k) a[k] += s * w[k];
                    }
                    double* o = O + (v * G + g) * C;
                    for (int64_t k = 0; k < C; ++k) o[k] += a[k];
                    cur[v - v0] = q;
                    grp[v - v0] = g;
                }
            }
        }
    }
}

// out[v, t, :] += sign * val * C[i, :] for every listed person i of variant v and every (trait t, sign) correction of i.
// Used for the people whose trait-missingness pattern differs from their anchor group's.
template <typename T>
void csr_corrections(nb_vec1_ro<int64_t> ptr, nb_vec1_ro<int32_t> idx, nb::ndarray<const uint8_t, nb::ndim<1>,
                     nb::c_contig, nb::device::cpu> val, nb_vec1_ro<int64_t> corr_ptr, nb_vec1_ro<int32_t> corr_trait,
                     nb_vec1_ro<int8_t> corr_sign, nb_mat2c_ro<T> C,
                     nb::ndarray<double, nb::ndim<3>, nb::c_contig, nb::device::cpu> out, int threads) {
    const int64_t b = static_cast<int64_t>(ptr.shape(0)) - 1;
    const int64_t n = static_cast<int64_t>(C.shape(0));
    const int64_t k = static_cast<int64_t>(C.shape(1));
    const int64_t P = static_cast<int64_t>(out.shape(1));
    const bool has_val = val.shape(0) > 0;
    if (corr_ptr.shape(0) != static_cast<size_t>(n + 1) || out.shape(0) != static_cast<size_t>(b)
        || out.shape(2) != static_cast<size_t>(k))
        throw std::invalid_argument("csr_corrections: shapes");
    const int64_t* PT = ptr.data();
    const int32_t* IX = idx.data();
    const uint8_t* VL = has_val ? val.data() : nullptr;
    const int64_t* CP = corr_ptr.data();
    const int32_t* CT = corr_trait.data();
    const int8_t* CS = corr_sign.data();
    const T* Cd = C.data();
    double* O = out.data();
    for (int64_t q = 0; q < PT[b]; ++q)
        if (IX[q] < 0 || IX[q] >= n) throw std::invalid_argument("csr_corrections: index out of range");
    for (int64_t c = 0; c < CP[n]; ++c)
        if (CT[c] < 0 || CT[c] >= P) throw std::invalid_argument("csr_corrections: trait out of range");
    nb::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic, 16) num_threads(thread_count(threads))
    for (int64_t v = 0; v < b; ++v) {
        for (int64_t q = PT[v]; q < PT[v + 1]; ++q) {
            const int64_t i = IX[q];
            if (CP[i + 1] == CP[i]) continue;
            const double x = VL ? static_cast<double>(VL[q]) : 1.0;
            const T* c = Cd + i * k;
            for (int64_t e = CP[i]; e < CP[i + 1]; ++e) {
                double* o = O + (v * P + CT[e]) * k;
                const double s = x * static_cast<double>(CS[e]);
                for (int64_t j = 0; j < k; ++j) o[j] += s * c[j];
            }
        }
    }
}

// ------------------------------------------------------------------- linear model: exact drop of missing calls
// For every variant with missing calls and every trait, the people with a missing call are removed from the regression
// exactly (PLINK 2's rule): H' = H_t - G_t, with G_t the covariate cross-products of the dropped people of trait t,
// then u' = u + w'H'^{-1} f, xPx' = s2 - w'H'^{-1} w, yPy' = yPy - e - f'H'^{-1} f (section 9.6 of the design notes).
// Trait membership: anchor groups (group_start, OG) plus per-person corrections (corr_ptr, corr_trait, corr_sign).
// Solves A x = rhs and returns how many columns were left out (x = 0 there): those whose pivot is at most `tolerance`
// times the pivot `full` they have before anyone is dropped. Their factor is infinite, so every division by it gives 0.
int solve_kept(int K, std::vector<double>& A, const double* full, double tolerance, double* rhs, int nrhs) {
    // A is K x K row-major, overwritten by its Cholesky factor; rhs is K x nrhs row-major.
    int lost = 0;
    for (int j = 0; j < K; ++j) {
        double d = A[j * K + j];
        for (int k = 0; k < j; ++k) d -= A[j * K + k] * A[j * K + k];
        const bool keep = d > tolerance * full[j];
        lost += !keep;
        d = keep ? std::sqrt(d) : std::numeric_limits<double>::infinity();
        A[j * K + j] = d;
        for (int i = j + 1; i < K; ++i) {
            double s = A[i * K + j];
            for (int k = 0; k < j; ++k) s -= A[i * K + k] * A[j * K + k];
            A[i * K + j] = s / d;
        }
    }
    for (int c = 0; c < nrhs; ++c) {
        for (int i = 0; i < K; ++i) {
            double s = rhs[i * nrhs + c];
            for (int k = 0; k < i; ++k) s -= A[i * K + k] * rhs[k * nrhs + c];
            rhs[i * nrhs + c] = s / A[i * K + i];
        }
        for (int i = K - 1; i >= 0; --i) {
            double s = rhs[i * nrhs + c];
            for (int k = i + 1; k < K; ++k) s -= A[k * K + i] * rhs[k * nrhs + c];
            rhs[i * nrhs + c] = s / A[i * K + i];
        }
    }
    return lost;
}

using arr3d = nb::ndarray<double, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
using arr3d_ro = nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu>;

void ols_missing_downdate(nb_vec1_ro<int64_t> mis_ptr, nb_vec1_ro<int32_t> mis_idx, nb_mat2c_ro<double> Z,
                          nb_mat2c_ro<double> Ytilde, nb_vec1_ro<int32_t> group_start, nb_mat2c_ro<uint8_t> OG,
                          nb_vec1_ro<int64_t> corr_ptr, nb_vec1_ro<int32_t> corr_trait, nb_vec1_ro<int8_t> corr_sign,
                          nb_mat2c_ro<uint8_t> colmask, arr3d_ro H, nb_mat2c_ro<double> pivots, double tolerance,
                          arr3d_ro w, nb_mat2c_ro<double> s2, nb_vec1_ro<double> yPy, nb_mat2c_rw<double> u,
                          nb_mat2c_rw<double> xPx, nb_mat2c_rw<double> yy, nb_mat2c_rw<double> lost, int threads) {
    const int64_t b = static_cast<int64_t>(mis_ptr.shape(0)) - 1;
    const int64_t n = static_cast<int64_t>(Z.shape(0));
    const int K = static_cast<int>(Z.shape(1));
    const int64_t P = static_cast<int64_t>(Ytilde.shape(1));
    const int64_t G = static_cast<int64_t>(group_start.shape(0)) - 1;
    if (Ytilde.shape(0) != static_cast<size_t>(n) || OG.shape(0) != static_cast<size_t>(G)
        || OG.shape(1) != static_cast<size_t>(P) || corr_ptr.shape(0) != static_cast<size_t>(n + 1)
        || colmask.shape(0) != static_cast<size_t>(P) || colmask.shape(1) != static_cast<size_t>(K)
        || H.shape(0) != static_cast<size_t>(P) || H.shape(1) != static_cast<size_t>(K) || H.shape(2) != static_cast<size_t>(K)
        || w.shape(0) != static_cast<size_t>(b) || w.shape(1) != static_cast<size_t>(P) || w.shape(2) != static_cast<size_t>(K)
        || s2.shape(0) != static_cast<size_t>(b) || s2.shape(1) != static_cast<size_t>(P) || yPy.shape(0) != static_cast<size_t>(P)
        || u.shape(0) != static_cast<size_t>(b) || xPx.shape(0) != static_cast<size_t>(b) || yy.shape(0) != static_cast<size_t>(b)
        || pivots.shape(0) != static_cast<size_t>(P) || pivots.shape(1) != static_cast<size_t>(K)
        || lost.shape(0) != static_cast<size_t>(b) || lost.shape(1) != static_cast<size_t>(P))
        throw std::invalid_argument("ols_missing_downdate: shapes");
    const int64_t* MP = mis_ptr.data();
    const int32_t* MI = mis_idx.data();
    const double* Zd = Z.data();
    const double* Yd = Ytilde.data();
    const int32_t* GS = group_start.data();
    const uint8_t* OGd = OG.data();
    const int64_t* CP = corr_ptr.data();
    const int32_t* CT = corr_trait.data();
    const int8_t* CS = corr_sign.data();
    const uint8_t* CM = colmask.data();
    const double* Hd = H.data();
    const double* wd = w.data();
    const double* s2d = s2.data();
    const double* yPyd = yPy.data();
    double* ud = u.data();
    double* xd = xPx.data();
    double* yd = yy.data();
    const double* full = pivots.data();
    double* LD = lost.data();
    nb::gil_scoped_release release;
#pragma omp parallel num_threads(thread_count(threads))
    {
        std::vector<double> Gg(static_cast<size_t>(G * K * K)), Gt(static_cast<size_t>(P * K * K));
        std::vector<double> F(static_cast<size_t>(K * P)), e(P), A(static_cast<size_t>(K * K)), rhs(static_cast<size_t>(2 * K)),
            sol(static_cast<size_t>(2 * K));
        std::vector<uint8_t> touched(P), present(G);
#pragma omp for schedule(dynamic, 8)
        for (int64_t v = 0; v < b; ++v) {
            if (MP[v + 1] == MP[v]) continue;
            std::fill(Gg.begin(), Gg.end(), 0.0);
            std::fill(Gt.begin(), Gt.end(), 0.0);
            std::fill(F.begin(), F.end(), 0.0);
            std::fill(e.begin(), e.end(), 0.0);
            std::fill(touched.begin(), touched.end(), 0);
            std::fill(present.begin(), present.end(), 0);
            int64_t g = 0;
            for (int64_t q = MP[v]; q < MP[v + 1]; ++q) {
                const int64_t i = MI[q];
                while (i >= GS[g + 1]) ++g;
                present[g] = 1;
                const double* z = Zd + i * K;
                double* Gp = Gg.data() + g * K * K;
                for (int k = 0; k < K; ++k)
                    for (int l = 0; l <= k; ++l) Gp[k * K + l] += z[k] * z[l];
                const double* y = Yd + i * P;
                for (int64_t t = 0; t < P; ++t) {
                    if (y[t] == 0.0) continue;
                    for (int k = 0; k < K; ++k) F[k * P + t] += z[k] * y[t];
                    e[t] += y[t] * y[t];
                }
                for (int64_t c = CP[i]; c < CP[i + 1]; ++c) {
                    const int64_t t = CT[c];
                    const double s = static_cast<double>(CS[c]);
                    double* Gq = Gt.data() + t * K * K;
                    for (int k = 0; k < K; ++k)
                        for (int l = 0; l <= k; ++l) Gq[k * K + l] += s * z[k] * z[l];
                    touched[t] = 1;
                }
            }
            for (int64_t gg = 0; gg < G; ++gg) {
                if (!present[gg]) continue;
                const double* Gp = Gg.data() + gg * K * K;
                for (int64_t t = 0; t < P; ++t) {
                    if (!OGd[gg * P + t]) continue;
                    double* Gq = Gt.data() + t * K * K;
                    for (int k = 0; k < K; ++k)
                        for (int l = 0; l <= k; ++l) Gq[k * K + l] += Gp[k * K + l];
                    touched[t] = 1;
                }
            }
            for (int64_t t = 0; t < P; ++t) {
                if (!touched[t]) continue;
                const uint8_t* mask = CM + t * K;
                const double* Ht = Hd + t * K * K;
                const double* Gq = Gt.data() + t * K * K;
                for (int k = 0; k < K; ++k)
                    for (int l = 0; l < K; ++l) {
                        const int hi = std::max(k, l), lo = std::min(k, l);
                        const double gkl = (mask[k] && mask[l]) ? Gq[hi * K + lo] : 0.0;
                        A[k * K + l] = Ht[k * K + l] - gkl;
                    }
                const double* wt = wd + (v * P + t) * K;
                for (int k = 0; k < K; ++k) {
                    rhs[k * 2 + 0] = mask[k] ? wt[k] : 0.0;
                    rhs[k * 2 + 1] = mask[k] ? F[k * P + t] : 0.0;
                }
                double wa = 0.0, wb = 0.0, fb = 0.0;
                sol = rhs;
                LD[v * P + t] = solve_kept(K, A, full + t * K, tolerance, sol.data(), 2);
                for (int k = 0; k < K; ++k) {
                    wa += rhs[k * 2 + 0] * sol[k * 2 + 0];
                    wb += rhs[k * 2 + 0] * sol[k * 2 + 1];
                    fb += rhs[k * 2 + 1] * sol[k * 2 + 1];
                }
                ud[v * P + t] += wb;
                xd[v * P + t] = s2d[v * P + t] - wa;
                yd[v * P + t] = yPyd[t] - e[t] - fb;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------ logistic: SPA, Firth
// For a pair (variant, trait), x is the minor-allele count of each person (mean-imputed at missing calls), the
// covariate-adjusted genotype is g_i = x_i - z_i' beta_x with beta_x = H_t^{-1} Z'W_t x, and only people with the trait
// (include[i, t]) enter. eta = logit(mu) of the null model.
struct XSource {
    const float* dense;        // n per dense slot, or null
    const int32_t* slot;       // per variant
    const int64_t* car_ptr;
    const int32_t* car_idx;
    const uint8_t* car_val;
    const int64_t* mis_ptr;
    const int32_t* mis_idx;
    const double* mean;        // per variant: imputed value at missing calls
    int64_t n;
};

void materialize(const XSource& s, int64_t v, double* x) {
    if (s.slot[v] >= 0) {
        const float* row = s.dense + static_cast<int64_t>(s.slot[v]) * s.n;
        for (int64_t i = 0; i < s.n; ++i) x[i] = row[i];
    } else {
        std::fill(x, x + s.n, 0.0);
        for (int64_t q = s.car_ptr[v]; q < s.car_ptr[v + 1]; ++q) x[s.car_idx[q]] = s.car_val[q];
    }
    for (int64_t q = s.mis_ptr[v]; q < s.mis_ptr[v + 1]; ++q) x[s.mis_idx[q]] = s.mean[v];
}

inline double softplus(double a) { return a > 0 ? a + std::log1p(std::exp(-a)) : std::log1p(std::exp(a)); }
inline double sigmoid(double a) {
    if (a >= 0) { const double e = std::exp(-a); return 1.0 / (1.0 + e); }
    const double e = std::exp(a);
    return e / (1.0 + e);
}
inline double norm_upper(double z) { return 0.5 * std::erfc(z / std::sqrt(2.0)); }

// Sums over people of the logistic generating function and its derivatives at t: with a = eta + t g and
// e = exp(-|a|), the logistic function is 1/(1+e) (a >= 0) or e/(1+e), its variance e/(1+e)^2, 1 - 2p = -/+ (1-e)/(1+e)
// and softplus(a) = max(a, 0) + log1p(e). out = {sum g p, sum g^2 w, sum g^3 w (1 - 2p), sum softplus(a)}; the last
// only when want_k0. One exponential per person.
using CgfSums = void (*)(const double* eta, const double* g, int64_t m, double t, bool want_k0, double* out);

void cgf_sums_scalar(const double* eta, const double* g, int64_t m, double t, bool want_k0, double* out) {
    double s0 = 0.0, k1 = 0.0, k2 = 0.0, k3 = 0.0;
    for (int64_t i = 0; i < m; ++i) {
        const double a = eta[i] + t * g[i];
        const double e = std::exp(-std::fabs(a));
        const double inv = 1.0 / (1.0 + e);
        const double p = a >= 0 ? inv : e * inv;
        const double w = e * inv * inv;
        const double d = (1.0 - e) * inv;
        const double gi = g[i];
        k1 += gi * p;
        k2 += gi * gi * w;
        k3 += gi * gi * gi * w * (a >= 0 ? -d : d);
        if (want_k0) s0 += std::fmax(a, 0.0) + std::log1p(e);
    }
    out[0] = k1; out[1] = k2; out[2] = k3; out[3] = s0;
}

#if defined(__GNUC__) && defined(__x86_64__)
#define GWASCORE_HAVE_AVX2_PATH 1
typedef double v4d __attribute__((vector_size(32)));
typedef int64_t v4i __attribute__((vector_size(32)));

// exp(x) for x <= 0, four at a time: Cody-Waite reduction by ln 2 and a degree-13 Taylor polynomial on |r| <= ln2/2;
// relative error below 3e-16 (measured 2.2e-16) for x >= -708, and exp(-708) below that (callers need e << 1 there).
__attribute__((target("avx2,fma"), always_inline)) inline v4d exp_nonpos4(v4d x) {
    const v4d lo = {-708.0, -708.0, -708.0, -708.0};
    x = x < lo ? lo : x;
    const v4d magic = {6755399441055744.0, 6755399441055744.0, 6755399441055744.0, 6755399441055744.0};
    const v4d shifted = x * 1.4426950408889634074 + magic;  // low mantissa bits hold k = round(x / ln 2)
    const v4d k = shifted - magic;
    v4d r = x - k * 6.93147180369123816490e-01;
    r = r - k * 1.90821492927058770002e-10;
    v4d p = r * (1.0 / 6227020800.0) + 1.0 / 479001600.0;
    p = p * r + 1.0 / 39916800.0;
    p = p * r + 1.0 / 3628800.0;
    p = p * r + 1.0 / 362880.0;
    p = p * r + 1.0 / 40320.0;
    p = p * r + 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    v4i bits;
    __builtin_memcpy(&bits, &shifted, sizeof bits);
    bits = (bits + 1023) << 52;
    v4d scale;
    __builtin_memcpy(&scale, &bits, sizeof scale);
    return p * scale;
}

// log(1 + e) for 0 <= e <= 1, four at a time: 2 atanh(s) with s = e / (2 + e) <= 1/3, series to s^37; relative error
// below 1e-15 (measured 6.5e-16).
__attribute__((target("avx2,fma"), always_inline)) inline v4d log1p_unit4(v4d e) {
    const v4d s = e / (2.0 + e);
    const v4d s2 = s * s;
    v4d p = s2 * (1.0 / 37.0) + 1.0 / 35.0;
    p = p * s2 + 1.0 / 33.0;
    p = p * s2 + 1.0 / 31.0;
    p = p * s2 + 1.0 / 29.0;
    p = p * s2 + 1.0 / 27.0;
    p = p * s2 + 1.0 / 25.0;
    p = p * s2 + 1.0 / 23.0;
    p = p * s2 + 1.0 / 21.0;
    p = p * s2 + 1.0 / 19.0;
    p = p * s2 + 1.0 / 17.0;
    p = p * s2 + 1.0 / 15.0;
    p = p * s2 + 1.0 / 13.0;
    p = p * s2 + 1.0 / 11.0;
    p = p * s2 + 1.0 / 9.0;
    p = p * s2 + 1.0 / 7.0;
    p = p * s2 + 1.0 / 5.0;
    p = p * s2 + 1.0 / 3.0;
    p = p * s2 + 1.0;
    return 2.0 * s * p;
}

__attribute__((target("avx2,fma"))) void cgf_sums_avx2(const double* eta, const double* g, int64_t m, double t,
                                                       bool want_k0, double* out) {
    v4d k1 = {0, 0, 0, 0}, k2 = k1, k3 = k1, s0 = k1;
    const v4d zero = k1, one = {1.0, 1.0, 1.0, 1.0};
    int64_t i = 0;
    for (; i + 4 <= m; i += 4) {
        v4d ev, gv;
        __builtin_memcpy(&ev, eta + i, sizeof ev);
        __builtin_memcpy(&gv, g + i, sizeof gv);
        const v4d a = ev + t * gv;
        const v4d na = a < zero ? a : -a;  // -|a|
        const v4d e = exp_nonpos4(na);
        const v4d inv = one / (one + e);
        const v4d p = a >= zero ? inv : e * inv;
        const v4d w = e * inv * inv;
        const v4d d = (one - e) * inv;
        const v4d g2w = gv * gv * w;
        k1 += gv * p;
        k2 += g2w;
        k3 += gv * g2w * (a >= zero ? -d : d);
        if (want_k0) s0 += (a > zero ? a : zero) + log1p_unit4(e);
    }
    double tail[4];
    cgf_sums_scalar(eta + i, g + i, m - i, t, want_k0, tail);
    out[0] = k1[0] + k1[1] + k1[2] + k1[3] + tail[0];
    out[1] = k2[0] + k2[1] + k2[2] + k2[3] + tail[1];
    out[2] = k3[0] + k3[1] + k3[2] + k3[3] + tail[2];
    out[3] = want_k0 ? s0[0] + s0[1] + s0[2] + s0[3] + tail[3] : 0.0;
}
#endif

CgfSums choose_cgf_sums() {
#ifdef GWASCORE_HAVE_AVX2_PATH
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return cgf_sums_avx2;
#endif
    return cgf_sums_scalar;
}
const CgfSums cgf_sums = choose_cgf_sums();

// For a tile of people with linear predictors a and 0/1 outcomes y: p = logistic(a), w = p (1 - p), sw = sqrt(w), and
// the return value sum_i [y_i a_i - softplus(a_i)]. One exponential and one log1p per person.
using LogisticTile = double (*)(const double* a, const double* y, int64_t n, double* p, double* w, double* sw);

double logistic_tile_scalar(const double* a, const double* y, int64_t n, double* p, double* w, double* sw) {
    double ll = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double ai = a[i];
        const double e = std::exp(-std::fabs(ai));
        const double inv = 1.0 / (1.0 + e);
        p[i] = ai >= 0 ? inv : e * inv;
        w[i] = e * inv * inv;
        sw[i] = std::sqrt(w[i]);
        ll += y[i] * ai - (std::fmax(ai, 0.0) + std::log1p(e));
    }
    return ll;
}

#ifdef GWASCORE_HAVE_AVX2_PATH
__attribute__((target("avx2,fma"))) double logistic_tile_avx2(const double* a, const double* y, int64_t n, double* p,
                                                              double* w, double* sw) {
    const v4d zero = {0, 0, 0, 0}, one = {1.0, 1.0, 1.0, 1.0};
    v4d acc = zero;
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        v4d av, yv;
        __builtin_memcpy(&av, a + i, sizeof av);
        __builtin_memcpy(&yv, y + i, sizeof yv);
        const v4d e = exp_nonpos4(av < zero ? av : -av);
        const v4d inv = one / (one + e);
        const v4d pv = av >= zero ? inv : e * inv;
        const v4d wv = e * inv * inv;
        v4d sv;
        for (int k = 0; k < 4; ++k) sv[k] = __builtin_sqrt(wv[k]);
        __builtin_memcpy(p + i, &pv, sizeof pv);
        __builtin_memcpy(w + i, &wv, sizeof wv);
        __builtin_memcpy(sw + i, &sv, sizeof sv);
        acc += yv * av - ((av > zero ? av : zero) + log1p_unit4(e));
    }
    return acc[0] + acc[1] + acc[2] + acc[3] + logistic_tile_scalar(a + i, y + i, n - i, p + i, w + i, sw + i);
}
#endif

LogisticTile choose_logistic_tile() {
#ifdef GWASCORE_HAVE_AVX2_PATH
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return logistic_tile_avx2;
#endif
    return logistic_tile_scalar;
}
const LogisticTile logistic_tile = choose_logistic_tile();

// y += a x, out = a * b, over n contiguous entries (restrict pointers so that the loops vectorize).
inline void axpy(double* __restrict y, const double* __restrict x, double a, int64_t n) {
    for (int64_t i = 0; i < n; ++i) y[i] += a * x[i];
}
inline void multiply(double* __restrict out, const double* __restrict a, const double* __restrict b, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] * b[i];
}
inline void scale_add_square(double* __restrict b, double* __restrict h, double s, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        b[i] *= s;
        h[i] += b[i] * b[i];
    }
}

// Dot products of the column `a` with four columns at once (independent accumulators keep the FMA units busy).
inline void dot4(const double* a, const double* b0, const double* b1, const double* b2, const double* b3, int64_t n,
                 double* out) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
#pragma omp simd reduction(+ : s0, s1, s2, s3)
    for (int64_t i = 0; i < n; ++i) {
        const double ai = a[i];
        s0 += ai * b0[i];
        s1 += ai * b1[i];
        s2 += ai * b2[i];
        s3 += ai * b3[i];
    }
    out[0] += s0; out[1] += s1; out[2] += s2; out[3] += s3;
}

struct CGF {
    // K(t) = sum_i [softplus(eta_i + t g_i) - softplus(eta_i)] over the exact set, plus t*m + t^2 v / 2 for the part
    // treated as normal (zero unless the carriers-only form is used). sp0 = sum_i softplus(eta_i) over the exact set.
    const double* eta;
    const double* g;
    int64_t m;
    double norm_mean, norm_var, sp0;
    void eval(double t, double* K0, double* K1, double* K2, double* K3) const {
        double sums[4];
        cgf_sums(eta, g, m, t, K0 != nullptr, sums);
        if (K0) *K0 = sums[3] - sp0 + t * norm_mean + 0.5 * t * t * norm_var;
        *K1 = sums[0] + norm_mean + t * norm_var;
        *K2 = sums[1] + norm_var;
        *K3 = sums[2];
    }
};

// One-sided tail probability P(Q >= q) (upper) or P(Q <= q) (lower) by the Barndorff-Nielsen formula. The saddlepoint
// K'(t) = q starts from the root of the cubic Taylor expansion of K' (k3 = K'''(0)) and is refined by Halley steps
// (cubic convergence) kept inside a bracket. K(t) is evaluated in the pass that precedes the last step and carried to
// the root by its Taylor series; t q - K(t) is stationary at the root, so a relative error of 1e-7 in t leaves the P
// value unchanged to about 1e-12. Returns -1 when the root search fails.
double spa_tail(const CGF& cgf, double q, double mean, double var, double k3_0, bool upper) {
    const double d = q - mean;
    const double disc = var * var + 2.0 * k3_0 * d;
    double t = (disc > 0 && k3_0 != 0.0) ? 2.0 * d / (var + std::sqrt(disc)) : d / var;
    double lo = -1e300, hi = 1e300;
    double k0 = 0.0, k1, k2, k3;
    bool ok = false, have_k0 = false;
    double last_step = 1e300;
    const double htol = 1e-10 * std::sqrt(var);
    for (int it = 0; it < 100; ++it) {
        const bool want_k0 = std::fabs(last_step) < 1e-2 * std::fabs(t) || it >= 3;
        cgf.eval(t, want_k0 ? &k0 : nullptr, &k1, &k2, &k3);
        have_k0 = want_k0;
        const double h = k1 - q;
        if (h > 0) hi = std::min(hi, t); else lo = std::max(lo, t);
        double step = 0.0;
        if (k2 > 0 && std::isfinite(k2)) {
            const double newton = -h / k2;
            const double denom = 2.0 * k2 * k2 - h * k3;
            const double halley = denom > 0 ? -2.0 * h * k2 / denom : newton;
            step = (std::isfinite(halley) && std::fabs(halley) <= 2.0 * std::fabs(newton)) ? halley : newton;
        }
        if (std::fabs(h) <= htol || std::fabs(step) <= 1e-7 * std::fabs(t)) {
            if (!have_k0) cgf.eval(t, &k0, &k1, &k2, &k3);
            else {
                // carry K, K'' to t + step (step is tiny here)
                k0 += k1 * step + 0.5 * k2 * step * step + k3 * step * step * step / 6.0;
                k2 += k3 * step;
            }
            t += have_k0 ? step : 0.0;
            ok = true;
            break;
        }
        double next = t + step;
        if (!(next > lo && next < hi) || !std::isfinite(next) || step == 0.0) {
            if (lo > -1e299 && hi < 1e299) next = 0.5 * (lo + hi);
            else next = (h > 0) ? t - std::max(1.0, std::fabs(t)) : t + std::max(1.0, std::fabs(t));
        }
        last_step = next - t;
        t = next;
    }
    if (!ok) return -1.0;
    const double inner = 2.0 * (t * q - k0);
    if (!(inner >= 0) || !(k2 > 0)) return -1.0;
    const double w = (t >= 0 ? 1.0 : -1.0) * std::sqrt(inner);
    const double vv = t * std::sqrt(k2);
    if (std::fabs(w) < 1e-8 || vv / w <= 0) {
        const double z = (q - mean) / std::sqrt(var);
        return upper ? norm_upper(z) : norm_upper(-z);
    }
    const double r = w + std::log(vv / w) / w;
    return upper ? norm_upper(r) : norm_upper(-r);
}

// For each pair: the two-sided saddlepoint P value of the score U = x'(y - mu) with variance I (already computed).
// fast[p] = 1 uses the exact generating function over carriers and missing calls and a normal one for the rest.
// eta = logit(mu) (n x T, any value outside a trait's people); sp0[t] = sum of softplus(eta) over trait t's people.
void spa_batch(nb_vec1_ro<int32_t> pair_variant, nb_vec1_ro<int32_t> pair_trait, nb_vec1_ro<uint8_t> fast,
               nb_mat2c_ro<float> dense, nb_vec1_ro<int32_t> slot, nb_vec1_ro<int64_t> car_ptr,
               nb_vec1_ro<int32_t> car_idx, nb_vec1_ro<uint8_t> car_val, nb_vec1_ro<int64_t> mis_ptr,
               nb_vec1_ro<int32_t> mis_idx, nb_vec1_ro<double> mean, nb_mat2c_ro<double> Z, nb_mat2c_ro<double> mu,
               nb_mat2c_ro<double> eta_all, nb_vec1_ro<double> sp0_all, nb_mat2c_ro<double> beta_x,
               nb_vec1_ro<double> U, nb_vec1_ro<double> I, nb_mat2c_ro<double> muZ, nb_vec1_rw<double> pvalue,
               int threads) {
    const int64_t np = static_cast<int64_t>(pair_variant.shape(0));
    const int64_t n = static_cast<int64_t>(Z.shape(0));
    const int64_t K = static_cast<int64_t>(Z.shape(1));
    const int64_t T = static_cast<int64_t>(mu.shape(1));
    if (mu.shape(0) != static_cast<size_t>(n) || beta_x.shape(0) != static_cast<size_t>(np)
        || beta_x.shape(1) != static_cast<size_t>(K) || muZ.shape(0) != static_cast<size_t>(T)
        || muZ.shape(1) != static_cast<size_t>(K) || pvalue.shape(0) != static_cast<size_t>(np)
        || eta_all.shape(0) != static_cast<size_t>(n) || eta_all.shape(1) != static_cast<size_t>(T)
        || sp0_all.shape(0) != static_cast<size_t>(T))
        throw std::invalid_argument("spa_batch: shapes");
    XSource src{dense.shape(0) ? dense.data() : nullptr, slot.data(), car_ptr.data(), car_idx.data(), car_val.data(),
                mis_ptr.data(), mis_idx.data(), mean.data(), n};
    const int32_t* PV = pair_variant.data();
    const int32_t* PTr = pair_trait.data();
    const uint8_t* FA = fast.data();
    const double* Zd = Z.data();
    const double* MU = mu.data();
    const double* ETA = eta_all.data();
    const double* SP0 = sp0_all.data();
    const double* BX = beta_x.data();
    const double* Ud = U.data();
    const double* Id = I.data();
    const double* MZ = muZ.data();
    double* out = pvalue.data();
    nb::gil_scoped_release release;
#pragma omp parallel num_threads(thread_count(threads))
    {
        std::vector<double> x(n), eta(n), g(n);
#pragma omp for schedule(dynamic, 1)
        for (int64_t p = 0; p < np; ++p) {
            const int64_t v = PV[p], t = PTr[p];
            const double* bx = BX + p * K;
            const double var = Id[p];
            double m1 = 0.0, sp0 = 0.0, k3_0 = 0.0;
            int64_t m = 0;
            double norm_mean = 0.0, norm_var = 0.0;
            if (!FA[p]) {
                materialize(src, v, x.data());
                for (int64_t i = 0; i < n; ++i) {
                    const double mi = MU[i * T + t];
                    if (mi <= 0.0) continue;
                    const double* z = Zd + i * K;
                    double zb = 0.0;
                    for (int64_t k = 0; k < K; ++k) zb += z[k] * bx[k];
                    const double gi = x[i] - zb;
                    eta[m] = ETA[i * T + t];
                    g[m] = gi;
                    m1 += mi * gi;
                    k3_0 += mi * (1.0 - mi) * (1.0 - 2.0 * mi) * gi * gi * gi;
                    ++m;
                }
                sp0 = SP0[t];
            } else {
                // exact set: carriers and missing calls (lists sorted, disjoint)
                double sum_mu_x = 0.0, exact_mean = 0.0, exact_var = 0.0;
                auto add = [&](int64_t i, double xi) {
                    const double mi = MU[i * T + t];
                    if (mi <= 0.0) return;
                    const double* z = Zd + i * K;
                    double zb = 0.0;
                    for (int64_t k = 0; k < K; ++k) zb += z[k] * bx[k];
                    const double gi = xi - zb;
                    const double ei = ETA[i * T + t];
                    eta[m] = ei;
                    g[m] = gi;
                    sp0 += softplus(ei);
                    sum_mu_x += mi * xi;
                    exact_mean += mi * gi;
                    exact_var += mi * (1.0 - mi) * gi * gi;
                    k3_0 += mi * (1.0 - mi) * (1.0 - 2.0 * mi) * gi * gi * gi;
                    ++m;
                };
                if (src.slot[v] >= 0) {
                    const float* row = src.dense + static_cast<int64_t>(src.slot[v]) * n;
                    for (int64_t i = 0; i < n; ++i) if (row[i] > 0.f) add(i, row[i]);
                } else {
                    for (int64_t q = src.car_ptr[v]; q < src.car_ptr[v + 1]; ++q) add(src.car_idx[q], src.car_val[q]);
                }
                for (int64_t q = src.mis_ptr[v]; q < src.mis_ptr[v + 1]; ++q) add(src.mis_idx[q], src.mean[v]);
                double muzb = 0.0;
                for (int64_t k = 0; k < K; ++k) muzb += MZ[t * K + k] * bx[k];
                m1 = sum_mu_x - muzb;  // sum over everyone of mu_i g_i (x is zero off the exact set)
                norm_mean = m1 - exact_mean;
                norm_var = std::max(var - exact_var, 0.0);
            }
            const CGF cgf{eta.data(), g.data(), m, norm_mean, norm_var, sp0};
            const double a = std::fabs(Ud[p]);
            const double up = spa_tail(cgf, m1 + a, m1, var, k3_0, true);
            const double lo = spa_tail(cgf, m1 - a, m1, var, k3_0, false);
            out[p] = (up < 0 || lo < 0) ? -1.0 : std::min(1.0, up + lo);
        }
    }
}

// Firth-penalized logistic regression of y on the covariate-adjusted genotype g with the null linear predictor as a
// fixed offset (covariate effects held at the null fit): penalty 0.5 log(sum_i w_i g_i^2). Returns the estimate, the
// penalized likelihood-ratio statistic and a convergence flag per pair.
void firth_batch(nb_vec1_ro<int32_t> pair_variant, nb_vec1_ro<int32_t> pair_trait, nb_mat2c_ro<float> dense,
                 nb_vec1_ro<int32_t> slot, nb_vec1_ro<int64_t> car_ptr, nb_vec1_ro<int32_t> car_idx,
                 nb_vec1_ro<uint8_t> car_val, nb_vec1_ro<int64_t> mis_ptr, nb_vec1_ro<int32_t> mis_idx,
                 nb_vec1_ro<double> mean, nb_mat2c_ro<double> Z, nb_mat2c_ro<double> mu, nb_mat2c_ro<double> eta_all,
                 nb_mat2c_ro<double> y, nb_mat2c_ro<double> beta_x, nb_vec1_rw<double> beta, nb_vec1_rw<double> lrt,
                 nb_vec1_rw<uint8_t> converged, int max_iter, double max_step, int threads) {
    const int64_t np = static_cast<int64_t>(pair_variant.shape(0));
    const int64_t n = static_cast<int64_t>(Z.shape(0));
    const int64_t K = static_cast<int64_t>(Z.shape(1));
    const int64_t T = static_cast<int64_t>(mu.shape(1));
    if (y.shape(0) != static_cast<size_t>(n) || y.shape(1) != static_cast<size_t>(T)
        || eta_all.shape(0) != static_cast<size_t>(n) || eta_all.shape(1) != static_cast<size_t>(T)
        || beta_x.shape(0) != static_cast<size_t>(np) || beta_x.shape(1) != static_cast<size_t>(K)
        || beta.shape(0) != static_cast<size_t>(np) || lrt.shape(0) != static_cast<size_t>(np)
        || converged.shape(0) != static_cast<size_t>(np))
        throw std::invalid_argument("firth_batch: shapes");
    XSource src{dense.shape(0) ? dense.data() : nullptr, slot.data(), car_ptr.data(), car_idx.data(), car_val.data(),
                mis_ptr.data(), mis_idx.data(), mean.data(), n};
    const int32_t* PV = pair_variant.data();
    const int32_t* PTr = pair_trait.data();
    const double* Zd = Z.data();
    const double* MU = mu.data();
    const double* Yd = y.data();
    const double* ETA = eta_all.data();
    const double* BX = beta_x.data();
    double* Bo = beta.data();
    double* Lo = lrt.data();
    uint8_t* Co = converged.data();
    nb::gil_scoped_release release;
#pragma omp parallel num_threads(thread_count(threads))
    {
        std::vector<double> x(n), eta(n), g(n), yy(n), av(n), pv(n), wv(n), sv(n);
#pragma omp for schedule(dynamic, 1)
        for (int64_t p = 0; p < np; ++p) {
            const int64_t v = PV[p], t = PTr[p];
            const double* bx = BX + p * K;
            materialize(src, v, x.data());
            int64_t m = 0;
            for (int64_t i = 0; i < n; ++i) {
                const double mi = MU[i * T + t];
                if (mi <= 0.0) continue;
                const double* z = Zd + i * K;
                double zb = 0.0;
                for (int64_t k = 0; k < K; ++k) zb += z[k] * bx[k];
                eta[m] = ETA[i * T + t];
                g[m] = x[i] - zb;
                yy[m] = Yd[i * T + t];
                ++m;
            }
            auto penalized = [&](double b, double* score, double* info) {
                double I = 0.0, s = 0.0;
#pragma omp simd
                for (int64_t i = 0; i < m; ++i) av[i] = eta[i] + b * g[i];
                const double ll = logistic_tile(av.data(), yy.data(), m, pv.data(), wv.data(), sv.data());
#pragma omp simd reduction(+ : I)
                for (int64_t i = 0; i < m; ++i) I += wv[i] * g[i] * g[i];
                if (score) {
                    const double inv = I > 0 ? 1.0 / I : 0.0;
#pragma omp simd reduction(+ : s)
                    for (int64_t i = 0; i < m; ++i) {
                        const double h = wv[i] * g[i] * g[i] * inv;
                        s += g[i] * (yy[i] - pv[i] + h * (0.5 - pv[i]));
                    }
                    *score = s;
                }
                if (info) *info = I;
                return ll + 0.5 * std::log(I);
            };
            double I0 = 0.0;
            const double l0 = penalized(0.0, nullptr, &I0);
            double b = 0.0, s = 0.0, I = I0;
            bool ok = false;
            double lcur = l0;
            for (int it = 0; it < max_iter; ++it) {
                penalized(b, &s, &I);
                if (!(I > 0)) break;
                double step = s / I;
                if (std::fabs(step) > max_step) step = (step > 0 ? max_step : -max_step);
                double next = b + step;
                double lnext = penalized(next, nullptr, nullptr);
                int halvings = 0;
                while (lnext < lcur - 1e-12 && halvings < 30) { step *= 0.5; next = b + step; lnext = penalized(next, nullptr, nullptr); ++halvings; }
                b = next;
                lcur = lnext;
                if (std::fabs(step) < 1e-8 * std::max(1.0, std::fabs(b))) { ok = true; break; }
            }
            Bo[p] = b;
            Lo[p] = std::max(0.0, 2.0 * (lcur - l0));
            Co[p] = ok ? 1 : 0;
        }
    }
}

// Firth-penalized logistic regression with all of a trait's covariates (Heinze and Schemper 2002). With X = [Z_t | x]
// (the trait's kept covariate columns, then the genotype last), each fit maximizes l(b) + 0.5 log det(X'WX): the full
// fit, and the fit with the genotype effect fixed at 0 (the penalty still uses the full X, as in logistf). Newton steps
// on the modified score U* = X'(y - p + h (1/2 - p)) with the Fisher information, halved while the penalized
// likelihood falls. With the genotype last, the information of the free columns in the constrained fit is the leading
// block of X'WX, whose Cholesky factor is the leading block of the full one.
struct FirthFit {
    // X is stored by column (X[j * m + i]) so that every loop over people is contiguous and vectorizes; people are
    // processed in tiles that stay in the first-level cache.
    static constexpr int64_t kTile = 256;
    int r = 0;
    int64_t m = 0;
    std::vector<double> X, y, p, w, sw, L, step, beta_prev, u, tile;
    std::vector<double> offset;  // fixed part of the linear predictor, or empty

    void resize(int r_, int64_t m_) {
        r = r_;
        m = m_;
        X.resize(static_cast<size_t>(r * m));
        y.resize(m);
        p.resize(m);
        w.resize(m);
        sw.resize(m);
        L.assign(static_cast<size_t>(r * r), 0.0);
        step.assign(r, 0.0);
        beta_prev.assign(r, 0.0);
        u.assign(r, 0.0);
        tile.resize(static_cast<size_t>(r * kTile));
    }

    // Penalized log-likelihood at beta; leaves the Cholesky factor of X'WX in L (lower, row-major) and p, w, sqrt(w).
    // False if X'WX is not positive definite.
    bool evaluate(const double* beta, double* pl) {
        double ll = 0.0;
        std::fill(L.begin(), L.end(), 0.0);
        for (int64_t i0 = 0; i0 < m; i0 += kTile) {
            const int64_t nt = std::min(kTile, m - i0);
            double* a = tile.data();  // linear predictor of the tile, then sqrt(w) x by column
            if (offset.empty()) std::fill(a, a + nt, 0.0);
            else std::copy(offset.data() + i0, offset.data() + i0 + nt, a);
            for (int j = 0; j < r; ++j) axpy(a, X.data() + j * m + i0, beta[j], nt);
            ll += logistic_tile(a, y.data() + i0, nt, p.data() + i0, w.data() + i0, sw.data() + i0);
            for (int j = 0; j < r; ++j) multiply(tile.data() + j * kTile, sw.data() + i0, X.data() + j * m + i0, nt);
            for (int j = 0; j < r; ++j) {
                const double* tj = tile.data() + j * kTile;
                int k = 0;
                for (; k + 4 <= j + 1; k += 4) {
                    const double* tk = tile.data() + k * kTile;
                    dot4(tj, tk, tk + kTile, tk + 2 * kTile, tk + 3 * kTile, nt, &L[j * r + k]);
                }
                for (; k <= j; ++k) {
                    const double* tk = tile.data() + k * kTile;
                    double acc = 0.0;
#pragma omp simd reduction(+ : acc)
                    for (int64_t i = 0; i < nt; ++i) acc += tj[i] * tk[i];
                    L[j * r + k] += acc;
                }
            }
        }
        double logdet = 0.0;
        for (int j = 0; j < r; ++j) {
            double d = L[j * r + j];
            for (int k = 0; k < j; ++k) d -= L[j * r + k] * L[j * r + k];
            if (!(d > 0.0) || !std::isfinite(d)) return false;
            d = std::sqrt(d);
            L[j * r + j] = d;
            logdet += 2.0 * std::log(d);
            for (int i = j + 1; i < r; ++i) {
                double s2 = L[i * r + j];
                for (int k = 0; k < j; ++k) s2 -= L[i * r + k] * L[j * r + k];
                L[i * r + j] = s2 / d;
            }
        }
        *pl = ll + 0.5 * logdet;
        return true;
    }

    // The modified score U* = X'(y - p + h (1/2 - p)) with leverages h_i = |L^-1 sqrt(w_i) x_i|^2 of the full X.
    void modified_score() {
        std::fill(u.begin(), u.end(), 0.0);
        std::vector<double> h(kTile);
        for (int64_t i0 = 0; i0 < m; i0 += kTile) {
            const int64_t nt = std::min(kTile, m - i0);
            // tile <- L^-1 (sqrt(w) X)' by forward substitution, across the people of the tile at once
            for (int64_t i = 0; i < nt; ++i) h[i] = 0.0;
            for (int j = 0; j < r; ++j) {
                double* bj = tile.data() + j * kTile;
                multiply(bj, sw.data() + i0, X.data() + j * m + i0, nt);
                for (int k = 0; k < j; ++k) axpy(bj, tile.data() + k * kTile, -L[j * r + k], nt);
                scale_add_square(bj, h.data(), 1.0 / L[j * r + j], nt);
            }
            for (int64_t i = 0; i < nt; ++i) {
                const double pi = p[i0 + i];
                h[i] = y[i0 + i] - pi + h[i] * (0.5 - pi);  // reused as the modified residual
            }
            int j = 0;
            for (; j + 4 <= r; j += 4) {
                const double* xj = X.data() + j * m + i0;
                dot4(h.data(), xj, xj + m, xj + 2 * m, xj + 3 * m, nt, &u[j]);
            }
            for (; j < r; ++j) {
                const double* xj = X.data() + j * m + i0;
                double acc = 0.0;
#pragma omp simd reduction(+ : acc)
                for (int64_t i = 0; i < nt; ++i) acc += xj[i] * h[i];
                u[j] += acc;
            }
        }
    }

    // Maximize over the first `nfree` coefficients (the rest held at their values). Returns convergence; pl is the
    // penalized log-likelihood at the returned beta and var_last the last diagonal entry of (X'WX)^-1 there.
    bool fit(double* beta, int nfree, int max_iter, double max_step, double* pl_out, double* var_last) {
        std::vector<double> v(r);
        double pl = 0.0, pl_prev = -std::numeric_limits<double>::infinity();
        int halvings = 0, iterations = 0;
        bool have_prev = false;
        while (true) {
            const bool ok = evaluate(beta, &pl);
            if (!ok || (have_prev && pl < pl_prev - 1e-10 * std::max(1.0, std::fabs(pl_prev)))) {
                if (!have_prev || ++halvings > 30) return false;
                for (int j = 0; j < nfree; ++j) { step[j] *= 0.5; beta[j] = beta_prev[j] + step[j]; }
                continue;
            }
            halvings = 0;
            modified_score();
            // solve (leading nfree block of X'WX) delta = U*[:nfree] with the leading block of L
            for (int j = 0; j < nfree; ++j) {
                double s2 = u[j];
                for (int k = 0; k < j; ++k) s2 -= L[j * r + k] * v[k];
                v[j] = s2 / L[j * r + j];
            }
            for (int j = nfree - 1; j >= 0; --j) {
                double s2 = v[j];
                for (int k = j + 1; k < nfree; ++k) s2 -= L[k * r + j] * v[k];
                v[j] = s2 / L[j * r + j];
            }
            double biggest = 0.0, scale = 1.0, bmax = 1.0;
            for (int j = 0; j < nfree; ++j) {
                biggest = std::max(biggest, std::fabs(v[j]));
                bmax = std::max(bmax, std::fabs(beta[j]));
            }
            if (biggest > max_step) scale = max_step / biggest;
            if (biggest * scale <= 1e-7 * bmax) {
                *pl_out = pl;
                // last diagonal entry of (L L')^-1: |L^-T e_last|^2 = 1 / L_last,last^2
                *var_last = 1.0 / (L[(r - 1) * r + (r - 1)] * L[(r - 1) * r + (r - 1)]);
                return true;
            }
            if (++iterations > max_iter) return false;
            for (int j = 0; j < nfree; ++j) {
                beta_prev[j] = beta[j];
                step[j] = scale * v[j];
                beta[j] += step[j];
            }
            pl_prev = pl;
            have_prev = true;
        }
    }
};

// For each pair: the Firth fit with all of the trait's covariates. kept[t, k] marks the covariate columns of trait t,
// null_coef[t, :] holds the null logistic coefficients on Z (any value on columns not kept), offset[:, t] a fixed term of the
// linear predictor (no columns: none) and start[p] the starting genotype effect. Outputs the genotype effect (minor-allele coding), the penalized likelihood-ratio statistic, the
// variance of the effect from the penalized information, and whether both fits converged.
void firth_exact_batch(nb_vec1_ro<int32_t> pair_variant, nb_vec1_ro<int32_t> pair_trait, nb_mat2c_ro<float> dense,
                       nb_vec1_ro<int32_t> slot, nb_vec1_ro<int64_t> car_ptr, nb_vec1_ro<int32_t> car_idx,
                       nb_vec1_ro<uint8_t> car_val, nb_vec1_ro<int64_t> mis_ptr, nb_vec1_ro<int32_t> mis_idx,
                       nb_vec1_ro<double> mean, nb_mat2c_ro<double> Z, nb_mat2c_ro<double> mu, nb_mat2c_ro<double> y,
                       nb_mat2c_ro<uint8_t> kept, nb_mat2c_ro<double> null_coef, nb_mat2c_ro<double> offset,
                       nb_vec1_ro<double> start, nb_vec1_rw<double> beta, nb_vec1_rw<double> lrt,
                       nb_vec1_rw<double> variance, nb_vec1_rw<uint8_t> converged, int max_iter, double max_step,
                       int threads) {
    const int64_t np = static_cast<int64_t>(pair_variant.shape(0));
    const int64_t n = static_cast<int64_t>(Z.shape(0));
    const int64_t K = static_cast<int64_t>(Z.shape(1));
    const int64_t T = static_cast<int64_t>(mu.shape(1));
    if (y.shape(0) != static_cast<size_t>(n) || y.shape(1) != static_cast<size_t>(T)
        || kept.shape(0) != static_cast<size_t>(T) || kept.shape(1) != static_cast<size_t>(K)
        || null_coef.shape(0) != static_cast<size_t>(T) || null_coef.shape(1) != static_cast<size_t>(K)
        || (offset.shape(1) && (offset.shape(0) != static_cast<size_t>(n) || offset.shape(1) != static_cast<size_t>(T)))
        || start.shape(0) != static_cast<size_t>(np) || beta.shape(0) != static_cast<size_t>(np)
        || lrt.shape(0) != static_cast<size_t>(np) || variance.shape(0) != static_cast<size_t>(np)
        || converged.shape(0) != static_cast<size_t>(np))
        throw std::invalid_argument("firth_exact_batch: shapes");
    XSource src{dense.shape(0) ? dense.data() : nullptr, slot.data(), car_ptr.data(), car_idx.data(), car_val.data(),
                mis_ptr.data(), mis_idx.data(), mean.data(), n};
    const int32_t* PV = pair_variant.data();
    const int32_t* PTr = pair_trait.data();
    const double* Zd = Z.data();
    const double* MU = mu.data();
    const double* Yd = y.data();
    const uint8_t* KP = kept.data();
    const double* NC = null_coef.data();
    const double* OF = offset.shape(1) ? offset.data() : nullptr;
    const double* ST = start.data();
    double* Bo = beta.data();
    double* Lo = lrt.data();
    double* Vo = variance.data();
    uint8_t* Co = converged.data();
    nb::gil_scoped_release release;
#pragma omp parallel num_threads(thread_count(threads))
    {
        std::vector<double> x(n);
        std::vector<int> cols;
        FirthFit f;
#pragma omp for schedule(dynamic, 1)
        for (int64_t q = 0; q < np; ++q) {
            const int64_t v = PV[q], t = PTr[q];
            materialize(src, v, x.data());
            cols.clear();
            for (int64_t k = 0; k < K; ++k) if (KP[t * K + k]) cols.push_back(static_cast<int>(k));
            const int r = static_cast<int>(cols.size()) + 1;
            int64_t m = 0;
            for (int64_t i = 0; i < n; ++i) m += MU[i * T + t] > 0.0;
            f.resize(r, m);
            f.offset.resize(OF ? m : 0);
            int64_t row = 0;
            for (int64_t i = 0; i < n; ++i) {
                if (!(MU[i * T + t] > 0.0)) continue;
                for (int j = 0; j + 1 < r; ++j) f.X[j * m + row] = Zd[i * K + cols[j]];
                f.X[(r - 1) * m + row] = x[i];
                f.y[row] = Yd[i * T + t];
                if (OF) f.offset[row] = OF[i * T + t];
                ++row;
            }
            std::vector<double> b0(r), b1(r);
            for (int j = 0; j + 1 < r; ++j) b0[j] = b1[j] = NC[t * K + cols[j]];
            b0[r - 1] = 0.0;
            b1[r - 1] = std::isfinite(ST[q]) ? std::max(-max_step, std::min(max_step, ST[q])) : 0.0;
            double pl0 = 0.0, pl1 = 0.0, var0 = 0.0, var1 = 0.0;
            const bool ok0 = f.fit(b0.data(), r - 1, max_iter, max_step, &pl0, &var0);
            const bool ok1 = f.fit(b1.data(), r, max_iter, max_step, &pl1, &var1);
            Bo[q] = b1[r - 1];
            Lo[q] = (ok0 && ok1) ? std::max(0.0, 2.0 * (pl1 - pl0)) : std::numeric_limits<double>::quiet_NaN();
            Vo[q] = ok1 ? var1 : std::numeric_limits<double>::quiet_NaN();
            Co[q] = (ok0 && ok1) ? 1 : 0;
        }
    }
}

#include "gene_pairs.inc"
#include "gene_variance.inc"
#include "pair_products.inc"
#include "kinship.inc"

}  // namespace

NB_MODULE(gwascore, m) {
    m.doc() = "Kernels for summit sumstats: BED decoding, carrier products, missing-call downdates, SPA and Firth";
    m.def("count_block", &count_block, nb::arg("packed"), nb::arg("row_byte"), nb::arg("row_shift"),
          nb::arg("atom_start"), nb::arg("counts"), nb::arg("flip"), nb::arg("threads") = 1);
    m.def("fill_block", &fill_block, nb::arg("packed"), nb::arg("row_byte"), nb::arg("row_shift"), nb::arg("flip"),
          nb::arg("dense_slot"), nb::arg("dense"), nb::arg("car_ptr"), nb::arg("car_idx"), nb::arg("car_val"),
          nb::arg("mis_ptr"), nb::arg("mis_idx"), nb::arg("threads") = 1);
    m.def("chi_square_log_tails", &chi_square_log_tails, nb::arg("weights"), nb::arg("values"), nb::arg("out"));
    m.def("gene_variance", &gene_variance, nb::arg("car_ptr"), nb::arg("car_idx"), nb::arg("car_val"), nb::arg("few"),
          nb::arg("set_ptr"), nb::arg("set_var"), nb::arg("residuals"), nb::arg("observed"), nb::arg("design"),
          nb::arg("covariates"), nb::arg("inverse"), nb::arg("scale"), nb::arg("table"), nb::arg("spread"),
          nb::arg("stratum"), nb::arg("first"), nb::arg("value"), nb::arg("df"), nb::arg("acat"), nb::arg("burden"),
          nb::arg("entered"), nb::arg("threads"));
    m.def("family_cumulants", &family_cumulants, nb::arg("first"), nb::arg("weight"), nb::arg("ptr"), nb::arg("relative"), nb::arg("chance"),
          nb::arg("residual"), nb::arg("stratum"), nb::arg("s"), nb::arg("alone"), nb::arg("solitary"), nb::arg("people"),
          nb::arg("out"), nb::arg("threads") = 1);
    m.def("normal_scores", &normal_scores, nb::arg("scale"), nb::arg("table"), nb::arg("spread"), nb::arg("first"), nb::arg("trait"),
          nb::arg("z"), nb::arg("count"), nb::arg("out"), nb::arg("threads") = 1);
    m.def("gene_pairs", &gene_pairs, nb::arg("car_ptr"), nb::arg("car_idx"), nb::arg("car_val"), nb::arg("gene_ptr"),
          nb::arg("gene_var"), nb::arg("gene_row"), nb::arg("row_ptr"), nb::arg("row_var"), nb::arg("residuals"),
          nb::arg("observed"), nb::arg("design"), nb::arg("inverse"), nb::arg("basis"), nb::arg("products"),
          nb::arg("coefficient"), nb::arg("hat"), nb::arg("hat_shared"), nb::arg("variation"), nb::arg("cross") = false,
          nb::arg("threads") = 1);
    m.def("pair_products", &pair_products, nb::arg("packed"), nb::arg("row_byte"), nb::arg("row_shift"), nb::arg("mean"),
          nb::arg("scale"), nb::arg("coefficient"), nb::arg("first"), nb::arg("second"), nb::arg("products").noconvert(),
          nb::arg("toward").noconvert(), nb::arg("threads") = 1);
    m.def("kinship_planes", &kinship_planes, nb::arg("packed"), nb::arg("row_byte"), nb::arg("row_shift"),
          nb::arg("planes").noconvert(), nb::arg("missing").noconvert(), nb::arg("square").noconvert(), nb::arg("threads") = 1);
    m.def("kinship_values", &kinship_values, nb::arg("planes"), nb::arg("rows"), nb::arg("out").noconvert(), nb::arg("threads") = 1);
    m.def("kinship_pairs", &kinship_pairs, nb::arg("planes"), nb::arg("missing"), nb::arg("ancestry"), nb::arg("effect"), nb::arg("end"),
          nb::arg("square"), nb::arg("toward"), nb::arg("norm"), nb::arg("cut"), nb::arg("least"), nb::arg("least_king"),
          nb::arg("first"), nb::arg("stop"), nb::arg("threads") = 1);
    m.def("csr_product", &csr_product<float>, nb::arg("ptr"), nb::arg("idx"), nb::arg("val"), nb::arg("squared"),
          nb::arg("W"), nb::arg("group_start"), nb::arg("out"), nb::arg("tile") = 1024, nb::arg("threads") = 1);
    m.def("csr_product", &csr_product<double>, nb::arg("ptr"), nb::arg("idx"), nb::arg("val"), nb::arg("squared"),
          nb::arg("W"), nb::arg("group_start"), nb::arg("out"), nb::arg("tile") = 1024, nb::arg("threads") = 1);
    m.def("csr_corrections", &csr_corrections<float>, nb::arg("ptr"), nb::arg("idx"), nb::arg("val"),
          nb::arg("corr_ptr"), nb::arg("corr_trait"), nb::arg("corr_sign"), nb::arg("C"), nb::arg("out"),
          nb::arg("threads") = 1);
    m.def("csr_corrections", &csr_corrections<double>, nb::arg("ptr"), nb::arg("idx"), nb::arg("val"),
          nb::arg("corr_ptr"), nb::arg("corr_trait"), nb::arg("corr_sign"), nb::arg("C"), nb::arg("out"),
          nb::arg("threads") = 1);
    m.def("ols_missing_downdate", &ols_missing_downdate, nb::arg("mis_ptr"), nb::arg("mis_idx"), nb::arg("Z"),
          nb::arg("Ytilde"), nb::arg("group_start"), nb::arg("OG"), nb::arg("corr_ptr"), nb::arg("corr_trait"),
          nb::arg("corr_sign"), nb::arg("colmask"), nb::arg("H"), nb::arg("pivots"), nb::arg("tolerance"), nb::arg("w"),
          nb::arg("s2"), nb::arg("yPy"), nb::arg("u"), nb::arg("xPx"), nb::arg("yy"), nb::arg("lost"),
          nb::arg("threads") = 1);
    m.def("spa_kernel", []() -> const char* { return cgf_sums == cgf_sums_scalar ? "scalar" : "avx2"; },
          "Which implementation of the saddlepoint sums this CPU uses");
    m.def("spa_batch", &spa_batch, nb::arg("pair_variant"), nb::arg("pair_trait"), nb::arg("fast"), nb::arg("dense"),
          nb::arg("slot"), nb::arg("car_ptr"), nb::arg("car_idx"), nb::arg("car_val"), nb::arg("mis_ptr"),
          nb::arg("mis_idx"), nb::arg("mean"), nb::arg("Z"), nb::arg("mu"), nb::arg("eta"), nb::arg("sp0"),
          nb::arg("beta_x"), nb::arg("U"), nb::arg("I"), nb::arg("muZ"), nb::arg("pvalue"), nb::arg("threads") = 1);
    m.def("firth_batch", &firth_batch, nb::arg("pair_variant"), nb::arg("pair_trait"), nb::arg("dense"),
          nb::arg("slot"), nb::arg("car_ptr"), nb::arg("car_idx"), nb::arg("car_val"), nb::arg("mis_ptr"),
          nb::arg("mis_idx"), nb::arg("mean"), nb::arg("Z"), nb::arg("mu"), nb::arg("eta"), nb::arg("y"),
          nb::arg("beta_x"), nb::arg("beta"), nb::arg("lrt"), nb::arg("converged"), nb::arg("max_iter") = 50,
          nb::arg("max_step") = 5.0, nb::arg("threads") = 1);
    m.def("firth_exact_batch", &firth_exact_batch, nb::arg("pair_variant"), nb::arg("pair_trait"), nb::arg("dense"),
          nb::arg("slot"), nb::arg("car_ptr"), nb::arg("car_idx"), nb::arg("car_val"), nb::arg("mis_ptr"),
          nb::arg("mis_idx"), nb::arg("mean"), nb::arg("Z"), nb::arg("mu"), nb::arg("y"), nb::arg("kept"),
          nb::arg("null_coef"), nb::arg("offset"), nb::arg("start"), nb::arg("beta"), nb::arg("lrt"), nb::arg("variance"),
          nb::arg("converged"), nb::arg("max_iter") = 100, nb::arg("max_step") = 5.0, nb::arg("threads") = 1);
}
