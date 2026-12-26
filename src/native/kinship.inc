// The search for related people (summit.core.kinship); included by gwascore.cpp.
//
// Common variants come in chunks of kKinWords words of 64. A person has two planes of bits in each chunk, p for a copy of A2 and q for a
// copy of A1, so that a heterozygote has both, and a missing call too (it is then marked in a third plane of its own). With x = p - q,
// which is -1, 0 or 1, two people have
//
//     sum_v x_a x_b = (S_a + S_b - D) / 2,     S = sum_v x^2,     D = sum_v (x_a - x_b)^2 = popcount(i ^ j) + 4 popcount(i & j)
//
// for the bits i = p_a ^ p_b and j = q_a ^ q_b. The genotypes expected from a person's ancestry are e_a = B q_a, a linear function of
// the intercept and principal components q_a, so that the products of what is left of the genotypes are
//
//     sum_v (x_a - e_a) (x_b - e_b) = sum_v x_a x_b - q_a'u_b - u_a'q_b,     u = B'x - B'B q / 2,
//
// one count of bits and one short product of vectors per pair. Over w_a w_b, w^2 = sum_v (1 - e^2), this is the kinship of PC-Relate
// (Conomos et al. 2016). Its standard deviation for two unrelated people is 1 / (2 sqrt(M)) with M independent variants, so most pairs
// can be left after the first chunk. The last word on a pair uses the variants that both people have, and also gives the kinship of
// KING-robust (Manichaikul et al. 2010), 1/2 - D / (4 min(H_a, H_b)) with H the number of heterozygous calls.
constexpr int64_t kKinWords = 32, kKinTile = 128, kKinPack = 1024;

// D between a person and each of `count` others whose planes follow each other, added to out.
static void kin_distance(const uint64_t* a, const uint64_t* b, int64_t count, int32_t* out) {
    for (int64_t person = 0; person < count; ++person, b += 2 * kKinWords) {
        int64_t one = 0, two = 0;
        for (int64_t w = 0; w < kKinWords; ++w) {
            const uint64_t i = a[w] ^ b[w], j = a[kKinWords + w] ^ b[kKinWords + w];
            one += __builtin_popcountll(i ^ j);
            two += __builtin_popcountll(i & j);
        }
        out[person] += static_cast<int32_t>(one + 4 * two);
    }
}
#ifdef GWASCORE_HAVE_AVX2_PATH
__attribute__((target("avx2"))) static void kin_distance_avx2(const uint64_t* a, const uint64_t* b, int64_t count, int32_t* out) {
    // The number of bits of each half byte from a table, with the bits of i & j counted four times. A byte adds at most 32.
    const __m256i low = _mm256_set1_epi8(15);
    const __m256i one = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i four = _mm256_slli_epi16(one, 2);                            // no value is above 16, so no bit leaves its byte
    for (int64_t person = 0; person < count; ++person, b += 2 * kKinWords) {
        __m256i total = _mm256_setzero_si256();
        for (int64_t w = 0; w < kKinWords; w += 16) {
            __m256i bytes = _mm256_setzero_si256();
            for (int64_t k = w; k < w + 16; k += 4) {
                const __m256i i = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + k)),
                                                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + k)));
                const __m256i j = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + kKinWords + k)),
                                                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + kKinWords + k)));
                const __m256i odd = _mm256_xor_si256(i, j), both = _mm256_and_si256(i, j);
                bytes = _mm256_add_epi8(bytes, _mm256_add_epi8(
                    _mm256_add_epi8(_mm256_shuffle_epi8(one, _mm256_and_si256(odd, low)),
                                    _mm256_shuffle_epi8(one, _mm256_and_si256(_mm256_srli_epi16(odd, 4), low))),
                    _mm256_add_epi8(_mm256_shuffle_epi8(four, _mm256_and_si256(both, low)),
                                    _mm256_shuffle_epi8(four, _mm256_and_si256(_mm256_srli_epi16(both, 4), low)))));
            }
            total = _mm256_add_epi64(total, _mm256_sad_epu8(bytes, _mm256_setzero_si256()));
        }
        const __m128i half = _mm_add_epi64(_mm256_castsi256_si128(total), _mm256_extracti128_si256(total, 1));
        out[person] += static_cast<int32_t>(_mm_cvtsi128_si64(half) + _mm_extract_epi64(half, 1));
    }
}
#endif
using KinDistance = void (*)(const uint64_t*, const uint64_t*, int64_t, int32_t*);
static KinDistance choose_kin_distance() {
#ifdef GWASCORE_HAVE_AVX2_PATH
    if (__builtin_cpu_supports("avx2")) return kin_distance_avx2;
#endif
    return kin_distance;
}

using nb_planes_ro = nb::ndarray<const uint64_t, nb::ndim<4>, nb::c_contig, nb::device::cpu>;      // chunks x people x 2 x words
using nb_calls_ro = nb::ndarray<const uint64_t, nb::ndim<3>, nb::c_contig, nb::device::cpu>;       // chunks x people x words

// The planes of up to 64 kKinWords variants, given as .bed bytes, for the people at row_byte and row_shift: `planes` people x 2 x
// words, `missing` people x words, `square` the sum of x^2 of each person. Bits beyond the variants given are 0.
void kinship_planes(nb_mat2c_ro<uint8_t> packed, nb_vec1_ro<uint32_t> row_byte, nb_vec1_ro<uint8_t> row_shift,
                    nb::ndarray<uint64_t, nb::ndim<3>, nb::c_contig, nb::device::cpu> planes, nb_mat2c_rw<uint64_t> missing,
                    nb_vec1_rw<int32_t> square, int threads) {
    const int64_t M = packed.shape(0), bytes = packed.shape(1), n = row_byte.shape(0);
    if (M > 64 * kKinWords || row_shift.shape(0) != row_byte.shape(0) || planes.shape(0) != row_byte.shape(0) || planes.shape(1) != 2
        || planes.shape(2) != static_cast<size_t>(kKinWords) || missing.shape(0) != row_byte.shape(0)
        || missing.shape(1) != static_cast<size_t>(kKinWords) || square.shape(0) != row_byte.shape(0))
        throw std::invalid_argument("kinship_planes: shapes");
    for (int64_t i = 0; i < n; ++i)
        if (static_cast<int64_t>(row_byte(i)) >= bytes) throw std::invalid_argument("kinship_planes: sample beyond the packed row");
    const uint8_t *B = packed.data(), *shift = row_shift.data();
    const uint32_t* byte = row_byte.data();
    uint64_t *out = planes.data(), *absent = missing.data();
    int32_t* S = square.data();
    nb::gil_scoped_release release;
#pragma omp parallel for schedule(static) num_threads(thread_count(threads))
    for (int64_t start = 0; start < n; start += kKinPack) {
        const int64_t people = std::min(kKinPack, n - start);
        uint64_t low[kKinPack], high[kKinPack];
        int32_t count[kKinPack] = {0};
        for (int64_t w = 0; w < kKinWords; ++w) {
            const int64_t width = std::max<int64_t>(0, std::min<int64_t>(64, M - 64 * w));
            std::fill(low, low + people, uint64_t{0});
            std::fill(high, high + people, uint64_t{0});
            for (int64_t v = 0; v < width; ++v) {
                const uint8_t* row = B + (64 * w + v) * bytes;
                for (int64_t i = 0; i < people; ++i) {
                    const uint64_t code = row[byte[start + i]] >> shift[start + i];
                    low[i] |= (code & 1u) << v;
                    high[i] |= (code >> 1 & 1u) << v;
                }
            }
            const uint64_t given = width == 64 ? ~uint64_t{0} : (uint64_t{1} << width) - 1;
            for (int64_t i = 0; i < people; ++i) {                             // codes: 0 two A1, 1 no call, 2 one of each, 3 two A2
                const uint64_t p = low[i] | high[i], q = ~(low[i] & high[i]) & given;
                out[((start + i) * 2) * kKinWords + w] = p;
                out[((start + i) * 2 + 1) * kKinWords + w] = q;
                absent[(start + i) * kKinWords + w] = low[i] & ~high[i];
                count[i] += static_cast<int32_t>(__builtin_popcountll(p ^ q));
            }
        }
        std::copy(count, count + people, S + start);
    }
}

// x of the people at `rows`, people x (64 kKinWords) variants.
void kinship_values(nb::ndarray<const uint64_t, nb::ndim<3>, nb::c_contig, nb::device::cpu> planes, nb_vec1_ro<int64_t> rows,
                    nb_mat2c_rw<float> out, int threads) {
    const int64_t n = rows.shape(0);
    if (planes.shape(1) != 2 || planes.shape(2) != static_cast<size_t>(kKinWords) || out.shape(0) != rows.shape(0)
        || out.shape(1) != static_cast<size_t>(64 * kKinWords))
        throw std::invalid_argument("kinship_values: shapes");
    for (int64_t i = 0; i < n; ++i)
        if (rows(i) < 0 || rows(i) >= static_cast<int64_t>(planes.shape(0))) throw std::invalid_argument("kinship_values: row out of range");
    const uint64_t* P = planes.data();
    const int64_t* R = rows.data();
    float* X = out.data();
    nb::gil_scoped_release release;
#pragma omp parallel for schedule(static) num_threads(thread_count(threads))
    for (int64_t i = 0; i < n; ++i) {
        const uint64_t* at = P + R[i] * 2 * kKinWords;
        float* x = X + i * 64 * kKinWords;
        for (int64_t w = 0; w < kKinWords; ++w) {
            const uint64_t p = at[w], q = at[kKinWords + w];
            for (int64_t half = 0; half < 2; ++half) {
                const uint32_t a = static_cast<uint32_t>(p >> (32 * half)), b = static_cast<uint32_t>(q >> (32 * half));
                for (uint32_t v = 0; v < 32; ++v)
                    x[64 * w + 32 * half + v] = static_cast<float>(static_cast<int32_t>(a >> v & 1u) - static_cast<int32_t>(b >> v & 1u));
            }
        }
    }
}

// q_a'u_b + u_a'q_b for a person and each of `count` others.
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
static inline void kin_ancestry_body(const float* qa, const float* ua, const float* qb, const float* ub, int64_t width, int64_t count,
                                     float* out) {
    for (int64_t p = 0; p < count; ++p, qb += width, ub += width) {
        float total[8] = {0.f};                                                // the width is a multiple of 8
        for (int64_t k = 0; k < width; k += 8)
#pragma omp simd
            for (int64_t l = 0; l < 8; ++l) total[l] += qa[k + l] * ub[k + l] + ua[k + l] * qb[k + l];
        out[p] = ((total[0] + total[1]) + (total[2] + total[3])) + ((total[4] + total[5]) + (total[6] + total[7]));
    }
}
using KinAncestry = void (*)(const float*, const float*, const float*, const float*, int64_t, int64_t, float*);
static void kin_ancestry(const float* qa, const float* ua, const float* qb, const float* ub, int64_t width, int64_t count, float* out) {
    kin_ancestry_body(qa, ua, qb, ub, width, count, out);
}
#ifdef GWASCORE_HAVE_AVX2_PATH
__attribute__((target("avx2,fma"))) static void kin_ancestry_avx2(const float* qa, const float* ua, const float* qb, const float* ub,
                                                                  int64_t width, int64_t count, float* out) {
    kin_ancestry_body(qa, ua, qb, ub, width, count, out);
}
#endif
static KinAncestry choose_kin_ancestry() {
#ifdef GWASCORE_HAVE_AVX2_PATH
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return kin_ancestry_avx2;
#endif
    return kin_ancestry;
}

// The kinship of two people from the variants that both have: with the genotypes expected from their ancestry, over the variants whose
// expected frequencies lie between 1% and 99%, and that of KING-robust.
static std::pair<double, double> kin_exact(const uint64_t* planes, const uint64_t* missing, const float* ancestry, const float* effect,
                                           int64_t width, int64_t chunks, int64_t n, int64_t a, int64_t b) {
    int64_t distance = 0, ha = 0, hb = 0;
    double product = 0.0, scale = 0.0;
    const float *qa = ancestry + a * width, *qb = ancestry + b * width;
    for (int64_t c = 0; c < chunks; ++c) {
        const uint64_t *A = planes + (c * n + a) * 2 * kKinWords, *B = planes + (c * n + b) * 2 * kKinWords;
        const uint64_t *ma = missing + (c * n + a) * kKinWords, *mb = missing + (c * n + b) * kKinWords;
        for (int64_t w = 0; w < kKinWords; ++w) {
            const uint64_t held = ~(ma[w] | mb[w]) & (A[w] | A[kKinWords + w]);           // a variant given has a bit in one of the planes
            const uint64_t i = (A[w] ^ B[w]) & held, j = (A[kKinWords + w] ^ B[kKinWords + w]) & held;
            distance += __builtin_popcountll(i ^ j) + 4 * __builtin_popcountll(i & j);
            ha += __builtin_popcountll(A[w] & A[kKinWords + w] & held);
            hb += __builtin_popcountll(B[w] & B[kKinWords + w] & held);
            for (uint64_t left = held; left; left &= left - 1) {
                const int v = __builtin_ctzll(left);
                const float* e = effect + ((c * kKinWords + w) * 64 + v) * width;
                float ea = 0.f, eb = 0.f;
                for (int64_t k = 0; k < width; ++k) ea += qa[k] * e[k], eb += qb[k] * e[k];
                if (std::fabs(ea) > 0.98f || std::fabs(eb) > 0.98f) continue;
                const float xa = static_cast<float>(static_cast<int>(A[w] >> v & 1u) - static_cast<int>(A[kKinWords + w] >> v & 1u));
                const float xb = static_cast<float>(static_cast<int>(B[w] >> v & 1u) - static_cast<int>(B[kKinWords + w] >> v & 1u));
                product += static_cast<double>((xa - ea) * (xb - eb));
                scale += std::sqrt(static_cast<double>((1.f - ea * ea) * (1.f - eb * eb)));
            }
        }
    }
    const int64_t fewest = std::min(ha, hb);
    return {scale > 0.0 ? product / scale : -1.0,
            fewest > 0 ? 0.5 - static_cast<double>(distance) / (4.0 * static_cast<double>(fewest)) : -1.0};
}

// The pairs a < b with a in [first, stop), among everyone, whose kinship is `least` or more and whose KING-robust kinship is
// `least_king` or more: (a, b, kinship, KING-robust kinship), ordered by a and b. `ancestry` (people x width) are the q of the people and
// `effect` (variants x width) the B. The pairs are looked at after the first end[t] chunks, t = 0, 1, ..., and left when their kinship so
// far is below cut[t]. `square` (S), `toward` (u) and `norm` (w) of each person are those of the variants up to there.
nb::tuple kinship_pairs(nb_planes_ro planes, nb_calls_ro missing, nb_mat2c_ro<float> ancestry, nb_mat2c_ro<float> effect,
                        nb_vec1_ro<int64_t> end, nb_mat2c_ro<int32_t> square,
                        nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu> toward, nb_mat2c_ro<float> norm,
                        nb_vec1_ro<double> cut, double least, double least_king, int64_t first, int64_t stop, int threads) {
    const int64_t chunks = planes.shape(0), n = planes.shape(1), width = ancestry.shape(1), stages = end.shape(0);
    const auto people = planes.shape(1);
    if (planes.shape(2) != 2 || planes.shape(3) != static_cast<size_t>(kKinWords) || missing.shape(0) != planes.shape(0)
        || missing.shape(1) != people || missing.shape(2) != static_cast<size_t>(kKinWords) || ancestry.shape(0) != people
        || effect.shape(0) != static_cast<size_t>(chunks * kKinWords * 64) || effect.shape(1) != ancestry.shape(1) || stages < 1
        || square.shape(0) != end.shape(0) || square.shape(1) != people || toward.shape(0) != end.shape(0) || toward.shape(1) != people
        || toward.shape(2) != ancestry.shape(1) || width % 8 != 0 || norm.shape(0) != end.shape(0) || norm.shape(1) != people
        || cut.shape(0) != end.shape(0) || first < 0 || stop < first || stop > n || end(stages - 1) != chunks)
        throw std::invalid_argument("kinship_pairs: shapes");
    for (int64_t t = 0; t < stages; ++t)
        if (end(t) <= (t ? end(t - 1) : 0)) throw std::invalid_argument("kinship_pairs: the numbers of chunks must increase");
    struct Pair { int64_t a, b; double kinship, king; };
    struct Open { int32_t a, b, distance; };
    std::vector<Pair> found;
    const uint64_t *P = planes.data(), *absent = missing.data();
    const float *Q = ancestry.data(), *B = effect.data(), *U = toward.data(), *W = norm.data();
    const int32_t* S = square.data();
    const int64_t* E = end.data();
    const double* cuts = cut.data();
    const KinDistance distance = choose_kin_distance();
    const KinAncestry expected = choose_kin_ancestry();
    {
        nb::gil_scoped_release release;
        const int64_t rows = (stop - first + kKinTile - 1) / kKinTile, columns = (n - first + kKinTile - 1) / kKinTile;
#pragma omp parallel num_threads(thread_count(threads))
        {
            std::vector<Pair> mine;
            std::vector<Open> open;
            open.reserve(static_cast<size_t>(kKinTile * kKinTile));
#pragma omp for schedule(dynamic, 8) collapse(2)
            for (int64_t r = 0; r < rows; ++r)
                for (int64_t s = 0; s < columns; ++s) {
                    if (s < r) continue;
                    const int64_t a0 = first + r * kKinTile, a1 = std::min(a0 + kKinTile, stop);
                    const int64_t b0 = first + s * kKinTile, b1 = std::min(b0 + kKinTile, n);
                    open.clear();
                    for (int64_t t = 0; t < stages; ++t) {
                        const int32_t* St = S + t * n;
                        const float *Ut = U + t * n * width, *Wt = W + t * n;
                        const float least_so_far = static_cast<float>(cuts[t]);
                        if (t == 0) {
                            int32_t d[kKinTile];
                            float ancestral[kKinTile];
                            for (int64_t a = a0; a < a1; ++a) {
                                const int64_t from = std::max(b0, a + 1), count = b1 - from;
                                if (count <= 0) continue;
                                std::fill(d, d + count, 0);
                                for (int64_t c = 0; c < E[0]; ++c)
                                    distance(P + (c * n + a) * 2 * kKinWords, P + (c * n + from) * 2 * kKinWords, count, d);
                                expected(Q + a * width, Ut + a * width, Q + from * width, Ut + from * width, width, count, ancestral);
                                const float bound = least_so_far * Wt[a];
                                for (int64_t k = 0; k < count; ++k)
                                    if (0.5f * static_cast<float>(St[a] + St[from + k] - d[k]) - ancestral[k] >= bound * Wt[from + k])
                                        open.push_back({static_cast<int32_t>(a - a0), static_cast<int32_t>(from + k - b0), d[k]});
                            }
                        } else {
                            size_t kept = 0;
                            for (Open pair : open) {
                                const int64_t a = a0 + pair.a, b = b0 + pair.b;
                                float ancestral;
                                for (int64_t c = E[t - 1]; c < E[t]; ++c)
                                    distance(P + (c * n + a) * 2 * kKinWords, P + (c * n + b) * 2 * kKinWords, 1, &pair.distance);
                                expected(Q + a * width, Ut + a * width, Q + b * width, Ut + b * width, width, 1, &ancestral);
                                if (0.5f * static_cast<float>(St[a] + St[b] - pair.distance) - ancestral >= least_so_far * Wt[a] * Wt[b])
                                    open[kept++] = pair;
                            }
                            open.resize(kept);
                        }
                        if (open.empty()) break;
                    }
                    for (const Open& pair : open) {
                        const int64_t a = a0 + pair.a, b = b0 + pair.b;
                        const auto [kinship, king] = kin_exact(P, absent, Q, B, width, chunks, n, a, b);
                        if (kinship >= least && king >= least_king) mine.push_back({a, b, kinship, king});
                    }
                }
#pragma omp critical
            found.insert(found.end(), mine.begin(), mine.end());
        }
        std::sort(found.begin(), found.end(), [](const Pair& x, const Pair& y) { return x.a != y.a ? x.a < y.a : x.b < y.b; });
    }
    int64_t *a, *b;
    double *kinship, *king;
    auto one = make_owned_numpy_vec1<int64_t>(found.size(), &a);
    auto two = make_owned_numpy_vec1<int64_t>(found.size(), &b);
    auto K = make_owned_numpy_vec1<double>(found.size(), &kinship);
    auto R = make_owned_numpy_vec1<double>(found.size(), &king);
    for (size_t k = 0; k < found.size(); ++k)
        a[k] = found[k].a, b[k] = found[k].b, kinship[k] = found[k].kinship, king[k] = found[k].king;
    return nb::make_tuple(one, two, K, R);
}
