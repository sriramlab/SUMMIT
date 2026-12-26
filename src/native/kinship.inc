// The search for related people (summit.core.kinship); included by gwascore.cpp.
//
// Common variants come in chunks of kKinWords words of 64. A person has two planes of bits in each chunk, p for a copy of A2 and q for a
// copy of A1, so that a heterozygote has both, and a missing call too (it is then marked in a third plane of its own). For two people
// the bits x = p_a ^ p_b and y = q_a ^ q_b give the distance D = sum_v (g_a - g_b)^2 = popcount(x ^ y) + 4 popcount(x & y), and
//
//     kinship = 1/2 - D / (4 min(H_a, H_b)),       H = the number of heterozygous calls,
//
// the estimator of KING-robust (Manichaikul et al. 2010), which needs no allele frequencies. Its standard deviation for two unrelated
// people is sqrt(3/4 / M) with M independent variants, so most pairs can be left after the first chunks. The two people's missing calls
// only matter for the last word on a pair, which counts the variants that both have.
constexpr int64_t kKinWords = 64, kKinTile = 128, kKinPack = 1024;

static int64_t kin_distance(const uint64_t* a, const uint64_t* b) {
    int64_t one = 0, two = 0;
    for (int64_t w = 0; w < kKinWords; ++w) {
        const uint64_t x = a[w] ^ b[w], y = a[kKinWords + w] ^ b[kKinWords + w];
        one += __builtin_popcountll(x ^ y);
        two += __builtin_popcountll(x & y);
    }
    return one + 4 * two;
}
#ifdef GWASCORE_HAVE_AVX2_PATH
__attribute__((target("avx2"))) static int64_t kin_distance_avx2(const uint64_t* a, const uint64_t* b) {
    // The number of bits of each half byte from a table, with the bits of x & y counted four times. A byte adds at most 32.
    const __m256i low = _mm256_set1_epi8(15);
    const __m256i one = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i four = _mm256_slli_epi16(one, 2);                            // no value is above 16, so no bit leaves its byte
    __m256i total = _mm256_setzero_si256();
    for (int64_t w = 0; w < kKinWords; w += 16) {
        __m256i bytes = _mm256_setzero_si256();
        for (int64_t k = w; k < w + 16; k += 4) {
            const __m256i x = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + k)),
                                               _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + k)));
            const __m256i y = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + kKinWords + k)),
                                               _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + kKinWords + k)));
            const __m256i odd = _mm256_xor_si256(x, y), both = _mm256_and_si256(x, y);
            bytes = _mm256_add_epi8(bytes, _mm256_add_epi8(
                _mm256_add_epi8(_mm256_shuffle_epi8(one, _mm256_and_si256(odd, low)),
                                _mm256_shuffle_epi8(one, _mm256_and_si256(_mm256_srli_epi16(odd, 4), low))),
                _mm256_add_epi8(_mm256_shuffle_epi8(four, _mm256_and_si256(both, low)),
                                _mm256_shuffle_epi8(four, _mm256_and_si256(_mm256_srli_epi16(both, 4), low)))));
        }
        total = _mm256_add_epi64(total, _mm256_sad_epu8(bytes, _mm256_setzero_si256()));
    }
    alignas(32) int64_t part[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(part), total);
    return part[0] + part[1] + part[2] + part[3];
}
#endif
using KinDistance = int64_t (*)(const uint64_t*, const uint64_t*);
static KinDistance choose_kin_distance() {
#ifdef GWASCORE_HAVE_AVX2_PATH
    if (__builtin_cpu_supports("avx2")) return kin_distance_avx2;
#endif
    return kin_distance;
}

using nb_planes_ro = nb::ndarray<const uint64_t, nb::ndim<4>, nb::c_contig, nb::device::cpu>;      // chunks x people x 2 x words
using nb_calls_ro = nb::ndarray<const uint64_t, nb::ndim<3>, nb::c_contig, nb::device::cpu>;       // chunks x people x words

// The planes of up to 64 kKinWords variants, given as .bed bytes, for the people at row_byte and row_shift: `planes` people x 2 x
// words, `missing` people x words, `het` the bits that p and q share. Bits beyond the variants given are 0.
void kinship_planes(nb_mat2c_ro<uint8_t> packed, nb_vec1_ro<uint32_t> row_byte, nb_vec1_ro<uint8_t> row_shift,
                    nb::ndarray<uint64_t, nb::ndim<3>, nb::c_contig, nb::device::cpu> planes, nb_mat2c_rw<uint64_t> missing,
                    nb_vec1_rw<int32_t> het, int threads) {
    const int64_t M = packed.shape(0), bytes = packed.shape(1), n = row_byte.shape(0);
    if (M > 64 * kKinWords || row_shift.shape(0) != row_byte.shape(0) || planes.shape(0) != row_byte.shape(0) || planes.shape(1) != 2
        || planes.shape(2) != static_cast<size_t>(kKinWords) || missing.shape(0) != row_byte.shape(0)
        || missing.shape(1) != static_cast<size_t>(kKinWords) || het.shape(0) != row_byte.shape(0))
        throw std::invalid_argument("kinship_planes: shapes");
    for (int64_t i = 0; i < n; ++i)
        if (static_cast<int64_t>(row_byte(i)) >= bytes) throw std::invalid_argument("kinship_planes: sample beyond the packed row");
    const uint8_t *B = packed.data(), *shift = row_shift.data();
    const uint32_t* byte = row_byte.data();
    uint64_t *out = planes.data(), *absent = missing.data();
    int32_t* H = het.data();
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
                count[i] += static_cast<int32_t>(__builtin_popcountll(p & q));
            }
        }
        std::copy(count, count + people, H + start);
    }
}

// The kinship of two people from the variants that both have.
static double kin_exact(const uint64_t* planes, const uint64_t* missing, int64_t chunks, int64_t n, int64_t a, int64_t b) {
    int64_t distance = 0, ha = 0, hb = 0;
    for (int64_t c = 0; c < chunks; ++c) {
        const uint64_t *A = planes + (c * n + a) * 2 * kKinWords, *B = planes + (c * n + b) * 2 * kKinWords;
        const uint64_t *ma = missing + (c * n + a) * kKinWords, *mb = missing + (c * n + b) * kKinWords;
        for (int64_t w = 0; w < kKinWords; ++w) {
            const uint64_t held = ~(ma[w] | mb[w]), x = (A[w] ^ B[w]) & held, y = (A[kKinWords + w] ^ B[kKinWords + w]) & held;
            distance += __builtin_popcountll(x ^ y) + 4 * __builtin_popcountll(x & y);
            ha += __builtin_popcountll(A[w] & A[kKinWords + w] & held);
            hb += __builtin_popcountll(B[w] & B[kKinWords + w] & held);
        }
    }
    const int64_t fewest = std::min(ha, hb);
    return fewest > 0 ? 0.5 - static_cast<double>(distance) / (4.0 * static_cast<double>(fewest)) : -1.0;
}

// The pairs a < b with a in [first, stop) and a kinship of `least` or more, among everyone: (a, b, kinship), ordered by a and b. After
// chunk c the pairs whose kinship so far is below cut[c] are left; `het` (chunks x people) are the counts of kinship_planes.
nb::tuple kinship_pairs(nb_planes_ro planes, nb_calls_ro missing, nb_mat2c_ro<int32_t> het, nb_vec1_ro<double> cut, double least,
                        int64_t first, int64_t stop, int threads) {
    const int64_t chunks = planes.shape(0), n = planes.shape(1);
    if (planes.shape(2) != 2 || planes.shape(3) != static_cast<size_t>(kKinWords) || missing.shape(0) != planes.shape(0)
        || missing.shape(1) != planes.shape(1) || missing.shape(2) != static_cast<size_t>(kKinWords)
        || het.shape(0) != planes.shape(0) || het.shape(1) != planes.shape(1) || cut.shape(0) != planes.shape(0)
        || first < 0 || stop < first || stop > n)
        throw std::invalid_argument("kinship_pairs: shapes");
    struct Pair { int64_t a, b; double kinship; };
    struct Open { int32_t a, b; int64_t distance; };
    std::vector<Pair> found;
    const uint64_t *P = planes.data(), *absent = missing.data();
    const double* cuts = cut.data();
    const KinDistance distance = choose_kin_distance();
    {
        nb::gil_scoped_release release;
        std::vector<int64_t> total(static_cast<size_t>(chunks * n));           // heterozygous calls in the chunks up to each
        for (int64_t c = 0; c < chunks; ++c)
            for (int64_t i = 0; i < n; ++i) total[c * n + i] = het(c, i) + (c ? total[(c - 1) * n + i] : 0);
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
                    for (int64_t c = 0; c < chunks; ++c) {
                        const uint64_t* here = P + c * n * 2 * kKinWords;
                        const int64_t* H = total.data() + c * n;
                        const double keep = 4.0 * (0.5 - cuts[c]);             // a pair stays while its distance is at most keep min(H)
                        if (c == 0) {
                            for (int64_t a = a0; a < a1; ++a)
                                for (int64_t b = std::max(b0, a + 1); b < b1; ++b) {
                                    const int64_t d = distance(here + a * 2 * kKinWords, here + b * 2 * kKinWords);
                                    if (static_cast<double>(d) <= keep * static_cast<double>(std::min(H[a], H[b])))
                                        open.push_back({static_cast<int32_t>(a - a0), static_cast<int32_t>(b - b0), d});
                                }
                        } else {
                            size_t kept = 0;
                            for (const Open& pair : open) {
                                const int64_t a = a0 + pair.a, b = b0 + pair.b;
                                const int64_t d = pair.distance + distance(here + a * 2 * kKinWords, here + b * 2 * kKinWords);
                                if (static_cast<double>(d) <= keep * static_cast<double>(std::min(H[a], H[b])))
                                    open[kept++] = {pair.a, pair.b, d};
                            }
                            open.resize(kept);
                        }
                        if (open.empty()) break;
                    }
                    for (const Open& pair : open) {
                        const double kinship = kin_exact(P, absent, chunks, n, a0 + pair.a, b0 + pair.b);
                        if (kinship >= least) mine.push_back({a0 + pair.a, b0 + pair.b, kinship});
                    }
                }
#pragma omp critical
            found.insert(found.end(), mine.begin(), mine.end());
        }
        std::sort(found.begin(), found.end(), [](const Pair& x, const Pair& y) { return x.a != y.a ? x.a < y.a : x.b < y.b; });
    }
    int64_t *a, *b;
    double* kinship;
    auto A = make_owned_numpy_vec1<int64_t>(found.size(), &a);
    auto B = make_owned_numpy_vec1<int64_t>(found.size(), &b);
    auto K = make_owned_numpy_vec1<double>(found.size(), &kinship);
    for (size_t k = 0; k < found.size(); ++k) a[k] = found[k].a, b[k] = found[k].b, kinship[k] = found[k].kinship;
    return nb::make_tuple(A, B, K);
}
