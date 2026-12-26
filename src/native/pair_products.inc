// Products of the genotypes of related people, summed over variants, for `summit sumstats --pairs`; included by gwascore.cpp.
//
// With y_ij the genotype of person i at variant j, less its mean and divided by its standard deviation (0 at a missing call and
// for a variant without variation, scale 0), the kernel adds the variants of a block to
//
//     products[k] += sum_j y_aj y_bj          for the pair k of the people a = first[k] and b = second[k],
//     toward[i]   += sum_j y_ij coefficient_j  (people x covariates).
//
// The genotypes of kPairWidth variants are held for every person as one byte each: the count of the allele, plus 4 for a call.
constexpr int64_t kPairWidth = 128, kPairPeople = 2048, kPairLanes = 8;
struct PairScale { float unit[kPairWidth], shift[kPairWidth]; };             // y = count unit - shift, for a call

static inline void pair_values(const uint8_t* held, const PairScale& scale, float* y) {
    int32_t count[kPairWidth];
    for (int64_t v = 0; v < kPairWidth; ++v) count[v] = held[v];
    for (int64_t v = 0; v < kPairWidth; ++v)
        y[v] = static_cast<float>(count[v] & 3) * scale.unit[v] - static_cast<float>(count[v] >> 2) * scale.shift[v];
}

// out (4 people x lanes) = y (4 people x variants) weight (variants x lanes), compiled for two instruction sets.
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
static inline void pair_weighted_sums_body(const float* y, const float* weight, float* out) {
    float sum[4 * kPairLanes] = {0.f};
    for (int64_t v = 0; v < kPairWidth; ++v)
        for (int64_t p = 0; p < 4; ++p) {
            const float at = y[p * kPairWidth + v];
#pragma omp simd
            for (int64_t c = 0; c < kPairLanes; ++c) sum[p * kPairLanes + c] += at * weight[v * kPairLanes + c];
        }
    for (int64_t k = 0; k < 4 * kPairLanes; ++k) out[k] = sum[k];
}
using PairWeightedSums = void (*)(const float*, const float*, float*);
static void pair_weighted_sums(const float* y, const float* weight, float* out) { pair_weighted_sums_body(y, weight, out); }
#ifdef GWASCORE_HAVE_AVX2_PATH
__attribute__((target("avx2,fma"))) static void pair_weighted_sums_avx2(const float* y, const float* weight, float* out) {
    pair_weighted_sums_body(y, weight, out);
}
#endif
static PairWeightedSums choose_pair_weighted_sums() {
#ifdef GWASCORE_HAVE_AVX2_PATH
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return pair_weighted_sums_avx2;
#endif
    return pair_weighted_sums;
}

// The held bytes of `people` people at `width` variants (held: people x kPairWidth). A function of its own: written inside the
// parallel region, these stores of bytes could alias every shared variable, which the compiler would then read again each time.
static void hold_people(const uint8_t* packed, int64_t bytes, const uint32_t* byte, const uint8_t* shift, int64_t people, int64_t width,
                        uint8_t* tile, uint8_t* held) {
    static constexpr uint8_t kHeld[4] = {6, 0, 5, 4};                          // of the .bed codes: two alleles, no call, one, none
    for (int64_t v = 0; v < width; ++v) {
        const uint8_t* row = packed + v * bytes;
        uint8_t* out = tile + v * kPairPeople;
        for (int64_t i = 0; i < people; ++i) out[i] = kHeld[(row[byte[i]] >> shift[i]) & 3u];
    }
    for (int64_t i0 = 0; i0 < people; i0 += 16)
        for (int64_t v0 = 0; v0 < width; v0 += 16)
            for (int64_t v = v0; v < std::min(width, v0 + 16); ++v)
                for (int64_t i = i0; i < std::min(people, i0 + 16); ++i) held[i * kPairWidth + v] = tile[v * kPairPeople + i];
}

void pair_products(nb_mat2c_ro<uint8_t> packed, nb_vec1_ro<uint32_t> row_byte, nb_vec1_ro<uint8_t> row_shift,
                   nb_vec1_ro<double> mean, nb_vec1_ro<double> scale, nb_mat2c_ro<double> coefficient, nb_vec1_ro<int64_t> first,
                   nb_vec1_ro<int64_t> second, nb_vec1_rw<double> products, nb_mat2c_rw<double> toward, int threads) {
    const int64_t M = packed.shape(0), bytes = packed.shape(1), n = row_byte.shape(0), K = coefficient.shape(1), pairs = first.shape(0);
    if (row_shift.shape(0) != row_byte.shape(0) || mean.shape(0) != packed.shape(0) || scale.shape(0) != packed.shape(0)
        || coefficient.shape(0) != packed.shape(0) || second.shape(0) != first.shape(0) || products.shape(0) != first.shape(0)
        || toward.shape(0) != row_byte.shape(0) || toward.shape(1) != coefficient.shape(1))
        throw std::invalid_argument("pair_products: shapes");
    for (int64_t i = 0; i < n; ++i)
        if (static_cast<int64_t>(row_byte(i)) >= bytes) throw std::invalid_argument("pair_products: sample beyond the packed row");
    for (int64_t k = 0; k < pairs; ++k)
        if (first(k) < 0 || first(k) >= n || second(k) < 0 || second(k) >= n)
            throw std::invalid_argument("pair_products: person out of range");
    const int64_t groups = (K + kPairLanes - 1) / kPairLanes;                  // of covariates
    std::vector<uint8_t> held(static_cast<size_t>(n * kPairWidth));
    std::vector<float> weight(static_cast<size_t>(groups * kPairWidth * kPairLanes));
    PairScale of;
    const uint8_t *P = packed.data(), *shift = row_shift.data();
    const uint32_t* byte = row_byte.data();
    const PairWeightedSums weighted_sums = choose_pair_weighted_sums();
    nb::gil_scoped_release release;
    for (int64_t start = 0; start < M; start += kPairWidth) {
        const int64_t width = std::min(kPairWidth, M - start);
        if (width < kPairWidth) std::fill(held.begin(), held.end(), uint8_t{0});
        std::fill(weight.begin(), weight.end(), 0.f);
        for (int64_t v = 0; v < kPairWidth; ++v) {
            of.unit[v] = v < width ? static_cast<float>(scale(start + v)) : 0.f;
            of.shift[v] = v < width ? static_cast<float>(mean(start + v) * scale(start + v)) : 0.f;
            for (int64_t c = 0; c < (v < width ? K : 0); ++c)
                weight[(c / kPairLanes * kPairWidth + v) * kPairLanes + c % kPairLanes] = static_cast<float>(coefficient(start + v, c));
        }
#pragma omp parallel num_threads(thread_count(threads))
        {
            std::vector<uint8_t> tile(static_cast<size_t>(kPairWidth * kPairPeople));
            float y[4 * kPairWidth], other[kPairWidth], sum[4 * kPairLanes];
#pragma omp for schedule(static)
            for (int64_t low = 0; low < n; low += kPairPeople) {
                const int64_t people = std::min(n - low, kPairPeople);
                hold_people(P + start * bytes, bytes, byte + low, shift + low, people, width, tile.data(),
                            held.data() + low * kPairWidth);
                for (int64_t i = low; i < low + people; i += 4) {
                    const int64_t some = std::min<int64_t>(4, low + people - i);
                    std::fill(y, y + 4 * kPairWidth, 0.f);
                    for (int64_t p = 0; p < some; ++p) pair_values(held.data() + (i + p) * kPairWidth, of, y + p * kPairWidth);
                    for (int64_t g = 0; g < groups; ++g) {
                        weighted_sums(y, weight.data() + g * kPairWidth * kPairLanes, sum);
                        for (int64_t p = 0; p < some; ++p)
                            for (int64_t c = 0; c < std::min(kPairLanes, K - g * kPairLanes); ++c)
                                toward(i + p, g * kPairLanes + c) += sum[p * kPairLanes + c];
                    }
                }
            }
#pragma omp for schedule(static)
            for (int64_t k = 0; k < pairs; ++k) {
                pair_values(held.data() + first(k) * kPairWidth, of, y);
                pair_values(held.data() + second(k) * kPairWidth, of, other);
                float total = 0.f;
#pragma omp simd reduction(+ : total)
                for (int64_t v = 0; v < kPairWidth; ++v) total += y[v] * other[v];
                products(k) += total;
            }
        }
    }
}
