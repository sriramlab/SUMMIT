// Kernels of the whole-genome predictor (summit.loco): products of standardized genotypes with many person columns in single
// precision, a tile of people and variants at a time so that the decoded genotypes stay in the second-level cache, and the
// coordinate updates of a block of variants. BLAS must run on one thread here: the tiles are spread over OpenMP threads.

namespace whole_genome {

constexpr int64_t kPeople = 512, kVariants = 256;       // of a tile; people a multiple of 4
constexpr int64_t kRun = 2048;                          // people of a tile of the products between variants

using codes_t = nb::ndarray<const uint8_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>;
using reals_t = nb::ndarray<const double, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
template <typename T> using matrix_t = nb::ndarray<T, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>;

static void need(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

// Column-5 allele counts of the four people of a byte; 0 at a missing call.
struct Counts {
    float of[256][4];
    Counts() {
        const float value[4] = {2.0f, 0.0f, 1.0f, 0.0f};
        for (int byte = 0; byte < 256; ++byte)
            for (int k = 0; k < 4; ++k) of[byte][k] = value[byte >> (2 * k) & 3];
    }
};

// Standardized genotypes of `variants` rows of `codes` for `people` people from person `first` on (a multiple of 4): one row of
// `width` values per variant, 0 at a missing call.
static void decode_tile(const Counts& counts, const uint8_t* codes, size_t stride, const double* mean, const double* scale,
                        int64_t variants, int64_t first, int64_t people, float* out, int64_t width = kPeople) {
    const int64_t bytes = (people + 3) / 4;
    for (int64_t j = 0; j < variants; ++j) {
        const uint8_t* in = codes + (size_t) j * stride + first / 4;
        float* x = out + j * width;
        const float s = (float) scale[j], shift = (float) (mean[j] * scale[j]);
        for (int64_t b = 0; b < bytes; ++b) {
            const float* t = counts.of[in[b]];
            for (int k = 0; k < 4; ++k) x[4 * b + k] = t[k] * s - shift;
        }
        for (int64_t b = 0; b < bytes; b += 8) {
            uint64_t w = ~0ULL;                                // code 3, no missing call, pads the last word
            std::memcpy(&w, in + b, (size_t) std::min<int64_t>(8, bytes - b));
            for (uint64_t absent = w & ~(w >> 1) & 0x5555555555555555ULL; absent; absent &= absent - 1)
                x[4 * b + __builtin_ctzll(absent) / 2] = 0.0f;
        }
    }
}

// out = keep out + A B, or A' B when `transposed`: rows x C, summed over `inner`. The only matrix product of these kernels.
static void multiply(bool transposed, int64_t rows, int64_t C, int64_t inner, const float* a, int64_t lda, const float* b,
                     float keep, float* out) {
    cblas_sgemm(CblasRowMajor, transposed ? CblasTrans : CblasNoTrans, CblasNoTrans, (int) rows, (int) C, (int) inner, 1.0f, a,
                (int) lda, b, (int) C, keep, out, (int) C);
}

// The upper triangle of out += X X', B x B, for the rows of a tile of kRun people.
static void add_square(int64_t B, int64_t people, const float* x, float* out) {
    cblas_ssyrk(CblasRowMajor, CblasUpper, CblasNoTrans, (int) B, (int) people, 1.0f, x, (int) kRun, 1.0f, out, (int) B);
}

// Called by every thread of a parallel region: runs `add` on one thread after the other, always in the same order, so that a run
// with as many threads gives the same sums to the last bit.
template <typename Add> static void in_turn(Add add) {
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_num_threads();
#endif
    #pragma omp for ordered schedule(static, 1)
    for (int k = 0; k < threads; ++k) {
        #pragma omp ordered
        add();
    }
}

static void check_block(const codes_t& codes, const reals_t& mean, const reals_t& scale, size_t people) {
    need(mean.shape(0) == codes.shape(0) && scale.shape(0) == codes.shape(0) && 4 * codes.shape(1) >= people,
         "whole-genome kernels: the genotypes do not match");
}

// out[j, c] = sum over people of x_ij e_ic
static void scores(codes_t codes, reals_t mean, reals_t scale, matrix_t<const float> e, matrix_t<double> out) {
    const int64_t n = (int64_t) e.shape(0), C = (int64_t) e.shape(1), B = (int64_t) codes.shape(0);
    check_block(codes, mean, scale, (size_t) n);
    need((int64_t) out.shape(0) == B && (int64_t) out.shape(1) == C, "scores: shapes differ");
    if (!C) return;
    const size_t stride = codes.shape(1);
    const uint8_t* G = codes.data();
    const double *mu = mean.data(), *sd = scale.data();
    const float* E = e.data();
    double* sums = out.data();
    const Counts counts;
    nb::gil_scoped_release nogil;
    std::fill(sums, sums + B * C, 0.0);
    #pragma omp parallel
    {
        std::vector<float> x((size_t) (kPeople * kVariants)), part((size_t) (kVariants * C));
        std::vector<double> mine((size_t) (B * C), 0.0);
        #pragma omp for schedule(static)
        for (int64_t first = 0; first < n; first += kPeople) {
            const int64_t people = std::min(kPeople, n - first);
            for (int64_t a = 0; a < B; a += kVariants) {
                const int64_t rows = std::min(kVariants, B - a);
                decode_tile(counts, G + (size_t) a * stride, stride, mu + a, sd + a, rows, first, people, x.data());
                multiply(false, rows, C, people, x.data(), kPeople, E + first * C, 0.0f, part.data());
                for (int64_t k = 0; k < rows * C; ++k) mine[(size_t) (a * C + k)] += part[(size_t) k];
            }
        }
        in_turn([&] { for (int64_t k = 0; k < B * C; ++k) sums[k] += mine[(size_t) k]; });
    }
}

// out += X coefficients, people x C.
static void forward(codes_t codes, reals_t mean, reals_t scale, matrix_t<const float> coefficients, matrix_t<float> out) {
    const int64_t n = (int64_t) out.shape(0), C = (int64_t) out.shape(1), B = (int64_t) codes.shape(0);
    check_block(codes, mean, scale, (size_t) n);
    need((int64_t) coefficients.shape(0) == B && (int64_t) coefficients.shape(1) == C, "forward: shapes differ");
    if (!C) return;
    const size_t stride = codes.shape(1);
    const uint8_t* G = codes.data();
    const double *mu = mean.data(), *sd = scale.data();
    const float* D = coefficients.data();
    float* F = out.data();
    const Counts counts;
    nb::gil_scoped_release nogil;
    #pragma omp parallel
    {
        std::vector<float> x((size_t) (kPeople * kVariants));
        #pragma omp for schedule(static)
        for (int64_t first = 0; first < n; first += kPeople) {
            const int64_t people = std::min(kPeople, n - first);
            for (int64_t a = 0; a < B; a += kVariants) {
                const int64_t rows = std::min(kVariants, B - a);
                decode_tile(counts, G + (size_t) a * stride, stride, mu + a, sd + a, rows, first, people, x.data());
                multiply(true, people, C, rows, x.data(), kPeople, D + a * C, 1.0f, F + first * C);
            }
        }
    }
}

// The block's coefficients of C columns, T traits and then their probes (T of the first draw, T of the second, ...), change by
// `change` (variants x C) and those of the covariates Z by `shift` (K x C). With d = X change:
//     predicted[i, t] += d[i, t],   own[p] += sum over i of probe[i, p] d[i, T + p],
//     e[i, c] -= d[i, c] + z_i' shift[:, c] for the people with trait c mod T (probe not 0).
// Then cross = Z'e and squares[t] = |e[:, t]|^2.
static void advance(codes_t codes, reals_t mean, reals_t scale, matrix_t<const float> change, matrix_t<const float> z,
                    matrix_t<const float> shift, matrix_t<const float> probe, matrix_t<float> e, matrix_t<float> predicted,
                    nb::ndarray<double, nb::shape<-1>, nb::c_contig, nb::device::cpu> own, matrix_t<double> cross,
                    nb::ndarray<double, nb::shape<-1>, nb::c_contig, nb::device::cpu> squares) {
    const int64_t n = (int64_t) e.shape(0), C = (int64_t) e.shape(1), Q = (int64_t) probe.shape(1), T = C - Q;
    const int64_t B = (int64_t) codes.shape(0), K = (int64_t) z.shape(1);
    check_block(codes, mean, scale, (size_t) n);
    need(T > 0 && Q >= T && Q % T == 0 && (int64_t) change.shape(0) == B && (int64_t) change.shape(1) == C && (int64_t) z.shape(0) == n
         && (int64_t) shift.shape(0) == K && (int64_t) shift.shape(1) == C && (int64_t) probe.shape(0) == n
         && (int64_t) predicted.shape(0) == n && (int64_t) predicted.shape(1) == T
         && (int64_t) own.shape(0) == Q && (int64_t) cross.shape(0) == K && (int64_t) cross.shape(1) == C
         && (int64_t) squares.shape(0) == T, "advance: shapes differ");
    const size_t stride = codes.shape(1);
    const uint8_t* G = codes.data();
    const double *mu = mean.data(), *sd = scale.data();
    const float *D = change.data(), *Z = z.data(), *S = shift.data(), *W = probe.data();
    float *E = e.data(), *F = predicted.data();
    double *own_sum = own.data(), *cross_sum = cross.data(), *square_sum = squares.data();
    const Counts counts;
    nb::gil_scoped_release nogil;
    std::fill(cross_sum, cross_sum + K * C, 0.0);
    std::fill(square_sum, square_sum + T, 0.0);
    #pragma omp parallel
    {
        std::vector<float> x((size_t) (kPeople * kVariants)), d((size_t) (kPeople * C)), part((size_t) (K * C));
        std::vector<double> mine((size_t) (K * C + C), 0.0);
        double *mine_own = mine.data() + K * C, *mine_square = mine_own + Q;
        #pragma omp for schedule(static)
        for (int64_t first = 0; first < n; first += kPeople) {
            const int64_t people = std::min(kPeople, n - first);
            for (int64_t a = 0; a < B; a += kVariants) {
                const int64_t rows = std::min(kVariants, B - a);
                decode_tile(counts, G + (size_t) a * stride, stride, mu + a, sd + a, rows, first, people, x.data());
                multiply(true, people, C, rows, x.data(), kPeople, D + a * C, a ? 1.0f : 0.0f, d.data());
            }
            const float *w = W + first * Q, *zz = Z + first * K;
            float *f = F + first * T, *r = E + first * C;
            for (int64_t i = 0; i < people; ++i) {
                const float* moved = d.data() + i * C;
                for (int64_t t = 0; t < T; ++t) f[i * T + t] += moved[t];
                for (int64_t p = 0; p < Q; ++p) mine_own[p] += (double) w[i * Q + p] * moved[T + p];
            }
            multiply(false, people, C, K, zz, K, S, 1.0f, d.data());
            for (int64_t i = 0; i < people; ++i) {
                const float* moved = d.data() + i * C;
                float* left = r + i * C;
                for (int64_t t = 0; t < T; ++t) {
                    if (w[i * Q + t] == 0.0f) continue;
                    for (int64_t c = t; c < C; c += T) left[c] -= moved[c];
                    mine_square[t] += (double) left[t] * left[t];
                }
            }
            multiply(true, K, C, people, zz, K, r, 0.0f, part.data());
            for (int64_t k = 0; k < K * C; ++k) mine[(size_t) k] += part[(size_t) k];
        }
        in_turn([&] {
            for (int64_t k = 0; k < K * C; ++k) cross_sum[k] += mine[(size_t) k];
            for (int64_t p = 0; p < Q; ++p) own_sum[p] += mine_own[p];
            for (int64_t t = 0; t < T; ++t) square_sum[t] += mine_square[t];
        });
    }
}

// n times the correlations of a block's variants among every `skip`-th run of kRun people. The diagonal is that of X'X of all
// n people exactly, and the matrix has no negative eigenvalue.
static void gram(codes_t codes, reals_t mean, reals_t scale, int64_t n, int64_t skip, matrix_t<float> out) {
    const int64_t B = (int64_t) codes.shape(0);
    check_block(codes, mean, scale, (size_t) n);
    need((int64_t) out.shape(0) == B && (int64_t) out.shape(1) == B && skip > 0 && n > 0, "gram: shapes differ");
    const size_t stride = codes.shape(1);
    const uint8_t* G = codes.data();
    const double *mu = mean.data(), *sd = scale.data();
    float* sums = out.data();
    const Counts counts;
    const int64_t step = skip * kRun;
    nb::gil_scoped_release nogil;
    std::fill(sums, sums + B * B, 0.0f);
    #pragma omp parallel
    {
        std::vector<float> x((size_t) (kRun * B)), mine((size_t) (B * B), 0.0f);
        #pragma omp for schedule(static)
        for (int64_t first = 0; first < n; first += step) {
            const int64_t people = std::min(kRun, n - first);
            decode_tile(counts, G, stride, mu, sd, B, first, people, x.data(), kRun);
            add_square(B, people, x.data(), mine.data());
        }
        in_turn([&] { for (int64_t k = 0; k < B * B; ++k) sums[k] += mine[(size_t) k]; });
    }
    std::vector<float> size((size_t) B);
    for (int64_t j = 0; j < B; ++j) size[(size_t) j] = sums[j * B + j] > 0.0f ? std::sqrt((float) n / sums[j * B + j]) : 0.0f;
    #pragma omp parallel for schedule(dynamic, 16)
    for (int64_t j = 0; j < B; ++j) {
        for (int64_t k = j + 1; k < B; ++k) sums[j * B + k] *= size[(size_t) j] * size[(size_t) k];
        sums[j * B + j] = sd[j] > 0.0 ? (float) n : 0.0f;
    }
    #pragma omp parallel for schedule(dynamic, 16)
    for (int64_t j = 0; j < B; ++j)
        for (int64_t k = 0; k < j; ++k) sums[j * B + k] = sums[k * B + j];
}

// Coordinate updates of a block for T traits, `sweeps` rounds at most, until no update moves a coefficient by more than
// `tolerance` of its sampling variance (squared). The prior of variant j is a mixture of normals with weights prior[t, k] and
// variances variance[t, k] weight[j]; noise[t] is the residual variance and share[t] the people of the trait over the people of
// `gram`. In: score = X'e at the coefficients `beta` (variants x C: traits, then their probes). Out: the new coefficients, their
// change and the expected number of variants in each component (count, T x J).
// A trait with noise 0 is left as it is.
//
// A probe's column holds the derivative of the coefficients by the trait in the direction of the probe: the posterior mean of
// b_j given its gradient u changes by Var(b_j) / noise per unit of u, and the probe's coefficient is that times its gradient.
static void posterior(matrix_t<const float> gram, matrix_t<const double> score, reals_t share, reals_t noise,
                      matrix_t<const double> prior, matrix_t<const double> variance, reals_t weight, matrix_t<double> beta,
                      matrix_t<double> change, matrix_t<double> count, int64_t sweeps, double tolerance) {
    const int64_t B = (int64_t) gram.shape(0), T = (int64_t) noise.shape(0), J = (int64_t) variance.shape(1);
    const int64_t C = (int64_t) beta.shape(1), Q = T ? C / T - 1 : 0;           // Q probes of each trait
    const auto shaped = [&](size_t a, size_t b, int64_t x, int64_t y) { return (int64_t) a == x && (int64_t) b == y; };
    need(T > 0 && C == (Q + 1) * T && (int64_t) gram.shape(1) == B && shaped(score.shape(0), score.shape(1), B, C) && (int64_t) share.shape(0) == T
         && shaped(prior.shape(0), prior.shape(1), T, J) && (int64_t) variance.shape(0) == T && (int64_t) weight.shape(0) == B
         && shaped(beta.shape(0), beta.shape(1), B, C) && shaped(change.shape(0), change.shape(1), B, C)
         && shaped(count.shape(0), count.shape(1), T, J) && J > 0, "posterior: shapes differ");
    const float* G = gram.data();
    const double *g = score.data(), *part = share.data(), *s2 = noise.data(), *pi = prior.data(), *v = variance.data(),
                 *w = weight.data();
    double *b = beta.data(), *D = change.data(), *N = count.data();
    nb::gil_scoped_release nogil;
    #pragma omp parallel for schedule(dynamic)
    for (int64_t t = 0; t < T; ++t) {
        std::vector<float> r((size_t) (B * (Q + 1)));          // X'e of the trait and of its probes as the block moves
        std::vector<double> start((size_t) J), log_weight((size_t) J), mean((size_t) J), second((size_t) J);
        for (int64_t q = 0; q <= Q; ++q)
            for (int64_t j = 0; j < B; ++j) {
                r[(size_t) (q * B + j)] = (float) g[j * C + q * T + t];
                D[j * C + q * T + t] = 0.0;
            }
        const double noise_t = s2[t], f = part[t], *v_t = v + t * J;
        if (!(noise_t > 0.0)) continue;
        double* n_k = N + t * J;
        for (int64_t k = 0; k < J; ++k) start[(size_t) k] = std::log(std::max(pi[t * J + k], 1e-300));
        for (int64_t round = 0; round < sweeps; ++round) {
            double largest = 0.0;
            std::fill(n_k, n_k + J, 0.0);
            for (int64_t j = 0; j < B; ++j) {
                const double d = (double) G[j * B + j] * f;
                if (!(d > 0.0)) continue;
                const float* row = G + j * B;
                const auto move = [&](int64_t q, double to) {              // column q of the trait; returns the change
                    double& at = b[j * C + q * T + t];
                    const double moved = to - at;
                    const float by = (float) (moved * f);
                    float* left = r.data() + q * B;
                    for (int64_t i = 0; i < B; ++i) left[i] -= by * row[i];
                    D[j * C + q * T + t] += moved;
                    at = to;
                    return moved;
                };
                const double u = r[(size_t) j] + d * b[j * C + t];
                double top = -std::numeric_limits<double>::infinity();
                for (int64_t k = 0; k < J; ++k) {
                    const double a = v_t[k] * w[j], under = d * a + noise_t;
                    mean[(size_t) k] = u * a / under;
                    second[(size_t) k] = noise_t * a / under;
                    log_weight[(size_t) k] = start[(size_t) k]
                        + 0.5 * (std::log(noise_t / under) + mean[(size_t) k] * u / noise_t);
                    top = std::max(top, log_weight[(size_t) k]);
                }
                double total = 0.0, m = 0.0, square = 0.0;
                for (int64_t k = 0; k < J; ++k) {
                    log_weight[(size_t) k] = std::exp(log_weight[(size_t) k] - top);
                    total += log_weight[(size_t) k];
                }
                for (int64_t k = 0; k < J; ++k) {
                    const double p = log_weight[(size_t) k] / total, c = mean[(size_t) k];
                    n_k[k] += p;
                    m += p * c;
                    square += p * (c * c + second[(size_t) k]);
                }
                const double slope = (square - m * m) / noise_t;
                for (int64_t q = 1; q <= Q; ++q) move(q, slope * (r[(size_t) (q * B + j)] + d * b[j * C + q * T + t]));
                const double moved = move(0, m);
                largest = std::max(largest, moved * moved * d / noise_t);
            }
            if (largest < tolerance) break;
        }
    }
}

static void bind(nb::module_& m) {
    m.def("wg_scores", &scores, nb::arg("codes"), nb::arg("mean"), nb::arg("scale"), nb::arg("e"), nb::arg("out").noconvert());
    m.def("wg_advance", &advance, nb::arg("codes"), nb::arg("mean"), nb::arg("scale"), nb::arg("change"), nb::arg("z"),
          nb::arg("shift"), nb::arg("probe"), nb::arg("e").noconvert(), nb::arg("predicted").noconvert(),
          nb::arg("own").noconvert(), nb::arg("cross").noconvert(), nb::arg("squares").noconvert());
    m.def("wg_forward", &forward, nb::arg("codes"), nb::arg("mean"), nb::arg("scale"), nb::arg("coefficients"),
          nb::arg("out").noconvert());
    m.def("wg_gram", &gram, nb::arg("codes"), nb::arg("mean"), nb::arg("scale"), nb::arg("n"), nb::arg("skip"),
          nb::arg("out").noconvert());
    m.def("wg_posterior", &posterior, nb::arg("gram"), nb::arg("score"), nb::arg("share"), nb::arg("noise"), nb::arg("prior"),
          nb::arg("variance"), nb::arg("weight"), nb::arg("beta").noconvert(), nb::arg("change").noconvert(), nb::arg("count").noconvert(),
          nb::arg("sweeps"), nb::arg("tolerance"));
}

}  // namespace whole_genome
