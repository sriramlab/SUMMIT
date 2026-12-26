// Tests of a set of rare variants (burden, SKAT and ACAT-V) for `summit sumstats genes`, calibrated to the distribution of the
// trait, and the tail of a weighted sum of chi-squares; included by gwascore.cpp.

// The logarithm of P(sum_k w_k chi2_1 > value) for k weights above zero, by a contour integral (summit.core.chisquares).
double chi_square_log_tail(const double* w, int64_t k, double value) {
    double top = 0.0, total = 0.0;
    for (int64_t i = 0; i < k; ++i) top = std::max(top, w[i]);
    if (std::isnan(value)) return value;
    if (top <= 0.0) return value >= 0.0 ? -std::numeric_limits<double>::infinity() : 0.0;
    if (value <= 0.0) return 0.0;
    std::vector<double> l;
    l.reserve(k);
    for (int64_t i = 0; i < k; ++i) if (w[i] > top * 1e-14) { l.push_back(2.0 * w[i] / top); total += w[i] / top; }
    const double x = value / top;
    const bool above = x > total;
    // the saddle point: K'(s) = x + 1/s, between 0 and 1/2 or below 0, by Newton steps inside a shrinking bracket
    auto sums = [&](double s, double& a, double& b, double& c) {
        a = b = c = 0.0;
        for (double v : l) { const double r = v / (1.0 - v * s); a += r; b += r * r; c += r * r * r; }
        a *= 0.5; b *= 0.5;                                    // K', K'', K''' of -1/2 sum log(1 - l s)
    };
    double low = above ? 0.0 : -(static_cast<double>(l.size()) + 2.0) / (2.0 * x), high = above ? 0.5 : 0.0;
    double s = 0.5 * (low + high), k1, k2, k3;
    for (int step = 0; step < 200; ++step) {
        sums(s, k1, k2, k3);
        const double slope = k1 - x - 1.0 / s;
        (slope < 0.0 ? low : high) = s;
        double next = s - slope / (k2 + 1.0 / (s * s));
        if (!(next > low && next < high)) next = 0.5 * (low + high);
        const bool done = std::abs(next - s) <= 1e-12 * std::abs(s);
        s = next;
        if (done) break;
    }
    sums(s, k1, k2, k3);
    const double second = k2 + 1.0 / (s * s), third = k3 - 2.0 / (s * s * s);
    const double rise = 1.0 / std::sqrt(second);
    const double bend = std::min(std::max(third / (3.0 * second * second), 0.02 * rise), rise);
    auto exponent = [&](double u, double& zr, double& zi, double& er, double& ei) {
        zr = s + bend * (std::cosh(u) - 1.0); zi = rise * std::sinh(u);
        double size = 1.0, turn = 0.0, logs = 0.0;
        for (double v : l) {
            const double a = 1.0 - v * zr, b = -v * zi;
            size *= a * a + b * b;
            if (size > 1e200 || size < 1e-200) { logs += std::log(size); size = 1.0; }
            turn += std::atan2(b, a);
        }
        er = -0.25 * (logs + std::log(size)) - zr * x; ei = -0.5 * turn - zi * x;
    };
    double zr, zi, er, ei, at;
    exponent(0.0, zr, zi, at, ei);
    auto point = [&](double u) {
        exponent(u, zr, zi, er, ei);
        const std::complex<double> f = std::exp(std::complex<double>(er - at, ei)) / std::complex<double>(zr, zi)
                                       * std::complex<double>(bend * std::sinh(u), rise * std::cosh(u));
        return f.imag();
    };
    double end = 1.0;
    for (int step = 0; step < 60; ++step) {
        exponent(end, zr, zi, er, ei);
        if (er - at <= -45.0) break;                           // the integrand is exp(-45) of its size at the saddle point
        end *= 1.25;
    }
    int64_t count = 16;
    double sum = 0.5 * point(0.0);
    for (int64_t i = 1; i <= count; ++i) sum += point(end * static_cast<double>(i) / static_cast<double>(count));
    double result = sum * end / static_cast<double>(count);
    while (count < 4096) {                                     // the trapezoid rule with twice the points until it settles
        for (int64_t i = 0; i < count; ++i) sum += point(end * (static_cast<double>(i) + 0.5) / static_cast<double>(count));
        count *= 2;
        const double next = sum * end / static_cast<double>(count);
        const bool done = std::abs(next - result) <= 1e-10 * std::abs(next);
        result = next;
        if (done) break;
    }
    const double pi = 3.14159265358979323846;
    const double out = above ? at + std::log(std::max(result, 0.0) / pi) : std::log1p(std::max(std::exp(at) * result / pi, -1.0));
    return std::min(out, 0.0);
}

void chi_square_log_tails(nb_vec1_ro<double> weights, nb_vec1_ro<double> values, nb_vec1_rw<double> out) {
    if (out.shape(0) != values.shape(0)) throw std::invalid_argument("chi_square_log_tails: shapes");
    nb::gil_scoped_release release;
    for (size_t i = 0; i < values.shape(0); ++i)
        out(i) = chi_square_log_tail(weights.data(), static_cast<int64_t>(weights.shape(0)), values(i));
}

// Eigenvalues of the symmetric n x n matrix a, of which the upper triangle is read and overwritten: Householder reduction to a
// tridiagonal matrix, then the implicit QL iteration.
void symmetric_eigenvalues(std::vector<double>& a, int64_t n, std::vector<double>& d) {
    std::vector<double> e(n, 0.0), v(n), p(n);
    d.assign(n, 0.0);
    for (int64_t k = 0; k + 2 < n; ++k) {
        const double* row = a.data() + k * n;
        d[k] = row[k];
        double norm = 0.0, vv = 0.0;
        for (int64_t j = k + 1; j < n; ++j) { v[j] = row[j]; norm += v[j] * v[j]; }
        norm = std::sqrt(norm);
        const double alpha = v[k + 1] > 0.0 ? -norm : norm;
        e[k] = alpha;
        v[k + 1] -= alpha;
        for (int64_t j = k + 1; j < n; ++j) { vv += v[j] * v[j]; p[j] = 0.0; }
        if (vv <= 0.0) continue;
        for (int64_t i = k + 1; i < n; ++i) {
            const double* r = a.data() + i * n;
            const double vi = v[i];
            double sum = r[i] * vi;
            for (int64_t j = i + 1; j < n; ++j) { sum += r[j] * v[j]; p[j] += r[j] * vi; }
            p[i] += sum;
        }
        double pv = 0.0;
        for (int64_t j = k + 1; j < n; ++j) { p[j] *= 2.0 / vv; pv += p[j] * v[j]; }
        for (int64_t j = k + 1; j < n; ++j) p[j] -= pv / vv * v[j];
        for (int64_t i = k + 1; i < n; ++i) {
            double* r = a.data() + i * n;
            const double vi = v[i], pi = p[i];
            for (int64_t j = i; j < n; ++j) r[j] -= vi * p[j] + pi * v[j];
        }
    }
    if (n > 1) { d[n - 2] = a[(n - 2) * n + n - 2]; e[n - 2] = a[(n - 2) * n + n - 1]; }
    if (n > 0) d[n - 1] = a[n * n - 1];
    for (int64_t l = 0; l < n; ++l)
        for (int step = 0; step < 60; ++step) {
            int64_t m = l;
            for (; m + 1 < n; ++m)
                if (std::abs(e[m]) <= std::numeric_limits<double>::epsilon() * (std::abs(d[m]) + std::abs(d[m + 1]))) break;
            if (m == l) break;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]), r = std::hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + (g >= 0.0 ? r : -r));
            double s = 1.0, c = 1.0, q = 0.0;
            int64_t i = m - 1;
            for (; i >= l; --i) {
                const double f = s * e[i], b = c * e[i];
                r = std::hypot(f, g);
                e[i + 1] = r;
                if (r == 0.0) { d[i + 1] -= q; e[m] = 0.0; break; }
                s = f / r; c = g / r;
                g = d[i + 1] - q;
                r = (d[i] - g) * s + 2.0 * c * b;
                q = s * r;
                d[i + 1] = g + q;
                g = c * r - b;
            }
            if (r == 0.0 && i >= l) continue;
            d[l] -= q; e[l] = g; e[m] = 0.0;
        }
}

// The cumulant generating functions K(s) of what one minor allele adds to the score, for the people of each stratum of each trait
// (summit.gwas.draws.cumulants): tabulated with K' and K'' at the points s = -S_0 .. 0 .. S_1 of the trait, which are
// w sinh(b_side i / P) for i = 0..P on each side, with the end S_side at i = P and one w for both sides: b is BEND on the shorter.
struct Cumulants {
    static constexpr double BEND = 5.0;
    const double *scale, *table, *spread;                  // traits x 2, strata x (2 P + 1) x 3, variance of each trait's residuals
    const int32_t* first;                                  // trait t has the strata first[t] .. first[t + 1] - 1
    int64_t P;
    std::vector<double> width, bend;                       // w of each trait, b of its sides

    Cumulants(const double* scale, const double* table, const double* spread, const int32_t* first, int64_t P, int64_t T)
        : scale(scale), table(table), spread(spread), first(first), P(P), width(T), bend(2 * T) {
        for (int64_t t = 0; t < T; ++t) {
            width[t] = std::min(scale[2 * t], scale[2 * t + 1]) / std::sinh(BEND);
            for (int side = 0; side < 2; ++side) bend[2 * t + side] = std::asinh(scale[2 * t + side] / width[t]);
        }
    }
    int64_t strata(int64_t t) const { return first[t + 1] - first[t]; }
    double variance(int64_t t, int64_t g) const { return table[((first[t] + g) * (2 * P + 1) + P) * 3 + 2]; }
    // where |s| lies between two points, and the weights of the cubic there
    struct Place { int64_t low, high; double sign, p0, q0, p1, q1, x, beyond; };
    Place place(int64_t t, int side, double s) const {
        const double S = scale[t * 2 + side], w = width[t], step = bend[t * 2 + side] / static_cast<double>(P), inside = std::min(s, S);
        const int64_t i = std::min(static_cast<int64_t>(std::asinh(inside / w) / step), P - 1);
        const double s0 = w * std::sinh(step * static_cast<double>(i)), s1 = w * std::sinh(step * static_cast<double>(i + 1));
        const double h = s1 - s0, x = (inside - s0) / h, y = 1.0 - x;
        return {(P + (side ? i : -i)) * 3, (P + (side ? i + 1 : -i - 1)) * 3, side ? 1.0 : -1.0, y * y * (1.0 + 2.0 * x),
                x * y * y * h, x * x * (3.0 - 2.0 * x), -x * x * y * h, x, std::max(s - S, 0.0)};
    }
    // K, K' and K'' of a stratum there, as functions of |s|: K' has the sign of the side taken off
    void at(int64_t t, int64_t g, const Place& p, double& k0, double& k1, double& k2) const {
        const double *of = table + (first[t] + g) * (2 * P + 1) * 3, *a = of + p.low, *b = of + p.high;
        k0 = p.p0 * a[0] + p.q0 * p.sign * a[1] + p.p1 * b[0] + p.q1 * p.sign * b[1];
        k1 = p.p0 * p.sign * a[1] + p.q0 * a[2] + p.p1 * p.sign * b[1] + p.q1 * b[2];
        k2 = (1.0 - p.x) * a[2] + p.x * b[2];
        k0 += p.beyond * k1;                               // all weight is on the extreme residual beyond the last point
    }
};

// The normal score of a score z (its size) with the same P value: that of |z| or more, in either direction, for the sum over
// the count[g * most + c - 1] people of stratum g with c alleles each of c times what an allele adds in g. z has the variance that
// the residuals of the trait have as a whole; the strata, and relatives, give the sum another one. Both tails come from the
// saddlepoint formula of Barndorff-Nielsen, and neither can be above exp(K(s) - s x), a bound at every s. The bound is the
// probability itself where all carriers must have the most extreme residual, as when each carrier is a case, and goes to 0 for a
// tail that no carriers can reach. The formula, made for a continuous sum, says nothing there. Below CALIBRATED the score is
// taken as normal.
constexpr double CALIBRATED = 1.5, PI = 3.14159265358979323846;
double normal_score(const Cumulants& K, int64_t t, double z, const double* count, int64_t most) {
    const int64_t G = K.strata(t);
    double pooled = 0.0, spread = 0.0;
    for (int64_t g = 0; g < G; ++g) {
        double squares = 0.0;
        for (int64_t c = 1; c <= most; ++c) squares += count[g * most + c - 1] * static_cast<double>(c * c);
        pooled += squares * K.spread[t]; spread += squares * K.variance(t, g);
    }
    z = std::abs(z);
    if (!(z > 0.0) || !(spread > 0.0)) return z;
    const double target = z * std::sqrt(pooled);
    z = target / std::sqrt(spread);
    if (!(z > CALIBRATED)) return z;
    double tail[2];                                        // the logarithm of the probability of each
    for (int side = 0; side < 2; ++side) {
        double low = 0.0, high = K.scale[t * 2 + side], s = std::min(target / spread, 0.5 * high), k0, k1, k2;
        auto sums = [&](double at) {
            k0 = k1 = k2 = 0.0;
            for (int64_t c = 1; c <= most; ++c) {
                const double m = static_cast<double>(c);
                const Cumulants::Place place = K.place(t, side, m * at);
                for (int64_t g = 0; g < G; ++g) {
                    const double people = count[g * most + c - 1];
                    if (people == 0.0) continue;
                    double a0, a1, a2;
                    K.at(t, g, place, a0, a1, a2);
                    k0 += people * a0; k1 += people * m * a1; k2 += people * m * m * a2;
                }
            }
        };
        sums(high);
        const bool reached = k1 > target;
        if (!reached) s = high;
        else
            for (int step = 0; step < 60; ++step) {
                sums(s);
                const double over = k1 - target;
                (over > 0.0 ? high : low) = s;
                if (std::abs(over) <= 1e-9 * target) break;
                double next = s - over / k2;
                if (!(next > low && next < high)) next = 0.5 * (low + high);
                if (std::abs(next - s) <= 1e-13 * s) break;
                s = next;
            }
        const double half = std::max(s * target - k0, 0.0), r = std::sqrt(2.0 * half), v = s * std::sqrt(std::max(k2, 0.0));
        tail[side] = -half;
        if (reached && v > 0.0) {
            const double root = r > 1e-6 ? r + std::log(v / r) / r : 0.0;
            // log of the upper normal tail; far out from its expansion, whose next term is 3 / root^4
            const double upper = root < 30.0 ? std::log(0.5 * std::erfc(root * std::sqrt(0.5)))
                                             : -0.5 * root * root - std::log(root * std::sqrt(2.0 * PI)) - 1.0 / (root * root);
            tail[side] = std::min(tail[side], upper);
        }
    }
    const double most_likely = std::max(tail[0], tail[1]);
    const double goal = std::min(most_likely + std::log1p(std::exp(std::min(tail[0], tail[1]) - most_likely)), 0.0);
    // w with P(|normal| > w) = exp(goal): from the expansion of the tail, then by Newton steps where erfc has its digits
    double w = std::sqrt(std::max(-2.0 * goal, 0.0));
    if (w > 2.0) for (int step = 0; step < 4; ++step) w = std::sqrt(-2.0 * goal - std::log(0.5 * PI) - 2.0 * std::log(w));
    if (w > 36.0) return w;
    for (int step = 0; step < 50; ++step) {
        const double e = std::erfc(w * std::sqrt(0.5)), move = (std::log(e) - goal) * e / (std::sqrt(2.0 / PI) * std::exp(-0.5 * w * w));
        w = std::max(w + move, 0.0);
        if (std::abs(move) <= 1e-12 * (1.0 + w)) break;
    }
    return w;
}

constexpr uint8_t NO_STRATUM = 255;                             // the stratum of a person without the trait

// The cumulant generating function of what one minor allele adds to the score in each stratum, when relatives share alleles, with its
// first two derivatives. The copies of an allele that people have from one ancestor are a cluster C, and the clusters are a Poisson
// process given that there are as many alleles as were seen in the stratum. With y_i = exp(h + s r_i) and E_i the expectation over the
// cluster of an allele of person i, the sum over all clusters is A(s, h) = sum_i E_i[prod_C y / |C|], since every cluster is met from
// each of its members. For the n people of the stratum the number of alleles seen fixes h by dA/dh = sum_i E_i[prod_C y] = n, and then
//     n K = A(s, h) - A(0, 0) - n h,     n K' = A_s,     n K'' = A_ss - A_sh^2 / A_hh,
// where the derivatives of A have factors r_C, the sum of the residuals of the cluster, and |C|. A is a sum of exponentials with
// positive weights, so that K is convex whatever the relatives are. Without them K = log mean exp(s r). Relative j of i is in the
// cluster with the probability share_ij whatever the others do (side 0), as for siblings and for the children of i, or only where the
// allele of i comes from one of two parents (sides 1 and 2). Relatives in other strata are not in the cluster. `alone` has the sums of
// exp(s r), r exp(s r) and r^2 exp(s r) of the `solitary` people of each stratum, who have no relatives, and `out` gets K, K' and K''.
using nb_points_ro = nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
using nb_points_rw = nb::ndarray<double, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
void family_cumulants(nb_vec1_ro<int64_t> ptr, nb_vec1_ro<int32_t> relative, nb_vec1_ro<double> share, nb_vec1_ro<uint8_t> side,
                      nb_vec1_ro<double> residual, nb_vec1_ro<uint8_t> stratum, nb_vec1_ro<double> s, nb_points_ro alone,
                      nb_vec1_ro<double> solitary, nb_vec1_ro<double> people, nb_points_rw out, int threads) {
    const int64_t n = residual.shape(0), points = s.shape(0), G = people.shape(0);
    auto is = [&](const auto& a) { return a.shape(0) == s.shape(0) && a.shape(1) == people.shape(0) && a.shape(2) == 3; };
    if (ptr.shape(0) != residual.shape(0) + 1 || relative.shape(0) != share.shape(0) || relative.shape(0) != side.shape(0)
        || static_cast<int64_t>(relative.shape(0)) != ptr(n) || stratum.shape(0) != residual.shape(0) || !is(alone) || !is(out)
        || solitary.shape(0) != people.shape(0))
        throw std::invalid_argument("family_cumulants: shapes");
    for (int64_t e = 0; e < ptr(n); ++e)
        if (relative(e) < 0 || relative(e) >= n || side(e) > 2 || !(share(e) >= 0.0 && share(e) <= 1.0))
            throw std::invalid_argument("family_cumulants: relative out of range");
    for (int64_t i = 0; i < n; ++i)
        if (stratum(i) != NO_STRATUM && stratum(i) >= G) throw std::invalid_argument("family_cumulants: stratum out of range");
    std::vector<uint8_t> sided(n, 0);
    for (int64_t i = 0; i < n; ++i)
        for (int64_t e = ptr(i); e < ptr(i + 1); ++e) sided[i] |= side(e) != 0;
    // `add(q, j)` for each relative j that is in the cluster of an allele of i with probability q > 0, by the parent it came from
    auto each = [&](int64_t i, auto&& begin, auto&& add, auto&& end) {
        for (int from = sided[i] ? 1 : 0; from <= (sided[i] ? 2 : 0); ++from) {
            begin();
            for (int64_t e = ptr(i); e < ptr(i + 1); ++e) {
                const int64_t j = relative(e);
                if (stratum(j) != stratum(i) || (side(e) != 0 && side(e) != from)) continue;
                add(side(e) ? std::min(2.0 * share(e), 1.0) : share(e), j);
            }
            end(sided[i] ? 0.5 : 1.0);
        }
    };
    struct Sums { double a, h, s, ss, sh, hh; };               // A and its derivatives
    // of the related people, for their y; without `all` only the derivatives h and hh
    auto clusters = [&](const std::vector<double>& y, std::vector<double>& poly, bool all, std::vector<Sums>& sum) {
        std::fill(sum.begin(), sum.end(), Sums{0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
        for (int64_t i = 0; i < n; ++i) {
            if (stratum(i) == NO_STRATUM) continue;
            Sums& to = sum[stratum(i)];
            if (!all) {
                double whole = 1.0, size = 1.0;                // sums over the clusters of prod y and |C| prod y, but for y_i
                each(i, [&] { whole = size = 1.0; },
                     [&](double q, int64_t j) { const double keep = 1.0 - q, with = q * y[j]; size = size * (keep + with) + whole * with; whole *= keep + with; },
                     [&](double weight) { to.h += weight * y[i] * whole; to.hh += weight * y[i] * size; });
                continue;
            }
            // by the number l of relatives in the cluster, the sums of prod y times 1, r and r^2, r the residuals of these relatives
            each(i, [&] { poly.assign({1.0, 0.0, 0.0}); },
                 [&](double q, int64_t j) {
                     const double keep = 1.0 - q, with = q * y[j], r = residual(j);
                     poly.insert(poly.end(), 3, 0.0);
                     for (size_t l = poly.size() / 3 - 1; l > 0; --l) {
                         double *to_ = &poly[3 * l], *of = to_ - 3;
                         to_[2] = keep * to_[2] + with * (of[2] + r * (2.0 * of[1] + r * of[0]));
                         to_[1] = keep * to_[1] + with * (of[1] + r * of[0]);
                         to_[0] = keep * to_[0] + with * of[0];
                     }
                     for (int k = 0; k < 3; ++k) poly[k] *= keep;
                 },
                 [&](double weight) {
                     const double r = residual(i), w = weight * y[i];
                     for (size_t l = 0; l < poly.size() / 3; ++l) {
                         const double size = static_cast<double>(l + 1), *of = &poly[3 * l];
                         const double one = of[1] + r * of[0], two = of[2] + r * (2.0 * of[1] + r * of[0]);
                         to.a += w * of[0] / size; to.h += w * of[0]; to.hh += w * of[0] * size;
                         to.s += w * one / size; to.sh += w * one; to.ss += w * two / size;
                     }
                 });
        }
    };
    std::vector<double> ones(n, 1.0), first;
    std::vector<Sums> start(G);
    clusters(ones, first, true, start);
    bool failed = false;
    nb::gil_scoped_release release;
#pragma omp parallel num_threads(thread_count(threads)) reduction(|| : failed)
    {
        std::vector<double> e(n), y(n), poly, x(G);
        std::vector<Sums> sum(G);
#pragma omp for schedule(dynamic, 1)
        for (int64_t k = 0; k < points; ++k) {
            for (int64_t g = 0; g < G; ++g) x[g] = alone(k, g, 0);
            for (int64_t i = 0; i < n; ++i)
                if (stratum(i) != NO_STRATUM) { e[i] = std::exp(s(k) * residual(i)); x[stratum(i)] += e[i]; }
            for (int64_t g = 0; g < G; ++g) x[g] = people(g) / x[g];
            auto weigh = [&] { for (int64_t i = 0; i < n; ++i) y[i] = stratum(i) == NO_STRATUM ? 0.0 : x[stratum(i)] * e[i]; };
            bool found = false;
            for (int step = 0; step < 200 && !found; ++step) {     // Newton's steps for log(alleles) as a function of h = log(x),
                weigh(); clusters(y, poly, false, sum);            // which is convex and increasing
                found = true;
                for (int64_t g = 0; g < G; ++g) {
                    const double single = x[g] * alone(k, g, 0), seen = single + sum[g].h;
                    if (!std::isfinite(seen)) { x[g] *= 0.1; found = false; continue; }
                    const double off = std::log(people(g) / seen);
                    x[g] *= std::exp(std::max(off * seen / (single + sum[g].hh), -5.0));
                    found &= std::abs(off) <= 1e-9;
                }
            }
            failed |= !found;
            weigh(); clusters(y, poly, true, sum);
            for (int64_t g = 0; g < G; ++g) {
                const Sums& f = sum[g];
                const double single = x[g] * alone(k, g, 0), one = x[g] * alone(k, g, 1), sh = one + f.sh;
                out(k, g, 0) = (single - solitary(g) + f.a - start[g].a) / people(g) - std::log(x[g]);
                out(k, g, 1) = (one + f.s) / people(g);
                out(k, g, 2) = (x[g] * alone(k, g, 2) + f.ss - sh * sh / (single + f.hh)) / people(g);
            }
        }
    }
    if (failed) throw std::runtime_error("family_cumulants: no solution for the number of alleles");
}

// normal_score for traits of one stratum: item k is a score of trait[k] with one allele in each of count[k] people.
void normal_scores(nb_mat2c_ro<double> scale, nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu> table,
                   nb_vec1_ro<double> spread, nb_vec1_ro<int32_t> first, nb_vec1_ro<int32_t> trait, nb_vec1_ro<double> z,
                   nb_vec1_ro<double> count, nb_vec1_rw<double> out, int threads) {
    const int64_t T = scale.shape(0), items = z.shape(0);
    if (scale.shape(1) != 2 || table.shape(0) != scale.shape(0) || table.shape(1) < 5 || table.shape(1) % 2 == 0 || table.shape(2) != 3
        || spread.shape(0) != scale.shape(0) || first.shape(0) != scale.shape(0) + 1 || trait.shape(0) != z.shape(0)
        || count.shape(0) != z.shape(0) || out.shape(0) != z.shape(0))
        throw std::invalid_argument("normal_scores: shapes");
    for (int64_t t = 0; t <= T; ++t) if (first(t) != t) throw std::invalid_argument("normal_scores: one stratum per trait");
    for (int64_t k = 0; k < items; ++k) if (trait(k) < 0 || trait(k) >= T) throw std::invalid_argument("normal_scores: trait out of range");
    const Cumulants K(scale.data(), table.data(), spread.data(), first.data(), static_cast<int64_t>(table.shape(1) / 2), T);
    nb::gil_scoped_release release;
#pragma omp parallel for schedule(static) num_threads(thread_count(threads))
    for (int64_t k = 0; k < items; ++k) out(k) = normal_score(K, trait(k), z(k), &count(k), 1);
}

// Row r has the variants set_var[set_ptr[r]: set_ptr[r + 1]]; those marked `few` enter as one, the sum of their minor alleles.
// `stratum` (people x traits) is the stratum of each person among those of the trait.
// A trait gives the scores U = X'r and its design the matrix V = X'PX. Each U_j is replaced by the normal score of the same P
// value times sqrt(V_jj), and Q = sum_j U_j^2. Where Q is more than a standard deviation above its mean under no effect, value
// is the P value from the eigenvalues of V and df is 0; elsewhere the P value is that of a chi-square with df degrees of
// freedom above value (the first two moments), and NaN where V is zero. acat holds the combined P value of the variants, each
// weighted by its variance, and burden that of the sum of all alleles.
void gene_variance(nb_vec1_ro<int64_t> car_ptr, nb_vec1_ro<int32_t> car_idx, nb_vec1_ro<uint8_t> car_val,
                   nb_vec1_ro<uint8_t> few, nb_vec1_ro<int64_t> set_ptr, nb_vec1_ro<int32_t> set_var, nb_mat2c_ro<double> R,
                   nb_mat2c_ro<uint8_t> obs, nb_vec1_ro<int32_t> design, nb_mat2c_ro<double> Z,
                   nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu> Hinv, nb_mat2c_ro<double> scale,
                   nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu> table, nb_vec1_ro<double> spread,
                   nb_mat2c_ro<uint8_t> stratum, nb_vec1_ro<int32_t> first, nb_mat2c_rw<double> value,
                   nb_mat2c_rw<double> df, nb_mat2c_rw<double> acat, nb_mat2c_rw<double> burden, nb_vec1_rw<int64_t> entered,
                   int threads) {
    const int64_t n = R.shape(0), T = R.shape(1), D = obs.shape(1), K = Z.shape(1);
    const int64_t rows = static_cast<int64_t>(set_ptr.shape(0)) - 1, variants = static_cast<int64_t>(car_ptr.shape(0)) - 1;
    auto is = [&](const nb_mat2c_rw<double>& m) {
        return m.shape(0) == static_cast<size_t>(rows) && m.shape(1) == static_cast<size_t>(T);
    };
    if (obs.shape(0) != R.shape(0) || Z.shape(0) != R.shape(0) || Hinv.shape(0) != obs.shape(1) || Hinv.shape(1) != Z.shape(1)
        || Hinv.shape(2) != Z.shape(1) || design.shape(0) != R.shape(1) || few.shape(0) != static_cast<size_t>(variants)
        || !is(value) || !is(df) || !is(acat) || !is(burden) || entered.shape(0) != static_cast<size_t>(rows)
        || scale.shape(0) != R.shape(1) || scale.shape(1) != 2 || first.shape(0) != R.shape(1) + 1 || first(0) != 0
        || table.shape(0) != static_cast<size_t>(first(T)) || table.shape(1) < 5 || table.shape(1) % 2 == 0 || table.shape(2) != 3
        || spread.shape(0) != R.shape(1) || stratum.shape(0) != R.shape(0) || stratum.shape(1) != R.shape(1))
        throw std::invalid_argument("gene_variance: shapes");
    for (int64_t i = 0; i < n; ++i)
        for (int64_t t = 0; t < T; ++t)
            if (NO_STRATUM != stratum(i, t) && stratum(i, t) >= first(t + 1) - first(t))
                throw std::invalid_argument("gene_variance: stratum out of range");
    for (int64_t e = 0; e < set_ptr(rows); ++e)
        if (set_var(e) < 0 || set_var(e) >= variants) throw std::invalid_argument("gene_variance: variant out of range");
    for (int64_t e = 0; e < car_ptr(variants); ++e)
        if (car_idx(e) < 0 || car_idx(e) >= n) throw std::invalid_argument("gene_variance: person out of range");
    for (int64_t t = 0; t < T; ++t)
        if (design(t) < 0 || design(t) >= D) throw std::invalid_argument("gene_variance: design out of range");
    const double nan = std::numeric_limits<double>::quiet_NaN(), pi = 3.14159265358979323846;
    const double *Rp = R.data(), *Zp = Z.data(), *Hp = Hinv.data();
    const uint8_t *O = obs.data(), *G = stratum.data();
    const int32_t* F = first.data();
    const int64_t strata = first(T);
    const Cumulants K0(scale.data(), table.data(), spread.data(), F, static_cast<int64_t>(table.shape(1) / 2), T);
    // the largest sets first, so that no thread is left with one at the end
    std::vector<int64_t> order(rows);
    for (int64_t r = 0; r < rows; ++r) order[r] = r;
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return set_ptr(a + 1) - set_ptr(a) > set_ptr(b + 1) - set_ptr(b);
    });
    nb::gil_scoped_release release;
#pragma omp parallel num_threads(thread_count(threads))
    {
        std::vector<int32_t> slot(n, -1), people;              // of a person among those of the pooled column or of the set
        std::vector<double> pooled, U, S, A, SH, V, W, l, count, all, total;
        struct Entry { int32_t person, column; double copies; };
        std::vector<Entry> entries;
        struct Pair { int32_t person, a, b; double weight; };
        std::vector<Pair> both;
        std::vector<int32_t> last;
        std::vector<int64_t> previous;
#pragma omp for schedule(dynamic, 1)
        for (int64_t place = 0; place < rows; ++place) {
            const int64_t row = order[place];
            // columns: the variants with many alleles, then the sum of the others
            entries.clear(); people.clear(); pooled.clear();
            int64_t J = 0;
            for (int64_t e = set_ptr(row); e < set_ptr(row + 1); ++e) {
                const int32_t v = set_var(e);
                for (int64_t c = car_ptr(v); c < car_ptr(v + 1); ++c) {
                    const int32_t i = car_idx(c);
                    if (!few(v)) { entries.push_back({i, static_cast<int32_t>(J), static_cast<double>(car_val(c))}); continue; }
                    if (slot[i] < 0) { slot[i] = static_cast<int32_t>(people.size()); people.push_back(i); pooled.push_back(0.0); }
                    pooled[slot[i]] += car_val(c);
                }
                if (!few(v)) ++J;
            }
            if (!people.empty()) {
                for (size_t k = 0; k < people.size(); ++k) entries.push_back({people[k], static_cast<int32_t>(J), pooled[k]});
                ++J;
            }
            for (int32_t i : people) slot[i] = -1;
            entered(row) = J;
            // people who have several columns
            both.clear(); people.clear(); last.clear(); total.clear(); previous.assign(entries.size(), -1);
            double copies = 1.0;
            for (size_t e = 0; e < entries.size(); ++e) {
                const int32_t i = entries[e].person;
                if (slot[i] < 0) { slot[i] = static_cast<int32_t>(people.size()); people.push_back(i); last.push_back(-1); total.push_back(0.0); }
                copies = std::max(copies, entries[e].copies); total[slot[i]] += entries[e].copies;
                previous[e] = last[slot[i]];
                for (int64_t f = previous[e]; f >= 0; f = previous[f])
                    both.push_back({i, entries[f].column, entries[e].column, entries[f].copies * entries[e].copies});
                last[slot[i]] = static_cast<int32_t>(e);
            }
            for (int32_t i : people) slot[i] = -1;
            // the people with 1, 2, ... alleles in each stratum of a trait: all[(F[t] + g) CA + c - 1] of the set, and of column j
            // count[(F[t] J + j G_t + g) C + c - 1], so that the strata of a trait and column are together
            const int64_t C = static_cast<int64_t>(copies), CA = total.empty() ? 1 : static_cast<int64_t>(*std::max_element(total.begin(), total.end()));
            count.assign(strata * J * C, 0.0); all.assign(strata * CA, 0.0);
            for (size_t k = 0; k < people.size(); ++k) {
                const uint8_t* g = G + people[k] * T;
                for (int64_t t = 0; t < T; ++t)
                    if (g[t] != NO_STRATUM) all[(F[t] + g[t]) * CA + static_cast<int64_t>(total[k]) - 1] += 1.0;
            }
            U.assign(J * T, 0.0); S.assign(D * J * K, 0.0); A.assign(D * J, 0.0);
            for (const Entry& e : entries) {
                const double x = e.copies, *r = Rp + e.person * T, *z = Zp + e.person * K;
                const uint8_t *o = O + e.person * D, *g = G + e.person * T;
                double* u = U.data() + e.column * T;
                const int64_t copy = static_cast<int64_t>(x) - 1;
                for (int64_t t = 0; t < T; ++t) {
                    u[t] += x * r[t];
                    if (g[t] != NO_STRATUM) count[(F[t] * J + e.column * (F[t + 1] - F[t]) + g[t]) * C + copy] += 1.0;
                }
                for (int64_t d = 0; d < D; ++d) {
                    if (!o[d]) continue;
                    double* s = S.data() + (d * J + e.column) * K;
                    for (int64_t c = 0; c < K; ++c) s[c] += x * z[c];
                    A[d * J + e.column] += x * x;
                }
            }
            SH.resize(J * K); V.resize(J * J);
            for (int64_t d = 0; d < D; ++d) {
                const double *H = Hp + d * K * K, *Sd = S.data() + d * J * K;
                std::fill(SH.begin(), SH.end(), 0.0); std::fill(V.begin(), V.end(), 0.0);
                for (int64_t j = 0; j < J; ++j)
                    for (int64_t c = 0; c < K; ++c)
                        for (int64_t k = 0; k < K; ++k) SH[j * K + k] += Sd[j * K + c] * H[c * K + k];
                for (int64_t j = 0; j < J; ++j) V[j * J + j] = A[d * J + j];
                for (const Pair& p : both)
                    if (O[p.person * D + d]) V[std::min(p.a, p.b) * J + std::max(p.a, p.b)] += p.weight;
                double c1 = 0.0, c2 = 0.0, whole = 0.0;
                for (int64_t j = 0; j < J; ++j)
                    for (int64_t k = j; k < J; ++k) {
                        double q = 0.0;
                        for (int64_t c = 0; c < K; ++c) q += SH[j * K + c] * Sd[k * K + c];
                        double& v = V[j * J + k];
                        v -= q;
                        whole += k == j ? v : 2.0 * v;
                        if (k == j) { v = v > 1e-6 ? v : 0.0; c1 += v; c2 += v * v; } else c2 += 2.0 * v * v;
                    }
                l.clear();
                for (int64_t t = 0; t < T; ++t) {
                    if (design(t) != d) continue;
                    burden(row, t) = nan;
                    if (!(c1 > 0.0)) { value(row, t) = nan; df(row, t) = 0.0; acat(row, t) = nan; continue; }
                    double q = 0.0, sum = 0.0, u = 0.0;
                    for (int64_t j = 0; j < J; ++j) {
                        const double v = V[j * J + j];
                        u += U[j * T + t];
                        if (!(v > 0.0)) continue;
                        const double w = normal_score(K0, t, U[j * T + t] / std::sqrt(v),
                                                      count.data() + (F[t] * J + j * K0.strata(t)) * C, C);
                        q += w * w * v;
                        const double p = std::min(std::max(std::erfc(w * std::sqrt(0.5)), 1e-300), 0.99);
                        sum += v / c1 * (p < 1e-10 ? 1.0 / (pi * p) : std::tan(pi * (0.5 - p)));
                    }
                    if (whole > 1e-6)
                        burden(row, t) = std::erfc(normal_score(K0, t, u / std::sqrt(whole), all.data() + F[t] * CA, CA) * std::sqrt(0.5));
                    acat(row, t) = sum > 1e10 ? 1.0 / (pi * sum) : 0.5 - std::atan(sum) / pi;
                    if (q - c1 <= std::sqrt(2.0 * c2)) { value(row, t) = q * c1 / c2; df(row, t) = c1 * c1 / c2; continue; }
                    if (l.empty()) {
                        W = V;
                        symmetric_eigenvalues(W, J, l);
                        for (double& v : l) v = std::max(v, 0.0);
                    }
                    value(row, t) = std::exp(chi_square_log_tail(l.data(), J, q)); df(row, t) = 0.0;
                }
            }
        }
    }
}
