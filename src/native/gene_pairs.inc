// Pairs of carriers for `summit sumstats genes`, included by gwascore.cpp.
//
// A row is a set of rare variants of one gene, and b_i the number of their minor alleles that person i has. For columns a_i of
// per-person values the kernel forms
//
//     sum over ordered pairs (i, i') of two people who have no variant of the gene in common of  a_i a_i'
//       = (sum_i a_i)^2 - sum_j (sum_{i has j} a_i)^2 + sum_{i, i'} (c - 1) a_i a_i' over the pairs that share c >= 2 variants,
//
// where the last two sums include i = i' and run over all variants j of the gene. Few people have two rare variants of a gene,
// so the last sum runs over groups of people with the same variants. The columns are b_i r_i for the residual r of a trait,
// b_i (Pb)_i for each design P (the people and covariates of a trait), whose sum is the coefficient of the squared effect, and
// b_i q_i for an orthonormal basis q of the covariates.
struct GenePeople {
    std::vector<int32_t> people;                       // of the gene's carriers
    std::vector<int64_t> ptr;                          // their variants (positions in the gene) and copies
    std::vector<int32_t> variant;
    std::vector<uint8_t> copies;
    std::vector<int32_t> group;                        // of the people with two or more variants, or -1
    int32_t groups = 0;
    struct Common { int32_t p, q; double weight; };    // groups that share c >= 2 variants: c - 1, twice when p != q
    std::vector<Common> common;
};

void gene_people(const int64_t* CP, const int32_t* CI, const uint8_t* CV, const int32_t* var, int64_t m,
                 std::vector<int32_t>& slot, GenePeople& g) {
    g.people.clear(); g.common.clear(); g.groups = 0;
    std::vector<int64_t> count;
    for (int64_t j = 0; j < m; ++j)
        for (int64_t e = CP[var[j]]; e < CP[var[j] + 1]; ++e) {
            int32_t& s = slot[CI[e]];
            if (s < 0) { s = static_cast<int32_t>(g.people.size()); g.people.push_back(CI[e]); count.push_back(0); }
            ++count[s];
        }
    const int64_t k = static_cast<int64_t>(g.people.size());
    g.ptr.assign(k + 1, 0);
    for (int64_t i = 0; i < k; ++i) g.ptr[i + 1] = g.ptr[i] + count[i];
    g.variant.resize(g.ptr[k]); g.copies.resize(g.ptr[k]);
    std::vector<int64_t> at(g.ptr.begin(), g.ptr.end() - 1);
    for (int64_t j = 0; j < m; ++j)
        for (int64_t e = CP[var[j]]; e < CP[var[j] + 1]; ++e) {
            const int64_t w = at[slot[CI[e]]]++;
            g.variant[w] = static_cast<int32_t>(j); g.copies[w] = CV[e];
        }
    for (int32_t person : g.people) slot[person] = -1;

    std::map<std::vector<int32_t>, int32_t> known;
    std::vector<const std::vector<int32_t>*> sets;
    g.group.assign(k, -1);
    for (int64_t i = 0; i < k; ++i) {
        if (g.ptr[i + 1] - g.ptr[i] < 2) continue;
        auto found = known.emplace(std::vector<int32_t>(g.variant.begin() + g.ptr[i], g.variant.begin() + g.ptr[i + 1]),
                                   g.groups);
        if (found.second) { ++g.groups; sets.push_back(&found.first->first); }
        g.group[i] = found.first->second;
    }
    std::vector<std::vector<int32_t>> holders(m);
    std::vector<int32_t> shared(g.groups, 0), touched;
    for (int32_t p = 0; p < g.groups; ++p) {
        touched.clear();
        for (int32_t j : *sets[p]) {
            holders[j].push_back(p);                   // groups up to p, so every pair is met once
            for (int32_t q : holders[j]) if (shared[q]++ == 0) touched.push_back(q);
        }
        for (int32_t q : touched) {
            if (shared[q] >= 2) g.common.push_back({q, p, (shared[q] - 1.0) * (p == q ? 1.0 : 2.0)});
            shared[q] = 0;
        }
    }
}

void gene_pairs(nb_vec1_ro<int64_t> car_ptr, nb_vec1_ro<int32_t> car_idx, nb_vec1_ro<uint8_t> car_val,
                nb_vec1_ro<int64_t> gene_ptr, nb_vec1_ro<int32_t> gene_var, nb_vec1_ro<int64_t> gene_row,
                nb_vec1_ro<int64_t> row_ptr, nb_vec1_ro<int32_t> row_var, nb_mat2c_ro<double> R, nb_mat2c_ro<uint8_t> obs,
                nb_mat2c_ro<double> Z, nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu> Hinv,
                nb_mat2c_ro<double> Q, nb_mat2c_rw<double> products, nb_mat2c_rw<double> coefficient,
                nb_mat2c_rw<double> hat, nb_mat2c_rw<double> hat_shared, nb_mat2c_rw<double> variation, bool cross, int threads) {
    const int64_t n = R.shape(0), T = R.shape(1), D = obs.shape(1), K = Z.shape(1), KQ = Q.shape(1);
    const int64_t G = static_cast<int64_t>(gene_ptr.shape(0)) - 1, rows = static_cast<int64_t>(row_ptr.shape(0)) - 1;
    const int64_t W = cross ? T * (T + 1) / 2 : T;
    if (obs.shape(0) != R.shape(0) || Z.shape(0) != R.shape(0) || Q.shape(0) != R.shape(0) || Hinv.shape(0) != obs.shape(1)
        || Hinv.shape(1) != Z.shape(1) || Hinv.shape(2) != Z.shape(1) || gene_row.shape(0) != gene_ptr.shape(0)
        || gene_row(G) != rows || products.shape(0) != static_cast<size_t>(rows) || products.shape(1) != static_cast<size_t>(W)
        || coefficient.shape(0) != static_cast<size_t>(rows) || coefficient.shape(1) != static_cast<size_t>(D)
        || hat.shape(0) != static_cast<size_t>(rows) || hat.shape(1) != static_cast<size_t>(D)
        || variation.shape(0) != static_cast<size_t>(rows) || variation.shape(1) != static_cast<size_t>(D)
        || hat_shared.shape(0) != static_cast<size_t>(rows) || hat_shared.shape(1) != 1)
        throw std::invalid_argument("gene_pairs: shapes");
    const int64_t variants = static_cast<int64_t>(car_ptr.shape(0)) - 1;
    for (int64_t e = 0; e < gene_ptr(G); ++e)
        if (gene_var(e) < 0 || gene_var(e) >= variants) throw std::invalid_argument("gene_pairs: variant out of range");
    for (int64_t e = 0; e < car_ptr(variants); ++e)
        if (car_idx(e) < 0 || car_idx(e) >= n) throw std::invalid_argument("gene_pairs: person out of range");
    const int64_t *CP = car_ptr.data(), *GP = gene_ptr.data(), *GR = gene_row.data(), *RP = row_ptr.data();
    const int32_t *CI = car_idx.data(), *GV = gene_var.data(), *RV = row_var.data();
    const uint8_t *CV = car_val.data(), *O = obs.data();
    const double *Rp = R.data(), *Zp = Z.data(), *Hp = Hinv.data(), *Qp = Q.data();
    double *Bp = products.data(), *Dp = coefficient.data(), *Np = hat.data(), *Sp = hat_shared.data(), *Vp = variation.data();
    const int64_t L = T + D + KQ;
    bool bad = false;
    // the genes with the most carriers first, so that no thread is left with one at the end
    std::vector<int64_t> order(G), size(G, 0);
    for (int64_t gene = 0; gene < G; ++gene) {
        order[gene] = gene;
        for (int64_t e = GP[gene]; e < GP[gene + 1]; ++e) size[gene] += CP[GV[e] + 1] - CP[GV[e]];
    }
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return size[a] > size[b]; });
    nb::gil_scoped_release release;
#pragma omp parallel num_threads(thread_count(threads)) reduction(|| : bad)
    {
        std::vector<int32_t> slot(n, -1);
        std::vector<uint8_t> inside;
        std::vector<double> A, b, sums(L), F, E, s(K), h(D * K);
        std::vector<int32_t> used, who, place;
        std::vector<uint8_t> filled;                              // groups with people who have minor alleles of the row
        std::vector<int64_t> var_ptr, fill;
        GenePeople g;
        // adds scale * (products of two columns of trait values, squares of the others)
        auto add = [&](const double* x, const double* y, double scale, double* out, double* den, double* shared) {
            if (cross) {
                int64_t c = 0;
                for (int64_t t = 0; t < T; ++t)
                    for (int64_t u = t; u < T; ++u) out[c++] += scale * 0.5 * (x[t] * y[u] + x[u] * y[t]);
            } else {
                for (int64_t t = 0; t < T; ++t) out[t] += scale * x[t] * y[t];
            }
            for (int64_t d = 0; d < D; ++d) den[d] += scale * x[T + d] * y[T + d];
            double q = 0.0;
            for (int64_t c = T + D; c < L; ++c) q += x[c] * y[c];
            *shared += scale * q;
        };
#pragma omp for schedule(dynamic, 1)
        for (int64_t place_in = 0; place_in < G; ++place_in) {
            const int64_t gene = order[place_in];
            const int64_t m = GP[gene + 1] - GP[gene];
            if (GR[gene + 1] == GR[gene]) continue;
            gene_people(CP, CI, CV, GV + GP[gene], m, slot, g);
            const int64_t k = static_cast<int64_t>(g.people.size());
            var_ptr.assign(m + 1, 0);                             // the people of each variant
            for (int32_t j : g.variant) ++var_ptr[j + 1];
            for (int64_t j = 0; j < m; ++j) var_ptr[j + 1] += var_ptr[j];
            fill.assign(var_ptr.begin(), var_ptr.end() - 1); who.resize(g.variant.size());
            for (int64_t i = 0; i < k; ++i)
                for (int64_t e = g.ptr[i]; e < g.ptr[i + 1]; ++e) who[fill[g.variant[e]]++] = static_cast<int32_t>(i);
            for (int64_t row = GR[gene]; row < GR[gene + 1]; ++row) {
                inside.assign(m, 0);
                for (int64_t e = RP[row]; e < RP[row + 1]; ++e) {
                    if (RV[e] < 0 || RV[e] >= m) { bad = true; continue; }
                    inside[RV[e]] = 1;
                }
                b.assign(k, 0.0); used.clear();
                for (int64_t i = 0; i < k; ++i) {
                    for (int64_t e = g.ptr[i]; e < g.ptr[i + 1]; ++e) if (inside[g.variant[e]]) b[i] += g.copies[e];
                    if (b[i] > 0) used.push_back(static_cast<int32_t>(i));
                }
                double *out = Bp + row * W, *den = Dp + row * D, *shared = Sp + row;
                std::fill(out, out + W, 0.0); std::fill(den, den + D, 0.0);
                // the covariates' part of the burden: h_d = (Z'Z)^-1 Z'b over the people of design d
                for (int64_t d = 0; d < D; ++d) {
                    std::fill(s.begin(), s.end(), 0.0);
                    double bb = 0.0;
                    for (int32_t i : used) {
                        const int64_t person = g.people[i];
                        if (!O[person * D + d]) continue;
                        for (int64_t c = 0; c < K; ++c) s[c] += b[i] * Zp[person * K + c];
                        bb += b[i] * b[i];
                    }
                    double q = 0.0;
                    for (int64_t c = 0; c < K; ++c) {
                        double v = 0.0;
                        for (int64_t e = 0; e < K; ++e) v += Hp[(d * K + c) * K + e] * s[e];
                        h[d * K + c] = v; q += v * s[c];
                    }
                    Np[row * D + d] = q; Vp[row * D + d] = bb - q;
                }
                A.resize(used.size() * L);
                std::fill(sums.begin(), sums.end(), 0.0);
                place.resize(k);
                F.assign(static_cast<size_t>(g.groups) * L, 0.0); filled.assign(g.groups, 0);
                for (size_t u = 0; u < used.size(); ++u) {
                    const int32_t i = used[u];
                    const int64_t person = g.people[i];
                    double* a = A.data() + u * L;
                    place[i] = static_cast<int32_t>(u);
                    for (int64_t t = 0; t < T; ++t) a[t] = b[i] * Rp[person * T + t];
                    for (int64_t d = 0; d < D; ++d) {
                        double v = 0.0;
                        if (O[person * D + d]) {
                            v = b[i];
                            for (int64_t c = 0; c < K; ++c) v -= Zp[person * K + c] * h[d * K + c];
                            v *= b[i];
                        }
                        a[T + d] = v;
                    }
                    for (int64_t c = 0; c < KQ; ++c) a[T + D + c] = b[i] * Qp[person * KQ + c];
                    for (int64_t c = 0; c < L; ++c) sums[c] += a[c];
                    if (g.group[i] >= 0) {
                        filled[g.group[i]] = 1;
                        double* f = F.data() + static_cast<int64_t>(g.group[i]) * L;
                        for (int64_t c = 0; c < L; ++c) f[c] += a[c];
                    }
                }
                double none = 0.0;
                add(sums.data(), sums.data(), 1.0, out, den, &none);
                *shared = 0.0;
                for (int64_t j = 0; j < m; ++j) {
                    int64_t have = 0;
                    const double* only = nullptr;
                    for (int64_t e = var_ptr[j]; e < var_ptr[j + 1]; ++e) {
                        const int32_t i = who[e];
                        if (!(b[i] > 0)) continue;
                        const double* a = A.data() + static_cast<int64_t>(place[i]) * L;
                        if (have++ == 0) { only = a; continue; }
                        if (have == 2) std::copy(only, only + L, sums.begin());
                        for (int64_t c = 0; c < L; ++c) sums[c] += a[c];
                    }
                    if (have) { const double* x = have == 1 ? only : sums.data(); add(x, x, -1.0, out, den, shared); }
                }
                // sum_{p, q} weight F_p F_q' = sum_p F_p (sum_q weight F_q)': large genes have far more pairs than groups
                E.assign(F.size(), 0.0);
                for (const auto& c : g.common) {
                    if (!filled[c.p] || !filled[c.q]) continue;
                    double* e = E.data() + static_cast<int64_t>(c.q) * L;
                    const double* f = F.data() + static_cast<int64_t>(c.p) * L;
                    for (int64_t x = 0; x < L; ++x) e[x] += c.weight * f[x];
                }
                for (int32_t q = 0; q < g.groups; ++q)
                    if (filled[q]) add(F.data() + static_cast<int64_t>(q) * L, E.data() + static_cast<int64_t>(q) * L, 1.0, out, den, shared);
                *shared = -*shared;                               // over the pairs that do share a variant, i = i' included
            }
        }
    }
    if (bad) throw std::invalid_argument("gene_pairs: a row names a variant outside its gene");
}
