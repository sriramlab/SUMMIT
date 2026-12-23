// Descriptor-owned generalized per-variant GxE LD-score executor.
//
// This file is included inside gxeldcore.cpp's anonymous namespace.  It uses
// DirectContext only as the mature descriptor/decode operator; all pair,
// annotation semantics remain in this generalized owner.  Jackknife blocks
// are deliberately absent: inference reduces the completed per-variant panel
// after both reference-genotype passes have finished.

struct GeneralizedGxEGemmShapeRecord {
    std::string operation;
    bool transpose_left = false;
    int rows = 0;
    int columns = 0;
    int reduction = 0;
    int64_t calls = 0;
    double wall_seconds = 0.0;
    double process_cpu_seconds = 0.0;
};

// std::vector<double>::resize value-initializes newly allocated storage. The
// dense decoder and singleton compaction loops overwrite every element, so
// that initialization is pure memory traffic and defeats parallel first-touch
// on large NUMA hosts. Keep ownership and logical-size checks without it.
struct GeneralizedUninitializedDoubleBuffer {
    void reserve(size_t requested) {
        if (requested <= capacity_) return;
        storage_.reset(new double[requested]);
        capacity_ = requested;
    }

    void resize(size_t requested) {
        reserve(requested);
        size_ = requested;
    }

    double* data() noexcept { return storage_.get(); }
    const double* data() const noexcept { return storage_.get(); }
    size_t size() const noexcept { return size_; }
    double& operator[](size_t index) noexcept { return storage_[index]; }
    const double& operator[](size_t index) const noexcept {
        return storage_[index];
    }

    void clear() noexcept {
        storage_.reset();
        capacity_ = 0;
        size_ = 0;
    }

private:
    std::unique_ptr<double[]> storage_;
    size_t capacity_ = 0;
    size_t size_ = 0;
};

// ------------------------------------------------------------------------
// Optional single-precision target product (target_precision = "fp32").
//
// The decoded block is centred and scaled in FP64 exactly as for the FP64
// product, then cast once to FP32; the right-hand side phi_a phi_c . V_k is
// formed in FP64 and cast. SGEMM runs over chunks of at most `person_chunk`
// people and the chunk products are accumulated in FP64, so the FP32
// rounding error of an entry is that of one chunk-length dot product. The
// correction GEMM, the reducer and everything downstream stay FP64.
//
// Integrity. The FP64 checksum compares u^T(A^T B) with (A u)^T B and is
// tight because both sides carry FP64 rounding only. Here the observed side
// carries FP32 rounding, so the comparison uses a tolerance scaled to it:
// for every column j and check t,
//   |expected - observed| <= lambda * u32 * sqrt(L) * S_j + (FP64 term),
//   S_j^2 = 2.25 * sum_i (sum_r a_ri^2) b_ij^2 + 2.25 * sum_r C_rj^2,
// where L is the chunk length, u32 = 2^-24 and 2.25 bounds the squared
// checksum weights (|u| <= 1.5). Under the standard model of independent
// rounding errors, the error of a length-L FP32 dot product has standard
// deviation at most about u32 * sqrt(sum of squared partial sums), which is
// below u32 * sqrt(L) * sqrt(sum_i a_i^2 b_i^2 + c^2) both when the partial
// sums random-walk and when they drift towards the result. lambda is a
// safety multiple of that model: the largest observed ratio |e - o| /
// (u32 sqrt(L) S_j) was 0.48 over the ten differential cases (chunks of 512
// to 20,000 people) and 0.25 at n = 60,000 with chunks of 2,048 to 60,000
// (checks/gxe_fp32_20261219), so lambda = 8 leaves a margin of 16 or more;
// the telemetry reports the largest ratio of every run. A column that exceeds it is
// recomputed in FP64 from the same FP32 operands and the recomputed values
// replace it. The column counts as a material repair (a failed reference
// build) only when the vendor value differs from the recomputation by more
// than the rigorous FP32 forward-error bound (gamma_L * sum |a_ri b_ij|), so
// a tolerance that is too tight costs time, never a wrong failure, and a
// corruption larger than a small multiple of the FP32 roundoff is replaced.
double generalized_elapsed_seconds(
    const std::chrono::steady_clock::time_point& begin
) noexcept;

constexpr double kFp32UnitRoundoff = 5.9604644775390625e-08;  // 2^-24
constexpr double kFp32ChecksumLambda = 8.0;
// Variants per fixed partition of the probe-column diagnostic's partial sums.
constexpr int kGeneralizedProbePartitionVariants = 256;

#if defined(GWLDCORE_GEMM_INTEGRITY) && \
    defined(GWLDCORE_USE_FIXED_VENDOR_BLAS) && \
    defined(GWLDCORE_USE_OPENBLAS)
constexpr bool kGeneralizedFp32TargetAvailable = true;
#else
constexpr bool kGeneralizedFp32TargetAvailable = false;
#endif

double generalized_fp32_gamma(int64_t terms) noexcept {
    const double product = static_cast<double>(std::max<int64_t>(1, terms))
        * kFp32UnitRoundoff;
    if (product >= 0.5) return std::numeric_limits<double>::infinity();
    return product / (1.0 - product);
}

double generalized_fp64_gamma(int64_t terms) noexcept {
    const double product = static_cast<double>(std::max<int64_t>(1, terms))
        * std::numeric_limits<double>::epsilon();
    if (product >= 0.5) return std::numeric_limits<double>::infinity();
    return product / (1.0 - product);
}

struct GeneralizedUninitializedFloatBuffer {
    void reserve(size_t requested) {
        if (requested <= capacity_) return;
        storage_.reset(new float[requested]);
        capacity_ = requested;
    }

    void resize(size_t requested) {
        reserve(requested);
        size_ = requested;
    }

    float* data() noexcept { return storage_.get(); }
    const float* data() const noexcept { return storage_.get(); }
    size_t size() const noexcept { return size_; }
    float& operator[](size_t index) noexcept { return storage_[index]; }

    void clear() noexcept {
        storage_.reset();
        capacity_ = 0;
        size_ = 0;
    }

private:
    std::unique_ptr<float[]> storage_;
    size_t capacity_ = 0;
    size_t size_ = 0;
};

MatrixFingerprint fingerprint_col_major_float_matrix(
    int rows, int columns, const float* matrix, int leading_dimension,
    int requested_threads
) {
    uint64_t xor_hash = 0;
    uint64_t sum_hash = 0;
    const int threads = std::max(1, std::min(requested_threads, columns));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(threads) \
        reduction(^:xor_hash) reduction(+:sum_hash)
#endif
    for (int column = 0; column < columns; ++column) {
        const float* values = matrix +
            static_cast<size_t>(column) *
                static_cast<size_t>(leading_dimension);
        for (int row = 0; row < rows; ++row) {
            uint32_t narrow = 0;
            static_assert(sizeof(narrow) == sizeof(values[row]));
            std::memcpy(&narrow, values + row, sizeof(narrow));
            const uint64_t bits = static_cast<uint64_t>(narrow);
            const uint64_t index =
                static_cast<uint64_t>(column) *
                    static_cast<uint64_t>(rows)
                + static_cast<uint64_t>(row);
            const uint64_t keyed = bits ^ (
                (index + 0x6a09e667f3bcc909ULL)
                * 0x9e3779b97f4a7c15ULL
            );
            const uint64_t mixed = keyed * 0xbf58476d1ce4e5b9ULL;
            const unsigned int shift = static_cast<unsigned int>(index & 63U);
            const uint64_t rotated = shift == 0U
                ? mixed
                : (mixed << shift) | (mixed >> (64U - shift));
            xor_hash ^= rotated;
            sum_hash += (keyed ^ rotated) * 0x94d049bb133111ebULL;
        }
    }
    return MatrixFingerprint{xor_hash, sum_hash};
}

// Left-operand state of the FP32 product C = A^T B shared by every product
// of one decoded block: the FP64 checksum weights (m x 8), the projection
// A u computed in FP64 from the FP32 values (k x 8), the row sums of squares
// sum_r a_ri^2 (k) for the roundoff scale, and the FP32 block's fingerprint.
struct GeneralizedFp32PreparedLeft {
    const float* a = nullptr;
    int m = 0;
    int k = 0;
    int lda = 0;
    std::vector<double> coefficients;
    std::vector<double> projected;
    std::vector<double> squared;
    MatrixFingerprint fingerprint;
};

GeneralizedFp32PreparedLeft prepare_generalized_fp32_left(
    int m, int k, const float* a, int lda, int requested_threads
) {
    GeneralizedFp32PreparedLeft prepared;
#if defined(GWLDCORE_GEMM_INTEGRITY)
    prepared.a = a;
    prepared.m = m;
    prepared.k = k;
    prepared.lda = lda;
    prepared.coefficients = gemm_integrity_coefficients(m);
    prepared.projected.assign(checked_mul(
        static_cast<size_t>(k), static_cast<size_t>(kGemmIntegrityChecks),
        "FP32 integrity projection"
    ), 0.0);
    prepared.squared.assign(static_cast<size_t>(k), 0.0);
    constexpr int kSpan = 256;
    const int spans = (k + kSpan - 1) / kSpan;
    const double* coefficients = prepared.coefficients.data();
    double* projected = prepared.projected.data();
    double* squared = prepared.squared.data();
    const int threads = std::max(1, std::min(requested_threads, spans));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (int span = 0; span < spans; ++span) {
        const int first = span * kSpan;
        const int count = std::min(kSpan, k - first);
        double local[kGemmIntegrityChecks][kSpan];
        double local_squared[kSpan];
        for (int check = 0; check < kGemmIntegrityChecks; ++check) {
            for (int index = 0; index < count; ++index) {
                local[check][index] = 0.0;
            }
        }
        for (int index = 0; index < count; ++index) local_squared[index] = 0.0;
        for (int row = 0; row < m; ++row) {
            const float* values = a
                + static_cast<size_t>(row) * static_cast<size_t>(lda)
                + static_cast<size_t>(first);
            for (int index = 0; index < count; ++index) {
                const double value = static_cast<double>(values[index]);
                local_squared[index] += value * value;
            }
            for (int check = 0; check < kGemmIntegrityChecks; ++check) {
                const double weight = coefficients[
                    static_cast<size_t>(check) * static_cast<size_t>(m)
                    + static_cast<size_t>(row)
                ];
                for (int index = 0; index < count; ++index) {
                    local[check][index] +=
                        weight * static_cast<double>(values[index]);
                }
            }
        }
        for (int check = 0; check < kGemmIntegrityChecks; ++check) {
            for (int index = 0; index < count; ++index) {
                projected[
                    static_cast<size_t>(check) * static_cast<size_t>(k)
                    + static_cast<size_t>(first + index)
                ] = local[check][index];
            }
        }
        for (int index = 0; index < count; ++index) {
            squared[static_cast<size_t>(first + index)] =
                local_squared[index];
        }
    }
    prepared.fingerprint = fingerprint_col_major_float_matrix(
        k, m, a, lda, requested_threads
    );
#else
    (void)m; (void)k; (void)a; (void)lda; (void)requested_threads;
    throw std::runtime_error(
        "The FP32 target product requires GEMM integrity checks"
    );
#endif
    return prepared;
}

bool generalized_fp32_left_unchanged(
    const GeneralizedFp32PreparedLeft& prepared, int requested_threads
) {
    return prepared.a != nullptr && fingerprint_col_major_float_matrix(
        prepared.k, prepared.m, prepared.a, prepared.lda, requested_threads
    ) == prepared.fingerprint;
}

struct GeneralizedFp32ProductStatistics {
    int64_t calls = 0;
    int64_t chunks = 0;
    int64_t checked_columns = 0;
    int64_t flagged_columns = 0;
    int64_t material_columns = 0;
    // Largest |expected - observed| / (u32 sqrt(L) S_j) over all checks.
    double maximum_checksum_ratio = 0.0;
    // Largest |vendor - FP64 recomputation| / (gamma_L sum |a b|) over the
    // entries of recomputed columns (material when above one).
    double maximum_recomputed_ratio = 0.0;
    double vendor_wall_seconds = 0.0;
    double accumulate_wall_seconds = 0.0;
    double checksum_wall_seconds = 0.0;
    double recompute_wall_seconds = 0.0;
};

#if defined(GWLDCORE_GEMM_INTEGRITY) && \
    defined(GWLDCORE_USE_FIXED_VENDOR_BLAS) && \
    defined(GWLDCORE_USE_OPENBLAS)
void generalized_sgemm_tn_fixed_vendor(
    int m, int n, int k,
    const float* a, int lda,
    const float* b, int ldb,
    float* c, int ldc,
    int requested_threads
) {
    const OpenMPEntryState omp = capture_openmp_entry_state();
    require_vendor_entry_outside_openmp(omp);
    const std::lock_guard<std::mutex> lock(fixed_vendor_gemm_call_mutex());
    (void)configure_fixed_vendor_threads_unlocked(requested_threads);
    sgemm_tn_raw(m, n, k, a, lda, b, ldb, c, ldc);
}
#endif

// Qualification only: one entry of the first chunk's SGEMM output is changed
// before accumulation, so the checksum below must flag, recompute and count
// the column as a material repair.
struct GeneralizedFp32VendorFault {
    int row = -1;
    int column = -1;
    double delta = 0.0;
    bool injected = false;
};

// C (FP64, m x n, ldc) = A^T B for FP32 A (k x m, lda) and B (k x n, ldb):
// SGEMM over person chunks of at most `person_chunk` rows, FP64 accumulation
// across chunks, then the FP32-scaled checksum described above. Returns the
// number of materially repaired columns.
int64_t generalized_fp32_target_product(
    int m, int n, int k,
    const float* a, int lda,
    const float* b, int ldb,
    double* c, int ldc,
    int person_chunk,
    int requested_threads,
    const GeneralizedFp32PreparedLeft& prepared,
    bool b_is_read_only,
    GeneralizedUninitializedFloatBuffer& chunk_output,
    GeneralizedUninitializedFloatBuffer& b_snapshot,
    GeneralizedFp32ProductStatistics& statistics,
    GemmIntegrityResolution* resolution,
    GeneralizedFp32VendorFault* vendor_fault = nullptr
) {
#if defined(GWLDCORE_GEMM_INTEGRITY) && \
    defined(GWLDCORE_USE_FIXED_VENDOR_BLAS) && \
    defined(GWLDCORE_USE_OPENBLAS)
    if (prepared.a != a || prepared.m != m || prepared.k != k ||
        prepared.lda != lda) {
        throw std::logic_error(
            "Prepared FP32 left operand does not match the product"
        );
    }
    if (m <= 0 || n <= 0 || k <= 0 || person_chunk <= 0) {
        throw std::invalid_argument("Invalid FP32 target product dimensions");
    }
    const int threads = std::max(1, requested_threads);
    const float* stable_b = b;
    int stable_ldb = ldb;
    auto checksum_wall = std::chrono::steady_clock::now();
    if (!b_is_read_only) {
        b_snapshot.resize(checked_mul(
            static_cast<size_t>(k), static_cast<size_t>(n),
            "FP32 protected RHS snapshot"
        ));
        float* snapshot = b_snapshot.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
        for (int column = 0; column < n; ++column) {
            std::memcpy(
                snapshot + static_cast<size_t>(column) * static_cast<size_t>(k),
                b + static_cast<size_t>(column) * static_cast<size_t>(ldb),
                static_cast<size_t>(k) * sizeof(float)
            );
        }
        stable_b = snapshot;
        stable_ldb = k;
    }
    const size_t check_elements = checked_mul(
        static_cast<size_t>(kGemmIntegrityChecks), static_cast<size_t>(n),
        "FP32 integrity checks"
    );
    std::vector<double> expected(check_elements);
    std::vector<double> observed(check_elements);
    std::vector<double> operand_scale(static_cast<size_t>(n));
    std::vector<double> result_scale(static_cast<size_t>(n));
    const double* projected = prepared.projected.data();
    const double* squared = prepared.squared.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (int column = 0; column < n; ++column) {
        const float* values = stable_b
            + static_cast<size_t>(column) * static_cast<size_t>(stable_ldb);
        double sums[kGemmIntegrityChecks] = {};
        double scale = 0.0;
        for (int inner = 0; inner < k; ++inner) {
            const double value = static_cast<double>(values[inner]);
            scale += squared[inner] * value * value;
            for (int check = 0; check < kGemmIntegrityChecks; ++check) {
                sums[check] += projected[
                    static_cast<size_t>(check) * static_cast<size_t>(k)
                    + static_cast<size_t>(inner)
                ] * value;
            }
        }
        for (int check = 0; check < kGemmIntegrityChecks; ++check) {
            expected[
                static_cast<size_t>(column) * kGemmIntegrityChecks
                + static_cast<size_t>(check)
            ] = sums[check];
        }
        operand_scale[static_cast<size_t>(column)] = scale;
    }
    statistics.checksum_wall_seconds +=
        generalized_elapsed_seconds(checksum_wall);

    const int chunk = std::min(person_chunk, k);
    chunk_output.resize(checked_mul(
        static_cast<size_t>(m), static_cast<size_t>(n), "FP32 chunk output"
    ));
    float* partial = chunk_output.data();
    for (int first = 0; first < k; first += chunk) {
        const int count = std::min(chunk, k - first);
        const auto vendor_wall = std::chrono::steady_clock::now();
        generalized_sgemm_tn_fixed_vendor(
            m, n, count, a + first, lda, stable_b + first, stable_ldb,
            partial, m, threads
        );
        statistics.vendor_wall_seconds +=
            generalized_elapsed_seconds(vendor_wall);
        if (vendor_fault != nullptr && !vendor_fault->injected) {
            if (vendor_fault->row >= m || vendor_fault->column >= n) {
                throw std::runtime_error(
                    "Generalized pass-2 qualification fault coordinate is out of range"
                );
            }
            partial[
                static_cast<size_t>(vendor_fault->column)
                    * static_cast<size_t>(m)
                + static_cast<size_t>(vendor_fault->row)
            ] += static_cast<float>(vendor_fault->delta);
            vendor_fault->injected = true;
        }
        const auto accumulate_wall = std::chrono::steady_clock::now();
        const bool assign = first == 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
        for (int column = 0; column < n; ++column) {
            double* destination = c
                + static_cast<size_t>(column) * static_cast<size_t>(ldc);
            const float* source = partial
                + static_cast<size_t>(column) * static_cast<size_t>(m);
            if (assign) {
                for (int row = 0; row < m; ++row) {
                    destination[row] = static_cast<double>(source[row]);
                }
            } else {
                for (int row = 0; row < m; ++row) {
                    destination[row] += static_cast<double>(source[row]);
                }
            }
        }
        statistics.accumulate_wall_seconds +=
            generalized_elapsed_seconds(accumulate_wall);
        ++statistics.chunks;
    }
    ++statistics.calls;

    checksum_wall = std::chrono::steady_clock::now();
    const double* coefficients = prepared.coefficients.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (int column = 0; column < n; ++column) {
        const double* values = c
            + static_cast<size_t>(column) * static_cast<size_t>(ldc);
        double sums[kGemmIntegrityChecks] = {};
        double scale = 0.0;
        for (int row = 0; row < m; ++row) {
            const double value = values[row];
            scale += value * value;
            for (int check = 0; check < kGemmIntegrityChecks; ++check) {
                sums[check] += coefficients[
                    static_cast<size_t>(check) * static_cast<size_t>(m)
                    + static_cast<size_t>(row)
                ] * value;
            }
        }
        for (int check = 0; check < kGemmIntegrityChecks; ++check) {
            observed[
                static_cast<size_t>(column) * kGemmIntegrityChecks
                + static_cast<size_t>(check)
            ] = sums[check];
        }
        result_scale[static_cast<size_t>(column)] = scale;
    }
    const double roundoff_unit =
        kFp32UnitRoundoff * std::sqrt(static_cast<double>(chunk));
    const double fp64_relative = 32.0 * (
        2.0 * generalized_fp64_gamma(m) + generalized_fp64_gamma(k)
        + std::numeric_limits<double>::epsilon()
    );
    std::vector<unsigned char> flagged(static_cast<size_t>(n), 0U);
    bool any_flagged = false;
    double maximum_ratio = statistics.maximum_checksum_ratio;
    for (int column = 0; column < n; ++column) {
        const double scale = std::sqrt(
            2.25 * operand_scale[static_cast<size_t>(column)]
            + 2.25 * result_scale[static_cast<size_t>(column)]
        );
        const double model = roundoff_unit * scale;
        bool disagrees = !std::isfinite(scale);
        for (int check = 0; check < kGemmIntegrityChecks; ++check) {
            const size_t index =
                static_cast<size_t>(column) * kGemmIntegrityChecks
                + static_cast<size_t>(check);
            const double e = expected[index];
            const double o = observed[index];
            if (!std::isfinite(e) || !std::isfinite(o)) {
                disagrees = true;
                continue;
            }
            const double difference = std::abs(e - o);
            const double fp64_term = fp64_relative * std::max(
                1.0, std::max(std::abs(e), std::abs(o))
            );
            if (model > 0.0) {
                maximum_ratio = std::max(maximum_ratio, difference / model);
            }
            if (difference > kFp32ChecksumLambda * model + fp64_term) {
                disagrees = true;
            }
        }
        flagged[static_cast<size_t>(column)] = disagrees ? 1U : 0U;
        any_flagged = any_flagged || disagrees;
    }
    statistics.maximum_checksum_ratio = maximum_ratio;
    statistics.checked_columns += n;
    statistics.checksum_wall_seconds +=
        generalized_elapsed_seconds(checksum_wall);
    GemmIntegrityResolution observed_resolution;
    if (any_flagged) {
        const auto recompute_wall = std::chrono::steady_clock::now();
        // Rigorous FP32 forward-error bound of one chunk plus the FP64
        // accumulation across chunks and the FP64 recomputation itself.
        const int64_t chunks = (static_cast<int64_t>(k) + chunk - 1) / chunk;
        const double material_relative = 2.0 * (
            generalized_fp32_gamma(chunk)
            + generalized_fp64_gamma(chunks)
            + 2.0 * generalized_fp64_gamma(k)
        );
        double maximum_recomputed = statistics.maximum_recomputed_ratio;
        for (int column = 0; column < n; ++column) {
            if (flagged[static_cast<size_t>(column)] == 0U) continue;
            ++observed_resolution.checksum_recomputed_columns;
            const float* right = stable_b
                + static_cast<size_t>(column)
                    * static_cast<size_t>(stable_ldb);
            double* destination = c
                + static_cast<size_t>(column) * static_cast<size_t>(ldc);
            int material = 0;
            double column_maximum = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) \
    reduction(|:material) reduction(max:column_maximum)
#endif
            for (int row = 0; row < m; ++row) {
                const float* left = a
                    + static_cast<size_t>(row) * static_cast<size_t>(lda);
                double sum = 0.0;
                double absolute = 0.0;
                for (int inner = 0; inner < k; ++inner) {
                    // An FP32 x FP32 product is exact in FP64.
                    const double product = static_cast<double>(left[inner])
                        * static_cast<double>(right[inner]);
                    sum += product;
                    absolute += std::abs(product);
                }
                const double vendor = destination[row];
                const double bound = material_relative * absolute
                    + std::numeric_limits<double>::min();
                if (!std::isfinite(vendor) || !std::isfinite(sum)) {
                    material = 1;
                } else {
                    const double ratio = std::abs(vendor - sum) / bound;
                    column_maximum = std::max(column_maximum, ratio);
                    if (ratio > 1.0) material = 1;
                }
                destination[row] = sum;
            }
            maximum_recomputed = std::max(maximum_recomputed, column_maximum);
            observed_resolution.materially_repaired_columns += material;
        }
        statistics.maximum_recomputed_ratio = maximum_recomputed;
        statistics.flagged_columns +=
            observed_resolution.checksum_recomputed_columns;
        statistics.material_columns +=
            observed_resolution.materially_repaired_columns;
        statistics.recompute_wall_seconds +=
            generalized_elapsed_seconds(recompute_wall);
    }
    if (resolution != nullptr) *resolution = observed_resolution;
    return observed_resolution.materially_repaired_columns;
#else
    (void)m; (void)n; (void)k; (void)a; (void)lda; (void)b; (void)ldb;
    (void)c; (void)ldc; (void)person_chunk; (void)requested_threads;
    (void)prepared; (void)b_is_read_only; (void)chunk_output;
    (void)b_snapshot; (void)statistics; (void)resolution; (void)vendor_fault;
    throw std::runtime_error(
        "The FP32 target product requires the OpenBLAS build with GEMM "
        "integrity checks"
    );
#endif
}

double generalized_elapsed_seconds(
    const std::chrono::steady_clock::time_point& begin
) noexcept {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now() - begin
    ).count();
}

uint64_t generalized_process_peak_rss_bytes() noexcept {
#if defined(__linux__)
    try {
        std::ifstream status("/proc/self/status");
        std::string line;
        while (std::getline(status, line)) {
            if (line.compare(0, 6, "VmHWM:") != 0) continue;
            std::istringstream values(line.substr(6));
            uint64_t kibibytes = 0;
            std::string unit;
            if (!(values >> kibibytes >> unit) || unit != "kB" ||
                kibibytes > std::numeric_limits<uint64_t>::max() / 1024U) {
                return 0;
            }
            return kibibytes * 1024U;
        }
    } catch (...) {
    }
#elif defined(__APPLE__)
    struct rusage usage{};
    if (::getrusage(RUSAGE_SELF, &usage) == 0 && usage.ru_maxrss > 0) {
        // Darwin reports bytes, whereas Linux reports KiB.
        return static_cast<uint64_t>(usage.ru_maxrss);
    }
#endif
    return 0;
}

class GeneralizedGxELDScoreDirectContext {
public:
    GeneralizedGxELDScoreDirectContext(
        int bed_descriptor,
        int bim_descriptor,
        int fam_descriptor,
        nb::object row_sel,
        int ddof,
        nb_mat2f_ro<double> basis,
        nb_mat2f_ro<double> fixed_effect_basis,
        nb_mat2c_ro<double> annotations,
        nb_vec1_ro<double> annotation_masses,
        nb_mat2c_ro<int64_t> pair_table,
        nb_mat2c_ro<int64_t> component_table,
        nb_vec1_ro<int64_t> product_offsets,
        nb_mat2c_ro<int64_t> product_terms,
        uint64_t root_seed,
        uint64_t namespace_key,
        int64_t probe_offset,
        int probe_count,
        int variant_block_width,
        int source_probe_tile_width,
        int source_annotation_batch_width,
        int probe_tile_width,
        int target_annotation_batch_width,
        int same_person_sample_tile_width,
        uint64_t max_workspace_bytes,
        int decode_threads,
        int requested_threads,
        bool retain_base_sources,
        bool publish_component_kernel_diagonal,
        bool retain_contextual_sources,
        bool dense_blas_hybrid,
        bool precompute_rhs,
        const std::string& qualification_fault_phase,
        int qualification_fault_row,
        int qualification_fault_column,
        double qualification_fault_delta,
        int variant_start,
        int variant_stop,
        const std::string& target_precision,
        int target_person_chunk,
        bool probe_column_diagnostic,
        nb::object genotypes
    )
        : reader_(std::make_unique<DirectContext>(
              bed_descriptor, bim_descriptor, fam_descriptor,
              std::move(row_sel), ddof, decode_threads,
              max_workspace_bytes, requested_threads,
              DescriptorOnlyDirectContextTag{}, 3, true, std::move(genotypes)
          )),
          rows_(reader_->n_),
          variants_(reader_->m_total_),
          variant_start_(variant_start),
          q_(checked_blas_dim(basis.shape(1),
                              "generalized basis columns")),
          fixed_rank_(checked_blas_dim(
              fixed_effect_basis.shape(1),
              "generalized fixed-effect columns"
          )),
          annotations_count_(checked_blas_dim(
              annotations.shape(1), "generalized annotation columns"
          )),
          probes_(probe_count),
          root_seed_(root_seed),
          namespace_key_(namespace_key),
          probe_offset_(probe_offset),
          variant_block_width_(variant_block_width),
          source_probe_tile_width_(source_probe_tile_width),
          source_annotation_batch_width_(source_annotation_batch_width),
          probe_tile_width_(probe_tile_width),
          target_annotation_batch_width_(target_annotation_batch_width),
          same_person_sample_tile_width_(same_person_sample_tile_width),
          max_workspace_bytes_(max_workspace_bytes),
          threads_(requested_threads),
          decode_threads_(decode_threads),
          retain_base_sources_(retain_base_sources),
          publish_component_kernel_diagonal_(
              publish_component_kernel_diagonal
          ),
          retain_contextual_sources_(retain_contextual_sources),
          dense_blas_hybrid_(dense_blas_hybrid),
          precompute_rhs_(precompute_rhs),
          qualification_fault_phase_(qualification_fault_phase),
          qualification_fault_row_(qualification_fault_row),
          qualification_fault_column_(qualification_fault_column),
          qualification_fault_delta_(qualification_fault_delta),
          probe_column_diagnostic_(probe_column_diagnostic) {
        validate_protected_gemm_threads(threads_);
        if (reader_->genotypes_.is_valid() && !dense_blas_hybrid_) {
            throw std::invalid_argument(
                "The packed backend reads a mapped BED only"
            );
        }
        if (variant_start < 0 || variant_start >= reader_->m_total_ ||
            variant_stop < -1 || variant_stop > reader_->m_total_ ||
            (variant_stop >= 0 && variant_stop <= variant_start)) {
            throw std::invalid_argument("Invalid generalized variant interval");
        }
        variants_ = (variant_stop < 0 ? reader_->m_total_ : variant_stop) - variant_start;
        if (rows_ != checked_blas_dim(
                basis.shape(0), "generalized basis rows") ||
            rows_ != checked_blas_dim(
                fixed_effect_basis.shape(0),
                "generalized fixed-effect rows") ||
            variants_ != checked_blas_dim(
                annotations.shape(0), "generalized annotation rows") ||
            q_ <= 0 || q_ >= rows_ || fixed_rank_ < 0 ||
            fixed_rank_ >= rows_ || annotations_count_ <= 0 || probes_ < 2 ||
            probe_offset_ < 0 || variant_block_width_ <= 0 ||
            source_probe_tile_width_ <= 0 ||
            source_probe_tile_width_ > probes_ ||
            source_annotation_batch_width_ <= 0 ||
            source_annotation_batch_width_ > annotations_count_ ||
            probe_tile_width_ <= 0 || probe_tile_width_ > probes_ ||
            target_annotation_batch_width_ <= 0 ||
            target_annotation_batch_width_ > annotations_count_ ||
            same_person_sample_tile_width_ <= 0 ||
            max_workspace_bytes_ == 0) {
            throw std::runtime_error(
                "Generalized descriptor-native dimensions are inconsistent"
            );
        }
        const bool fault_enabled = qualification_fault_phase_ != "none";
        if ((qualification_fault_phase_ != "none" &&
             qualification_fault_phase_ != "pass1_nn" &&
             qualification_fault_phase_ != "pass2_tn" &&
             qualification_fault_phase_ != "pass2_tn_left" &&
             qualification_fault_phase_ != "pass2_tn_fp32_vendor" &&
             qualification_fault_phase_ != "pass2_correction_nn") ||
            (fault_enabled && (!dense_blas_hybrid_ ||
                qualification_fault_row_ < 0 ||
                qualification_fault_column_ < 0 ||
                !std::isfinite(qualification_fault_delta_) ||
                qualification_fault_delta_ == 0.0)) ||
            (!fault_enabled && (qualification_fault_row_ != -1 ||
                qualification_fault_column_ != -1 ||
                qualification_fault_delta_ != 0.0))) {
            throw std::runtime_error(
                "Generalized qualification fault injection is invalid"
            );
        }
        if (target_precision != "fp64" && target_precision != "fp32") {
            throw std::invalid_argument(
                "Generalized target_precision must be 'fp64' or 'fp32'"
            );
        }
        target_fp32_ = target_precision == "fp32";
        if (target_fp32_) {
            if (!kGeneralizedFp32TargetAvailable) {
                throw std::runtime_error(
                    "The FP32 target product requires the OpenBLAS build "
                    "with GEMM integrity checks; plan with "
                    "target_precision='fp64' for this build"
                );
            }
            if (!dense_blas_hybrid_) {
                throw std::invalid_argument(
                    "The FP32 target product requires the dense backend"
                );
            }
            if (target_person_chunk <= 0) {
                throw std::invalid_argument(
                    "The FP32 target product needs a positive person chunk"
                );
            }
            target_person_chunk_ = std::min(target_person_chunk, rows_);
        } else if (target_person_chunk != 0) {
            throw std::invalid_argument(
                "target_person_chunk applies to the FP32 target product only"
            );
        }
        if (qualification_fault_phase_ == "pass2_tn_fp32_vendor" &&
            !target_fp32_) {
            throw std::invalid_argument(
                "The pass2_tn_fp32_vendor qualification fault needs the FP32 "
                "target product"
            );
        }
        basis_.assign(
            basis.data(),
            basis.data() + checked_mul(
                static_cast<size_t>(rows_), static_cast<size_t>(q_),
                "generalized basis"
            )
        );
        fixed_.assign(
            fixed_effect_basis.data(),
            fixed_effect_basis.data() + checked_mul(
                static_cast<size_t>(rows_),
                static_cast<size_t>(fixed_rank_),
                "generalized fixed effects"
            )
        );
        annotation_values_.assign(
            annotations.data(),
            annotations.data() + checked_mul(
                static_cast<size_t>(variants_),
                static_cast<size_t>(annotations_count_),
                "generalized annotations"
            )
        );
        annotation_masses_.assign(
            annotation_masses.data(),
            annotation_masses.data() + annotation_masses.shape(0)
        );
        pair_table_.assign(
            pair_table.data(), pair_table.data() + checked_mul(
                pair_table.shape(0), pair_table.shape(1),
                "generalized pair table"
            )
        );
        component_table_.assign(
            component_table.data(), component_table.data() + checked_mul(
                component_table.shape(0), component_table.shape(1),
                "generalized component table"
            )
        );
        product_offsets_.assign(
            product_offsets.data(),
            product_offsets.data() + product_offsets.shape(0)
        );
        product_terms_.assign(
            product_terms.data(), product_terms.data() + checked_mul(
                product_terms.shape(0), product_terms.shape(1),
                "generalized product terms"
            )
        );
        validate_inputs(
            pair_table, component_table, product_offsets, product_terms
        );
        initialize_symmetric_target_layout();
        singleton_annotation_rows_ = true;
        singleton_annotation_index_.resize(static_cast<size_t>(variants_));
        singleton_annotation_weight_.resize(static_cast<size_t>(variants_));
        for (int variant = 0; variant < variants_; ++variant) {
            int observed_annotation = -1;
            double observed_weight = 0.0;
            for (int annotation = 0; annotation < annotations_count_;
                 ++annotation) {
                const double value = annotation_values_[
                    static_cast<size_t>(variant)
                        * static_cast<size_t>(annotations_count_)
                    + static_cast<size_t>(annotation)
                ];
                if (value == 0.0) continue;
                if (observed_annotation >= 0) {
                    singleton_annotation_rows_ = false;
                    break;
                }
                observed_annotation = annotation;
                observed_weight = value;
            }
            if (observed_annotation < 0 || !singleton_annotation_rows_) {
                singleton_annotation_rows_ = false;
                break;
            }
            singleton_annotation_index_[static_cast<size_t>(variant)] =
                observed_annotation;
            singleton_annotation_weight_[static_cast<size_t>(variant)] =
                observed_weight;
        }
        if (!singleton_annotation_rows_) {
            singleton_annotation_index_.clear();
            singleton_annotation_weight_.clear();
        }
        reader_->check_files_unchanged();
    }

    GeneralizedGxELDScoreDirectContext(
        const GeneralizedGxELDScoreDirectContext&) = delete;
    GeneralizedGxELDScoreDirectContext& operator=(
        const GeneralizedGxELDScoreDirectContext&) = delete;

    nb::dict progress() const {
        int64_t generation_before = 0;
        int64_t generation_after = 0;
        int phase = 0;
        int subphase = 0;
        int64_t completed_blocks = 0;
        int64_t total_blocks = 0;
        int64_t current_block = -1;
        int64_t variant_start = -1;
        int64_t variant_stop = -1;
        int64_t completed_units = 0;
        int64_t total_units = 0;
        int64_t started_nanoseconds = 0;
        int64_t heartbeat_nanoseconds = 0;
        do {
            generation_before = progress_generation_.load(
                std::memory_order_acquire
            );
            if ((generation_before & 1LL) != 0) {
                std::this_thread::yield();
                continue;
            }
            phase = progress_phase_.load(std::memory_order_relaxed);
            subphase = progress_subphase_.load(std::memory_order_relaxed);
            completed_blocks = progress_completed_blocks_.load(
                std::memory_order_relaxed
            );
            total_blocks = progress_total_blocks_.load(
                std::memory_order_relaxed
            );
            current_block = progress_current_block_.load(
                std::memory_order_relaxed
            );
            variant_start = progress_variant_start_.load(
                std::memory_order_relaxed
            );
            variant_stop = progress_variant_stop_.load(
                std::memory_order_relaxed
            );
            completed_units = progress_completed_units_.load(
                std::memory_order_relaxed
            );
            total_units = progress_total_units_.load(
                std::memory_order_relaxed
            );
            started_nanoseconds = progress_started_nanoseconds_.load(
                std::memory_order_relaxed
            );
            heartbeat_nanoseconds = progress_heartbeat_nanoseconds_.load(
                std::memory_order_relaxed
            );
            generation_after = progress_generation_.load(
                std::memory_order_acquire
            );
        } while (generation_before != generation_after ||
                 (generation_after & 1LL) != 0);

        const int64_t now = steady_nanoseconds_now();
        nb::dict result;
        result["schema"] =
            "summit.generalized_gxe.native_progress.v1";
        result["phase"] = progress_phase_name(
            static_cast<ProgressPhase>(phase)
        );
        result["subphase"] = progress_subphase_name(
            static_cast<ProgressSubphase>(subphase)
        );
        result["active"] = progress_active_.load(
            std::memory_order_acquire
        );
        result["cancel_requested"] = cancel_requested_.load(
            std::memory_order_acquire
        );
        result["completed_blocks"] = completed_blocks;
        result["total_blocks"] = total_blocks;
        result["current_block"] = current_block;
        result["variant_start"] = variant_start;
        result["variant_stop"] = variant_stop;
        result["completed_units"] = completed_units;
        result["total_units"] = total_units;
        result["elapsed_seconds"] = started_nanoseconds > 0
            ? static_cast<double>(std::max<int64_t>(
                  0, now - started_nanoseconds
              )) / 1.0e9
            : 0.0;
        result["heartbeat_age_seconds"] = heartbeat_nanoseconds > 0
            ? static_cast<double>(std::max<int64_t>(
                  0, now - heartbeat_nanoseconds
              )) / 1.0e9
            : 0.0;
        result["peak_rss_bytes"] = generalized_process_peak_rss_bytes();
        return result;
    }

    void request_cancel() noexcept {
        if (progress_active_.load(std::memory_order_acquire)) {
            cancel_requested_.store(true, std::memory_order_release);
        }
    }

    nb::dict info() const {
        std::lock_guard<std::mutex> guard(mutex_);
        nb::dict result;
        result["schema"] =
            "summit.generalized_gxe.descriptor_native_context.v1";
        result["state"] = state_name(state_);
        result["n_selected"] = rows_;
        result["m_variants"] = variants_;
        result["q_basis"] = q_;
        result["fixed_rank"] = fixed_rank_;
        result["annotations"] = annotations_count_;
        result["pairs"] = pairs_;
        result["components"] = components_;
        result["probes"] = probes_;
        result["variant_block_width"] = variant_block_width_;
        result["source_probe_tile_width"] = source_probe_tile_width_;
        result["source_annotation_batch_width"] =
            source_annotation_batch_width_;
        result["target_probe_tile_width"] = probe_tile_width_;
        result["target_annotation_batch_width"] =
            target_annotation_batch_width_;
        result["probe_tile_width"] = probe_tile_width_;
        result["target_layout"] = "symmetric";
        result["target_family_count"] = families_;
        result["probe_design"] = "dense";
        result["target_precision"] = target_fp32_ ? "fp32" : "fp64";
        result["target_person_chunk"] = target_person_chunk_;
        result["probe_column_diagnostic"] = probe_column_diagnostic_;
        result["same_person_control_variate"] = control_variate_;
        result["directional_panel_published"] = publish_directional_panel_;
        result["variant_group_count"] = variant_group_count_;
        result["variant_layer_strata"] = variant_layer_strata_;
        result["variant_partition_count"] = variant_partition_count_;
        result["planned_complete_passes"] = 2;
        result["observed_complete_passes"] = observed_passes_;
        result["observed_variant_visits"] = observed_variant_visits_;
        result["observed_block_reads"] = observed_block_reads_;
        result["source_nn_calls"] = source_nn_calls_;
        result["target_tn_calls"] = target_tn_calls_;
        result["repaired_columns"] = repaired_columns_;
        result["retry_count"] = retry_count_;
        result["fallback_count"] = fallback_count_;
        result["integrity_audit_count"] = integrity_audit_count_;
        result["protected_integrity_audit_count"] =
            protected_integrity_audit_count_;
        result["independent_integrity_audit_count"] =
            independent_integrity_audit_count_;
        result["integrity_failures"] = integrity_failures_;
        result["qualification_fault_injected"] =
            qualification_fault_injected_;
        result["prepared_left_operands"] = prepared_left_operands_;
        result["left_operand_verifications"] = left_operand_verifications_;
        result["packed_backend_used"] = !dense_blas_hybrid_;
        result["rhs_precomputed"] = precompute_rhs_;
        result["component_kernel_diagonal_published"] =
            publish_component_kernel_diagonal_;
        result["singleton_annotation_rows"] = singleton_annotation_rows_;
        result["contextual_sources_published"] =
            retain_contextual_sources_;
        result["backend"] = backend_name();
        result["genotype_scale"] =
            "mean_imputed_single_affine_ddof_fp64_v1";
        result["internal_source_layout"] =
            "annotation_coordinate_probe_sample_v1";
        return result;
    }

    void enable_trait_statistics(
        nb_mat2f_ro<double> phenotypes,
        nb_mat2f_ro<double> residual_basis
    ) {
        std::lock_guard<std::mutex> guard(mutex_);
        if (state_ != State::constructed || trait_count_ != 0 ||
            device_engine_.is_valid()) {
            throw std::runtime_error("Trait statistics must be configured once before run, without a device engine");
        }
        const int traits = checked_blas_dim(phenotypes.shape(1), "trait count");
        const int residuals = checked_blas_dim(residual_basis.shape(1), "residual count");
        if (phenotypes.shape(0) != static_cast<size_t>(rows_) ||
            residual_basis.shape(0) != static_cast<size_t>(rows_) ||
            traits <= 0 || residuals <= 0) {
            throw std::invalid_argument("Invalid fused trait statistics dimensions");
        }
        const size_t score_size = checked_mul(
            checked_mul(variants_, q_, "trait scores"), traits, "trait scores");
        const size_t info_size = checked_mul(
            checked_mul(variants_, pairs_, "residual information"),
            residuals, "residual information");
        const size_t input_size = checked_mul(rows_, traits + residuals, "trait inputs");
        if (checked_mul(score_size + info_size + input_size, sizeof(double),
                        "trait statistics bytes") > max_workspace_bytes_) {
            throw std::invalid_argument("Fused trait statistics exceed workspace budget");
        }
        for (size_t i = 0; i < phenotypes.size(); ++i) {
            if (!std::isfinite(phenotypes.data()[i]))
                throw std::invalid_argument("Nonfinite trait phenotype");
        }
        for (size_t i = 0; i < residual_basis.size(); ++i) {
            if (!std::isfinite(residual_basis.data()[i]))
                throw std::invalid_argument("Nonfinite residual basis");
        }
        trait_phenotypes_.assign(phenotypes.data(), phenotypes.data() + phenotypes.size());
        trait_residual_basis_.assign(residual_basis.data(), residual_basis.data() + residual_basis.size());
        trait_scores_.assign(score_size, 0.0);
        trait_residual_information_.assign(info_size, 0.0);
        trait_count_ = traits;
        trait_residual_count_ = residuals;
    }

    // Chooses what pass 2 keeps of the finished per-SNP target rows L_j
    // (P x C each). With publish_directional_panel the whole M x P x C panel
    // is held and published, as before. With group_count > 0 every row is
    // also added, weighted by the SNP's annotations, to the C x C sum of its
    // group (variant_group_ids[j] in [0, group_count)), which is all the
    // delete-block fit needs. The groups only gather finished rows: the rows,
    // the sources and the totals do not depend on them.
    void configure_variant_outputs(
        bool publish_directional_panel,
        nb_vec1_ro<int64_t> variant_group_ids,
        int group_count
    ) {
        std::lock_guard<std::mutex> guard(mutex_);
        if (state_ != State::constructed || variant_outputs_configured_) {
            throw std::runtime_error(
                "Generalized variant outputs must be configured once before run"
            );
        }
        if (group_count < 0) {
            throw std::invalid_argument("Variant group count must be nonnegative");
        }
        const size_t ids = variant_group_ids.shape(0);
        if ((group_count == 0 && ids != 0) ||
            (group_count > 0 && ids != static_cast<size_t>(variants_))) {
            throw std::invalid_argument(
                "Variant group IDs must be empty or give one group per variant"
            );
        }
        for (size_t index = 0; index < ids; ++index) {
            const int64_t value = variant_group_ids.data()[index];
            if (value < 0 || value >= group_count) {
                throw std::invalid_argument("Variant group ID is out of range");
            }
        }
        const size_t component_square = checked_mul(
            static_cast<size_t>(components_), static_cast<size_t>(components_),
            "generalized group component square"
        );
        const size_t group_elements = checked_mul(
            static_cast<size_t>(group_count), component_square,
            "generalized group directed numerators"
        );
        if (checked_mul(group_elements, sizeof(double),
                        "generalized group directed bytes") >
            max_workspace_bytes_) {
            throw std::invalid_argument(
                "Variant group sums exceed the workspace budget"
            );
        }
        publish_directional_panel_ = publish_directional_panel;
        variant_group_count_ = group_count;
        variant_group_ids_.assign(
            variant_group_ids.data(), variant_group_ids.data() + ids
        );
        variant_outputs_configured_ = true;
    }

    // Asks pass 2 for the variant layer, a compact per-SNP summary of the
    // rows L_j that lets a fit drop target SNPs: each SNP's intercept entries
    // L_j[(0,0), (l,(0,0))] for every source annotation l (M x K), and the
    // sums of the annotation-weighted rows A_jk L_j (P x C each) within
    // strata. Stratum (c, k, s) holds the SNPs of partition
    // variant_partition_ids[j] = c (a chromosome) with A_jk > 0 whose minor
    // allele frequency lies in the s-th of strata_per_annotation intervals
    // between quantiles of those SNPs' frequencies; the frequencies are the
    // pass-1 genotype means. The layer only gathers finished rows.
    void configure_variant_layer(
        nb_vec1_ro<int64_t> variant_partition_ids,
        int partition_count,
        int strata_per_annotation
    ) {
        std::lock_guard<std::mutex> guard(mutex_);
        if (state_ != State::constructed || variant_layer_strata_ != 0) {
            throw std::runtime_error(
                "The generalized variant layer must be configured once before run"
            );
        }
        if (partition_count < 1 || strata_per_annotation < 1 ||
            strata_per_annotation > 255) {
            throw std::invalid_argument(
                "Variant layer needs a positive partition count and 1 to 255 "
                "strata per annotation"
            );
        }
        if (variant_partition_ids.shape(0) != static_cast<size_t>(variants_)) {
            throw std::invalid_argument(
                "Variant partition IDs must give one partition per variant"
            );
        }
        for (size_t index = 0; index < static_cast<size_t>(variants_); ++index) {
            const int64_t value = variant_partition_ids.data()[index];
            if (value < 0 || value >= partition_count) {
                throw std::invalid_argument("Variant partition ID is out of range");
            }
        }
        const size_t strata = checked_mul(
            checked_mul(
                static_cast<size_t>(partition_count),
                static_cast<size_t>(annotations_count_),
                "generalized variant layer strata"
            ),
            static_cast<size_t>(strata_per_annotation),
            "generalized variant layer strata"
        );
        const size_t row_elements = checked_mul(
            static_cast<size_t>(pairs_), static_cast<size_t>(components_),
            "generalized variant layer row"
        );
        const size_t per_variant = checked_mul(
            static_cast<size_t>(variants_),
            static_cast<size_t>(annotations_count_),
            "generalized variant layer per-SNP values"
        );
        const uint64_t bytes =
            checked_mul(checked_mul(strata, row_elements, "variant layer sums"),
                        sizeof(double), "variant layer sum bytes")
            + checked_mul(per_variant, sizeof(double) + sizeof(int32_t),
                          "variant layer per-SNP bytes");
        if (bytes > max_workspace_bytes_) {
            throw std::invalid_argument(
                "Variant layer sums exceed the workspace budget"
            );
        }
        variant_partition_ids_.assign(
            variant_partition_ids.data(),
            variant_partition_ids.data() + variants_
        );
        variant_partition_count_ = partition_count;
        variant_layer_strata_ = strata_per_annotation;
    }

    // Asks pass 1 for the third-moment traces of every partition of the
    // variant layer (configure_variant_layer first). Each partition's
    // variants must be contiguous: pass-1 blocks then end at partition
    // boundaries, and one partition's sketches are held at a time. The fit
    // uses them for the three-person moments of the kernels, which have no
    // LD between partitions (chromosomes).
    void configure_third_moments() {
        std::lock_guard<std::mutex> guard(mutex_);
        if (state_ != State::constructed || variant_layer_strata_ == 0 ||
            third_moments_) {
            throw std::runtime_error(
                "Third moments must be configured once, after the variant "
                "layer and before run"
            );
        }
        if (probes_ < 4) {
            throw std::invalid_argument("Third moments need at least 4 probes");
        }
        std::vector<char> finished(
            static_cast<size_t>(variant_partition_count_), 0
        );
        for (int index = 1; index <= variants_; ++index) {
            const int64_t previous = variant_partition_ids_[
                static_cast<size_t>(index - 1)
            ];
            if (index < variants_ && variant_partition_ids_[
                    static_cast<size_t>(index)] == previous) {
                continue;
            }
            if (finished[static_cast<size_t>(previous)] != 0) {
                throw std::invalid_argument(
                    "Third moments need each partition's variants to be "
                    "contiguous"
                );
            }
            finished[static_cast<size_t>(previous)] = 1;
        }
        const size_t width = checked_mul(
            static_cast<size_t>(annotations_count_),
            static_cast<size_t>(probes_), "third-moment sketch columns"
        );
        // The partition sketches, their Gram, one row panel of products and
        // the two rotations of each triple's product (delete-one-probe terms).
        const size_t probes = static_cast<size_t>(probes_);
        const uint64_t bytes = static_cast<uint64_t>(checked_mul(
            checked_mul(width, static_cast<size_t>(rows_),
                        "third-moment partition sources"),
            sizeof(double), "third-moment partition source bytes"
        )) + static_cast<uint64_t>(checked_mul(
            checked_mul(width, width + probes, "third-moment Gram")
                + 2U * probes * probes,
            sizeof(double), "third-moment Gram bytes"
        ));
        if (bytes > max_workspace_bytes_) {
            throw std::invalid_argument(
                "Third-moment sketches exceed the workspace budget"
            );
        }
        third_moments_ = true;
    }

    // The same-person control variate (summit.ldscore.
    // generalized_gxe_control_variate) needs, after pass 2, the pass-1
    // sketches and each person's squared-genotype mass per annotation,
    // s_k(i) = sum_j A_jk x_ij^2, which pass 2 adds up from the genotypes it
    // decodes for the kernel diagonals. Configuring it keeps the sketches
    // through pass 2 and publishes both (the sketches in their internal
    // annotation x probe x sample layout, without a copy).
    void configure_same_person_control_variate() {
        std::lock_guard<std::mutex> guard(mutex_);
        if (state_ != State::constructed || control_variate_) {
            throw std::runtime_error(
                "The same-person control variate must be configured once, "
                "before run"
            );
        }
        control_variate_ = true;
    }

    // Sends the genotype work of both passes to an engine written in Python
    // (summit.ldscore.generalized_gxe_device, which documents the calls);
    // the passes, the barrier between them and everything derived from
    // their sums stay here.
    void configure_device(nb::object engine) {
        std::lock_guard<std::mutex> guard(mutex_);
        if (state_ != State::constructed || device_engine_.is_valid()) {
            throw std::runtime_error(
                "The device engine must be configured once, before run"
            );
        }
        if (!dense_blas_hybrid_ || precompute_rhs_ || trait_count_ > 0) {
            throw std::invalid_argument(
                "The device engine replaces the dense backend and forms "
                "neither precomputed right-hand sides nor fused trait "
                "statistics"
            );
        }
        device_engine_ = std::move(engine);
    }

    nb::dict run() {
        std::lock_guard<std::mutex> guard(mutex_);
        if (state_ != State::constructed) {
            throw std::runtime_error(
                "Generalized descriptor-native context is single-use"
            );
        }
        cancel_requested_.store(false, std::memory_order_release);
        progress_started_nanoseconds_.store(
            steady_nanoseconds_now(), std::memory_order_relaxed
        );
        progress_total_blocks_.store(
            (static_cast<int64_t>(variants_) + variant_block_width_ - 1) /
                variant_block_width_,
            std::memory_order_relaxed
        );
        progress_active_.store(true, std::memory_order_release);
        set_progress(
            ProgressPhase::constructed, ProgressSubphase::idle,
            0, -1, -1, -1, 0, 0
        );
        try {
            reader_->check_files_unchanged();
            initialize_outputs();
            {
                nb::gil_scoped_release release;
                {
                    const auto wall = std::chrono::steady_clock::now();
                    const double cpu = process_cpu_seconds_now();
                    execute_pass1();
                    phase_pass1_wall_seconds_ +=
                        generalized_elapsed_seconds(wall);
                    phase_pass1_cpu_seconds_ += std::max(
                        0.0, process_cpu_seconds_now() - cpu
                    );
                }
                {
                    const auto wall = std::chrono::steady_clock::now();
                    const double cpu = process_cpu_seconds_now();
                    drop_weight_without_variation();
                    assign_variant_strata();
                    seal_sources();
                    phase_barrier_wall_seconds_ +=
                        generalized_elapsed_seconds(wall);
                    phase_barrier_cpu_seconds_ += std::max(
                        0.0, process_cpu_seconds_now() - cpu
                    );
                }
                {
                    const auto wall = std::chrono::steady_clock::now();
                    const double cpu = process_cpu_seconds_now();
                    execute_pass2();
                    phase_pass2_wall_seconds_ +=
                        generalized_elapsed_seconds(wall);
                    phase_pass2_cpu_seconds_ += std::max(
                        0.0, process_cpu_seconds_now() - cpu
                    );
                }
                {
                    const auto wall = std::chrono::steady_clock::now();
                    const double cpu = process_cpu_seconds_now();
                    finalize_scientific_outputs();
                    reader_->check_files_unchanged();
                    phase_finalize_wall_seconds_ +=
                        generalized_elapsed_seconds(wall);
                    phase_finalize_cpu_seconds_ += std::max(
                        0.0, process_cpu_seconds_now() - cpu
                    );
                }
            }
            if (observed_passes_ != 2 ||
                observed_variant_visits_ != 2LL * variants_) {
                throw std::runtime_error(
                    "Generalized descriptor-native traversal count mismatch"
                );
            }
            state_ = State::finalized;
            nb::dict result = publish_result();
            const int64_t total_blocks = progress_total_blocks_.load(
                std::memory_order_relaxed
            );
            set_progress(
                ProgressPhase::complete, ProgressSubphase::idle,
                total_blocks, -1, variants_, variants_, 0, 0
            );
            progress_active_.store(false, std::memory_order_release);
            return result;
        } catch (...) {
            state_ = State::failed;
            // Blocks still in flight write into this context's arrays, so
            // the engine stops before they are freed.
            if (device_engine_.is_valid()) {
                try {
                    device_engine_.attr("close")();
                } catch (...) {
                }
            }
            const bool cancelled = cancel_requested_.load(
                std::memory_order_acquire
            );
            set_progress(
                cancelled ? ProgressPhase::cancelled
                          : ProgressPhase::failed,
                ProgressSubphase::idle,
                progress_completed_blocks_.load(std::memory_order_relaxed),
                progress_current_block_.load(std::memory_order_relaxed),
                progress_variant_start_.load(std::memory_order_relaxed),
                progress_variant_stop_.load(std::memory_order_relaxed),
                progress_completed_units_.load(std::memory_order_relaxed),
                progress_total_units_.load(std::memory_order_relaxed)
            );
            progress_active_.store(false, std::memory_order_release);
            clear_publishable_outputs();
            throw;
        }
    }

private:
    enum class ProgressPhase : int {
        constructed,
        pass1,
        barrier,
        pass2,
        finalize,
        complete,
        cancelled,
        failed,
    };

    enum class ProgressSubphase : int {
        idle,
        decode,
        source_sketch,
        source_projection,
        component_diagonal,
        rhs_construction,
        target_product,
        row_reduction,
        output_reduction,
        scientific_reduction,
        rhs_precompute,
    };

    enum class State {
        constructed,
        pass1_running,
        sources_sealed,
        pass2_running,
        finalized,
        failed,
    };

    const char* backend_name() const noexcept {
        if (device_engine_.is_valid()) return "device_fixed_point";
        return dense_blas_hybrid_ ? "descriptor_dense_protected_nn_tn"
                                  : "descriptor_packed_mailman";
    }

    static const char* state_name(State state) noexcept {
        switch (state) {
            case State::constructed: return "constructed";
            case State::pass1_running: return "pass1_running";
            case State::sources_sealed: return "sources_sealed";
            case State::pass2_running: return "pass2_running";
            case State::finalized: return "finalized";
            case State::failed: return "failed";
        }
        return "invalid";
    }

    static const char* progress_phase_name(ProgressPhase phase) noexcept {
        switch (phase) {
            case ProgressPhase::constructed: return "constructed";
            case ProgressPhase::pass1: return "pass1";
            case ProgressPhase::barrier: return "barrier";
            case ProgressPhase::pass2: return "pass2";
            case ProgressPhase::finalize: return "finalize";
            case ProgressPhase::complete: return "complete";
            case ProgressPhase::cancelled: return "cancelled";
            case ProgressPhase::failed: return "failed";
        }
        return "invalid";
    }

    static const char* progress_subphase_name(
        ProgressSubphase subphase
    ) noexcept {
        switch (subphase) {
            case ProgressSubphase::idle: return "idle";
            case ProgressSubphase::decode: return "decode";
            case ProgressSubphase::source_sketch: return "source_sketch";
            case ProgressSubphase::source_projection:
                return "source_projection";
            case ProgressSubphase::component_diagonal:
                return "component_diagonal";
            case ProgressSubphase::rhs_construction:
                return "rhs_construction";
            case ProgressSubphase::target_product: return "target_product";
            case ProgressSubphase::row_reduction: return "row_reduction";
            case ProgressSubphase::output_reduction:
                return "output_reduction";
            case ProgressSubphase::scientific_reduction:
                return "scientific_reduction";
            case ProgressSubphase::rhs_precompute: return "rhs_precompute";
        }
        return "invalid";
    }

    static int64_t steady_nanoseconds_now() noexcept {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()
        ).count();
    }

    void set_progress(
        ProgressPhase phase,
        ProgressSubphase subphase,
        int64_t completed_blocks,
        int64_t current_block,
        int64_t variant_start,
        int64_t variant_stop,
        int64_t completed_units,
        int64_t total_units
    ) noexcept {
        progress_generation_.fetch_add(1, std::memory_order_acq_rel);
        progress_phase_.store(
            static_cast<int>(phase), std::memory_order_relaxed
        );
        progress_subphase_.store(
            static_cast<int>(subphase), std::memory_order_relaxed
        );
        progress_completed_blocks_.store(
            completed_blocks, std::memory_order_relaxed
        );
        progress_current_block_.store(
            current_block, std::memory_order_relaxed
        );
        progress_variant_start_.store(
            variant_start, std::memory_order_relaxed
        );
        progress_variant_stop_.store(
            variant_stop, std::memory_order_relaxed
        );
        progress_completed_units_.store(
            completed_units, std::memory_order_relaxed
        );
        progress_total_units_.store(total_units, std::memory_order_relaxed);
        progress_heartbeat_nanoseconds_.store(
            steady_nanoseconds_now(), std::memory_order_relaxed
        );
        progress_generation_.fetch_add(1, std::memory_order_release);
    }

    void set_progress_units(
        int64_t completed_units, int64_t total_units
    ) noexcept {
        progress_generation_.fetch_add(1, std::memory_order_acq_rel);
        progress_completed_units_.store(
            completed_units, std::memory_order_relaxed
        );
        progress_total_units_.store(total_units, std::memory_order_relaxed);
        progress_heartbeat_nanoseconds_.store(
            steady_nanoseconds_now(), std::memory_order_relaxed
        );
        progress_generation_.fetch_add(1, std::memory_order_release);
    }

    void check_cancelled() const {
        if (cancel_requested_.load(std::memory_order_acquire)) {
            throw std::runtime_error(
                "Generalized descriptor-native execution was cancelled"
            );
        }
    }

    static nb_numpy_vec1<double> move_vector(
        std::vector<double>& source
    ) {
        auto* storage = new std::vector<double>();
        storage->swap(source);
        const size_t elements = storage->size();
        nb::capsule owner(storage, [](void* pointer) noexcept {
            delete static_cast<std::vector<double>*>(pointer);
        });
        return nb_numpy_vec1<double>(storage->data(), {elements}, owner);
    }

    template <typename T>
    static nb_numpy_vec1<T> move_typed_vector(std::vector<T>& source) {
        auto* storage = new std::vector<T>();
        storage->swap(source);
        const size_t elements = storage->size();
        nb::capsule owner(storage, [](void* pointer) noexcept {
            delete static_cast<std::vector<T>*>(pointer);
        });
        return nb_numpy_vec1<T>(storage->data(), {elements}, owner);
    }

    static nb_numpy_mat2c<double> move_matrix(
        std::vector<double>& source, size_t rows, size_t columns
    ) {
        if (source.size() != checked_mul(rows, columns, "published matrix")) {
            throw std::runtime_error("Published generalized matrix is mis-sized");
        }
        auto* storage = new std::vector<double>();
        storage->swap(source);
        nb::capsule owner(storage, [](void* pointer) noexcept {
            delete static_cast<std::vector<double>*>(pointer);
        });
        return nb_numpy_mat2c<double>(
            storage->data(), {rows, columns}, owner
        );
    }

    // Hands a buffer's storage to NumPy without a copy; the buffer is left
    // empty.
    static nb_numpy_vec1<double> move_buffer(
        GeneralizedUninitializedDoubleBuffer& source
    ) {
        auto* storage = new GeneralizedUninitializedDoubleBuffer();
        std::swap(*storage, source);
        const size_t elements = storage->size();
        nb::capsule owner(storage, [](void* pointer) noexcept {
            delete static_cast<GeneralizedUninitializedDoubleBuffer*>(pointer);
        });
        return nb_numpy_vec1<double>(storage->data(), {elements}, owner);
    }

    nb_numpy_vec1<double> copy_base_sources_for_publication() const {
        double* destination = nullptr;
        auto result = make_owned_numpy_vec1<double>(
            base_sources_.size(), &destination
        );
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) num_threads(threads_)
#endif
        for (int annotation = 0; annotation < annotations_count_;
             ++annotation) {
            for (int row = 0; row < rows_; ++row) {
                for (int probe = 0; probe < probes_; ++probe) {
                    destination[
                        (static_cast<size_t>(annotation)
                             * static_cast<size_t>(rows_)
                         + static_cast<size_t>(row))
                            * static_cast<size_t>(probes_)
                        + static_cast<size_t>(probe)
                    ] = base_sources_[base_index(annotation, row, probe)];
                }
            }
        }
        return result;
    }

    nb_numpy_vec1<double> copy_contextual_sources_for_publication() const {
        double* destination = nullptr;
        auto result = make_owned_numpy_vec1<double>(
            contextual_sources_.size(), &destination
        );
#ifdef _OPENMP
#pragma omp parallel for collapse(3) schedule(static) num_threads(threads_)
#endif
        for (int annotation = 0; annotation < annotations_count_;
             ++annotation) {
            for (int coordinate = 0; coordinate < q_; ++coordinate) {
                for (int row = 0; row < rows_; ++row) {
                    for (int probe = 0; probe < probes_; ++probe) {
                        destination[
                            ((static_cast<size_t>(annotation)
                                  * static_cast<size_t>(q_)
                              + static_cast<size_t>(coordinate))
                                 * static_cast<size_t>(rows_)
                             + static_cast<size_t>(row))
                                * static_cast<size_t>(probes_)
                            + static_cast<size_t>(probe)
                        ] = contextual_sources_[source_index(
                            annotation, coordinate, row, probe
                        )];
                    }
                }
            }
        }
        return result;
    }

    size_t base_index(int annotation, int row, int probe) const noexcept {
        return (static_cast<size_t>(annotation) * static_cast<size_t>(probes_)
                + static_cast<size_t>(probe)) * static_cast<size_t>(rows_)
            + static_cast<size_t>(row);
    }

    size_t source_index(
        int annotation, int coordinate, int row, int probe
    ) const noexcept {
        return (((static_cast<size_t>(annotation) * static_cast<size_t>(q_)
                  + static_cast<size_t>(coordinate))
                 * static_cast<size_t>(probes_)
                 + static_cast<size_t>(probe))
                * static_cast<size_t>(rows_))
            + static_cast<size_t>(row);
    }

    size_t directional_index(
        int variant, int target_pair, int component
    ) const noexcept {
        return (static_cast<size_t>(variant) * static_cast<size_t>(pairs_)
                + static_cast<size_t>(target_pair))
                * static_cast<size_t>(components_)
            + static_cast<size_t>(component);
    }

    int pair_q(int pair) const noexcept {
        return static_cast<int>(pair_table_[2U * static_cast<size_t>(pair)]);
    }

    int pair_r(int pair) const noexcept {
        return static_cast<int>(
            pair_table_[2U * static_cast<size_t>(pair) + 1U]
        );
    }

    double pair_factor(int pair) const noexcept {
        return pair_q(pair) == pair_r(pair) ? 1.0 : 2.0;
    }

    struct ComponentDiagonalWorkspace {
        // U^T D_a g_j for the block, (width*Q) x R with row a*width + j in
        // decoded variant order. The symmetric target correction reuses it.
        std::vector<double> coefficients;
        // Single-annotation rows only: the block's variants grouped by
        // annotation (order[position] = variant, position_of[variant] =
        // position, offsets per annotation) and the matching row
        // permutation of the projection coefficients and weights.
        std::vector<double> permuted_coefficients;
        std::vector<int> order;
        std::vector<int> offsets;
        std::vector<int> position_of;
        std::vector<double> permuted_weights;
        // Overlapping annotations: annotation-major block weights and the
        // nonzero variant range [begin, end) of each annotation.
        std::vector<double> annotation_columns;
        std::vector<int> annotation_ranges;
        std::vector<double> fixed_tile;
        GeneralizedUninitializedDoubleBuffer genotype_tile;
        GeneralizedUninitializedDoubleBuffer feature_tile;
        GeneralizedUninitializedDoubleBuffer annotation_product;
    };

    void validate_inputs(
        nb_mat2c_ro<int64_t> pair_table,
        nb_mat2c_ro<int64_t> component_table,
        nb_vec1_ro<int64_t> product_offsets,
        nb_mat2c_ro<int64_t> product_terms
    );
    void initialize_outputs();
    void decode_block(
        int start,
        int stop,
        GeneralizedUninitializedDoubleBuffer& genotype
    );
    void read_packed_block(int start, int stop, MailmanPackedBlock& packed);
    void packed_source_product(
        const MailmanPackedBlock& packed,
        const std::vector<double>& rhs,
        int columns,
        std::vector<double>& output
    ) const;
    void packed_target_product(
        const MailmanPackedBlock& packed,
        const double* rhs,
        int columns,
        std::vector<double>& output
    ) const;
    void build_precomputed_rhs();
    void initialize_symmetric_target_layout();
    void singleton_block_order(
        int start, int stop, std::vector<int>& order,
        std::vector<int>& offsets
    ) const;
    void form_symmetric_rhs_columns(
        int annotation_start, int probe_start, int probe_width,
        int columns, double* destination
    ) const;
    void form_symmetric_rhs_columns_fp32(
        int annotation_start, int probe_start, int probe_width,
        int columns, float* destination
    ) const;
    void reduce_symmetric_target_tile(
        int width, int annotation_width, int probe_width,
        const double* cross, const double* correction, double* lsum,
        double* magnitude_by_variant, double* result_by_variant,
        const double* block_annotations, double* probe_partials
    );
    void accumulate_probe_directed(
        int width, int annotation_start, int annotation_width,
        int probe_start, int probe_width, const double* probe_partials
    );
    void accumulate_group_directed(
        int start, int width, const double* rows, int row_columns
    );
    void drop_weight_without_variation();
    void assign_variant_strata();
    void accumulate_variant_layer(
        int start, int width, const double* rows, int row_columns
    );
    void accumulate_component_kernel_diagonal(
        int start,
        int stop,
        const GeneralizedUninitializedDoubleBuffer* genotype,
        const MailmanPackedBlock* packed,
        ComponentDiagonalWorkspace& workspace
    );
    void execute_pass1();
    int pass1_block_stop(int start, int64_t& partition) const;
    void finish_pass1();
    bool ends_partition(int stop, int64_t partition) const;
    void execute_device_pass1();
    void execute_device_pass2();
    void add_partition_traces(
        int start, int width, const double* squared_norms, int64_t partition
    );
    void record_cancellation(
        int variants, const double* magnitudes, const double* results
    );
    void accumulate_partition_traces(
        int start,
        int stop,
        const GeneralizedUninitializedDoubleBuffer* genotype,
        const MailmanPackedBlock* packed,
        int64_t partition
    );
    void finish_third_moment_partition(int64_t partition);
    void seal_sources();
    void execute_pass2();
    void finish_pass2();
    void finalize_scientific_outputs();
    void record_gemm_shape(
        const char* operation,
        bool transpose_left,
        int rows,
        int columns,
        int reduction,
        double wall_seconds,
        double process_cpu_seconds
    );
    void record_integrity_resolution(
        const GemmIntegrityResolution& resolution
    ) noexcept;
    void audit_nn_product(
        const double* left,
        int rows,
        int reduction,
        const double* right,
        int columns,
        const double* output,
        int call_index,
        const char* fault_phase = "pass1_nn",
        const char* failure_message =
            "Generalized pass-1 algebraic checksum detected corrupted output"
    );
    void audit_tn_product(
        const double* left,
        int rows,
        int reduction,
        const double* right,
        int columns,
        const double* output,
        int call_index
    );
    void audit_tn_product_fp32(
        const float* left,
        int rows,
        int reduction,
        const float* right,
        int columns,
        const double* output
    );
    nb::dict publish_result();
    void clear_publishable_outputs() noexcept;

    // A NumPy view of memory this context owns, valid while the run lasts.
    template <typename T>
    static nb::object device_view(
        T* data, std::initializer_list<size_t> shape
    ) {
        static char no_owner = 0;
        nb::capsule owner(&no_owner, [](void*) noexcept {});
        return nb::cast(nb::ndarray<nb::numpy, T>(
            data, shape.size(), shape.begin(), owner
        ));
    }

    std::unique_ptr<DirectContext> reader_;
    // Set by configure_device: its worker threads compute, and write into the
    // arrays they are given until the engine's `finish` or `close` returns.
    // Those arrays are therefore members, never locals of a pass, which an
    // error or an interrupt would free while a block is still in flight.
    nb::object device_engine_;
    nb::object device_evidence_;
    std::vector<double> device_squared_norm_;
    std::vector<double> device_magnitude_;
    std::vector<double> device_result_;
    int rows_ = 0;
    int variants_ = 0;
    int variant_start_ = 0;
    int trait_count_ = 0;
    int trait_residual_count_ = 0;
    std::vector<double> trait_phenotypes_;
    std::vector<double> trait_residual_basis_;
    std::vector<double> trait_scores_;
    std::vector<double> trait_residual_information_;
    int q_ = 0;
    int fixed_rank_ = 0;
    int annotations_count_ = 0;
    int pairs_ = 0;
    int components_ = 0;
    int probes_ = 0;
    int residual_rank_ = 0;
    uint64_t root_seed_ = 0;
    uint64_t namespace_key_ = 0;
    int64_t probe_offset_ = 0;
    int variant_block_width_ = 0;
    int source_probe_tile_width_ = 0;
    int source_annotation_batch_width_ = 1;
    int probe_tile_width_ = 0;
    int target_annotation_batch_width_ = 1;
    int same_person_sample_tile_width_ = 0;
    uint64_t max_workspace_bytes_ = 0;
    int threads_ = 1;
    int decode_threads_ = 1;
    bool retain_base_sources_ = false;
    bool publish_component_kernel_diagonal_ = false;
    bool retain_contextual_sources_ = false;
    bool dense_blas_hybrid_ = true;
    bool precompute_rhs_ = false;
    std::string qualification_fault_phase_ = "none";
    int qualification_fault_row_ = -1;
    int qualification_fault_column_ = -1;
    double qualification_fault_delta_ = 0.0;
    bool qualification_fault_injected_ = false;
    // Optional FP32 target product (see generalized_fp32_target_product).
    bool target_fp32_ = false;
    int target_person_chunk_ = 0;
    GeneralizedFp32ProductStatistics fp32_statistics_;
    double fp32_cast_wall_seconds_ = 0.0;
    double fp32_cast_cpu_seconds_ = 0.0;
    // Per-probe-column directed numerators (dense probes): probe b's
    // contribution sum_j A_jk' Y_b Y_b' before the 1/B average, B x C x C,
    // so that directed_ is their mean. They give the probe variance of any
    // smooth function of the Gram with B - 1 degrees of freedom.
    bool probe_column_diagnostic_ = false;
    std::vector<double> probe_directed_;
    double probe_diagnostic_wall_seconds_ = 0.0;
    double probe_diagnostic_cpu_seconds_ = 0.0;
    double probe_directed_mean_relative_error_ = 0.0;
    // Same-person control variate (configure_same_person_control_variate):
    // person_square_mass_[k * n + i] = sum_j A_jk x_ij^2 (K x n).
    bool control_variate_ = false;
    std::vector<double> person_square_mass_;
    // What pass 2 keeps of the per-SNP rows (configure_variant_outputs).
    // group_directed_ is G x C x C with row annotation*P + target pair, like
    // directed_; each cell adds its variants' weighted values one at a time
    // in increasing variant order, so it does not depend on the tile width
    // or the thread count.
    bool variant_outputs_configured_ = false;
    bool publish_directional_panel_ = true;
    int variant_group_count_ = 0;
    std::vector<int64_t> variant_group_ids_;
    std::vector<double> group_directed_;
    double group_reduction_wall_seconds_ = 0.0;
    double group_reduction_cpu_seconds_ = 0.0;
    // The variant layer (configure_variant_layer). variant_stratum_ is M x K
    // (-1 where A_jk = 0), variant_stratum_edges_ partitions x K x (S - 1),
    // variant_intercept_ M x K and stratum_directed_ (partitions x K x S) x
    // P x C, each cell summed over its variants in increasing order.
    int variant_layer_strata_ = 0;
    int variant_partition_count_ = 0;
    std::vector<int64_t> variant_partition_ids_;
    std::vector<int32_t> variant_stratum_;
    std::vector<double> variant_stratum_edges_;
    std::vector<double> variant_intercept_;
    std::vector<double> stratum_directed_;
    double variant_layer_wall_seconds_ = 0.0;
    double variant_layer_cpu_seconds_ = 0.0;
    // Third moments (configure_third_moments), over the variant layer's
    // partitions. Pass 1 sums partition h's sketches V^h = X^h A^{1/2} W
    // (unprojected, n x KB in the base_sources_ layout) in partition_sources_
    // and adds them to base_sources_ when the partition ends. Its Gram over
    // pairs of distinct probes gives, per partition, the unbiased estimates
    // third_moment_cubic_[h,a,b,c] of tr(K_a K_b K_c) (H x K x K x K) and
    // third_moment_square_[h,a,b] of tr(K_a K_b) (H x K x K), where
    // K_a = X^h diag(A_a) X^h'. third_moment_trace_[h,a] = tr(K_a), exact.
    // third_moment_deleted_[p,a,b,c] (B x K x K x K) sums over partitions the
    // three-person sum with probe p deleted, for the delete-one-probe
    // jackknife of the probe noise.
    bool third_moments_ = false;
    GeneralizedUninitializedDoubleBuffer partition_sources_;
    std::vector<double> partition_gram_;
    std::vector<double> partition_gram_product_;
    std::vector<double> third_moment_cubic_;
    std::vector<double> third_moment_square_;
    std::vector<double> third_moment_trace_;
    std::vector<double> third_moment_deleted_;
    std::vector<double> partition_rotation_;
    double third_moment_wall_seconds_ = 0.0;
    double third_moment_cpu_seconds_ = 0.0;
    State state_ = State::constructed;
    mutable std::mutex mutex_;
    std::atomic<int64_t> progress_generation_{0};
    std::atomic<int> progress_phase_{
        static_cast<int>(ProgressPhase::constructed)
    };
    std::atomic<int> progress_subphase_{
        static_cast<int>(ProgressSubphase::idle)
    };
    std::atomic<bool> progress_active_{false};
    std::atomic<bool> cancel_requested_{false};
    std::atomic<int64_t> progress_completed_blocks_{0};
    std::atomic<int64_t> progress_total_blocks_{0};
    std::atomic<int64_t> progress_current_block_{-1};
    std::atomic<int64_t> progress_variant_start_{-1};
    std::atomic<int64_t> progress_variant_stop_{-1};
    std::atomic<int64_t> progress_completed_units_{0};
    std::atomic<int64_t> progress_total_units_{0};
    std::atomic<int64_t> progress_started_nanoseconds_{0};
    std::atomic<int64_t> progress_heartbeat_nanoseconds_{0};

    std::vector<double> basis_;
    std::vector<double> fixed_;
    std::vector<double> annotation_values_;
    std::vector<double> sqrt_annotation_values_;
    std::vector<double> annotation_masses_;
    bool singleton_annotation_rows_ = false;
    std::vector<int> singleton_annotation_index_;
    std::vector<double> singleton_annotation_weight_;
    std::vector<int64_t> pair_table_;
    std::vector<int64_t> component_table_;
    std::vector<int64_t> product_offsets_;
    std::vector<int64_t> product_terms_;
    // Symmetric target layout. Y[a,c] = g^T (phi_a phi_c . V_k)
    //   - (U^T D_a g)^T (U^T D_c V_k): one GEMM family per distinct nonzero
    // product phi_a*phi_c plus a rank-R correction.
    int families_ = 0;
    std::vector<int> family_of_ordered_;
    std::vector<double> context_products_;
    // U^T D_c V_k from the barrier, R x (B*K*Q), column (b*K + k)*Q + c.
    std::vector<double> fixed_coefficients_;
    struct GramCellEntry {
        int left_family;
        int right_family;
        int cell;
        double weight;
    };
    // Every unordered pair of ordered-pair families, with the product cell
    // it contributes to and its multiplicity in the term table, by cell.
    std::vector<GramCellEntry> gram_cells_;
    // gram_cells_[gram_cell_offsets_[c] .. gram_cell_offsets_[c + 1]) are
    // the entries of product cell c.
    std::vector<size_t> gram_cell_offsets_;
    // Dense Rademacher probes average over B; a probe design that does not
    // average (for example one sign per variant in one probe) uses 1.
    double probe_divisor_ = 1.0;
    // Cancellation of the symmetric target: for each variant,
    // sqrt(sum(X^2 + C^2) / sum((X - C)^2)) over its annotations, probes and
    // ordered context pairs, where X is the family product and C the rank-R
    // correction. Values near 1 mean no cancellation. A row whose genotype
    // lies in the span of the fixed effects legitimately has a large ratio
    // (its target row is then zero up to roundoff in either layout), so the
    // hard limit is applied to the aggregate over all rows.
    static constexpr double kSymmetricRowCancellationReport = 1.0e3;
    static constexpr double kSymmetricAggregateCancellationLimit = 1.0e6;
    double symmetric_maximum_row_cancellation_ = 0.0;
    int64_t symmetric_high_cancellation_rows_ = 0;
    double symmetric_aggregate_cancellation_ = 0.0;
    long double symmetric_magnitude_squared_ = 0.0L;
    long double symmetric_result_squared_ = 0.0L;
    int64_t left_operand_verifications_ = 0;
    int64_t target_correction_calls_ = 0;
    int64_t prepared_left_operands_ = 0;
    double correction_wall_seconds_ = 0.0;
    double correction_cpu_seconds_ = 0.0;
    GeneralizedUninitializedDoubleBuffer base_sources_;
    GeneralizedUninitializedDoubleBuffer contextual_sources_;
    std::vector<double> weighted_fixed_;
    std::vector<double> component_kernel_diagonal_;
    std::vector<double> same_person_;
    std::vector<double> directional_;
    std::vector<double> directed_;
    std::vector<double> symmetric_;
    std::vector<double> genetic_gram_;
    std::vector<double> affine_mean_;
    std::vector<double> affine_inverse_scale_;
    std::unique_ptr<ReadOnlyDoubleMapping> precomputed_rhs_;

    int64_t observed_passes_ = 0;
    int64_t observed_variant_visits_ = 0;
    int64_t observed_block_reads_ = 0;
    int64_t missing_calls_ = 0;
    int64_t source_nn_calls_ = 0;
    int64_t target_tn_calls_ = 0;
    int64_t repaired_columns_ = 0;
    int64_t checksum_recomputed_columns_ = 0;
    int64_t roundoff_only_columns_ = 0;
    int64_t integrity_audit_count_ = 0;
    int64_t protected_integrity_audit_count_ = 0;
    int64_t independent_integrity_audit_count_ = 0;
    int64_t integrity_failures_ = 0;
    int64_t retry_count_ = 0;
    int64_t fallback_count_ = 0;
    int component_pair_batch_width_ = 0;
    int rhs_precomputed_columns_ = 0;
    uint64_t rhs_precomputed_bytes_ = 0;
    double maximum_projection_leakage_ = 0.0;
    double maximum_relative_projection_leakage_ = 0.0;
    double same_person_presymmetry_error_ = 0.0;
    double presymmetry_absolute_error_ = 0.0;
    double presymmetry_relative_error_ = 0.0;
    double phase_pass1_wall_seconds_ = 0.0;
    double phase_barrier_wall_seconds_ = 0.0;
    double phase_pass2_wall_seconds_ = 0.0;
    double phase_finalize_wall_seconds_ = 0.0;
    double phase_pass1_cpu_seconds_ = 0.0;
    double phase_barrier_cpu_seconds_ = 0.0;
    double phase_pass2_cpu_seconds_ = 0.0;
    double phase_finalize_cpu_seconds_ = 0.0;
    double decode_wall_seconds_ = 0.0;
    double decode_cpu_seconds_ = 0.0;
    double rhs_wall_seconds_ = 0.0;
    double rhs_cpu_seconds_ = 0.0;
    double rhs_precompute_wall_seconds_ = 0.0;
    double rhs_precompute_cpu_seconds_ = 0.0;
    double source_nn_wall_seconds_ = 0.0;
    double source_nn_cpu_seconds_ = 0.0;
    double projection_wall_seconds_ = 0.0;
    double projection_cpu_seconds_ = 0.0;
    double same_person_wall_seconds_ = 0.0;
    double same_person_cpu_seconds_ = 0.0;
    double component_diagonal_wall_seconds_ = 0.0;
    double component_diagonal_cpu_seconds_ = 0.0;
    double target_tn_wall_seconds_ = 0.0;
    double target_tn_cpu_seconds_ = 0.0;
    double reduction_wall_seconds_ = 0.0;
    double reduction_cpu_seconds_ = 0.0;
    double directed_aggregation_wall_seconds_ = 0.0;
    double directed_aggregation_cpu_seconds_ = 0.0;
    double independent_audit_wall_seconds_ = 0.0;
    double independent_audit_cpu_seconds_ = 0.0;
    double source_independent_audit_wall_seconds_ = 0.0;
    double source_independent_audit_cpu_seconds_ = 0.0;
    double target_independent_audit_wall_seconds_ = 0.0;
    double target_independent_audit_cpu_seconds_ = 0.0;
    double publication_wall_seconds_ = 0.0;
    double publication_cpu_seconds_ = 0.0;
    std::vector<GeneralizedGxEGemmShapeRecord> gemm_shapes_;
    uint64_t gemm_output_numa_call_count_ = 0;
    std::vector<std::shared_ptr<SharedNativeGemmOutputNumaEvidence>>
        gemm_output_numa_evidence_;
};

void GeneralizedGxELDScoreDirectContext::validate_inputs(
    nb_mat2c_ro<int64_t> pair_table,
    nb_mat2c_ro<int64_t> component_table,
    nb_vec1_ro<int64_t> product_offsets,
    nb_mat2c_ro<int64_t> product_terms
) {
    const size_t expected_pairs = checked_add(
        static_cast<size_t>(q_),
        checked_mul(
            static_cast<size_t>(q_), static_cast<size_t>(q_ - 1),
            "generalized off-diagonal pairs"
        ) / 2U,
        "generalized pairs"
    );
    pairs_ = checked_blas_dim(expected_pairs, "generalized pair count");
    components_ = checked_blas_dim(
        checked_mul(
            static_cast<size_t>(annotations_count_), expected_pairs,
            "generalized component count"
        ),
        "generalized component count"
    );
    if (pair_table.shape(0) != expected_pairs || pair_table.shape(1) != 2 ||
        component_table.shape(0) != static_cast<size_t>(components_) ||
        component_table.shape(1) != 2 ||
        product_offsets.shape(0) != checked_add(
            checked_mul(expected_pairs, expected_pairs,
                        "generalized product cells"),
            1U, "generalized product offsets"
        ) || product_terms.shape(1) != 4) {
        throw std::runtime_error(
            "Generalized immutable scientific tables are mis-sized"
        );
    }

    int expected_pair = 0;
    for (int coordinate = 0; coordinate < q_; ++coordinate) {
        if (pair_q(expected_pair) != coordinate ||
            pair_r(expected_pair) != coordinate) {
            throw std::runtime_error(
                "Generalized pair table is not in canonical order"
            );
        }
        ++expected_pair;
    }
    for (int left = 0; left < q_; ++left) {
        for (int right = left + 1; right < q_; ++right) {
            if (pair_q(expected_pair) != left ||
                pair_r(expected_pair) != right) {
                throw std::runtime_error(
                    "Generalized pair table is not in canonical order"
                );
            }
            ++expected_pair;
        }
    }
    for (int annotation = 0; annotation < annotations_count_; ++annotation) {
        for (int pair = 0; pair < pairs_; ++pair) {
            const int component = annotation * pairs_ + pair;
            if (component_table_[2U * static_cast<size_t>(component)] !=
                    annotation ||
                component_table_[2U * static_cast<size_t>(component) + 1U] !=
                    pair) {
                throw std::runtime_error(
                    "Generalized component table is not annotation-major"
                );
            }
        }
    }

    if (product_offsets_[0] != 0 ||
        product_offsets_.back() !=
            static_cast<int64_t>(product_terms.shape(0))) {
        throw std::runtime_error(
            "Generalized product offsets do not delimit the term table"
        );
    }
    for (int target_pair = 0; target_pair < pairs_; ++target_pair) {
        const int tq = pair_q(target_pair);
        const int tr = pair_r(target_pair);
        std::array<std::pair<int, int>, 2> target_orientations{{
            {tq, tq}, {tr, tq}
        }};
        const int target_count = tq == tr ? 1 : 2;
        if (target_count == 2) {
            target_orientations[0] = {tq, tr};
            target_orientations[1] = {tr, tq};
        }
        for (int source_pair = 0; source_pair < pairs_; ++source_pair) {
            const int sq = pair_q(source_pair);
            const int sr = pair_r(source_pair);
            std::array<std::pair<int, int>, 2> source_orientations{{
                {sq, sq}, {sr, sq}
            }};
            const int source_count = sq == sr ? 1 : 2;
            if (source_count == 2) {
                source_orientations[0] = {sq, sr};
                source_orientations[1] = {sr, sq};
            }
            const int cell = target_pair * pairs_ + source_pair;
            const int64_t start = product_offsets_[
                static_cast<size_t>(cell)
            ];
            const int64_t stop = product_offsets_[
                static_cast<size_t>(cell + 1)
            ];
            if (start < 0 || stop < start ||
                stop - start != target_count * source_count) {
                throw std::runtime_error(
                    "Generalized product multiplicity is invalid"
                );
            }
            int64_t term_index = start;
            for (int target = 0; target < target_count; ++target) {
                for (int source = 0; source < source_count;
                     ++source, ++term_index) {
                    const size_t offset =
                        4U * static_cast<size_t>(term_index);
                    const std::array<int64_t, 4> expected{{
                        target_orientations[static_cast<size_t>(target)].second,
                        source_orientations[static_cast<size_t>(source)].first,
                        target_orientations[static_cast<size_t>(target)].first,
                        source_orientations[static_cast<size_t>(source)].second,
                    }};
                    for (size_t coordinate = 0; coordinate < 4; ++coordinate) {
                        if (product_terms_[offset + coordinate] !=
                            expected[coordinate]) {
                            throw std::runtime_error(
                                "Generalized product term table is not canonical"
                            );
                        }
                    }
                }
            }
        }
    }

    for (double value : basis_) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("Generalized basis is non-finite");
        }
    }
    for (double value : fixed_) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("Generalized fixed effects are non-finite");
        }
    }
    for (double value : annotation_values_) {
        if (!std::isfinite(value) || value < 0.0) {
            throw std::runtime_error(
                "Generalized annotations must be finite and nonnegative"
            );
        }
    }
    if (annotation_masses_.size() !=
        static_cast<size_t>(annotations_count_)) {
        throw std::runtime_error(
            "Generalized annotation masses are mis-sized"
        );
    }
    for (int annotation = 0; annotation < annotations_count_; ++annotation) {
        long double total = 0.0L;
        long double magnitude = 0.0L;
        for (int variant = 0; variant < variants_; ++variant) {
            const double value = annotation_values_[
                static_cast<size_t>(variant)
                    * static_cast<size_t>(annotations_count_)
                + static_cast<size_t>(annotation)
            ];
            total += static_cast<long double>(value);
            magnitude += static_cast<long double>(std::abs(value));
        }
        const long double supplied = annotation_masses_[
            static_cast<size_t>(annotation)
        ];
        const long double tolerance = 64.0L
            * static_cast<long double>(std::numeric_limits<double>::epsilon())
            * magnitude
            + static_cast<long double>(std::numeric_limits<double>::min());
        if (!std::isfinite(static_cast<double>(supplied)) || supplied <= 0.0L ||
            std::abs(supplied - total) > tolerance) {
            throw std::runtime_error(
                "Generalized annotation masses disagree with annotations"
            );
        }
    }

    residual_rank_ = rows_ - fixed_rank_;
    if (residual_rank_ < 1) {
        throw std::runtime_error(
            "Generalized fixed effects leave no residual rank"
        );
    }
    if (fixed_rank_ > 0) {
        for (int left = 0; left < fixed_rank_; ++left) {
            for (int right = 0; right < fixed_rank_; ++right) {
                long double dot = 0.0L;
                for (int row = 0; row < rows_; ++row) {
                    dot += static_cast<long double>(fixed_[
                        static_cast<size_t>(left) * static_cast<size_t>(rows_)
                        + static_cast<size_t>(row)
                    ]) * static_cast<long double>(fixed_[
                        static_cast<size_t>(right) * static_cast<size_t>(rows_)
                        + static_cast<size_t>(row)
                    ]);
                }
                const long double expected = left == right ? 1.0L : 0.0L;
                if (std::abs(dot - expected) > 2.0e-10L) {
                    throw std::runtime_error(
                        "Generalized fixed-effect basis is not orthonormal"
                    );
                }
            }
        }
    }
}

void GeneralizedGxELDScoreDirectContext::record_gemm_shape(
    const char* operation,
    bool transpose_left,
    int rows,
    int columns,
    int reduction,
    double wall_seconds,
    double process_cpu_seconds
) {
    for (GeneralizedGxEGemmShapeRecord& record : gemm_shapes_) {
        if (record.operation == operation &&
            record.transpose_left == transpose_left &&
            record.rows == rows && record.columns == columns &&
            record.reduction == reduction) {
            ++record.calls;
            record.wall_seconds += wall_seconds;
            record.process_cpu_seconds += process_cpu_seconds;
            return;
        }
    }
    GeneralizedGxEGemmShapeRecord record;
    record.operation = operation;
    record.transpose_left = transpose_left;
    record.rows = rows;
    record.columns = columns;
    record.reduction = reduction;
    record.calls = 1;
    record.wall_seconds = wall_seconds;
    record.process_cpu_seconds = process_cpu_seconds;
    gemm_shapes_.push_back(std::move(record));
}

void GeneralizedGxELDScoreDirectContext::record_integrity_resolution(
    const GemmIntegrityResolution& resolution
) noexcept {
    checksum_recomputed_columns_ += resolution.checksum_recomputed_columns;
    repaired_columns_ += resolution.materially_repaired_columns;
    roundoff_only_columns_ += resolution.roundoff_only_columns();
}

void GeneralizedGxELDScoreDirectContext::audit_nn_product(
    const double* left,
    int rows,
    int reduction,
    const double* right,
    int columns,
    const double* output,
    int call_index,
    const char* fault_phase,
    const char* failure_message
) {
    const bool protected_checksum = gemm_requires_integrity_checks(
        rows, columns, reduction
    );
    if (protected_checksum) {
        ++protected_integrity_audit_count_;
        ++integrity_audit_count_;
    }
    const bool qualification_fault_pending =
        qualification_fault_phase_ == fault_phase &&
        !qualification_fault_injected_;
    if (protected_checksum && !qualification_fault_pending) return;
    if (call_index % 64 != 0 && !qualification_fault_pending) return;
    if (qualification_fault_pending) {
        if (qualification_fault_row_ >= rows ||
            qualification_fault_column_ >= columns) {
            throw std::runtime_error(
                "Generalized pass-1 qualification fault coordinate is out of range"
            );
        }
        const_cast<double*>(output)[
            static_cast<size_t>(qualification_fault_column_)
                * static_cast<size_t>(rows)
            + static_cast<size_t>(qualification_fault_row_)
        ] += qualification_fault_delta_;
        qualification_fault_injected_ = true;
    }
    const auto coefficient = [](int check, int index) noexcept {
        if (check == 0) return index % 2 == 0 ? 1.0L : -1.0L;
        const int value = ((index * 5 + 3) % 11) - 5;
        return static_cast<long double>(value == 0 ? 2 : value);
    };
    for (int check = 0; check < 2; ++check) {
        std::vector<long double> projected(
            static_cast<size_t>(reduction), 0.0L
        );
        for (int inner = 0; inner < reduction; ++inner) {
            for (int row = 0; row < rows; ++row) {
                projected[static_cast<size_t>(inner)] +=
                    coefficient(check, row) * static_cast<long double>(left[
                        static_cast<size_t>(inner) * static_cast<size_t>(rows)
                        + static_cast<size_t>(row)
                    ]);
            }
        }
        for (int column = 0; column < columns; ++column) {
            long double expected = 0.0L;
            long double observed = 0.0L;
            long double absolute_bound = 0.0L;
            for (int inner = 0; inner < reduction; ++inner) {
                const long double term =
                    projected[static_cast<size_t>(inner)]
                    * static_cast<long double>(right[
                        static_cast<size_t>(column)
                            * static_cast<size_t>(reduction)
                        + static_cast<size_t>(inner)
                    ]);
                expected += term;
                absolute_bound += std::abs(term);
            }
            for (int row = 0; row < rows; ++row) {
                observed += coefficient(check, row)
                    * static_cast<long double>(output[
                        static_cast<size_t>(column)
                            * static_cast<size_t>(rows)
                        + static_cast<size_t>(row)
                    ]);
            }
            const long double scale = std::max(
                1.0L,
                std::max(
                    absolute_bound,
                    std::max(std::abs(expected), std::abs(observed))
                )
            );
            const long double tolerance = 4096.0L
                * static_cast<long double>(
                    std::numeric_limits<double>::epsilon()
                )
                * static_cast<long double>(rows + reduction + 1) * scale;
            if (!std::isfinite(static_cast<double>(observed)) ||
                std::abs(expected - observed) > tolerance) {
                ++integrity_failures_;
                throw std::runtime_error(failure_message);
            }
        }
    }
    ++independent_integrity_audit_count_;
    ++integrity_audit_count_;
}

void GeneralizedGxELDScoreDirectContext::audit_tn_product(
    const double* left,
    int rows,
    int reduction,
    const double* right,
    int columns,
    const double* output,
    int call_index
) {
    const bool protected_checksum = gemm_requires_integrity_checks(
        rows, columns, reduction
    );
    if (protected_checksum) {
        ++protected_integrity_audit_count_;
        ++integrity_audit_count_;
    }
    const bool qualification_fault_pending =
        qualification_fault_phase_ == "pass2_tn" &&
        !qualification_fault_injected_;
    if (protected_checksum && !qualification_fault_pending) return;
    if (call_index % 64 != 0 && !qualification_fault_pending) return;
    if (qualification_fault_pending) {
        if (qualification_fault_row_ >= rows ||
            qualification_fault_column_ >= columns) {
            throw std::runtime_error(
                "Generalized pass-2 qualification fault coordinate is out of range"
            );
        }
        const_cast<double*>(output)[
            static_cast<size_t>(qualification_fault_column_)
                * static_cast<size_t>(rows)
            + static_cast<size_t>(qualification_fault_row_)
        ] += qualification_fault_delta_;
        qualification_fault_injected_ = true;
    }
    const auto coefficient = [](int check, int index) noexcept {
        if (check == 0) return index % 2 == 0 ? 1.0L : -1.0L;
        const int value = ((index * 7 + 1) % 13) - 6;
        return static_cast<long double>(value == 0 ? -3 : value);
    };
    for (int check = 0; check < 2; ++check) {
        std::vector<long double> projected(
            static_cast<size_t>(reduction), 0.0L
        );
        for (int row = 0; row < rows; ++row) {
            const long double weight = coefficient(check, row);
            for (int inner = 0; inner < reduction; ++inner) {
                projected[static_cast<size_t>(inner)] += weight
                    * static_cast<long double>(left[
                        static_cast<size_t>(row)
                            * static_cast<size_t>(reduction)
                        + static_cast<size_t>(inner)
                    ]);
            }
        }
        for (int column = 0; column < columns; ++column) {
            long double expected = 0.0L;
            long double observed = 0.0L;
            long double absolute_bound = 0.0L;
            for (int inner = 0; inner < reduction; ++inner) {
                const long double term =
                    projected[static_cast<size_t>(inner)]
                    * static_cast<long double>(right[
                        static_cast<size_t>(column)
                            * static_cast<size_t>(reduction)
                        + static_cast<size_t>(inner)
                    ]);
                expected += term;
                absolute_bound += std::abs(term);
            }
            for (int row = 0; row < rows; ++row) {
                observed += coefficient(check, row)
                    * static_cast<long double>(output[
                        static_cast<size_t>(column)
                            * static_cast<size_t>(rows)
                        + static_cast<size_t>(row)
                    ]);
            }
            const long double scale = std::max(
                1.0L,
                std::max(
                    absolute_bound,
                    std::max(std::abs(expected), std::abs(observed))
                )
            );
            const long double tolerance = 4096.0L
                * static_cast<long double>(
                    std::numeric_limits<double>::epsilon()
                )
                * static_cast<long double>(rows + reduction + 1) * scale;
            if (!std::isfinite(static_cast<double>(observed)) ||
                std::abs(expected - observed) > tolerance) {
                ++integrity_failures_;
                throw std::runtime_error(
                    "Generalized pass-2 algebraic checksum detected corrupted output"
                );
            }
        }
    }
    ++independent_integrity_audit_count_;
    ++integrity_audit_count_;
}

void GeneralizedGxELDScoreDirectContext::audit_tn_product_fp32(
    const float* left,
    int rows,
    int reduction,
    const float* right,
    int columns,
    const double* output
) {
    // Every FP32 target product runs behind its checksum, so this audit
    // only runs for qualification: it injects the pass2_tn fault into the
    // published output and must detect it with an FP32-scaled tolerance
    // (the long double analogue of generalized_fp32_target_product's).
    ++protected_integrity_audit_count_;
    ++integrity_audit_count_;
    const bool qualification_fault_pending =
        qualification_fault_phase_ == "pass2_tn" &&
        !qualification_fault_injected_;
    if (!qualification_fault_pending) return;
    if (qualification_fault_row_ >= rows ||
        qualification_fault_column_ >= columns) {
        throw std::runtime_error(
            "Generalized pass-2 qualification fault coordinate is out of range"
        );
    }
    const_cast<double*>(output)[
        static_cast<size_t>(qualification_fault_column_)
            * static_cast<size_t>(rows)
        + static_cast<size_t>(qualification_fault_row_)
    ] += qualification_fault_delta_;
    qualification_fault_injected_ = true;
    const auto coefficient = [](int check, int index) noexcept {
        if (check == 0) return index % 2 == 0 ? 1.0L : -1.0L;
        const int value = ((index * 7 + 1) % 13) - 6;
        return static_cast<long double>(value == 0 ? -3 : value);
    };
    const long double unit = static_cast<long double>(kFp32UnitRoundoff)
        * std::sqrt(static_cast<long double>(
            std::min(target_person_chunk_, reduction)
        ));
    for (int check = 0; check < 2; ++check) {
        std::vector<long double> projected(
            static_cast<size_t>(reduction), 0.0L
        );
        std::vector<long double> squared(
            static_cast<size_t>(reduction), 0.0L
        );
        for (int row = 0; row < rows; ++row) {
            const long double weight = coefficient(check, row);
            for (int inner = 0; inner < reduction; ++inner) {
                const long double value = static_cast<long double>(left[
                    static_cast<size_t>(row)
                        * static_cast<size_t>(reduction)
                    + static_cast<size_t>(inner)
                ]);
                projected[static_cast<size_t>(inner)] += weight * value;
                squared[static_cast<size_t>(inner)] +=
                    weight * weight * value * value;
            }
        }
        for (int column = 0; column < columns; ++column) {
            long double expected = 0.0L;
            long double observed = 0.0L;
            long double operand_scale = 0.0L;
            long double result_scale = 0.0L;
            for (int inner = 0; inner < reduction; ++inner) {
                const long double value = static_cast<long double>(right[
                    static_cast<size_t>(column)
                        * static_cast<size_t>(reduction)
                    + static_cast<size_t>(inner)
                ]);
                expected += projected[static_cast<size_t>(inner)] * value;
                operand_scale +=
                    squared[static_cast<size_t>(inner)] * value * value;
            }
            for (int row = 0; row < rows; ++row) {
                const long double weight = coefficient(check, row);
                const long double value = static_cast<long double>(output[
                    static_cast<size_t>(column) * static_cast<size_t>(rows)
                    + static_cast<size_t>(row)
                ]);
                observed += weight * value;
                result_scale += weight * weight * value * value;
            }
            const long double tolerance =
                static_cast<long double>(kFp32ChecksumLambda) * unit
                    * std::sqrt(operand_scale + result_scale)
                + 4096.0L * static_cast<long double>(
                      std::numeric_limits<double>::epsilon()
                  ) * static_cast<long double>(rows + reduction + 1)
                    * std::max(1.0L, std::max(
                          std::abs(expected), std::abs(observed)));
            if (!std::isfinite(static_cast<double>(observed)) ||
                std::abs(expected - observed) > tolerance) {
                ++integrity_failures_;
                throw std::runtime_error(
                    "Generalized pass-2 algebraic checksum detected corrupted output"
                );
            }
        }
    }
    ++independent_integrity_audit_count_;
    ++integrity_audit_count_;
}

void GeneralizedGxELDScoreDirectContext::initialize_outputs() {
    const size_t base_elements = checked_mul(
        checked_mul(
            static_cast<size_t>(annotations_count_),
            static_cast<size_t>(rows_), "generalized base sources"
        ),
        static_cast<size_t>(probes_), "generalized base sources"
    );
    const size_t source_elements = checked_mul(
        base_elements, static_cast<size_t>(q_),
        "generalized contextual sources"
    );
    const size_t component_square = checked_mul(
        static_cast<size_t>(components_), static_cast<size_t>(components_),
        "generalized component square"
    );
    const size_t component_sample_elements = checked_mul(
        static_cast<size_t>(components_), static_cast<size_t>(rows_),
        "generalized component kernel diagonal"
    );
    sqrt_annotation_values_.resize(annotation_values_.size());
    std::transform(
        annotation_values_.begin(), annotation_values_.end(),
        sqrt_annotation_values_.begin(),
        [](double value) { return std::sqrt(value); }
    );
    base_sources_.resize(base_elements);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
    for (int64_t index = 0; index < static_cast<int64_t>(base_elements);
         ++index) {
        base_sources_[static_cast<size_t>(index)] = 0.0;
    }
    // Every contextual source cell is assigned at the pass barrier. Avoid a
    // serial zero-fill so the parallel publication loop establishes NUMA
    // placement on first touch. The symmetric target layout forms its
    // right-hand sides from the base sources and the barrier coefficients,
    // so the Q-fold contextual sources exist only when they are published.
    if (retain_contextual_sources_) {
        contextual_sources_.resize(source_elements);
    }
    const int weighted_coordinates = device_engine_.is_valid() ? 0 : q_;
    weighted_fixed_.assign(checked_mul(
        checked_mul(
            static_cast<size_t>(weighted_coordinates),
            static_cast<size_t>(fixed_rank_),
            "generalized weighted fixed columns"
        ),
        static_cast<size_t>(rows_),
        "generalized weighted fixed basis"
    ), 0.0);
    for (int coordinate = 0; coordinate < weighted_coordinates;
         ++coordinate) {
        for (int fixed_column = 0; fixed_column < fixed_rank_;
             ++fixed_column) {
            double* destination = weighted_fixed_.data()
                + (static_cast<size_t>(fixed_column)
                       * static_cast<size_t>(q_)
                   + static_cast<size_t>(coordinate))
                    * static_cast<size_t>(rows_);
            const double* fixed_source = fixed_.data()
                + static_cast<size_t>(fixed_column)
                    * static_cast<size_t>(rows_);
            const double* basis_source = basis_.data()
                + static_cast<size_t>(coordinate)
                    * static_cast<size_t>(rows_);
            for (int row = 0; row < rows_; ++row) {
                destination[row] = basis_source[row] * fixed_source[row];
            }
        }
    }
    component_kernel_diagonal_.assign(component_sample_elements, 0.0);
    same_person_.assign(component_square, 0.0);
    if (control_variate_) {
        person_square_mass_.assign(checked_mul(
            static_cast<size_t>(annotations_count_),
            static_cast<size_t>(rows_), "generalized person square mass"
        ), 0.0);
    } else {
        std::vector<double>().swap(person_square_mass_);
    }
    // The M x P x C panel is the largest output; it is allocated only when
    // it is published. The group sums are all the fit needs.
    if (publish_directional_panel_) {
        directional_.assign(
            checked_mul(
                checked_mul(
                    static_cast<size_t>(variants_),
                    static_cast<size_t>(pairs_),
                    "generalized directional panel"
                ),
                static_cast<size_t>(components_),
                "generalized directional panel"
            ),
            0.0
        );
    } else {
        std::vector<double>().swap(directional_);
    }
    if (variant_group_count_ > 0) {
        group_directed_.assign(checked_mul(
            component_square, static_cast<size_t>(variant_group_count_),
            "generalized group directed numerators"
        ), 0.0);
    } else {
        std::vector<double>().swap(group_directed_);
    }
    if (variant_layer_strata_ > 0) {
        const size_t per_variant = static_cast<size_t>(variants_)
            * static_cast<size_t>(annotations_count_);
        const size_t strata = static_cast<size_t>(variant_partition_count_)
            * static_cast<size_t>(annotations_count_)
            * static_cast<size_t>(variant_layer_strata_);
        variant_stratum_.assign(per_variant, -1);
        variant_stratum_edges_.assign(
            strata / static_cast<size_t>(variant_layer_strata_)
                * static_cast<size_t>(variant_layer_strata_ - 1),
            0.0
        );
        variant_intercept_.assign(per_variant, 0.0);
        stratum_directed_.assign(
            strata * static_cast<size_t>(pairs_)
                * static_cast<size_t>(components_),
            0.0
        );
    }
    if (third_moments_) {
        const size_t partitions =
            static_cast<size_t>(variant_partition_count_);
        const size_t k = static_cast<size_t>(annotations_count_);
        partition_sources_.resize(base_elements);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
        for (int64_t index = 0; index < static_cast<int64_t>(base_elements);
             ++index) {
            partition_sources_[static_cast<size_t>(index)] = 0.0;
        }
        third_moment_cubic_.assign(partitions * k * k * k, 0.0);
        third_moment_square_.assign(partitions * k * k, 0.0);
        third_moment_trace_.assign(partitions * k, 0.0);
        third_moment_deleted_.assign(
            static_cast<size_t>(probes_) * k * k * k, 0.0
        );
    }
    directed_.assign(component_square, 0.0);
    symmetric_.assign(component_square, 0.0);
    genetic_gram_.assign(component_square, 0.0);
    if (probe_column_diagnostic_) {
        probe_directed_.assign(checked_mul(
            component_square, static_cast<size_t>(probes_),
            "generalized per-probe directed numerators"
        ), 0.0);
    }
    affine_mean_.assign(
        static_cast<size_t>(variants_),
        std::numeric_limits<double>::quiet_NaN()
    );
    affine_inverse_scale_.assign(
        static_cast<size_t>(variants_),
        std::numeric_limits<double>::quiet_NaN()
    );
}

void GeneralizedGxELDScoreDirectContext::decode_block(
    int start,
    int stop,
    GeneralizedUninitializedDoubleBuffer& genotype
) {
    const auto wall = std::chrono::steady_clock::now();
    const double cpu = process_cpu_seconds_now();
    const int width = stop - start;
    genotype.resize(checked_mul(
        static_cast<size_t>(rows_), static_cast<size_t>(width),
        "generalized decoded block"
    ));
    std::vector<int> observed;
    missing_calls_ += reader_->decode_block_into(
        variant_start_ + start, variant_start_ + stop,
        false, genotype.data(), observed,
        affine_mean_.data() + static_cast<size_t>(start),
        affine_inverse_scale_.data() + static_cast<size_t>(start)
    );
    observed_variant_visits_ += width;
    ++observed_block_reads_;
    decode_wall_seconds_ += generalized_elapsed_seconds(wall);
    decode_cpu_seconds_ += std::max(
        0.0, process_cpu_seconds_now() - cpu
    );
}

void GeneralizedGxELDScoreDirectContext::read_packed_block(
    int start, int stop, MailmanPackedBlock& packed
) {
    const auto wall = std::chrono::steady_clock::now();
    const double cpu = process_cpu_seconds_now();
    read_block_mailman_mean_memory(
        reader_->bed_base_, reader_->bed_size_, reader_->n_total_,
        reader_->bytes_per_snp_, variant_start_ + start,
        variant_start_ + stop, reader_->rows_,
        reader_->ddof_, packed
    );
    if (packed.N != rows_ || packed.L != stop - start) {
        throw std::runtime_error(
            "Generalized packed decoder returned an inconsistent block"
        );
    }
    for (int observed : packed.observed) {
        missing_calls_ += static_cast<int64_t>(rows_ - observed);
    }
    for (int variant = 0; variant < packed.L; ++variant) {
        const size_t local = static_cast<size_t>(variant);
        const size_t global = static_cast<size_t>(start + variant);
        const int observed = packed.observed[local];
        // Mailman retains the compact-code mean. Recover its exact integer
        // sum, then seal the canonical BIM A1 mean just as the dense decoder
        // does. Retained sample counts are far below the exact-integer range
        // of FP64.
        const int64_t compact_sum = observed > 0
            ? static_cast<int64_t>(std::llround(
                packed.mean[local] * static_cast<double>(observed)
            ))
            : 0;
        affine_mean_[global] = observed > 0
            ? static_cast<double>(2LL * observed - compact_sum)
                / static_cast<double>(observed)
            : 0.0;
        affine_inverse_scale_[global] = packed.inv_std[local];
    }
    observed_variant_visits_ += stop - start;
    ++observed_block_reads_;
    decode_wall_seconds_ += generalized_elapsed_seconds(wall);
    decode_cpu_seconds_ += std::max(
        0.0, process_cpu_seconds_now() - cpu
    );
}

void GeneralizedGxELDScoreDirectContext::packed_source_product(
    const MailmanPackedBlock& packed,
    const std::vector<double>& rhs,
    int columns,
    std::vector<double>& output
) const {
    const int width = packed.L;
    if (packed.N != rows_ || columns <= 0 ||
        rhs.size() != checked_mul(
            static_cast<size_t>(width), static_cast<size_t>(columns),
            "generalized packed source RHS"
        )) {
        throw std::runtime_error(
            "Generalized packed source product is mis-sized"
        );
    }
    std::vector<double> weights(checked_mul(
        static_cast<size_t>(width), static_cast<size_t>(columns),
        "generalized packed source weights"
    ));
    std::vector<double> mean_correction(
        static_cast<size_t>(columns), 0.0
    );
    for (int variant = 0; variant < width; ++variant) {
        const double inverse = packed.inv_std[static_cast<size_t>(variant)];
        const double mean = packed.mean[static_cast<size_t>(variant)];
        for (int column = 0; column < columns; ++column) {
            const double value = inverse * rhs[
                static_cast<size_t>(column) * static_cast<size_t>(width)
                + static_cast<size_t>(variant)
            ];
            weights[
                static_cast<size_t>(variant) * static_cast<size_t>(columns)
                + static_cast<size_t>(column)
            ] = value;
            mean_correction[static_cast<size_t>(column)] += mean * value;
        }
    }
    output.assign(checked_mul(
        static_cast<size_t>(rows_), static_cast<size_t>(columns),
        "generalized packed source output"
    ), 0.0);
    const int qpanel = summit::mailman::qpanel_width<double>(
        packed.table_size, columns, packed.segment_size
    );
    for (int q0 = 0; q0 < columns; q0 += qpanel) {
        const int qwidth = std::min(qpanel, columns - q0);
        {
            const size_t work_elements = checked_mul(
                static_cast<size_t>(packed.table_size),
                static_cast<size_t>(qwidth),
                "generalized packed source lookup table"
            );
            std::vector<double> work(work_elements, 0.0);
            for (int64_t segment = 0; segment < packed.n_segments; ++segment) {
                const int base = static_cast<int>(
                    segment * static_cast<int64_t>(packed.segment_size)
                );
                const int actual = std::min(
                    packed.segment_size, width - base
                );
                if (packed.use_u16) {
                    summit::mailman::post_multiply_colmajor_subset(
                        packed.packed16.data()
                            + static_cast<size_t>(segment)
                                * static_cast<size_t>(rows_),
                        actual, 0, rows_, qwidth,
                        weights.data()
                            + static_cast<size_t>(base)
                                * static_cast<size_t>(columns)
                            + static_cast<size_t>(q0),
                        columns,
                        output.data()
                            + static_cast<size_t>(q0)
                                * static_cast<size_t>(rows_),
                        rows_, work.data()
                    );
                } else {
                    summit::mailman::post_multiply_colmajor_subset(
                        packed.packed32.data()
                            + static_cast<size_t>(segment)
                                * static_cast<size_t>(rows_),
                        actual, 0, rows_, qwidth,
                        weights.data()
                            + static_cast<size_t>(base)
                                * static_cast<size_t>(columns)
                            + static_cast<size_t>(q0),
                        columns,
                        output.data()
                            + static_cast<size_t>(q0)
                                * static_cast<size_t>(rows_),
                        rows_, work.data()
                    );
                }
            }
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
    for (int column = 0; column < columns; ++column) {
        double* destination = output.data()
            + static_cast<size_t>(column) * static_cast<size_t>(rows_);
        const double correction = mean_correction[static_cast<size_t>(column)];
        for (int row = 0; row < rows_; ++row) {
            destination[row] = correction - destination[row];
        }
        for (int variant = 0; variant < width; ++variant) {
            const double missing_correction = packed.mean[
                static_cast<size_t>(variant)
            ] * weights[
                static_cast<size_t>(variant) * static_cast<size_t>(columns)
                + static_cast<size_t>(column)
            ];
            for (int missing_row : packed.missing_rows[
                    static_cast<size_t>(variant)]) {
                destination[missing_row] -= missing_correction;
            }
        }
    }
}

void GeneralizedGxELDScoreDirectContext::packed_target_product(
    const MailmanPackedBlock& packed,
    const double* rhs,
    int columns,
    std::vector<double>& output
) const {
    const int width = packed.L;
    if (packed.N != rows_ || columns <= 0 || rhs == nullptr) {
        throw std::runtime_error(
            "Generalized packed target product is mis-sized"
        );
    }
    output.assign(checked_mul(
        static_cast<size_t>(width), static_cast<size_t>(columns),
        "generalized packed target output"
    ), 0.0);
    const int qpanel = summit::mailman::qpanel_width<double>(
        packed.table_size, columns, packed.segment_size
    );
    for (int q0 = 0; q0 < columns; q0 += qpanel) {
        const int qwidth = std::min(qpanel, columns - q0);
        std::vector<double> rhs_sums(static_cast<size_t>(qwidth), 0.0);
        for (int local_column = 0; local_column < qwidth; ++local_column) {
            long double total = 0.0L;
            const double* column = rhs
                + static_cast<size_t>(q0 + local_column)
                    * static_cast<size_t>(rows_);
            for (int row = 0; row < rows_; ++row) total += column[row];
            rhs_sums[static_cast<size_t>(local_column)] =
                static_cast<double>(total);
        }
        const auto rhs_value = [&](int row, int local_column) {
            return rhs[
                static_cast<size_t>(q0 + local_column)
                    * static_cast<size_t>(rows_)
                + static_cast<size_t>(row)
            ];
        };
#ifdef _OPENMP
#pragma omp parallel num_threads(threads_)
#endif
        {
            const size_t table_elements = checked_mul(
                static_cast<size_t>(packed.table_size),
                static_cast<size_t>(qwidth),
                "generalized packed target lookup table"
            );
            const size_t segment_elements = checked_mul(
                static_cast<size_t>(packed.segment_size),
                static_cast<size_t>(qwidth),
                "generalized packed target segment"
            );
            std::vector<double> work(table_elements, 0.0);
            std::vector<double> raw(segment_elements, 0.0);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int64_t segment = 0; segment < packed.n_segments; ++segment) {
                const int base = static_cast<int>(
                    segment * static_cast<int64_t>(packed.segment_size)
                );
                const int actual = std::min(
                    packed.segment_size, width - base
                );
                if (packed.use_u16) {
                    summit::mailman::pre_multiply_generated(
                        packed.packed16.data()
                            + static_cast<size_t>(segment)
                                * static_cast<size_t>(rows_),
                        actual, rows_, qwidth, rhs_value,
                        raw.data(), work.data()
                    );
                } else {
                    summit::mailman::pre_multiply_generated(
                        packed.packed32.data()
                            + static_cast<size_t>(segment)
                                * static_cast<size_t>(rows_),
                        actual, rows_, qwidth, rhs_value,
                        raw.data(), work.data()
                    );
                }
                for (int local_variant = 0; local_variant < actual;
                     ++local_variant) {
                    const int variant = base + local_variant;
                    const double mean = packed.mean[
                        static_cast<size_t>(variant)
                    ];
                    const double inverse = packed.inv_std[
                        static_cast<size_t>(variant)
                    ];
                    for (int local_column = 0; local_column < qwidth;
                         ++local_column) {
                        long double missing_rhs = 0.0L;
                        for (int missing_row : packed.missing_rows[
                                static_cast<size_t>(variant)]) {
                            missing_rhs += rhs_value(
                                missing_row, local_column
                            );
                        }
                        output[
                            static_cast<size_t>(q0 + local_column)
                                * static_cast<size_t>(width)
                            + static_cast<size_t>(variant)
                        ] = inverse * (
                            mean * rhs_sums[
                                static_cast<size_t>(local_column)
                            ] - raw[
                                static_cast<size_t>(local_variant)
                                    * static_cast<size_t>(qwidth)
                                + static_cast<size_t>(local_column)
                            ] - mean * static_cast<double>(missing_rhs)
                        );
                    }
                }
            }
        }
    }
}

void GeneralizedGxELDScoreDirectContext::singleton_block_order(
    int start, int stop, std::vector<int>& order, std::vector<int>& offsets
) const {
    // Stable counting sort of the block's variants by their single nonzero
    // annotation: order[offsets[k] .. offsets[k+1]) lists annotation k's
    // variants in decoded order.
    const int width = stop - start;
    offsets.assign(static_cast<size_t>(annotations_count_) + 1U, 0);
    for (int variant = 0; variant < width; ++variant) {
        ++offsets[static_cast<size_t>(singleton_annotation_index_[
            static_cast<size_t>(start + variant)]) + 1U];
    }
    for (int annotation = 0; annotation < annotations_count_; ++annotation) {
        offsets[static_cast<size_t>(annotation) + 1U] +=
            offsets[static_cast<size_t>(annotation)];
    }
    order.resize(static_cast<size_t>(width));
    std::vector<int> next(offsets.begin(), offsets.end() - 1);
    for (int variant = 0; variant < width; ++variant) {
        const int annotation = singleton_annotation_index_[
            static_cast<size_t>(start + variant)];
        order[static_cast<size_t>(
            next[static_cast<size_t>(annotation)]++)] = variant;
    }
}

// The end of the pass-1 block that starts at `start`. With third moments,
// blocks also end where the variant layer's partition does.
int GeneralizedGxELDScoreDirectContext::pass1_block_stop(
    int start, int64_t& partition
) const {
    int stop = std::min(variants_, start + variant_block_width_);
    if (!third_moments_) return stop;
    partition = variant_partition_ids_[static_cast<size_t>(start)];
    for (int index = start + 1; index < stop; ++index) {
        if (variant_partition_ids_[static_cast<size_t>(index)] != partition) {
            return index;
        }
    }
    return stop;
}

bool GeneralizedGxELDScoreDirectContext::ends_partition(
    int stop, int64_t partition
) const {
    return stop == variants_
        || variant_partition_ids_[static_cast<size_t>(stop)] != partition;
}

void GeneralizedGxELDScoreDirectContext::execute_device_pass1() {
    const size_t variants = static_cast<size_t>(variants_);
    const size_t probes = static_cast<size_t>(probes_);
    device_squared_norm_.assign(variants, 0.0);
    {
        nb::gil_scoped_acquire gil;
        device_engine_.attr("begin")(
            reader_->n_total_, device_view(affine_mean_.data(), {variants}),
            device_view(affine_inverse_scale_.data(), {variants}),
            device_view(device_squared_norm_.data(), {variants})
        );
    }
    const auto take_sources = [&](double* destination) {
        nb::gil_scoped_acquire gil;
        device_engine_.attr("take_sources")(device_view(
            destination, {static_cast<size_t>(annotations_count_), probes,
                          static_cast<size_t>(rows_)}
        ));
    };
    std::vector<int8_t> signs;
    int partition_start = 0;
    for (int start = 0, stop = 0; start < variants_; start = stop) {
        int64_t partition = -1;
        stop = pass1_block_stop(start, partition);
        const int width = stop - start;
        const int64_t block = start / variant_block_width_;
        check_cancelled();
        set_progress(
            ProgressPhase::pass1, ProgressSubphase::source_sketch,
            block, block, start, stop, 0, 1
        );
        signs.resize(static_cast<size_t>(width) * probes);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
        for (int variant = 0; variant < width; ++variant) {
            for (int probe = 0; probe < probes_; ++probe) {
                signs[static_cast<size_t>(variant) * probes
                      + static_cast<size_t>(probe)] = static_cast<int8_t>(
                    generalized_global_probe_sign(
                        root_seed_, static_cast<uint64_t>(start + variant),
                        static_cast<uint64_t>(probe_offset_ + probe),
                        namespace_key_
                    )
                );
            }
        }
        {
            nb::gil_scoped_acquire gil;
            device_engine_.attr("source")(
                start, stop,
                device_view(signs.data(), {static_cast<size_t>(width), probes})
            );
        }
        observed_variant_visits_ += width;
        ++observed_block_reads_;
        if (third_moments_ && ends_partition(stop, partition)) {
            take_sources(partition_sources_.data());
            add_partition_traces(
                partition_start, stop - partition_start,
                device_squared_norm_.data() + partition_start, partition
            );
            finish_third_moment_partition(partition);
            partition_start = stop;
        }
        set_progress(
            ProgressPhase::pass1, ProgressSubphase::source_sketch,
            block + 1, block, start, stop, 1, 1
        );
    }
    if (!third_moments_) take_sources(base_sources_.data());
}

void GeneralizedGxELDScoreDirectContext::execute_pass1() {
    if (state_ != State::constructed) {
        throw std::runtime_error("Invalid generalized pass-1 transition");
    }
    state_ = State::pass1_running;
    ++observed_passes_;
    if (device_engine_.is_valid()) {
        execute_device_pass1();
        finish_pass1();
        return;
    }
    GeneralizedUninitializedDoubleBuffer genotype;
    MailmanPackedBlock packed;
    std::vector<double> probes;
    std::vector<double> rhs;
    std::vector<double> contribution;
    std::vector<int> singleton_variants;
    std::vector<int> singleton_offsets;
    GeneralizedUninitializedDoubleBuffer singleton_genotype;
    std::vector<double> singleton_rhs;
    std::unique_ptr<NativeGemmOutputAllocation> dense_contribution;
    genotype.reserve(checked_mul(
        static_cast<size_t>(rows_),
        static_cast<size_t>(std::min(variants_, variant_block_width_)),
        "generalized pass-1 genotype arena"
    ));
    probes.reserve(checked_mul(
        static_cast<size_t>(std::min(variants_, variant_block_width_)),
        static_cast<size_t>(source_probe_tile_width_),
        "generalized pass-1 probe arena"
    ));
    rhs.reserve(checked_mul(
        probes.capacity(),
        static_cast<size_t>(source_annotation_batch_width_),
        "generalized pass-1 batched RHS arena"
    ));
    contribution.reserve(checked_mul(
        checked_mul(
            static_cast<size_t>(rows_),
            static_cast<size_t>(source_probe_tile_width_),
            "generalized pass-1 output arena"
        ),
        static_cast<size_t>(source_annotation_batch_width_),
        "generalized pass-1 output arena"
    ));
    const int64_t source_tiles =
        (static_cast<int64_t>(probes_) + source_probe_tile_width_ - 1) /
        source_probe_tile_width_;
    const int64_t units_per_block = source_tiles * annotations_count_;
    // With third moments, blocks end at partition boundaries and the
    // sketches of the current partition accumulate apart from base_sources_.
    double* const source_sums = third_moments_
        ? partition_sources_.data() : base_sources_.data();
    for (int start = 0, stop = 0; start < variants_; start = stop) {
        int64_t partition = -1;
        stop = pass1_block_stop(start, partition);
        const int width = stop - start;
        const int64_t block = start / variant_block_width_;
        check_cancelled();
        set_progress(
            ProgressPhase::pass1, ProgressSubphase::decode,
            block, block, start, stop, 0, units_per_block
        );
        if (dense_blas_hybrid_) {
            decode_block(start, stop, genotype);
        } else {
            read_packed_block(start, stop, packed);
        }
        // Single-annotation rows: group the block's variants by annotation
        // once per block (stable, so each group keeps decoded order). Every
        // probe tile then multiplies contiguous column slices.
        const double* sorted_genotype = nullptr;
        bool sorted_is_decoded = false;
        const auto permute_singleton_block = [&]() {
            if (sorted_is_decoded) {
                sorted_genotype = genotype.data();
                return;
            }
            singleton_genotype.resize(checked_mul(
                static_cast<size_t>(rows_), static_cast<size_t>(width),
                "generalized singleton annotation genotype"
            ));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
            for (int position = 0; position < width; ++position) {
                std::memcpy(
                    singleton_genotype.data()
                        + static_cast<size_t>(position)
                            * static_cast<size_t>(rows_),
                    genotype.data()
                        + static_cast<size_t>(singleton_variants[
                              static_cast<size_t>(position)])
                            * static_cast<size_t>(rows_),
                    static_cast<size_t>(rows_) * sizeof(double)
                );
            }
            sorted_genotype = singleton_genotype.data();
        };
        if (dense_blas_hybrid_ && singleton_annotation_rows_) {
            const auto copy_wall = std::chrono::steady_clock::now();
            const double copy_cpu = process_cpu_seconds_now();
            singleton_block_order(
                start, stop, singleton_variants, singleton_offsets
            );
            sorted_is_decoded = true;
            for (int position = 0; position < width; ++position) {
                sorted_is_decoded = sorted_is_decoded
                    && singleton_variants[static_cast<size_t>(position)]
                        == position;
            }
            permute_singleton_block();
            rhs_wall_seconds_ += generalized_elapsed_seconds(copy_wall);
            rhs_cpu_seconds_ += std::max(
                0.0, process_cpu_seconds_now() - copy_cpu
            );
        }
        set_progress(
            ProgressPhase::pass1, ProgressSubphase::source_sketch,
            block, block, start, stop, 0, units_per_block
        );
        int64_t completed_units = 0;
        for (int probe_start = 0; probe_start < probes_;
             probe_start += source_probe_tile_width_) {
            const int probe_stop = std::min(
                probes_, probe_start + source_probe_tile_width_
            );
            const int probe_width = probe_stop - probe_start;
            const auto probe_wall = std::chrono::steady_clock::now();
            const double probe_cpu = process_cpu_seconds_now();
            probes.resize(checked_mul(
                static_cast<size_t>(width),
                static_cast<size_t>(probe_width),
                "generalized source probes"
            ));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
            for (int probe = 0; probe < probe_width; ++probe) {
                for (int variant = 0; variant < width; ++variant) {
                    probes[
                        static_cast<size_t>(probe)
                            * static_cast<size_t>(width)
                        + static_cast<size_t>(variant)
                    ] = generalized_global_probe_sign(
                        root_seed_, static_cast<uint64_t>(start + variant),
                        static_cast<uint64_t>(
                            probe_offset_ + probe_start + probe
                        ),
                        namespace_key_
                    );
                }
            }
            rhs_wall_seconds_ += generalized_elapsed_seconds(probe_wall);
            rhs_cpu_seconds_ += std::max(
                0.0, process_cpu_seconds_now() - probe_cpu
            );
            if (dense_blas_hybrid_ && singleton_annotation_rows_) {
                for (int annotation = 0;
                     annotation < annotations_count_; ++annotation) {
                    const int first_position = singleton_offsets[
                        static_cast<size_t>(annotation)
                    ];
                    const int singleton_width = singleton_offsets[
                        static_cast<size_t>(annotation + 1)
                    ] - first_position;
                    if (singleton_width == 0) {
                        ++completed_units;
                        set_progress_units(
                            completed_units, units_per_block
                        );
                        check_cancelled();
                        continue;
                    }
                    const double* singleton_genotype_data = sorted_genotype
                        + static_cast<size_t>(first_position)
                            * static_cast<size_t>(rows_);
                    singleton_rhs.resize(checked_mul(
                        static_cast<size_t>(singleton_width),
                        static_cast<size_t>(probe_width),
                        "generalized singleton annotation RHS"
                    ));
                    const auto rhs_wall = std::chrono::steady_clock::now();
                    const double rhs_cpu = process_cpu_seconds_now();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
                    for (int position = 0; position < singleton_width;
                         ++position) {
                        const int variant = singleton_variants[
                            static_cast<size_t>(first_position + position)
                        ];
                        const double weight = sqrt_annotation_values_[
                            static_cast<size_t>(start + variant)
                                * static_cast<size_t>(annotations_count_)
                            + static_cast<size_t>(annotation)
                        ];
                        for (int probe = 0; probe < probe_width; ++probe) {
                            singleton_rhs[
                                static_cast<size_t>(probe)
                                    * static_cast<size_t>(singleton_width)
                                + static_cast<size_t>(position)
                            ] = weight * probes[
                                static_cast<size_t>(probe)
                                    * static_cast<size_t>(width)
                                + static_cast<size_t>(variant)
                            ];
                        }
                    }
                    rhs_wall_seconds_ +=
                        generalized_elapsed_seconds(rhs_wall);
                    rhs_cpu_seconds_ += std::max(
                        0.0, process_cpu_seconds_now() - rhs_cpu
                    );

                    NativeGemmOutputTelemetryScope output_scope;
                    const size_t logical_elements = checked_mul(
                        static_cast<size_t>(rows_),
                        static_cast<size_t>(probe_width),
                        "generalized singleton source output"
                    );
                    const size_t logical_bytes = checked_mul(
                        logical_elements, sizeof(double),
                        "generalized singleton source output bytes"
                    );
                    const size_t capacity_bytes = checked_mul(
                        checked_mul(
                            static_cast<size_t>(rows_),
                            static_cast<size_t>(source_probe_tile_width_),
                            "generalized singleton source capacity"
                        ),
                        sizeof(double),
                        "generalized singleton source capacity bytes"
                    );
                    if (dense_contribution == nullptr) {
                        dense_contribution =
                            std::make_unique<NativeGemmOutputAllocation>(
                                static_cast<size_t>(rows_),
                                static_cast<size_t>(probe_width),
                                "column_major", logical_bytes,
                                output_scope.request(),
                                output_scope.evidence(), capacity_bytes
                            );
                    } else {
                        dense_contribution->reuse_for_call(
                            static_cast<size_t>(rows_),
                            static_cast<size_t>(probe_width),
                            "column_major", logical_bytes,
                            output_scope.request(), output_scope.evidence()
                        );
                    }
                    double* contribution_data = dense_contribution->data();
                    output_scope.register_output(
                        contribution_data, logical_bytes, CblasColMajor
                    );
                    GemmIntegrityResolution resolution;
                    const auto product_wall =
                        std::chrono::steady_clock::now();
                    const double product_cpu = process_cpu_seconds_now();
                    try {
                        (void)dgemm_nn_partitioned_rows(
                            rows_, probe_width, singleton_width,
                            singleton_genotype_data, rows_,
                            singleton_rhs.data(), singleton_width,
                            contribution_data, rows_, threads_, 1.0, 0.0,
                            &resolution
                        );
                    } catch (const RetryableGemmInputMutation&) {
                        ++retry_count_;
                        if (sorted_is_decoded) {
                            decode_block(start, stop, genotype);
                        }
                        permute_singleton_block();
                        singleton_genotype_data = sorted_genotype
                            + static_cast<size_t>(first_position)
                                * static_cast<size_t>(rows_);
                        dgemm_nn_tiled(
                            rows_, probe_width, singleton_width,
                            singleton_genotype_data, rows_,
                            singleton_rhs.data(), singleton_width,
                            contribution_data, rows_, threads_
                        );
                        ++fallback_count_;
                    }
                    const double product_wall_seconds =
                        generalized_elapsed_seconds(product_wall);
                    const double product_cpu_seconds = std::max(
                        0.0, process_cpu_seconds_now() - product_cpu
                    );
                    source_nn_wall_seconds_ += product_wall_seconds;
                    source_nn_cpu_seconds_ += product_cpu_seconds;
                    record_gemm_shape(
                        "pass1_source_nn_singleton", false,
                        rows_, probe_width, singleton_width,
                        product_wall_seconds, product_cpu_seconds
                    );
                    record_integrity_resolution(resolution);
                    dense_contribution->verify_after_repair();
                    const auto audit_wall =
                        std::chrono::steady_clock::now();
                    const double audit_cpu = process_cpu_seconds_now();
                    audit_nn_product(
                        singleton_genotype_data, rows_, singleton_width,
                        singleton_rhs.data(), probe_width,
                        contribution_data,
                        static_cast<int>(source_nn_calls_)
                    );
                    const double audit_wall_seconds =
                        generalized_elapsed_seconds(audit_wall);
                    const double audit_cpu_seconds = std::max(
                        0.0, process_cpu_seconds_now() - audit_cpu
                    );
                    independent_audit_wall_seconds_ += audit_wall_seconds;
                    independent_audit_cpu_seconds_ += audit_cpu_seconds;
                    source_independent_audit_wall_seconds_ +=
                        audit_wall_seconds;
                    source_independent_audit_cpu_seconds_ +=
                        audit_cpu_seconds;
                    ++gemm_output_numa_call_count_;
                    if (gemm_output_numa_evidence_.size() < 64U) {
                        gemm_output_numa_evidence_.push_back(
                            output_scope.evidence()
                        );
                    }
                    output_scope.complete();
                    ++source_nn_calls_;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
                    for (int probe = 0; probe < probe_width; ++probe) {
                        for (int row = 0; row < rows_; ++row) {
                            source_sums[base_index(
                                annotation, row, probe_start + probe
                            )] += contribution_data[
                                static_cast<size_t>(probe)
                                    * static_cast<size_t>(rows_)
                                + static_cast<size_t>(row)
                            ];
                        }
                    }
                    ++completed_units;
                    set_progress_units(completed_units, units_per_block);
                    check_cancelled();
                }
                continue;
            }
            for (int annotation_start = 0;
                 annotation_start < annotations_count_;
                 annotation_start += source_annotation_batch_width_) {
                const int annotation_stop = std::min(
                    annotations_count_,
                    annotation_start + source_annotation_batch_width_
                );
                const int annotation_width =
                    annotation_stop - annotation_start;
                const int rhs_columns = annotation_width * probe_width;
                rhs.resize(checked_mul(
                    static_cast<size_t>(width),
                    static_cast<size_t>(rhs_columns),
                    "generalized batched source RHS"
                ));
                if (!dense_blas_hybrid_) {
                    contribution.resize(checked_mul(
                        static_cast<size_t>(rows_),
                        static_cast<size_t>(rhs_columns),
                        "generalized batched source contribution"
                    ));
                }
                const auto rhs_wall = std::chrono::steady_clock::now();
                const double rhs_cpu = process_cpu_seconds_now();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
                for (int column = 0; column < rhs_columns; ++column) {
                    const int local_annotation = column / probe_width;
                    const int probe = column % probe_width;
                    const int annotation =
                        annotation_start + local_annotation;
                    for (int variant = 0; variant < width; ++variant) {
                        rhs[
                            static_cast<size_t>(column)
                                * static_cast<size_t>(width)
                            + static_cast<size_t>(variant)
                        ] = sqrt_annotation_values_[
                            static_cast<size_t>(start + variant)
                                * static_cast<size_t>(annotations_count_)
                            + static_cast<size_t>(annotation)
                        ] * probes[
                            static_cast<size_t>(probe)
                                * static_cast<size_t>(width)
                            + static_cast<size_t>(variant)
                        ];
                    }
                }
                rhs_wall_seconds_ += generalized_elapsed_seconds(rhs_wall);
                rhs_cpu_seconds_ += std::max(
                    0.0, process_cpu_seconds_now() - rhs_cpu
                );
                double* contribution_data = contribution.data();
                if (dense_blas_hybrid_) {
                    NativeGemmOutputTelemetryScope output_scope;
                    const size_t logical_elements = checked_mul(
                        static_cast<size_t>(rows_),
                        static_cast<size_t>(rhs_columns),
                        "generalized source logical output"
                    );
                    const size_t logical_bytes = checked_mul(
                        logical_elements, sizeof(double),
                        "generalized source logical output bytes"
                    );
                    const size_t capacity_elements = checked_mul(
                        checked_mul(
                            static_cast<size_t>(rows_),
                            static_cast<size_t>(source_probe_tile_width_),
                            "generalized source output capacity"
                        ),
                        static_cast<size_t>(
                            source_annotation_batch_width_
                        ),
                        "generalized source output capacity"
                    );
                    const size_t capacity_bytes = checked_mul(
                        capacity_elements,
                        sizeof(double),
                        "generalized source output capacity bytes"
                    );
                    if (dense_contribution == nullptr) {
                        dense_contribution =
                            std::make_unique<NativeGemmOutputAllocation>(
                                static_cast<size_t>(rows_),
                                static_cast<size_t>(rhs_columns),
                                "column_major", logical_bytes,
                                output_scope.request(),
                                output_scope.evidence(), capacity_bytes
                            );
                    } else {
                        dense_contribution->reuse_for_call(
                            static_cast<size_t>(rows_),
                            static_cast<size_t>(rhs_columns),
                            "column_major", logical_bytes,
                            output_scope.request(), output_scope.evidence()
                        );
                    }
                    contribution_data = dense_contribution->data();
                    output_scope.register_output(
                        contribution_data, logical_bytes, CblasColMajor
                    );
                    GemmIntegrityResolution resolution;
                    const auto product_wall = std::chrono::steady_clock::now();
                    const double product_cpu = process_cpu_seconds_now();
                    try {
                        (void)dgemm_nn_partitioned_rows(
                            rows_, rhs_columns, width,
                            genotype.data(), rows_, rhs.data(), width,
                            contribution_data, rows_, threads_, 1.0, 0.0,
                            &resolution
                        );
                    } catch (const RetryableGemmInputMutation&) {
                        ++retry_count_;
                        dgemm_nn_tiled(
                            rows_, rhs_columns, width,
                            genotype.data(), rows_, rhs.data(), width,
                            contribution_data, rows_, threads_
                        );
                        ++fallback_count_;
                    }
                    const double product_wall_seconds =
                        generalized_elapsed_seconds(product_wall);
                    const double product_cpu_seconds = std::max(
                        0.0, process_cpu_seconds_now() - product_cpu
                    );
                    source_nn_wall_seconds_ += product_wall_seconds;
                    source_nn_cpu_seconds_ += product_cpu_seconds;
                    record_gemm_shape(
                        "pass1_source_nn", false,
                        rows_, rhs_columns, width,
                        product_wall_seconds, product_cpu_seconds
                    );
                    record_integrity_resolution(resolution);
                    dense_contribution->verify_after_repair();
                    const auto audit_wall = std::chrono::steady_clock::now();
                    const double audit_cpu = process_cpu_seconds_now();
                    audit_nn_product(
                        genotype.data(), rows_, width, rhs.data(),
                        rhs_columns, contribution_data,
                        static_cast<int>(source_nn_calls_)
                    );
                    const double audit_wall_seconds =
                        generalized_elapsed_seconds(audit_wall);
                    const double audit_cpu_seconds = std::max(
                        0.0, process_cpu_seconds_now() - audit_cpu
                    );
                    independent_audit_wall_seconds_ += audit_wall_seconds;
                    independent_audit_cpu_seconds_ += audit_cpu_seconds;
                    source_independent_audit_wall_seconds_ +=
                        audit_wall_seconds;
                    source_independent_audit_cpu_seconds_ +=
                        audit_cpu_seconds;
                    ++gemm_output_numa_call_count_;
                    if (gemm_output_numa_evidence_.size() < 64U) {
                        gemm_output_numa_evidence_.push_back(
                            output_scope.evidence()
                        );
                    }
                    output_scope.complete();
                } else {
                    const auto product_wall = std::chrono::steady_clock::now();
                    const double product_cpu = process_cpu_seconds_now();
                    packed_source_product(
                        packed, rhs, rhs_columns, contribution
                    );
                    contribution_data = contribution.data();
                    const double product_wall_seconds =
                        generalized_elapsed_seconds(product_wall);
                    const double product_cpu_seconds = std::max(
                        0.0, process_cpu_seconds_now() - product_cpu
                    );
                    source_nn_wall_seconds_ += product_wall_seconds;
                    source_nn_cpu_seconds_ += product_cpu_seconds;
                    record_gemm_shape(
                        "pass1_source_packed", false,
                        rows_, rhs_columns, width,
                        product_wall_seconds, product_cpu_seconds
                    );
                }
                ++source_nn_calls_;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
                for (int column = 0; column < rhs_columns; ++column) {
                    const int local_annotation = column / probe_width;
                    const int probe = column % probe_width;
                    const int annotation =
                        annotation_start + local_annotation;
                    for (int row = 0; row < rows_; ++row) {
                        source_sums[base_index(
                            annotation, row, probe_start + probe
                        )] += contribution_data[
                            static_cast<size_t>(column)
                                * static_cast<size_t>(rows_)
                            + static_cast<size_t>(row)
                        ];
                    }
                }
                completed_units += annotation_width;
                set_progress_units(completed_units, units_per_block);
                check_cancelled();
            }
        }
        if (third_moments_) {
            accumulate_partition_traces(
                start, stop, dense_blas_hybrid_ ? &genotype : nullptr,
                dense_blas_hybrid_ ? nullptr : &packed, partition
            );
            if (ends_partition(stop, partition)) {
                finish_third_moment_partition(partition);
            }
        }
        set_progress(
            ProgressPhase::pass1, ProgressSubphase::source_sketch,
            block + 1, block, start, stop,
            units_per_block, units_per_block
        );
    }
    finish_pass1();
}

void GeneralizedGxELDScoreDirectContext::finish_pass1() {
    reader_->check_files_unchanged();
    if (observed_variant_visits_ != variants_) {
        throw std::runtime_error(
            "Generalized pass 1 did not visit every variant exactly once"
        );
    }
    if (third_moments_) {
        partition_sources_.clear();
        std::vector<double>().swap(partition_gram_);
        std::vector<double>().swap(partition_gram_product_);
        std::vector<double>().swap(partition_rotation_);
    }
}

// Adds tr(K_a) = sum_j A_ja x_j'x_j of the block's variants to partition's
// traces. Dense blocks give the squared norms directly. The packed decoder
// scales each completed column by its own standard deviation, so the
// squared norm is rows - ddof unless the column is constant (norm 0); the
// rare columns whose inverse scale is exactly 1 are decoded to tell.
void GeneralizedGxELDScoreDirectContext::accumulate_partition_traces(
    int start,
    int stop,
    const GeneralizedUninitializedDoubleBuffer* genotype,
    const MailmanPackedBlock* packed,
    int64_t partition
) {
    const int width = stop - start;
    std::vector<double> squared(static_cast<size_t>(width), 0.0);
    const auto squared_norm = [this](const double* column) {
        long double sum = 0.0L;
        for (int row = 0; row < rows_; ++row) {
            sum += static_cast<long double>(column[row])
                * static_cast<long double>(column[row]);
        }
        return static_cast<double>(sum);
    };
    if (genotype != nullptr) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
        for (int variant = 0; variant < width; ++variant) {
            squared[static_cast<size_t>(variant)] = squared_norm(
                genotype->data()
                + static_cast<size_t>(variant) * static_cast<size_t>(rows_)
            );
        }
    } else {
        const double completed = static_cast<double>(rows_ - reader_->ddof_);
        std::vector<double> column(static_cast<size_t>(rows_));
        std::vector<int> observed;
        double mean = 0.0;
        double inverse_scale = 0.0;
        for (int variant = 0; variant < width; ++variant) {
            if (packed->inv_std[static_cast<size_t>(variant)] != 1.0) {
                squared[static_cast<size_t>(variant)] = completed;
                continue;
            }
            (void)reader_->decode_block_into(
                variant_start_ + start + variant,
                variant_start_ + start + variant + 1,
                false, column.data(), observed, &mean, &inverse_scale
            );
            squared[static_cast<size_t>(variant)] = squared_norm(column.data());
        }
    }
    add_partition_traces(start, width, squared.data(), partition);
}

void GeneralizedGxELDScoreDirectContext::add_partition_traces(
    int start, int width, const double* squared_norms, int64_t partition
) {
    double* traces = third_moment_trace_.data()
        + static_cast<size_t>(partition)
            * static_cast<size_t>(annotations_count_);
    for (int variant = 0; variant < width; ++variant) {
        const double* weights = annotation_values_.data()
            + static_cast<size_t>(start + variant)
                * static_cast<size_t>(annotations_count_);
        for (int annotation = 0; annotation < annotations_count_;
             ++annotation) {
            traces[annotation] +=
                weights[annotation] * squared_norms[variant];
        }
    }
}

// Ends partition h of pass 1: forms the Gram G = V^h'V^h of its sketches
// (KB x KB, column k*B + b), adds the sketches to base_sources_, and reduces
// G over distinct probes. With G~ equal to G less every entry whose two
// probes coincide (shared signs make those biased when annotations
// overlap),
//   tr(K_a K_b)     ~ sum_{p != q} G~_ab[p,q]^2 / (B (B-1)),
//   tr(K_a K_b K_c) ~ tr(G~_ab G~_bc G~_ca) / (B (B-1) (B-2)),
// each unbiased over the probes and symmetric in its annotations.
void GeneralizedGxELDScoreDirectContext::finish_third_moment_partition(
    int64_t partition
) {
    const auto wall = std::chrono::steady_clock::now();
    const double cpu = process_cpu_seconds_now();
    const int k = annotations_count_;
    const int b = probes_;
    const int width = k * b;
    const size_t square = static_cast<size_t>(width)
        * static_cast<size_t>(width);
    partition_gram_.resize(square);
    GemmIntegrityResolution resolution;
    (void)dgemm_tn_partitioned_columns(
        width, width, rows_, partition_sources_.data(), rows_,
        partition_sources_.data(), rows_, partition_gram_.data(), width,
        threads_, &resolution
    );
    record_gemm_shape(
        "pass1_third_moment_gram_tn", true, width, width, rows_,
        generalized_elapsed_seconds(wall),
        std::max(0.0, process_cpu_seconds_now() - cpu)
    );
    record_integrity_resolution(resolution);
    const int64_t elements = static_cast<int64_t>(partition_sources_.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
    for (int64_t index = 0; index < elements; ++index) {
        base_sources_[static_cast<size_t>(index)] +=
            partition_sources_[static_cast<size_t>(index)];
        partition_sources_[static_cast<size_t>(index)] = 0.0;
    }
    double* gram = partition_gram_.data();
    const auto at = [width](int row, int column) {
        return static_cast<size_t>(column) * static_cast<size_t>(width)
            + static_cast<size_t>(row);
    };
    for (int column = 0; column < width; ++column) {
        for (int row = 0; row <= column; ++row) {
            const double value = row % b == column % b
                ? 0.0 : 0.5 * (gram[at(row, column)] + gram[at(column, row)]);
            gram[at(row, column)] = value;
            gram[at(column, row)] = value;
        }
    }
    const double pairs = static_cast<double>(b) * static_cast<double>(b - 1);
    const double triples = pairs * static_cast<double>(b - 2);
    const size_t kk = static_cast<size_t>(k);
    double* square_out = third_moment_square_.data()
        + static_cast<size_t>(partition) * kk * kk;
    double* cubic_out = third_moment_cubic_.data()
        + static_cast<size_t>(partition) * kk * kk * kk;
    // Delete-one-probe terms. Same-probe entries are zero, so deleting probe s
    // removes from sum_pq G~_ab[p,q]^2 its row and column s, and from the
    // cubic trace the s-th diagonal entries of the three rotations of the
    // product (no term has two indices equal to s).
    const size_t bb = static_cast<size_t>(b);
    std::vector<long double> square_sum(kk * kk, 0.0L);
    std::vector<long double> square_line(bb * kk * kk, 0.0L);
    for (int left = 0; left < k; ++left) {
        for (int right = left; right < k; ++right) {
            long double sum = 0.0L;
            long double* line = square_line.data()
                + (static_cast<size_t>(left) * kk + right) * bb;
            for (int q = 0; q < b; ++q) {
                for (int p = 0; p < b; ++p) {
                    const long double value =
                        gram[at(left * b + p, right * b + q)];
                    const long double squared = value * value;
                    sum += squared;
                    line[p] += squared;
                    line[q] += squared;
                }
            }
            square_sum[static_cast<size_t>(left) * kk + right] = sum;
            square_sum[static_cast<size_t>(right) * kk + left] = sum;
            if (left != right) {
                std::copy(line, line + bb, square_line.data()
                    + (static_cast<size_t>(right) * kk + left) * bb);
            }
            const double estimate = static_cast<double>(sum) / pairs;
            square_out[static_cast<size_t>(left) * kk + right] = estimate;
            square_out[static_cast<size_t>(right) * kk + left] = estimate;
        }
    }
    const double* traces = third_moment_trace_.data()
        + static_cast<size_t>(partition) * kk;
    const double people = static_cast<double>(rows_);
    std::vector<double> chi(kk);
    for (size_t a = 0; a < kk; ++a) chi[a] = traces[a] / people;
    const double deleted_pairs = static_cast<double>(b - 1)
        * static_cast<double>(b - 2);
    const double deleted_triples = deleted_pairs * static_cast<double>(b - 3);
    partition_rotation_.resize(2U * bb * bb);
    double* rotation_bc = partition_rotation_.data();
    double* rotation_ca = rotation_bc + bb * bb;
    std::vector<long double> diagonal(bb);
    for (int first = 0; first < k; ++first) {
        for (int second = first; second < k; ++second) {
            // Row panel W = G~_{first,second} G~_{second, second..K-1}.
            const int panel_columns = (k - second) * b;
            partition_gram_product_.resize(
                static_cast<size_t>(b) * static_cast<size_t>(panel_columns)
            );
            double* panel = partition_gram_product_.data();
            dgemm_nn_tiled(
                b, panel_columns, b,
                gram + at(first * b, second * b), width,
                gram + at(second * b, second * b), width,
                panel, b, threads_
            );
            for (int third = second; third < k; ++third) {
                // tr(W_c G~_ca) = sum_{p,r} W_c[p,r] G~_ac[p,r]; the p-th
                // term is the p-th diagonal entry of G~_ab G~_bc G~_ca.
                long double sum = 0.0L;
                std::fill(diagonal.begin(), diagonal.end(), 0.0L);
                for (int r = 0; r < b; ++r) {
                    const double* panel_column = panel
                        + static_cast<size_t>((third - second) * b + r)
                            * static_cast<size_t>(b);
                    const double* gram_column = gram
                        + at(first * b, third * b + r);
                    for (int p = 0; p < b; ++p) {
                        const long double term =
                            static_cast<long double>(panel_column[p])
                            * static_cast<long double>(gram_column[p]);
                        sum += term;
                        diagonal[static_cast<size_t>(p)] += term;
                    }
                }
                // The other rotations: (G~_bc G~_ca) G~_ab and
                // (G~_ca G~_ab) G~_bc, their diagonals added to the first.
                dgemm_nn_tiled(
                    b, b, b, gram + at(second * b, third * b), width,
                    gram + at(third * b, first * b), width, rotation_bc, b,
                    threads_
                );
                dgemm_nn_tiled(
                    b, b, b, gram + at(third * b, first * b), width,
                    gram + at(first * b, second * b), width, rotation_ca, b,
                    threads_
                );
                for (int p = 0; p < b; ++p) {
                    // (R_bc G~_ab)[p,p] = sum_r R_bc[p,r] G~_ab[r,p] and
                    // (R_ca G~_bc)[p,p] = sum_r R_ca[p,r] G~_bc[r,p]; column p
                    // of each block is contiguous over r.
                    const double* ab_column = gram + at(first * b, second * b + p);
                    const double* bc_column = gram + at(second * b, third * b + p);
                    long double term = 0.0L;
                    for (int r = 0; r < b; ++r) {
                        const size_t entry = static_cast<size_t>(r) * bb
                            + static_cast<size_t>(p);
                        term += static_cast<long double>(rotation_bc[entry])
                                * static_cast<long double>(ab_column[r])
                            + static_cast<long double>(rotation_ca[entry])
                                * static_cast<long double>(bc_column[r]);
                    }
                    diagonal[static_cast<size_t>(p)] += term;
                }
                const double estimate = static_cast<double>(sum) / triples;
                const int index[3] = {first, second, third};
                static constexpr int orders[6][3] = {
                    {0, 1, 2}, {0, 2, 1}, {1, 0, 2},
                    {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
                };
                for (const auto& order : orders) {
                    cubic_out[
                        (static_cast<size_t>(index[order[0]]) * kk
                            + static_cast<size_t>(index[order[1]])) * kk
                        + static_cast<size_t>(index[order[2]])
                    ] = estimate;
                }
                // The partition's three-person sum without probe s, added to
                // the sums over partitions (every order of the triple).
                const size_t fa = static_cast<size_t>(first);
                const size_t fb = static_cast<size_t>(second);
                const size_t fc = static_cast<size_t>(third);
                // The distinct orders of the triple (fewer when annotations
                // repeat), so that each entry is added once.
                size_t targets[6];
                int target_count = 0;
                for (const auto& order : orders) {
                    const size_t target =
                        (static_cast<size_t>(index[order[0]]) * kk
                            + static_cast<size_t>(index[order[1]])) * kk
                        + static_cast<size_t>(index[order[2]]);
                    if (std::find(targets, targets + target_count, target)
                            == targets + target_count) {
                        targets[target_count++] = target;
                    }
                }
                for (size_t probe = 0; probe < bb; ++probe) {
                    const auto deleted_square = [&](size_t x, size_t y) {
                        return static_cast<double>(
                            square_sum[x * kk + y]
                            - square_line[(x * kk + y) * bb + probe]
                        ) / deleted_pairs;
                    };
                    const double cubic = static_cast<double>(
                        sum - diagonal[probe]) / deleted_triples;
                    const double value = cubic
                        - chi[fa] * deleted_square(fb, fc)
                        - chi[fb] * deleted_square(fc, fa)
                        - chi[fc] * deleted_square(fa, fb)
                        + 2.0 * people * chi[fa] * chi[fb] * chi[fc];
                    double* deleted_out = third_moment_deleted_.data()
                        + probe * kk * kk * kk;
                    for (int target = 0; target < target_count; ++target) {
                        deleted_out[targets[target]] += value;
                    }
                }
            }
        }
    }
    third_moment_wall_seconds_ += generalized_elapsed_seconds(wall);
    third_moment_cpu_seconds_ += std::max(
        0.0, process_cpu_seconds_now() - cpu
    );
}

void GeneralizedGxELDScoreDirectContext::seal_sources() {
    if (state_ != State::pass1_running || observed_passes_ != 1 ||
        observed_variant_visits_ != variants_) {
        throw std::runtime_error(
            "Generalized pass-1 barrier is not ready to seal"
        );
    }
    GeneralizedUninitializedDoubleBuffer weighted;
    weighted.resize(checked_mul(
        static_cast<size_t>(rows_), static_cast<size_t>(probes_),
        "generalized contextual weighted source"
    ));
    std::vector<double> coefficients(checked_mul(
        static_cast<size_t>(fixed_rank_), static_cast<size_t>(probes_),
        "generalized projection coefficients"
    ));
    std::vector<double> leakage(coefficients.size());
    fixed_coefficients_.assign(checked_mul(
        checked_mul(
            checked_mul(
                static_cast<size_t>(annotations_count_),
                static_cast<size_t>(probes_),
                "generalized barrier coefficients"
            ),
            static_cast<size_t>(q_), "generalized barrier coefficients"
        ),
        static_cast<size_t>(fixed_rank_), "generalized barrier coefficients"
    ), 0.0);
    const int64_t total_blocks = progress_total_blocks_.load(
        std::memory_order_relaxed
    );
    set_progress(
        ProgressPhase::barrier, ProgressSubphase::source_projection,
        total_blocks, -1, variants_, variants_, 0,
        static_cast<int64_t>(annotations_count_) * q_
    );
    const auto projection_wall = std::chrono::steady_clock::now();
    const double projection_cpu = process_cpu_seconds_now();
    for (int annotation = 0; annotation < annotations_count_; ++annotation) {
        for (int coordinate = 0; coordinate < q_; ++coordinate) {
            check_cancelled();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
            for (int probe = 0; probe < probes_; ++probe) {
                for (int row = 0; row < rows_; ++row) {
                    weighted[
                        static_cast<size_t>(probe)
                            * static_cast<size_t>(rows_)
                        + static_cast<size_t>(row)
                    ] = basis_[
                        static_cast<size_t>(coordinate)
                            * static_cast<size_t>(rows_)
                        + static_cast<size_t>(row)
                    ] * base_sources_[base_index(annotation, row, probe)];
                }
            }
            if (fixed_rank_ > 0) {
                GemmIntegrityResolution tn_resolution;
                const auto tn_wall = std::chrono::steady_clock::now();
                const double tn_cpu = process_cpu_seconds_now();
                (void)dgemm_tn_partitioned_columns(
                    fixed_rank_, probes_, rows_, fixed_.data(), rows_,
                    weighted.data(), rows_, coefficients.data(), fixed_rank_,
                    threads_, &tn_resolution
                );
                record_gemm_shape(
                    "barrier_projection_tn", true,
                    fixed_rank_, probes_, rows_,
                    generalized_elapsed_seconds(tn_wall),
                    std::max(0.0, process_cpu_seconds_now() - tn_cpu)
                );
                record_integrity_resolution(tn_resolution);
                // U^T D_c V_k, kept for the rank-R target correction at
                // column (k*B + b)*Q + c of an R-row matrix.
                for (int probe = 0; probe < probes_; ++probe) {
                    std::copy_n(
                        coefficients.data()
                            + static_cast<size_t>(probe)
                                * static_cast<size_t>(fixed_rank_),
                        fixed_rank_,
                        fixed_coefficients_.data()
                            + ((static_cast<size_t>(annotation)
                                    * static_cast<size_t>(probes_)
                                + static_cast<size_t>(probe))
                                   * static_cast<size_t>(q_)
                               + static_cast<size_t>(coordinate))
                                * static_cast<size_t>(fixed_rank_)
                    );
                }
                GemmIntegrityResolution nn_resolution;
                const auto nn_wall = std::chrono::steady_clock::now();
                const double nn_cpu = process_cpu_seconds_now();
                (void)dgemm_nn_partitioned_rows(
                    rows_, probes_, fixed_rank_, fixed_.data(), rows_,
                    coefficients.data(), fixed_rank_, weighted.data(), rows_,
                    threads_, -1.0, 1.0, &nn_resolution
                );
                record_gemm_shape(
                    "barrier_projection_nn", false,
                    rows_, probes_, fixed_rank_,
                    generalized_elapsed_seconds(nn_wall),
                    std::max(0.0, process_cpu_seconds_now() - nn_cpu)
                );
                record_integrity_resolution(nn_resolution);
                GemmIntegrityResolution leakage_resolution;
                const auto leakage_wall = std::chrono::steady_clock::now();
                const double leakage_cpu = process_cpu_seconds_now();
                (void)dgemm_tn_partitioned_columns(
                    fixed_rank_, probes_, rows_, fixed_.data(), rows_,
                    weighted.data(), rows_, leakage.data(), fixed_rank_,
                    threads_, &leakage_resolution
                );
                record_gemm_shape(
                    "barrier_projection_audit_tn", true,
                    fixed_rank_, probes_, rows_,
                    generalized_elapsed_seconds(leakage_wall),
                    std::max(0.0, process_cpu_seconds_now() - leakage_cpu)
                );
                record_integrity_resolution(leakage_resolution);
            }
            std::vector<long double> projected_squared_by_probe(
                static_cast<size_t>(probes_), 0.0L
            );
            int invalid_projected_source = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_) reduction(|:invalid_projected_source)
#endif
            for (int probe = 0; probe < probes_; ++probe) {
                long double probe_squared = 0.0L;
                for (int row = 0; row < rows_; ++row) {
                    const double value = weighted[
                        static_cast<size_t>(probe)
                            * static_cast<size_t>(rows_)
                        + static_cast<size_t>(row)
                    ];
                    invalid_projected_source |= !std::isfinite(value);
                    probe_squared += static_cast<long double>(value) * value;
                }
                if (retain_contextual_sources_) {
                    std::copy_n(
                        weighted.data()
                            + static_cast<size_t>(probe)
                                * static_cast<size_t>(rows_),
                        rows_,
                        contextual_sources_.data() + source_index(
                            annotation, coordinate, 0, probe
                        )
                    );
                }
                projected_squared_by_probe[static_cast<size_t>(probe)] =
                    probe_squared;
            }
            if (invalid_projected_source != 0) {
                throw std::runtime_error(
                    "Generalized contextual source is non-finite"
                );
            }
            long double projected_squared = 0.0L;
            for (long double value : projected_squared_by_probe) {
                projected_squared += value;
            }
            long double leakage_squared = 0.0L;
            for (double value : leakage) {
                maximum_projection_leakage_ = std::max(
                    maximum_projection_leakage_, std::abs(value)
                );
                leakage_squared += static_cast<long double>(value) * value;
            }
            maximum_relative_projection_leakage_ = std::max(
                maximum_relative_projection_leakage_,
                std::sqrt(static_cast<double>(leakage_squared)) /
                    std::max(
                        1.0,
                        std::sqrt(static_cast<double>(projected_squared))
                    )
            );
            set_progress_units(
                static_cast<int64_t>(annotation) * q_ + coordinate + 1,
                static_cast<int64_t>(annotations_count_) * q_
            );
        }
    }
    if (maximum_relative_projection_leakage_ > 2.0e-11) {
        throw std::runtime_error(
            "Generalized contextual projection leakage exceeds tolerance"
        );
    }
    projection_wall_seconds_ += generalized_elapsed_seconds(projection_wall);
    projection_cpu_seconds_ += std::max(
        0.0, process_cpu_seconds_now() - projection_cpu
    );

    // Same-person moments are formed exactly from the component-kernel
    // diagonals accumulated during pass 2.
    for (int variant = 0; variant < variants_; ++variant) {
        const double mean = affine_mean_[static_cast<size_t>(variant)];
        const double inverse =
            affine_inverse_scale_[static_cast<size_t>(variant)];
        if (!std::isfinite(mean) || !std::isfinite(inverse) ||
            inverse <= 0.0) {
            throw std::runtime_error(
                "Generalized genotype scale identity is non-finite"
            );
        }
    }
    state_ = State::sources_sealed;
    build_precomputed_rhs();
    std::vector<double>().swap(sqrt_annotation_values_);
    // Pass 2 forms its right-hand sides from the base sources unless they
    // were precomputed at this barrier.
    if (precompute_rhs_ && !retain_base_sources_ && !control_variate_) {
        base_sources_.clear();
    }
}

void GeneralizedGxELDScoreDirectContext::build_precomputed_rhs() {
    if (!precompute_rhs_) return;
    if (state_ != State::sources_sealed || precomputed_rhs_ != nullptr) {
        throw std::runtime_error(
            "Generalized RHS precomputation has an invalid lifecycle"
        );
    }
    const int family_count = families_;
    rhs_precomputed_columns_ = checked_blas_dim(
        checked_mul(
            checked_mul(
                static_cast<size_t>(annotations_count_),
                static_cast<size_t>(probes_),
                "generalized precomputed RHS columns"
            ),
            static_cast<size_t>(family_count),
            "generalized precomputed RHS columns"
        ),
        "generalized precomputed RHS columns"
    );
    const size_t elements = checked_mul(
        static_cast<size_t>(rows_),
        static_cast<size_t>(rhs_precomputed_columns_),
        "generalized precomputed RHS"
    );
    // The FP32 product keeps its precomputed right-hand side in FP32,
    // two values per double slot of the sealed mapping.
    const size_t value_bytes = target_fp32_ ? sizeof(float) : sizeof(double);
    rhs_precomputed_bytes_ = checked_mul(
        static_cast<uint64_t>(elements),
        static_cast<uint64_t>(value_bytes),
        "generalized precomputed RHS bytes"
    );
    if (rhs_precomputed_bytes_ > max_workspace_bytes_) {
        throw std::runtime_error(
            "Generalized precomputed RHS exceeds the native workspace limit"
        );
    }
    const int target_tiles =
        (probes_ + probe_tile_width_ - 1) / probe_tile_width_;
    set_progress(
        ProgressPhase::barrier, ProgressSubphase::rhs_precompute,
        progress_total_blocks_.load(std::memory_order_relaxed),
        -1, variants_, variants_, 0, target_tiles
    );
    const auto wall = std::chrono::steady_clock::now();
    const double cpu = process_cpu_seconds_now();
    auto mapping = std::make_unique<ReadOnlyDoubleMapping>(
        target_fp32_ ? (elements + 1U) / 2U : elements
    );
    // Tile-major layout: the columns of probe tile t start at
    // t*tile*K*F, and within a tile column (k, b_local, f) is
    // k*(b_w*F) + b_local*F + f, exactly as pass 2 forms them.
    for (int probe_start = 0; probe_start < probes_;
         probe_start += probe_tile_width_) {
        check_cancelled();
        const int probe_stop = std::min(
            probes_, probe_start + probe_tile_width_
        );
        const int probe_width = probe_stop - probe_start;
        const int columns_in_tile = checked_blas_dim(
            checked_mul(
                checked_mul(
                    static_cast<size_t>(annotations_count_),
                    static_cast<size_t>(probe_width),
                    "generalized precomputed RHS tile columns"
                ),
                static_cast<size_t>(family_count),
                "generalized precomputed RHS tile columns"
            ),
            "generalized precomputed RHS tile columns"
        );
        const size_t first_column = checked_mul(
            static_cast<size_t>(probe_start),
            checked_mul(
                static_cast<size_t>(annotations_count_),
                static_cast<size_t>(family_count),
                "generalized precomputed RHS tile offset"
            ),
            "generalized precomputed RHS tile offset"
        );
        int invalid = 0;
        const size_t tile_elements = checked_mul(
            static_cast<size_t>(columns_in_tile),
            static_cast<size_t>(rows_),
            "generalized precomputed RHS tile elements"
        );
        if (target_fp32_) {
            float* destination = reinterpret_cast<float*>(mapping->data())
                + first_column * static_cast<size_t>(rows_);
            form_symmetric_rhs_columns_fp32(
                0, probe_start, probe_width, columns_in_tile, destination
            );
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_) reduction(|:invalid)
#endif
            for (int64_t index = 0;
                 index < static_cast<int64_t>(tile_elements); ++index) {
                invalid |= !std::isfinite(destination[index]);
            }
        } else {
            double* destination = mapping->data()
                + first_column * static_cast<size_t>(rows_);
            form_symmetric_rhs_columns(
                0, probe_start, probe_width, columns_in_tile, destination
            );
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_) reduction(|:invalid)
#endif
            for (int64_t index = 0;
                 index < static_cast<int64_t>(tile_elements); ++index) {
                invalid |= !std::isfinite(destination[index]);
            }
        }
        if (invalid != 0) {
            throw std::runtime_error(
                "Generalized precomputed RHS is non-finite"
            );
        }
        set_progress_units(
            probe_start / probe_tile_width_ + 1, target_tiles
        );
    }
    mapping->seal_read_only();
    precomputed_rhs_ = std::move(mapping);
    rhs_precompute_wall_seconds_ += generalized_elapsed_seconds(wall);
    rhs_precompute_cpu_seconds_ += std::max(
        0.0, process_cpu_seconds_now() - cpu
    );
}

void GeneralizedGxELDScoreDirectContext::accumulate_component_kernel_diagonal(
    int start,
    int stop,
    const GeneralizedUninitializedDoubleBuffer* genotype,
    const MailmanPackedBlock* packed,
    ComponentDiagonalWorkspace& workspace
) {
    const auto wall = std::chrono::steady_clock::now();
    const double cpu = process_cpu_seconds_now();
    const int width = stop - start;
    if (width <= 0 || (genotype == nullptr) == (packed == nullptr)) {
        throw std::runtime_error(
            "Generalized component-diagonal block is invalid"
        );
    }
    if (genotype != nullptr && genotype->size() != checked_mul(
            static_cast<size_t>(rows_), static_cast<size_t>(width),
            "generalized component-diagonal dense block")) {
        throw std::runtime_error(
            "Generalized component-diagonal dense block is mis-sized"
        );
    }
    if (packed != nullptr && (packed->N != rows_ || packed->L != width)) {
        throw std::runtime_error(
            "Generalized component-diagonal packed block is mis-sized"
        );
    }

    const int projection_columns = q_ * fixed_rank_;
    std::vector<double>& coefficients = workspace.coefficients;
    if (projection_columns > 0) {
        coefficients.resize(checked_mul(
            static_cast<size_t>(width),
            static_cast<size_t>(projection_columns),
            "generalized component-diagonal projection coefficients"
        ));
        const auto product_wall = std::chrono::steady_clock::now();
        const double product_cpu = process_cpu_seconds_now();
        if (genotype != nullptr) {
            GemmIntegrityResolution resolution;
            (void)dgemm_tn_partitioned_rows(
                width, projection_columns, rows_, genotype->data(), rows_,
                weighted_fixed_.data(), rows_, coefficients.data(), width,
                threads_, 1.0, 0.0, nullptr, false, &resolution
            );
            record_integrity_resolution(resolution);
        } else {
            packed_target_product(
                *packed, weighted_fixed_.data(), projection_columns,
                coefficients
            );
        }
        record_gemm_shape(
            genotype != nullptr
                ? "pass2_component_diagonal_projection_tn"
                : "pass2_component_diagonal_projection_packed",
            true, width, projection_columns, rows_,
            generalized_elapsed_seconds(product_wall),
            std::max(0.0, process_cpu_seconds_now() - product_cpu)
        );
    }

    // With one nonzero annotation per variant, the same-person features are
    // formed with the block's variants grouped by annotation, so that each
    // annotation's pair sums are contiguous vectorized reductions.
    const bool grouped = singleton_annotation_rows_;
    bool grouped_identity = true;
    if (grouped) {
        singleton_block_order(
            start, stop, workspace.order, workspace.offsets
        );
        workspace.position_of.resize(static_cast<size_t>(width));
        workspace.permuted_weights.resize(static_cast<size_t>(width));
        for (int position = 0; position < width; ++position) {
            const int variant = workspace.order[
                static_cast<size_t>(position)];
            workspace.position_of[static_cast<size_t>(variant)] = position;
            workspace.permuted_weights[static_cast<size_t>(position)] =
                singleton_annotation_weight_[
                    static_cast<size_t>(start + variant)];
            grouped_identity = grouped_identity && variant == position;
        }
    }
    const int* order = grouped ? workspace.order.data() : nullptr;
    const int* position_of = grouped ? workspace.position_of.data() : nullptr;
    const double* feature_coefficients = coefficients.data();
    if (grouped && !grouped_identity && projection_columns > 0) {
        workspace.permuted_coefficients.resize(coefficients.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
        for (int column = 0; column < fixed_rank_ * q_; ++column) {
            const double* source = coefficients.data()
                + static_cast<size_t>(column) * static_cast<size_t>(width);
            double* destination = workspace.permuted_coefficients.data()
                + static_cast<size_t>(column) * static_cast<size_t>(width);
            for (int position = 0; position < width; ++position) {
                destination[position] = source[order[position]];
            }
        }
        feature_coefficients = workspace.permuted_coefficients.data();
    }

    const int maximum_sample_width = std::min(
        rows_, same_person_sample_tile_width_
    );
    std::vector<double>& fixed_tile = workspace.fixed_tile;
    fixed_tile.resize(checked_mul(
        static_cast<size_t>(maximum_sample_width),
        static_cast<size_t>(fixed_rank_),
        "generalized component-diagonal fixed tile"
    ));
    GeneralizedUninitializedDoubleBuffer& genotype_tile =
        workspace.genotype_tile;
    genotype_tile.resize(checked_mul(
        static_cast<size_t>(maximum_sample_width),
        static_cast<size_t>(width),
        "generalized component-diagonal genotype tile"
    ));
    GeneralizedUninitializedDoubleBuffer& feature_tile =
        workspace.feature_tile;
    feature_tile.resize(checked_mul(
        checked_mul(
            static_cast<size_t>(q_),
            static_cast<size_t>(maximum_sample_width),
            "generalized component-diagonal feature tile"
        ),
        static_cast<size_t>(width),
        "generalized component-diagonal feature tile"
    ));
    const size_t one_pair_tile_elements = checked_mul(
        static_cast<size_t>(maximum_sample_width),
        static_cast<size_t>(width),
        "generalized component-diagonal pair tile"
    );
    // Every pair of a sample is reduced in one pass over its features, so
    // no per-pair genotype-sized tile is materialized.
    const int pair_batch_width = pairs_;
    component_pair_batch_width_ = std::max(
        component_pair_batch_width_, pair_batch_width
    );
    if (!grouped) {
        // Overlapping annotations: annotation-major weights for the block
        // and, per annotation, the range of variants with nonzero weight.
        workspace.annotation_columns.resize(checked_mul(
            static_cast<size_t>(annotations_count_),
            static_cast<size_t>(width),
            "generalized component-diagonal annotation columns"
        ));
        workspace.annotation_ranges.assign(
            2U * static_cast<size_t>(annotations_count_), 0
        );
        for (int annotation = 0; annotation < annotations_count_;
             ++annotation) {
            int begin = width;
            int end = 0;
            double* column = workspace.annotation_columns.data()
                + static_cast<size_t>(annotation)
                    * static_cast<size_t>(width);
            for (int variant = 0; variant < width; ++variant) {
                const double value = annotation_values_[
                    static_cast<size_t>(start + variant)
                        * static_cast<size_t>(annotations_count_)
                    + static_cast<size_t>(annotation)
                ];
                column[variant] = value;
                if (value != 0.0) {
                    begin = std::min(begin, variant);
                    end = variant + 1;
                }
            }
            workspace.annotation_ranges[2U * static_cast<size_t>(annotation)]
                = begin;
            workspace.annotation_ranges[
                2U * static_cast<size_t>(annotation) + 1U] = end;
        }
    }
    // Reuse the already residualized feature tile. No new genotype traversal,
    // per-trait feature matrix, or annotation-specific genotype decode.
    std::vector<double> trait_pair_tile, trait_score_tile, trait_information_tile;
    if (trait_count_ > 0) {
        trait_pair_tile.resize(one_pair_tile_elements);
        trait_score_tile.resize(checked_mul(
            checked_mul(width, q_, "trait score tile"),
            trait_count_, "trait score tile"));
        trait_information_tile.resize(checked_mul(
            width, trait_residual_count_, "trait information tile"));
    }
    GeneralizedUninitializedDoubleBuffer& annotation_product =
        workspace.annotation_product;
    annotation_product.resize(checked_mul(
        checked_mul(
            static_cast<size_t>(maximum_sample_width),
            static_cast<size_t>(annotations_count_),
            "generalized component-diagonal annotation product"
        ),
        static_cast<size_t>(pair_batch_width),
        "generalized component-diagonal annotation product"
    ));

    for (int sample_start = 0; sample_start < rows_;
         sample_start += same_person_sample_tile_width_) {
        const int sample_stop = std::min(
            rows_, sample_start + same_person_sample_tile_width_
        );
        const int sample_width = sample_stop - sample_start;
        if (genotype != nullptr) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
            for (int sample = 0; sample < sample_width; ++sample) {
                const int global_sample = sample_start + sample;
                for (int position = 0; position < width; ++position) {
                    const int variant = order == nullptr
                        ? position : order[position];
                    genotype_tile[
                        static_cast<size_t>(sample)
                            * static_cast<size_t>(width)
                        + static_cast<size_t>(position)
                    ] = (*genotype)[
                        static_cast<size_t>(variant)
                            * static_cast<size_t>(rows_)
                        + static_cast<size_t>(global_sample)
                    ];
                }
            }
        } else {
            for (int64_t segment = 0; segment < packed->n_segments;
                 ++segment) {
                const int base = static_cast<int>(
                    segment * static_cast<int64_t>(packed->segment_size)
                );
                const int actual = std::min(
                    packed->segment_size, width - base
                );
                int64_t divisor = compute_mailman_table_size(actual);
                for (int local_variant = 0; local_variant < actual;
                     ++local_variant) {
                    divisor /= 3;
                    const int variant = base + local_variant;
                    const int position = position_of == nullptr
                        ? variant : position_of[variant];
                    const double mean = packed->mean[
                        static_cast<size_t>(variant)
                    ];
                    const double inverse = packed->inv_std[
                        static_cast<size_t>(variant)
                    ];
                    for (int sample = 0; sample < sample_width; ++sample) {
                        const int global_sample = sample_start + sample;
                        int code = 0;
                        if (packed->use_u16) {
                            code = static_cast<int>((packed->packed16[
                                static_cast<size_t>(segment)
                                    * static_cast<size_t>(rows_)
                                + static_cast<size_t>(global_sample)
                            ] / divisor) % 3);
                        } else {
                            code = static_cast<int>((packed->packed32[
                                static_cast<size_t>(segment)
                                    * static_cast<size_t>(rows_)
                                + static_cast<size_t>(global_sample)
                            ] / divisor) % 3);
                        }
                        genotype_tile[
                            static_cast<size_t>(sample)
                                * static_cast<size_t>(width)
                            + static_cast<size_t>(position)
                        ] = (mean - static_cast<double>(code)) * inverse;
                    }
                    for (int missing_row : packed->missing_rows[
                            static_cast<size_t>(variant)]) {
                        if (missing_row >= sample_start &&
                            missing_row < sample_stop) {
                            genotype_tile[
                                static_cast<size_t>(missing_row - sample_start)
                                    * static_cast<size_t>(width)
                                + static_cast<size_t>(position)
                            ] = 0.0;
                        }
                    }
                }
            }
        }

        if (control_variate_) {
            // s_k(i) += sum_j A_jk x_ij^2 over the block's variants, each
            // person's sum formed by one thread in the tile's variant order.
            const int annotation_count = annotations_count_;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
            for (int sample = 0; sample < sample_width; ++sample) {
                const size_t global_sample =
                    static_cast<size_t>(sample_start + sample);
                const double* const values = genotype_tile.data()
                    + static_cast<size_t>(sample)
                        * static_cast<size_t>(width);
                for (int position = 0; position < width; ++position) {
                    const int variant = order == nullptr
                        ? position : order[position];
                    const double square = values[position] * values[position];
                    const double* const weights = annotation_values_.data()
                        + static_cast<size_t>(start + variant)
                            * static_cast<size_t>(annotation_count);
                    for (int annotation = 0; annotation < annotation_count;
                         ++annotation) {
                        const double weight = weights[annotation];
                        if (weight == 0.0) continue;
                        person_square_mass_[
                            static_cast<size_t>(annotation)
                                * static_cast<size_t>(rows_)
                            + global_sample
                        ] += weight * square;
                    }
                }
            }
        }

        const int feature_rows = q_ * width;
        if (fixed_rank_ > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
            for (int sample = 0; sample < sample_width; ++sample) {
                const int global_sample = sample_start + sample;
                for (int fixed_column = 0; fixed_column < fixed_rank_;
                     ++fixed_column) {
                    fixed_tile[
                        static_cast<size_t>(sample)
                            * static_cast<size_t>(fixed_rank_)
                        + static_cast<size_t>(fixed_column)
                    ] = fixed_[
                        static_cast<size_t>(fixed_column)
                            * static_cast<size_t>(rows_)
                        + static_cast<size_t>(global_sample)
                    ];
                }
            }
            GemmIntegrityResolution feature_resolution;
            const auto feature_wall = std::chrono::steady_clock::now();
            const double feature_cpu = process_cpu_seconds_now();
            (void)dgemm_nn_partitioned_rows(
                feature_rows, sample_width, fixed_rank_,
                feature_coefficients, feature_rows,
                fixed_tile.data(), fixed_rank_,
                feature_tile.data(), feature_rows, threads_,
                1.0, 0.0, &feature_resolution
            );
            record_gemm_shape(
                "pass2_component_diagonal_residual_nn", false,
                feature_rows, sample_width, fixed_rank_,
                generalized_elapsed_seconds(feature_wall),
                std::max(0.0, process_cpu_seconds_now() - feature_cpu)
            );
            record_integrity_resolution(feature_resolution);
        }

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) num_threads(threads_)
#endif
        for (int sample = 0; sample < sample_width; ++sample) {
            for (int coordinate = 0; coordinate < q_; ++coordinate) {
                const int global_sample = sample_start + sample;
                double* destination = feature_tile.data()
                    + (static_cast<size_t>(sample)
                           * static_cast<size_t>(q_)
                       + static_cast<size_t>(coordinate))
                        * static_cast<size_t>(width);
                const double phi = basis_[
                    static_cast<size_t>(coordinate)
                        * static_cast<size_t>(rows_)
                    + static_cast<size_t>(global_sample)
                ];
                const double* genotype_values = genotype_tile.data()
                    + static_cast<size_t>(sample)
                        * static_cast<size_t>(width);
                if (fixed_rank_ > 0) {
#ifdef _OPENMP
#pragma omp simd
#endif
                    for (int variant = 0; variant < width; ++variant) {
                        destination[variant] =
                            phi * genotype_values[variant] - destination[variant];
                    }
                } else {
#ifdef _OPENMP
#pragma omp simd
#endif
                    for (int variant = 0; variant < width; ++variant) {
                        destination[variant] =
                            phi * genotype_values[variant];
                    }
                }
            }
        }

        if (trait_count_ > 0) {
            const auto trait_wall = std::chrono::steady_clock::now();
            const double trait_cpu = process_cpu_seconds_now();
            GemmIntegrityResolution score_resolution;
            (void)dgemm_nn_partitioned_rows(
                feature_rows, trait_count_, sample_width,
                feature_tile.data(), feature_rows,
                trait_phenotypes_.data() + sample_start, rows_,
                trait_score_tile.data(), feature_rows, threads_,
                1.0, 0.0, &score_resolution);
            record_integrity_resolution(score_resolution);
            for (int trait = 0; trait < trait_count_; ++trait) {
                for (int coordinate = 0; coordinate < q_; ++coordinate) {
                    double* destination = trait_scores_.data()
                        + static_cast<size_t>(trait * q_ + coordinate) * variants_ + start;
                    const double* source = trait_score_tile.data()
                        + static_cast<size_t>(trait * q_ + coordinate) * width;
                    for (int position = 0; position < width; ++position)
                        destination[order == nullptr
                            ? position : order[position]] += source[position];
                }
            }
            for (int pair = 0; pair < pairs_; ++pair) {
                const int left = static_cast<int>(pair_table_[2 * pair]);
                const int right = static_cast<int>(pair_table_[2 * pair + 1]);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
                for (int sample = 0; sample < sample_width; ++sample) {
                    const double* l = feature_tile.data()
                        + static_cast<size_t>(sample * q_ + left) * width;
                    const double* r = feature_tile.data()
                        + static_cast<size_t>(sample * q_ + right) * width;
                    double* destination = trait_pair_tile.data()
                        + static_cast<size_t>(sample) * width;
                    for (int variant = 0; variant < width; ++variant)
                        destination[variant] = l[variant] * r[variant];
                }
                GemmIntegrityResolution info_resolution;
                (void)dgemm_nn_partitioned_rows(
                    width, trait_residual_count_, sample_width,
                    trait_pair_tile.data(), width,
                    trait_residual_basis_.data() + sample_start, rows_,
                    trait_information_tile.data(), width, threads_,
                    1.0, 0.0, &info_resolution);
                record_integrity_resolution(info_resolution);
                // Keep the protected GEMM as an overwrite. A beta=1 call
                // deliberately uses a deterministic fallback intended for
                // small projection ranks, which is expensive at sample rank.
                for (int residual = 0; residual < trait_residual_count_; ++residual) {
                    double* destination = trait_residual_information_.data()
                        + static_cast<size_t>(pair * trait_residual_count_ + residual) * variants_ + start;
                    const double* source = trait_information_tile.data()
                        + static_cast<size_t>(residual) * width;
                    for (int position = 0; position < width; ++position)
                        destination[order == nullptr
                            ? position : order[position]] += source[position];
                }
            }
            record_gemm_shape(
                "pass2_fused_trait_statistics_nn", false,
                width, q_ * trait_count_ + pairs_ * trait_residual_count_,
                sample_width, generalized_elapsed_seconds(trait_wall),
                std::max(0.0, process_cpu_seconds_now() - trait_cpu));
        }

        for (int pair_start = 0; pair_start < pairs_;
             pair_start += pair_batch_width) {
            const int pair_stop = std::min(
                pairs_, pair_start + pair_batch_width
            );
            const int pair_width = pair_stop - pair_start;
            const auto annotation_wall = std::chrono::steady_clock::now();
            const double annotation_cpu = process_cpu_seconds_now();
            if (singleton_annotation_rows_) {
                // Variants are grouped by annotation, so annotation k's
                // pair sum is a contiguous weighted dot product over
                // positions offsets[k] .. offsets[k+1].
                const int* offsets = workspace.offsets.data();
                const double* weights = workspace.permuted_weights.data();
#ifdef _OPENMP
#pragma omp parallel num_threads(threads_)
#endif
                {
                    std::vector<double> weighted_left(
                        static_cast<size_t>(q_) * static_cast<size_t>(width)
                    );
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                    for (int sample = 0; sample < sample_width; ++sample) {
                        const double* sample_features = feature_tile.data()
                            + static_cast<size_t>(sample)
                                * static_cast<size_t>(q_)
                                * static_cast<size_t>(width);
                        for (int coordinate = 0; coordinate < q_;
                             ++coordinate) {
                            const double* values = sample_features
                                + static_cast<size_t>(coordinate)
                                    * static_cast<size_t>(width);
                            double* destination = weighted_left.data()
                                + static_cast<size_t>(coordinate)
                                    * static_cast<size_t>(width);
#ifdef _OPENMP
#pragma omp simd
#endif
                            for (int position = 0; position < width;
                                 ++position) {
                                destination[position] =
                                    weights[position] * values[position];
                            }
                        }
                        for (int local_pair = 0; local_pair < pair_width;
                             ++local_pair) {
                            const int pair = pair_start + local_pair;
                            const double factor = pair_factor(pair);
                            const double* left_values = weighted_left.data()
                                + static_cast<size_t>(pair_q(pair))
                                    * static_cast<size_t>(width);
                            const double* right_values = sample_features
                                + static_cast<size_t>(pair_r(pair))
                                    * static_cast<size_t>(width);
                            double* destination = annotation_product.data()
                                + (static_cast<size_t>(local_pair)
                                       * static_cast<size_t>(sample_width)
                                   + static_cast<size_t>(sample))
                                    * static_cast<size_t>(annotations_count_);
                            for (int annotation = 0;
                                 annotation < annotations_count_;
                                 ++annotation) {
                                double sum = 0.0;
                                const int begin = offsets[annotation];
                                const int end = offsets[annotation + 1];
#ifdef _OPENMP
#pragma omp simd reduction(+:sum)
#endif
                                for (int position = begin; position < end;
                                     ++position) {
                                    sum += left_values[position]
                                        * right_values[position];
                                }
                                destination[annotation] = factor * sum;
                            }
                        }
                    }
                }
                record_gemm_shape(
                    "pass2_component_diagonal_singleton_fused", false,
                    1, sample_width * pair_width, width,
                    generalized_elapsed_seconds(annotation_wall),
                    std::max(
                        0.0, process_cpu_seconds_now() - annotation_cpu
                    )
                );
            } else {
                // Overlapping annotations: for each annotation k, weight the
                // left features by a_jk once and form every pair as a
                // contiguous dot product over the annotation's variant range.
                const double* columns = workspace.annotation_columns.data();
                const int* ranges = workspace.annotation_ranges.data();
#ifdef _OPENMP
#pragma omp parallel num_threads(threads_)
#endif
                {
                    std::vector<double> weighted_left(
                        static_cast<size_t>(q_) * static_cast<size_t>(width)
                    );
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                    for (int sample = 0; sample < sample_width; ++sample) {
                        const double* sample_features = feature_tile.data()
                            + static_cast<size_t>(sample)
                                * static_cast<size_t>(q_)
                                * static_cast<size_t>(width);
                        for (int annotation = 0;
                             annotation < annotations_count_; ++annotation) {
                            const int begin = ranges[2 * annotation];
                            const int end = ranges[2 * annotation + 1];
                            const double* weights = columns
                                + static_cast<size_t>(annotation)
                                    * static_cast<size_t>(width);
                            for (int coordinate = 0; coordinate < q_;
                                 ++coordinate) {
                                const double* values = sample_features
                                    + static_cast<size_t>(coordinate)
                                        * static_cast<size_t>(width);
                                double* destination = weighted_left.data()
                                    + static_cast<size_t>(coordinate)
                                        * static_cast<size_t>(width);
#ifdef _OPENMP
#pragma omp simd
#endif
                                for (int variant = begin; variant < end;
                                     ++variant) {
                                    destination[variant] =
                                        weights[variant] * values[variant];
                                }
                            }
                            for (int local_pair = 0; local_pair < pair_width;
                                 ++local_pair) {
                                const int pair = pair_start + local_pair;
                                const double* left_values =
                                    weighted_left.data()
                                    + static_cast<size_t>(pair_q(pair))
                                        * static_cast<size_t>(width);
                                const double* right_values = sample_features
                                    + static_cast<size_t>(pair_r(pair))
                                        * static_cast<size_t>(width);
                                double sum = 0.0;
#ifdef _OPENMP
#pragma omp simd reduction(+:sum)
#endif
                                for (int variant = begin; variant < end;
                                     ++variant) {
                                    sum += left_values[variant]
                                        * right_values[variant];
                                }
                                annotation_product[
                                    (static_cast<size_t>(local_pair)
                                         * static_cast<size_t>(sample_width)
                                     + static_cast<size_t>(sample))
                                        * static_cast<size_t>(
                                            annotations_count_)
                                    + static_cast<size_t>(annotation)
                                ] = pair_factor(pair) * sum;
                            }
                        }
                    }
                }
                record_gemm_shape(
                    "pass2_component_diagonal_annotation_fused", false,
                    annotations_count_, sample_width * pair_width, width,
                    generalized_elapsed_seconds(annotation_wall),
                    std::max(
                        0.0, process_cpu_seconds_now() - annotation_cpu
                    )
                );
            }
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) num_threads(threads_)
#endif
            for (int local_pair = 0; local_pair < pair_width; ++local_pair) {
                for (int annotation = 0;
                     annotation < annotations_count_; ++annotation) {
                    const int pair = pair_start + local_pair;
                    const int component = annotation * pairs_ + pair;
                    double* destination = component_kernel_diagonal_.data()
                        + static_cast<size_t>(component)
                            * static_cast<size_t>(rows_)
                        + static_cast<size_t>(sample_start);
                    const double* source = annotation_product.data()
                        + static_cast<size_t>(local_pair)
                            * static_cast<size_t>(sample_width)
                            * static_cast<size_t>(annotations_count_)
                        + static_cast<size_t>(annotation);
#ifdef _OPENMP
#pragma omp simd
#endif
                    for (int sample = 0; sample < sample_width; ++sample) {
                        destination[sample] += source[
                            static_cast<size_t>(sample)
                                * static_cast<size_t>(annotations_count_)
                        ];
                    }
                }
            }
        }
        set_progress_units(
            (static_cast<int64_t>(sample_stop)
                + same_person_sample_tile_width_ - 1) /
                same_person_sample_tile_width_,
            (static_cast<int64_t>(rows_)
                + same_person_sample_tile_width_ - 1) /
                same_person_sample_tile_width_
        );
        check_cancelled();
    }
    component_diagonal_wall_seconds_ += generalized_elapsed_seconds(wall);
    component_diagonal_cpu_seconds_ += std::max(
        0.0, process_cpu_seconds_now() - cpu
    );
}

void GeneralizedGxELDScoreDirectContext::initialize_symmetric_target_layout() {
    // Distinct nonzero context products phi_a * phi_c (a <= c). Products are
    // compared bitwise, so one-hot contexts give Q families and an intercept
    // column shares its family with the context it multiplies.
    const size_t rows = static_cast<size_t>(rows_);
    family_of_ordered_.assign(
        static_cast<size_t>(q_) * static_cast<size_t>(q_), -1
    );
    context_products_.clear();
    families_ = 0;
    std::vector<double> product(rows);
    for (int left = 0; left < q_; ++left) {
        for (int right = left; right < q_; ++right) {
            const double* left_values = basis_.data()
                + static_cast<size_t>(left) * rows;
            const double* right_values = basis_.data()
                + static_cast<size_t>(right) * rows;
            bool nonzero = false;
            for (size_t row = 0; row < rows; ++row) {
                product[row] = left_values[row] * right_values[row];
                nonzero = nonzero || product[row] != 0.0;
            }
            if (!nonzero) continue;
            int found = -1;
            for (int family = 0; family < families_ && found < 0; ++family) {
                if (std::equal(
                        product.begin(), product.end(),
                        context_products_.begin()
                            + static_cast<std::ptrdiff_t>(
                                static_cast<size_t>(family) * rows))) {
                    found = family;
                }
            }
            if (found < 0) {
                context_products_.insert(
                    context_products_.end(), product.begin(), product.end()
                );
                found = families_++;
            }
            family_of_ordered_[
                static_cast<size_t>(left * q_ + right)] = found;
            family_of_ordered_[
                static_cast<size_t>(right * q_ + left)] = found;
        }
    }
    if (families_ <= 0 || families_ > q_ * (q_ + 1) / 2) {
        throw std::runtime_error(
            "Generalized context basis has no nonzero product family"
        );
    }

    // Every ordered pair (u, v) of ordered target/source families occurs once
    // in the canonical term table, and (u, v) and (v, u) occur in the same
    // product cell. A cell is therefore a weighted sum of unordered Gram
    // entries G[u, v] = sum_b Y_u Y_v, which halves the product work.
    const int ordered = q_ * q_;
    const size_t keys = static_cast<size_t>(ordered)
        * static_cast<size_t>(ordered);
    std::vector<int> cell_of_key(keys, -1);
    std::vector<int> count_of_key(keys, 0);
    const int cells = pairs_ * pairs_;
    int64_t terms = 0;
    for (int cell = 0; cell < cells; ++cell) {
        for (int64_t term = product_offsets_[static_cast<size_t>(cell)];
             term < product_offsets_[static_cast<size_t>(cell + 1)];
             ++term, ++terms) {
            const size_t offset = 4U * static_cast<size_t>(term);
            const int first = static_cast<int>(
                product_terms_[offset] * q_ + product_terms_[offset + 1U]
            );
            const int second = static_cast<int>(
                product_terms_[offset + 2U] * q_
                + product_terms_[offset + 3U]
            );
            const size_t key = static_cast<size_t>(std::min(first, second))
                    * static_cast<size_t>(ordered)
                + static_cast<size_t>(std::max(first, second));
            if (cell_of_key[key] >= 0 && cell_of_key[key] != cell) {
                throw std::runtime_error(
                    "Generalized product terms split one Gram entry"
                );
            }
            cell_of_key[key] = cell;
            ++count_of_key[key];
        }
    }
    gram_cells_.clear();
    for (int first = 0; first < ordered; ++first) {
        for (int second = first; second < ordered; ++second) {
            const size_t key = static_cast<size_t>(first)
                    * static_cast<size_t>(ordered)
                + static_cast<size_t>(second);
            const int expected = first == second ? 1 : 2;
            if (count_of_key[key] != expected) {
                throw std::runtime_error(
                    "Generalized product terms do not form a symmetric Gram"
                );
            }
            gram_cells_.push_back(GramCellEntry{
                first, second, cell_of_key[key],
                static_cast<double>(expected)
            });
        }
    }
    std::stable_sort(
        gram_cells_.begin(), gram_cells_.end(),
        [](const GramCellEntry& left, const GramCellEntry& right) {
            return left.cell < right.cell;
        }
    );
    if (terms != static_cast<int64_t>(ordered) * ordered) {
        throw std::runtime_error(
            "Generalized product term count is not Q^4"
        );
    }
    gram_cell_offsets_.assign(static_cast<size_t>(cells) + 1U, 0U);
    for (const GramCellEntry& entry : gram_cells_) {
        ++gram_cell_offsets_[static_cast<size_t>(entry.cell) + 1U];
    }
    for (int cell = 0; cell < cells; ++cell) {
        gram_cell_offsets_[static_cast<size_t>(cell) + 1U] +=
            gram_cell_offsets_[static_cast<size_t>(cell)];
    }
    probe_divisor_ = static_cast<double>(probes_);
}

void GeneralizedGxELDScoreDirectContext::form_symmetric_rhs_columns(
    int annotation_start, int probe_start, int probe_width, int columns,
    double* destination
) const {
    // Column (k_local, b_local, f) = context product f times V_k[:, b].
    const int columns_per_annotation = probe_width * families_;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
    for (int column = 0; column < columns; ++column) {
        const int local_annotation = column / columns_per_annotation;
        const int within_annotation = column % columns_per_annotation;
        const int probe = probe_start + within_annotation / families_;
        const int family = within_annotation % families_;
        const double* source = base_sources_.data()
            + base_index(annotation_start + local_annotation, 0, probe);
        const double* product = context_products_.data()
            + static_cast<size_t>(family) * static_cast<size_t>(rows_);
        double* output = destination
            + static_cast<size_t>(column) * static_cast<size_t>(rows_);
#ifdef _OPENMP
#pragma omp simd
#endif
        for (int row = 0; row < rows_; ++row) {
            output[row] = product[row] * source[row];
        }
    }
}

void GeneralizedGxELDScoreDirectContext::form_symmetric_rhs_columns_fp32(
    int annotation_start, int probe_start, int probe_width, int columns,
    float* destination
) const {
    // The FP64 column of form_symmetric_rhs_columns, rounded once to FP32.
    const int columns_per_annotation = probe_width * families_;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
    for (int column = 0; column < columns; ++column) {
        const int local_annotation = column / columns_per_annotation;
        const int within_annotation = column % columns_per_annotation;
        const int probe = probe_start + within_annotation / families_;
        const int family = within_annotation % families_;
        const double* source = base_sources_.data()
            + base_index(annotation_start + local_annotation, 0, probe);
        const double* product = context_products_.data()
            + static_cast<size_t>(family) * static_cast<size_t>(rows_);
        float* output = destination
            + static_cast<size_t>(column) * static_cast<size_t>(rows_);
#ifdef _OPENMP
#pragma omp simd
#endif
        for (int row = 0; row < rows_; ++row) {
            output[row] = static_cast<float>(product[row] * source[row]);
        }
    }
}

void GeneralizedGxELDScoreDirectContext::accumulate_probe_directed(
    int width, int annotation_start, int annotation_width,
    int probe_start, int probe_width, const double* probe_partials
) {
    // probe_partials holds, for every fixed partition of
    // kGeneralizedProbePartitionVariants variants of the block, the sums
    // sum_{j in partition} A_jk' l_b(j, k, cell) laid out
    // [partition][k'][local annotation k][cell][probe]. The reducer filled
    // them without materializing the per-variant products; here they are
    // summed over partitions in a fixed order (so the result does not depend
    // on the thread count) and land in probe b's C x C matrix at row
    // (k', target pair) and column (k, source pair).
    const auto wall = std::chrono::steady_clock::now();
    const double cpu = process_cpu_seconds_now();
    const int cells = pairs_ * pairs_;
    const int partitions = (width + kGeneralizedProbePartitionVariants - 1)
        / kGeneralizedProbePartitionVariants;
    const size_t partition_stride = static_cast<size_t>(annotations_count_)
        * static_cast<size_t>(annotation_width)
        * static_cast<size_t>(cells) * static_cast<size_t>(probe_width);
    const size_t component_square = static_cast<size_t>(components_)
        * static_cast<size_t>(components_);
    const int64_t scatter = static_cast<int64_t>(annotations_count_)
        * annotation_width * cells;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
    for (int64_t index = 0; index < scatter; ++index) {
        const int cell = static_cast<int>(index % cells);
        const int local_annotation = static_cast<int>(
            (index / cells) % annotation_width
        );
        const int target_annotation = static_cast<int>(
            index / (static_cast<int64_t>(cells) * annotation_width)
        );
        const int target_pair = cell / pairs_;
        const int source_pair = cell % pairs_;
        const size_t row = static_cast<size_t>(target_annotation)
            * static_cast<size_t>(pairs_) + static_cast<size_t>(target_pair);
        const size_t column = static_cast<size_t>(
                annotation_start + local_annotation)
            * static_cast<size_t>(pairs_) + static_cast<size_t>(source_pair);
        const size_t offset = static_cast<size_t>(index)
            * static_cast<size_t>(probe_width);
        for (int probe = 0; probe < probe_width; ++probe) {
            double sum = 0.0;
            for (int partition = 0; partition < partitions; ++partition) {
                sum += probe_partials[
                    static_cast<size_t>(partition) * partition_stride
                    + offset + static_cast<size_t>(probe)
                ];
            }
            probe_directed_[
                static_cast<size_t>(probe_start + probe) * component_square
                + row * static_cast<size_t>(components_) + column
            ] += sum;
        }
    }
    probe_diagnostic_wall_seconds_ += generalized_elapsed_seconds(wall);
    probe_diagnostic_cpu_seconds_ += std::max(
        0.0, process_cpu_seconds_now() - cpu
    );
}

void GeneralizedGxELDScoreDirectContext::accumulate_group_directed(
    int start, int width, const double* rows, int row_columns
) {
    // rows holds the finished target rows of variants start..start+width-1,
    // width x (P*C) with column target_pair*C + component. Annotation k of
    // variant j adds A_jk * L_j to rows k*P..k*P+P-1 of its group's C x C
    // sum. Threads own disjoint column ranges and visit the variants in
    // order, so every cell is the same sequence of roundings (one per
    // product and one per addition) whatever the tile width and the thread
    // count. Zero weights add nothing and are skipped.
    const auto wall = std::chrono::steady_clock::now();
    const double cpu = process_cpu_seconds_now();
    constexpr int64_t kColumnChunk = 512;
    const int64_t columns = row_columns;
    const int64_t chunks = (columns + kColumnChunk - 1) / kColumnChunk;
    const size_t component_square = static_cast<size_t>(components_)
        * static_cast<size_t>(components_);
    const size_t annotation_stride = static_cast<size_t>(columns);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
    for (int64_t chunk = 0; chunk < chunks; ++chunk) {
        const int64_t low = chunk * kColumnChunk;
        const int64_t high = std::min(columns, low + kColumnChunk);
        for (int variant = 0; variant < width; ++variant) {
            const size_t global = static_cast<size_t>(start)
                + static_cast<size_t>(variant);
            double* const group = group_directed_.data()
                + static_cast<size_t>(variant_group_ids_[global])
                    * component_square;
            const double* const row = rows
                + static_cast<size_t>(variant) * annotation_stride;
            const double* const weights = annotation_values_.data()
                + global * static_cast<size_t>(annotations_count_);
            for (int annotation = 0; annotation < annotations_count_;
                 ++annotation) {
                const double weight = weights[annotation];
                if (weight == 0.0) continue;
                double* const destination = group
                    + static_cast<size_t>(annotation) * annotation_stride;
                for (int64_t column = low; column < high; ++column) {
                    const double product = weight * row[column];
                    destination[column] += product;
                }
            }
        }
    }
    group_reduction_wall_seconds_ += generalized_elapsed_seconds(wall);
    group_reduction_cpu_seconds_ += std::max(
        0.0, process_cpu_seconds_now() - cpu
    );
}

void GeneralizedGxELDScoreDirectContext::drop_weight_without_variation() {
    // Runs between the passes. A variant whose calls are all the same (or all
    // missing) has mean 0, 1 or 2 and scale 1, and a standardized column of
    // zeros. It added nothing to the pass-1 sketches; with annotation weight 0
    // it does not count in the masses or the strata either, so the reference
    // is the one of the variants that vary, on the full variant axis.
    // summit.context.masses.weights_of_varying_variants is the same rule.
    const size_t annotations = static_cast<size_t>(annotations_count_);
    bool changed = false;
    for (size_t variant = 0; variant < affine_mean_.size(); ++variant) {
        const double mean = affine_mean_[variant];
        if (affine_inverse_scale_[variant] != 1.0 ||
            (mean != 0.0 && mean != 1.0 && mean != 2.0)) continue;
        for (size_t annotation = 0; annotation < annotations; ++annotation) {
            double& weight = annotation_values_[
                variant * annotations + annotation
            ];
            changed = changed || weight != 0.0;
            weight = 0.0;
        }
    }
    if (!changed) return;
    for (size_t annotation = 0; annotation < annotations; ++annotation) {
        long double total = 0.0L;
        for (size_t variant = 0; variant < affine_mean_.size(); ++variant) {
            total += static_cast<long double>(
                annotation_values_[variant * annotations + annotation]
            );
        }
        if (!(total > 0.0L)) {
            throw std::runtime_error(
                "no variant of annotation " + std::to_string(annotation + 1U)
                + " varies among the reference's people; leave this "
                "annotation out"
            );
        }
        annotation_masses_[annotation] = static_cast<double>(total);
    }
}

void GeneralizedGxELDScoreDirectContext::assign_variant_strata() {
    // Runs between the passes, when every variant's pass-1 genotype mean (the
    // A1 dosage mean, 0..2) is known. Within each partition c and annotation
    // k, the SNPs with A_jk > 0 are sorted by minor allele frequency, the
    // S - 1 edges are the linear-interpolation quantiles s/S of those
    // frequencies (NumPy's default, with the interpolation fraction formed
    // from integers so that a quantile falling on a SNP is that SNP's
    // frequency exactly), and SNP j goes to stratum s = the number of edges
    // at or below its frequency. Equal frequencies therefore share a stratum.
    if (variant_layer_strata_ == 0) return;
    const auto wall = std::chrono::steady_clock::now();
    const double cpu = process_cpu_seconds_now();
    const int strata = variant_layer_strata_;
    const size_t annotations = static_cast<size_t>(annotations_count_);
    const size_t cells = static_cast<size_t>(variant_partition_count_)
        * annotations;
    std::vector<double> frequency(static_cast<size_t>(variants_));
    for (size_t variant = 0; variant < frequency.size(); ++variant) {
        const double mean = affine_mean_[variant];
        if (!std::isfinite(mean) || mean < 0.0 || mean > 2.0) {
            throw std::runtime_error(
                "Generalized variant layer needs finite pass-1 genotype means"
            );
        }
        const double allele = 0.5 * mean;
        frequency[variant] = std::min(allele, 1.0 - allele);
    }
    std::vector<size_t> offsets(cells + 1U, 0U);
    for (size_t variant = 0; variant < frequency.size(); ++variant) {
        const size_t cell = static_cast<size_t>(variant_partition_ids_[variant])
            * annotations;
        for (size_t annotation = 0; annotation < annotations; ++annotation) {
            if (annotation_values_[variant * annotations + annotation] > 0.0) {
                ++offsets[cell + annotation + 1U];
            }
        }
    }
    for (size_t cell = 0; cell < cells; ++cell) {
        offsets[cell + 1U] += offsets[cell];
    }
    std::vector<int64_t> members(offsets[cells]);
    std::vector<size_t> fill(offsets.begin(), offsets.end() - 1);
    for (size_t variant = 0; variant < frequency.size(); ++variant) {
        const size_t cell = static_cast<size_t>(variant_partition_ids_[variant])
            * annotations;
        for (size_t annotation = 0; annotation < annotations; ++annotation) {
            if (annotation_values_[variant * annotations + annotation] > 0.0) {
                members[fill[cell + annotation]++] =
                    static_cast<int64_t>(variant);
            }
        }
    }
    std::vector<double> sorted;
    for (size_t cell = 0; cell < cells; ++cell) {
        const size_t begin = offsets[cell];
        const size_t count = offsets[cell + 1U] - begin;
        double* const edges = variant_stratum_edges_.data()
            + cell * static_cast<size_t>(strata - 1);
        if (count == 0U) continue;
        sorted.resize(count);
        for (size_t index = 0; index < count; ++index) {
            sorted[index] = frequency[static_cast<size_t>(members[begin + index])];
        }
        std::sort(sorted.begin(), sorted.end());
        for (int stratum = 1; stratum < strata; ++stratum) {
            const uint64_t position = static_cast<uint64_t>(count - 1U)
                * static_cast<uint64_t>(stratum);
            const size_t low = static_cast<size_t>(
                position / static_cast<uint64_t>(strata)
            );
            const uint64_t remainder = position % static_cast<uint64_t>(strata);
            edges[stratum - 1] = remainder == 0U
                ? sorted[low]
                : sorted[low] + (sorted[low + 1U] - sorted[low])
                    * (static_cast<double>(remainder)
                       / static_cast<double>(strata));
        }
        const size_t annotation = cell % annotations;
        for (size_t index = 0; index < count; ++index) {
            const size_t variant = static_cast<size_t>(members[begin + index]);
            const double value = frequency[variant];
            const int stratum = static_cast<int>(
                std::upper_bound(edges, edges + (strata - 1), value) - edges
            );
            variant_stratum_[variant * annotations + annotation] =
                static_cast<int32_t>(stratum);
        }
    }
    variant_layer_wall_seconds_ += generalized_elapsed_seconds(wall);
    variant_layer_cpu_seconds_ += std::max(
        0.0, process_cpu_seconds_now() - cpu
    );
}

void GeneralizedGxELDScoreDirectContext::accumulate_variant_layer(
    int start, int width, const double* rows, int row_columns
) {
    // rows as in accumulate_group_directed. Copies each variant's intercept
    // entries L_j[pair 0, component l*P] (the target pair (0,0) against the
    // source pair (0,0) of annotation l) and adds A_jk * L_j to the P x C sum
    // of its stratum in annotation k. Threads own disjoint column ranges and
    // visit the variants in order, so the sums do not depend on the tile
    // width or the thread count.
    const auto wall = std::chrono::steady_clock::now();
    const double cpu = process_cpu_seconds_now();
    const size_t annotations = static_cast<size_t>(annotations_count_);
    const size_t row_stride = static_cast<size_t>(row_columns);
    for (int variant = 0; variant < width; ++variant) {
        const size_t global = static_cast<size_t>(start)
            + static_cast<size_t>(variant);
        const double* const row = rows
            + static_cast<size_t>(variant) * row_stride;
        for (size_t annotation = 0; annotation < annotations; ++annotation) {
            variant_intercept_[global * annotations + annotation] =
                row[annotation * static_cast<size_t>(pairs_)];
        }
    }
    constexpr int64_t kColumnChunk = 512;
    const int64_t columns = row_columns;
    const int64_t chunks = (columns + kColumnChunk - 1) / kColumnChunk;
    const size_t strata = static_cast<size_t>(variant_layer_strata_);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
    for (int64_t chunk = 0; chunk < chunks; ++chunk) {
        const int64_t low = chunk * kColumnChunk;
        const int64_t high = std::min(columns, low + kColumnChunk);
        for (int variant = 0; variant < width; ++variant) {
            const size_t global = static_cast<size_t>(start)
                + static_cast<size_t>(variant);
            const double* const row = rows
                + static_cast<size_t>(variant) * row_stride;
            const double* const weights = annotation_values_.data()
                + global * annotations;
            const size_t cell = static_cast<size_t>(
                variant_partition_ids_[global]
            ) * annotations;
            for (size_t annotation = 0; annotation < annotations; ++annotation) {
                const int32_t stratum =
                    variant_stratum_[global * annotations + annotation];
                if (stratum < 0) continue;
                const double weight = weights[annotation];
                double* const destination = stratum_directed_.data()
                    + ((cell + annotation) * strata
                       + static_cast<size_t>(stratum)) * row_stride;
                for (int64_t column = low; column < high; ++column) {
                    const double product = weight * row[column];
                    destination[column] += product;
                }
            }
        }
    }
    variant_layer_wall_seconds_ += generalized_elapsed_seconds(wall);
    variant_layer_cpu_seconds_ += std::max(
        0.0, process_cpu_seconds_now() - cpu
    );
}

void GeneralizedGxELDScoreDirectContext::reduce_symmetric_target_tile(
    int width, int annotation_width, int probe_width,
    const double* cross, const double* correction, double* lsum,
    double* magnitude_by_variant, double* result_by_variant,
    const double* block_annotations, double* probe_partials
) {
    // Y[a, c] = (X[family(a, c)] - (U^T D_a g)^T (U^T D_c V)) / r for every
    // ordered target/source pair, then every product cell accumulates its
    // weighted unordered Gram entries over the probes of this tile. Threads
    // own disjoint groups of kChunk variants, so no output is shared.
    constexpr int kChunk = 8;
    const int ordered = q_ * q_;
    const int cells = pairs_ * pairs_;
    const int chunks = (width + kChunk - 1) / kChunk;
    const double inverse_rank = 1.0 / static_cast<double>(residual_rank_);
    const size_t feature_rows = static_cast<size_t>(width)
        * static_cast<size_t>(q_);
    const size_t correction_columns = static_cast<size_t>(probe_width)
        * static_cast<size_t>(q_);
    const size_t correction_per_annotation = feature_rows
        * correction_columns;
    const size_t columns_per_annotation = static_cast<size_t>(probe_width)
        * static_cast<size_t>(families_);
    const size_t tile_values = static_cast<size_t>(probe_width)
        * static_cast<size_t>(ordered) * kChunk;
    const int* family_of = family_of_ordered_.data();
    const GramCellEntry* entries = gram_cells_.data();
    const size_t entry_count = gram_cells_.size();
    const size_t* cell_offsets = gram_cell_offsets_.data();
    // Probe-column diagnostic: every fixed partition of
    // kGeneralizedProbePartitionVariants variants accumulates
    // sum_j A_jk' * (weighted per-probe product of cell, annotation k) into
    // probe_partials[partition][k'][k][cell][probe] (zeroed by the caller);
    // one thread owns a partition, so no output is shared and the sums do
    // not depend on the thread count.
    const bool diagnostic = probe_partials != nullptr;
    const int annotations_count = annotations_count_;
    constexpr int kPartitionChunks =
        kGeneralizedProbePartitionVariants / kChunk;
    static_assert(
        kGeneralizedProbePartitionVariants % kChunk == 0,
        "probe partitions hold whole variant chunks"
    );
    const int partitions = (chunks + kPartitionChunks - 1) / kPartitionChunks;
    const size_t partition_stride = static_cast<size_t>(annotations_count)
        * static_cast<size_t>(annotation_width)
        * static_cast<size_t>(cells) * static_cast<size_t>(probe_width);
#ifdef _OPENMP
#pragma omp parallel num_threads(threads_)
#endif
    {
        std::vector<double> values(tile_values);
        std::vector<double> per_probe(
            diagnostic ? static_cast<size_t>(probe_width) * kChunk : 0U
        );
        std::vector<double> weights(
            diagnostic ? static_cast<size_t>(annotations_count) * kChunk : 0U
        );
        std::vector<unsigned char> weighted(
            diagnostic ? static_cast<size_t>(annotations_count) : 0U
        );
        const auto process_chunk = [&](int chunk, double* partial) {
            const int first_variant = chunk * kChunk;
            const int active = std::min(kChunk, width - first_variant);
            if (partial != nullptr) {
                for (int annotation = 0; annotation < annotations_count;
                     ++annotation) {
                    bool any = false;
                    for (int lane = 0; lane < kChunk; ++lane) {
                        const double weight = lane < active
                            ? block_annotations[
                                  static_cast<size_t>(first_variant + lane)
                                      * static_cast<size_t>(annotations_count)
                                  + static_cast<size_t>(annotation)]
                            : 0.0;
                        weights[
                            static_cast<size_t>(annotation) * kChunk
                            + static_cast<size_t>(lane)
                        ] = weight;
                        any = any || weight != 0.0;
                    }
                    weighted[static_cast<size_t>(annotation)] =
                        any ? 1U : 0U;
                }
            }
            for (int local_annotation = 0;
                 local_annotation < annotation_width; ++local_annotation) {
                double magnitude[kChunk] = {};
                double result[kChunk] = {};
                for (int probe = 0; probe < probe_width; ++probe) {
                    for (int target = 0; target < q_; ++target) {
                        for (int source = 0; source < q_; ++source) {
                            const int u = target * q_ + source;
                            const int family = family_of[u];
                            const double* x = family < 0 ? nullptr
                                : cross
                                    + (static_cast<size_t>(local_annotation)
                                           * columns_per_annotation
                                       + static_cast<size_t>(probe)
                                           * static_cast<size_t>(families_)
                                       + static_cast<size_t>(family))
                                        * static_cast<size_t>(width)
                                    + static_cast<size_t>(first_variant);
                            const double* z = correction == nullptr
                                ? nullptr
                                : correction
                                    + static_cast<size_t>(local_annotation)
                                        * correction_per_annotation
                                    + (static_cast<size_t>(probe)
                                           * static_cast<size_t>(q_)
                                       + static_cast<size_t>(source))
                                        * feature_rows
                                    + static_cast<size_t>(target)
                                        * static_cast<size_t>(width)
                                    + static_cast<size_t>(first_variant);
                            double* y = values.data()
                                + (static_cast<size_t>(probe)
                                       * static_cast<size_t>(ordered)
                                   + static_cast<size_t>(u)) * kChunk;
                            for (int lane = 0; lane < kChunk; ++lane) {
                                if (lane >= active) {
                                    y[lane] = 0.0;
                                    continue;
                                }
                                const double product =
                                    x == nullptr ? 0.0 : x[lane];
                                const double fixed =
                                    z == nullptr ? 0.0 : z[lane];
                                const double difference = product - fixed;
                                magnitude[lane] +=
                                    product * product + fixed * fixed;
                                result[lane] += difference * difference;
                                y[lane] = difference * inverse_rank;
                            }
                        }
                    }
                }
                for (int lane = 0; lane < active; ++lane) {
                    magnitude_by_variant[first_variant + lane] +=
                        magnitude[lane];
                    result_by_variant[first_variant + lane] += result[lane];
                }
                double* annotation_sum = lsum
                    + static_cast<size_t>(local_annotation)
                        * static_cast<size_t>(cells)
                        * static_cast<size_t>(width)
                    + static_cast<size_t>(first_variant);
                if (partial != nullptr) {
                    // Same accumulation as below (same expression, so the
                    // same bits), plus each probe's weighted product.
                    for (int cell = 0; cell < cells; ++cell) {
                        std::fill(per_probe.begin(), per_probe.end(), 0.0);
                        for (size_t entry = cell_offsets[cell];
                             entry < cell_offsets[cell + 1]; ++entry) {
                            const GramCellEntry& gram = entries[entry];
                            double accumulator[kChunk] = {};
                            const double* left = values.data()
                                + static_cast<size_t>(gram.left_family)
                                    * kChunk;
                            const double* right = values.data()
                                + static_cast<size_t>(gram.right_family)
                                    * kChunk;
                            for (int probe = 0; probe < probe_width;
                                 ++probe) {
                                const size_t offset =
                                    static_cast<size_t>(probe)
                                    * static_cast<size_t>(ordered) * kChunk;
                                double* slot = per_probe.data()
                                    + static_cast<size_t>(probe) * kChunk;
#ifdef _OPENMP
#pragma omp simd
#endif
                                for (int lane = 0; lane < kChunk; ++lane) {
                                    accumulator[lane] += left[offset + lane]
                                        * right[offset + lane];
                                }
                                for (int lane = 0; lane < kChunk; ++lane) {
                                    slot[lane] += gram.weight
                                        * (left[offset + lane]
                                           * right[offset + lane]);
                                }
                            }
                            double* destination = annotation_sum
                                + static_cast<size_t>(gram.cell)
                                    * static_cast<size_t>(width);
                            for (int lane = 0; lane < active; ++lane) {
                                destination[lane] +=
                                    gram.weight * accumulator[lane];
                            }
                        }
                        // Weight by every target annotation k' at once
                        // (zero-weight annotations of the chunk skipped).
                        for (int annotation = 0;
                             annotation < annotations_count; ++annotation) {
                            if (weighted[static_cast<size_t>(annotation)]
                                == 0U) {
                                continue;
                            }
                            const double* weight = weights.data()
                                + static_cast<size_t>(annotation) * kChunk;
                            double* out = partial
                                + ((static_cast<size_t>(annotation)
                                        * static_cast<size_t>(annotation_width)
                                    + static_cast<size_t>(local_annotation))
                                       * static_cast<size_t>(cells)
                                   + static_cast<size_t>(cell))
                                    * static_cast<size_t>(probe_width);
                            for (int probe = 0; probe < probe_width;
                                 ++probe) {
                                const double* slot = per_probe.data()
                                    + static_cast<size_t>(probe) * kChunk;
                                double sum = 0.0;
                                for (int lane = 0; lane < kChunk; ++lane) {
                                    sum += weight[lane] * slot[lane];
                                }
                                out[probe] += sum;
                            }
                        }
                    }
                    continue;
                }
                for (size_t entry = 0; entry < entry_count; ++entry) {
                    const GramCellEntry& gram = entries[entry];
                    double accumulator[kChunk] = {};
                    const double* left = values.data()
                        + static_cast<size_t>(gram.left_family) * kChunk;
                    const double* right = values.data()
                        + static_cast<size_t>(gram.right_family) * kChunk;
                    for (int probe = 0; probe < probe_width; ++probe) {
                        const size_t offset = static_cast<size_t>(probe)
                            * static_cast<size_t>(ordered) * kChunk;
#ifdef _OPENMP
#pragma omp simd
#endif
                        for (int lane = 0; lane < kChunk; ++lane) {
                            accumulator[lane] += left[offset + lane]
                                * right[offset + lane];
                        }
                    }
                    double* destination = annotation_sum
                        + static_cast<size_t>(gram.cell)
                            * static_cast<size_t>(width);
                    for (int lane = 0; lane < active; ++lane) {
                        destination[lane] += gram.weight * accumulator[lane];
                    }
                }
            }
        };
        if (diagnostic) {
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (int partition = 0; partition < partitions; ++partition) {
                double* partial = probe_partials
                    + static_cast<size_t>(partition) * partition_stride;
                const int stop = std::min(
                    chunks, (partition + 1) * kPartitionChunks
                );
                for (int chunk = partition * kPartitionChunks; chunk < stop;
                     ++chunk) {
                    process_chunk(chunk, partial);
                }
            }
        } else {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int chunk = 0; chunk < chunks; ++chunk) {
                process_chunk(chunk, nullptr);
            }
        }
    }
}

void GeneralizedGxELDScoreDirectContext::execute_pass2() {
    if (state_ != State::sources_sealed || observed_passes_ != 1 ||
        observed_variant_visits_ != variants_) {
        throw std::runtime_error("Invalid generalized pass-2 transition");
    }
    state_ = State::pass2_running;
    ++observed_passes_;
    std::fill(
        affine_mean_.begin(), affine_mean_.end(),
        std::numeric_limits<double>::quiet_NaN()
    );
    std::fill(
        affine_inverse_scale_.begin(), affine_inverse_scale_.end(),
        std::numeric_limits<double>::quiet_NaN()
    );
    if (device_engine_.is_valid()) {
        execute_device_pass2();
        finish_pass2();
        return;
    }
    const int family_count = families_;
    GeneralizedUninitializedDoubleBuffer genotype;
    MailmanPackedBlock packed;
    std::vector<double> rhs;
    std::vector<double> cross;
    std::vector<double> correction;
    std::vector<double> lrow;
    std::vector<double> lsum;
    std::vector<double> block_magnitude;
    std::vector<double> block_result;
    std::vector<double> directed_block;
    ComponentDiagonalWorkspace component_workspace;
    std::unique_ptr<NativeGemmOutputAllocation> dense_cross;
    GeneralizedUninitializedFloatBuffer genotype_fp32;
    GeneralizedUninitializedFloatBuffer rhs_fp32;
    GeneralizedUninitializedFloatBuffer fp32_chunk_output;
    GeneralizedUninitializedFloatBuffer fp32_rhs_snapshot;
    std::vector<double> probe_partials;
    const int maximum_width = std::min(variants_, variant_block_width_);
    const int maximum_rhs_columns = checked_blas_dim(
        checked_mul(
            checked_mul(
                static_cast<size_t>(probe_tile_width_),
                static_cast<size_t>(family_count),
                "generalized pass-2 batched RHS columns"
            ),
            static_cast<size_t>(target_annotation_batch_width_),
            "generalized pass-2 batched RHS columns"
        ),
        "generalized pass-2 batched RHS columns"
    );
    genotype.reserve(checked_mul(
        static_cast<size_t>(rows_), static_cast<size_t>(maximum_width),
        "generalized pass-2 genotype arena"
    ));
    if (target_fp32_) {
        genotype_fp32.reserve(checked_mul(
            static_cast<size_t>(rows_), static_cast<size_t>(maximum_width),
            "generalized pass-2 FP32 genotype arena"
        ));
    }
    if (!precompute_rhs_) {
        if (target_fp32_) {
            rhs_fp32.reserve(checked_mul(
                static_cast<size_t>(rows_),
                static_cast<size_t>(maximum_rhs_columns),
                "generalized pass-2 FP32 RHS arena"
            ));
        } else {
            rhs.reserve(checked_mul(
                static_cast<size_t>(rows_),
                static_cast<size_t>(maximum_rhs_columns),
                "generalized pass-2 RHS arena"
            ));
        }
    }
    if (!dense_blas_hybrid_) {
        cross.reserve(checked_mul(
            static_cast<size_t>(maximum_width),
            static_cast<size_t>(maximum_rhs_columns),
            "generalized pass-2 cross arena"
        ));
    }
    if (fixed_rank_ > 0) {
        correction.reserve(checked_mul(
            checked_mul(
                checked_mul(
                    static_cast<size_t>(maximum_width),
                    static_cast<size_t>(q_) * static_cast<size_t>(q_),
                    "generalized pass-2 correction arena"
                ),
                static_cast<size_t>(probe_tile_width_),
                "generalized pass-2 correction arena"
            ),
            static_cast<size_t>(target_annotation_batch_width_),
            "generalized pass-2 correction arena"
        ));
    }
    lrow.reserve(checked_mul(
        checked_mul(
            static_cast<size_t>(maximum_width),
            static_cast<size_t>(pairs_),
            "generalized pass-2 row arena"
        ),
        static_cast<size_t>(components_),
        "generalized pass-2 row arena"
    ));
    lsum.reserve(checked_mul(
        checked_mul(
            checked_mul(
                static_cast<size_t>(maximum_width),
                static_cast<size_t>(pairs_),
                "generalized pass-2 reduction arena"
            ),
            static_cast<size_t>(pairs_),
            "generalized pass-2 reduction arena"
        ),
        static_cast<size_t>(target_annotation_batch_width_),
        "generalized pass-2 reduction arena"
    ));
    directed_block.reserve(checked_mul(
        checked_mul(
            static_cast<size_t>(annotations_count_),
            static_cast<size_t>(pairs_),
            "generalized directed block"
        ),
        static_cast<size_t>(components_),
        "generalized directed block"
    ));
    const int64_t sample_tiles =
        (static_cast<int64_t>(rows_) + same_person_sample_tile_width_ - 1) /
        same_person_sample_tile_width_;
    const int64_t target_tiles =
        (static_cast<int64_t>(probes_) + probe_tile_width_ - 1) /
        probe_tile_width_;
    const int64_t target_units = target_tiles * annotations_count_;
    for (int start = 0; start < variants_; start += variant_block_width_) {
        const int stop = std::min(variants_, start + variant_block_width_);
        const int width = stop - start;
        const int64_t block = start / variant_block_width_;
        check_cancelled();
        set_progress(
            ProgressPhase::pass2, ProgressSubphase::decode,
            block, block, start, stop, 0, 1
        );
        // The decoded block is the left operand of every target product of
        // this block. Its checksum projection and bitwise fingerprint are
        // formed once here; the fingerprint is verified again after the last
        // use of the block and before any of its results are published.
        std::unique_ptr<PreparedTnLeftOperand> prepared;
        std::unique_ptr<GeneralizedFp32PreparedLeft> prepared_fp32;
        if (dense_blas_hybrid_) {
            decode_block(start, stop, genotype);
            if (target_fp32_) {
                // Centred and scaled in FP64 by the decoder, then rounded
                // once to FP32. The FP32 block is the left operand of
                // every target product of this block; the FP64 block
                // still feeds the component diagonal and the correction.
                const auto cast_wall = std::chrono::steady_clock::now();
                const double cast_cpu = process_cpu_seconds_now();
                const size_t elements = checked_mul(
                    static_cast<size_t>(rows_), static_cast<size_t>(width),
                    "generalized FP32 decoded block"
                );
                genotype_fp32.resize(elements);
                float* narrow = genotype_fp32.data();
                const double* wide = genotype.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
                for (int64_t index = 0;
                     index < static_cast<int64_t>(elements); ++index) {
                    narrow[index] = static_cast<float>(wide[index]);
                }
                prepared_fp32 = std::make_unique<GeneralizedFp32PreparedLeft>(
                    prepare_generalized_fp32_left(
                        width, rows_, genotype_fp32.data(), rows_, threads_
                    )
                );
                fp32_cast_wall_seconds_ +=
                    generalized_elapsed_seconds(cast_wall);
                fp32_cast_cpu_seconds_ += std::max(
                    0.0, process_cpu_seconds_now() - cast_cpu
                );
            } else {
                prepared = std::make_unique<PreparedTnLeftOperand>(
                    prepare_tn_left_operand(
                        width, rows_, genotype.data(), rows_, threads_
                    )
                );
            }
            ++prepared_left_operands_;
        } else {
            read_packed_block(start, stop, packed);
        }
        set_progress(
            ProgressPhase::pass2, ProgressSubphase::component_diagonal,
            block, block, start, stop, 0, sample_tiles
        );
        accumulate_component_kernel_diagonal(
            start, stop,
            dense_blas_hybrid_ ? &genotype : nullptr,
            dense_blas_hybrid_ ? nullptr : &packed,
            component_workspace
        );
        // (U^T D_a g_j) for every context a, as a (width*Q) x R matrix.
        const double* fixed_projection = fixed_rank_ > 0
            ? component_workspace.coefficients.data() : nullptr;
        lrow.assign(checked_mul(
            checked_mul(
                static_cast<size_t>(width), static_cast<size_t>(pairs_),
                "generalized target row block"
            ),
            static_cast<size_t>(components_),
            "generalized target row block"
        ), 0.0);
        block_magnitude.assign(static_cast<size_t>(width), 0.0);
        block_result.assign(static_cast<size_t>(width), 0.0);
        int64_t completed_target_units = 0;
        for (int annotation_start = 0;
             annotation_start < annotations_count_;
             annotation_start += target_annotation_batch_width_) {
            const int annotation_stop = std::min(
                annotations_count_,
                annotation_start + target_annotation_batch_width_
            );
            const int annotation_width =
                annotation_stop - annotation_start;
            const int cells = pairs_ * pairs_;
            lsum.assign(checked_mul(
                checked_mul(
                    checked_mul(
                        static_cast<size_t>(width),
                        static_cast<size_t>(pairs_),
                        "generalized target pair products"
                    ),
                    static_cast<size_t>(pairs_),
                    "generalized target pair products"
                ),
                static_cast<size_t>(annotation_width),
                "generalized target pair products"
            ), 0.0);
            for (int probe_start = 0; probe_start < probes_;
                 probe_start += probe_tile_width_) {
                const int probe_stop = std::min(
                    probes_, probe_start + probe_tile_width_
                );
                const int probe_width = probe_stop - probe_start;
                const int columns_per_annotation =
                    probe_width * family_count;
                const int rhs_columns = checked_blas_dim(
                    checked_mul(
                        static_cast<size_t>(annotation_width),
                        static_cast<size_t>(columns_per_annotation),
                        "generalized target batched RHS columns"
                    ),
                    "generalized target batched RHS columns"
                );
                set_progress(
                    ProgressPhase::pass2,
                    ProgressSubphase::rhs_construction,
                    block, block, start, stop,
                    completed_target_units, target_units
                );
                const double* rhs_data = nullptr;
                const float* rhs_data_fp32 = nullptr;
                if (precompute_rhs_) {
                    if (precomputed_rhs_ == nullptr) {
                        throw std::runtime_error(
                            "Generalized precomputed RHS is unavailable"
                        );
                    }
                    const size_t first_column = checked_mul(
                        static_cast<size_t>(probe_start),
                        checked_mul(
                            static_cast<size_t>(annotations_count_),
                            static_cast<size_t>(family_count),
                            "generalized precomputed RHS tile offset"
                        ),
                        "generalized precomputed RHS tile offset"
                    ) + checked_mul(
                        static_cast<size_t>(annotation_start),
                        static_cast<size_t>(columns_per_annotation),
                        "generalized precomputed RHS annotation offset"
                    );
                    if (target_fp32_) {
                        rhs_data_fp32 = reinterpret_cast<const float*>(
                                precomputed_rhs_->data())
                            + first_column * static_cast<size_t>(rows_);
                    } else {
                        rhs_data = precomputed_rhs_->data()
                            + first_column * static_cast<size_t>(rows_);
                    }
                } else {
                    const auto rhs_wall = std::chrono::steady_clock::now();
                    const double rhs_cpu = process_cpu_seconds_now();
                    const size_t rhs_elements = checked_mul(
                        static_cast<size_t>(rows_),
                        static_cast<size_t>(rhs_columns),
                        "generalized target RHS"
                    );
                    if (target_fp32_) {
                        rhs_fp32.resize(rhs_elements);
                        form_symmetric_rhs_columns_fp32(
                            annotation_start, probe_start, probe_width,
                            rhs_columns, rhs_fp32.data()
                        );
                        rhs_data_fp32 = rhs_fp32.data();
                    } else {
                        rhs.resize(rhs_elements);
                        form_symmetric_rhs_columns(
                            annotation_start, probe_start, probe_width,
                            rhs_columns, rhs.data()
                        );
                        rhs_data = rhs.data();
                    }
                    rhs_wall_seconds_ += generalized_elapsed_seconds(rhs_wall);
                    rhs_cpu_seconds_ += std::max(
                        0.0, process_cpu_seconds_now() - rhs_cpu
                    );
                }
                double* cross_data = nullptr;
                set_progress(
                    ProgressPhase::pass2,
                    ProgressSubphase::target_product,
                    block, block, start, stop,
                    completed_target_units, target_units
                );
                if (dense_blas_hybrid_) {
                    NativeGemmOutputTelemetryScope output_scope;
                    const size_t logical_elements = checked_mul(
                        static_cast<size_t>(width),
                        static_cast<size_t>(rhs_columns),
                        "generalized target logical output"
                    );
                    const size_t logical_bytes = checked_mul(
                        logical_elements, sizeof(double),
                        "generalized target logical output bytes"
                    );
                    const size_t capacity_bytes = checked_mul(
                        checked_mul(
                            static_cast<size_t>(maximum_width),
                            static_cast<size_t>(maximum_rhs_columns),
                            "generalized target output capacity"
                        ),
                        sizeof(double),
                        "generalized target output capacity bytes"
                    );
                    if (dense_cross == nullptr) {
                        dense_cross =
                            std::make_unique<NativeGemmOutputAllocation>(
                                static_cast<size_t>(width),
                                static_cast<size_t>(rhs_columns),
                                "column_major", logical_bytes,
                                output_scope.request(),
                                output_scope.evidence(), capacity_bytes
                            );
                    } else {
                        dense_cross->reuse_for_call(
                            static_cast<size_t>(width),
                            static_cast<size_t>(rhs_columns),
                            "column_major", logical_bytes,
                            output_scope.request(), output_scope.evidence()
                        );
                    }
                    cross_data = dense_cross->data();
                    output_scope.register_output(
                        cross_data, logical_bytes, CblasColMajor
                    );
                    GemmIntegrityResolution resolution;
                    const auto product_wall = std::chrono::steady_clock::now();
                    const double product_cpu = process_cpu_seconds_now();
                    if (target_fp32_) {
                        GeneralizedFp32VendorFault vendor_fault;
                        const bool vendor_fault_pending =
                            qualification_fault_phase_
                                == "pass2_tn_fp32_vendor" &&
                            !qualification_fault_injected_;
                        if (vendor_fault_pending) {
                            vendor_fault.row = qualification_fault_row_;
                            vendor_fault.column = qualification_fault_column_;
                            vendor_fault.delta = qualification_fault_delta_;
                        }
                        (void)generalized_fp32_target_product(
                            width, rhs_columns, rows_,
                            genotype_fp32.data(), rows_,
                            rhs_data_fp32, rows_, cross_data, width,
                            target_person_chunk_, threads_,
                            *prepared_fp32, precompute_rhs_,
                            fp32_chunk_output, fp32_rhs_snapshot,
                            fp32_statistics_, &resolution,
                            vendor_fault_pending ? &vendor_fault : nullptr
                        );
                        if (vendor_fault.injected) {
                            qualification_fault_injected_ = true;
                        }
                    } else {
                        (void)dgemm_tn_partitioned_rows_prepared(
                            width, rhs_columns, rows_, genotype.data(), rows_,
                            rhs_data, rows_, cross_data, width, threads_,
                            prepared.get(), precompute_rhs_, &resolution
                        );
                    }
                    const double product_wall_seconds =
                        generalized_elapsed_seconds(product_wall);
                    const double product_cpu_seconds = std::max(
                        0.0, process_cpu_seconds_now() - product_cpu
                    );
                    target_tn_wall_seconds_ += product_wall_seconds;
                    target_tn_cpu_seconds_ += product_cpu_seconds;
                    record_gemm_shape(
                        target_fp32_ ? "pass2_target_tn_fp32"
                                     : "pass2_target_tn", true,
                        width, rhs_columns, rows_,
                        product_wall_seconds, product_cpu_seconds
                    );
                    record_integrity_resolution(resolution);
                    dense_cross->verify_after_repair();
                    const auto audit_wall = std::chrono::steady_clock::now();
                    const double audit_cpu = process_cpu_seconds_now();
                    if (target_fp32_) {
                        audit_tn_product_fp32(
                            genotype_fp32.data(), width, rows_,
                            rhs_data_fp32, rhs_columns, cross_data
                        );
                    } else {
                        audit_tn_product(
                            genotype.data(), width, rows_, rhs_data,
                            rhs_columns, cross_data,
                            static_cast<int>(target_tn_calls_)
                        );
                    }
                    const double audit_wall_seconds =
                        generalized_elapsed_seconds(audit_wall);
                    const double audit_cpu_seconds = std::max(
                        0.0, process_cpu_seconds_now() - audit_cpu
                    );
                    independent_audit_wall_seconds_ += audit_wall_seconds;
                    independent_audit_cpu_seconds_ += audit_cpu_seconds;
                    target_independent_audit_wall_seconds_ +=
                        audit_wall_seconds;
                    target_independent_audit_cpu_seconds_ +=
                        audit_cpu_seconds;
                    ++gemm_output_numa_call_count_;
                    if (gemm_output_numa_evidence_.size() < 64U) {
                        gemm_output_numa_evidence_.push_back(
                            output_scope.evidence()
                        );
                    }
                    output_scope.complete();
                    if (qualification_fault_phase_ == "pass2_tn_left" &&
                        !qualification_fault_injected_) {
                        // Qualification only: change the decoded block
                        // between two products of the same block. The
                        // end-of-block fingerprint must reject it.
                        if (qualification_fault_row_ >= rows_ ||
                            qualification_fault_column_ >= width) {
                            throw std::runtime_error(
                                "Generalized pass-2 qualification fault coordinate is out of range"
                            );
                        }
                        const size_t fault_index =
                            static_cast<size_t>(qualification_fault_column_)
                                * static_cast<size_t>(rows_)
                            + static_cast<size_t>(qualification_fault_row_);
                        if (target_fp32_) {
                            genotype_fp32[fault_index] += static_cast<float>(
                                qualification_fault_delta_
                            );
                        } else {
                            genotype[fault_index] +=
                                qualification_fault_delta_;
                        }
                        qualification_fault_injected_ = true;
                    }
                } else {
                    cross.resize(checked_mul(
                        static_cast<size_t>(width),
                        static_cast<size_t>(rhs_columns),
                        "generalized target cross sketch"
                    ));
                    const auto product_wall = std::chrono::steady_clock::now();
                    const double product_cpu = process_cpu_seconds_now();
                    packed_target_product(
                        packed, rhs_data, rhs_columns, cross
                    );
                    cross_data = cross.data();
                    const double product_wall_seconds =
                        generalized_elapsed_seconds(product_wall);
                    const double product_cpu_seconds = std::max(
                        0.0, process_cpu_seconds_now() - product_cpu
                    );
                    target_tn_wall_seconds_ += product_wall_seconds;
                    target_tn_cpu_seconds_ += product_cpu_seconds;
                    record_gemm_shape(
                        "pass2_target_packed", true,
                        width, rhs_columns, rows_,
                        product_wall_seconds, product_cpu_seconds
                    );
                }
                ++target_tn_calls_;
                const double* correction_data = nullptr;
                if (fixed_rank_ > 0) {
                    // Rank-R correction (U^T D_a g)^T (U^T D_c V_k): one
                    // (width*Q) x (probes*Q) product per annotation.
                    const auto correction_wall =
                        std::chrono::steady_clock::now();
                    const double correction_cpu = process_cpu_seconds_now();
                    const int feature_rows = width * q_;
                    const int correction_columns = probe_width * q_;
                    const size_t per_annotation = checked_mul(
                        static_cast<size_t>(feature_rows),
                        static_cast<size_t>(correction_columns),
                        "generalized target correction"
                    );
                    correction.resize(checked_mul(
                        per_annotation,
                        static_cast<size_t>(annotation_width),
                        "generalized target correction"
                    ));
                    for (int local_annotation = 0;
                         local_annotation < annotation_width;
                         ++local_annotation) {
                        const int annotation =
                            annotation_start + local_annotation;
                        const double* fixed_source =
                            fixed_coefficients_.data()
                            + (static_cast<size_t>(annotation)
                                   * static_cast<size_t>(probes_)
                               + static_cast<size_t>(probe_start))
                                * static_cast<size_t>(q_)
                                * static_cast<size_t>(fixed_rank_);
                        GemmIntegrityResolution correction_resolution;
                        (void)dgemm_nn_partitioned_rows(
                            feature_rows, correction_columns, fixed_rank_,
                            fixed_projection, feature_rows,
                            fixed_source, fixed_rank_,
                            correction.data()
                                + static_cast<size_t>(local_annotation)
                                    * per_annotation,
                            feature_rows, threads_, 1.0, 0.0,
                            &correction_resolution
                        );
                        record_integrity_resolution(correction_resolution);
                        // The correction replaces the U Z term that the
                        // ordered layout carried inside the audited target
                        // product, so it is audited under the same policy:
                        // protected checksums when large, an independent
                        // algebraic check on every 64th small call.
                        audit_nn_product(
                            fixed_projection, feature_rows, fixed_rank_,
                            fixed_source, correction_columns,
                            correction.data()
                                + static_cast<size_t>(local_annotation)
                                    * per_annotation,
                            static_cast<int>(
                                target_correction_calls_++ % 64
                            ),
                            "pass2_correction_nn",
                            "Generalized pass-2 target correction algebraic "
                            "checksum detected corrupted output"
                        );
                    }
                    const double correction_wall_seconds =
                        generalized_elapsed_seconds(correction_wall);
                    const double correction_cpu_seconds = std::max(
                        0.0, process_cpu_seconds_now() - correction_cpu
                    );
                    correction_wall_seconds_ += correction_wall_seconds;
                    correction_cpu_seconds_ += correction_cpu_seconds;
                    record_gemm_shape(
                        "pass2_target_correction_nn", false,
                        feature_rows, correction_columns * annotation_width,
                        fixed_rank_, correction_wall_seconds,
                        correction_cpu_seconds
                    );
                    correction_data = correction.data();
                }
                set_progress(
                    ProgressPhase::pass2,
                    ProgressSubphase::row_reduction,
                    block, block, start, stop,
                    completed_target_units, target_units
                );
                const auto reduction_wall = std::chrono::steady_clock::now();
                const double reduction_cpu = process_cpu_seconds_now();
                if (probe_column_diagnostic_) {
                    const size_t partitions = static_cast<size_t>(
                        (width + kGeneralizedProbePartitionVariants - 1)
                        / kGeneralizedProbePartitionVariants
                    );
                    probe_partials.assign(checked_mul(
                        checked_mul(
                            checked_mul(
                                partitions,
                                static_cast<size_t>(annotations_count_),
                                "generalized probe diagnostic partials"
                            ),
                            checked_mul(
                                static_cast<size_t>(annotation_width),
                                static_cast<size_t>(cells),
                                "generalized probe diagnostic partials"
                            ),
                            "generalized probe diagnostic partials"
                        ),
                        static_cast<size_t>(probe_width),
                        "generalized probe diagnostic partials"
                    ), 0.0);
                }
                reduce_symmetric_target_tile(
                    width, annotation_width, probe_width, cross_data,
                    correction_data, lsum.data(), block_magnitude.data(),
                    block_result.data(),
                    annotation_values_.data()
                        + static_cast<size_t>(start)
                            * static_cast<size_t>(annotations_count_),
                    probe_column_diagnostic_ ? probe_partials.data() : nullptr
                );
                reduction_wall_seconds_ +=
                    generalized_elapsed_seconds(reduction_wall);
                reduction_cpu_seconds_ += std::max(
                    0.0, process_cpu_seconds_now() - reduction_cpu
                );
                if (probe_column_diagnostic_) {
                    accumulate_probe_directed(
                        width, annotation_start, annotation_width,
                        probe_start, probe_width, probe_partials.data()
                    );
                }
                completed_target_units += annotation_width;
                set_progress_units(completed_target_units, target_units);
                check_cancelled();
            }
            const auto block_reduction_wall =
                std::chrono::steady_clock::now();
            const double block_reduction_cpu = process_cpu_seconds_now();
            for (int local_annotation = 0;
                 local_annotation < annotation_width;
                 ++local_annotation) {
                const int annotation =
                    annotation_start + local_annotation;
                for (int variant = 0; variant < width; ++variant) {
                    for (int target_pair = 0; target_pair < pairs_;
                         ++target_pair) {
                        for (int source_pair = 0; source_pair < pairs_;
                             ++source_pair) {
                            const int component = annotation * pairs_
                                + source_pair;
                            lrow[
                                (static_cast<size_t>(variant)
                                    * static_cast<size_t>(pairs_)
                                 + static_cast<size_t>(target_pair))
                                    * static_cast<size_t>(components_)
                                + static_cast<size_t>(component)
                            ] = lsum[
                                (static_cast<size_t>(local_annotation)
                                    * static_cast<size_t>(cells)
                                 + static_cast<size_t>(target_pair * pairs_)
                                 + static_cast<size_t>(source_pair))
                                    * static_cast<size_t>(width)
                                + static_cast<size_t>(variant)
                            ] / probe_divisor_;
                        }
                    }
                }
            }
            reduction_wall_seconds_ +=
                generalized_elapsed_seconds(block_reduction_wall);
            reduction_cpu_seconds_ += std::max(
                0.0, process_cpu_seconds_now() - block_reduction_cpu
            );
        }
        if (prepared_fp32 != nullptr) {
            ++left_operand_verifications_;
            if (!generalized_fp32_left_unchanged(*prepared_fp32, threads_)) {
                ++integrity_failures_;
                throw std::runtime_error(
                    "Generalized pass-2 decoded block changed during its "
                    "target products; integrity check failed and no result "
                    "of the block was published"
                );
            }
            prepared_fp32.reset();
        }
        if (prepared != nullptr) {
            ++left_operand_verifications_;
            if (!prepared_tn_left_operand_unchanged(*prepared, threads_)) {
                ++integrity_failures_;
                throw std::runtime_error(
                    "Generalized pass-2 decoded block changed during its "
                    "target products; integrity check failed and no result "
                    "of the block was published"
                );
            }
            prepared.reset();
        }
        record_cancellation(
            width, block_magnitude.data(), block_result.data()
        );
        set_progress(
            ProgressPhase::pass2, ProgressSubphase::output_reduction,
            block, block, start, stop, 0, width
        );
        const auto output_reduction_wall = std::chrono::steady_clock::now();
        const double output_reduction_cpu = process_cpu_seconds_now();
        const int directed_columns = checked_blas_dim(
            checked_mul(
                static_cast<size_t>(pairs_),
                static_cast<size_t>(components_),
                "generalized directed aggregation columns"
            ),
            "generalized directed aggregation columns"
        );
        const size_t directional_block_offset = checked_mul(
            static_cast<size_t>(start),
            static_cast<size_t>(directed_columns),
            "generalized directional block offset"
        );
        int invalid_lrow = 0;
        double* const directional_destination = publish_directional_panel_
            ? directional_.data() + directional_block_offset
            : nullptr;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_) reduction(|:invalid_lrow)
#endif
        for (int64_t index = 0;
             index < static_cast<int64_t>(lrow.size()); ++index) {
            const double value = lrow[static_cast<size_t>(index)];
            invalid_lrow |= !std::isfinite(value);
            if (directional_destination != nullptr) {
                directional_destination[index] = value;
            }
        }
        if (invalid_lrow != 0) {
            throw std::runtime_error(
                "Generalized directional target row is non-finite"
            );
        }
        // lrow now holds the finished rows of this tile. They are copied
        // into the panel only when it is published, summed within the
        // variant groups when groups are configured, and reduced to the
        // variant layer (per-SNP intercepts and stratum sums) when it is.
        if (variant_group_count_ > 0) {
            accumulate_group_directed(
                start, width, lrow.data(), directed_columns
            );
        }
        if (variant_layer_strata_ > 0) {
            accumulate_variant_layer(
                start, width, lrow.data(), directed_columns
            );
        }
        directed_block.resize(checked_mul(
            static_cast<size_t>(annotations_count_),
            static_cast<size_t>(directed_columns),
            "generalized directed block"
        ));
        const MatrixFingerprint lrow_fingerprint =
            fingerprint_row_major_matrix(
                width, directed_columns, lrow.data(), directed_columns,
                threads_
            );
        const auto directed_wall = std::chrono::steady_clock::now();
        const double directed_cpu = process_cpu_seconds_now();
        const int64_t directed_repairs = dgemm_row_tn_partitioned(
            annotations_count_, directed_columns, width,
            annotation_values_.data()
                + static_cast<size_t>(start)
                    * static_cast<size_t>(annotations_count_),
            annotations_count_, lrow.data(), directed_columns,
            directed_block.data(), directed_columns, threads_,
            lrow_fingerprint
        );
        const double directed_wall_seconds =
            generalized_elapsed_seconds(directed_wall);
        const double directed_cpu_seconds = std::max(
            0.0, process_cpu_seconds_now() - directed_cpu
        );
        directed_aggregation_wall_seconds_ += directed_wall_seconds;
        directed_aggregation_cpu_seconds_ += directed_cpu_seconds;
        record_gemm_shape(
            "pass2_directed_aggregation_tn", true,
            annotations_count_, directed_columns, width,
            directed_wall_seconds, directed_cpu_seconds
        );
        repaired_columns_ += directed_repairs;
        for (size_t index = 0; index < directed_block.size(); ++index) {
            directed_[index] += directed_block[index];
        }
        reduction_wall_seconds_ +=
            generalized_elapsed_seconds(output_reduction_wall);
        reduction_cpu_seconds_ += std::max(
            0.0, process_cpu_seconds_now() - output_reduction_cpu
        );
        set_progress(
            ProgressPhase::pass2, ProgressSubphase::output_reduction,
            block + 1, block, start, stop, width, width
        );
    }
    finish_pass2();
}

void GeneralizedGxELDScoreDirectContext::finish_pass2() {
    reader_->check_files_unchanged();
    if (observed_variant_visits_ != 2LL * variants_) {
        throw std::runtime_error(
            "Generalized pass 2 did not visit every variant exactly once"
        );
    }
    const long double aggregate_cancellation = symmetric_result_squared_ > 0.0L
        ? std::sqrt(symmetric_magnitude_squared_ / symmetric_result_squared_)
        : (symmetric_magnitude_squared_ > 0.0L
               ? std::numeric_limits<long double>::infinity() : 1.0L);
    symmetric_aggregate_cancellation_ =
        static_cast<double>(aggregate_cancellation);
    if (!(symmetric_aggregate_cancellation_ <=
          kSymmetricAggregateCancellationLimit)) {
        throw std::runtime_error(
            "Generalized symmetric target cancellation exceeds its limit"
        );
    }
    precomputed_rhs_.reset();
    std::vector<double>().swap(fixed_coefficients_);
    std::vector<double>().swap(context_products_);
    if (!retain_base_sources_ && !control_variate_) {
        base_sources_.clear();
    }
}

// `magnitudes` and `results` are the sums of squares of each variant's target
// products before and after the rank-R correction.
void GeneralizedGxELDScoreDirectContext::record_cancellation(
    int variants, const double* magnitudes, const double* results
) {
    for (int variant = 0; variant < variants; ++variant) {
        const double magnitude = magnitudes[variant];
        const double result = results[variant];
        symmetric_magnitude_squared_ +=
            static_cast<long double>(magnitude);
        symmetric_result_squared_ += static_cast<long double>(result);
        if (magnitude <= 0.0) continue;
        const double ratio = result > 0.0
            ? std::sqrt(magnitude / result)
            : std::numeric_limits<double>::infinity();
        symmetric_maximum_row_cancellation_ = std::max(
            symmetric_maximum_row_cancellation_, ratio
        );
        if (!(ratio <= kSymmetricRowCancellationReport)) {
            ++symmetric_high_cancellation_rows_;
        }
    }
}

void GeneralizedGxELDScoreDirectContext::execute_device_pass2() {
    const size_t m = static_cast<size_t>(variants_);
    const size_t n = static_cast<size_t>(rows_);
    const size_t k = static_cast<size_t>(annotations_count_);
    const size_t p = static_cast<size_t>(pairs_);
    const size_t b = static_cast<size_t>(probes_);
    const size_t c = static_cast<size_t>(components_);
    const size_t s = static_cast<size_t>(variant_layer_strata_);
    device_magnitude_.assign(m, 0.0);
    device_result_.assign(m, 0.0);
    {
        nb::gil_scoped_acquire gil;
        // The arrays the engine fills; it writes the per-variant ones block
        // by block and the others in `finish`.
        nb::dict out;
        out["magnitude"] = device_view(device_magnitude_.data(), {m});
        out["result"] = device_view(device_result_.data(), {m});
        out["directed"] = device_view(directed_.data(), {k, p, k, p});
        out["diagonal"] = device_view(
            component_kernel_diagonal_.data(), {c, n}
        );
        if (publish_directional_panel_) {
            out["panel"] = device_view(directional_.data(), {m, p, k, p});
        }
        if (variant_group_count_ > 0) {
            out["groups"] = device_view(group_directed_.data(), {
                static_cast<size_t>(variant_group_count_), k, p, k, p
            });
        }
        if (s > 0) {
            out["intercept"] = device_view(variant_intercept_.data(), {m, k});
            out["strata"] = device_view(stratum_directed_.data(), {
                static_cast<size_t>(variant_partition_count_), k, s, p, k, p
            });
        }
        if (control_variate_) {
            out["square_mass"] = device_view(
                person_square_mass_.data(), {k, n}
            );
        }
        if (probe_column_diagnostic_) {
            out["per_probe"] = device_view(
                probe_directed_.data(), {b, k, p, k, p}
            );
        }
        device_engine_.attr("seal")(
            device_view(base_sources_.data(), {k, b, n}),
            device_view(fixed_coefficients_.data(), {
                k, b, static_cast<size_t>(q_),
                static_cast<size_t>(fixed_rank_)
            }),
            variant_group_count_ > 0
                ? device_view(variant_group_ids_.data(), {m}) : nb::none(),
            s > 0 ? device_view(variant_partition_ids_.data(), {m})
                  : nb::none(),
            s > 0 ? device_view(variant_stratum_.data(), {m, k}) : nb::none(),
            out
        );
        for (int start = 0; start < variants_;
             start += variant_block_width_) {
            const int stop = std::min(variants_, start + variant_block_width_);
            const int64_t block = start / variant_block_width_;
            check_cancelled();
            set_progress(
                ProgressPhase::pass2, ProgressSubphase::target_product,
                block, block, start, stop, 0, 1
            );
            device_engine_.attr("target")(start, stop);
            observed_variant_visits_ += stop - start;
            ++observed_block_reads_;
        }
        missing_calls_ += nb::cast<int64_t>(
            device_engine_.attr("finish")()
        );
        device_evidence_ = device_engine_.attr("evidence")();
        const int64_t checked = nb::cast<int64_t>(
            device_evidence_["checked_products"]
        );
        independent_integrity_audit_count_ += checked;
        integrity_audit_count_ += checked;
    }
    // `finish` was the engine's last write into this context's memory.
    std::vector<double>().swap(device_squared_norm_);
    record_cancellation(
        variants_, device_magnitude_.data(), device_result_.data()
    );
    std::vector<double>().swap(device_magnitude_);
    std::vector<double>().swap(device_result_);
    const auto finite = [](const std::vector<double>& values) {
        return std::all_of(values.begin(), values.end(), [](double value) {
            return std::isfinite(value);
        });
    };
    if (!finite(directed_) || !finite(group_directed_) ||
        !finite(stratum_directed_) || !finite(variant_intercept_) ||
        !finite(directional_)) {
        throw std::runtime_error(
            "Generalized directional target row is non-finite"
        );
    }
}

void GeneralizedGxELDScoreDirectContext::finalize_scientific_outputs() {
    if (state_ != State::pass2_running || observed_passes_ != 2 ||
        observed_variant_visits_ != 2LL * variants_) {
        throw std::runtime_error(
            "Generalized scientific finalization lacks two complete passes"
        );
    }
    check_cancelled();
    const int64_t total_blocks = progress_total_blocks_.load(
        std::memory_order_relaxed
    );
    set_progress(
        ProgressPhase::finalize, ProgressSubphase::scientific_reduction,
        total_blocks, -1, variants_, variants_, 0, components_
    );
    for (int row = 0; row < components_; ++row) {
        for (int column = 0; column < components_; ++column) {
            const size_t index = static_cast<size_t>(row)
                * static_cast<size_t>(components_)
                + static_cast<size_t>(column);
            const size_t reverse = static_cast<size_t>(column)
                * static_cast<size_t>(components_)
                + static_cast<size_t>(row);
            presymmetry_absolute_error_ = std::max(
                presymmetry_absolute_error_,
                std::abs(directed_[index] - directed_[reverse])
            );
        }
    }
    double directed_maximum = 0.0;
    for (double value : directed_) {
        directed_maximum = std::max(directed_maximum, std::abs(value));
    }
    presymmetry_relative_error_ = presymmetry_absolute_error_ /
        std::max(1.0, directed_maximum);
    const double rank_squared = static_cast<double>(
        static_cast<int64_t>(residual_rank_) * residual_rank_
    );
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_)
#endif
    for (int component = 0; component < components_; ++component) {
        const int annotation = static_cast<int>(component_table_[
            2U * static_cast<size_t>(component)
        ]);
        const double inverse_mass = 1.0 / annotation_masses_[
            static_cast<size_t>(annotation)
        ];
        double* diagonal = component_kernel_diagonal_.data()
            + static_cast<size_t>(component) * static_cast<size_t>(rows_);
        for (int row = 0; row < rows_; ++row) {
            diagonal[row] *= inverse_mass;
        }
    }
    const auto same_person_wall = std::chrono::steady_clock::now();
    const double same_person_cpu = process_cpu_seconds_now();
    GemmIntegrityResolution same_person_resolution;
    (void)dgemm_tn_partitioned_rows(
        components_, components_, rows_,
        component_kernel_diagonal_.data(), rows_,
        component_kernel_diagonal_.data(), rows_,
        same_person_.data(), components_, threads_,
        1.0, 0.0, nullptr, false, &same_person_resolution
    );
    record_gemm_shape(
        "finalize_same_person_tn", true,
        components_, components_, rows_,
        generalized_elapsed_seconds(same_person_wall),
        std::max(0.0, process_cpu_seconds_now() - same_person_cpu)
    );
    record_integrity_resolution(same_person_resolution);
    for (int left = 0; left < components_; ++left) {
        for (int right = left; right < components_; ++right) {
            const size_t forward = static_cast<size_t>(left)
                * static_cast<size_t>(components_)
                + static_cast<size_t>(right);
            const size_t reverse = static_cast<size_t>(right)
                * static_cast<size_t>(components_)
                + static_cast<size_t>(left);
            same_person_presymmetry_error_ = std::max(
                same_person_presymmetry_error_,
                std::abs(same_person_[forward] - same_person_[reverse])
            );
            const double value = 0.5
                * (same_person_[forward] + same_person_[reverse]);
            same_person_[forward] = value;
            same_person_[reverse] = value;
        }
    }
    same_person_wall_seconds_ += generalized_elapsed_seconds(same_person_wall);
    same_person_cpu_seconds_ += std::max(
        0.0, process_cpu_seconds_now() - same_person_cpu
    );
    for (int row = 0; row < components_; ++row) {
        const int row_annotation = static_cast<int>(component_table_[
            2U * static_cast<size_t>(row)
        ]);
        for (int column = 0; column < components_; ++column) {
            const int column_annotation = static_cast<int>(component_table_[
                2U * static_cast<size_t>(column)
            ]);
            const size_t index = static_cast<size_t>(row)
                * static_cast<size_t>(components_)
                + static_cast<size_t>(column);
            const size_t reverse = static_cast<size_t>(column)
                * static_cast<size_t>(components_)
                + static_cast<size_t>(row);
            symmetric_[index] = 0.5
                * (directed_[index] + directed_[reverse]);
            genetic_gram_[index] = rank_squared * symmetric_[index]
                / (annotation_masses_[static_cast<size_t>(row_annotation)]
                   * annotation_masses_[
                       static_cast<size_t>(column_annotation)
                   ]);
        }
    }
    for (const std::vector<double>* values : {
            &directional_, &directed_, &symmetric_, &genetic_gram_,
            &same_person_, &component_kernel_diagonal_, &group_directed_,
            &variant_intercept_, &stratum_directed_
         }) {
        int invalid = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads_) reduction(|:invalid)
#endif
        for (int64_t index = 0;
             index < static_cast<int64_t>(values->size()); ++index) {
            invalid |= !std::isfinite((*values)[static_cast<size_t>(index)]);
        }
        if (invalid != 0) {
            throw std::runtime_error(
                "Generalized finalized output is non-finite"
            );
        }
    }
    if (probe_column_diagnostic_) {
        // directed_ is the mean of the per-probe numerators; both are FP64
        // sums of the same products in different orders.
        const size_t square = static_cast<size_t>(components_)
            * static_cast<size_t>(components_);
        if (probe_directed_.size() != square * static_cast<size_t>(probes_)) {
            throw std::runtime_error(
                "Generalized per-probe directed numerators are mis-sized"
            );
        }
        double maximum_difference = 0.0;
        bool finite = true;
        for (size_t index = 0; index < square; ++index) {
            long double sum = 0.0L;
            for (int probe = 0; probe < probes_; ++probe) {
                const double value = probe_directed_[
                    static_cast<size_t>(probe) * square + index
                ];
                finite = finite && std::isfinite(value);
                sum += static_cast<long double>(value);
            }
            const double mean = static_cast<double>(
                sum / static_cast<long double>(probes_)
            );
            maximum_difference = std::max(
                maximum_difference, std::abs(mean - directed_[index])
            );
        }
        probe_directed_mean_relative_error_ =
            maximum_difference / std::max(1.0, directed_maximum);
        if (!finite || !(probe_directed_mean_relative_error_ <= 1.0e-9)) {
            throw std::runtime_error(
                "Generalized per-probe directed numerators do not average "
                "to the directed numerator"
            );
        }
    }
    std::vector<double>().swap(weighted_fixed_);
    if (!retain_contextual_sources_) {
        contextual_sources_.clear();
    }
    if (!publish_component_kernel_diagonal_) {
        std::vector<double>().swap(component_kernel_diagonal_);
    }
}

nb::dict GeneralizedGxELDScoreDirectContext::publish_result() {
    if (state_ != State::finalized) {
        throw std::runtime_error(
            "Generalized native outputs cannot be published before finalization"
        );
    }
    nb::dict shapes;
    shapes["base_sources"] = nb::make_tuple(
        annotations_count_, rows_, probes_
    );
    shapes["contextual_sources"] = nb::make_tuple(
        annotations_count_, q_, rows_, probes_
    );
    shapes["component_kernel_diagonal"] = nb::make_tuple(
        components_, rows_
    );
    shapes["control_variate_sources"] = nb::make_tuple(
        annotations_count_, probes_, rows_
    );
    shapes["person_square_mass"] = nb::make_tuple(
        annotations_count_, rows_
    );
    shapes["directional_ldscores"] = nb::make_tuple(
        variants_, pairs_, components_
    );
    shapes["group_directed_numerator"] = nb::make_tuple(
        variant_group_count_, components_, components_
    );
    shapes["variant_intercept"] = nb::make_tuple(
        variants_, annotations_count_
    );
    shapes["variant_stratum"] = nb::make_tuple(variants_, annotations_count_);
    shapes["variant_stratum_edges"] = nb::make_tuple(
        variant_partition_count_, annotations_count_,
        std::max(0, variant_layer_strata_ - 1)
    );
    shapes["stratum_directed_numerator"] = nb::make_tuple(
        variant_partition_count_, annotations_count_, variant_layer_strata_,
        pairs_, components_
    );
    shapes["probe_directed_numerator"] = nb::make_tuple(
        probes_, components_, components_
    );
    shapes["third_moment_cubic"] = nb::make_tuple(
        variant_partition_count_, annotations_count_, annotations_count_,
        annotations_count_
    );
    shapes["third_moment_square"] = nb::make_tuple(
        variant_partition_count_, annotations_count_, annotations_count_
    );
    shapes["third_moment_trace"] = nb::make_tuple(
        variant_partition_count_, annotations_count_
    );
    shapes["third_moment_probe_deleted"] = nb::make_tuple(
        probes_, annotations_count_, annotations_count_, annotations_count_
    );

    nb::dict ledger;
    ledger["planned_reference_genotype_passes"] = 2;
    ledger["observed_reference_genotype_passes"] = observed_passes_;
    ledger["planned_retained_variant_visits"] = 2LL * variants_;
    ledger["observed_retained_variant_visits"] = observed_variant_visits_;
    ledger["observed_block_reads"] = observed_block_reads_;
    ledger["missing_genotype_calls"] = missing_calls_;
    ledger["duplicate_variant_visits"] = 0;
    ledger["duplicate_retained_variant_visits"] = 0;
    const int64_t decoded_blocks_per_pass =
        (static_cast<int64_t>(variants_) + variant_block_width_ - 1)
        / variant_block_width_;
    ledger["pass1_decoded_blocks"] = decoded_blocks_per_pass;
    ledger["pass2_decoded_blocks"] = decoded_blocks_per_pass;
    ledger["retry_count"] = retry_count_;
    ledger["repair_count"] = repaired_columns_;
    ledger["fallback_count"] = fallback_count_;
    ledger["checksum_recomputed_columns"] = checksum_recomputed_columns_;
    ledger["roundoff_only_columns"] = roundoff_only_columns_;
    ledger["integrity_audit_count"] = integrity_audit_count_;
    ledger["protected_integrity_audit_count"] =
        protected_integrity_audit_count_;
    ledger["independent_integrity_audit_count"] =
        independent_integrity_audit_count_;
    ledger["integrity_failures"] = integrity_failures_;
    ledger["integrity_failure_count"] = integrity_failures_;
    ledger["state"] = "finalized";
    ledger["physical_variant_start"] = variant_start_;
    ledger["physical_variant_stop"] = variant_start_ + variants_;
    ledger["fused_trait_count"] = trait_count_;

    const uint64_t base_source_output_bytes = checked_mul(
        static_cast<uint64_t>(
            retain_base_sources_ ? base_sources_.size() : 0U
        ),
        8U, "generalized published base-source bytes"
    );
    const uint64_t contextual_source_output_bytes = checked_mul(
        static_cast<uint64_t>(contextual_sources_.size()), 8U,
        "generalized published contextual-source bytes"
    );
    const uint64_t component_diagonal_output_bytes = checked_mul(
        static_cast<uint64_t>(component_kernel_diagonal_.size()), 8U,
        "generalized published component-diagonal bytes"
    );
    const uint64_t directional_output_bytes = checked_mul(
        static_cast<uint64_t>(directional_.size()), 8U,
        "generalized published directional bytes"
    );
    const uint64_t group_directed_output_bytes = checked_mul(
        static_cast<uint64_t>(group_directed_.size()), 8U,
        "generalized published group directed bytes"
    );
    const uint64_t variant_layer_output_bytes = checked_mul(
        static_cast<uint64_t>(
            variant_intercept_.size() + stratum_directed_.size()
            + variant_stratum_edges_.size()
        ),
        8U, "generalized published variant layer bytes"
    ) + checked_mul(
        static_cast<uint64_t>(variant_stratum_.size()), 4U,
        "generalized published variant strata bytes"
    );
    const uint64_t genotype_scale_output_bytes = checked_mul(
        static_cast<uint64_t>(
            affine_mean_.size() + affine_inverse_scale_.size()
        ),
        8U, "generalized published genotype-scale bytes"
    );
    const uint64_t output_bytes = checked_mul(
        static_cast<uint64_t>(
            contextual_sources_.size() + same_person_.size()
            + component_kernel_diagonal_.size()
            + directional_.size() + directed_.size() + symmetric_.size()
            + genetic_gram_.size() + group_directed_.size()
            + variant_intercept_.size() + stratum_directed_.size()
            + variant_stratum_edges_.size()
            + annotation_masses_.size()
            + affine_mean_.size() + affine_inverse_scale_.size()
            + trait_scores_.size() + trait_residual_information_.size()
            + probe_directed_.size()
            + (retain_base_sources_ ? base_sources_.size() : 0U)
            + (control_variate_
                   ? base_sources_.size() + person_square_mass_.size() : 0U)
        ),
        static_cast<uint64_t>(sizeof(double)),
        "generalized published output bytes"
    );
    nb::dict result;
    const auto publication_wall = std::chrono::steady_clock::now();
    const double publication_cpu = process_cpu_seconds_now();
    result["shapes"] = std::move(shapes);
    if (retain_base_sources_) {
        result["base_sources"] = copy_base_sources_for_publication();
        if (!control_variate_) {
            base_sources_.clear();
        }
    } else {
        result["base_sources"] = nb::none();
    }
    if (control_variate_) {
        result["control_variate_sources"] = move_buffer(base_sources_);
        result["person_square_mass"] = move_matrix(
            person_square_mass_, static_cast<size_t>(annotations_count_),
            static_cast<size_t>(rows_)
        );
    } else {
        result["control_variate_sources"] = nb::none();
        result["person_square_mass"] = nb::none();
    }
    if (retain_contextual_sources_) {
        result["contextual_sources"] =
            copy_contextual_sources_for_publication();
        contextual_sources_.clear();
    } else {
        result["contextual_sources"] = nb::none();
    }
    result["component_kernel_diagonal"] =
        publish_component_kernel_diagonal_
            ? nb::cast(move_matrix(
                component_kernel_diagonal_,
                static_cast<size_t>(components_),
                static_cast<size_t>(rows_)
            ))
            : nb::none();
    result["same_person"] = move_matrix(
        same_person_, static_cast<size_t>(components_),
        static_cast<size_t>(components_)
    );
    if (publish_directional_panel_) {
        result["directional_ldscores"] = move_vector(directional_);
    } else {
        result["directional_ldscores"] = nb::none();
    }
    if (variant_group_count_ > 0) {
        result["group_directed_numerator"] = move_vector(group_directed_);
    } else {
        result["group_directed_numerator"] = nb::none();
    }
    if (variant_layer_strata_ > 0) {
        result["variant_intercept"] = move_matrix(
            variant_intercept_, static_cast<size_t>(variants_),
            static_cast<size_t>(annotations_count_)
        );
        result["variant_stratum"] = move_typed_vector(variant_stratum_);
        result["variant_stratum_edges"] = move_vector(variant_stratum_edges_);
        result["stratum_directed_numerator"] = move_vector(stratum_directed_);
    } else {
        result["variant_intercept"] = nb::none();
        result["variant_stratum"] = nb::none();
        result["variant_stratum_edges"] = nb::none();
        result["stratum_directed_numerator"] = nb::none();
    }
    if (third_moments_) {
        result["third_moment_cubic"] = move_vector(third_moment_cubic_);
        result["third_moment_square"] = move_vector(third_moment_square_);
        result["third_moment_trace"] = move_vector(third_moment_trace_);
        result["third_moment_probe_deleted"] =
            move_vector(third_moment_deleted_);
    } else {
        result["third_moment_cubic"] = nb::none();
        result["third_moment_square"] = nb::none();
        result["third_moment_trace"] = nb::none();
        result["third_moment_probe_deleted"] = nb::none();
    }
    result["directed_numerator"] = move_matrix(
        directed_, static_cast<size_t>(components_),
        static_cast<size_t>(components_)
    );
    result["symmetric_numerator"] = move_matrix(
        symmetric_, static_cast<size_t>(components_),
        static_cast<size_t>(components_)
    );
    result["genetic_gram"] = move_matrix(
        genetic_gram_, static_cast<size_t>(components_),
        static_cast<size_t>(components_)
    );
    result["annotation_masses"] = move_vector(annotation_masses_);
    if (probe_column_diagnostic_) {
        result["probe_directed_numerator"] = move_vector(probe_directed_);
    } else {
        result["probe_directed_numerator"] = nb::none();
    }
    result["trait_scores"] = move_vector(trait_scores_);
    result["trait_residual_information"] = move_vector(trait_residual_information_);
    // The downstream trait pass must use the exact affine scale sealed by
    // this reference run.  Publish these small per-variant vectors with the
    // ephemeral native result so callers do not need an extra genotype pass.
    // They are deliberately not part of the compact reference artifact.
    result["affine_mean"] = move_vector(affine_mean_);
    result["affine_inverse_scale"] =
        move_vector(affine_inverse_scale_);
    result["residual_rank"] = residual_rank_;
    result["genotype_scale_policy"] = "variant_affine_v1";
    result["allele_orientation"] = "bim_a1_counted_v1";
    result["allele_coding"] =
        "plink_bed_snp_major_diploid_hardcall_v1";
    result["centering_source"] = "provided_v1";
    result["centering_formula"] =
        "provided_variant_affine_mean_v1";
    result["scaling_formula"] =
        "dosage_minus_mean_times_inverse_scale_v1";
    result["missing_imputation"] = "sealed_mean_v1";
    result["ploidy_policy"] = "diploid_v1";
    publication_wall_seconds_ += generalized_elapsed_seconds(publication_wall);
    publication_cpu_seconds_ += std::max(
        0.0, process_cpu_seconds_now() - publication_cpu
    );
    phase_finalize_wall_seconds_ += publication_wall_seconds_;
    phase_finalize_cpu_seconds_ += publication_cpu_seconds_;

    nb::dict phase_wall;
    phase_wall["pass1"] = phase_pass1_wall_seconds_;
    phase_wall["barrier"] = phase_barrier_wall_seconds_;
    phase_wall["pass2"] = phase_pass2_wall_seconds_;
    phase_wall["finalize"] = phase_finalize_wall_seconds_;
    nb::dict phase_cpu;
    phase_cpu["pass1"] = phase_pass1_cpu_seconds_;
    phase_cpu["barrier"] = phase_barrier_cpu_seconds_;
    phase_cpu["pass2"] = phase_pass2_cpu_seconds_;
    phase_cpu["finalize"] = phase_finalize_cpu_seconds_;
    nb::dict subphase_wall;
    subphase_wall["decode"] = decode_wall_seconds_;
    subphase_wall["rhs_formation"] = rhs_wall_seconds_;
    subphase_wall["rhs_precompute"] = rhs_precompute_wall_seconds_;
    subphase_wall["source_nn"] = source_nn_wall_seconds_;
    subphase_wall["projection"] = projection_wall_seconds_;
    subphase_wall["same_person"] = same_person_wall_seconds_;
    subphase_wall["component_kernel_diagonal"] =
        component_diagonal_wall_seconds_;
    subphase_wall["target_tn"] = target_tn_wall_seconds_;
    subphase_wall["target_correction"] = correction_wall_seconds_;
    subphase_wall["row_product_reduction"] = reduction_wall_seconds_;
    subphase_wall["directed_aggregation"] =
        directed_aggregation_wall_seconds_;
    subphase_wall["group_reduction"] = group_reduction_wall_seconds_;
    subphase_wall["variant_layer"] = variant_layer_wall_seconds_;
    subphase_wall["third_moments"] = third_moment_wall_seconds_;
    subphase_wall["independent_audits"] = independent_audit_wall_seconds_;
    subphase_wall["source_independent_audits"] =
        source_independent_audit_wall_seconds_;
    subphase_wall["target_independent_audits"] =
        target_independent_audit_wall_seconds_;
    subphase_wall["publication"] = publication_wall_seconds_;
    nb::dict subphase_cpu;
    subphase_cpu["decode"] = decode_cpu_seconds_;
    subphase_cpu["rhs_formation"] = rhs_cpu_seconds_;
    subphase_cpu["rhs_precompute"] = rhs_precompute_cpu_seconds_;
    subphase_cpu["source_nn"] = source_nn_cpu_seconds_;
    subphase_cpu["projection"] = projection_cpu_seconds_;
    subphase_cpu["same_person"] = same_person_cpu_seconds_;
    subphase_cpu["component_kernel_diagonal"] =
        component_diagonal_cpu_seconds_;
    subphase_cpu["target_tn"] = target_tn_cpu_seconds_;
    subphase_cpu["target_correction"] = correction_cpu_seconds_;
    subphase_cpu["row_product_reduction"] = reduction_cpu_seconds_;
    subphase_cpu["directed_aggregation"] =
        directed_aggregation_cpu_seconds_;
    subphase_cpu["group_reduction"] = group_reduction_cpu_seconds_;
    subphase_cpu["variant_layer"] = variant_layer_cpu_seconds_;
    subphase_cpu["third_moments"] = third_moment_cpu_seconds_;
    subphase_cpu["independent_audits"] = independent_audit_cpu_seconds_;
    subphase_cpu["source_independent_audits"] =
        source_independent_audit_cpu_seconds_;
    subphase_cpu["target_independent_audits"] =
        target_independent_audit_cpu_seconds_;
    subphase_cpu["publication"] = publication_cpu_seconds_;

    nb::list gemm_dimensions;
    for (const GeneralizedGxEGemmShapeRecord& record : gemm_shapes_) {
        nb::dict item;
        item["operation"] = record.operation;
        item["transpose_left"] = record.transpose_left;
        item["rows"] = record.rows;
        item["columns"] = record.columns;
        item["reduction"] = record.reduction;
        item["calls"] = record.calls;
        const double logical_flops = 2.0
            * static_cast<double>(record.rows)
            * static_cast<double>(record.columns)
            * static_cast<double>(record.reduction)
            * static_cast<double>(record.calls);
        item["logical_flops"] = logical_flops;
        item["wall_seconds"] = record.wall_seconds;
        item["process_cpu_seconds"] = record.process_cpu_seconds;
        item["effective_gflops"] = record.wall_seconds > 0.0
            ? logical_flops / (record.wall_seconds * 1.0e9)
            : 0.0;
        gemm_dimensions.append(std::move(item));
    }

    nb::list numa_outputs;
    for (const auto& evidence : gemm_output_numa_evidence_) {
        numa_outputs.append(native_gemm_output_numa_to_dict(evidence));
    }
    const NativeNumaContractRequest numa_request =
        native_numa_contract_request();
    nb::dict numa_evidence;
    numa_evidence["contract_required"] = numa_request.required;
    numa_evidence["selected_nodes"] = cpu_ids_to_list(numa_request.nodes);
    numa_evidence["gemm_outputs"] = std::move(numa_outputs);
    numa_evidence["gemm_output_count"] = gemm_output_numa_call_count_;
    numa_evidence["sampled_gemm_output_count"] =
        gemm_output_numa_evidence_.size();
    numa_evidence["sampling_policy"] = "first_64_calls_v1";
    numa_evidence["placement_repair_requested"] = false;

    const std::vector<int> configured_cpus = configured_openmp_cpu_ids();
    const CpuAffinityEvidence current_affinity =
        capture_cpu_affinity_evidence();
    nb::dict affinity;
    affinity["configured_cpu_ids"] = cpu_ids_to_list(configured_cpus);
    affinity["placement_contract_configured"] = !configured_cpus.empty();
    affinity["current_cpu"] = current_affinity.current_cpu;
    affinity["current_thread_cpu_count"] = current_affinity.cpu_count;
    affinity["current_thread_cpu_list"] = current_affinity.cpu_list;

    const uint64_t decoded_bytes = checked_mul(
        static_cast<uint64_t>(observed_variant_visits_),
        static_cast<uint64_t>(reader_->bytes_per_snp_),
        "generalized logical decoded bytes"
    );
    nb::dict resident_bytes;
    resident_bytes["base_sources"] = base_source_output_bytes;
    resident_bytes["contextual_sources"] = contextual_source_output_bytes;
    resident_bytes["component_kernel_diagonal"] =
        component_diagonal_output_bytes;
    resident_bytes["directional_panel"] = directional_output_bytes;
    resident_bytes["group_directed_numerator"] = group_directed_output_bytes;
    resident_bytes["variant_layer"] = variant_layer_output_bytes;
    resident_bytes["genotype_scale_identity"] =
        genotype_scale_output_bytes;
    resident_bytes["maximum_decoded_block"] = checked_mul(
        checked_mul(
            static_cast<uint64_t>(rows_),
            static_cast<uint64_t>(std::min(variants_, variant_block_width_)),
            "generalized resident decoded block"
        ),
        8U, "generalized resident decoded block bytes"
    );
    resident_bytes["maximum_rhs"] = checked_mul(
        checked_mul(
            checked_mul(
                static_cast<uint64_t>(rows_),
                static_cast<uint64_t>(probe_tile_width_)
                    * static_cast<uint64_t>(families_),
                "generalized resident RHS"
            ),
            static_cast<uint64_t>(target_annotation_batch_width_),
            "generalized resident RHS"
        ),
        8U, "generalized resident RHS bytes"
    );
    resident_bytes["precomputed_rhs"] = rhs_precomputed_bytes_;
    resident_bytes["maximum_source_output"] = checked_mul(
        checked_mul(
            checked_mul(
                static_cast<uint64_t>(rows_),
                static_cast<uint64_t>(source_probe_tile_width_),
                "generalized resident source output"
            ),
            static_cast<uint64_t>(source_annotation_batch_width_),
            "generalized resident source output"
        ),
        8U, "generalized resident source output bytes"
    );
    resident_bytes["published_output"] = output_bytes;

    nb::dict telemetry;
    telemetry["schema"] =
        "summit.generalized_gxe.native_execution_telemetry.v2";
    telemetry["backend"] = backend_name();
    telemetry["device"] = device_engine_.is_valid()
        ? device_evidence_ : nb::none();
    telemetry["descriptor_owner"] = "gxeldcore.DirectContext";
    telemetry["decoder"] = "DirectContext.decode_block_into";
    telemetry["common_genotype_scale"] =
        "mean_imputed_single_affine_ddof_fp64_v1";
    telemetry["packed_backend_used"] = !dense_blas_hybrid_;
    telemetry["source_probe_tile_width"] = source_probe_tile_width_;
    telemetry["source_annotation_batch_width"] =
        source_annotation_batch_width_;
    telemetry["source_annotation_batching"] =
        singleton_annotation_rows_ && dense_blas_hybrid_
            ? "single_nonzero_annotation_compacted_genotype_v1"
            : "contiguous_rhs_columns_shared_genotype_v1";
    telemetry["internal_source_layout"] =
        "annotation_coordinate_probe_sample_v1";
    telemetry["target_probe_tile_width"] = probe_tile_width_;
    telemetry["target_annotation_batch_width"] =
        target_annotation_batch_width_;
    telemetry["target_annotation_batching"] =
        "probe_tile_major_contiguous_rhs_v1";
    telemetry["target_layout"] = "symmetric";
    telemetry["target_family_count"] = families_;
    telemetry["target_gemm_columns"] =
        probe_tile_width_ * families_ * target_annotation_batch_width_;
    telemetry["probe_design"] = "dense";
    telemetry["probe_count"] = probes_;
    telemetry["target_precision"] = target_fp32_ ? "fp32" : "fp64";
    telemetry["target_accumulation"] = target_fp32_
        ? "fp32_sgemm_per_person_chunk_fp64_across_chunks_v1"
        : "fp64_dgemm_v1";
    telemetry["target_person_chunk"] = target_person_chunk_;
    {
        nb::dict fp32;
        fp32["calls"] = fp32_statistics_.calls;
        fp32["chunks"] = fp32_statistics_.chunks;
        fp32["checked_columns"] = fp32_statistics_.checked_columns;
        fp32["recomputed_columns"] = fp32_statistics_.flagged_columns;
        fp32["material_columns"] = fp32_statistics_.material_columns;
        fp32["checksum_lambda"] = kFp32ChecksumLambda;
        fp32["maximum_checksum_ratio"] =
            fp32_statistics_.maximum_checksum_ratio;
        fp32["maximum_recomputed_ratio"] =
            fp32_statistics_.maximum_recomputed_ratio;
        fp32["cast_wall_seconds"] = fp32_cast_wall_seconds_;
        fp32["cast_cpu_seconds"] = fp32_cast_cpu_seconds_;
        fp32["vendor_wall_seconds"] = fp32_statistics_.vendor_wall_seconds;
        fp32["accumulate_wall_seconds"] =
            fp32_statistics_.accumulate_wall_seconds;
        fp32["checksum_wall_seconds"] =
            fp32_statistics_.checksum_wall_seconds;
        fp32["recompute_wall_seconds"] =
            fp32_statistics_.recompute_wall_seconds;
        fp32["integrity_policy"] =
            "fp32_scaled_checksum_fp64_recompute_rigorous_material_bound_v1";
        telemetry["fp32_target"] = std::move(fp32);
    }
    telemetry["probe_column_diagnostic"] = probe_column_diagnostic_;
    telemetry["directional_panel_published"] = publish_directional_panel_;
    telemetry["variant_group_count"] = variant_group_count_;
    telemetry["variant_layer_strata"] = variant_layer_strata_;
    telemetry["variant_partition_count"] = variant_partition_count_;
    telemetry["probe_diagnostic_wall_seconds"] = probe_diagnostic_wall_seconds_;
    telemetry["probe_diagnostic_cpu_seconds"] = probe_diagnostic_cpu_seconds_;
    telemetry["probe_directed_mean_relative_error"] =
        probe_directed_mean_relative_error_;
    telemetry["symmetric_target_maximum_row_cancellation"] =
        symmetric_maximum_row_cancellation_;
    telemetry["symmetric_target_aggregate_cancellation"] =
        symmetric_aggregate_cancellation_;
    telemetry["symmetric_target_high_cancellation_rows"] =
        symmetric_high_cancellation_rows_;
    telemetry["symmetric_target_cancellation_limit"] =
        kSymmetricAggregateCancellationLimit;
    telemetry["prepared_left_operands"] = prepared_left_operands_;
    telemetry["left_operand_verifications"] = left_operand_verifications_;
    telemetry["rhs_precomputed"] = precompute_rhs_;
    telemetry["rhs_precomputed_columns"] = rhs_precomputed_columns_;
    telemetry["rhs_precomputed_bytes"] = rhs_precomputed_bytes_;
    telemetry["component_pair_batch_width"] =
        component_pair_batch_width_;
    telemetry["component_residualization"] =
        "stacked_context_fixed_rank_gemm_v1";
    telemetry["component_annotation_reduction"] =
        singleton_annotation_rows_
            ? "single_nonzero_annotation_grouped_vector_pair_reduction_v2"
            : "annotation_weighted_vector_pair_reduction_v2";
    telemetry["row_product_reduction"] =
        "symmetric_family_gemm_rank_r_correction_gram_cells_v1";
    telemetry["directed_aggregation"] =
        "protected_row_major_tn_per_variant_block_v1";
    telemetry["publication"] = "zero_copy_vector_ownership_transfer_v1";
    telemetry["source_nn_calls"] = source_nn_calls_;
    telemetry["target_tn_calls"] = target_tn_calls_;
    telemetry["decode_threads"] = decode_threads_;
    telemetry["blas_threads"] = threads_;
    telemetry["phase_wall_seconds"] = std::move(phase_wall);
    telemetry["phase_cpu_seconds"] = std::move(phase_cpu);
    telemetry["subphase_wall_seconds"] = std::move(subphase_wall);
    telemetry["subphase_cpu_seconds"] = std::move(subphase_cpu);
    telemetry["gemm_dimensions"] = std::move(gemm_dimensions);
    telemetry["logical_genotype_bytes_read"] = decoded_bytes;
    telemetry["peak_rss_bytes"] = generalized_process_peak_rss_bytes();
    telemetry["output_bytes"] = output_bytes;
    telemetry["resident_bytes"] = std::move(resident_bytes);
    telemetry["affinity"] = std::move(affinity);
    telemetry["numa_evidence"] = std::move(numa_evidence);
    telemetry["checksum_recomputed_columns"] =
        checksum_recomputed_columns_;
    telemetry["roundoff_only_columns"] = roundoff_only_columns_;
    telemetry["integrity_audit_count"] = integrity_audit_count_;
    telemetry["protected_integrity_audit_count"] =
        protected_integrity_audit_count_;
    telemetry["independent_integrity_audit_count"] =
        independent_integrity_audit_count_;
    telemetry["integrity_failure_count"] = integrity_failures_;
    telemetry["qualification_fault_injected"] =
        qualification_fault_injected_;
    telemetry["full_serial_output_witness_calls"] = 0;
    telemetry["algebraic_checksum_policy"] =
        "mature_threshold_checks_plus_two_projection_periodic_audits_v2";
    telemetry["tile_induced_descriptor_rereads"] = 0;
    telemetry["maximum_projection_leakage"] =
        maximum_projection_leakage_;
    telemetry["maximum_relative_projection_leakage"] =
        maximum_relative_projection_leakage_;
    telemetry["same_person_presymmetry_error"] =
        same_person_presymmetry_error_;
    telemetry["same_person_method"] =
        "exact_component_kernel_diagonal_v1";
    telemetry["component_kernel_diagonal_published"] =
        publish_component_kernel_diagonal_;
    telemetry["contextual_sources_published"] =
        retain_contextual_sources_;
    telemetry["presymmetry_absolute_error"] =
        presymmetry_absolute_error_;
    telemetry["presymmetry_relative_error"] =
        presymmetry_relative_error_;
    telemetry["pass_ledger"] = ledger;

    result["ledger"] = ledger;
    result["telemetry"] = std::move(telemetry);
    return result;
}

void GeneralizedGxELDScoreDirectContext::clear_publishable_outputs() noexcept {
    precomputed_rhs_.reset();
    std::vector<double>().swap(sqrt_annotation_values_);
    base_sources_.clear();
    contextual_sources_.clear();
    std::vector<double>().swap(weighted_fixed_);
    std::vector<double>().swap(component_kernel_diagonal_);
    std::vector<double>().swap(person_square_mass_);
    std::vector<double>().swap(same_person_);
    std::vector<double>().swap(directional_);
    std::vector<double>().swap(group_directed_);
    std::vector<int32_t>().swap(variant_stratum_);
    std::vector<double>().swap(variant_stratum_edges_);
    std::vector<double>().swap(variant_intercept_);
    std::vector<double>().swap(stratum_directed_);
    partition_sources_.clear();
    std::vector<double>().swap(partition_gram_);
    std::vector<double>().swap(partition_gram_product_);
    std::vector<double>().swap(partition_rotation_);
    std::vector<double>().swap(third_moment_cubic_);
    std::vector<double>().swap(third_moment_square_);
    std::vector<double>().swap(third_moment_trace_);
    std::vector<double>().swap(third_moment_deleted_);
    std::vector<double>().swap(directed_);
    std::vector<double>().swap(symmetric_);
    std::vector<double>().swap(genetic_gram_);
    std::vector<double>().swap(probe_directed_);
    std::vector<double>().swap(affine_mean_);
    std::vector<double>().swap(affine_inverse_scale_);
    gemm_output_numa_call_count_ = 0;
    gemm_output_numa_evidence_.clear();
}
