"""Same-person control variate for the random-vector estimates of the reference Gram.

The reference estimates each directed numerator with random vectors over the SNPs. For a source annotation l, vector b
gives every person a score ``z_lb(i) = sum_j sqrt(A_jl) x_ij w_jb`` (standardized genotypes x, Rademacher signs w), and
the numerator of target component u = (k, t) and source component v = (l, t') is a quadratic form in z_lb,

    D_b[u, v] = (M_k / r^2) z_lb' W_uv z_lb,     W_uv = sum over the orientations (q', r') of t' of
                                                       diag(phi_q') K_u diag(phi_r'),

with K_u the projected, mass-normalized kernel of component u and r the residual rank. Its mean over the signs is the
numerator with the full kernel X diag(A_l) X' in place of z z'. The diagonal of W_uv is
``W_uv(i, i) = gamma_u(i) mu_t'(i)``, with gamma_u(i) = K_u(i, i) the person's kernel diagonal (the rows of the exact
same-person matrix) and ``mu_t'(i) = phi_q'(i) phi_r'(i)``, doubled when q' != r'. So each vector carries the same-person
term ``(M_k / r^2) sum_i gamma_u(i) mu_t'(i) z_lb(i)^2``, whose mean is known exactly: E z_lb(i)^2 = s_l(i), the person's
squared-genotype mass ``s_l(i) = sum_j A_jl x_ij^2``. Its fluctuation is a large part of the random-vector noise when
the number of people N is small against the effective number of independent SNPs M_e of the source class (it does not
shrink with N as the different-person signal grows), and the control variate removes it,

    c_b[u, v] = (M_k / r^2) sum_i gamma_u(i) mu_t'(i) (z_lb(i)^2 - s_l(i)),     D_b  ->  D_b - beta c_b.

c_b has mean zero for any weights, and with Rademacher signs z_lb(i)^2 - s_l(i) holds only products of different SNPs.
With beta = 1 the corrected numerator is the estimate of the different-person terms from the vectors plus the exact mean
of the same-person terms. That coefficient is the best one only when N << M_e: the different-person terms share the
products of SNP pairs with c_b, and for the intercept-pair entries the best coefficient is about 1 + 2 N / M_e without
LD, while some G x E entries of a large sample are best corrected with less than 1. Each entry (u, v) therefore takes
its own coefficient, the least-squares slope of D on c over the other B - 1 vectors, ``beta_(-b) = S_cD / S_cc``
(fitted_corrections). The vectors are independent, so beta_(-b) is independent of c_b and the correction keeps mean
zero exactly; the corrected per-vector numerators stay nearly independent, so their spread still gives the probe
variance. Fitting a coefficient on B - 1 vectors costs about 1/B of the variance it removes.

The correction is formed once, after pass 2, from the pass-1 sketches, the kernel diagonals and the squared-genotype
masses (each N x K or N x C, the first two already held by the run). Its products each run on one BLAS thread, and the
threads of the run share out whole output columns, so given its inputs it gives the same bits for any thread count.
Numerators summed over a subset of the target SNPs
(the jackknife blocks, the variant layer's strata and per-SNP rows) take the share of the mean correction that their
annotation weights carry. With ``eta = (A'A)^+ cbar`` (K x P x C, from the rows of cbar, the mean of the fitted
corrections), SNP j's row takes ``delta_j = sum_k A_jk eta_k``, so that every sum ``sum_j A_jk delta_j`` over all SNPs
is cbar exactly and a sum over a block g is ``(A_g' A_g) eta``, the block's annotation share of cbar (its mass share
for 0/1 annotations, as for the same-person matrix). The share of a block differs from the block's own term by the
fluctuation of its people's kernel diagonals around their mean share, so the jackknife replicates keep a small part of
this noise; the full numerators and the per-vector numerators take the whole correction.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Mapping, Sequence

import numpy as np
from threadpoolctl import threadpool_limits

CONTROL_VARIATE_METHOD = "same_person_square_mass_control_variate_v2"
# The coefficients are fitted on the other vectors when there are at least this many.
MIN_FITTED_PROBES = 4
# Largest tile of per-SNP row corrections formed at once (elements).
CONTROL_VARIATE_ROW_TILE_ELEMENTS = 2**25

Array = np.ndarray


def pair_weights(basis: Array, pair_table: Sequence[Sequence[int]]) -> Array:
    """``mu_t(i)`` for every context pair t = (q, r): ``phi_q phi_r``, doubled when q != r (P x N)."""
    phi = np.asarray(basis, dtype=np.float64)
    pairs = np.asarray(pair_table, dtype=np.int64).reshape(-1, 2)
    out = np.empty((pairs.shape[0], phi.shape[0]), dtype=np.float64)
    for index, (q, r) in enumerate(pairs):
        out[index] = phi[:, q] * phi[:, r]
        if q != r:
            out[index] *= 2.0
    return out


def probe_corrections(
    *,
    base_sources: Array,
    person_square_mass: Array,
    component_diagonal: Array,
    basis: Array,
    pair_table: Sequence[Sequence[int]],
    component_table: Sequence[Sequence[int]],
    annotation_masses: Array,
    residual_rank: int,
    threads: int = 1,
) -> Array:
    """The control variate of every vector, ``c_b`` (B x C x C, in directed-numerator units).

    ``base_sources`` are the unprojected pass-1 sketches z (K x N x B), ``person_square_mass`` the exact s (K x N),
    ``component_diagonal`` the mass-normalized kernel diagonals gamma (C x N), ``basis`` the context basis (N x Q).
    Column v = (l, t') is ``gamma @ (mu_t' * (z_l^2 - s_l))``, one product on one BLAS thread; ``threads`` columns
    run at a time, so the result does not depend on the number of threads.
    """
    sources = np.asarray(base_sources, dtype=np.float64)
    squares = np.asarray(person_square_mass, dtype=np.float64)
    gamma = np.asarray(component_diagonal, dtype=np.float64)
    components = np.asarray(component_table, dtype=np.int64).reshape(-1, 2)
    masses = np.asarray(annotation_masses, dtype=np.float64)
    k, n, b = sources.shape
    c = components.shape[0]
    if squares.shape != (k, n) or gamma.shape != (c, n) or masses.shape != (k,):
        raise ValueError("control-variate inputs disagree in shape")
    if residual_rank < 1:
        raise ValueError("residual rank must be positive")
    mu = pair_weights(basis, pair_table)
    if mu.shape[1] != n:
        raise ValueError("the basis has the wrong number of people")
    row_scale = masses[components[:, 0]] / float(residual_rank) ** 2
    out = np.empty((b, c, c), dtype=np.float64)
    with threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(max(1, int(threads))) as pool:
        for annotation in range(k):
            # z(i)^2 - s(i), people x vectors: zero mean, products of different SNPs only.
            deviation = sources[annotation] * sources[annotation] - squares[annotation][:, None]

            def column_of(column: int, deviation: Array = deviation) -> None:
                out[:, :, column] = (gamma @ (mu[components[column, 1]][:, None] * deviation)).T

            list(pool.map(column_of, np.flatnonzero(components[:, 0] == annotation)))
    out *= row_scale[None, :, None]
    return out


def fitted_corrections(probe_directed: Array, corrections: Array) -> tuple[Array, Array]:
    """Each vector's correction ``beta_(-b) c_b`` with the coefficient of every entry fitted on the other vectors.

    ``probe_directed`` are the uncorrected per-vector numerators D_b and ``corrections`` the unit-coefficient c_b
    (both B x C x C). For entry (u, v), ``beta_(-b) = S_cD / S_cc`` from the centred sums over the B - 1 vectors other
    than b, the least-squares coefficient of D on c. The vectors are independent, so beta_(-b) is independent of c_b,
    whose mean is zero, and the correction keeps mean zero for any data. Returns the corrections and the coefficients
    (B x C x C each). An entry whose c is zero on every vector takes coefficient 0; one whose leave-one-out sum of
    squares vanishes (a single vector carries all of c) takes 1.
    """
    d = np.asarray(probe_directed, dtype=np.float64)
    c = np.asarray(corrections, dtype=np.float64)
    if d.shape != c.shape or d.ndim != 3:
        raise ValueError("per-vector numerators and corrections disagree in shape")
    b = c.shape[0]
    if b < MIN_FITTED_PROBES:
        raise ValueError(f"fitted coefficients need at least {MIN_FITTED_PROBES} vectors")
    centred_c = c - c.mean(axis=0)
    centred_d = d - d.mean(axis=0)
    total_cc = np.sum(centred_c * centred_c, axis=0)
    total_cd = np.sum(centred_c * centred_d, axis=0)
    factor = b / (b - 1.0)
    # Leaving out vector b: S_cc(-b) = sum cc - b/(b-1) cc_b^2, S_cD(-b) = sum cD - b/(b-1) cc_b cD_b.
    numerator = centred_c * centred_d
    numerator *= -factor
    numerator += total_cd
    del centred_d
    denominator = centred_c * centred_c
    denominator *= -factor
    denominator += total_cc
    del centred_c
    usable = denominator > 1e-12 * total_cc
    coefficients = np.where(total_cc > 0.0, 1.0, 0.0) * np.ones_like(denominator)
    np.divide(numerator, denominator, out=coefficients, where=usable)
    del numerator, denominator
    return coefficients * c, coefficients


def variant_shares(mean_correction: Array, annotations: Array, pair_count: int) -> Array:
    """``eta`` (K x P x C) with ``sum_j A_jk sum_k' A_jk' eta_k' = cbar_k`` for every annotation k."""
    cbar = np.asarray(mean_correction, dtype=np.float64)
    weights = np.asarray(annotations, dtype=np.float64)
    k = weights.shape[1]
    c = cbar.shape[1]
    if cbar.shape != (k * pair_count, c):
        raise ValueError("mean correction and annotations disagree")
    gram = weights.T @ weights
    shares = np.linalg.pinv(gram, hermitian=True) @ cbar.reshape(k, pair_count * c)
    return shares.reshape(k, pair_count, c)


def subset_corrections(shares: Array, annotations: Array, subset_ids: Array, subset_count: int) -> Array:
    """The correction of numerators summed over subsets of SNPs (subset_count x C x C).

    Row (k, t) of subset g is ``sum_{j in g} A_jk delta_j[t]``. SNPs with a negative ``subset_ids`` belong to none.
    """
    weights = np.asarray(annotations, dtype=np.float64)
    ids = np.asarray(subset_ids, dtype=np.int64)
    k, p, c = shares.shape
    keep = ids >= 0
    cross = np.zeros((subset_count, k, k), dtype=np.float64)
    np.add.at(cross, ids[keep], weights[keep][:, :, None] * weights[keep][:, None, :])
    return (cross @ shares.reshape(k, p * c)).reshape(subset_count, k * p, c)


def stratum_corrections(
    shares: Array, annotations: Array, strata: Array, partition_ids: Array, strata_per_annotation: int
) -> Array:
    """The correction of the variant layer's stratum sums ((partitions x K x S) x P x C).

    Cell (h, k, s) holds the SNPs of partition h in stratum s of annotation k (``strata[j, k] = s``, -1 where
    ``A_jk = 0``), each weighted by ``A_jk``; its correction is ``sum_{j in cell} A_jk delta_j``.
    """
    weights = np.asarray(annotations, dtype=np.float64)
    stratum = np.asarray(strata, dtype=np.int64)
    partitions = np.asarray(partition_ids, dtype=np.int64)
    k, p, c = shares.shape
    s = int(strata_per_annotation)
    count = (int(partitions.max()) + 1) * k * s if partitions.size else 0
    cross = np.zeros((count, k), dtype=np.float64)
    for annotation in range(k):
        member = stratum[:, annotation] >= 0
        cells = (partitions[member] * k + annotation) * s + stratum[member, annotation]
        np.add.at(cross, cells, weights[member, annotation][:, None] * weights[member])
    return (cross @ shares.reshape(k, p * c)).reshape(count, p, c)


def variant_row_corrections(shares: Array, annotations: Array, start: int = 0, stop: int | None = None) -> Array:
    """``delta_j`` (SNPs x P x C) of SNPs start..stop."""
    weights = np.asarray(annotations, dtype=np.float64)[start:stop]
    k, p, c = shares.shape
    return (weights @ shares.reshape(k, p * c)).reshape(weights.shape[0], p, c)


def correction_diagnostics(
    *,
    directed: Array,
    probe_directed: Array | None,
    corrections: Array,
    pair_count: int,
    coefficients: Array | None = None,
) -> dict[str, Any]:
    """Size of the correction and how much it shrinks the spread of the per-vector numerators.

    ``intercept_probe_sd_ratio`` is the Frobenius norm of the per-vector deviations from their mean after the
    correction over the norm before it for the intercept-pair entries (target and source pair (0, 0)), the ones the
    factorized transport uses; ``probe_sd_ratio`` is the same over all entries, which the G x E entries dominate.
    With fitted coefficients, their median, minimum and maximum (mean over the vectors) over the intercept-pair
    entries and their median and 5% and 95% points over all entries.
    """
    corrections = np.asarray(corrections, dtype=np.float64)
    mean = corrections.mean(axis=0)
    record: dict[str, Any] = {
        "method": CONTROL_VARIATE_METHOD,
        "coefficient": "unit" if coefficients is None else "leave_one_vector_out",
        "probes": int(corrections.shape[0]),
        "mean_correction_relative": float(
            np.linalg.norm(mean) / max(np.linalg.norm(np.asarray(directed, dtype=np.float64)), 1e-300)
        ),
    }
    if probe_directed is None or corrections.shape[0] < 2:
        return record
    before = np.asarray(probe_directed, dtype=np.float64)
    before = before - before.mean(axis=0)
    after = before - (corrections - mean)
    c = before.shape[1]
    intercept = np.arange(0, c, pair_count)
    record["probe_sd_ratio"] = float(np.linalg.norm(after) / max(np.linalg.norm(before), 1e-300))
    sub_before = before[:, intercept][:, :, intercept]
    sub_after = after[:, intercept][:, :, intercept]
    record["intercept_probe_sd_ratio"] = float(
        np.linalg.norm(sub_after) / max(np.linalg.norm(sub_before), 1e-300)
    )
    if coefficients is not None:
        entry = np.asarray(coefficients, dtype=np.float64).mean(axis=0)
        sub = entry[np.ix_(intercept, intercept)]
        record["intercept_coefficient"] = {
            "median": float(np.median(sub)), "minimum": float(np.min(sub)), "maximum": float(np.max(sub)),
        }
        record["coefficient_quantiles"] = {
            name: float(value) for name, value in zip(("p05", "median", "p95"), np.quantile(entry, [0.05, 0.5, 0.95]))
        }
    return record


def apply_control_variate(
    *,
    arrays: Mapping[str, Array | None],
    base_sources: Array,
    person_square_mass: Array,
    component_diagonal: Array,
    basis: Array,
    annotations: Array,
    pair_table: Sequence[Sequence[int]],
    component_table: Sequence[Sequence[int]],
    annotation_masses: Array,
    residual_rank: int,
    variant_group_ids: Array | None = None,
    variant_partition_ids: Array | None = None,
    strata_per_annotation: int = 0,
    threads: int = 1,
    panel_in_place: bool = False,
    coefficient: str = "fitted",
) -> tuple[dict[str, Array | None], dict[str, Any]]:
    """Corrected copies of every numerator array the native run publishes, and the correction's diagnostics.

    ``arrays`` holds ``directed_numerator`` (C x C) and, when present, ``probe_directed_numerator`` (B x C x C),
    ``group_directed_numerator`` (G x C x C), ``directional_ldscores`` (M x P x C), ``variant_intercept`` (M x K),
    ``variant_stratum`` (M x K) and ``stratum_directed_numerator``. ``symmetric_numerator`` and ``genetic_gram`` are
    recomputed from the corrected directed numerator. Every product runs on one BLAS thread, so given its inputs the
    correction has the same bits for any ``threads``. With ``panel_in_place`` the caller hands over the per-SNP panel, the
    largest array, and it is corrected in its own storage (made writeable) rather than copied. ``coefficient`` is
    "fitted" (each entry's coefficient fitted on the other vectors, which needs the per-vector numerators) or "unit".
    """
    with threadpool_limits(limits=1, user_api="blas"):
        return _apply_control_variate(
            arrays=arrays, base_sources=base_sources, person_square_mass=person_square_mass,
            component_diagonal=component_diagonal, basis=basis, annotations=annotations, pair_table=pair_table,
            component_table=component_table, annotation_masses=annotation_masses, residual_rank=residual_rank,
            variant_group_ids=variant_group_ids, variant_partition_ids=variant_partition_ids,
            strata_per_annotation=strata_per_annotation, threads=threads, panel_in_place=panel_in_place,
            coefficient=coefficient,
        )


def _apply_control_variate(
    *,
    arrays: Mapping[str, Array | None],
    base_sources: Array,
    person_square_mass: Array,
    component_diagonal: Array,
    basis: Array,
    annotations: Array,
    pair_table: Sequence[Sequence[int]],
    component_table: Sequence[Sequence[int]],
    annotation_masses: Array,
    residual_rank: int,
    variant_group_ids: Array | None,
    variant_partition_ids: Array | None,
    strata_per_annotation: int,
    threads: int,
    panel_in_place: bool,
    coefficient: str,
) -> tuple[dict[str, Array | None], dict[str, Any]]:
    corrections = probe_corrections(
        base_sources=base_sources,
        person_square_mass=person_square_mass,
        component_diagonal=component_diagonal,
        basis=basis,
        pair_table=pair_table,
        component_table=component_table,
        annotation_masses=annotation_masses,
        residual_rank=residual_rank,
        threads=threads,
    )
    pair_count = len(pair_table)
    out: dict[str, Array | None] = dict(arrays)
    directed = np.asarray(arrays["directed_numerator"], dtype=np.float64)
    probe = arrays.get("probe_directed_numerator")
    coefficients = None
    if coefficient == "fitted":
        if probe is None:
            raise ValueError("fitted coefficients need the per-vector numerators")
        corrections, coefficients = fitted_corrections(probe, corrections)
    elif coefficient != "unit":
        raise ValueError("coefficient must be 'fitted' or 'unit'")
    mean = corrections.mean(axis=0)
    diagnostics = correction_diagnostics(
        directed=directed, probe_directed=probe, corrections=corrections, pair_count=pair_count,
        coefficients=coefficients,
    )
    del coefficients
    corrected = directed - mean
    out["directed_numerator"] = corrected
    out["symmetric_numerator"] = 0.5 * (corrected + corrected.T)
    masses = np.asarray(annotation_masses, dtype=np.float64)
    row_mass = masses[np.asarray(component_table, dtype=np.int64).reshape(-1, 2)[:, 0]]
    out["genetic_gram"] = (
        float(residual_rank) ** 2 * out["symmetric_numerator"] / (row_mass[:, None] * row_mass[None, :])
    )
    if probe is not None:
        out["probe_directed_numerator"] = np.asarray(probe, dtype=np.float64) - corrections
    shares = variant_shares(mean, annotations, pair_count)
    groups = arrays.get("group_directed_numerator")
    if groups is not None:
        if variant_group_ids is None:
            raise ValueError("block sums need the SNPs' block ids")
        groups = np.asarray(groups, dtype=np.float64)
        out["group_directed_numerator"] = groups - subset_corrections(
            shares, annotations, variant_group_ids, groups.shape[0]
        )
    panel = arrays.get("directional_ldscores")
    if panel is not None:
        if panel_in_place and isinstance(panel, np.ndarray) and panel.dtype == np.float64:
            try:
                panel.setflags(write=True)
            except ValueError:
                panel = np.array(panel, copy=True)
        else:
            panel = np.array(panel, dtype=np.float64, copy=True)
        chunk = max(1, CONTROL_VARIATE_ROW_TILE_ELEMENTS // max(1, panel.shape[1] * panel.shape[2]))
        for start in range(0, panel.shape[0], chunk):
            stop = min(panel.shape[0], start + chunk)
            panel[start:stop] -= variant_row_corrections(shares, annotations, start, stop)
        out["directional_ldscores"] = panel
    intercepts = arrays.get("variant_intercept")
    if intercepts is not None:
        k = np.asarray(annotations).shape[1]
        intercept_shares = shares[:, 0, np.arange(k) * pair_count]  # K x K: beta[k, pair 0, (l, pair 0)]
        out["variant_intercept"] = np.asarray(intercepts, dtype=np.float64) - (
            np.asarray(annotations, dtype=np.float64) @ intercept_shares
        )
    strata = arrays.get("stratum_directed_numerator")
    if strata is not None:
        if variant_partition_ids is None or arrays.get("variant_stratum") is None:
            raise ValueError("stratum sums need the SNPs' partitions and strata")
        strata = np.asarray(strata, dtype=np.float64)
        correction = stratum_corrections(
            shares, annotations, arrays["variant_stratum"], variant_partition_ids, strata_per_annotation
        )
        out["stratum_directed_numerator"] = strata - correction.reshape(strata.shape)
    return out, diagnostics
