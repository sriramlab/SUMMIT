"""Delete-block Gram normalization: retained target rows, full source columns.

A delete-block replicate drops the deleted block's target rows, but every
retained row keeps its frozen LD score over all source SNPs, the deleted
block's included.  Its Gram must therefore divide the rows by the retained
mass and the columns by the full mass (summit.context.oracle.
retained_target_gram).  Dividing both sides by the retained mass (the
normalization used before 19 December 2026) overstates each replicate's
Gram by about M / m_retained, so replicates drift with the size of the
deleted block; with unequal blocks that biases the jackknife.
"""
from __future__ import annotations

import numpy as np
import pytest

from summit.context.oracle import (
    different_person_correction,
    resolve_deleted_gram_normalization,
    retained_target_gram,
)
from summit.ldscore.generalized_gxe_chromosome import (
    ChromosomeMoments,
    fit_transferred_chromosome_models,
    joint_chromosome_equations,
)

Q = 2
P = Q * (Q + 1) // 2
H = 2
RANK = 1000


def _residual():
    traces = np.array([RANK, 37.0])
    gram = np.array([[RANK, 37.0], [37.0, 2500.0]])
    return gram, traces


def _chromosomes(sizes_by_chromosome, *, theta, sigma, rng, noise=0.0, trait_count=1):
    """Synthetic single-annotation chromosome moments.

    Per-SNP cross moments are constant (beta), so target and source cross
    moments agree per SNP. Per-block LD numerators are symmetric and
    proportional to the block's SNPs, with random heterogeneity. The genetic
    RHS is the expectation of each block's target rows under the generating
    coefficients (rows retained, columns every SNP), plus optional noise.
    """
    gram, _ = _residual()
    beta = np.array([[3.0, 0.4], [0.2, 0.3], [1.0, 0.5]])
    base = np.array([[9.0, 1.0, 2.0], [1.0, 6.0, 1.5], [2.0, 1.5, 8.0]])
    total = float(sum(sum(s) for s in sizes_by_chromosome))
    directed = []
    for sizes in sizes_by_chromosome:
        blocks = []
        for size in sizes:
            jitter = rng.uniform(0.6, 1.6)
            extra = rng.normal(scale=0.3, size=(P, P))
            blocks.append(size * (jitter * base + 0.5 * (extra + extra.T)) / RANK)
        directed.append(np.array(blocks))
    # Genome-wide cross-chromosome term of the within-chromosome model.
    cinv = np.linalg.inv(gram)
    full_cross = total * beta
    chunks, block_id = [], 0
    for chromosome, (sizes, numerators) in enumerate(zip(sizes_by_chromosome, directed), 1):
        b = len(sizes)
        ids = np.arange(block_id, block_id + b)
        block_id += b
        masses = np.asarray(sizes, dtype=float)[:, None]
        cross = masses[:, :, None] * beta[None]
        chromosome_cross = masses.sum() * beta
        rhs = np.empty((b, P, trait_count))
        for j in range(b):
            # Unnormalized target rows of block j against the genome-wide kernels.
            rows = (RANK**2 * numerators[j]
                    - cross[j] @ cinv @ chromosome_cross.T
                    + cross[j] @ cinv @ full_cross.T) / total
            expected = rows @ theta + cross[j] @ sigma
            rhs[j] = expected[:, None] + noise * np.sqrt(sizes[j]) * rng.normal(size=(P, trait_count))
        chunks.append(ChromosomeMoments(
            chromosome=str(chromosome), cohort_identity="synthetic", annotation_names=("all",),
            trait_names=tuple(f"t{i}" for i in range(trait_count)), num_basis=Q, n_samples=RANK,
            residual_rank=RANK, block_ids=ids, block_masses=masses, block_directed=numerators,
            block_genetic_rhs=rhs, block_genetic_residual=cross,
            block_variant_counts=np.asarray(sizes, dtype=np.int64)))
    full_cross_normalized = full_cross / total
    residual_rhs = (full_cross_normalized.T @ theta + gram @ sigma)[:, None]
    return chunks, residual_rhs


def _options(residual_rhs):
    gram, traces = _residual()
    return dict(residual_gram=gram, residual_traces=traces, residual_rhs=residual_rhs,
                residual_names=("one", "e"))


def _fits(chunks, residual_rhs, normalization):
    gram, traces = _residual()
    return fit_transferred_chromosome_models(
        chunks, chunks, standard_errors="jackknife",
        reference_residual_gram=gram, reference_residual_traces=traces,
        reference_same_person=np.zeros((P * len(chunks[0].annotation_names),) * 2),
        residual_gram=gram, residual_traces=traces,
        residual_rhs=residual_rhs, residual_names=("one", "e"),
        deletion_normalization=normalization)["full"]


def test_retained_target_gram_and_correction_reduce_to_the_full_formulas():
    rng = np.random.default_rng(3)
    numerator = rng.normal(size=(4, 4))
    full = np.array([5.0, 5.0, 9.0, 9.0])
    retained = np.array([4.0, 4.0, 6.0, 6.0])
    # Nothing deleted: the symmetrized numerator over the full masses.
    np.testing.assert_allclose(
        retained_target_gram(numerator, full, full),
        0.5 * (numerator + numerator.T) / np.outer(full, full), rtol=1e-15)
    oriented = numerator / np.outer(retained, full)
    np.testing.assert_allclose(
        retained_target_gram(numerator, retained, full, scale=7.0),
        7.0 * 0.5 * (oriented + oriented.T), rtol=1e-15)
    with pytest.raises(ValueError):
        retained_target_gram(numerator, retained, -full)
    with pytest.raises(ValueError):
        resolve_deleted_gram_normalization("both")
    # Routes that solve rows by columns default to the directed replicate; the
    # others keep "full_source" and refuse "target_source".
    assert resolve_deleted_gram_normalization(None) == "full_source"
    assert resolve_deleted_gram_normalization(None, target_source=True) == "target_source"
    with pytest.raises(ValueError, match="not available"):
        resolve_deleted_gram_normalization("target_source")
    # Different-person correction: equal source masses are the old formula bit
    # for bit; otherwise rows keep the retained masses and columns the full ones.
    scalars = rng.normal(size=(5, 2, 2))
    exposure = rng.normal(size=(3, 3)); exposure = exposure + exposure.T
    keep = np.array([True, False, True, True, True])
    masses = np.array([4.0, 6.0]); source = np.array([5.0, 9.0])
    old = different_person_correction(scalars, exposure, masses=masses, retained=keep)
    np.testing.assert_array_equal(
        different_person_correction(scalars, exposure, masses=masses, retained=keep,
                                    source_masses=masses), old)
    summed = scalars[keep].sum(axis=0) / np.outer(masses, source)
    np.testing.assert_allclose(
        different_person_correction(scalars, exposure, masses=masses, retained=keep,
                                    source_masses=source),
        np.kron(0.5 * (summed + summed.T), exposure), rtol=1e-14)


def test_noiseless_replicates_recover_the_coefficients_only_with_full_source_masses():
    """Unequal blocks: every replicate of exact moments returns the generating
    coefficients with the full-source normalization; the retained-mass
    normalization drifts with the deleted block's size (fails this test)."""
    rng = np.random.default_rng(11)
    sizes = ([40, 700, 130, 25], [300, 90, 1500, 60, 220])
    theta = np.array([0.30, 0.05, 0.12])
    sigma = np.array([0.6, -0.02])
    chunks, residual_rhs = _chromosomes(sizes, theta=theta, sigma=sigma, rng=rng)
    truth = np.r_[theta, sigma]
    options = _options(residual_rhs)
    full = joint_chromosome_equations(chunks, **options)
    np.testing.assert_allclose(np.linalg.solve(full.matrix, full.rhs), truth, rtol=1e-12, atol=1e-14)
    shares = np.concatenate([np.asarray(s, dtype=float) for s in sizes]) / sum(map(sum, sizes))
    drift = []
    for block in range(len(shares)):
        new = joint_chromosome_equations(chunks, **options, deleted_blocks=(block,))
        np.testing.assert_allclose(np.linalg.solve(new.matrix, new.rhs), truth, rtol=1e-11, atol=1e-13)
        old = joint_chromosome_equations(chunks, **options, deleted_blocks=(block,),
                                         deletion_normalization="retained")
        drift.append(np.linalg.solve(old.matrix, old.rhs) - truth)
    drift = np.asarray(drift)
    # The retained-mass replicates shrink the genetic coefficients roughly in
    # proportion to the deleted share, so their deviation tracks block size.
    slope = np.polyfit(shares, drift[:, 0], 1)[0]
    assert slope < -0.5 * theta[0]
    assert np.corrcoef(shares, drift[:, 0])[0, 1] < -0.95
    # Through the model fit: zero jackknife variance with the fix (all
    # replicates equal the estimate), a spurious one without it.
    fixed = _fits(chunks, residual_rhs, None)
    np.testing.assert_allclose(fixed.loo_coefficients, np.broadcast_to(truth, fixed.loo_coefficients.shape),
                               rtol=1e-11, atol=1e-13)
    assert np.max(np.abs(fixed.jackknife_covariance)) < 1e-20
    assert fixed.uncertainty["deletion_normalization"] == (
        "retained_target_rows_full_source_columns_directed_v3")
    averaged = _fits(chunks, residual_rhs, "full_source")
    np.testing.assert_allclose(averaged.loo_coefficients, fixed.loo_coefficients, rtol=1e-11, atol=1e-13)
    assert averaged.uncertainty["deletion_normalization"] == "retained_target_rows_full_source_columns_v2"
    legacy = _fits(chunks, residual_rhs, "retained")
    assert legacy.jackknife_covariance[0, 0] > 1e-6
    np.testing.assert_array_equal(legacy.coefficients, fixed.coefficients)


def test_balanced_blocks_leave_point_estimates_and_standard_errors_unchanged():
    """Equal blocks: both normalizations shift every replicate by about the
    same amount, so point estimates are identical and standard errors agree
    to O(1/B) (here B = 200, as in the paper's fits)."""
    rng = np.random.default_rng(29)
    sizes = ([2000] * 90, [2000] * 110)
    theta = np.array([0.30, 0.05, 0.12])
    sigma = np.array([0.6, -0.02])
    chunks, residual_rhs = _chromosomes(sizes, theta=theta, sigma=sigma, rng=rng, noise=0.02)
    fixed = _fits(chunks, residual_rhs, None)
    legacy = _fits(chunks, residual_rhs, "retained")
    np.testing.assert_array_equal(fixed.coefficients, legacy.coefficients)
    # N x E rows have no standard error on this route (NaN in both).
    finite = np.isfinite(fixed.standard_errors)
    assert np.array_equal(finite, np.isfinite(legacy.standard_errors)) and finite[:P].all()
    ratio = fixed.standard_errors[finite] / legacy.standard_errors[finite]
    assert np.all(np.abs(ratio - 1.0) < 0.01), ratio
    # The retained-mass replicates are shrunk by m/M = (B - 1)/B about their mean.
    np.testing.assert_allclose(ratio, 200 / 199, rtol=2e-3)
    # The replicates move together: the shift is nearly common to all blocks.
    shift = fixed.loo_coefficients - legacy.loo_coefficients
    spread = np.std(fixed.loo_coefficients, axis=0)
    assert np.all(np.std(shift, axis=0) < 0.02 * spread)


def _two_annotation_chromosomes(rng, *, theta, sigma):
    """Exact moments with two overlapping annotations whose shares vary over blocks.

    Block j's directed numerator holds its own SNPs of annotation k (mass m_jk)
    against every SNP of annotation l on its chromosome (mass m_cl):
    N_j = m_jk m_cl B + A_j, with B symmetric and the perturbations A_j summing
    to zero over the chromosome. Each chromosome's total is then symmetric, as
    the population value is, while a block's numerator is not. The RHS is the
    expectation of each block's moments under the generating coefficients.
    """
    k_count = 2
    c = k_count * P
    gram, _ = _residual()
    cinv = np.linalg.inv(gram)
    root = rng.normal(size=(c, c))
    base = (root @ root.T / c + np.eye(c)) / RANK
    beta = rng.uniform(0.2, 1.0, size=(c, H))
    sizes = ([40, 700, 130, 25], [300, 90, 1500, 60, 220])
    masses = [np.column_stack([np.asarray(s, float) * rng.uniform(0.6, 1.0, len(s)),
                               np.asarray(s, float) * rng.uniform(0.05, 0.9, len(s))]) for s in sizes]
    full = sum(m.sum(axis=0) for m in masses)
    source_inverse = np.repeat(1.0 / full, P)
    numerators, crosses = [], []
    for block_masses in masses:
        chromosome = block_masses.sum(axis=0)
        rows = np.repeat(block_masses, P, axis=1)
        columns = np.repeat(chromosome, P)
        extra = rng.normal(scale=0.05, size=(len(block_masses), c, c)) * base.max()
        extra -= extra.mean(axis=0)
        numerators.append(rows[:, :, None] * columns[None, None, :] * base[None] / RANK + extra * 1e3)
        crosses.append(rows[:, :, None] * beta[None])
    full_cross = sum(x.sum(axis=0) for x in crosses)
    chunks, block_id = [], 0
    for chromosome, (block_masses, numerator, cross) in enumerate(zip(masses, numerators, crosses), 1):
        b = len(block_masses)
        chromosome_cross = cross.sum(axis=0)
        rhs = np.empty((b, c, 1))
        for j in range(b):
            rows = (RANK**2 * numerator[j] - cross[j] @ cinv @ chromosome_cross.T
                    + cross[j] @ cinv @ full_cross.T) * source_inverse[None, :]
            rhs[j, :, 0] = rows @ theta + cross[j] @ sigma
        chunks.append(ChromosomeMoments(
            chromosome=str(chromosome), cohort_identity="synthetic", annotation_names=("a", "b"),
            trait_names=("t0",), num_basis=Q, n_samples=RANK, residual_rank=RANK,
            block_ids=np.arange(block_id, block_id + b), block_masses=block_masses,
            block_directed=numerator, block_genetic_rhs=rhs, block_genetic_residual=cross,
            block_variant_counts=np.asarray(sizes[chromosome - 1], dtype=np.int64)))
        block_id += b
    residual_rhs = ((full_cross * source_inverse[:, None]).T @ theta + gram @ sigma)[:, None]
    return chunks, residual_rhs


def test_replicates_with_two_annotations_are_exact_only_rows_by_columns():
    """Overlapping annotations whose shares vary over blocks: every replicate of
    exact moments returns the generating coefficients when it is solved rows by
    columns; the average of the two orientations drifts with the block's
    composition and inflates the jackknife."""
    rng = np.random.default_rng(5)
    theta = np.array([0.30, 0.05, 0.12, 0.10, 0.02, 0.04])
    sigma = np.array([0.6, -0.02])
    chunks, residual_rhs = _two_annotation_chromosomes(rng, theta=theta, sigma=sigma)
    truth = np.r_[theta, sigma]
    options = _options(residual_rhs)
    blocks = np.concatenate([x.block_ids for x in chunks])
    # The chromosome totals are symmetric, the blocks are not.
    for x in chunks:
        total = x.block_directed.sum(axis=0)
        np.testing.assert_allclose(total, total.T, rtol=1e-12, atol=1e-12 * np.abs(total).max())
        assert np.abs(x.block_directed[0] - x.block_directed[0].T).max() > 1e-3 * np.abs(x.block_directed[0]).max()
    full = joint_chromosome_equations(chunks, **options)
    np.testing.assert_allclose(np.linalg.solve(full.matrix, full.rhs), truth, rtol=1e-10, atol=1e-13)
    drift = []
    for block in blocks:
        oriented = joint_chromosome_equations(chunks, **options, deleted_blocks=(int(block),))
        assert oriented.target_source
        np.testing.assert_allclose(np.linalg.solve(oriented.matrix, oriented.rhs), truth, rtol=1e-9, atol=1e-12)
        averaged = joint_chromosome_equations(chunks, **options, deleted_blocks=(int(block),),
                                              deletion_normalization="full_source")
        drift.append(np.linalg.solve(averaged.matrix, averaged.rhs) - truth)
    drift = np.asarray(drift)
    assert np.max(np.abs(drift[:, :len(theta)]) / np.abs(theta)) > 0.01
    fits = {name: _fits(chunks, residual_rhs, name) for name in (None, "full_source")}
    np.testing.assert_array_equal(fits[None].coefficients, fits["full_source"].coefficients)
    assert np.max(np.abs(fits[None].jackknife_covariance)) < 1e-18
    assert np.max(np.diag(fits["full_source"].jackknife_covariance)[:len(theta)]) > 1e-8
