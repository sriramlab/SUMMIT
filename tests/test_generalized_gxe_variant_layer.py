"""The variant layer of a SUMMIT-GxE aggregate reference: fits on some of its target SNPs, and merged blocks.

The layer keeps, per SNP, its intercept LD scores and a minor-allele-frequency stratum, and per stratum ratio
matrices, with which the reference can subtract the rows of SNPs that a fit leaves out. The tests check the layer's
arrays against the stored per-SNP panel, restrictions and block merges against their exact counterparts, the
target-by-source equations of a restricted fit against explicit kernels, and that fits without these options are
unchanged. Synthetic data only.
"""

from __future__ import annotations

import dataclasses
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from summit.context.masses import annotation_masses as exact_annotation_masses
from summit.context.oracle import retained_target_gram, target_source_gram
from summit.context.target_jackknife import solve_target_equations
from summit.ldscore.generalized_gxe_fit_v1 import (
    assemble_generalized_gxe_normal_equations_v1,
    fit_generalized_gxe_variant_model_v1,
)
from summit.ldscore.generalized_gxe_reference_v1 import (
    load_generalized_gxe_variant_reference_v1,
    write_generalized_gxe_variant_reference_v1,
)
from summit.ldscore.generalized_gxe_probe_noise import ProbeNoiseWarning
from summit.ldscore.generalized_gxe_variant_cli import main as reference_main
from summit.ldscore.generalized_gxe_variant_layer import (
    NO_STRATUM,
    TargetRestrictionNote,
    PROJECTED_SHARE,
    dropped_target_rows,
    layer_unit_share,
    merge_generalized_gxe_reference_blocks_v1,
    merge_generalized_gxe_trait_blocks_v1,
    restrict_generalized_gxe_reference_targets_v1,
    unit_same_person_share,
)
from test_generalized_gxe_aggregate_reference import _native_available, _ordered_block_sums, _reference, _threads, _workflow
from test_generalized_gxe_fp32 import needs_fp32


def _layer_available() -> bool:
    if not _native_available():
        return False
    from summit import gxeldcore

    return hasattr(gxeldcore.GeneralizedGxELDScoreDirectContext, "configure_variant_layer")


needs_layer = pytest.mark.skipif(not _layer_available(), reason="needs the native module with the variant layer")

N, M, BLOCKS, SPLIT = 900, 160, 8, 100
CHROMOSOMES = ("1", "2")


def _ld_case(tmp_path: Path, seed: int):
    """Genotypes with LD: runs of 1 to 16 SNPs share a latent haplotype factor, so LD scores vary eightfold.

    Two chromosomes (the first SPLIT SNPs, then the rest), two exposures independent of the genotypes, fixed effects
    for the exposures and their squares (genotype PCs of so few people would remove the long runs' LD), two SNP classes, and one trait with additive and G x E
    effects.
    """
    from bed_reader import to_bed
    from scipy.stats import norm

    rng = np.random.default_rng(seed)
    sizes = []
    while sum(sizes) < M:
        sizes.append(int(rng.choice([1, 2, 4, 8, 16])))
    run = np.repeat(np.arange(len(sizes)), sizes)[:M]
    frequency = rng.uniform(0.05, 0.5, size=M)
    threshold = norm.ppf(frequency)

    def haplotypes():
        shared = rng.normal(size=(N, len(sizes)))[:, run]
        return (np.sqrt(0.9) * shared + np.sqrt(0.1) * rng.normal(size=(N, M)) < threshold).astype(float)

    raw = haplotypes() + haplotypes()
    raw[0], raw[1], raw[2] = 0.0, 1.0, 2.0
    prefix = tmp_path / "ld_case"
    to_bed(str(prefix) + ".bed", raw, properties={
        "chromosome": [CHROMOSOMES[int(index >= SPLIT)] for index in range(M)],
        "sid": [f"rs{index + 1:04d}" for index in range(M)],
        "bp_position": [1000 * (index + 1) for index in range(M)],
    })
    genotype = raw - raw.mean(axis=0)
    genotype = np.asfortranarray(genotype * np.sqrt((N - 1) / np.sum(genotype * genotype, axis=0)))
    exposures = rng.normal(size=(N, 2))
    exposures = (exposures - exposures.mean(axis=0)) / exposures.std(axis=0)
    basis = np.asfortranarray(np.column_stack([np.ones(N), exposures]))
    design = np.column_stack([np.ones(N), exposures, exposures**2])
    fixed = np.asfortranarray(np.linalg.qr(design)[0])
    annotations = np.zeros((M, 2))
    annotations[np.arange(M), (np.minimum(frequency, 1 - frequency) < 0.2).astype(int)] = 1.0
    beta = rng.normal(scale=np.sqrt(0.3 / M), size=M)
    gamma = rng.normal(scale=np.sqrt(0.1 / M), size=M)
    trait = genotype @ beta + exposures[:, 0] * (genotype @ gamma) + rng.normal(scale=np.sqrt(0.6), size=N)
    return prefix, genotype, basis, fixed, annotations, np.asfortranarray(trait[:, None]), run


def _annotation_kinds(kind: str, annotations: np.ndarray) -> np.ndarray:
    if kind == "disjoint":
        return annotations
    rng = np.random.default_rng(77)
    # Overlapping fractional weights; every SNP keeps some.
    weights = rng.uniform(0.2, 1.3, size=annotations.shape) * (rng.uniform(size=annotations.shape) < 0.75)
    weights[:, 0] = np.maximum(weights[:, 0], 0.4)
    return np.ascontiguousarray(weights)


@pytest.fixture(scope="module", params=("disjoint", "overlap"))
def built(request, tmp_path_factory):
    """One reference with its panel and layer, one trait summary, and the inputs."""
    if not _layer_available():
        pytest.skip("needs the native module with the variant layer")
    wf = _workflow()
    root = tmp_path_factory.mktemp(f"layer_{request.param}")
    prefix, genotype, basis, fixed, annotations, phenotypes, run_ids = _ld_case(root, 9100)
    annotations = _annotation_kinds(request.param, annotations)
    data = (prefix, genotype, basis, fixed, annotations, phenotypes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run, axes = _reference(wf, data, blocks=BLOCKS, include_directional_panel=True, variant_strata=4)
    block_ids, labels, residual, residual_names, names = axes

    def trait(**options):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            summary, _, _ = wf.run_trait_batch(
                axes=wf.read_plink_axes(prefix), reference_run=options.pop("run", run), basis=basis, fixed=fixed,
                annotations=annotations, annotation_names=names, inference_block_ids=block_ids,
                inference_block_labels=labels, phenotypes=phenotypes, trait_names=("trait",),
                residual_basis=residual, residual_names=residual_names, **options)
        return summary

    return dict(kind=request.param, wf=wf, data=data, run=run, runs=run_ids, reference=run.artifact, block_ids=block_ids,
                labels=labels, trait=trait, summary=trait())


def _quiet_fit(reference, trait, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_generalized_gxe_variant_model_v1(reference, trait, **options)


# ------------------------------------------------------------------ the layer


def test_layer_arrays_match_the_stored_panel(built) -> None:
    reference = built["reference"]
    annotations = built["data"][4]
    panel = reference.directional_ldscores
    p, k = len(reference.component_index.pair_index), annotations.shape[1]
    # The workflow reference carries the projection moments, so the layer nets out the share of D + kron(1, H).
    assert reference.manifest["variant_layer"]["ldscores"]["same_person_share"] == PROJECTED_SHARE
    unit = unit_same_person_share(reference.same_person, reference.annotation_masses, reference.residual_rank, p,
                                  reference.projection_cross_moments)
    np.testing.assert_array_equal(unit, layer_unit_share(reference))
    shares = annotations / annotations.sum(axis=1, keepdims=True)
    expected = panel[:, 0, ::p] - shares @ unit[:, 0, ::p]
    np.testing.assert_allclose(reference.variant_layer_ldscores, expected, rtol=0,
                               atol=2e-7 * np.max(np.abs(panel[:, 0, ::p])))
    assert np.array_equal(reference.variant_layer_partition, (np.arange(M) >= SPLIT).astype(np.uint16))
    assert reference.manifest["variant_layer"]["partitions"]["labels"] == list(CHROMOSOMES)
    assert reference.variant_layer_ids[0] == b"rs0001" and reference.variant_layer_position[-1] == 1000 * M
    # Strata: quartiles of the minor allele frequency within chromosome and annotation.
    frequency = reference.affine_mean / 2.0
    maf = np.minimum(frequency, 1.0 - frequency)
    for chromosome in (0, 1):
        for annotation in range(k):
            member = (reference.variant_layer_partition == chromosome) & (annotations[:, annotation] > 0)
            edges = np.quantile(maf[member], [0.25, 0.5, 0.75])
            np.testing.assert_allclose(reference.variant_layer_edges[chromosome, annotation], edges, rtol=1e-12)
            strata = reference.variant_layer_stratum[member, annotation]
            np.testing.assert_array_equal(strata, np.searchsorted(
                reference.variant_layer_edges[chromosome, annotation], maf[member], side="right"))
    assert np.all(reference.variant_layer_stratum[annotations == 0] == NO_STRATUM)
    # Dropping every SNP of the reference gives back its block sums' total.
    everything, mass = dropped_target_rows(reference, np.ones(M, dtype=bool))
    total = reference.directed_numerator
    np.testing.assert_allclose(everything.sum(axis=0), total, rtol=0, atol=2e-6 * np.max(np.abs(total)))
    np.testing.assert_allclose(mass, reference.block_annotation_mass, rtol=1e-12)


def test_a_restriction_that_drops_nothing_returns_the_reference(built) -> None:
    reference = built["reference"]
    assert restrict_generalized_gxe_reference_targets_v1(reference, exclude_snps=[]) is reference
    assert restrict_generalized_gxe_reference_targets_v1(
        reference, snps=[value.decode() for value in reference.variant_layer_ids]) is reference
    plain = _quiet_fit(reference, built["summary"])
    same = _quiet_fit(reference, built["summary"], exclude_snps=np.zeros(M, dtype=bool))
    for name in ("raw_coefficients", "raw_covariance", "raw_loo_coefficients", "raw_standard_errors", "normal_matrix"):
        np.testing.assert_array_equal(getattr(plain, name), getattr(same, name))
    assert "target_matching" not in same.manifest


def test_restricted_block_sums_are_close_to_the_panel_sums(built) -> None:
    reference = built["reference"]
    annotations = built["data"][4]
    # Drop SNPs of the long runs (high LD scores) more often, as a study missing low-quality regions would.
    long_run = np.bincount(built["runs"])[built["runs"]] >= 8
    drop = np.random.default_rng(5).uniform(size=M) < np.where(long_run, 0.25, 0.05)
    ids = [value.decode() for value in reference.variant_layer_ids[drop]]
    restricted = restrict_generalized_gxe_reference_targets_v1(reference, exclude_snps=ids + ["rs_unknown"])
    kept = annotations * ~drop[:, None]
    np.testing.assert_array_equal(restricted.annotation_masses, exact_annotation_masses(kept))
    np.testing.assert_array_equal(restricted.source_masses, reference.annotation_masses)
    np.testing.assert_array_equal(restricted.source_directed_numerator, reference.directed_numerator)
    record = restricted.target_restriction
    assert record["dropped_variants"] == int(drop.sum())
    assert record["unmatched_ids"] == {"snps": 0, "exclude_snps": 1}
    exact = _ordered_block_sums(reference.directional_ldscores, kept, built["block_ids"], BLOCKS)
    p = len(reference.component_index.pair_index)
    # The intercept entries are the stored LD scores themselves (float32).
    np.testing.assert_allclose(restricted.block_directed_numerator[:, ::p, ::p], exact[:, ::p, ::p], rtol=0,
                               atol=1e-6 * np.max(np.abs(exact[:, ::p, ::p])))
    # Better than apportioning each block's rows by the weight it keeps, which needs no layer.
    share = np.divide(restricted.block_annotation_mass, reference.block_annotation_mass,
                      out=np.zeros_like(restricted.block_annotation_mass), where=reference.block_annotation_mass > 0)
    by_weight = reference.block_directed_numerator * np.repeat(share, p, axis=1)[:, :, None]
    error = np.linalg.norm(restricted.block_directed_numerator - exact)
    assert error < 0.8 * np.linalg.norm(by_weight - exact)
    # Restrictions compose, and the order does not matter beyond rounding.
    first, second = drop & (np.arange(M) < 80), drop & (np.arange(M) >= 80)
    steps = restrict_generalized_gxe_reference_targets_v1(
        restrict_generalized_gxe_reference_targets_v1(reference, exclude_snps=first), exclude_snps=second)
    np.testing.assert_allclose(steps.block_directed_numerator, restricted.block_directed_numerator, rtol=0,
                               atol=1e-12 * np.max(np.abs(reference.block_directed_numerator)))
    np.testing.assert_array_equal(steps.source_directed_numerator, reference.directed_numerator)
    with pytest.raises(ValueError, match="one string"):
        restrict_generalized_gxe_reference_targets_v1(reference, snps="rs0001")


def test_dropping_a_whole_block_class_is_exact(built) -> None:
    """The control variate gives back a block's own rows when the block loses all its SNPs of a class."""
    reference = built["reference"]
    annotations = built["data"][4]
    p = len(reference.component_index.pair_index)
    drop = (built["block_ids"] == 5) & (annotations[:, 1] > 0) & (annotations[:, 0] == 0)
    restricted = restrict_generalized_gxe_reference_targets_v1(reference, exclude_snps=drop)
    exact = _ordered_block_sums(reference.directional_ldscores, annotations * ~drop[:, None], built["block_ids"], BLOCKS)
    if built["kind"] == "disjoint":
        assert not np.any(restricted.block_directed_numerator[5, p:])
    np.testing.assert_allclose(restricted.block_directed_numerator[5], exact[5], rtol=0,
                               atol=1e-5 * np.max(np.abs(exact[5])))
    untouched = np.arange(BLOCKS) != 5
    np.testing.assert_array_equal(restricted.block_directed_numerator[untouched],
                                  reference.block_directed_numerator[untouched])


# -------------------------------------------------- target-by-source equations


def test_target_source_equations_recover_the_effects_and_the_average_does_not() -> None:
    """With explicit kernels, the moments of some SNPs have the target-by-source matrix as their expectation."""
    rng = np.random.default_rng(31)
    n, m = 120, 60
    # SNPs in correlated runs; the kept ones have systematically lower LD.
    shared = rng.normal(size=(n, 6))
    load = np.where(np.arange(m) < 30, 0.9, 0.2)
    x = shared[:, np.arange(m) % 6] * load + rng.normal(size=(n, m)) * np.sqrt(1 - load**2)
    x = (x - x.mean(0)) / x.std(0)
    exposure = rng.normal(size=n)
    keep = (np.arange(m) >= 30) | (np.arange(m) % 5 == 0)
    classes = np.arange(m) % 2
    factors = [np.ones(n), exposure]

    def kernels(mask):
        out = []
        for k in (0, 1):
            g = x[:, mask & (classes == k)]
            for f in factors:
                w = f[:, None] * g
                out.append(w @ w.T)
        return out

    full, kept = kernels(np.ones(m, bool)), kernels(keep)
    source = np.repeat([np.sum(classes == k) for k in (0, 1)], 2).astype(float)
    target = np.repeat([np.sum(keep & (classes == k)) for k in (0, 1)], 2).astype(float)
    numerator = np.array([[np.sum(a * b) for b in full] for a in kept])
    every_row = np.array([[np.sum(a * b) for b in full] for a in full])
    theta, psi = np.array([0.3, 0.1, 0.2, 0.05]), 0.35
    cross = np.array([np.trace(a) for a in kept]) / target
    gram = target_source_gram(numerator, target, source, every_row)
    rhs = np.array([sum(t / s * np.sum(a * b) for t, s, b in zip(theta, source, full)) for a in kept]) / target
    rhs = np.append(rhs + psi * cross, sum(t / s * np.trace(b) for t, s, b in zip(theta, source, full)) + psi * n)
    full_cross = np.array([np.trace(b) for b in full]) / source
    matrix = np.block([[gram, cross[:, None]], [full_cross[None], np.array([[float(n)]])]])
    np.testing.assert_allclose(np.linalg.solve(matrix, rhs), np.append(theta, psi), rtol=1e-9)
    averaged = matrix.copy()
    averaged[:4, :4] = retained_target_gram(numerator, target, source)
    truth = np.append(theta, psi)
    assert np.max(np.abs(np.linalg.solve(averaged, rhs) - truth) / truth) > 0.01
    # The random-vector noise of the full numerator is averaged over both orientations, as in a full fit.
    noise = rng.normal(size=every_row.shape)
    np.testing.assert_allclose(
        target_source_gram(every_row + noise, source, source, every_row + noise),
        retained_target_gram(every_row + noise, source, source), rtol=1e-12)
    with pytest.raises(ValueError, match="disagree"):
        target_source_gram(numerator, target, source, every_row[:2])


def test_restricted_fit_uses_the_target_source_system(built) -> None:
    reference, summary = built["reference"], built["summary"]
    drop = np.random.default_rng(11).uniform(size=M) < 0.2
    restricted = restrict_generalized_gxe_reference_targets_v1(reference, exclude_snps=drop)
    fit = _quiet_fit(reference, summary, exclude_snps=drop)
    c = len(reference.component_index)
    p = len(reference.component_index.pair_index)
    m_kept, m_full = np.repeat(restricted.annotation_masses, p), np.repeat(reference.annotation_masses, p)
    full = reference.directed_numerator / np.outer(m_full, m_full)
    expected = reference.residual_rank**2 * (
        restricted.directed_numerator / np.outer(m_kept, m_full) + 0.5 * (full.T - full))
    np.testing.assert_allclose(fit.normal_matrix[:c, :c], expected, rtol=1e-10)
    assert np.max(np.abs(expected - expected.T)) > 1e-6 * np.max(np.abs(expected))
    np.testing.assert_array_equal(fit.normal_matrix[:c, c:], fit.normal_matrix[c:, :c].T)
    np.testing.assert_allclose(fit.normal_matrix @ fit.raw_coefficients, fit.normal_rhs, rtol=0,
                               atol=1e-8 * np.max(np.abs(fit.normal_rhs)))
    assert fit.manifest["solve"]["policy"] == "raw_rank_checked_target_source_v1"
    matching = fit.manifest["target_matching"]
    assert matching["target_restriction"]["dropped_variants"] == int(drop.sum())
    assert sum(matching["jackknife_block_sizes"]) == int((~drop).sum())
    assert np.all(np.isfinite(fit.raw_standard_errors[:c])) and np.all(fit.raw_standard_errors[:c] > 0)
    # A replicate drops one block's rows and keeps the source side.
    label = reference.block_labels[2]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from summit.ldscore.generalized_gxe_variant_layer import align_generalized_gxe_trait_targets_v1
        aligned = align_generalized_gxe_trait_targets_v1(restricted, summary)
        deleted = assemble_generalized_gxe_normal_equations_v1(restricted, aligned, deleted_blocks=(label,))
    assert deleted.target_source
    np.testing.assert_array_equal(solve_target_equations(deleted).coefficients, fit.raw_loo_coefficients[2])


def test_exact_panel_restriction_and_layer_restriction_fit_alike(built) -> None:
    """Estimates from the layer stay within a small part of a standard error of those from the per-SNP panel."""
    reference, summary = built["reference"], built["summary"]
    annotations = built["data"][4]
    drop = np.random.default_rng(23).uniform(size=M) < 0.1
    layered = restrict_generalized_gxe_reference_targets_v1(reference, exclude_snps=drop)
    exact = _ordered_block_sums(
        reference.directional_ldscores, annotations * ~drop[:, None], built["block_ids"], BLOCKS)
    directed = exact.sum(axis=0)
    p = len(reference.component_index.pair_index)
    gram = target_source_gram(directed, np.repeat(layered.annotation_masses, p), np.repeat(layered.source_masses, p),
                              reference.directed_numerator, scale=float(reference.residual_rank**2))
    shift = layered.directed_numerator - directed
    by_panel = dataclasses.replace(
        layered, block_directed_numerator=exact, directed_numerator=directed, symmetric_numerator=0.5 * (directed + directed.T),
        genetic_gram=gram, probe_directed_numerator=layered.probe_directed_numerator - shift[None])
    a, b = _quiet_fit(layered, summary), _quiet_fit(by_panel, summary)
    c = len(reference.component_index)
    assert np.max(np.abs(a.raw_coefficients[:c] - b.raw_coefficients[:c]) / b.raw_standard_errors[:c]) < 0.25


def test_trait_pass_on_the_kept_snps_equals_the_summed_trait(built) -> None:
    reference, summary = built["reference"], built["summary"]
    drop = np.random.default_rng(29).uniform(size=M) < 0.2
    kept_trait = built["trait"](exclude_snps=drop)
    direct, summed = _quiet_fit(reference, kept_trait, exclude_snps=drop), _quiet_fit(reference, summary, exclude_snps=drop)
    np.testing.assert_allclose(direct.raw_coefficients, summed.raw_coefficients, rtol=1e-9,
                               atol=1e-9 * np.max(np.abs(summed.raw_coefficients)))
    c = len(reference.component_index)
    # Only the trait pass on the kept SNPs has the person-level terms that the N x E standard errors need.
    assert np.all(np.isfinite(direct.raw_standard_errors[c + 1:]))
    assert np.all(np.isnan(summed.raw_standard_errors[c + 1:]))
    with pytest.raises(ValueError, match="other target SNPs"):
        _quiet_fit(reference, kept_trait, exclude_snps=np.arange(M) < 3)


# --------------------------------------------------------- blocks


def test_merged_blocks_are_exact_sums_and_chromosomes(built) -> None:
    reference, summary = built["reference"], built["summary"]
    merged = merge_generalized_gxe_reference_blocks_v1(reference, 4)
    np.testing.assert_array_equal(merged.block_directed_numerator, np.add.reduceat(
        reference.block_directed_numerator, [0, 2, 4, 6], axis=0))
    np.testing.assert_array_equal(merged.directed_numerator, reference.directed_numerator)
    trait = merge_generalized_gxe_trait_blocks_v1(summary, merged)
    assert trait.group_ids == merged.block_labels
    np.testing.assert_allclose(trait.group_rhs_unnormalized_num.sum(0), summary.group_rhs_unnormalized_num.sum(0))
    plain = _quiet_fit(reference, summary)
    fewer = _quiet_fit(reference, summary, jackknife_blocks=4)
    np.testing.assert_allclose(fewer.raw_coefficients, plain.raw_coefficients, rtol=1e-12)
    assert fewer.raw_loo_coefficients.shape[0] == 4
    by_chromosome = merge_generalized_gxe_reference_blocks_v1(reference, "chromosome")
    assert by_chromosome.block_labels == ("chr1", "chr2")
    # 160 SNPs in 8 blocks of 20: blocks 0-4 hold chromosome 1's 100 SNPs.
    np.testing.assert_array_equal(by_chromosome.block_target_counts, [SPLIT, M - SPLIT])
    with pytest.raises(ValueError, match="between 2 and"):
        merge_generalized_gxe_reference_blocks_v1(reference, 9)
    with pytest.raises(ValueError, match="one run"):
        merge_generalized_gxe_reference_blocks_v1(reference, ["a", "b"] * 4)


def test_delete_block_replicates_are_fits_on_the_other_snps(built) -> None:
    """A full fit's replicate b is the fit on the SNPs outside block b, rows by columns."""
    reference, summary = built["reference"], built["summary"]
    fit = _quiet_fit(reference, summary)
    averaged = _quiet_fit(reference, summary, deletion_normalization="full_source")
    np.testing.assert_array_equal(fit.raw_coefficients, averaged.raw_coefficients)
    np.testing.assert_array_equal(fit.normal_matrix, averaged.normal_matrix)
    assert fit.manifest["deleted_gram_normalization"].endswith("directed_v3")
    c = len(reference.component_index)
    full = assemble_generalized_gxe_normal_equations_v1(reference, summary)
    for index, label in enumerate(reference.block_labels):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            oriented = assemble_generalized_gxe_normal_equations_v1(reference, summary, deleted_blocks=(label,))
            symmetric = assemble_generalized_gxe_normal_equations_v1(
                reference, summary, deleted_blocks=(label,), deletion_normalization="full_source")
        assert oriented.target_source and not symmetric.target_source
        np.testing.assert_array_equal(solve_target_equations(oriented).coefficients, fit.raw_loo_coefficients[index])
        # The residual rows are the full system's; the genetic rows' average
        # orientation is the full_source system.
        np.testing.assert_array_equal(oriented.matrix[c:], full.matrix[c:])
        np.testing.assert_allclose(0.5 * (oriented.matrix[:c, :c] + oriented.matrix[:c, :c].T),
                                   symmetric.matrix[:c, :c], rtol=1e-12, atol=1e-12 * np.abs(full.matrix).max())
        np.testing.assert_array_equal(oriented.rhs, symmetric.rhs)
    assert np.any(fit.raw_loo_coefficients != averaged.raw_loo_coefficients)


def test_emptied_blocks_leave_the_jackknife(built) -> None:
    reference, summary = built["reference"], built["summary"]
    drop = built["block_ids"] == 3
    with pytest.warns(TargetRestrictionNote, match="1 jackknife block"):
        warnings.simplefilter("ignore", ProbeNoiseWarning)
        fit = fit_generalized_gxe_variant_model_v1(reference, summary, exclude_snps=drop, person_level="off")
    assert fit.raw_loo_coefficients.shape[0] == BLOCKS - 1
    assert reference.block_labels[3] not in fit.manifest["target_matching"]["jackknife_blocks"]
    restricted = restrict_generalized_gxe_reference_targets_v1(reference, exclude_snps=drop)
    assert not np.any(restricted.block_directed_numerator[3])
    annotations = built["data"][4]
    if built["kind"] == "disjoint":
        with pytest.raises(ValueError, match="keeps no SNP of annotation"):
            restrict_generalized_gxe_reference_targets_v1(reference, exclude_snps=annotations[:, 1] > 0)


def test_unequal_blocks_take_the_size_weighted_jackknife(built) -> None:
    """Blocks equal only within each chromosome (four of 25 SNPs, four of 15) use the size-weighted delete-one
    jackknife of summit.core.jackknife; the balanced blocks of the fixture keep equal weights."""
    from summit import gxeldcore
    from summit.core.jackknife import delete_one

    wf = built["wf"]
    prefix, _, basis, fixed, annotations, phenotypes = built["data"]
    block_ids = np.concatenate([np.arange(SPLIT) * 4 // SPLIT, 4 + np.arange(M - SPLIT) * 4 // (M - SPLIT)])
    labels = tuple(f"block_{index}" for index in range(8))
    residual, residual_names, _ = wf.symmetric_context_residual_basis(basis)
    names = tuple(f"annotation_{index}" for index in range(annotations.shape[1]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = wf.run_reference(
            axes=wf.read_plink_axes(prefix), basis=basis,
            basis_names=tuple(f"context_{index}" for index in range(basis.shape[1])), fixed=fixed,
            annotations=annotations, annotation_names=names, inference_block_ids=block_ids,
            inference_block_labels=labels, residual_names=residual_names, probes=16, seed=91, threads=_threads(),
            memory_bytes=1024**3, native_module=gxeldcore, variant_block_width=M // 4, target_precision="fp64")
        summary, _, _ = wf.run_trait_batch(
            axes=wf.read_plink_axes(prefix), reference_run=run, basis=basis, fixed=fixed, annotations=annotations,
            annotation_names=names, inference_block_ids=block_ids, inference_block_labels=labels,
            phenotypes=phenotypes, trait_names=("trait",), residual_basis=residual, residual_names=residual_names)
    fit = _quiet_fit(run.artifact, summary)
    assert fit.manifest["jackknife_weighting"] == "size_weighted_delete_one_v1"
    sizes = np.bincount(block_ids)
    assert sizes.tolist() == [25] * 4 + [15] * 4
    expected = delete_one(fit.raw_coefficients, fit.raw_loo_coefficients, sizes)
    np.testing.assert_allclose(fit.raw_jackknife_covariance, expected.covariance, rtol=1e-10,
                               atol=1e-14 * np.max(np.abs(expected.covariance)))
    assert fit.manifest["uncertainty"]["degrees_of_freedom"]["effective_blocks"] == pytest.approx(expected.n_eff)
    assert expected.n_eff < 8
    balanced = _quiet_fit(built["reference"], built["summary"])
    assert balanced.manifest["jackknife_weighting"] == "equal_weight_delete_one_v1"
    loo = balanced.raw_loo_coefficients
    centered = loo - loo.mean(axis=0)
    np.testing.assert_allclose(balanced.raw_jackknife_covariance, (BLOCKS - 1) / BLOCKS * centered.T @ centered,
                               rtol=1e-12, atol=0)


# --------------------------------------------------------- files and options


def test_layer_and_restriction_survive_writing(built, tmp_path: Path, capsys) -> None:
    reference = built["reference"]
    drop = np.arange(M) % 7 == 0
    restricted = restrict_generalized_gxe_reference_targets_v1(reference, exclude_snps=drop)
    path = write_generalized_gxe_variant_reference_v1(restricted, tmp_path / "restricted")
    loaded = load_generalized_gxe_variant_reference_v1(path)
    for name in ("variant_layer_ldscores", "variant_layer_stratum", "variant_layer_ratio", "variant_layer_ids",
                 "variant_layer_alleles", "target_mask", "source_directed_numerator", "block_directed_numerator"):
        value = getattr(restricted, name)
        assert getattr(loaded, name).dtype == value.dtype
        np.testing.assert_array_equal(getattr(loaded, name), value)
    assert loaded.target_restriction == restricted.target_restriction
    a, b = _quiet_fit(restricted, built["summary"]), _quiet_fit(loaded, built["summary"])
    np.testing.assert_array_equal(a.raw_coefficients, b.raw_coefficients)
    np.testing.assert_array_equal(a.raw_covariance, b.raw_covariance)
    assert reference_main(["inspect", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["variant_layer"] == {"chromosomes": ["1", "2"], "strata_per_chromosome_and_annotation": 4}
    assert report["target_restriction"]["dropped_variants"] == int(drop.sum())


def test_references_without_the_layer_say_so(built) -> None:
    wf, data = built["wf"], built["data"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bare, _ = _reference(wf, data, blocks=BLOCKS, variant_layer=False)
    assert not bare.artifact.has_variant_layer
    # The layer does not change the other outputs, and it does not bring third moments, which are built only on
    # request (test_generalized_gxe_third_moments). Requested, they end the pass-1 blocks at chromosome boundaries,
    # which changes only the order of the sums (same_person does not depend on pass 1).
    assert built["reference"].third_moment_cubic is None and bare.artifact.third_moment_cubic is None
    np.testing.assert_array_equal(bare.artifact.same_person, built["reference"].same_person)
    for name in ("block_directed_numerator", "genetic_gram", "probe_directed_numerator"):
        value = getattr(built["reference"], name)
        np.testing.assert_allclose(getattr(bare.artifact, name), value, rtol=1e-12,
                                   atol=1e-12 * np.max(np.abs(value)))
    with pytest.raises(ValueError, match="no variant layer"):
        restrict_generalized_gxe_reference_targets_v1(bare.artifact, exclude_snps=["rs0001"])
    # Merging runs of blocks needs no layer.
    assert len(merge_generalized_gxe_reference_blocks_v1(bare.artifact, 2).block_labels) == 2


@needs_fp32
@needs_layer
def test_fp32_layer_agrees_with_fp64(tmp_path: Path) -> None:
    wf = _workflow()
    prefix, genotype, basis, fixed, annotations, _, _ = _ld_case(tmp_path, 9100)
    from summit import gxeldcore

    block_ids, labels = wf.balanced_inference_block_ids(M, BLOCKS)
    _, residual_names, _ = wf.symmetric_context_residual_basis(basis)
    runs = {}
    for precision in ("fp64", "fp32"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            runs[precision] = wf.run_reference(
                axes=wf.read_plink_axes(prefix), basis=basis, basis_names=("c0", "c1", "c2"), fixed=fixed,
                annotations=annotations, annotation_names=("a", "b"), inference_block_ids=block_ids,
                inference_block_labels=labels, residual_names=residual_names, probes=16, seed=91, threads=_threads(),
                memory_bytes=1024**3, native_module=gxeldcore, variant_block_width=40, target_precision=precision,
            ).artifact
    a, b = runs["fp32"], runs["fp64"]
    np.testing.assert_array_equal(a.variant_layer_stratum, b.variant_layer_stratum)
    scale = np.max(np.abs(b.variant_layer_ldscores))
    np.testing.assert_allclose(a.variant_layer_ldscores, b.variant_layer_ldscores, rtol=0, atol=1e-5 * scale)


def test_plan_budgets_the_layer(capsys) -> None:
    def plan(*options):
        assert reference_main([
            "plan", "--samples", "300000", "--variants", "450000", "--basis", "10", "--annotations", "4",
            "--nvecs", "128", "--memory-gib", "64", "--genotype-format", "bed", "--num-threads", "8", *options]) == 0
        return json.loads(capsys.readouterr().out)

    default, bare = plan(), plan("--no-variant-layer")
    assert default["variant_layer"] == "stored" and bare["variant_layer"] == "omitted"
    assert "variant_layer" not in bare["work_plan"]["memory"]
    expected = 8 * 22 * 4 * 10 * 55 * 220 + 12 * 450_000 * 4
    assert default["work_plan"]["memory"]["variant_layer"] == expected
    added = default["work_plan"]["output_size_bytes"] - bare["work_plan"]["output_size_bytes"]
    assert added < 100e6
    few = plan("--variant-strata", "5", "--chromosomes", "1")
    assert few["work_plan"]["dimensions"]["S"] == 5 and few["work_plan"]["dimensions"]["partitions"] == 1
    with pytest.raises(SystemExit):
        plan("--variant-strata", "300")
    capsys.readouterr()
