"""Annotation masses summed once, exactly: fractional (continuous, overlapping) annotation weights in SUMMIT-GxE.

The reference and the trait summary sum the same annotations along different paths; the fit requires their masses to be
bit-identical. These tests check that the shared function does not depend on the order of the terms, that 0/1
memberships give the same bits as before, that a reference and a trait summary with continuous overlapping annotations
and deletion groups now fit, and that an older artifact summed another way is refused with one line.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from summit.context.masses import (
    LEGACY_MASSES_MESSAGE,
    annotation_masses,
    differ_only_in_rounding,
    group_annotation_masses,
    matches_annotation_masses,
)
from summit.ldscore.generalized_gxe_fit_v1 import fit_generalized_gxe_variant_model_v1
from summit.ldscore.generalized_gxe_pass1 import (
    ArraySequentialGenotypeOperator,
    GeneralizedGxEPass1Executor,
    NumpyNNOperator,
)
from summit.ldscore.generalized_gxe_pass2 import GeneralizedGxEPass2Executor, NumpyTNOperator
from summit.ldscore.generalized_gxe_reference_v1 import (
    build_generalized_gxe_variant_reference_v1,
    reduce_generalized_gxe_reference_for_inference,
    serialize_generalized_gxe_inference_axes,
)
from summit.ldscore.generalized_gxe_trait_summary import (
    aggregate_generalized_gxe_trait_statistics,
    generalized_gxe_per_variant_trait_statistics,
)
from summit.ldscore.generalized_gxe_variant import (
    GeneralizedGxEPlanInputs,
    GlobalVariantProbeSpec,
    plan_generalized_gxe_variant_work,
)


def _fractional(rng, m):
    """Baseline-LD-like columns: all SNPs, an overlapping 0/1 set, and two overlapping continuous weights, one of them
    0.1 or 0.7 (whose float sums depend on the order of the additions)."""
    return np.column_stack((
        np.ones(m),
        (np.arange(m) % 3 != 0).astype(np.float64),
        rng.uniform(0.0, 1.0, m) * (np.arange(m) % 4 != 1),
        np.where(np.arange(m) % 2 == 0, 0.1, 0.7),
    ))


def test_masses_are_correctly_rounded_and_order_free():
    rng = np.random.default_rng(20261219)
    a = _fractional(rng, 5001)
    masses = annotation_masses(a)
    assert np.array_equal(masses, [math.fsum(column) for column in a.T])
    for _ in range(3):
        assert np.array_equal(masses, annotation_masses(a[rng.permutation(len(a))]))
    # the paths that disagreed before: a long-double running sum, pairwise sums and NumPy reductions along SNPs
    paths = (np.cumsum(a.astype(np.longdouble), axis=0)[-1].astype(np.float64), np.sum(a, axis=0),
             np.array([np.sum(column) for column in a.T]))
    assert any(not np.array_equal(path[2:], masses[2:]) for path in paths)
    # 0/1 columns sum to the same integers along every path
    for path in paths:
        assert np.array_equal(path[:2], masses[:2])


def test_group_masses_are_per_group_exact_sums_in_any_order():
    rng = np.random.default_rng(7)
    a = _fractional(rng, 3000)
    groups = rng.integers(0, 6, len(a))
    masses = group_annotation_masses(a, groups, 7)
    expected = np.array([[math.fsum(a[groups == g, k]) for k in range(a.shape[1])] for g in range(7)])
    assert np.array_equal(masses, expected)                       # group 6 is empty: zero masses
    order = rng.permutation(len(a))
    assert np.array_equal(masses, group_annotation_masses(a[order], groups[order], 7))
    binary = a[:, :2]
    scatter = np.zeros((7, 2))
    np.add.at(scatter, groups, binary)
    assert np.array_equal(group_annotation_masses(binary, groups, 7), scatter)


def test_consistency_checks_accept_exact_and_numpy_sums():
    rng = np.random.default_rng(3)
    a = _fractional(rng, 777)
    assert matches_annotation_masses(annotation_masses(a), a)
    assert matches_annotation_masses(np.sum(a, axis=0), a)
    assert not matches_annotation_masses(annotation_masses(a) * (1 + 1e-9), a)
    near = np.nextafter(annotation_masses(a), np.inf)
    assert differ_only_in_rounding(near, annotation_masses(a))
    assert not differ_only_in_rounding(annotation_masses(a), annotation_masses(a))
    assert not differ_only_in_rounding(annotation_masses(a) * 1.001, annotation_masses(a))


def _reference(genotype, basis, fixed, annotations, names, block_ids, block_labels, masses):
    probe_spec = GlobalVariantProbeSpec(88173, 5, 17)
    plan = plan_generalized_gxe_variant_work(GeneralizedGxEPlanInputs(
        num_samples=genotype.shape[0], num_variants=genotype.shape[1], num_basis=basis.shape[1],
        num_annotations=annotations.shape[1], num_probes=probe_spec.probe_count, memory_limit_bytes=512 * 1024**2,
        genotype_format="bed", fixed_effect_rank=fixed.shape[1], preferred_variant_block_width=5,
        preferred_rhs_tile_columns=3 * basis.shape[1] ** 2, rhs_policy="tiled"))
    operator = ArraySequentialGenotypeOperator(genotype)
    pass1 = GeneralizedGxEPass1Executor(
        genotype_operator=operator, basis=basis, fixed_effect_basis=fixed, annotations=annotations,
        annotation_names=names, annotation_masses=masses, probe_spec=probe_spec, work_plan=plan,
        nn_operator=NumpyNNOperator(), annotation_tile_width=annotations.shape[1], probe_tile_width=4,
        native_probe_module=False).execute()
    result = GeneralizedGxEPass2Executor(
        pass1_result=pass1, genotype_operator=operator, basis=basis, fixed_effect_basis=fixed,
        annotations=annotations, annotation_names=names, work_plan=plan, tn_operator=NumpyTNOperator(),
        probe_tile_width=3, component_diagonal_sample_tile_width=6).execute()
    block_directed, block_masses, error = reduce_generalized_gxe_reference_for_inference(
        directional_ldscores=result.directional_ldscores, annotations=annotations, variant_block_ids=block_ids,
        block_labels=block_labels)
    axes = serialize_generalized_gxe_inference_axes(
        num_variants=genotype.shape[1], num_samples=genotype.shape[0],
        basis_names=tuple(f"basis_{i}" for i in range(basis.shape[1])), fixed_effect_rank=fixed.shape[1],
        annotation_names=names, annotation_masses=masses, variant_block_ids=block_ids, block_labels=block_labels,
        residual_component_names=("identity",))
    phases = {name: 0.0 for name in ("pass1", "barrier", "pass2", "finalize")}
    return build_generalized_gxe_variant_reference_v1(
        axes=axes, probe_spec=probe_spec,
        genotype_scale_plan={"genotype_scale_policy": "fixture_standardized_v1",
                             "allele_orientation": "fixture_a1_v1"},
        arrays={"directed_numerator": result.directed_numerator, "symmetric_numerator": result.symmetric_numerator,
                "genetic_gram": result.genetic_gram, "block_directed_numerator": block_directed,
                "block_annotation_mass": block_masses, "same_person": result.same_person,
                "directional_ldscores": result.directional_ldscores, "annotations": annotations,
                "component_kernel_diagonal": result.component_kernel_diagonal},
        pass_ledger=result.ledger.to_dict(),
        performance_ledger={"backend": "numpy_fixture", "threads": 1, "affinity": {}, "numa_evidence": {},
                            "phase_wall_seconds": phases, "phase_cpu_seconds": phases, "bytes_read": 0,
                            "gemm_dimensions": [], "peak_rss_bytes": 0, "output_bytes": 0},
        provenance={"fixture": "fractional_annotation_masses"},
        diagnostics={"block_reconstruction_error": error}, mode="composable")


def _cohort(seed=20261219, n=23, m=32):
    rng = np.random.default_rng(seed)
    environment = rng.normal(size=n)
    genotype = np.asfortranarray(rng.normal(size=(n, m)) + 0.25 * environment[:, None])
    basis = np.asfortranarray(np.column_stack((np.ones(n), environment)))
    fixed = np.linalg.qr(np.column_stack((np.ones(n), rng.normal(size=n))))[0]
    annotations = _fractional(rng, m)
    names = ("baseline", "overlap", "continuous", "tenth")
    block_ids = np.arange(m, dtype=np.int64) // 8               # deletion groups of 8 SNPs
    labels = tuple(f"block_{b}" for b in range(4))
    phenotype = rng.normal(size=(n, 1))
    return rng, genotype, basis, fixed, annotations, names, block_ids, labels, phenotype


def _trait(genotype, basis, fixed, annotations, names, block_ids, labels, phenotype):
    per_variant = generalized_gxe_per_variant_trait_statistics(
        genotype=genotype, basis=basis, fixed_basis=fixed, phenotypes=phenotype,
        residual_basis=np.ones((genotype.shape[0], 1)))
    return aggregate_generalized_gxe_trait_statistics(
        per_variant, annotations=annotations, annotation_names=names, variant_group_ids=block_ids,
        group_labels=labels, trait_ids=("trait",), residual_names=("identity",), n_samples=genotype.shape[0])


def test_fractional_overlapping_annotations_fit_end_to_end():
    _, genotype, basis, fixed, annotations, names, block_ids, labels, phenotype = _cohort()
    exact = annotation_masses(annotations)
    assert not np.array_equal(exact, np.sum(annotations, axis=0))  # the fixture exercises the rounding
    reference = _reference(genotype, basis, fixed, annotations, names, block_ids, labels, exact)
    trait = _trait(genotype, basis, fixed, annotations, names, block_ids, labels, phenotype)
    assert np.array_equal(reference.annotation_masses, trait.annotation_masses)
    assert np.array_equal(reference.block_annotation_mass, trait.group_annotation_masses)
    fit = fit_generalized_gxe_variant_model_v1(reference, trait)
    assert np.all(np.isfinite(fit.raw_coefficients))
    assert np.all(np.isfinite(np.diag(fit.raw_jackknife_covariance)))


def test_reference_summed_another_way_is_refused_with_one_line():
    _, genotype, basis, fixed, annotations, names, block_ids, labels, phenotype = _cohort()
    legacy = np.sum(annotations, axis=0)                          # how fixtures and older builds summed
    reference = _reference(genotype, basis, fixed, annotations, names, block_ids, labels, legacy)
    trait = _trait(genotype, basis, fixed, annotations, names, block_ids, labels, phenotype)
    with pytest.raises(ValueError) as error:
        fit_generalized_gxe_variant_model_v1(reference, trait)
    assert LEGACY_MASSES_MESSAGE in str(error.value)
    assert "\n" not in LEGACY_MASSES_MESSAGE


def test_binary_annotations_keep_their_masses_bit_for_bit():
    _, genotype, basis, fixed, annotations, names, block_ids, labels, phenotype = _cohort()
    binary = annotations[:, :2]
    reference = _reference(genotype, basis, fixed, binary, names[:2], block_ids, labels, np.sum(binary, axis=0))
    trait = _trait(genotype, basis, fixed, binary, names[:2], block_ids, labels, phenotype)
    assert np.array_equal(reference.annotation_masses, np.sum(binary, axis=0))
    scatter = np.zeros((4, 2))
    np.add.at(scatter, block_ids, binary)
    assert np.array_equal(trait.group_annotation_masses, scatter)
    assert np.array_equal(reference.block_annotation_mass, scatter)
    fit_generalized_gxe_variant_model_v1(reference, trait)
