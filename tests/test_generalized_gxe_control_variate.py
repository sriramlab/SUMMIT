"""The same-person control variate of the reference's random-vector numerators.

(summit.ldscore.generalized_gxe_control_variate). The NumPy checks hold the correction to explicit kernels: with
coefficient 1 the corrected numerator of each vector is the different-person part estimated from the vector plus the
exact mean of the same-person part; it is unbiased and less noisy, and the coefficients fitted on the other vectors
keep the mean and remove more of the noise. The native checks compare a run with the correction against the same run
without it (same probes), whose difference must be exactly the correction computed here from the run's own sketches,
kernel diagonals and the genotypes.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from bed_reader import to_bed

from generalized_gxe_variant_ldscore_oracle import (
    assemble_from_directional,
    component_map,
    contextual_features,
    normalized_kernels,
    orientations,
    orthonormalize,
    pair_order,
    pass1_sources,
    pass2_cross_sketches,
    randomized_directional_products,
)
from summit.context.masses import annotation_masses as exact_annotation_masses
from summit.ldscore.generalized_gxe_control_variate import (
    CONTROL_VARIATE_ROW_TILE_ELEMENTS,
    CONTROL_VARIATE_METHOD,
    MIN_FITTED_PROBES,
    fitted_corrections,
    pair_weights,
    probe_corrections,
    subset_corrections,
    variant_shares,
)
from summit.ldscore.generalized_gxe_native import GeneralizedGxENativeBEDExecutor
from summit.ldscore.generalized_gxe_variant import (
    GeneralizedGxEPlanInputs,
    GlobalVariantProbeSpec,
    plan_generalized_gxe_variant_work,
)


def _toy(seed: int, n: int = 40, m: int = 30, q: int = 3, k: int = 2):
    rng = np.random.default_rng(seed)
    raw = rng.binomial(2, rng.uniform(0.1, 0.5, m), size=(n, m)).astype(float)
    genotype = raw - raw.mean(0)
    genotype /= np.sqrt((genotype * genotype).sum(0) / (n - 1))
    environment = rng.normal(size=n)
    basis = np.column_stack([np.ones(n), environment, 0.3 * environment**2 + rng.normal(size=n)])[:, :q]
    fixed = orthonormalize(np.column_stack([np.ones(n), rng.normal(size=n)]))
    annotations = rng.uniform(0.1, 1.4, size=(m, k))
    return rng, genotype, basis, fixed, annotations


def _per_probe_directed(genotype, basis, fixed, annotations, probes):
    residual_rank = genotype.shape[0] - fixed.shape[1]
    pairs = pair_order(basis.shape[1])
    base, sources = pass1_sources(genotype, basis, fixed, annotations, probes)
    out = []
    for probe in range(probes.shape[1]):
        cross = pass2_cross_sketches(genotype, basis, sources[..., probe:probe + 1], residual_rank)
        scores = randomized_directional_products(cross, pairs)
        out.append(assemble_from_directional(scores, annotations, residual_rank, pairs).directed_numerator)
    return base, np.asarray(out)


def _explicit_parts(genotype, basis, fixed, annotations):
    pairs = pair_order(basis.shape[1])
    features = contextual_features(genotype, basis, fixed)
    kernels, masses, component_annotation, component_pair = normalized_kernels(features, annotations, pairs)
    squares = np.stack([(annotations[:, a][None, :] * genotype * genotype).sum(1) for a in range(annotations.shape[1])])
    components = np.column_stack([component_annotation, component_pair])
    return pairs, kernels, masses, components, squares


def _weight_matrix(basis, kernel, pair):
    out = np.zeros_like(kernel)
    for q, r in orientations(pair):
        out += basis[:, q][:, None] * kernel * basis[:, r][None, :]
    return out


def test_corrected_numerator_is_the_different_person_estimate_plus_the_exact_same_person_mean():
    _rng, genotype, basis, fixed, annotations = _toy(5)
    rng = np.random.default_rng(11)
    probes = rng.choice([-1.0, 1.0], size=(genotype.shape[1], 6))
    base, directed = _per_probe_directed(genotype, basis, fixed, annotations, probes)
    pairs, kernels, masses, components, squares = _explicit_parts(genotype, basis, fixed, annotations)
    residual_rank = genotype.shape[0] - fixed.shape[1]
    gamma = np.diagonal(kernels, axis1=1, axis2=2)
    corrections = probe_corrections(
        base_sources=base, person_square_mass=squares, component_diagonal=gamma, basis=basis,
        pair_table=pairs, component_table=components, annotation_masses=masses, residual_rank=residual_rank,
    )
    mu = pair_weights(basis, pairs)
    for u in range(kernels.shape[0]):
        for v in range(kernels.shape[0]):
            annotation, pair = components[v]
            weight = _weight_matrix(basis, kernels[u], pairs[pair])
            np.testing.assert_allclose(np.diag(weight), gamma[u] * mu[pair], rtol=1e-12, atol=1e-12)
            scale = masses[components[u, 0]] / residual_rank**2
            for probe in range(probes.shape[1]):
                z = base[annotation][:, probe]
                different = z @ weight @ z - np.sum(np.diag(weight) * z * z)
                expected = scale * (different + np.sum(np.diag(weight) * squares[annotation]))
                np.testing.assert_allclose(
                    directed[probe, u, v] - corrections[probe, u, v], expected,
                    rtol=1e-11, atol=1e-11 * abs(scale * (z @ weight @ z)),
                )


def test_corrected_numerators_are_unbiased_and_less_noisy():
    _rng, genotype, basis, fixed, annotations = _toy(7, n=60, m=24, q=2, k=1)
    pairs, kernels, masses, components, squares = _explicit_parts(genotype, basis, fixed, annotations)
    residual_rank = genotype.shape[0] - fixed.shape[1]
    exact = np.empty((kernels.shape[0], kernels.shape[0]))
    for u in range(kernels.shape[0]):
        for v in range(kernels.shape[0]):
            annotation, pair = components[v]
            weight = _weight_matrix(basis, kernels[u], pairs[pair])
            kernel = genotype @ (annotations[:, annotation][:, None] * genotype.T)
            exact[u, v] = masses[components[u, 0]] / residual_rank**2 * np.sum(weight * kernel)
    rng = np.random.default_rng(3)
    probes = rng.choice([-1.0, 1.0], size=(genotype.shape[1], 1500))
    base, directed = _per_probe_directed(genotype, basis, fixed, annotations, probes)
    corrections = probe_corrections(
        base_sources=base, person_square_mass=squares,
        component_diagonal=np.diagonal(kernels, axis1=1, axis2=2), basis=basis, pair_table=pairs,
        component_table=components, annotation_masses=masses, residual_rank=residual_rank,
    )
    corrected = directed - corrections
    # The mean of the corrections is the mean of a zero-mean variable: its z statistics are standard normal.
    z = corrections.mean(0) / (corrections.std(0, ddof=1) / np.sqrt(corrections.shape[0]))
    assert np.sqrt(np.mean(z**2)) < 1.6 and np.max(np.abs(z)) < 4.5
    z = (corrected.mean(0) - exact) / (corrected.std(0, ddof=1) / np.sqrt(corrected.shape[0]))
    assert np.sqrt(np.mean(z**2)) < 1.6 and np.max(np.abs(z)) < 4.5
    assert np.linalg.norm(corrected.std(0)) < 0.7 * np.linalg.norm(directed.std(0))
    # N = 60 people against 24 SNPs: the intercept entry's best coefficient is well above 1, and the coefficients
    # fitted on the other vectors keep the mean and remove more of the noise than coefficient 1.
    effective, coefficients = fitted_corrections(directed, corrections)
    fitted = directed - effective
    z = (fitted.mean(0) - exact) / (fitted.std(0, ddof=1) / np.sqrt(fitted.shape[0]))
    assert np.sqrt(np.mean(z**2)) < 1.6 and np.max(np.abs(z)) < 4.5
    assert coefficients[:, 0, 0].mean() > 1.5
    assert np.all(fitted.var(0) <= 1.02 * corrected.var(0))
    assert fitted[:, 0, 0].var() < 0.8 * corrected[:, 0, 0].var()


def test_fitted_coefficients_are_the_leave_one_out_slopes():
    rng = np.random.default_rng(13)
    b, c = 9, 3
    corrections = rng.normal(size=(b, c, c))
    directed = 2.0 + 1.7 * corrections + 0.3 * rng.normal(size=(b, c, c))
    corrections[:, 2, 1] = 0.0                       # an entry the correction does not reach
    effective, coefficients = fitted_corrections(directed, corrections)
    for probe in range(b):
        others = np.delete(np.arange(b), probe)
        for u in range(c):
            for v in range(c):
                x, y = corrections[others, u, v], directed[others, u, v]
                if np.all(x == 0.0):
                    expected = 0.0
                else:
                    expected = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
                np.testing.assert_allclose(coefficients[probe, u, v], expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(effective, coefficients * corrections, rtol=0, atol=0)
    with pytest.raises(ValueError, match="at least"):
        fitted_corrections(directed[:MIN_FITTED_PROBES - 1], corrections[:MIN_FITTED_PROBES - 1])


def test_variant_shares_sum_to_the_mean_correction_and_split_by_block_weight():
    rng = np.random.default_rng(1)
    annotations = rng.uniform(0.0, 1.0, size=(50, 3))
    mean = rng.normal(size=(3 * 2, 5))
    shares = variant_shares(mean, annotations, 2)
    rows = (annotations @ shares.reshape(3, -1)).reshape(50, 2, 5)
    total = np.einsum("jk,jtv->ktv", annotations, rows).reshape(6, 5)
    np.testing.assert_allclose(total, mean, rtol=1e-12, atol=1e-12)
    blocks = np.repeat(np.arange(5), 10)
    per_block = subset_corrections(shares, annotations, blocks, 5)
    np.testing.assert_allclose(per_block.sum(0), mean, rtol=1e-12, atol=1e-12)
    for block in range(5):
        member = blocks == block
        direct = np.einsum("jk,jtv->ktv", annotations[member], rows[member]).reshape(6, 5)
        np.testing.assert_allclose(per_block[block], direct, rtol=1e-12, atol=1e-12)
    # 0/1 annotations, one per SNP: a block takes its mass share of each row.
    singleton = np.zeros((50, 3))
    singleton[np.arange(50), rng.integers(0, 3, 50)] = 1.0
    shares = variant_shares(mean, singleton, 2)
    per_block = subset_corrections(shares, singleton, blocks, 5)
    for block in range(5):
        fraction = singleton[blocks == block].sum(0) / singleton.sum(0)
        np.testing.assert_allclose(per_block[block], np.repeat(fraction, 2)[:, None] * mean, rtol=1e-12, atol=1e-12)


def test_plan_defaults():
    common = dict(num_samples=100, num_variants=50, num_basis=2, num_annotations=1, num_probes=8,
                  memory_limit_bytes=1 << 30, genotype_format="bed")
    symmetric = GeneralizedGxEPlanInputs(**common, target_layout="symmetric")
    ordered = GeneralizedGxEPlanInputs(**common)
    assert symmetric.effective_same_person_control_variate
    assert not ordered.effective_same_person_control_variate
    assert not symmetric.effective_third_moments
    with pytest.raises(ValueError):
        GeneralizedGxEPlanInputs(**common, same_person_control_variate=True)
    plan = plan_generalized_gxe_variant_work(symmetric)
    assert plan.tiling["same_person_control_variate"] is True
    assert "same_person_control_variate" in plan.memory
    # Off by default for composable references, without the per-probe numerators, or with too few probes; an explicit
    # request in the last two cases is refused.
    assert not GeneralizedGxEPlanInputs(**common, target_layout="symmetric",
                                        write_composable_payload=True).effective_same_person_control_variate
    assert GeneralizedGxEPlanInputs(**common, target_layout="symmetric", write_composable_payload=True,
                                    same_person_control_variate=True).effective_same_person_control_variate
    assert not GeneralizedGxEPlanInputs(**common, target_layout="symmetric",
                                        probe_column_diagnostic=False).effective_same_person_control_variate
    few = {**common, "num_probes": MIN_FITTED_PROBES - 1}
    assert not GeneralizedGxEPlanInputs(**few, target_layout="symmetric").effective_same_person_control_variate
    with pytest.raises(ValueError, match="per-probe numerators"):
        GeneralizedGxEPlanInputs(**common, target_layout="symmetric", probe_column_diagnostic=False,
                                 same_person_control_variate=True)
    with pytest.raises(ValueError, match="per-probe numerators"):
        GeneralizedGxEPlanInputs(**few, target_layout="symmetric", same_person_control_variate=True)


def _native_fixture(tmp_path: Path, seed: int, n: int = 70, m: int = 48, q: int = 3, k: int = 2,
                    singleton: bool = False):
    rng = np.random.default_rng(seed)
    raw = rng.binomial(2, rng.uniform(0.1, 0.5, m), size=(n, m)).astype(np.float64)
    raw[3, 5] = np.nan
    raw[11, 20] = np.nan
    prefix = tmp_path / f"cv_{seed}"
    to_bed(str(prefix) + ".bed", raw)
    means = np.nanmean(raw, axis=0)
    genotype = np.where(np.isnan(raw), means, raw) - means
    genotype *= np.sqrt((n - 1) / np.sum(genotype * genotype, axis=0))
    environment = rng.normal(size=n)
    basis = np.column_stack([np.ones(n), environment, 0.4 * environment**2 + rng.normal(size=n)])[:, :q]
    fixed = orthonormalize(np.column_stack([np.ones(n), rng.normal(size=n)]))
    annotations = rng.uniform(0.1, 1.4, size=(m, k))
    annotations[rng.random(size=(m, k)) < 0.3] = 0.0
    annotations[annotations.sum(1) == 0.0, 0] = 1.0
    if singleton:
        # One annotation per SNP, the native executor's grouped fast path.
        annotations = np.zeros((m, k))
        annotations[np.arange(m), rng.integers(0, k, m)] = 1.0
    blocks = np.repeat(np.arange(4), m // 4)
    return prefix, genotype, basis, fixed, annotations, blocks


def _run_native(prefix, basis, fixed, annotations, blocks, *, control_variate, backend="dense", threads=1,
                strata=0, partitions=None, precision="fp64", retain=True):
    from summit import gxeldcore

    n, q = basis.shape
    m, k = annotations.shape
    probes = 9
    plan = plan_generalized_gxe_variant_work(GeneralizedGxEPlanInputs(
        num_samples=n, num_variants=m, num_basis=q, num_annotations=k, num_probes=probes,
        memory_limit_bytes=512 * 1024**2, genotype_format="bed", fixed_effect_rank=fixed.shape[1],
        threads=threads, preferred_variant_block_width=16, target_layout="symmetric",
        target_precision=precision, write_directional_panel=True, num_inference_blocks=int(blocks.max()) + 1,
        variant_layer_strata=strata, num_variant_partitions=(int(partitions.max()) + 1 if strata else 0),
        same_person_control_variate=control_variate,
    ))
    configured = int(gxeldcore.configured_blas_threads())
    descriptors = {suffix: os.open(str(prefix) + suffix, os.O_RDONLY) for suffix in (".bed", ".bim", ".fam")}
    try:
        return GeneralizedGxENativeBEDExecutor(
            stable_descriptors=descriptors, row_selection=None, ddof=1, basis=basis, fixed_effect_basis=fixed,
            annotations=annotations, annotation_names=tuple(f"a{index}" for index in range(k)),
            annotation_masses=exact_annotation_masses(annotations),
            probe_spec=GlobalVariantProbeSpec(root_seed=17, probe_offset=0, probe_count=probes),
            work_plan=plan, same_person_sample_tile_width=16,
            threads=configured if configured > 0 else threads,
            retain_base_sources=retain, publish_component_kernel_diagonal=retain, backend=backend,
            publish_directional_panel=True, variant_group_ids=blocks, variant_group_count=int(blocks.max()) + 1,
            variant_partition_ids=partitions, variant_strata=strata,
        ).execute()
    finally:
        for descriptor in descriptors.values():
            os.close(descriptor)


@pytest.mark.parametrize("backend", ["dense", "packed"])
def test_native_correction_is_the_difference_from_the_uncorrected_run(tmp_path: Path, backend: str):
    prefix, genotype, basis, fixed, annotations, blocks = _native_fixture(tmp_path, 23)
    partitions = np.repeat(np.arange(2), annotations.shape[0] // 2)
    plain = _run_native(prefix, basis, fixed, annotations, blocks, control_variate=False, backend=backend,
                        strata=3, partitions=partitions)
    corrected = _run_native(prefix, basis, fixed, annotations, blocks, control_variate=True, backend=backend,
                            strata=3, partitions=partitions)
    assert plain.telemetry["same_person_control_variate"] is None
    record = corrected.telemetry["same_person_control_variate"]
    assert record["method"] == CONTROL_VARIATE_METHOD and record["probe_sd_ratio"] < 1.0
    assert record["coefficient"] == "leave_one_vector_out" and record["square_mass_relative_error"] < 1e-12
    # Everything the correction does not touch is bitwise the same.
    for name in ("same_person", "component_kernel_diagonal", "base_sources", "affine_mean"):
        np.testing.assert_array_equal(getattr(plain, name), getattr(corrected, name))
    pairs = plain.pair_table
    squares = np.stack([(annotations[:, a][None, :] * genotype * genotype).sum(1) for a in range(annotations.shape[1])])
    corrections = probe_corrections(
        base_sources=plain.base_sources, person_square_mass=squares,
        component_diagonal=plain.component_kernel_diagonal, basis=basis, pair_table=pairs,
        component_table=plain.component_table, annotation_masses=plain.annotation_masses,
        residual_rank=plain.residual_rank,
    )
    corrections, _ = fitted_corrections(plain.probe_directed_numerator, corrections)
    scale = np.max(np.abs(plain.probe_directed_numerator))
    np.testing.assert_allclose(
        plain.probe_directed_numerator - corrected.probe_directed_numerator, corrections, rtol=0, atol=1e-10 * scale
    )
    mean = corrections.mean(0)
    np.testing.assert_allclose(plain.directed_numerator - corrected.directed_numerator, mean, rtol=0,
                               atol=1e-10 * scale)
    np.testing.assert_allclose(corrected.probe_directed_numerator.mean(0), corrected.directed_numerator, rtol=0,
                               atol=1e-10 * scale)
    np.testing.assert_allclose(corrected.symmetric_numerator,
                               0.5 * (corrected.directed_numerator + corrected.directed_numerator.T), rtol=1e-13)
    # Block sums, per-SNP rows, intercepts and strata take shares that add up to the mean correction.
    np.testing.assert_allclose(corrected.group_directed_numerator.sum(0), corrected.directed_numerator, rtol=0,
                               atol=1e-10 * scale)
    k, p = annotations.shape[1], len(pairs)
    from_rows = np.einsum("jk,jtv->ktv", annotations, corrected.directional_ldscores).reshape(k * p, -1)
    np.testing.assert_allclose(from_rows, corrected.directed_numerator, rtol=0, atol=1e-10 * scale)
    shares = variant_shares(mean, annotations, p)
    np.testing.assert_allclose(
        plain.group_directed_numerator - corrected.group_directed_numerator,
        subset_corrections(shares, annotations, blocks, int(blocks.max()) + 1), rtol=0, atol=1e-10 * scale,
    )
    np.testing.assert_allclose(
        corrected.variant_intercept, corrected.directional_ldscores[:, 0, np.arange(k) * p], rtol=0,
        atol=1e-10 * scale,
    )
    strata_total = corrected.stratum_directed_numerator.reshape(-1, k, 3, p, k * p).sum(axis=(0, 2))
    np.testing.assert_allclose(strata_total.reshape(k * p, -1), corrected.directed_numerator, rtol=0,
                               atol=1e-10 * scale)


@pytest.mark.parametrize("singleton", [False, True])
def test_native_correction_does_not_depend_on_threads(tmp_path: Path, singleton: bool):
    prefix, genotype, basis, fixed, annotations, blocks = _native_fixture(tmp_path, 29, singleton=singleton)
    one = _run_native(prefix, basis, fixed, annotations, blocks, control_variate=True, threads=1)
    two = _run_native(prefix, basis, fixed, annotations, blocks, control_variate=True, threads=2)
    scale = np.max(np.abs(one.probe_directed_numerator))
    np.testing.assert_allclose(one.directed_numerator, two.directed_numerator, rtol=0, atol=1e-12 * scale)
    np.testing.assert_allclose(one.group_directed_numerator, two.group_directed_numerator, rtol=0,
                               atol=1e-12 * scale)
    plain = _run_native(prefix, basis, fixed, annotations, blocks, control_variate=False, threads=1)
    squares = np.stack([(annotations[:, a][None, :] * genotype * genotype).sum(1) for a in range(annotations.shape[1])])
    corrections = probe_corrections(
        base_sources=plain.base_sources, person_square_mass=squares,
        component_diagonal=plain.component_kernel_diagonal, basis=basis, pair_table=plain.pair_table,
        component_table=plain.component_table, annotation_masses=plain.annotation_masses,
        residual_rank=plain.residual_rank,
    )
    corrections, _ = fitted_corrections(plain.probe_directed_numerator, corrections)
    np.testing.assert_allclose(plain.directed_numerator - one.directed_numerator, corrections.mean(0), rtol=0,
                               atol=1e-10 * scale)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_production_path_matches_the_retained_run(tmp_path: Path, precision: str):
    # The reference builder keeps neither the sketches nor the diagonals; the correction reads the native copies.
    prefix, genotype, basis, fixed, annotations, blocks = _native_fixture(tmp_path, 31)
    try:
        kept = _run_native(prefix, basis, fixed, annotations, blocks, control_variate=True, precision=precision)
    except (ValueError, RuntimeError) as error:
        if precision == "fp32":
            pytest.skip(f"no single-precision target product here: {error}")
        raise
    lean = _run_native(prefix, basis, fixed, annotations, blocks, control_variate=True, precision=precision,
                       retain=False)
    assert lean.base_sources is None and lean.component_kernel_diagonal is None
    for name in ("directed_numerator", "probe_directed_numerator", "group_directed_numerator",
                 "directional_ldscores", "genetic_gram"):
        np.testing.assert_array_equal(getattr(lean, name), getattr(kept, name))


def test_cli_plan_budgets_the_control_variate(capsys):
    import json

    from summit.ldscore.generalized_gxe_variant_cli import main as reference_main

    def plan(*options):
        assert reference_main([
            "plan", "--samples", "300000", "--variants", "450000", "--basis", "10", "--annotations", "4",
            "--nvecs", "128", "--memory-gib", "64", "--genotype-format", "bed", "--num-threads", "8",
            "--target-layout", "symmetric", *options,
        ]) == 0
        return json.loads(capsys.readouterr().out)["work_plan"]

    default, off = plan(), plan("--no-same-person-control-variate")
    assert default["tiling"]["same_person_control_variate"] is True
    assert off["tiling"]["same_person_control_variate"] is False
    n, m, p, k, b, threads = 300_000, 450_000, 55, 4, 128, 8
    c = k * p
    assert default["memory"]["same_person_control_variate"] == 8 * (
        k * n + (threads + 1) * n * b + (b + 1) * c * c + 4 * b * c * c
        + min(m * p * c, CONTROL_VARIATE_ROW_TILE_ELEMENTS))
    assert "same_person_control_variate" not in off["memory"]
    assert default["tiling"]["third_moments"] is False
    assert plan("--third-moments")["tiling"]["third_moments"] is True


def test_panel_is_corrected_in_place_only_when_handed_over():
    from summit.ldscore.generalized_gxe_control_variate import apply_control_variate

    rng = np.random.default_rng(5)
    n, m, k, b = 30, 12, 2, 6
    basis = np.column_stack([np.ones(n), rng.normal(size=n)])
    pairs = [(0, 0), (0, 1), (1, 1)]
    p = len(pairs)
    components = [(a, t) for a in range(k) for t in range(p)]
    c = len(components)
    annotations = rng.uniform(0.2, 1.0, size=(m, k))
    panel = rng.normal(size=(m, p, c))
    panel.setflags(write=False)
    kwargs = dict(
        base_sources=rng.normal(size=(k, n, b)), person_square_mass=rng.uniform(0.5, 2.0, size=(k, n)),
        component_diagonal=rng.uniform(0.1, 1.0, size=(c, n)), basis=basis, annotations=annotations,
        pair_table=pairs, component_table=components, annotation_masses=annotations.sum(0), residual_rank=n - 2,
    )
    arrays = {"directed_numerator": rng.normal(size=(c, c)), "directional_ldscores": panel}
    original = panel.copy()
    kwargs["coefficient"] = "unit"
    copied, _ = apply_control_variate(arrays=arrays, **kwargs)
    np.testing.assert_array_equal(panel, original)
    assert copied["directional_ldscores"] is not panel
    corrected, _ = apply_control_variate(arrays=arrays, panel_in_place=True, **kwargs)
    assert corrected["directional_ldscores"] is panel
    np.testing.assert_array_equal(panel, copied["directional_ldscores"])


def test_composed_build_record_lists_each_source_diagnostics():
    from types import SimpleNamespace

    from summit.ldscore.generalized_gxe_reference_v1 import _composed_reference_build

    def source(ratio):
        return SimpleNamespace(reference_build={
            "probe_count": 8, "probe_column_diagnostic": True,
            "same_person_control_variate": "method",
            "same_person_control_variate_diagnostics": {"probe_sd_ratio": ratio},
        })

    record = _composed_reference_build([source(0.5), source(0.7)])
    assert record["probe_column_diagnostic"] is False
    assert "same_person_control_variate_diagnostics" not in record
    assert [d["probe_sd_ratio"] for d in record["same_person_control_variate_source_diagnostics"]] == [0.5, 0.7]
    plain = _composed_reference_build([SimpleNamespace(reference_build={"probe_count": 8})])
    assert "same_person_control_variate_source_diagnostics" not in plain
