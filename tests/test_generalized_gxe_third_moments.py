"""Third-moment traces of the reference kernels, formed in pass 1 per partition of the variant layer.

The native run sums each partition's unprojected sketches V^h = X^h A^{1/2} W apart, forms their Gram over pairs of
distinct probes, and keeps unbiased estimates of tr(K_a K_b K_c) and tr(K_a K_b) and the exact tr(K_a) per partition.
The tests rebuild the same sketches in NumPy (the probe signs are a function of SNP and probe index) and require the
native traces to equal theirs to rounding, for dense and packed genotypes and for disjoint and overlapping annotations;
check the three-person moments against exact kernels; and check that the plan budgets the sketches and that derived
references keep them. Synthetic data only.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from summit.context.masses import annotation_masses as exact_annotation_masses
from summit.ldscore.generalized_gxe_native import GeneralizedGxENativeBEDExecutor
from summit.ldscore.generalized_gxe_third_moments import THIRD_MOMENT_ARRAY_NAMES, three_person_moments
from summit.ldscore.generalized_gxe_variant import (
    GeneralizedGxEPlanInputs,
    plan_generalized_gxe_variant_work,
)
from test_generalized_gxe_native import _fixture


def _third_moments_available() -> bool:
    try:
        from summit import gxeldcore
    except ImportError:
        return False
    return hasattr(gxeldcore.GeneralizedGxELDScoreDirectContext, "configure_third_moments")


needs_third_moments = pytest.mark.skipif(
    not _third_moments_available(), reason="needs the native module with third moments")


def sketch_traces(genotype, annotations, probes, partitions):
    """The traces the native run forms, from the same probe signs: (cubic, square, trace) per partition."""
    m, k = annotations.shape
    signs = np.asarray(probes.generate(np.arange(m, dtype=np.uint64)), dtype=np.float64)
    b = probes.probe_count
    assert signs.shape == (m, b)
    same = (np.arange(k * b)[:, None] % b) == (np.arange(k * b)[None, :] % b)
    out = []
    for snps in partitions:
        x = genotype[:, snps]
        sketches = np.concatenate([x @ (np.sqrt(annotations[snps, a])[:, None] * signs[snps]) for a in range(k)], axis=1)
        gram = np.where(same, 0.0, sketches.T @ sketches)
        block = [[gram[a * b:(a + 1) * b, c * b:(c + 1) * b] for c in range(k)] for a in range(k)]
        square = np.array([[np.sum(block[a][c] ** 2) for c in range(k)] for a in range(k)]) / (b * (b - 1))
        cubic = np.array([[[np.trace(block[a][c] @ block[c][e] @ block[e][a]) for e in range(k)] for c in range(k)]
                          for a in range(k)]) / (b * (b - 1) * (b - 2))
        trace = (annotations[snps].T @ np.sum(x * x, axis=0))
        out.append((cubic, square, trace))
    return out


def _executor(prefix, basis, fixed, annotations, probes, plan, partitions, backend):
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    descriptors = {suffix: os.open(str(prefix) + suffix, flags) for suffix in (".bed", ".bim", ".fam")}
    try:
        return GeneralizedGxENativeBEDExecutor(
            stable_descriptors=descriptors, row_selection=None, ddof=1, basis=basis, fixed_effect_basis=fixed,
            annotations=annotations, annotation_names=tuple(f"a{index}" for index in range(annotations.shape[1])),
            annotation_masses=exact_annotation_masses(annotations), probe_spec=probes, work_plan=plan,
            probe_tile_width=4, source_probe_tile_width=5, same_person_sample_tile_width=4, threads=1,
            backend=backend, variant_partition_ids=partitions, variant_strata=2,
        ).execute()
    finally:
        for descriptor in descriptors.values():
            os.close(descriptor)


def _plan(genotype, basis, annotations, partitions, **options):
    return plan_generalized_gxe_variant_work(GeneralizedGxEPlanInputs(
        num_samples=genotype.shape[0], num_variants=genotype.shape[1], num_basis=basis.shape[1],
        num_annotations=annotations.shape[1], num_probes=13, memory_limit_bytes=512 * 1024**2,
        genotype_format="bed", threads=1, preferred_variant_block_width=4, preferred_target_probe_tile_width=4,
        preferred_source_probe_tile_width=5, rhs_policy="tiled", target_layout="symmetric",
        target_precision="fp64", variant_layer_strata=2, num_variant_partitions=int(partitions.max()) + 1,
        **options))


@needs_third_moments
@pytest.mark.parametrize("backend", ("dense", "packed"))
@pytest.mark.parametrize("annotation_count", (1, 3))
def test_native_traces_equal_the_sketch_gram(tmp_path: Path, backend: str, annotation_count: int) -> None:
    prefix, genotype, basis, fixed, annotations, _, probes = _fixture(
        tmp_path, q_count=2, annotation_count=annotation_count, seed=6400 + annotation_count)
    # Partitions of 5 and 7 SNPs: the width-four pass-1 blocks end at SNP 5 as well. Overlapping fractional
    # weights for three annotations, with some zero.
    if annotation_count == 3:
        annotations[np.arange(12) % 4 == 1, 1] = 0.0
    partitions = np.repeat(np.arange(2, dtype=np.int64), [5, 7])
    result = _executor(prefix, basis, fixed, annotations, probes, _plan(genotype, basis, annotations, partitions),
                       partitions, backend)
    expected = sketch_traces(genotype, annotations, probes, [np.arange(5), np.arange(5, 12)])
    for h, (cubic, square, trace) in enumerate(expected):
        np.testing.assert_allclose(result.third_moment_cubic[h], cubic, rtol=1e-11, atol=1e-11 * np.max(np.abs(cubic)))
        np.testing.assert_allclose(result.third_moment_square[h], square, rtol=1e-12,
                                   atol=1e-12 * np.max(np.abs(square)))
        np.testing.assert_allclose(result.third_moment_trace[h], trace, rtol=1e-13)
    # The fixture has missing calls: tr(K_a) uses each completed column's squared norm, N - 1.
    np.testing.assert_allclose(sum(t for _, _, t in expected), (genotype.shape[0] - 1) * annotations.sum(axis=0),
                               rtol=1e-12)
    # The pass-1 sketches add up as before: the moments equal those of a run without third moments.
    plain = _executor(prefix, basis, fixed, annotations, probes,
                      _plan(genotype, basis, annotations, partitions, third_moments=False), partitions, backend)
    assert plain.third_moment_cubic is None
    np.testing.assert_allclose(result.directed_numerator, plain.directed_numerator, rtol=1e-12,
                               atol=1e-12 * np.max(np.abs(plain.directed_numerator)))


@needs_third_moments
def test_partitions_must_be_contiguous(tmp_path: Path) -> None:
    prefix, genotype, basis, fixed, annotations, _, probes = _fixture(tmp_path, q_count=2, annotation_count=1,
                                                                       seed=6411)
    partitions = np.array([0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1], dtype=np.int64)
    with pytest.raises(ValueError, match="contiguous"):
        _executor(prefix, basis, fixed, annotations, probes, _plan(genotype, basis, annotations, partitions),
                  partitions, "dense")


def test_plan_budgets_the_sketches() -> None:
    def plan(**options):
        return plan_generalized_gxe_variant_work(GeneralizedGxEPlanInputs(
            num_samples=300_000, num_variants=450_000, num_basis=4, num_annotations=4, num_probes=100,
            memory_limit_bytes=256 * 1024**3, genotype_format="bed", threads=8, target_layout="symmetric",
            **options))

    layered = plan(variant_layer_strata=10, num_variant_partitions=22)
    assert layered.tiling["third_moments"] is True
    assert layered.memory["third_moment_sketches"] == 8 * 300_000 * 400 + 8 * 400 * 500
    assert layered.work["third_moment_flops"] == 2 * 300_000 * 400 * 400 * 22
    # Under a tenth of the first pass's products.
    assert layered.work["third_moment_flops"] < 0.1 * layered.work["pass1_flops"]
    bare = plan()
    assert bare.tiling["third_moments"] is False and "third_moment_sketches" not in bare.memory
    off = plan(variant_layer_strata=10, num_variant_partitions=22, third_moments=False)
    assert off.tiling["third_moments"] is False
    with pytest.raises(ValueError, match="variant layer"):
        plan(third_moments=True)


def _exact_three_person(kernels, n):
    """mean over ordered distinct (i, i', i'') of K_a[i,i'] K_b[i',i''] K_c[i'',i] for kernels in Gram units."""
    k = len(kernels)
    zero = [kernel - np.diag(np.diag(kernel)) for kernel in kernels]
    out = np.empty((k, k, k))
    for a in range(k):
        for b in range(k):
            for c in range(k):
                out[a, b, c] = np.trace(zero[a] @ zero[b] @ zero[c])
    return out / (n * (n - 1) * (n - 2))


def test_three_person_moments_remove_repeated_people() -> None:
    """With exact traces the estimate differs from the exact three-person moments only by the mean-diagonal
    approximation of the repeated-person terms, here a few per cent; partitions select and add."""
    rng = np.random.default_rng(812)
    n, sizes, k = 700, (120, 90), 2
    cubic, square, trace, kernels = [], [], [], [np.zeros((n, n)) for _ in range(k)]
    annotations_all = []
    for size in sizes:
        latent = rng.normal(size=(n, size // 6)).repeat(6, axis=1)
        x = np.sqrt(0.8) * latent + np.sqrt(0.2) * rng.normal(size=(n, size))
        x = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
        weights = np.column_stack([np.ones(size), rng.uniform(0.0, 2.0, size)])
        annotations_all.append(weights)
        raw = [x @ (weights[:, a][:, None] * x.T) for a in range(k)]
        cubic.append([[[np.trace(raw[a] @ raw[b] @ raw[c]) for c in range(k)] for b in range(k)] for a in range(k)])
        square.append([[np.sum(raw[a] * raw[b]) for b in range(k)] for a in range(k)])
        trace.append([np.trace(raw[a]) for a in range(k)])
        for a in range(k):
            kernels[a] += raw[a]
    masses = np.sum(np.concatenate(annotations_all), axis=0)
    kernels = [kernel / mass for kernel, mass in zip(kernels, masses)]
    reference = SimpleNamespace(
        third_moment_cubic=np.array(cubic), third_moment_square=np.array(square),
        third_moment_trace=np.array(trace), n_samples=n,
        manifest={"variant_layer": {"partitions": {"labels": ["1", "2"]}},
                  "axes": {"annotations": {"masses": list(masses)}}})
    moments = three_person_moments(reference)
    exact = _exact_three_person(kernels, n)
    np.testing.assert_allclose(moments.value, exact, rtol=0.05)
    assert np.allclose(moments.value, np.transpose(moments.value, (1, 2, 0)), rtol=1e-12)
    first, second = three_person_moments(reference, partitions=["1"]), three_person_moments(reference, partitions=["2"])
    np.testing.assert_allclose(first.value + second.value, moments.value, rtol=1e-12)
    with pytest.raises(ValueError, match="unknown partitions"):
        three_person_moments(reference, partitions=["X"])
    assert three_person_moments(SimpleNamespace(third_moment_cubic=None)) is None


@needs_third_moments
def test_references_keep_third_moments(tmp_path: Path) -> None:
    import warnings

    from summit.ldscore.generalized_gxe_reference_v1 import (
        load_generalized_gxe_variant_reference_v1,
        write_generalized_gxe_variant_reference_v1,
    )
    from summit.ldscore.generalized_gxe_variant_layer import (
        merge_generalized_gxe_reference_blocks_v1,
        restrict_generalized_gxe_reference_targets_v1,
    )
    from test_generalized_gxe_aggregate_reference import _reference, _workflow
    from test_generalized_gxe_variant_layer import SPLIT, _ld_case

    wf = _workflow()
    prefix, genotype, basis, fixed, annotations, phenotypes, _ = _ld_case(tmp_path, 9101)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run, _ = _reference(wf, (prefix, genotype, basis, fixed, annotations, phenotypes), blocks=8, variant_strata=4)
    reference = run.artifact
    record = reference.manifest["variant_layer"]["third_moments"]
    assert record["probes"] == 16
    m = genotype.shape[1]
    from summit.ldscore.generalized_gxe_variant import GlobalVariantProbeSpec

    expected = sketch_traces(genotype, annotations, GlobalVariantProbeSpec(root_seed=91, probe_offset=0, probe_count=16),
                             [np.arange(SPLIT), np.arange(SPLIT, m)])
    np.testing.assert_allclose(reference.third_moment_cubic, np.array([e[0] for e in expected]), rtol=1e-10)
    path = write_generalized_gxe_variant_reference_v1(reference, tmp_path / "with_third")
    loaded = load_generalized_gxe_variant_reference_v1(path)
    restricted = restrict_generalized_gxe_reference_targets_v1(reference, exclude_snps=np.arange(m) < 10)
    merged = merge_generalized_gxe_reference_blocks_v1(reference, "chromosome")
    for derived in (loaded, restricted, merged):
        for name in THIRD_MOMENT_ARRAY_NAMES:
            np.testing.assert_array_equal(getattr(derived, name), getattr(reference, name))
    value = three_person_moments(reference).value
    assert value.shape == (2, 2, 2) and np.all(np.isfinite(value))
