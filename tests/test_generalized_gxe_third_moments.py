"""Third-moment traces of the reference kernels, formed in pass 1 per partition of the variant layer.

The native run sums each partition's unprojected sketches V^h = X^h A^{1/2} W apart, forms their Gram over pairs of
distinct probes, and keeps unbiased estimates of tr(K_a K_b K_c) and tr(K_a K_b) and the exact tr(K_a) per partition,
with the three-person sum over partitions recomputed without each probe. The tests rebuild the same sketches in NumPy
(the probe signs are a function of SNP and probe index) and require the native traces and deleted sums to equal theirs
to rounding, for dense and packed genotypes and for disjoint and overlapping annotations; check the three-person
moments against exact kernels and their jackknife standard error against the spread over independent probes; and
check that the plan budgets the sketches and that derived references keep them. Synthetic data only.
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


def _gram_traces(sketches, b, k):
    """Unbiased (cubic, square) trace estimates from the k blocks of b probe columns of ``sketches``."""
    same = (np.arange(k * b)[:, None] % b) == (np.arange(k * b)[None, :] % b)
    gram = np.where(same, 0.0, sketches.T @ sketches)
    block = [[gram[a * b:(a + 1) * b, c * b:(c + 1) * b] for c in range(k)] for a in range(k)]
    square = np.array([[np.sum(block[a][c] ** 2) for c in range(k)] for a in range(k)]) / (b * (b - 1))
    cubic = np.array([[[np.trace(block[a][c] @ block[c][e] @ block[e][a]) for e in range(k)] for c in range(k)]
                      for a in range(k)]) / (b * (b - 1) * (b - 2))
    return cubic, square


def _three_person_sum(cubic, square, trace, n):
    chi = trace / n
    return (cubic - np.einsum("a,bc->abc", chi, square) - np.einsum("b,ca->abc", chi, square)
            - np.einsum("c,ab->abc", chi, square) + 2.0 * n * np.einsum("a,b,c->abc", chi, chi, chi))


def _sketches(genotype, annotations, signs, snps):
    x = genotype[:, snps]
    k = annotations.shape[1]
    return np.concatenate([x @ (np.sqrt(annotations[snps, a])[:, None] * signs[snps]) for a in range(k)], axis=1)


def sketch_traces(genotype, annotations, probes, partitions):
    """The traces the native run forms, from the same probe signs: (cubic, square, trace) per partition."""
    m, k = annotations.shape
    signs = np.asarray(probes.generate(np.arange(m, dtype=np.uint64)), dtype=np.float64)
    b = probes.probe_count
    assert signs.shape == (m, b)
    out = []
    for snps in partitions:
        cubic, square = _gram_traces(_sketches(genotype, annotations, signs, snps), b, k)
        trace = annotations[snps].T @ np.sum(genotype[:, snps] ** 2, axis=0)
        out.append((cubic, square, trace))
    return out


def deleted_sums(genotype, annotations, signs, partitions):
    """The three-person sums over partitions with each probe left out in turn (B x K x K x K), by rerunning the
    estimator on the other B - 1 probes."""
    n, (_, k), b = genotype.shape[0], annotations.shape, signs.shape[1]
    out = np.zeros((b, k, k, k))
    for snps in partitions:
        sketches = _sketches(genotype, annotations, signs, snps)
        trace = annotations[snps].T @ np.sum(genotype[:, snps] ** 2, axis=0)
        for probe in range(b):
            columns = np.concatenate([a * b + np.delete(np.arange(b), probe) for a in range(k)])
            cubic, square = _gram_traces(sketches[:, columns], b - 1, k)
            out[probe] += _three_person_sum(cubic, square, trace, n)
    return out


def _threads() -> int:
    # The native BLAS runtime keeps the thread count of its first use in the process (pytest runs every file in one).
    from test_generalized_gxe_aggregate_reference import _threads as configured

    return configured()


def _executor(prefix, basis, fixed, annotations, probes, plan, partitions, backend):
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    descriptors = {suffix: os.open(str(prefix) + suffix, flags) for suffix in (".bed", ".bim", ".fam")}
    try:
        return GeneralizedGxENativeBEDExecutor(
            stable_descriptors=descriptors, row_selection=None, ddof=1, basis=basis, fixed_effect_basis=fixed,
            annotations=annotations, annotation_names=tuple(f"a{index}" for index in range(annotations.shape[1])),
            annotation_masses=exact_annotation_masses(annotations), probe_spec=probes, work_plan=plan,
            probe_tile_width=4, source_probe_tile_width=5, same_person_sample_tile_width=4, threads=_threads(),
            backend=backend, variant_partition_ids=partitions, variant_strata=2,
        ).execute()
    finally:
        for descriptor in descriptors.values():
            os.close(descriptor)


def _plan(genotype, basis, annotations, partitions, **options):
    return plan_generalized_gxe_variant_work(GeneralizedGxEPlanInputs(
        num_samples=genotype.shape[0], num_variants=genotype.shape[1], num_basis=basis.shape[1],
        num_annotations=annotations.shape[1], num_probes=13, memory_limit_bytes=512 * 1024**2,
        genotype_format="bed", threads=_threads(), preferred_variant_block_width=4, preferred_target_probe_tile_width=4,
        preferred_source_probe_tile_width=5, rhs_policy="tiled", target_layout="symmetric",
        target_precision="fp64", variant_layer_strata=2, num_variant_partitions=int(partitions.max()) + 1,
        **{"third_moments": True, **options}))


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
    signs = np.asarray(probes.generate(np.arange(genotype.shape[1], dtype=np.uint64)), dtype=np.float64)
    deleted = deleted_sums(genotype, annotations, signs, [np.arange(5), np.arange(5, 12)])
    assert result.third_moment_probe_deleted.shape == (13,) + (annotation_count,) * 3
    np.testing.assert_allclose(result.third_moment_probe_deleted, deleted, rtol=1e-10,
                               atol=1e-11 * np.max(np.abs(deleted)))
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
            **{"num_probes": 100, **options}, num_samples=300_000, num_variants=450_000, num_basis=4,
            num_annotations=4, memory_limit_bytes=256 * 1024**3, genotype_format="bed", threads=8,
            target_layout="symmetric"))

    # Third moments are built only on request.
    assert plan(variant_layer_strata=10, num_variant_partitions=22).tiling["third_moments"] is False
    layered = plan(variant_layer_strata=10, num_variant_partitions=22, third_moments=True)
    assert layered.tiling["third_moments"] is True
    assert layered.memory["third_moment_sketches"] == (
        8 * 300_000 * 400 + 8 * 400 * 500 + 16 * 100 * 100 + 8 * (22 + 100) * 4**3)
    assert layered.work["third_moment_flops"] == 2 * 300_000 * 400 * 400 * 22 + 6 * 100**3 * 20 * 22
    # Under a tenth of the first pass's products.
    assert layered.work["third_moment_flops"] < 0.1 * layered.work["pass1_flops"]
    bare = plan()
    assert bare.tiling["third_moments"] is False and "third_moment_sketches" not in bare.memory
    # The jackknife leaves out one of at least four probes.
    with pytest.raises(ValueError, match="at least 4 probes"):
        plan(variant_layer_strata=10, num_variant_partitions=22, num_probes=3, third_moments=True)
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
    approximation of the repeated-person terms, here a few per cent; partition sums add up to it."""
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
    total = sum(_three_person_sum(*(np.array(v[h]) for v in (cubic, square, trace)), n) for h in range(len(sizes)))
    # Exact traces have no probe noise: equal deleted sums give a zero standard error.
    reference = SimpleNamespace(
        third_moment_cubic=np.array(cubic), third_moment_square=np.array(square),
        third_moment_trace=np.array(trace), third_moment_probe_deleted=np.repeat(total[None], 6, axis=0),
        n_samples=n, manifest={"variant_layer": {"partitions": {"labels": ["1", "2"]}},
                               "axes": {"annotations": {"masses": list(masses)}}})
    moments = three_person_moments(reference)
    exact = _exact_three_person(kernels, n)
    np.testing.assert_allclose(moments.value, exact, rtol=0.05)
    assert np.allclose(moments.value, np.transpose(moments.value, (1, 2, 0)), rtol=1e-12)
    scale = np.einsum("a,b,c->abc", masses, masses, masses) * n * (n - 1.0) * (n - 2.0)
    np.testing.assert_allclose(moments.partition_sums.sum(axis=0) / scale, moments.value, rtol=1e-12)
    np.testing.assert_allclose(moments.standard_error, 0.0, atol=1e-12 * np.max(np.abs(moments.value)))
    assert moments.probes == 6 and moments.kept_middle is None
    assert three_person_moments(SimpleNamespace(third_moment_cubic=None)) is None


@pytest.mark.parametrize(("blocks", "size", "rho", "b", "low", "high"), (
    (1, 20, 0.8, 24, 0.92, 1.25),                         # one strong block per partition: first order dominates
    (6, 5, 0.7, 12, 1.05, 1.8),                           # many blocks, few probes: higher orders, conservative
))
def test_probe_jackknife_matches_the_spread_over_probes(blocks, size, rho, b, low, high) -> None:
    """The delete-one-probe jackknife standard error of lambda3 against its spread over independent probe draws.
    lambda3 is a third-order U-statistic in the probes; the jackknife counts its second- and third-order Hoeffding
    parts two and three times (Efron-Stein), so it is close when a few LD blocks dominate the cubic traces (the
    noisiest case) and conservative otherwise. The rerun-on-B-1-probes deleted sums also average to the full sum."""
    rng = np.random.default_rng(814 + blocks)
    n, k, partitions, draws = 160, 2, 3, 200
    parts = []
    for _ in range(partitions):
        latent = rng.normal(size=(n, blocks)).repeat(size, axis=1)
        parts.append(np.sqrt(rho) * latent + np.sqrt(1.0 - rho) * rng.normal(size=(n, blocks * size)))
    x = np.column_stack(parts)
    x = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
    m = x.shape[1]
    weights = np.column_stack([np.ones(m), rng.uniform(0.0, 2.0, m)])
    snps = [np.arange(blocks * size * h, blocks * size * (h + 1)) for h in range(partitions)]
    labels = {"variant_layer": {"partitions": {"labels": [str(h) for h in range(partitions)]}},
              "axes": {"annotations": {"masses": list(weights.sum(axis=0))}}}
    values, errors = [], []
    for _ in range(draws):
        signs = rng.choice([-1.0, 1.0], size=(m, b))
        traces = [(*_gram_traces(_sketches(x, weights, signs, s), b, k), weights[s].T @ np.sum(x[:, s] ** 2, axis=0))
                  for s in snps]
        deleted = deleted_sums(x, weights, signs, snps)
        np.testing.assert_allclose(
            deleted.mean(axis=0), sum(_three_person_sum(*t, n) for t in traces), rtol=1e-10,
            atol=1e-10 * np.max(np.abs(deleted)))
        moments = three_person_moments(SimpleNamespace(
            third_moment_cubic=np.array([t[0] for t in traces]), third_moment_square=np.array([t[1] for t in traces]),
            third_moment_trace=np.array([t[2] for t in traces]), third_moment_probe_deleted=deleted, n_samples=n,
            manifest=labels))
        values.append(moments.value)
        errors.append(moments.standard_error)
    spread = np.std(values, axis=0, ddof=1)
    ratio = np.sqrt(np.mean(np.square(errors), axis=0)) / spread
    # 200 draws know the spread to about 5 per cent.
    assert np.all((ratio > low) & (ratio < high)), ratio


def _exact_kept_middle(outer, middle, n):
    """mean over ordered distinct triples of K_a[i,i'] M_b[i',i''] K_c[i'',i] (full outer, kept middle kernels)."""
    k = len(outer)
    zero = [kernel - np.diag(np.diag(kernel)) for kernel in outer]
    mid = [kernel - np.diag(np.diag(kernel)) for kernel in middle]
    out = np.array([[[np.sum((zero[a] @ mid[b]) * zero[c].T) for c in range(k)] for b in range(k)] for a in range(k)])
    return out / (n * (n - 1) * (n - 2))


def test_kept_middle_moments_follow_the_kept_snps() -> None:
    """A fit on some target SNPs puts the kept-SNP kernel in the middle. Dropping a whole partition is exact up to the
    repeated-person approximation; within a partition the kept SNPs stand for it, which leaves the error of the moments
    of all SNPs for a drop that follows the LD scores, and none for a drop at random."""
    rng = np.random.default_rng(813)
    n, k = 600, 2
    blocks = []
    for _ in range(2):                                      # two partitions of runs with different LD
        parts = []
        for size, rho in ((24, 0.4), (8, 0.8), (8, 0.8), (4, 0.95), (4, 0.95), (2, 0.0), (2, 0.0)):
            latent = rng.normal(size=(n, 1))
            parts.append(np.sqrt(rho) * latent + np.sqrt(1.0 - rho) * rng.normal(size=(n, size)))
        blocks.append(np.column_stack(parts))
    x = np.column_stack(blocks)
    x = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
    m = x.shape[1]
    partition = np.repeat([0, 1], [blocks[0].shape[1], blocks[1].shape[1]])
    weights = np.column_stack([np.ones(m), rng.uniform(0.0, 2.0, m)])
    raw = [[x[:, partition == h] @ (weights[partition == h, a][:, None] * x[:, partition == h].T) for a in range(k)]
           for h in range(2)]
    cubic = [[[[np.trace(r[a] @ r[b] @ r[c]) for c in range(k)] for b in range(k)] for a in range(k)] for r in raw]
    square = [[[np.sum(r[a] * r[b]) for b in range(k)] for a in range(k)] for r in raw]
    trace = [[np.trace(r[a]) for a in range(k)] for r in raw]
    masses = weights.sum(axis=0)
    correlation = x.T @ x / (n - 1.0)
    np.fill_diagonal(correlation, 0.0)
    ldscores = (correlation ** 2) @ weights                 # different-person intercept LD scores (up to scale)
    full = [(raw[0][a] + raw[1][a]) / masses[a] for a in range(k)]

    total = sum(_three_person_sum(*(np.array(v[h]) for v in (cubic, square, trace)), n) for h in range(2))
    noisy = total[None] * (1.0 + 0.01 * rng.normal(size=(5, 1, 1, 1)))

    partition_masses = np.array([weights[partition == h].sum(axis=0) for h in range(2)])

    def reference(kept, record=True):
        # As restrict_generalized_gxe_reference_targets_v1 leaves it: zero weight on the dropped SNPs, the partition
        # weights over all SNPs in the record.
        restriction = {"source_masses": list(masses)}
        if record:
            restriction["source_partition_masses"] = partition_masses.tolist()
        return SimpleNamespace(
            third_moment_cubic=np.array(cubic), third_moment_square=np.array(square),
            third_moment_trace=np.array(trace), third_moment_probe_deleted=noisy, n_samples=n, source_masses=masses,
            target_restriction=restriction, target_mask_bool=kept, annotations=weights * kept[:, None],
            variant_layer_ldscores=ldscores.astype(np.float32), variant_layer_partition=partition,
            manifest={"variant_layer": {"partitions": {"labels": ["1", "2"]}},
                      "axes": {"annotations": {"masses": list(weights[kept].sum(axis=0)), "names": ["a0", "a1"]}}})

    def exact(kept):
        middle = [x[:, kept] @ (weights[kept, a][:, None] * x[:, kept].T) / weights[kept, a].sum() for a in range(k)]
        return _exact_kept_middle(full, middle, n)

    whole = partition == 0
    moments = three_person_moments(reference(whole))
    assert moments.kept_middle is not None
    np.testing.assert_allclose(moments.value, exact(whole), rtol=0.05)
    for kept in (ldscores[:, 0] <= np.quantile(ldscores[:, 0], 0.7), rng.uniform(size=m) < 0.6):
        np.testing.assert_allclose(three_person_moments(reference(kept)).value, exact(kept), rtol=0.12)
    with pytest.raises(ValueError, match="weights over all SNPs"):
        three_person_moments(reference(whole, record=False))
    # Dropping a whole partition scales the relative standard error of the all-SNP lambda3 by
    # sqrt(sum_h |T3_h| / |T3_kept|), and the replicates carry the same standard error.
    sums = np.array([_three_person_sum(*(np.array(v[h]) for v in (cubic, square, trace)), n) for h in range(2)])
    inflation = np.sqrt(np.abs(sums).sum(axis=0) / np.abs(sums[0]))
    np.testing.assert_allclose(moments.standard_error,
                               inflation * moments.relative_standard_error * np.abs(moments.value), rtol=1e-12)
    spread = moments.replicates - moments.replicates.mean(axis=0)
    np.testing.assert_allclose(np.sqrt((moments.probes - 1.0) / moments.probes * np.sum(spread ** 2, axis=0)),
                               moments.standard_error, rtol=1e-10)
    assert np.all(moments.relative_standard_error > 0.0) and np.all(moments.relative_standard_error < 0.1)
    # A drop within partitions scales it by sqrt(sum_h s_h^2 |T3_h| sum_h |T3_h|) / sum_h s_h |T3_h|, which is 1 when
    # every partition keeps the same share.
    alternate = np.arange(m) % 2 == 0
    every = three_person_moments(reference(alternate))
    shares = np.array([weights[alternate & (partition == h)].sum(axis=0) / partition_masses[h] for h in range(2)])
    s, size = shares[:, None, :, None], np.abs(sums)
    inflation = np.sqrt((s * s * size).sum(axis=0) * size.sum(axis=0)) / (s * size).sum(axis=0)
    assert np.all(inflation >= 1.0 - 1e-12) and np.all(inflation < 1.1)
    np.testing.assert_allclose(every.standard_error, inflation * every.relative_standard_error * np.abs(every.value),
                               rtol=1e-12)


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
        run, _ = _reference(wf, (prefix, genotype, basis, fixed, annotations, phenotypes), blocks=8, variant_strata=4,
                            third_moments=True)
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
    # The kept middle shares each partition's sum by its kept annotation weight over its weight over all SNPs, also
    # after a second restriction and a round trip.
    sections = [np.arange(SPLIT), np.arange(SPLIT, m)]
    weights = np.asarray(reference.annotations, dtype=np.float64)
    whole_masses = np.array([weights[section].sum(axis=0) for section in sections])
    full_moments = three_person_moments(reference)
    n = float(reference.n_samples)
    for drop in (np.arange(m) < 10, (np.arange(m) < 10) | (np.arange(m) >= m - 7)):
        twice = restrict_generalized_gxe_reference_targets_v1(restricted, exclude_snps=drop)
        for derived in (twice, load_generalized_gxe_variant_reference_v1(
                write_generalized_gxe_variant_reference_v1(twice, tmp_path / f"restricted_{int(drop.sum())}"))):
            np.testing.assert_allclose(derived.target_restriction["source_partition_masses"], whole_masses,
                                       rtol=1e-12)
            kept = weights * ~drop[:, None]
            shares = np.array([kept[section].sum(axis=0) for section in sections]) / whole_masses
            masses = weights.sum(axis=0)
            expected = np.einsum("habc,hb->abc", full_moments.partition_sums, shares) / (
                np.einsum("a,b,c->abc", masses, kept.sum(axis=0), masses) * n * (n - 1.0) * (n - 2.0))
            np.testing.assert_allclose(three_person_moments(derived).value, expected, rtol=1e-10)
    moments = three_person_moments(reference)
    assert moments.value.shape == (2, 2, 2) and np.all(np.isfinite(moments.value))
    assert moments.probes == 16 and np.all(np.isfinite(moments.standard_error))
    signs = np.asarray(GlobalVariantProbeSpec(root_seed=91, probe_offset=0, probe_count=16).generate(
        np.arange(m, dtype=np.uint64)), dtype=np.float64)
    deleted = deleted_sums(genotype, annotations, signs, [np.arange(SPLIT), np.arange(SPLIT, m)])
    np.testing.assert_allclose(reference.third_moment_probe_deleted, deleted, rtol=1e-9,
                               atol=1e-10 * np.max(np.abs(deleted)))
