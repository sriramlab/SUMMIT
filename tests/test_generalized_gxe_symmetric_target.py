"""Symmetric pass-2 target layout of the native generalized GxE reference.

The native context forms Y[a, c] = g^T (phi_a phi_c . V) - (U^T D_a g)^T
(U^T D_c V) with one GEMM family per distinct context product and a rank-R
correction, and reduces the product cells from the symmetric probe Gram. These
tests compare it with the ordered-layout Python reference on synthetic data
with strong population structure, exposures correlated with the principal
components, and fixed effects that contain those components; they also check
the planner's decoupled tiles and the block-level integrity verification.
"""

from __future__ import annotations

from dataclasses import replace

import os
from pathlib import Path

import numpy as np
import pytest
from bed_reader import to_bed

from generalized_gxe_variant_ldscore_oracle import (
    exact_component_kernel_diagonal,
    orthonormalize,
)
from summit.ldscore.generalized_gxe_native import GeneralizedGxENativeBEDExecutor
from summit.ldscore.generalized_gxe_variant import (
    DEFAULT_FP32_TARGET_PERSON_CHUNK,
    DEFAULT_TARGET_PRECISION,
    GeneralizedGxEPlanInputs,
    GlobalVariantProbeSpec,
    context_product_families,
    plan_generalized_gxe_variant_work,
)
import summit.ldscore.generalized_gxe_variant as variant_module
from test_generalized_gxe_native import _native, _reference


def _structured_fixture(
    tmp_path: Path,
    *,
    n: int,
    m: int,
    q: int,
    k: int,
    basis_kind: str,
    annotation_kind: str,
    rank: int,
    probes: int,
    seed: int,
):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 3, size=n)
    ancestral = rng.uniform(0.1, 0.9, size=m)
    fst = 0.1
    frequencies = rng.beta(
        ancestral * (1.0 - fst) / fst,
        (1.0 - ancestral) * (1.0 - fst) / fst,
        size=(3, m),
    ).clip(0.03, 0.97)
    raw = rng.binomial(2, frequencies[labels]).astype(np.float64)
    raw[0], raw[1], raw[2] = 0.0, 1.0, 2.0
    raw[3:][rng.random((n - 3, m)) < 0.002] = np.nan
    prefix = tmp_path / f"symmetric_{basis_kind}_{annotation_kind}_q{q}_k{k}"
    to_bed(str(prefix) + ".bed", raw)

    means = np.nanmean(raw, axis=0)
    genotype = np.where(np.isnan(raw), means, raw) - means
    genotype *= np.sqrt((n - 1) / np.sum(genotype * genotype, axis=0))
    genotype = np.asfortranarray(genotype)

    left, _, _ = np.linalg.svd(genotype, full_matrices=False)
    pcs = left[:, :10] * np.sqrt(n)
    exposure = 0.8 * pcs[:, 0] + 0.5 * pcs[:, 1] + 0.4 * rng.normal(size=n)
    if basis_kind == "continuous":
        columns = [np.ones(n), exposure]
        for index in range(2, q):
            columns.append(
                (0.2 + 0.05 * index) * exposure**2
                + 0.6 * pcs[:, index % 10]
                + rng.normal(size=n)
            )
        basis = np.column_stack(columns[:q])
    elif basis_kind == "onehot":
        edges = np.quantile(exposure, np.linspace(0.0, 1.0, q + 1)[1:-1])
        group = np.searchsorted(edges, exposure)
        basis = (group[:, None] == np.arange(q)[None, :]).astype(np.float64)
    else:
        raise ValueError(basis_kind)
    basis = np.asfortranarray(basis)

    candidates = [np.ones(n), *pcs.T, exposure, *(exposure[:, None] * pcs).T]
    while len(candidates) < rank:
        candidates.append(rng.normal(size=n))
    fixed = orthonormalize(np.column_stack(candidates[:rank]))

    if annotation_kind == "single":
        annotations = rng.uniform(0.2, 1.5, size=(m, 1))
    elif annotation_kind == "disjoint":
        annotations = np.zeros((m, k))
        annotations[np.arange(m), rng.integers(0, k, size=m)] = rng.uniform(
            0.2, 1.5, size=m
        )
        annotations[:k] = 0.0
        annotations[np.arange(k), np.arange(k)] = 1.0
    elif annotation_kind == "overlap":
        annotations = rng.uniform(0.0, 1.5, size=(m, k))
        annotations[annotations < 0.3] = 0.0
        annotations[np.arange(m), rng.integers(0, k, size=m)] += 0.5
    else:
        raise ValueError(annotation_kind)
    probe_spec = GlobalVariantProbeSpec(
        root_seed=seed, probe_offset=3, probe_count=probes
    )
    return prefix, genotype, basis, fixed, annotations, probe_spec


def _symmetric_plan(
    genotype,
    basis,
    annotations,
    probes,
    *,
    variant_width,
    probe_width=None,
    rank=0,
    threads=1,
    source_probe_width=None,
    precision="fp64",
):
    # FP64 unless asked: these tests hold the native product to the Python
    # FP64 reference at 1e-10 or tighter.
    return plan_generalized_gxe_variant_work(
        GeneralizedGxEPlanInputs(
            num_samples=genotype.shape[0],
            num_variants=genotype.shape[1],
            num_basis=basis.shape[1],
            num_annotations=annotations.shape[1],
            num_probes=probes,
            memory_limit_bytes=2 * 1024**3,
            genotype_format="bed",
            fixed_effect_rank=rank,
            threads=threads,
            preferred_variant_block_width=variant_width,
            preferred_target_probe_tile_width=probe_width,
            preferred_source_probe_tile_width=source_probe_width,
            rhs_policy="tiled",
            target_layout="symmetric",
            target_family_count=context_product_families(basis)[1],
            target_precision=precision,
            # The ordered Python reference has no same-person control variate.
            same_person_control_variate=False,
        )
    )


def _per_row_relative(observed, expected) -> float:
    observed = np.asarray(observed).reshape(observed.shape[0], -1)
    expected = np.asarray(expected).reshape(expected.shape[0], -1)
    scale = np.linalg.norm(expected, axis=1)
    scale = np.where(scale > 0.0, scale, 1.0)
    return float(np.max(np.linalg.norm(observed - expected, axis=1) / scale))


def _square_relative(observed, expected) -> float:
    diagonal = np.sqrt(np.abs(np.outer(np.diag(expected), np.diag(expected))))
    diagonal = np.where(diagonal > 0.0, diagonal, 1.0)
    return float(np.max(np.abs(observed - expected) / diagonal))


CASES = (
    # q, k, basis, annotations, rank, n, m, probes, block, tile
    (2, 1, "continuous", "single", 2, 600, 96, 12, 32, None),
    (3, 3, "continuous", "overlap", 12, 700, 120, 12, 48, 5),
    (3, 3, "continuous", "disjoint", 5, 700, 120, 12, 48, None),
    (6, 2, "onehot", "disjoint", 40, 900, 100, 10, 40, 4),
    (6, 2, "continuous", "overlap", 40, 900, 100, 10, 64, None),
    (10, 1, "continuous", "single", 200, 1000, 80, 8, 40, None),
    (10, 2, "onehot", "overlap", 60, 1000, 80, 8, 40, 3),
)


@pytest.mark.parametrize(
    ("q", "k", "basis_kind", "annotation_kind", "rank", "n", "m", "probes",
     "block", "tile"),
    CASES,
)
@pytest.mark.parametrize("backend", ("dense", "packed"))
def test_symmetric_target_matches_ordered_reference_on_structured_data(
    tmp_path: Path, q, k, basis_kind, annotation_kind, rank, n, m, probes,
    block, tile, backend,
) -> None:
    prefix, genotype, basis, fixed, annotations, probe_spec = (
        _structured_fixture(
            tmp_path, n=n, m=m, q=q, k=k, basis_kind=basis_kind,
            annotation_kind=annotation_kind, rank=rank, probes=probes,
            seed=7000 + 97 * q + 13 * k + rank,
        )
    )
    families, count = context_product_families(basis)
    assert count == (q if basis_kind == "onehot" else q * (q + 1) // 2)
    plan = _symmetric_plan(
        genotype, basis, annotations, probes, variant_width=block,
        probe_width=tile, rank=rank,
    )
    width = int(plan.tiling["probe_tile_width"])
    pass1, expected = _reference(
        genotype=genotype, basis=basis, fixed=fixed, annotations=annotations,
        probe_spec=probe_spec, plan=plan, probe_width=width,
    )
    executor, observed = _native(
        prefix=prefix, basis=basis, fixed=fixed, annotations=annotations,
        probe_spec=probe_spec, plan=plan, probe_width=width,
        backend=backend, threads=1,
    )
    info = dict(executor.info())
    assert info["target_layout"] == "symmetric"
    assert info["target_family_count"] == count
    np.testing.assert_allclose(
        observed.base_sources, pass1.base_sources, rtol=1e-11, atol=1e-11
    )
    assert _per_row_relative(
        observed.directional_ldscores, expected.directional_ldscores
    ) <= 1e-10
    for name in ("genetic_gram", "directed_numerator", "symmetric_numerator"):
        assert _square_relative(
            getattr(observed, name), getattr(expected, name)
        ) <= 1e-11, name
    assert _per_row_relative(
        observed.component_kernel_diagonal, expected.component_kernel_diagonal
    ) <= 1e-11
    if k * q * (q + 1) // 2 * n * n <= 2 * 10**6:
        # The dense oracle forms every n x n component kernel.
        exact = exact_component_kernel_diagonal(
            genotype, basis, fixed, annotations
        )
        assert _per_row_relative(
            observed.component_kernel_diagonal, exact
        ) <= 1e-11
    telemetry = dict(observed.telemetry)
    # Exposures follow the PCs and the fixed effects contain them, yet the
    # rank-R correction cancels little of the family product.
    assert 0.5 < telemetry["symmetric_target_aggregate_cancellation"] < 10.0
    assert telemetry["symmetric_target_maximum_row_cancellation"] < 100.0
    assert telemetry["symmetric_target_high_cancellation_rows"] == 0


def test_symmetric_target_tiles_and_threads_agree(tmp_path: Path) -> None:
    prefix, genotype, basis, fixed, annotations, probe_spec = (
        _structured_fixture(
            tmp_path, n=800, m=96, q=3, k=2, basis_kind="continuous",
            annotation_kind="overlap", rank=10, probes=12, seed=7311,
        )
    )
    results = []
    for tile, block in ((1, 96), (5, 32), (12, 40)):
        plan = _symmetric_plan(
            genotype, basis, annotations, 12, variant_width=block,
            probe_width=tile, rank=10,
        )
        _, observed = _native(
            prefix=prefix, basis=basis, fixed=fixed, annotations=annotations,
            probe_spec=probe_spec, plan=plan, probe_width=tile,
            backend="dense", threads=1,
        )
        results.append(observed)
    for other in results[1:]:
        assert _per_row_relative(
            other.directional_ldscores, results[0].directional_ldscores
        ) <= 1e-13
        assert _square_relative(
            other.genetic_gram, results[0].genetic_gram
        ) <= 1e-13


def _protected_case(tmp_path: Path):
    # 2 * 512 variants * 384 columns * 4000 samples > 1e9 flops: the target
    # products run on vendor BLAS behind the checksum protocol, two products
    # per decoded block.
    return _structured_fixture(
        tmp_path, n=4000, m=512, q=3, k=2, basis_kind="continuous",
        annotation_kind="overlap", rank=6, probes=64, seed=7401,
    )


def test_protected_target_products_use_one_prepared_operand_per_block(
    tmp_path: Path,
) -> None:
    prefix, genotype, basis, fixed, annotations, probe_spec = _protected_case(
        tmp_path
    )
    plan = _symmetric_plan(
        genotype, basis, annotations, 64, variant_width=512, probe_width=32,
        rank=6,
    )
    assert plan.tiling["target_gemm_columns"] == 6 * 32 * 2
    pass1, expected = _reference(
        genotype=genotype, basis=basis, fixed=fixed, annotations=annotations,
        probe_spec=probe_spec, plan=plan, probe_width=32,
    )
    executor, observed = _native(
        prefix=prefix, basis=basis, fixed=fixed, annotations=annotations,
        probe_spec=probe_spec, plan=plan, probe_width=32, backend="dense",
        threads=1,
    )
    info = dict(executor.info())
    assert info["target_tn_calls"] == 2
    assert info["prepared_left_operands"] == 1
    assert info["left_operand_verifications"] == 1
    assert info["protected_integrity_audit_count"] >= 2
    assert info["integrity_failures"] == 0
    assert _per_row_relative(
        observed.directional_ldscores, expected.directional_ldscores
    ) <= 1e-10
    assert _square_relative(
        observed.genetic_gram, expected.genetic_gram
    ) <= 1e-11


@pytest.mark.parametrize("phase", ("pass2_tn_left", "pass2_correction_nn"))
@pytest.mark.parametrize("protected", (False, True))
def test_left_operand_change_between_products_fails_before_publication(
    tmp_path: Path, protected: bool, phase: str,
) -> None:
    """A changed decoded block, or a corrupted rank-R target correction,
    stops the run before any result of the block is published."""
    from summit import gxeldcore

    if protected:
        prefix, genotype, basis, fixed, annotations, probe_spec = (
            _protected_case(tmp_path)
        )
        plan = _symmetric_plan(
            genotype, basis, annotations, 64, variant_width=512,
            probe_width=32, rank=6,
        )
        tile = 32
    else:
        prefix, genotype, basis, fixed, annotations, probe_spec = (
            _structured_fixture(
                tmp_path, n=300, m=40, q=3, k=2, basis_kind="continuous",
                annotation_kind="overlap", rank=4, probes=12, seed=7501,
            )
        )
        plan = _symmetric_plan(
            genotype, basis, annotations, 12, variant_width=40,
            probe_width=3, rank=4,
        )
        tile = 3
    configured = int(gxeldcore.configured_blas_threads())
    build = gxeldcore.build_info()
    if build.get("blas_runtime_environment_immutable"):
        configured = int(build["blas_runtime_threads"])
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    descriptors = {
        suffix: os.open(str(prefix) + suffix, flags)
        for suffix in (".bed", ".bim", ".fam")
    }
    try:
        executor = GeneralizedGxENativeBEDExecutor(
            stable_descriptors=descriptors,
            row_selection=None,
            ddof=1,
            basis=basis,
            fixed_effect_basis=fixed,
            annotations=annotations,
            annotation_names=tuple(
                f"annotation_{index}" for index in range(annotations.shape[1])
            ),
            annotation_masses=np.asarray(
                [
                    np.cumsum(annotations[:, index], dtype=np.longdouble)[-1]
                    for index in range(annotations.shape[1])
                ],
                dtype=np.float64,
            ),
            probe_spec=probe_spec,
            work_plan=plan,
            probe_tile_width=tile,
            same_person_sample_tile_width=64,
            threads=configured if configured > 0 else 1,
            qualification_fault_injection={
                "phase": phase,
                "row": 5,
                "column": 7,
                "delta": 0.25,
            },
        )
        with pytest.raises(
            RuntimeError,
            match=(
                "changed during its target products"
                if phase == "pass2_tn_left"
                else "target correction algebraic checksum"
            ),
        ):
            executor.execute()
        info = dict(executor.info())
        assert info["state"] == "failed"
        assert info["qualification_fault_injected"] is True
        assert info["integrity_failures"] >= 1
        assert info["prepared_left_operands"] == 1
        assert info["target_tn_calls"] >= 1
        if protected:
            assert info["protected_integrity_audit_count"] >= 1
        with pytest.raises(RuntimeError, match="single-use"):
            executor.execute()
    finally:
        for descriptor in descriptors.values():
            os.close(descriptor)


def test_native_executor_requires_a_symmetric_plan(tmp_path: Path) -> None:
    prefix, genotype, basis, fixed, annotations, probe_spec = (
        _structured_fixture(
            tmp_path, n=200, m=24, q=2, k=1, basis_kind="continuous",
            annotation_kind="single", rank=2, probes=8, seed=7601,
        )
    )
    ordered = plan_generalized_gxe_variant_work(
        GeneralizedGxEPlanInputs(
            num_samples=200, num_variants=24, num_basis=2, num_annotations=1,
            num_probes=8, memory_limit_bytes=512 * 1024**2,
            genotype_format="bed", fixed_effect_rank=2,
        )
    )
    with pytest.raises(ValueError, match="target_layout='symmetric'"):
        _native(
            prefix=prefix, basis=basis, fixed=fixed, annotations=annotations,
            probe_spec=probe_spec, plan=ordered,
            probe_width=int(ordered.tiling["probe_tile_width"]),
            backend="dense", threads=1,
        )
    # A plan that budgets fewer product families than the basis has is
    # refused before any allocation.
    narrow = plan_generalized_gxe_variant_work(
        GeneralizedGxEPlanInputs(
            num_samples=200, num_variants=24, num_basis=2, num_annotations=1,
            num_probes=8, memory_limit_bytes=512 * 1024**2,
            genotype_format="bed", fixed_effect_rank=2,
            target_layout="symmetric", target_family_count=2,
        )
    )
    with pytest.raises(ValueError, match="product families"):
        _native(
            prefix=prefix, basis=basis, fixed=fixed, annotations=annotations,
            probe_spec=probe_spec, plan=narrow,
            probe_width=int(narrow.tiling["probe_tile_width"]),
            backend="dense", threads=1,
        )


def test_context_product_families() -> None:
    rng = np.random.default_rng(3)
    n = 50
    exposure = rng.normal(size=n)
    continuous = np.column_stack([np.ones(n), exposure, exposure**2])
    family, count = context_product_families(continuous)
    assert count == 5  # 1*e^2 and e*e are the same product
    assert family[0, 2] == family[1, 1]
    assert np.array_equal(family, family.T)
    group = rng.integers(0, 4, size=n)
    group[:4] = np.arange(4)
    onehot = (group[:, None] == np.arange(4)).astype(float)
    family, count = context_product_families(onehot)
    assert count == 4
    assert np.all(family[~np.eye(4, dtype=bool)] == -1)
    assert sorted(np.diag(family)) == [0, 1, 2, 3]


def test_planner_decouples_tiles_and_aims_at_wide_target_products(
    monkeypatch,
) -> None:
    # Planner logic of a native build with the FP32 target product.
    monkeypatch.setattr(variant_module, "native_fp32_target_available", lambda: True)
    base = dict(
        num_samples=338_000, num_variants=450_000, num_basis=10,
        num_annotations=4, num_probes=128,
        memory_limit_bytes=200 * 1024**3, genotype_format="bed",
        fixed_effect_rank=200, threads=8, target_layout="symmetric",
    )
    plan = plan_generalized_gxe_variant_work(GeneralizedGxEPlanInputs(**base))
    assert plan.tiling["source_probe_tile_width"] == 128
    assert 512 <= plan.tiling["target_gemm_columns"] <= 1024 + 55 * 4
    assert plan.tiling["target_family_count"] == 55
    assert plan.peak_resident_bytes <= plan.memory_limit_bytes
    explicit = plan_generalized_gxe_variant_work(GeneralizedGxEPlanInputs(
        **base, preferred_target_probe_tile_width=2,
        preferred_source_probe_tile_width=16,
    ))
    assert explicit.tiling["probe_tile_width"] == 2
    assert explicit.tiling["source_probe_tile_width"] == 16
    columns = plan_generalized_gxe_variant_work(GeneralizedGxEPlanInputs(
        **base, preferred_rhs_tile_columns=55 * 3,
    ))
    assert columns.tiling["probe_tile_width"] == 3
    onehot = plan_generalized_gxe_variant_work(GeneralizedGxEPlanInputs(
        **base, target_family_count=10,
    ))
    assert onehot.tiling["target_family_count"] == 10
    assert 512 <= onehot.tiling["target_gemm_columns"] <= 1024 + 10 * 4
    # The ordered reference layout keeps its Q^2 families.
    ordered = plan_generalized_gxe_variant_work(GeneralizedGxEPlanInputs(
        **{**base, "target_layout": "ordered"}
    ))
    assert ordered.tiling["target_family_count"] == 100
    assert ordered.work["pass2_flops"] > plan.work["pass2_flops"]
    # Colored probes are not built; the message says why.
    with pytest.raises(NotImplementedError, match="colored.*not built"):
        GeneralizedGxEPlanInputs(**{**base, "probe_design": "colored"})
    with pytest.raises(NotImplementedError):
        GeneralizedGxEPlanInputs(**{**base, "target_precision": "fp16"})
    # The symmetric layout's target product defaults to FP32; FP64 is an
    # option, and the only precision of the ordered layout.
    assert plan.tiling["target_precision"] == DEFAULT_TARGET_PRECISION == "fp32"
    assert plan.tiling["target_person_chunk"] == DEFAULT_FP32_TARGET_PERSON_CHUNK
    assert plan.memory["fp32_decoded_genotype_block"] > 0
    assert plan.peak_resident_bytes <= plan.memory_limit_bytes
    assert ordered.tiling["target_precision"] == "fp64"
    assert ordered.tiling["target_person_chunk"] is None
    fp64 = plan_generalized_gxe_variant_work(GeneralizedGxEPlanInputs(
        **base, target_precision="fp64",
    ))
    assert fp64.tiling["target_precision"] == "fp64"
    assert fp64.tiling["target_person_chunk"] is None
    assert fp64.memory.get("fp32_decoded_genotype_block", 0) == 0
    chunked = plan_generalized_gxe_variant_work(GeneralizedGxEPlanInputs(
        **base, target_person_chunk=4096,
    ))
    assert chunked.tiling["target_person_chunk"] == 4096
    with pytest.raises(ValueError, match="symmetric layout"):
        GeneralizedGxEPlanInputs(
            **{**base, "target_layout": "ordered", "target_precision": "fp32"}
        )
    with pytest.raises(ValueError, match="FP32 target product"):
        GeneralizedGxEPlanInputs(
            **base, target_precision="fp64", target_person_chunk=4096
        )
    diagnostic = plan_generalized_gxe_variant_work(GeneralizedGxEPlanInputs(
        **base, probe_column_diagnostic=True,
    ))
    assert diagnostic.memory["probe_directed_numerators"] == 8 * 128 * 220 * 220
    # A native build without the FP32 product defaults to FP64.
    monkeypatch.setattr(variant_module, "native_fp32_target_available", lambda: False)
    without = GeneralizedGxEPlanInputs(**base)
    assert without.effective_target_precision == "fp64"
    assert GeneralizedGxEPlanInputs(**base, target_precision="fp32").effective_target_precision == "fp32"
    monkeypatch.undo()
    # Defaults stay requests: a copy with the ordered layout resolves them again
    # (FP64, no per-probe numerators) instead of refusing them.
    default = GeneralizedGxEPlanInputs(**base)
    assert default.effective_probe_column_diagnostic
    ordered = replace(default, target_layout="ordered")
    assert ordered.effective_target_precision == "fp64"
    assert not ordered.effective_probe_column_diagnostic
    with pytest.raises(ValueError, match="symmetric layout"):
        replace(default, target_layout="ordered", probe_column_diagnostic=True)


@pytest.mark.parametrize("backend", ("dense", "packed"))
def test_fused_trait_statistics_with_grouped_single_annotation_rows(
    tmp_path: Path, backend: str,
) -> None:
    """Grouping variants by annotation must not permute per-variant outputs."""
    from summit.ldscore.generalized_gxe_trait_summary import (
        generalized_gxe_per_variant_trait_statistics,
    )

    prefix, genotype, basis, fixed, annotations, probe_spec = (
        _structured_fixture(
            tmp_path, n=400, m=60, q=3, k=3, basis_kind="continuous",
            annotation_kind="disjoint", rank=5, probes=8, seed=7701,
        )
    )
    rng = np.random.default_rng(11)
    phenotype = rng.normal(size=(genotype.shape[0], 2))
    residual = np.column_stack(
        [np.ones(genotype.shape[0]), basis[:, 1], basis[:, 1] ** 2]
    )
    full = generalized_gxe_per_variant_trait_statistics(
        genotype=genotype, basis=basis, fixed_basis=fixed,
        phenotypes=phenotype, residual_basis=residual,
    )
    plan = plan_generalized_gxe_variant_work(
        GeneralizedGxEPlanInputs(
            num_samples=genotype.shape[0], num_variants=genotype.shape[1],
            num_basis=3, num_annotations=3, num_probes=8,
            memory_limit_bytes=512 * 1024**2, genotype_format="bed",
            fixed_effect_rank=fixed.shape[1], threads=1,
            preferred_variant_block_width=25,
            preferred_target_probe_tile_width=4,
            component_diagonal_sample_tile_width=64,
            num_traits=2, num_residual_components=3,
            target_layout="symmetric",
            # The packed backend runs the FP64 target product only.
            target_precision="fp64" if backend == "packed" else None,
        )
    )
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    descriptors = {
        suffix: os.open(str(prefix) + suffix, flags)
        for suffix in (".bed", ".bim", ".fam")
    }
    from summit import gxeldcore

    build = gxeldcore.build_info()
    threads = (
        int(build["blas_runtime_threads"])
        if build.get("blas_runtime_environment_immutable", False)
        else max(1, int(gxeldcore.configured_blas_threads()))
    )
    try:
        executor = GeneralizedGxENativeBEDExecutor(
            stable_descriptors=descriptors, row_selection=None, ddof=1,
            basis=basis, fixed_effect_basis=fixed, annotations=annotations,
            annotation_names=("a0", "a1", "a2"),
            annotation_masses=np.asarray(
                [
                    np.cumsum(annotations[:, index], dtype=np.longdouble)[-1]
                    for index in range(3)
                ],
                dtype=np.float64,
            ),
            probe_spec=probe_spec, work_plan=plan, threads=threads,
            backend=backend, phenotypes=full.normalized_phenotypes,
            residual_basis=residual, same_person_sample_tile_width=64,
            publish_component_kernel_diagonal=True,
        )
        result = executor.execute()
    finally:
        for descriptor in descriptors.values():
            os.close(descriptor)
    assert dict(executor.info())["singleton_annotation_rows"] is True
    np.testing.assert_allclose(
        result.trait_scores, full.scores, rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(
        result.trait_residual_information, full.residual_information,
        rtol=1e-11, atol=1e-11,
    )
