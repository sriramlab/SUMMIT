"""FP32 target product, reference build record and probe-noise diagnostic.

The native generalized GxE reference can run its pass-2 target product in FP32
(SGEMM over person chunks, FP64 accumulation across chunks, an FP32-scaled
checksum with FP64 recomputation of flagged columns).  These tests compare it
with the FP64 product on the same probes, inject faults into its operands and
outputs, round-trip the reference build record through the artifact, the CLI
and the fit, and check the fit's probe-noise diagnostic against the Monte Carlo
variance over probe seeds.  Synthetic data only.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from summit.ldscore.generalized_gxe_native import GeneralizedGxENativeBEDExecutor
from summit.ldscore.generalized_gxe_probe_noise import (
    CONTEXT_FOURTH_MOMENT_WARNING,
    HeavyTailedContextWarning,
    PROBE_NOISE_NOTE_SHARE,
    context_fourth_moment_diagnostics,
    reference_build_of,
)
from summit.ldscore.generalized_gxe_variant import (
    DEFAULT_FP32_TARGET_PERSON_CHUNK,
    DEFAULT_TARGET_PRECISION,
    GeneralizedGxEPlanInputs,
    context_product_families,
    default_target_precision,
    native_fp32_target_available,
    plan_generalized_gxe_variant_work,
)
from test_generalized_gxe_native import _native
from test_generalized_gxe_symmetric_target import (
    _per_row_relative,
    _protected_case,
    _square_relative,
    _structured_fixture,
)

# Native builds without the FP32 target product (not OpenBLAS, or without the
# GEMM integrity checks) plan FP64 by default and skip the FP32 runs.
needs_fp32 = pytest.mark.skipif(
    not native_fp32_target_available(),
    reason="the native build has no FP32 target product",
)

WORKFLOW_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "generalized_gxe" / "workflow.py"
)


def _workflow():
    name = "generalized_gxe_workflow"
    if name in sys.modules:
        return sys.modules[name]
    sys.path.insert(0, str(WORKFLOW_PATH.parent))
    spec = importlib.util.spec_from_file_location(name, WORKFLOW_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _plan(
    genotype, basis, annotations, probes, *, variant_width, probe_width, rank,
    precision="fp64", chunk=None, diagnostic=False, rhs_policy="tiled",
):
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
            threads=1,
            preferred_variant_block_width=variant_width,
            preferred_target_probe_tile_width=probe_width,
            rhs_policy=rhs_policy,
            target_layout="symmetric",
            target_family_count=context_product_families(basis)[1],
            target_precision=precision,
            target_person_chunk=chunk,
            probe_column_diagnostic=diagnostic,
            # Fixed, so that keeping the per-probe numerators changes nothing:
            # by default the control variate, which fits its coefficients on
            # them, is on only when they are kept.
            same_person_control_variate=False,
        )
    )


def _run(case, plan, *, backend="dense", fault=None):
    prefix, genotype, basis, fixed, annotations, probe_spec = case
    return _native(
        prefix=prefix, basis=basis, fixed=fixed, annotations=annotations,
        probe_spec=probe_spec, plan=plan,
        probe_width=int(plan.tiling["probe_tile_width"]), backend=backend,
        threads=1, qualification_fault_injection=fault,
    )


# FP32 against FP64 on the same probes: the products differ by FP32 rounding
# of chunk-length dot products (relative ~1e-7 per entry); the Gram, a sum
# over many products, moves by ~1e-8 of its diagonal scale.
FP32_CASES = (
    # q, k, basis, annotations, rank, n, m, probes, block, tile, chunk
    (2, 1, "continuous", "single", 2, 600, 96, 12, 32, None, 256),
    (3, 3, "continuous", "overlap", 12, 700, 120, 12, 48, 5, 128),
    (3, 3, "continuous", "disjoint", 5, 700, 120, 12, 48, None, None),
    (6, 2, "onehot", "disjoint", 40, 900, 100, 10, 40, 4, 300),
    (10, 2, "onehot", "overlap", 60, 1000, 80, 8, 40, 3, 512),
)


@needs_fp32
@pytest.mark.parametrize(
    ("q", "k", "basis_kind", "annotation_kind", "rank", "n", "m", "probes",
     "block", "tile", "chunk"),
    FP32_CASES,
)
def test_fp32_target_matches_fp64_with_the_same_probes(
    tmp_path: Path, q, k, basis_kind, annotation_kind, rank, n, m, probes,
    block, tile, chunk,
) -> None:
    case = _structured_fixture(
        tmp_path, n=n, m=m, q=q, k=k, basis_kind=basis_kind,
        annotation_kind=annotation_kind, rank=rank, probes=probes,
        seed=8100 + q * 10 + k,
    )
    _, genotype, basis, _, annotations, _ = case
    common = dict(variant_width=block, probe_width=tile, rank=rank)
    _, fp64 = _run(case, _plan(genotype, basis, annotations, probes, **common))
    executor, fp32 = _run(case, _plan(
        genotype, basis, annotations, probes, precision="fp32", chunk=chunk,
        **common,
    ))
    assert _per_row_relative(
        fp32.directional_ldscores, fp64.directional_ldscores
    ) <= 2e-5
    assert _square_relative(fp32.genetic_gram, fp64.genetic_gram) <= 1e-6
    assert _square_relative(
        fp32.directed_numerator, fp64.directed_numerator
    ) <= 1e-6
    # Same-person moments, kernel diagonals and pass-1 sources do not use
    # the target product.
    np.testing.assert_array_equal(fp32.same_person, fp64.same_person)
    np.testing.assert_array_equal(
        fp32.component_kernel_diagonal, fp64.component_kernel_diagonal
    )
    np.testing.assert_array_equal(fp32.base_sources, fp64.base_sources)
    telemetry = dict(fp32.telemetry)
    assert telemetry["target_precision"] == "fp32"
    expected_chunk = min(n, chunk or DEFAULT_FP32_TARGET_PERSON_CHUNK)
    assert telemetry["target_person_chunk"] == expected_chunk
    statistics = dict(telemetry["fp32_target"])
    assert statistics["chunks"] == statistics["calls"] * -(-n // expected_chunk)
    assert statistics["material_columns"] == 0
    assert statistics["checked_columns"] > 0
    assert dict(fp64.telemetry)["target_precision"] == "fp64"
    info = dict(executor.info())
    assert info["integrity_failures"] == 0
    assert info["target_precision"] == "fp32"


@needs_fp32
def test_fp32_protected_products_share_one_prepared_operand(
    tmp_path: Path,
) -> None:
    case = _protected_case(tmp_path)
    _, genotype, basis, _, annotations, _ = case
    common = dict(variant_width=512, probe_width=32, rank=6)
    _, fp64 = _run(case, _plan(genotype, basis, annotations, 64, **common))
    executor, fp32 = _run(case, _plan(
        genotype, basis, annotations, 64, precision="fp32", chunk=1024,
        diagnostic=True, **common,
    ))
    info = dict(executor.info())
    assert info["target_tn_calls"] == 2
    assert info["prepared_left_operands"] == 1
    assert info["left_operand_verifications"] == 1
    assert info["integrity_failures"] == 0
    assert _per_row_relative(
        fp32.directional_ldscores, fp64.directional_ldscores
    ) <= 2e-5
    assert _square_relative(fp32.genetic_gram, fp64.genetic_gram) <= 1e-6
    statistics = dict(dict(fp32.telemetry)["fp32_target"])
    assert statistics["chunks"] == 2 * 4
    assert statistics["material_columns"] == 0
    # The checksum's error model is conservative on clean products.
    assert statistics["maximum_checksum_ratio"] < 1.0
    # Per-probe numerators average to the published one.
    per_probe = fp32.probe_directed_numerator
    assert per_probe.shape == (64, *fp32.directed_numerator.shape)
    np.testing.assert_allclose(
        per_probe.mean(axis=0), fp32.directed_numerator,
        rtol=0.0, atol=1e-9 * np.max(np.abs(fp32.directed_numerator)),
    )


def test_probe_column_diagnostic_leaves_fp64_results_bit_identical(
    tmp_path: Path,
) -> None:
    case = _structured_fixture(
        tmp_path, n=700, m=120, q=3, k=3, basis_kind="continuous",
        annotation_kind="overlap", rank=12, probes=12, seed=8201,
    )
    _, genotype, basis, _, annotations, _ = case
    common = dict(variant_width=48, probe_width=5, rank=12)
    _, plain = _run(case, _plan(genotype, basis, annotations, 12, **common))
    _, with_columns = _run(case, _plan(
        genotype, basis, annotations, 12, diagnostic=True, **common,
    ))
    for name in (
        "directional_ldscores", "directed_numerator", "symmetric_numerator",
        "genetic_gram", "same_person", "component_kernel_diagonal",
    ):
        np.testing.assert_array_equal(
            getattr(with_columns, name), getattr(plain, name)
        )
    assert plain.probe_directed_numerator is None
    per_probe = with_columns.probe_directed_numerator
    assert per_probe.shape == (12, *plain.directed_numerator.shape)
    np.testing.assert_allclose(
        per_probe.mean(axis=0), plain.directed_numerator,
        rtol=0.0, atol=1e-12 * np.max(np.abs(plain.directed_numerator)),
    )


def _fault_case(tmp_path: Path, protected: bool):
    if protected:
        case = _protected_case(tmp_path)
        _, genotype, basis, _, annotations, _ = case
        plan = _plan(
            genotype, basis, annotations, 64, variant_width=512,
            probe_width=32, rank=6, precision="fp32", chunk=1024,
        )
    else:
        case = _structured_fixture(
            tmp_path, n=300, m=40, q=3, k=2, basis_kind="continuous",
            annotation_kind="overlap", rank=4, probes=12, seed=7501,
        )
        _, genotype, basis, _, annotations, _ = case
        plan = _plan(
            genotype, basis, annotations, 12, variant_width=40,
            probe_width=3, rank=4, precision="fp32", chunk=128,
        )
    return case, plan


def _executor(case, plan, fault):
    from summit import gxeldcore

    prefix, _, basis, fixed, annotations, probe_spec = case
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
        executor = _construct(
            descriptors, plan, fault, basis, fixed, annotations, probe_spec,
            configured,
        )
    except BaseException:
        for descriptor in descriptors.values():
            os.close(descriptor)
        raise
    return executor, descriptors


def _construct(
    descriptors, plan, fault, basis, fixed, annotations, probe_spec, configured,
):
    return GeneralizedGxENativeBEDExecutor(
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
        probe_tile_width=int(plan.tiling["probe_tile_width"]),
        same_person_sample_tile_width=64,
        threads=configured if configured > 0 else 1,
        qualification_fault_injection=fault,
    )


@needs_fp32
@pytest.mark.parametrize(
    ("phase", "delta", "message"),
    (
        # A changed FP32 decoded block between two target products of the
        # block: the end-of-block fingerprint of the float operand rejects it.
        ("pass2_tn_left", 0.25, "changed during its target products"),
        # A corrupted published product entry. The FP32 audit's tolerance is
        # lambda u32 sqrt(L) times the column's operand norm, so the fault
        # must exceed it (here by orders of magnitude).
        ("pass2_tn", 1.0e3, "algebraic checksum detected corrupted output"),
        # The rank-R correction stays FP64 and keeps its own checksum.
        ("pass2_correction_nn", 0.25, "target correction algebraic checksum"),
    ),
)
@pytest.mark.parametrize("protected", (False, True))
def test_fp32_faults_stop_the_run_before_publication(
    tmp_path: Path, protected: bool, phase: str, delta: float, message: str,
) -> None:
    case, plan = _fault_case(tmp_path, protected)
    executor, descriptors = _executor(
        case, plan, {"phase": phase, "row": 5, "column": 7, "delta": delta}
    )
    try:
        with pytest.raises(RuntimeError, match=message):
            executor.execute()
        info = dict(executor.info())
        assert info["state"] == "failed"
        assert info["qualification_fault_injected"] is True
        assert info["integrity_failures"] >= 1
        assert info["target_precision"] == "fp32"
        assert info["prepared_left_operands"] == 1
        with pytest.raises(RuntimeError, match="single-use"):
            executor.execute()
    finally:
        for descriptor in descriptors.values():
            os.close(descriptor)


@needs_fp32
@pytest.mark.parametrize("protected", (False, True))
def test_fp32_checksum_repairs_a_corrupted_sgemm_output(
    tmp_path: Path, protected: bool,
) -> None:
    """A wrong entry in one chunk's SGEMM output is flagged by the checksum,
    its column is recomputed in FP64 from the FP32 operands, and the run
    publishes the same result as a clean FP32 run up to FP32 rounding."""
    case, plan = _fault_case(tmp_path, protected)
    _, clean = _run(case, plan)
    executor, descriptors = _executor(
        case, plan,
        {"phase": "pass2_tn_fp32_vendor", "row": 5, "column": 7, "delta": 50.0},
    )
    try:
        repaired = executor.execute()
        info = dict(executor.info())
    finally:
        for descriptor in descriptors.values():
            os.close(descriptor)
    assert info["qualification_fault_injected"] is True
    assert info["integrity_failures"] == 0
    statistics = dict(dict(repaired.telemetry)["fp32_target"])
    assert statistics["recomputed_columns"] >= 1
    assert statistics["material_columns"] == 1
    assert statistics["maximum_recomputed_ratio"] > 1.0
    assert _square_relative(repaired.genetic_gram, clean.genetic_gram) <= 1e-6
    assert _per_row_relative(
        repaired.directional_ldscores, clean.directional_ldscores
    ) <= 2e-5


@needs_fp32
def test_fp32_needs_the_dense_backend_and_the_vendor_fault_needs_fp32(
    tmp_path: Path,
) -> None:
    case = _structured_fixture(
        tmp_path, n=200, m=24, q=2, k=1, basis_kind="continuous",
        annotation_kind="single", rank=2, probes=8, seed=8301,
    )
    _, genotype, basis, _, annotations, _ = case
    fp32 = _plan(
        genotype, basis, annotations, 8, variant_width=24, probe_width=None,
        rank=2, precision="fp32",
    )
    with pytest.raises((ValueError, RuntimeError), match="dense backend"):
        _run(case, fp32, backend="packed")
    fp64 = _plan(
        genotype, basis, annotations, 8, variant_width=24, probe_width=None,
        rank=2,
    )
    with pytest.raises((ValueError, RuntimeError), match="FP32"):
        executor, descriptors = _executor(
            case, fp64,
            {"phase": "pass2_tn_fp32_vendor", "row": 0, "column": 0,
             "delta": 1.0},
        )
        try:
            executor.execute()
        finally:
            for descriptor in descriptors.values():
                os.close(descriptor)


def _workflow_case(tmp_path: Path, *, n=800, m=160, probes=16, seed=8401):
    case = _structured_fixture(
        tmp_path, n=n, m=m, q=3, k=2, basis_kind="continuous",
        annotation_kind="disjoint", rank=6, probes=probes, seed=seed,
    )
    prefix, genotype, basis, fixed, annotations, _ = case
    annotations = np.ascontiguousarray((annotations > 0.0).astype(np.float64))
    rng = np.random.default_rng(seed + 1)
    exposure = basis[:, 1]
    beta = rng.normal(scale=np.sqrt(0.3 / m), size=m)
    gamma = rng.normal(scale=np.sqrt(0.1 / m), size=m)
    trait = genotype @ beta + exposure * (genotype @ gamma)
    trait = trait + rng.normal(scale=np.sqrt(0.6), size=n)
    return prefix, genotype, basis, fixed, annotations, np.asfortranarray(
        trait[:, None]
    )


def _independent_exposure_case(tmp_path: Path, *, n, m, probes, seed):
    """Two exposures independent of ancestry, so the G x E kernels are not
    nearly collinear with the additive one (a well-conditioned fit)."""
    prefix, genotype, _, _, annotations, _ = _structured_fixture(
        tmp_path, n=n, m=m, q=3, k=2, basis_kind="continuous",
        annotation_kind="disjoint", rank=6, probes=probes, seed=seed,
    )
    rng = np.random.default_rng(seed + 2)
    exposures = rng.normal(size=(n, 2))
    exposures = (exposures - exposures.mean(axis=0)) / exposures.std(axis=0)
    basis = np.asfortranarray(np.column_stack([np.ones(n), exposures]))
    left, _, _ = np.linalg.svd(genotype, full_matrices=False)
    design = np.column_stack(
        [np.ones(n), exposures, exposures**2, left[:, :2] * np.sqrt(n)]
    )
    fixed = np.asfortranarray(np.linalg.qr(design)[0])
    annotations = np.ascontiguousarray((annotations > 0.0).astype(np.float64))
    beta = rng.normal(scale=np.sqrt(0.3 / m), size=m)
    gamma = rng.normal(scale=np.sqrt(0.1 / m), size=m)
    trait = genotype @ beta + exposures[:, 0] * (genotype @ gamma)
    trait = trait + rng.normal(scale=np.sqrt(0.6), size=n)
    return prefix, genotype, basis, fixed, annotations, np.asfortranarray(
        trait[:, None]
    )


def _workflow_fit(wf, data, *, probes, seed, threads=1, return_trait=False, **reference_options):
    from summit import gxeldcore

    # The native runtime fixes its BLAS thread count at first use in a process;
    # reuse it when an earlier test in the same session configured another one.
    configured = int(gxeldcore.configured_blas_threads())
    build = gxeldcore.build_info()
    if build.get("blas_runtime_environment_immutable"):
        configured = int(build["blas_runtime_threads"])
    threads = configured if configured > 0 else threads
    prefix, genotype, basis, fixed, annotations, phenotypes = data
    m = genotype.shape[1]
    axes = wf.read_plink_axes(prefix)
    block_ids, block_labels = wf.balanced_inference_block_ids(m, 8)
    residual, residual_names, _ = wf.symmetric_context_residual_basis(basis)
    names = tuple(f"annotation_{index}" for index in range(annotations.shape[1]))
    reference = wf.run_reference(
        axes=axes, basis=basis,
        basis_names=tuple(f"context_{index}" for index in range(basis.shape[1])),
        fixed=fixed, annotations=annotations, annotation_names=names,
        inference_block_ids=block_ids, inference_block_labels=block_labels,
        residual_names=residual_names, probes=probes, seed=seed,
        threads=threads, memory_bytes=1024**3, native_module=gxeldcore,
        include_directional_panel=False, mode="summary",
        variant_block_width=m // 4, **reference_options,
    )
    trait, _, _ = wf.run_trait_batch(
        axes=axes, reference_run=reference, basis=basis, fixed=fixed,
        annotations=annotations, annotation_names=names,
        inference_block_ids=block_ids, inference_block_labels=block_labels,
        phenotypes=phenotypes, trait_names=("trait",),
        residual_basis=residual, residual_names=residual_names,
    )
    (fit,) = wf.full_fits(reference.artifact, trait)
    if return_trait:
        return reference, fit, trait
    return reference, fit


@needs_fp32
def test_reference_build_record_round_trips_to_inspect_report_and_fit(
    tmp_path: Path, capsys,
) -> None:
    from summit.commands.kinds import _describe_gxe_reference
    from summit.ldscore.generalized_gxe_reference_v1 import (
        load_generalized_gxe_variant_reference_v1,
        write_generalized_gxe_variant_reference_v1,
    )
    from summit.ldscore.generalized_gxe_variant_cli import main

    wf = _workflow()
    data = _workflow_case(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference, fit = _workflow_fit(
            wf, data, probes=16, seed=91, target_precision="fp32",
            target_person_chunk=256, probe_column_diagnostic=True,
        )
    build = reference.artifact.reference_build
    assert build["target_precision"] == "fp32"
    assert build["target_person_chunk"] == 256
    assert build["probe_design"] == "dense"
    assert build["probe_count"] == 16
    assert build["root_seed"] == 91
    assert build["probe_column_diagnostic"] is True
    assert build["recorded"] is True
    path = write_generalized_gxe_variant_reference_v1(
        reference.artifact, tmp_path / "reference"
    )
    loaded = load_generalized_gxe_variant_reference_v1(path)
    assert loaded.reference_build == build
    np.testing.assert_array_equal(
        loaded.probe_directed_numerator,
        reference.artifact.probe_directed_numerator,
    )
    assert main(["inspect", str(path)]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["reference_build"] == build
    assert inspected["probe_noise_diagnostic_available"] is True
    moments = inspected["context_fourth_moments_standardized"]
    assert moments["warning_level"] == CONTEXT_FOURTH_MOMENT_WARNING
    assert moments["columns"][0]["fourth_moment"] is None
    described = _describe_gxe_reference(path)
    assert described["target_precision"] == "fp32"
    assert described["probes"] == 16
    # The fit carries the build record and the probe-noise diagnostic.
    assert fit.manifest["reference_build"] == build
    noise = fit.manifest["probe_noise"]
    assert noise["probe_count"] == 16
    assert noise["note_share"] == PROBE_NOISE_NOTE_SHARE
    assert len(noise["probe_standard_errors"]) == fit.raw_coefficients.size
    record = wf.fit_record(fit)
    assert record["reference_build"]["target_precision"] == "fp32"
    assert record["probe_standard_errors"] == noise["probe_standard_errors"]
    ratio = np.asarray(noise["ratio_to_jackknife_standard_errors"], float)
    np.testing.assert_allclose(
        ratio,
        fit.raw_probe_standard_errors / fit.raw_jackknife_standard_errors,
        rtol=1e-12,
    )
    if noise["flagged_coefficients"]:
        assert noise["note"] is not None
        assert max(
            noise["share_of_sampling_variance"][index]
            for index in noise["flagged_coefficients"]
        ) > PROBE_NOISE_NOTE_SHARE


def test_legacy_reference_reports_fp64_dense_without_a_record() -> None:
    """References written before the build record read as dense FP64."""
    import copy
    import dataclasses

    from test_generalized_gxe_reference_v1 import _artifact

    artifact = _artifact(omit_panel=True)
    # Built by the Python (FP64) reference builder, which records its build.
    assert artifact.reference_build["target_precision"] == "fp64"
    assert artifact.reference_build["recorded"] is True
    manifest = copy.deepcopy(dict(artifact.manifest))
    manifest.pop("reference_build")
    legacy = dataclasses.replace(artifact, manifest=manifest)
    build = legacy.reference_build
    assert build["target_precision"] == "fp64"
    assert build["probe_design"] == "dense"
    assert build["recorded"] is False
    assert build["probe_column_diagnostic"] is False
    assert build["probe_count"] == manifest["randomization"]["probe_count"]

def test_probe_covariance_is_added_to_the_standard_errors_by_name(tmp_path: Path) -> None:
    """With per-probe numerators the fit adds the probe covariance to its covariance and SEs by default; "off"
    leaves the SEs as before; a reference without them keeps the SEs and says so; "on" then refuses. The model file
    carries the term by name (schema 2) and reproduces the fit's covariance."""
    import dataclasses

    from summit.context.model import gxe_model
    from summit.core.model import read_model, write_model
    from summit.ldscore.generalized_gxe_fit_v1 import (
        PROBE_COVARIANCE_UNAVAILABLE_NOTE,
        fit_generalized_gxe_variant_model_v1 as fit_model,
    )

    wf = _workflow()
    data = _independent_exposure_case(tmp_path, n=800, m=200, probes=16, seed=8601)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference, fit, trait = _workflow_fit(
            wf, data, probes=16, seed=77, probe_column_diagnostic=True, target_precision="fp64",
            return_trait=True,
        )
        # The normalization term (on by default) would also enter the totals; this test isolates the probe term.
        fit = fit_model(reference.artifact, trait, normalization_term="off")
        off = fit_model(reference.artifact, trait, probe_covariance="off", normalization_term="off")
        plain_reference = dataclasses.replace(reference.artifact, probe_directed_numerator=None)
        plain = fit_model(plain_reference, trait, normalization_term="off")
        with pytest.raises(ValueError, match="per-probe-column numerators"):
            fit_model(plain_reference, trait, probe_covariance="on")
    record = fit.manifest["uncertainty"]["probe"]
    assert record["status"] == "applied" and record["requested"] == "auto" and record["probe_count"] == 16
    assert record["method"] == "delete_one_probe_column_jackknife_v1"
    assert "probe" in fit.manifest["uncertainty"]["added_terms"]
    assert "+ raw_probe_covariance" in fit.manifest["uncertainty"]["covariance"]
    assert fit.manifest["probe_noise"]["added_to_standard_errors"] is True
    record = json.loads(json.dumps(wf.fit_record(fit)))
    assert list(record["added_covariances"]) == fit.manifest["uncertainty"]["added_terms"]
    assert record["uncertainty"]["probe"]["status"] == "applied"
    probe = np.asarray(fit.raw_probe_covariance)
    np.testing.assert_array_equal(np.asarray(record["added_covariances"]["probe"]), probe)
    np.testing.assert_allclose(np.sqrt(np.diag(probe)), fit.raw_probe_standard_errors, rtol=1e-12)
    np.testing.assert_array_equal(fit.raw_coefficients, off.raw_coefficients)
    np.testing.assert_allclose(
        fit.raw_covariance,
        fit.raw_jackknife_covariance + fit.raw_crossblock_covariance + fit.raw_person_level_covariance + probe
        + fit.raw_normalization_covariance, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(fit.raw_covariance - off.raw_covariance, probe, rtol=1e-10, atol=1e-15)
    # blank (NaN) where the total variance is negative (person-level term on this tiny fixture); adding the probe
    # term can only fill a blank in
    given = np.isfinite(off.raw_standard_errors)
    assert np.all(np.isfinite(fit.raw_standard_errors)[given])
    np.testing.assert_allclose(fit.raw_standard_errors[given] ** 2,
                               off.raw_standard_errors[given] ** 2 + np.diag(probe)[given], rtol=1e-10)
    # off: the SEs of fits made before the term, the diagnostic still reported
    assert off.manifest["uncertainty"]["probe"]["status"] == "not_requested"
    assert "probe" not in off.manifest["uncertainty"]["added_terms"]
    assert not np.any(off.raw_probe_covariance) and off.manifest["probe_noise"]["added_to_standard_errors"] is False
    np.testing.assert_array_equal(off.raw_probe_standard_errors, fit.raw_probe_standard_errors)
    # a reference without the numerators: SEs unchanged, one note
    assert plain.manifest["uncertainty"]["probe"]["status"] == "not_available"
    assert plain.manifest["uncertainty"]["probe"]["note"] == PROBE_COVARIANCE_UNAVAILABLE_NOTE
    np.testing.assert_array_equal(plain.raw_standard_errors, off.raw_standard_errors)
    # the model file names each added term and reproduces the fit's covariance
    model = gxe_model(fit, reference=reference.artifact, trait=trait)
    assert "probe" in model.added
    back = read_model(write_model(tmp_path / "fit", model))
    assert back.header["schema"] == 2 and list(back.added) == list(model.added)
    k = fit.raw_coefficients.size
    np.testing.assert_allclose(back.covariance()[:k, :k], fit.raw_covariance, rtol=1e-10, atol=1e-15)
    plain_model = gxe_model(plain, reference=plain_reference, trait=trait)
    assert "probe" not in plain_model.added
    assert any("leave out the probe variance" in note for note in plain_model.notes)


@needs_fp32
def test_probe_noise_diagnostic_matches_monte_carlo_over_probe_seeds(
    tmp_path: Path,
) -> None:
    """The across-seed variance of the fitted coefficients (data fixed, probe
    seed varied) agrees with the mean of the per-build probe-variance
    estimates within Monte Carlo error: the first-order (infinitesimal
    jackknife) estimate closely, the reported delete-one-probe jackknife from
    above, as a jackknife variance does when the probe error is large (here
    the probe variance exceeds the sampling variance)."""
    wf = _workflow()
    data = _independent_exposure_case(tmp_path, n=1000, m=300, probes=16, seed=8501)
    seeds = 40
    coefficients, reported, linear = [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for index in range(seeds):
            _, fit = _workflow_fit(
                wf, data, probes=16, seed=5000 + 17 * index,
                probe_column_diagnostic=True,
            )
            noise = fit.manifest["probe_noise"]
            coefficients.append(np.asarray(fit.raw_coefficients))
            reported.append(fit.raw_probe_standard_errors**2)
            linear.append(
                np.asarray(noise["infinitesimal_jackknife_standard_errors"])**2
            )
    # The workflow builds with the default (FP32) target product.
    assert fit.manifest["reference_build"]["target_precision"] == "fp32"
    assert noise["method"] == "delete_one_probe_column_jackknife_v1"
    genetic = np.asarray(noise["gxe_coefficients"])
    observed = np.asarray(coefficients).var(axis=0, ddof=1)[genetic]
    reported = np.asarray(reported).mean(axis=0)[genetic]
    linear = np.asarray(linear).mean(axis=0)[genetic]
    # One variance ratio has relative SE sqrt(2 / 39) = 0.23.
    assert 0.75 <= observed.sum() / linear.sum() <= 1.3, observed / linear
    assert np.all((observed / linear > 0.4) & (observed / linear < 2.5))
    assert 0.6 <= observed.sum() / reported.sum() <= 1.3, observed / reported
    assert np.all(reported >= 0.9 * linear)


def test_context_fourth_moment_warning() -> None:
    rng = np.random.default_rng(8601)
    n = 20000
    normal = rng.normal(size=n)
    heavy = rng.standard_t(df=5, size=n) ** 2
    basis = np.column_stack([np.ones(n), normal, heavy])
    with pytest.warns(HeavyTailedContextWarning, match="heavy"):
        record = context_fourth_moment_diagnostics(
            basis, ("intercept", "normal", "heavy")
        )
    columns = record["columns"]
    assert columns[0]["fourth_moment"] is None
    assert abs(columns[1]["fourth_moment"] - 3.0) < 0.3
    assert columns[1]["above_warning"] is False
    assert columns[2]["fourth_moment"] > CONTEXT_FOURTH_MOMENT_WARNING
    assert record["heavy_tailed_columns"] == ["heavy"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        context_fourth_moment_diagnostics(basis[:, :2], ("intercept", "normal"))


def test_native_build_description_agrees_on_the_fp32_target() -> None:
    from summit import gxeldcore

    precisions = gxeldcore.build_info()["generalized_target_precisions"]
    assert "fp64" in precisions
    assert ("fp32" in precisions) == native_fp32_target_available()
    expected = "fp32" if "fp32" in precisions else "fp64"
    assert default_target_precision() == expected
    assert default_target_precision("ordered") == "fp64"


def test_cli_plan_selects_the_fp32_target(capsys, monkeypatch) -> None:
    import summit.ldscore.generalized_gxe_variant as variant_module
    from summit.ldscore.generalized_gxe_variant_cli import main

    # Planner logic of a native build with the FP32 target product.
    monkeypatch.setattr(variant_module, "native_fp32_target_available", lambda: True)

    arguments = [
        "plan", "--samples", "20000", "--variants", "1000", "--basis", "3",
        "--annotations", "2", "--nvecs", "16", "--memory-gib", "2",
        "--genotype-format", "bed", "--num-threads", "2",
        "--omit-per-variant-panel", "--target-layout", "symmetric",
    ]
    assert main(arguments + ["--target-precision", "fp32"]) == 0
    tiling = json.loads(capsys.readouterr().out)["work_plan"]["tiling"]
    assert tiling["target_precision"] == "fp32"
    assert tiling["target_person_chunk"] == DEFAULT_FP32_TARGET_PERSON_CHUNK
    assert main(arguments + [
        "--target-precision", "fp32", "--target-person-chunk", "4096",
        "--probe-column-diagnostic",
    ]) == 0
    tiling = json.loads(capsys.readouterr().out)["work_plan"]["tiling"]
    assert tiling["target_person_chunk"] == 4096
    assert tiling["probe_column_diagnostic"] is True
    # FP32 is the default of the symmetric layout; FP64 stays an option and
    # is the only precision of the ordered layout.
    assert main(arguments) == 0
    tiling = json.loads(capsys.readouterr().out)["work_plan"]["tiling"]
    assert tiling["target_precision"] == DEFAULT_TARGET_PRECISION == "fp32"
    assert tiling["target_person_chunk"] == DEFAULT_FP32_TARGET_PERSON_CHUNK
    assert main(arguments + ["--target-precision", "fp64"]) == 0
    tiling = json.loads(capsys.readouterr().out)["work_plan"]["tiling"]
    assert tiling["target_precision"] == "fp64"
    assert tiling["target_person_chunk"] is None
    ordered = [value if value != "symmetric" else "ordered" for value in arguments]
    assert main(ordered) == 0
    tiling = json.loads(capsys.readouterr().out)["work_plan"]["tiling"]
    assert tiling["target_precision"] == "fp64"
