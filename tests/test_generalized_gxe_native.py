from __future__ import annotations

import gc
import io
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest
from bed_reader import open_bed, to_bed

from generalized_gxe_variant_ldscore_oracle import (
    exact_component_kernel_diagonal,
    exact_same_person_matrix,
    orthonormalize,
)
from summit.context.masses import annotation_masses as exact_annotation_masses
from summit.ldscore.generalized_gxe_native import (
    GeneralizedGxENativeBEDExecutor,
    generalized_gxe_performance_ledger_from_native,
)
from summit.ldscore.generalized_gxe_pass1 import (
    ArraySequentialGenotypeOperator,
    GeneralizedGxEPass1Executor,
    NumpyNNOperator,
)
from summit.ldscore.generalized_gxe_pass2 import (
    GeneralizedGxEPass2Executor,
    NumpyTNOperator,
)
from summit.ldscore.generalized_gxe_reference_v1 import (
    build_generalized_gxe_variant_reference_from_native_v1,
    serialize_generalized_gxe_inference_axes,
)
from summit.ldscore.generalized_gxe_variant import (
    GeneralizedGxEPlanInputs,
    GlobalVariantProbeSpec,
    plan_generalized_gxe_variant_work,
)


def _fixture(
    tmp_path: Path,
    *,
    q_count: int,
    annotation_count: int,
    seed: int,
) -> tuple[Path, np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    n, m = 13, 12
    probabilities = rng.uniform(0.15, 0.45, size=m)
    raw = rng.binomial(2, probabilities, size=(n, m)).astype(np.float64)
    raw[0] = 0.0
    raw[1] = 1.0
    raw[2] = 2.0
    raw[4, 3] = np.nan
    raw[9, 8] = np.nan
    prefix = tmp_path / f"native_q{q_count}_k{annotation_count}"
    to_bed(str(prefix) + ".bed", raw)

    means = np.nanmean(raw, axis=0)
    genotype = np.where(np.isnan(raw), means, raw) - means
    sums_of_squares = np.sum(genotype * genotype, axis=0, dtype=np.float64)
    genotype *= np.sqrt((n - 1) / sums_of_squares)
    genotype = np.asfortranarray(genotype)

    environment = rng.normal(size=n)
    basis_columns = [np.ones(n), environment]
    for index in range(2, q_count):
        basis_columns.append(
            (0.15 + 0.1 * index) * environment**index + rng.normal(size=n)
        )
    basis = np.asfortranarray(np.column_stack(basis_columns[:q_count]))
    fixed = orthonormalize(
        np.column_stack([np.ones(n), rng.normal(size=n)])
    )
    annotations = rng.uniform(0.1, 1.4, size=(m, annotation_count))
    # Unequal contiguous segments ensure genotype blocks cross jackknife
    # boundaries for the width-four and width-five plans below.
    block_ids = np.repeat(
        np.arange(3, dtype=np.int64), np.asarray([3, 4, 5])
    )
    probe_spec = GlobalVariantProbeSpec(
        root_seed=seed, probe_offset=7, probe_count=13
    )
    return (
        prefix,
        genotype,
        basis,
        fixed,
        annotations,
        block_ids,
        probe_spec,
    )


def _plan(
    genotype: np.ndarray,
    basis: np.ndarray,
    annotations: np.ndarray,
    *,
    variant_width: int,
    probe_width: int,
    threads: int,
    rhs_policy: str = "tiled",
    source_probe_width: int | None = None,
    layout: str = "symmetric",
):
    return plan_generalized_gxe_variant_work(
        GeneralizedGxEPlanInputs(
            num_samples=genotype.shape[0],
            num_variants=genotype.shape[1],
            num_basis=basis.shape[1],
            num_annotations=annotations.shape[1],
            num_probes=13,
            memory_limit_bytes=512 * 1024**2,
            genotype_format="bed",
            threads=threads,
            preferred_variant_block_width=variant_width,
            preferred_target_probe_tile_width=min(13, probe_width),
            preferred_source_probe_tile_width=source_probe_width,
            rhs_policy=rhs_policy,
            target_layout=layout,
            # These tests hold the native product to the Python FP64
            # reference; the FP32 default is tested in test_generalized_gxe_fp32.
            target_precision="fp64",
            # The Python reference has no same-person control variate; the
            # correction is tested in test_generalized_gxe_control_variate.
            same_person_control_variate=False,
        )
    )


def _ordered_plan_like(plan):
    """Python reference executors use the ordered Q^2 target layout."""
    if plan.tiling.get("target_layout", "ordered") == "ordered":
        return plan
    dimensions = plan.dimensions
    return plan_generalized_gxe_variant_work(
        GeneralizedGxEPlanInputs(
            num_samples=dimensions["N"],
            num_variants=dimensions["M"],
            num_basis=dimensions["Q"],
            num_annotations=dimensions["K"],
            num_probes=dimensions["B"],
            memory_limit_bytes=plan.memory_limit_bytes,
            genotype_format="bed",
            preferred_variant_block_width=int(
                plan.tiling["variant_block_width"]
            ),
            preferred_target_probe_tile_width=int(
                plan.tiling["probe_tile_width"]
            ),
            preferred_source_probe_tile_width=int(
                plan.tiling["source_probe_tile_width"]
            ),
            rhs_policy=(
                "precompute" if plan.tiling["rhs_precomputed"] else "tiled"
            ),
        )
    )


def _reference(
    *,
    genotype: np.ndarray,
    basis: np.ndarray,
    fixed: np.ndarray,
    annotations: np.ndarray,
    probe_spec: GlobalVariantProbeSpec,
    plan,
    probe_width: int,
):
    plan = _ordered_plan_like(plan)
    operator = ArraySequentialGenotypeOperator(genotype)
    names = tuple(f"annotation_{index}" for index in range(annotations.shape[1]))
    pass1 = GeneralizedGxEPass1Executor(
        genotype_operator=operator,
        basis=basis,
        fixed_effect_basis=fixed,
        annotations=annotations,
        annotation_names=names,
        annotation_masses=exact_annotation_masses(annotations),
        probe_spec=probe_spec,
        work_plan=plan,
        nn_operator=NumpyNNOperator(),
        annotation_tile_width=annotations.shape[1],
        probe_tile_width=min(5, probe_spec.probe_count),
        same_person_sample_tile_width=4,
        retain_base_sources=True,
        native_probe_module=False,
    ).execute()
    result = GeneralizedGxEPass2Executor(
        pass1_result=pass1,
        genotype_operator=operator,
        basis=basis,
        fixed_effect_basis=fixed,
        annotations=annotations,
        annotation_names=names,
        work_plan=plan,
        tn_operator=NumpyTNOperator(),
        probe_tile_width=probe_width,
    ).execute()
    return pass1, result


def _native(
    *,
    prefix: Path,
    basis: np.ndarray,
    fixed: np.ndarray,
    annotations: np.ndarray,
    probe_spec: GlobalVariantProbeSpec,
    plan,
    probe_width: int,
    backend: str,
    threads: int,
    source_probe_width: int | None = None,
    retain_base: bool = True,
    publish_component_diagonal: bool = True,
    retain_contextual: bool = True,
    qualification_fault_injection=None,
    show_progress: bool = False,
    progress_stream=None,
    masses: np.ndarray | None = None,
):
    from summit import gxeldcore

    configured = int(gxeldcore.configured_blas_threads())
    build = gxeldcore.build_info()
    if build.get("blas_runtime_environment_immutable"):
        configured = int(build["blas_runtime_threads"])
    execution_threads = configured if configured > 0 else threads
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
            annotation_masses=(
                exact_annotation_masses(annotations) if masses is None else masses
            ),
            probe_spec=probe_spec,
            work_plan=plan,
            probe_tile_width=probe_width,
            source_probe_tile_width=source_probe_width,
            same_person_sample_tile_width=4,
            threads=execution_threads,
            retain_base_sources=retain_base,
            publish_component_kernel_diagonal=(
                publish_component_diagonal
            ),
            retain_contextual_sources=retain_contextual,
            backend=backend,
            qualification_fault_injection=qualification_fault_injection,
        )
        return executor, executor.execute(
            show_progress=show_progress,
            progress_stream=progress_stream,
            poll_interval_seconds=0.001,
            status_interval_seconds=0.001,
        )
    finally:
        for descriptor in descriptors.values():
            os.close(descriptor)


@pytest.mark.parametrize(
    ("q_count", "annotation_count", "seed"),
    (
        (1, 1, 6101),
        (2, 1, 6201),
        (3, 1, 6301),
        (3, 2, 6302),
        (5, 1, 6501),
    ),
)
def test_native_dense_matches_every_stage05_layer(
    tmp_path: Path,
    q_count: int,
    annotation_count: int,
    seed: int,
) -> None:
    (
        prefix,
        genotype,
        basis,
        fixed,
        annotations,
        block_ids,
        probe_spec,
    ) = _fixture(
        tmp_path,
        q_count=q_count,
        annotation_count=annotation_count,
        seed=seed,
    )
    plan = _plan(
        genotype,
        basis,
        annotations,
        variant_width=4,
        probe_width=3,
        threads=1,
    )
    pass1, expected = _reference(
        genotype=genotype,
        basis=basis,
        fixed=fixed,
        annotations=annotations,
        probe_spec=probe_spec,
        plan=plan,
        probe_width=3,
    )
    executor, observed = _native(
        prefix=prefix,
        basis=basis,
        fixed=fixed,
        annotations=annotations,
        probe_spec=probe_spec,
        plan=plan,
        probe_width=3,
        backend="dense",
        threads=1,
    )
    comparisons = (
        (observed.base_sources, pass1.base_sources),
        (observed.contextual_sources, pass1.contextual_sources),
        (
            observed.component_kernel_diagonal,
            exact_component_kernel_diagonal(
                genotype, basis, fixed, annotations
            ),
        ),
        (
            observed.same_person,
            exact_same_person_matrix(genotype, basis, fixed, annotations),
        ),
        (observed.directional_ldscores, expected.directional_ldscores),
        (observed.directed_numerator, expected.directed_numerator),
        (observed.symmetric_numerator, expected.symmetric_numerator),
        (observed.genetic_gram, expected.genetic_gram),
    )
    for actual, target in comparisons:
        np.testing.assert_allclose(actual, target, rtol=3.0e-13, atol=3.0e-13)
    assert observed.pair_table == expected.pair_table
    assert observed.component_table == expected.component_table
    assert dict(observed.ledger)["observed_reference_genotype_passes"] == 2
    assert dict(observed.ledger)["observed_retained_variant_visits"] == 24
    assert dict(observed.ledger)["duplicate_variant_visits"] == 0
    assert dict(executor.info())["state"] == "finalized"


def test_native_singleton_annotation_fast_path_matches_reference(
    tmp_path: Path,
) -> None:
    (
        prefix,
        genotype,
        basis,
        fixed,
        _,
        _,
        probe_spec,
    ) = _fixture(tmp_path, q_count=3, annotation_count=2, seed=6351)
    annotations = np.zeros((genotype.shape[1], 2), dtype=np.float64)
    annotations[np.arange(genotype.shape[1]), np.arange(genotype.shape[1]) % 2] = (
        1.0
    )
    plan = _plan(
        genotype,
        basis,
        annotations,
        variant_width=4,
        probe_width=3,
        threads=1,
    )
    pass1, expected = _reference(
        genotype=genotype,
        basis=basis,
        fixed=fixed,
        annotations=annotations,
        probe_spec=probe_spec,
        plan=plan,
        probe_width=3,
    )
    executor, observed = _native(
        prefix=prefix,
        basis=basis,
        fixed=fixed,
        annotations=annotations,
        probe_spec=probe_spec,
        plan=plan,
        probe_width=3,
        backend="dense",
        threads=1,
    )
    for actual, target in (
        (observed.base_sources, pass1.base_sources),
        (
            observed.component_kernel_diagonal,
            exact_component_kernel_diagonal(
                genotype, basis, fixed, annotations
            ),
        ),
        (observed.directional_ldscores, expected.directional_ldscores),
        (observed.directed_numerator, expected.directed_numerator),
        (observed.genetic_gram, expected.genetic_gram),
    ):
        np.testing.assert_allclose(actual, target, rtol=3.0e-13, atol=3.0e-13)
    assert dict(executor.info())["singleton_annotation_rows"] is True
    telemetry = dict(observed.telemetry)
    assert telemetry["component_annotation_reduction"] == (
        "single_nonzero_annotation_grouped_vector_pair_reduction_v2"
    )


@pytest.mark.parametrize("threads", (1,))
def test_packed_mailman_matches_dense_across_threads_and_tiles(
    tmp_path: Path, threads: int
) -> None:
    (
        prefix,
        genotype,
        basis,
        fixed,
        annotations,
        block_ids,
        probe_spec,
    ) = _fixture(tmp_path, q_count=3, annotation_count=2, seed=6400 + threads)
    dense_plan = _plan(
        genotype,
        basis,
        annotations,
        variant_width=5,
        probe_width=4,
        threads=threads,
        source_probe_width=13,
    )
    packed_plan = _plan(
        genotype,
        basis,
        annotations,
        variant_width=5,
        probe_width=4,
        threads=threads,
        source_probe_width=5,
    )
    _, dense = _native(
        prefix=prefix,
        basis=basis,
        fixed=fixed,
        annotations=annotations,
        probe_spec=probe_spec,
        plan=dense_plan,
        probe_width=4,
        backend="dense",
        threads=threads,
        source_probe_width=13,
    )
    _, packed = _native(
        prefix=prefix,
        basis=basis,
        fixed=fixed,
        annotations=annotations,
        probe_spec=probe_spec,
        plan=packed_plan,
        probe_width=4,
        backend="packed",
        threads=threads,
        source_probe_width=5,
    )
    for name in (
        "base_sources",
        "contextual_sources",
        "component_kernel_diagonal",
        "same_person",
        "directional_ldscores",
        "directed_numerator",
        "genetic_gram",
    ):
        np.testing.assert_allclose(
            getattr(packed, name),
            getattr(dense, name),
            rtol=3.0e-13,
            atol=3.0e-13,
        )
    assert dict(packed.telemetry)["packed_backend_used"] is True
    assert dict(packed.telemetry)["source_nn_calls"] != dict(dense.telemetry)[
        "source_nn_calls"
    ]
    assert dict(packed.ledger)["observed_retained_variant_visits"] == 24
    assert dict(packed.genotype_scale) == dict(dense.genotype_scale)


@pytest.mark.parametrize("backend", ("dense", "packed"))
def test_precomputed_rhs_matches_tiled_without_extra_genotype_visits(
    tmp_path: Path,
    backend: str,
) -> None:
    (
        prefix,
        genotype,
        basis,
        fixed,
        annotations,
        block_ids,
        probe_spec,
    ) = _fixture(tmp_path, q_count=3, annotation_count=2, seed=6451)
    tiled_plan = _plan(
        genotype,
        basis,
        annotations,
        variant_width=5,
        probe_width=4,
        threads=1,
    )
    precomputed_plan = _plan(
        genotype,
        basis,
        annotations,
        variant_width=5,
        probe_width=4,
        threads=1,
        rhs_policy="precompute",
    )
    assert tiled_plan.tiling["rhs_precomputed"] is False
    assert precomputed_plan.tiling["rhs_precomputed"] is True
    _, tiled = _native(
        prefix=prefix,
        basis=basis,
        fixed=fixed,
        annotations=annotations,
        probe_spec=probe_spec,
        plan=tiled_plan,
        probe_width=4,
        backend=backend,
        threads=1,
    )
    _, precomputed = _native(
        prefix=prefix,
        basis=basis,
        fixed=fixed,
        annotations=annotations,
        probe_spec=probe_spec,
        plan=precomputed_plan,
        probe_width=4,
        backend=backend,
        threads=1,
    )
    for name in (
        "base_sources",
        "contextual_sources",
        "component_kernel_diagonal",
        "same_person",
        "directional_ldscores",
        "directed_numerator",
        "symmetric_numerator",
        "genetic_gram",
    ):
        np.testing.assert_allclose(
            getattr(precomputed, name),
            getattr(tiled, name),
            rtol=3.0e-13,
            atol=3.0e-13,
        )
    telemetry = dict(precomputed.telemetry)
    assert telemetry["rhs_precomputed"] is True
    # Symmetric layout: one column per distinct context product phi_a*phi_c.
    assert telemetry["rhs_precomputed_columns"] == (
        annotations.shape[1]
        * probe_spec.probe_count
        * basis.shape[1] * (basis.shape[1] + 1) // 2
    )
    assert telemetry["rhs_precomputed_bytes"] == (
        genotype.shape[0] * telemetry["rhs_precomputed_columns"] * 8
    )
    assert dict(precomputed.ledger)["observed_retained_variant_visits"] == (
        2 * genotype.shape[1]
    )


def test_packed_native_one_and_multiple_threads_match_in_fresh_processes(
    tmp_path: Path,
) -> None:
    if (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)) < 2:
        pytest.skip("native multi-thread comparison requires two available CPUs")
    script = textwrap.dedent(
        """
        import sys
        from pathlib import Path
        import numpy as np

        repository = Path.cwd()
        local_extensions = list(
            (repository / "build").glob("*/gxeldcore*.so")
        )
        if local_extensions:
            sys.meta_path[:] = [
                finder for finder in sys.meta_path
                if finder.__class__.__module__ != "_gwldcore_editable"
            ]
            sys.path.insert(0, str(repository / "src"))
            import summit
            summit.__path__.append(str(local_extensions[0].parent))
        from test_generalized_gxe_native import _fixture, _native, _plan

        threads = int(sys.argv[1])
        case = Path(sys.argv[2])
        output = sys.argv[3]
        (
            prefix, genotype, basis, fixed, annotations, block_ids, probe_spec,
        ) = _fixture(case, q_count=3, annotation_count=2, seed=6711)
        plan = _plan(
            genotype, basis, annotations,
            variant_width=5, probe_width=4, threads=threads,
        )
        _, result = _native(
            prefix=prefix, basis=basis, fixed=fixed,
            annotations=annotations,
            probe_spec=probe_spec, plan=plan, probe_width=4,
            backend="packed", threads=threads,
        )
        np.savez(
            output,
            source=result.contextual_sources,
            directional=result.directional_ldscores,
            directed=result.directed_numerator,
        )
        """
    )
    outputs = []
    for threads in (1, 2):
        case = tmp_path / f"threads-{threads}"
        case.mkdir()
        output = tmp_path / f"native-threads-{threads}.npz"
        environment = dict(os.environ)
        environment["BLIS_NUM_THREADS"] = str(threads)
        environment["OMP_NUM_THREADS"] = str(threads)
        environment["OMP_THREAD_LIMIT"] = str(threads)
        environment["PYTHONPATH"] = os.pathsep.join(
            [
                str(Path(__file__).resolve().parent),
                environment.get("PYTHONPATH", ""),
            ]
        )
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                str(threads),
                str(case),
                str(output),
            ],
            cwd=Path(__file__).resolve().parents[1],
            env=environment,
            text=True,
            capture_output=True,
            timeout=120,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        outputs.append(np.load(output))
    for name in ("source", "directional", "directed"):
        np.testing.assert_allclose(
            outputs[0][name], outputs[1][name], rtol=3.0e-13, atol=3.0e-13
        )


def test_context_is_single_use_and_omits_unrequested_private_sources(
    tmp_path: Path,
) -> None:
    (
        prefix,
        genotype,
        basis,
        fixed,
        annotations,
        block_ids,
        probe_spec,
    ) = _fixture(tmp_path, q_count=2, annotation_count=1, seed=6501)
    plan = _plan(
        genotype,
        basis,
        annotations,
        variant_width=5,
        probe_width=4,
        threads=1,
    )
    executor, result = _native(
        prefix=prefix,
        basis=basis,
        fixed=fixed,
        annotations=annotations,
        probe_spec=probe_spec,
        plan=plan,
        probe_width=4,
        backend="dense",
        threads=1,
        retain_base=False,
        publish_component_diagonal=False,
        retain_contextual=False,
    )
    assert result.base_sources is None
    assert result.contextual_sources is None
    assert result.component_kernel_diagonal is None
    with pytest.raises(RuntimeError, match="single-use"):
        executor.execute()


def test_progress_snapshots_and_noninteractive_status_are_complete(
    tmp_path: Path,
) -> None:
    (
        prefix,
        genotype,
        basis,
        fixed,
        annotations,
        block_ids,
        probe_spec,
    ) = _fixture(tmp_path, q_count=3, annotation_count=2, seed=6551)
    plan = _plan(
        genotype,
        basis,
        annotations,
        variant_width=4,
        probe_width=3,
        threads=1,
    )
    stream = io.StringIO()
    executor, _ = _native(
        prefix=prefix,
        basis=basis,
        fixed=fixed,
        annotations=annotations,
        probe_spec=probe_spec,
        plan=plan,
        probe_width=3,
        backend="dense",
        threads=1,
        show_progress=True,
        progress_stream=stream,
    )
    progress = dict(executor.progress())
    assert progress["schema"] == "summit.generalized_gxe.native_progress.v1"
    assert progress["phase"] == "complete"
    assert progress["subphase"] == "idle"
    assert progress["active"] is False
    assert progress["cancel_requested"] is False
    assert progress["completed_blocks"] == 3
    assert progress["total_blocks"] == 3
    assert progress["variant_start"] == genotype.shape[1]
    assert progress["variant_stop"] == genotype.shape[1]
    assert progress["elapsed_seconds"] >= 0.0
    assert progress["peak_rss_bytes"] > 0
    status = stream.getvalue()
    assert "[generalized-gxe] started blocks=3" in status
    assert "phase=complete subphase=idle blocks=3/3" in status
    assert "peak_rss=" in status


def test_zero_copy_published_buffers_outlive_native_context(
    tmp_path: Path,
) -> None:
    (
        prefix,
        genotype,
        basis,
        fixed,
        annotations,
        block_ids,
        probe_spec,
    ) = _fixture(tmp_path, q_count=3, annotation_count=2, seed=6552)
    plan = _plan(
        genotype,
        basis,
        annotations,
        variant_width=4,
        probe_width=3,
        threads=1,
    )
    executor, result = _native(
        prefix=prefix,
        basis=basis,
        fixed=fixed,
        annotations=annotations,
        probe_spec=probe_spec,
        plan=plan,
        probe_width=3,
        backend="dense",
        threads=1,
        retain_base=False,
        publish_component_diagonal=True,
        retain_contextual=False,
    )
    directional = result.directional_ldscores.copy()
    component_diagonal = result.component_kernel_diagonal.copy()
    del executor
    gc.collect()
    np.testing.assert_array_equal(result.directional_ldscores, directional)
    np.testing.assert_array_equal(
        result.component_kernel_diagonal, component_diagonal
    )


def test_descriptor_mutation_before_run_fails_without_publication(
    tmp_path: Path,
) -> None:
    from summit import gxeldcore

    (
        prefix,
        genotype,
        basis,
        fixed,
        annotations,
        block_ids,
        probe_spec,
    ) = _fixture(tmp_path, q_count=1, annotation_count=1, seed=6601)
    plan = _plan(
        genotype,
        basis,
        annotations,
        variant_width=4,
        probe_width=3,
        threads=1,
    )
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    descriptors = {
        suffix: os.open(str(prefix) + suffix, flags)
        for suffix in (".bed", ".bim", ".fam")
    }
    try:
        configured = int(gxeldcore.configured_blas_threads())
        build = gxeldcore.build_info()
        if build.get("blas_runtime_environment_immutable"):
            configured = int(build["blas_runtime_threads"])
        executor = GeneralizedGxENativeBEDExecutor(
            stable_descriptors=descriptors,
            row_selection=None,
            ddof=1,
            basis=basis,
            fixed_effect_basis=fixed,
            annotations=annotations,
            annotation_names=("annotation_0",),
            annotation_masses=exact_annotation_masses(annotations),
            probe_spec=probe_spec,
            work_plan=plan,
            probe_tile_width=3,
            same_person_sample_tile_width=4,
            threads=configured if configured > 0 else 1,
        )
        with open(str(prefix) + ".bim", "ab") as handle:
            handle.write(b"mutated\n")
        with pytest.raises(RuntimeError, match="changed"):
            executor.execute()
        assert dict(executor.info())["state"] == "failed"
    finally:
        for descriptor in descriptors.values():
            os.close(descriptor)


@pytest.mark.parametrize("phase", ("pass1_nn", "pass2_tn"))
def test_algebraic_checksum_fault_fails_before_publication(
    tmp_path: Path,
    phase: str,
) -> None:
    from summit import gxeldcore

    (
        prefix,
        genotype,
        basis,
        fixed,
        annotations,
        block_ids,
        probe_spec,
    ) = _fixture(tmp_path, q_count=3, annotation_count=1, seed=6701)
    plan = _plan(
        genotype,
        basis,
        annotations,
        variant_width=4,
        probe_width=3,
        threads=1,
    )
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    descriptors = {
        suffix: os.open(str(prefix) + suffix, flags)
        for suffix in (".bed", ".bim", ".fam")
    }
    try:
        configured = int(gxeldcore.configured_blas_threads())
        build = gxeldcore.build_info()
        if build.get("blas_runtime_environment_immutable"):
            configured = int(build["blas_runtime_threads"])
        executor = GeneralizedGxENativeBEDExecutor(
            stable_descriptors=descriptors,
            row_selection=None,
            ddof=1,
            basis=basis,
            fixed_effect_basis=fixed,
            annotations=annotations,
            annotation_names=("annotation_0",),
            annotation_masses=exact_annotation_masses(annotations),
            probe_spec=probe_spec,
            work_plan=plan,
            probe_tile_width=3,
            same_person_sample_tile_width=4,
            threads=configured if configured > 0 else 1,
            qualification_fault_injection={
                "phase": phase,
                "row": 0,
                "column": 0,
                "delta": 1000.0,
            },
        )
        with pytest.raises(RuntimeError, match="checksum detected corrupted"):
            executor.execute()
        info = dict(executor.info())
        assert info["state"] == "failed"
        assert info["qualification_fault_injected"] is True
        assert info["integrity_failures"] == 1
        assert info["independent_integrity_audit_count"] == (
            0 if phase == "pass1_nn" else 1
        )
        assert info["protected_integrity_audit_count"] == 0
        with pytest.raises(RuntimeError, match="single-use"):
            executor.execute()
    finally:
        for descriptor in descriptors.values():
            os.close(descriptor)


def test_native_result_adapts_directly_to_compact_closed_artifact(
    tmp_path: Path,
) -> None:
    from summit import gxeldcore

    (
        prefix,
        genotype,
        basis,
        fixed,
        annotations,
        block_ids,
        probe_spec,
    ) = _fixture(tmp_path, q_count=1, annotation_count=1, seed=6801)
    plan = _plan(
        genotype,
        basis,
        annotations,
        variant_width=4,
        probe_width=3,
        threads=1,
    )
    _, result = _native(
        prefix=prefix,
        basis=basis,
        fixed=fixed,
        annotations=annotations,
        probe_spec=probe_spec,
        plan=plan,
        probe_width=3,
        backend="dense",
        threads=1,
    )
    scale = result.genotype_scale
    assert scale["centering_source"] == "provided_v1"
    assert scale["centering_formula"] == "provided_variant_affine_mean_v1"
    assert (
        scale["scaling_formula"]
        == "dosage_minus_mean_times_inverse_scale_v1"
    )
    assert scale["missing_imputation"] == "sealed_mean_v1"
    raw = open_bed(str(prefix) + ".bed").read(dtype=np.float64)
    means = np.nanmean(raw, axis=0)
    compact = open_bed(str(prefix) + ".bed", count_A1=False).read(
        dtype=np.float64
    )
    inverse = np.empty(compact.shape[1], dtype=np.float64)
    for variant in range(compact.shape[1]):
        observed = compact[:, variant][~np.isnan(compact[:, variant])]
        total = int(np.sum(observed, dtype=np.float64))
        total_squares = int(np.sum(observed * observed, dtype=np.float64))
        m2 = total_squares - total * total / observed.size
        inverse[variant] = np.sqrt((compact.shape[0] - 1) / m2)
    np.testing.assert_array_equal(result.affine_mean, means)
    np.testing.assert_array_equal(result.affine_inverse_scale, inverse)
    assert result.affine_mean.flags.writeable is False
    assert result.affine_inverse_scale.flags.writeable is False
    axes = serialize_generalized_gxe_inference_axes(
        num_variants=genotype.shape[1],
        num_samples=genotype.shape[0],
        basis_names=("intercept",),
        fixed_effect_rank=fixed.shape[1],
        annotation_names=("annotation_0",),
        annotation_masses=exact_annotation_masses(annotations),
        variant_block_ids=block_ids,
        block_labels=("block_0", "block_1", "block_2"),
        residual_component_names=("identity",),
    )
    telemetry = dict(result.telemetry)
    performance_ledger = generalized_gxe_performance_ledger_from_native(result)
    assert set(performance_ledger["phase_wall_seconds"]) == {
        "pass1", "barrier", "pass2", "finalize"
    }
    assert all(
        value > 0.0
        for value in performance_ledger["phase_wall_seconds"].values()
    )
    assert performance_ledger["bytes_read"] > 0
    assert performance_ledger["gemm_dimensions"]
    assert performance_ledger["peak_rss_bytes"] > 0
    assert performance_ledger["output_bytes"] > 0
    assert int(telemetry["integrity_audit_count"]) >= 2
    assert int(telemetry["integrity_audit_count"]) == (
        int(telemetry["protected_integrity_audit_count"])
        + int(telemetry["independent_integrity_audit_count"])
    )
    assert int(telemetry["independent_integrity_audit_count"]) >= 2
    assert int(telemetry["full_serial_output_witness_calls"]) == 0
    assert int(telemetry["tile_induced_descriptor_rereads"]) == 0
    assert int(telemetry["integrity_failure_count"]) == 0
    assert int(telemetry["checksum_recomputed_columns"]) == 0
    assert int(telemetry["roundoff_only_columns"]) == 0
    assert dict(telemetry["numa_evidence"])["gemm_output_count"] == (
        int(telemetry["source_nn_calls"])
        + int(telemetry["target_tn_calls"])
    )
    diagnostics = {
        "maximum_source_projection_leakage": float(
            telemetry["maximum_projection_leakage"]
        ),
        "maximum_presymmetry_absolute_error": float(
            telemetry["presymmetry_absolute_error"]
        ),
        "maximum_presymmetry_relative_error": float(
            telemetry["presymmetry_relative_error"]
        ),
        "same_person_probe_count": probe_spec.probe_count,
        "same_person_cross_tile_finalized": True,
        "minimum_annotation_mass": float(np.min(result.annotation_masses)),
        "all_values_finite": True,
        "normal_matrix_rank": len(result.component_table),
        "normal_matrix_condition": 1.0,
        "dense_oracle_fixture_version": "stage07_native_adapter_v1",
        "backend_fixed_probe_maximum_error": 3.0e-13,
    }
    artifact = build_generalized_gxe_variant_reference_from_native_v1(
        result,
        axes=axes,
        annotations=annotations,
        probe_spec=probe_spec,
        genotype_scale_plan=scale,
        performance_ledger=performance_ledger,
        provenance={"native_module": str(Path(gxeldcore.__file__))},
        diagnostics=diagnostics,
        include_directional_panel=False,
    )
    assert artifact.directional_ldscores is None
    assert artifact.deleted_genetic_gram is None
    assert artifact.manifest["pass_ledger"]["pass1_decoded_blocks"] == 3
    assert artifact.manifest["pass_ledger"]["pass2_decoded_blocks"] == 3
    assert artifact.manifest["pass_ledger"][
        "observed_reference_genotype_passes"
    ] == 2
    np.testing.assert_array_equal(artifact.genetic_gram, result.genetic_gram)
    np.testing.assert_array_equal(artifact.same_person, result.same_person)


@pytest.mark.parametrize("backend", ("dense", "packed"))
def test_mean_imputed_genotypes_are_scaled_over_all_rows(tmp_path, backend):
    # A missing call takes the observed mean, so it adds nothing to the centered sum of squares M2. Both decoders
    # (dense, and the packed Mailman decoder in genotype.cpp) scale by the SD of that completed column over all
    # N rows, sqrt(M2 / (N - 1)), as the NumPy oracle of _fixture does; not by the SD of the observed calls.
    prefix, genotype, basis, fixed, annotations, _, probe_spec = _fixture(
        tmp_path, q_count=2, annotation_count=1, seed=6202)
    plan = _plan(genotype, basis, annotations, variant_width=5, probe_width=4, threads=1, source_probe_width=5)
    _, result = _native(prefix=prefix, basis=basis, fixed=fixed, annotations=annotations, probe_spec=probe_spec,
                        plan=plan, probe_width=4, backend=backend, threads=1, source_probe_width=5)
    compact = open_bed(str(prefix) + ".bed", count_A1=False).read(dtype=np.float64)
    n = compact.shape[0]
    nobs = np.sum(~np.isnan(compact), axis=0)
    m2 = np.nansum((compact - np.nanmean(compact, axis=0)) ** 2, axis=0)
    missing = nobs < n
    assert missing.any()
    np.testing.assert_allclose(result.affine_inverse_scale, np.sqrt((n - 1) / m2), rtol=1e-14, atol=0.0)
    assert not np.allclose(result.affine_inverse_scale[missing], np.sqrt((nobs[missing] - 1) / m2[missing]),
                           rtol=1e-3, atol=0.0)
    assert dict(result.telemetry)["packed_backend_used"] is (backend == "packed")


def test_masses_summed_another_way_are_replaced_by_the_exact_ones(
    tmp_path: Path,
) -> None:
    """A caller's masses that differ from the exact sums by rounding (another summation order, or a long double that
    is plain double on arm64) are accepted and replaced by the exact sums; a real mismatch is refused."""
    (
        prefix,
        genotype,
        basis,
        fixed,
        annotations,
        _block_ids,
        probe_spec,
    ) = _fixture(tmp_path, q_count=2, annotation_count=2, seed=6553)
    annotations = annotations * 0.3 + 0.1  # fractional weights: sums depend on the order of the additions
    plan = _plan(
        genotype,
        basis,
        annotations,
        variant_width=4,
        probe_width=3,
        threads=1,
    )
    exact = exact_annotation_masses(annotations)
    nearby = exact * (1.0 + 4.0 * np.finfo(np.float64).eps)
    assert not np.array_equal(nearby, exact)
    common = dict(
        prefix=prefix,
        basis=basis,
        fixed=fixed,
        annotations=annotations,
        probe_spec=probe_spec,
        plan=plan,
        probe_width=3,
        backend="dense",
        threads=1,
    )
    _, result = _native(**common, masses=nearby)
    assert np.array_equal(np.asarray(result.annotation_masses), exact)
    with pytest.raises(ValueError, match="annotation masses do not match annotations"):
        _native(**common, masses=exact * (1.0 + 1e-6))
