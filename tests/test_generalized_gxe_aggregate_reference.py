"""Generalized GxE references that keep only block sums of the per-SNP panel.

The fit needs the per-SNP directional LD scores (M x P x C) only through their
annotation-weighted sums within the jackknife blocks (J x C x C). The native
reference run adds every finished row to its block as pass 2 forms it, so by
default it never holds the panel, and the planner budgets the block sums in
its place. These tests check the default and the opt-in, the memory plan,
that the block sums are the ordered sums of the panel bit for bit, that they
agree with the earlier reduction of a stored panel within the rounding of a
different summation order, and that fits from either agree. Synthetic data
only.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pytest

from summit.context.masses import annotation_masses as exact_annotation_masses
from summit.ldscore.generalized_gxe_native import GeneralizedGxENativeBEDExecutor
from summit.ldscore.generalized_gxe_reference_v1 import (
    generalized_gxe_block_moments_from_group_sums,
    reduce_generalized_gxe_reference_for_inference,
)
from summit.ldscore.generalized_gxe_variant import (
    GeneralizedGxEPlanInputs,
    plan_generalized_gxe_variant_work,
)
from summit.ldscore.generalized_gxe_variant_cli import main as reference_main
from test_generalized_gxe_native import _fixture


def _native_available() -> bool:
    try:
        from summit import gxeldcore
    except ImportError:
        return False
    return hasattr(
        gxeldcore.GeneralizedGxELDScoreDirectContext, "configure_variant_outputs"
    )


needs_native = pytest.mark.skipif(
    not _native_available(),
    reason="needs the native module with variant group sums",
)


def _ordered_block_sums(panel, annotations, block_ids, blocks):
    """The native order: each cell adds w_jk * L_j over variants j in order."""
    m, pairs, components = panel.shape
    result = np.zeros((blocks, components, components))
    for variant in range(m):
        for annotation in range(annotations.shape[1]):
            weight = annotations[variant, annotation]
            if weight != 0.0:
                rows = slice(annotation * pairs, (annotation + 1) * pairs)
                result[block_ids[variant], rows, :] += weight * panel[variant]
    return result


def _order_bound(panel, annotations, block_ids, blocks):
    """Largest difference between two summation orders of the block sums.

    Any order of n products and their sum has |fl(S) - S| <= gamma_(n+1)
    sum |w L| (u the unit roundoff), so two orders differ by at most twice
    that.
    """
    magnitude = _ordered_block_sums(np.abs(panel), annotations, block_ids, blocks)
    terms = np.bincount(block_ids, minlength=blocks).astype(float) + 1.0
    unit = np.finfo(np.float64).eps / 2.0
    gamma = terms * unit / (1.0 - terms * unit)
    return 2.0 * gamma[:, None, None] * magnitude


def _corrected_order_bound(panel, annotations, block_ids, blocks):
    """Block sums against the ordered sums of the rows under the control variate.

    The same-person control variate subtracts its share of the mean
    correction from the native block sums and from each row separately, so
    the corrected block sums equal the ordered sums of the corrected rows to
    rounding and no longer bit for bit. Each side adds one rounding of its
    correction, which is smaller than the rows it corrects; three times the
    bound of two summation orders covers both.
    """
    return 3.0 * _order_bound(panel, annotations, block_ids, blocks)


def _threads() -> int:
    from summit import gxeldcore

    configured = int(gxeldcore.configured_blas_threads())
    build = gxeldcore.build_info()
    if build.get("blas_runtime_environment_immutable"):
        configured = int(build["blas_runtime_threads"])
    return configured if configured > 0 else 1


def _plan(genotype, basis, annotations, *, variant_width, panel, blocks, threads):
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
            preferred_target_probe_tile_width=4,
            rhs_policy="tiled",
            target_layout="symmetric",
            target_precision="fp64",
            # The native order of the block sums is tested without the
            # same-person control variate, which corrects the block sums and
            # the rows separately (see _corrected_order_bound).
            same_person_control_variate=False,
            write_directional_panel=panel,
            num_inference_blocks=blocks,
        )
    )


def _run(
    case, *, variant_width=5, panel, groups=True, backend="dense",
    threads=None, publish=None,
):
    prefix, genotype, basis, fixed, annotations, block_ids, probe_spec = case
    threads = _threads() if threads is None else threads
    blocks = int(block_ids.max()) + 1 if groups else 0
    plan = _plan(
        genotype, basis, annotations, variant_width=variant_width,
        panel=panel, blocks=blocks, threads=threads,
    )
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    descriptors = {
        suffix: os.open(str(prefix) + suffix, flags)
        for suffix in (".bed", ".bim", ".fam")
    }
    try:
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
            annotation_masses=exact_annotation_masses(annotations),
            probe_spec=probe_spec,
            work_plan=plan,
            same_person_sample_tile_width=4,
            threads=threads,
            publish_component_kernel_diagonal=True,
            backend=backend,
            publish_directional_panel=publish,
            variant_group_ids=block_ids if groups else None,
            variant_group_count=blocks if groups else None,
        ).execute()
    finally:
        for descriptor in descriptors.values():
            os.close(descriptor)


def _case(tmp_path, *, q_count, annotation_kind, seed):
    case = list(_fixture(tmp_path, q_count=q_count, annotation_count=3, seed=seed))
    annotations = case[4]
    if annotation_kind == "singleton":
        # One class per SNP (the usual MAF/LD bins), with unequal weights.
        index = np.arange(annotations.shape[0]) % annotations.shape[1]
        single = np.zeros_like(annotations)
        single[np.arange(annotations.shape[0]), index] = annotations[
            np.arange(annotations.shape[0]), index
        ]
        annotations = single
    elif annotation_kind == "overlap":
        annotations = annotations * (
            np.random.default_rng(seed).uniform(size=annotations.shape) < 0.7
        )
        annotations[:, 0] = np.maximum(annotations[:, 0], 0.5)
    case[4] = np.ascontiguousarray(annotations)
    return tuple(case)


# ---------------------------------------------------------------- planning


def _primary_inputs(**options):
    return GeneralizedGxEPlanInputs(
        num_samples=300_000, num_variants=450_000, num_basis=10,
        num_annotations=4, num_probes=128,
        memory_limit_bytes=96 * 1024**3, genotype_format="bed", threads=8,
        target_layout="symmetric", target_precision="fp64", **options,
    )


def test_plan_drops_the_panel_term_and_budgets_block_sums() -> None:
    m, p, c, blocks = 450_000, 55, 220, 200
    panel = plan_generalized_gxe_variant_work(_primary_inputs())
    aggregate = plan_generalized_gxe_variant_work(
        _primary_inputs(write_directional_panel=False, num_inference_blocks=blocks)
    )
    assert panel.memory["directional_panel"] == 8 * m * p * c
    assert "block_directed_numerators" not in panel.memory
    assert "J" not in panel.dimensions
    assert panel.tiling["directional_panel"] is True
    assert aggregate.memory["directional_panel"] == 0
    assert aggregate.memory["block_directed_numerators"] == 8 * blocks * c * c
    assert aggregate.dimensions["J"] == blocks
    assert aggregate.tiling["directional_panel"] is False
    assert aggregate.output_size_bytes == 8 * blocks * c * c
    assert panel.output_size_bytes == 8 * m * 4 * p * p
    # The same tiles fit both budgets, so the peaks differ by the two terms
    # and their allocator headroom.
    assert {
        key: value for key, value in aggregate.tiling.items()
        if key != "directional_panel"
    } == {
        key: value for key, value in panel.tiling.items()
        if key != "directional_panel"
    }
    saved = 8 * m * p * c - 8 * blocks * c * c
    assert panel.peak_resident_bytes - aggregate.peak_resident_bytes >= saved
    # A budget smaller than the panel admits only the aggregate reference.
    small = dict(memory_limit_bytes=24 * 1024**3)
    with pytest.raises(MemoryError):
        plan_generalized_gxe_variant_work(
            dataclasses.replace(_primary_inputs(), **small)
        )
    plan_generalized_gxe_variant_work(dataclasses.replace(
        _primary_inputs(write_directional_panel=False, num_inference_blocks=blocks),
        **small,
    ))


def test_plan_refuses_a_composable_payload_without_the_panel() -> None:
    with pytest.raises(ValueError, match="composable"):
        _primary_inputs(write_directional_panel=False, write_composable_payload=True)
    with pytest.raises(ValueError, match="num_inference_blocks"):
        _primary_inputs(num_inference_blocks=-1)


def _cli_plan(capsys, *options):
    arguments = [
        "plan", "--samples", "300000", "--variants", "450000", "--basis", "10",
        "--annotations", "4", "--nvecs", "128", "--memory-gib", "64",
        "--genotype-format", "bed", "--num-threads", "8",
        "--target-precision", "fp64", *options,
    ]
    assert reference_main(arguments) == 0
    return json.loads(capsys.readouterr().out)


def test_cli_plan_omits_the_panel_unless_asked(capsys) -> None:
    c = 220
    default = _cli_plan(capsys)
    assert default["per_variant_panel"] == "omitted"
    assert default["work_plan"]["memory"]["directional_panel"] == 0
    assert default["work_plan"]["dimensions"]["J"] == 200
    bare = _cli_plan(capsys, "--no-variant-layer")
    assert bare["variant_layer"] == "omitted"
    assert bare["work_plan"]["output_size_bytes"] == 8 * 200 * c * c
    # The earlier opt-out is accepted and changes nothing.
    assert _cli_plan(capsys, "--omit-per-variant-panel") == default
    stored = _cli_plan(capsys, "--per-variant-panel")
    assert stored["per_variant_panel"] == "stored"
    assert stored["work_plan"]["memory"]["directional_panel"] == 8 * 450_000 * 55 * c
    layer = default["work_plan"]["output_size_bytes"] - bare["work_plan"]["output_size_bytes"]
    assert stored["work_plan"]["output_size_bytes"] == (
        8 * 450_000 * 4 * 55 * 55 + 8 * 200 * c * c + layer
    )
    assert stored["work_plan"]["peak_resident_bytes"] > 8 * 450_000 * 55 * c
    assert (
        default["work_plan"]["peak_resident_bytes"]
        < stored["work_plan"]["peak_resident_bytes"]
    )
    composable = _cli_plan(capsys, "--mode", "composable")
    assert composable["per_variant_panel"] == "stored"
    assert _cli_plan(capsys, "--njack", "50")["work_plan"]["dimensions"]["J"] == 50
    for options in (
        ("--per-variant-panel", "--omit-per-variant-panel"),
        ("--njack", "1"),
    ):
        with pytest.raises(SystemExit):
            _cli_plan(capsys, *options)
    capsys.readouterr()


# --------------------------------------------------------- native execution


@needs_native
@pytest.mark.parametrize("backend", ("dense", "packed"))
@pytest.mark.parametrize(
    ("q_count", "annotation_kind", "seed"),
    ((3, "overlap", 7101), (2, "singleton", 7102), (3, "continuous", 7103)),
)
def test_native_block_sums_are_the_ordered_sums_of_the_panel(
    tmp_path: Path, backend, q_count, annotation_kind, seed,
) -> None:
    case = _case(tmp_path, q_count=q_count, annotation_kind=annotation_kind, seed=seed)
    annotations, block_ids = case[4], case[5]
    blocks = int(block_ids.max()) + 1
    stored = _run(case, panel=True, backend=backend)
    summed = _run(case, panel=False, backend=backend)
    assert summed.directional_ldscores is None
    assert summed.telemetry["directional_panel_published"] is False
    assert summed.telemetry["resident_bytes"]["directional_panel"] == 0
    assert stored.telemetry["resident_bytes"]["directional_panel"] == (
        stored.directional_ldscores.nbytes
    )
    np.testing.assert_array_equal(summed.variant_group_ids, block_ids)
    # Keeping the panel changes nothing else.
    for name in (
        "group_directed_numerator", "directed_numerator", "symmetric_numerator",
        "genetic_gram", "same_person", "component_kernel_diagonal",
        "affine_mean", "affine_inverse_scale",
    ):
        np.testing.assert_array_equal(getattr(summed, name), getattr(stored, name))
    panel = stored.directional_ldscores
    ordered = _ordered_block_sums(panel, annotations, block_ids, blocks)
    np.testing.assert_array_equal(summed.group_directed_numerator, ordered)
    earlier, masses, _ = reduce_generalized_gxe_reference_for_inference(
        directional_ldscores=panel, annotations=annotations,
        variant_block_ids=block_ids, block_labels=("b0", "b1", "b2"),
    )
    difference = np.abs(summed.group_directed_numerator - earlier)
    assert np.all(difference <= _order_bound(panel, annotations, block_ids, blocks))
    block_directed, block_masses, error = (
        generalized_gxe_block_moments_from_group_sums(
            group_directed_numerator=summed.group_directed_numerator,
            group_ids=summed.variant_group_ids, annotations=annotations,
            variant_block_ids=block_ids, block_labels=("b0", "b1", "b2"),
            expected_directed_numerator=summed.directed_numerator,
        )
    )
    np.testing.assert_array_equal(block_masses, masses)
    np.testing.assert_array_equal(block_directed, ordered)
    scale = np.max(np.abs(summed.directed_numerator))
    assert error <= 1e-12 * scale


@needs_native
def test_native_block_sums_do_not_depend_on_the_tile_width(tmp_path: Path) -> None:
    case = _case(tmp_path, q_count=3, annotation_kind="overlap", seed=7201)
    annotations, block_ids = case[4], case[5]
    results = {
        width: _run(case, panel=True, variant_width=width)
        for width in (1, 4, 5, 12)
    }
    reference = results[12].group_directed_numerator
    scale = np.max(np.abs(reference))
    for width, result in results.items():
        # Given its rows, the sums of every tiling are the same ordered sums.
        np.testing.assert_array_equal(
            result.group_directed_numerator,
            _ordered_block_sums(result.directional_ldscores, annotations, block_ids, 3),
        )
        # Across tilings only the rows' own rounding remains.
        np.testing.assert_allclose(
            result.group_directed_numerator, reference, rtol=0, atol=3e-13 * scale
        )


@needs_native
def test_native_block_sums_match_across_thread_counts_in_fresh_processes(
    tmp_path: Path,
) -> None:
    if (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)) < 2:
        pytest.skip("native multi-thread comparison requires two available CPUs")
    script = textwrap.dedent(
        """
        import sys
        from pathlib import Path
        import numpy as np
        from test_generalized_gxe_aggregate_reference import _case, _run

        threads = int(sys.argv[1])
        case = _case(Path(sys.argv[2]), q_count=3, annotation_kind="overlap", seed=7301)
        summed = _run(case, panel=False, threads=threads, variant_width=4)
        stored = _run(case, panel=True, threads=threads, variant_width=4)
        np.savez(
            sys.argv[3], summed=summed.group_directed_numerator,
            stored=stored.group_directed_numerator, panel=stored.directional_ldscores,
            annotations=case[4], block_ids=case[5],
        )
        """
    )
    outputs = []
    for threads in (1, 2):
        case = tmp_path / f"threads-{threads}"
        case.mkdir()
        output = tmp_path / f"groups-{threads}.npz"
        environment = dict(os.environ)
        for name in ("BLIS_NUM_THREADS", "OMP_NUM_THREADS", "OMP_THREAD_LIMIT"):
            environment[name] = str(threads)
        environment["PYTHONPATH"] = os.pathsep.join(
            [str(Path(__file__).resolve().parent), environment.get("PYTHONPATH", "")]
        )
        completed = subprocess.run(
            [sys.executable, "-c", script, str(threads), str(case), str(output)],
            cwd=Path(__file__).resolve().parents[1], env=environment,
            text=True, capture_output=True, timeout=120, check=False,
        )
        assert completed.returncode == 0, completed.stderr
        outputs.append(dict(np.load(output)))
    for result in outputs:
        np.testing.assert_array_equal(result["summed"], result["stored"])
        np.testing.assert_array_equal(
            result["summed"],
            _ordered_block_sums(
                result["panel"], result["annotations"], result["block_ids"], 3
            ),
        )
    scale = np.max(np.abs(outputs[0]["summed"]))
    np.testing.assert_allclose(
        outputs[0]["summed"], outputs[1]["summed"], rtol=0, atol=3e-13 * scale
    )


@needs_native
def test_executor_refuses_inconsistent_panel_and_group_requests(tmp_path: Path) -> None:
    case = _case(tmp_path, q_count=2, annotation_kind="continuous", seed=7401)
    with pytest.raises(MemoryError, match="per-SNP directional panel"):
        _run(case, panel=False, publish=True)
    # Groups that the plan does not budget are refused before any pass.
    prefix, genotype, basis, fixed, annotations, block_ids, probe_spec = case
    plan = _plan(
        genotype, basis, annotations, variant_width=5, panel=False, blocks=0,
        threads=_threads(),
    )

    def executor(groups):
        # Validation happens before any descriptor is used.
        return GeneralizedGxENativeBEDExecutor(
            stable_descriptors={".bed": 0, ".bim": 0, ".fam": 0},
            row_selection=None, ddof=1, basis=basis, fixed_effect_basis=fixed,
            annotations=annotations, annotation_names=("a0", "a1", "a2"),
            annotation_masses=exact_annotation_masses(annotations),
            probe_spec=probe_spec, work_plan=plan, threads=_threads(),
            variant_group_ids=groups,
        )

    with pytest.raises(ValueError, match="variant group sums"):
        executor(block_ids)
    with pytest.raises(ValueError, match="one group per variant"):
        executor(block_ids[:-1])
    # A run without the panel and without groups keeps only the totals.
    totals = _run(case, panel=False, groups=False)
    assert totals.directional_ldscores is None
    assert totals.group_directed_numerator is None


# ----------------------------------------------------------- reference build


def _workflow():
    from test_generalized_gxe_fp32 import _workflow as load

    return load()


def _workflow_case(tmp_path: Path):
    from test_generalized_gxe_fp32 import _workflow_case as build

    return build(tmp_path, n=600, m=96, probes=16, seed=8601)


def _reference(wf, data, *, blocks, **options):
    from summit import gxeldcore

    prefix, genotype, basis, fixed, annotations, phenotypes = data
    m = genotype.shape[1]
    block_ids, block_labels = wf.balanced_inference_block_ids(m, blocks)
    residual, residual_names, _ = wf.symmetric_context_residual_basis(basis)
    names = tuple(f"annotation_{index}" for index in range(annotations.shape[1]))
    reference = wf.run_reference(
        axes=wf.read_plink_axes(prefix), basis=basis,
        basis_names=tuple(f"context_{index}" for index in range(basis.shape[1])),
        fixed=fixed, annotations=annotations, annotation_names=names,
        inference_block_ids=block_ids, inference_block_labels=block_labels,
        residual_names=residual_names, probes=16, seed=91, threads=_threads(),
        memory_bytes=1024**3, native_module=gxeldcore,
        variant_block_width=m // 4, target_precision="fp64", **options,
    )
    return reference, (block_ids, block_labels, residual, residual_names, names)


@needs_native
def test_default_reference_has_no_panel_and_fits_like_the_earlier_reduction(
    tmp_path: Path,
) -> None:
    from summit.ldscore.generalized_gxe_reference_v1 import (
        load_generalized_gxe_variant_reference_v1,
        write_generalized_gxe_variant_reference_v1,
    )

    wf = _workflow()
    data = _workflow_case(tmp_path)
    prefix, genotype, basis, fixed, annotations, phenotypes = data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        default, axes = _reference(wf, data, blocks=8)
        stored, _ = _reference(wf, data, blocks=8, include_directional_panel=True)
    block_ids, block_labels, residual, residual_names, names = axes
    summary = default.artifact
    assert summary.directional_ldscores is None
    assert summary.manifest["per_variant_panel"]["storage"] == "omitted"
    assert stored.artifact.manifest["per_variant_panel"]["storage"] == "inline_npz"
    panel = stored.artifact.directional_ldscores
    assert panel.shape == (genotype.shape[1], 6, 12)
    # The panel is stored beside the same block sums.
    for name in (
        "block_directed_numerator", "block_annotation_mass", "directed_numerator",
        "genetic_gram", "same_person", "probe_directed_numerator",
    ):
        np.testing.assert_array_equal(
            getattr(summary, name), getattr(stored.artifact, name)
        )
    earlier, masses, _ = reduce_generalized_gxe_reference_for_inference(
        directional_ldscores=panel, annotations=annotations,
        variant_block_ids=block_ids, block_labels=block_labels,
        expected_directed_numerator=summary.directed_numerator,
    )
    np.testing.assert_array_equal(summary.block_annotation_mass, masses)
    # The default reference applies the same-person control variate.
    assert summary.reference_build["same_person_control_variate"] is not None
    bound = _corrected_order_bound(panel, annotations, block_ids, len(block_labels))
    assert np.all(np.abs(summary.block_directed_numerator - earlier) <= bound)
    ordered = _ordered_block_sums(panel, annotations, block_ids, len(block_labels))
    assert np.all(np.abs(summary.block_directed_numerator - ordered) <= bound)
    # A fit from the earlier reduction agrees within rounding.
    earlier_reference = dataclasses.replace(summary, block_directed_numerator=earlier)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trait, _, _ = wf.run_trait_batch(
            axes=wf.read_plink_axes(prefix), reference_run=default, basis=basis,
            fixed=fixed, annotations=annotations, annotation_names=names,
            inference_block_ids=block_ids, inference_block_labels=block_labels,
            phenotypes=phenotypes, trait_names=("trait",),
            residual_basis=residual, residual_names=residual_names,
        )
        (new_fit,) = wf.full_fits(summary, trait)
        (old_fit,) = wf.full_fits(earlier_reference, trait)
    se = old_fit.raw_jackknife_standard_errors
    assert np.all(np.isfinite(se)) and np.all(se > 0)
    # The block sums enter only the jackknife: the estimates are the same,
    # and the standard errors move by the rounding of the block sums.
    np.testing.assert_array_equal(new_fit.raw_coefficients, old_fit.raw_coefficients)
    assert np.all(np.abs(new_fit.raw_jackknife_standard_errors - se) <= 1e-12 * se)
    # The written summary reference carries no per-SNP array.
    path = write_generalized_gxe_variant_reference_v1(summary, tmp_path / "summary")
    loaded = load_generalized_gxe_variant_reference_v1(path)
    assert loaded.directional_ldscores is None
    np.testing.assert_array_equal(
        loaded.block_directed_numerator, summary.block_directed_numerator
    )


@needs_native
def test_composable_reference_keeps_the_panel(tmp_path: Path) -> None:
    wf = _workflow()
    data = _workflow_case(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        composable, axes = _reference(wf, data, blocks=4, mode="composable")
    artifact = composable.artifact
    block_ids, block_labels = axes[0], axes[1]
    assert artifact.publication_mode == "composable"
    assert artifact.directional_ldscores is not None
    arguments = (artifact.directional_ldscores, artifact.annotations, block_ids, len(block_labels))
    assert np.all(
        np.abs(artifact.block_directed_numerator - _ordered_block_sums(*arguments))
        <= _corrected_order_bound(*arguments)
    )


@needs_native
@pytest.mark.parametrize("mode", ("inference", "composable"))
@pytest.mark.parametrize("devices", (("cpu",), ("cpu", "cpu")))
def test_reference_through_the_device_engine(tmp_path: Path, monkeypatch, mode, devices) -> None:
    """``device`` changes where the products run and nothing the fit reads."""
    wf = _workflow()
    data = _workflow_case(tmp_path)
    options = dict(blocks=4) if mode == "inference" else dict(blocks=4, mode=mode)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        native, _ = _reference(wf, data, **options)
        asked = []
        monkeypatch.setattr(wf, "resolve_devices", lambda name: asked.append(name) or devices)
        monkeypatch.setattr(wf, "free_device_memory", lambda names: 1 << 30)
        device, _ = _reference(wf, data, device="cuda", **options)
    assert asked == ["cuda"]
    expected, found = native.artifact, device.artifact
    for name in (
        "block_directed_numerator", "block_annotation_mass", "directed_numerator",
        "genetic_gram", "same_person", "probe_directed_numerator", "directional_ldscores",
    ):
        a, b = getattr(expected, name), getattr(found, name)
        assert (a is None) == (b is None), name
        if a is not None:
            np.testing.assert_allclose(b, a, rtol=1e-8, atol=1e-8 * np.max(np.abs(a)), err_msg=name)


# ---------------------------------------------------------- chromosome route


@needs_native
@pytest.mark.parametrize("backend", ("dense", "packed"))
def test_chromosome_route_reduces_native_block_sums_without_the_panel(
    tmp_path: Path, backend,
) -> None:
    from summit.ldscore.generalized_gxe_chromosome import reduce_chromosome_result
    from summit.ldscore.generalized_gxe_trait_summary import (
        generalized_gxe_per_variant_trait_statistics,
    )

    q, k = 3, 2
    prefix, genotype, phi, fixed, annotations, _, probe = _fixture(
        tmp_path, q_count=q, annotation_count=k, seed=7501,
    )
    phenotype = np.random.default_rng(17).normal(size=(len(phi), 2))
    residual = np.column_stack([np.ones(len(phi)), phi[:, 1], phi[:, 1] ** 2])
    full = generalized_gxe_per_variant_trait_statistics(
        genotype=genotype, basis=phi, fixed_basis=fixed, phenotypes=phenotype,
        residual_basis=residual,
    )
    names = tuple(f"a{j}" for j in range(k))
    for chromosome, (start, stop) in enumerate(((0, 5), (5, 12)), 1):
        a = annotations[start:stop]
        block_ids = np.arange(start, stop) // 3
        local_blocks = np.searchsorted(np.unique(block_ids), block_ids)
        chunks = {}
        for panel in (True, False):
            plan = plan_generalized_gxe_variant_work(GeneralizedGxEPlanInputs(
                len(phi), stop - start, q, k, probe.probe_count, 512 * 2**20, "bed",
                fixed_effect_rank=fixed.shape[1], threads=_threads(),
                preferred_variant_block_width=2, preferred_target_probe_tile_width=4,
                component_diagonal_sample_tile_width=4, num_traits=2,
                num_residual_components=3, target_layout="symmetric",
                target_precision="fp64", same_person_control_variate=False,
                write_directional_panel=panel,
                num_inference_blocks=0 if panel else int(local_blocks.max()) + 1,
            ))
            descriptors = {
                suffix: os.open(str(prefix) + suffix, os.O_RDONLY)
                for suffix in (".bed", ".bim", ".fam")
            }
            try:
                result = GeneralizedGxENativeBEDExecutor(
                    stable_descriptors=descriptors, row_selection=None, ddof=1,
                    basis=phi, fixed_effect_basis=fixed, annotations=a,
                    annotation_names=names,
                    annotation_masses=exact_annotation_masses(a),
                    probe_spec=probe, work_plan=plan, threads=_threads(),
                    backend=backend, variant_start=start,
                    phenotypes=full.normalized_phenotypes, residual_basis=residual,
                    same_person_sample_tile_width=4,
                    publish_component_kernel_diagonal=True,
                    variant_group_ids=None if panel else local_blocks,
                ).execute()
            finally:
                for descriptor in descriptors.values():
                    os.close(descriptor)
            assert (result.directional_ldscores is None) is not panel
            chunks[panel] = (result, reduce_chromosome_result(
                result, annotations=a, annotation_names=names,
                active_annotations=np.arange(k), block_ids=block_ids,
                chromosome=str(chromosome), cohort_identity="same",
                trait_names=("t1", "t2"),
            ))
        (stored, earlier), (summed, current) = chunks[True], chunks[False]
        np.testing.assert_array_equal(
            current.block_directed,
            _ordered_block_sums(
                stored.directional_ldscores, a, local_blocks,
                int(local_blocks.max()) + 1,
            ),
        )
        bound = _order_bound(
            stored.directional_ldscores, a, local_blocks, int(local_blocks.max()) + 1
        )
        assert np.all(np.abs(current.block_directed - earlier.block_directed) <= bound)
        for name in (
            "block_ids", "block_masses", "block_genetic_rhs",
            "block_genetic_residual", "same_person_intercept",
            "block_variant_counts",
        ):
            np.testing.assert_array_equal(getattr(current, name), getattr(earlier, name))
        np.testing.assert_array_equal(current.block_variant_counts,
                                      np.bincount(local_blocks[np.any(a > 0, axis=1)], minlength=len(current.block_ids)))
        # Block IDs that disagree with the native groups are refused.
        with pytest.raises(ValueError, match="other blocks"):
            reduce_chromosome_result(
                summed, annotations=a, annotation_names=names,
                active_annotations=np.arange(k), block_ids=np.arange(start, stop) // 2,
                chromosome=str(chromosome), cohort_identity="same",
                trait_names=("t1", "t2"),
            )
