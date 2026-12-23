"""The device engine of the G×E variant reference (summit.ldscore.generalized_gxe_device) against the native kernels.

Every output of a run whose genotype products come from the engine must equal that of the native run: to rounding with
the 38-bit word, and to the error of the 22-bit word otherwise. The engine runs with NumPy here; set
SUMMIT_TEST_DEVICE=cuda to run it on a GPU as well. Synthetic data only.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from summit.context.masses import annotation_masses
from summit.ldscore.generalized_gxe_native import GeneralizedGxENativeBEDExecutor
from summit.ldscore.generalized_gxe_variant import (
    GeneralizedGxEPlanInputs,
    GlobalVariantProbeSpec,
    plan_generalized_gxe_variant_work,
)
from test_generalized_gxe_control_variate import _native_fixture

gxeldcore = pytest.importorskip("summit.gxeldcore")
DEVICES = [("cpu",), ("cpu", "cpu")] + [(d,) for d in os.environ.get("SUMMIT_TEST_DEVICE", "").split(",") if d]
ARRAYS = ("directional_ldscores", "directed_numerator", "symmetric_numerator", "genetic_gram", "same_person",
          "affine_mean", "affine_inverse_scale", "component_kernel_diagonal", "base_sources",
          "probe_directed_numerator", "group_directed_numerator", "variant_intercept", "variant_stratum",
          "variant_stratum_edges", "stratum_directed_numerator", "third_moment_cubic", "third_moment_square",
          "third_moment_trace", "third_moment_probe_deleted")


def _run(case, devices, *, precision="fp64", width=16, rows=None, **options):
    prefix, basis, fixed, annotations, blocks, partitions = case
    (n, q), (m, k) = basis.shape, annotations.shape
    settings = dict(third_moments=True, same_person_control_variate=None)
    settings.update(options)
    plan = plan_generalized_gxe_variant_work(GeneralizedGxEPlanInputs(
        num_samples=n, num_variants=m, num_basis=q, num_annotations=k, num_probes=9,
        memory_limit_bytes=1 << 30, genotype_format="bed", fixed_effect_rank=fixed.shape[1],
        preferred_variant_block_width=width, target_layout="symmetric", target_precision=precision,
        num_inference_blocks=int(blocks.max()) + 1, variant_layer_strata=3,
        num_variant_partitions=int(partitions.max()) + 1, device_count=len(devices),
        device_memory_bytes=(1 << 30) * bool(devices), **settings))
    threads = int(gxeldcore.configured_blas_threads()) or 1
    descriptors = {suffix: os.open(str(prefix) + suffix, os.O_RDONLY) for suffix in (".bed", ".bim", ".fam")}
    try:
        return GeneralizedGxENativeBEDExecutor(
            stable_descriptors=descriptors, row_selection=rows, ddof=1, basis=basis, fixed_effect_basis=fixed,
            annotations=annotations, annotation_names=[f"a{i}" for i in range(k)],
            annotation_masses=annotation_masses(annotations),
            probe_spec=GlobalVariantProbeSpec(root_seed=17, probe_offset=0, probe_count=9), work_plan=plan,
            threads=threads, retain_base_sources=True, publish_component_kernel_diagonal=True,
            variant_group_ids=blocks, variant_group_count=int(blocks.max()) + 1, variant_partition_ids=partitions,
            variant_strata=3, devices=devices,
        ).execute()
    finally:
        for descriptor in descriptors.values():
            os.close(descriptor)


def _case(tmp_path, seed, *, singleton=False, one_hot=False, fixed_effects=True, **shape):
    prefix, genotype, basis, fixed, annotations, blocks = _native_fixture(tmp_path, seed, singleton=singleton, **shape)
    if one_hot:                                                           # phi_a * phi_c = 0 for two different contexts
        basis = np.eye(basis.shape[1])[np.random.default_rng(seed).integers(0, basis.shape[1], basis.shape[0])]
    partitions = np.repeat(np.arange(2), [20, annotations.shape[0] - 20])   # blocks end where a partition does
    return prefix, basis, fixed if fixed_effects else fixed[:, :0], annotations, blocks, partitions


def _compare(expected, found, tolerance):
    for name in ARRAYS:
        a, b = getattr(expected, name), getattr(found, name)
        assert (a is None) == (b is None), name
        if a is not None:
            np.testing.assert_allclose(b, a, rtol=0, atol=tolerance * max(1e-300, np.abs(a).max(initial=0)), err_msg=name)


@pytest.mark.parametrize("devices", DEVICES)
@pytest.mark.parametrize("options", [dict(), dict(singleton=True), dict(one_hot=True), dict(fixed_effects=False),
                                     dict(q=1, k=1)])
def test_engine_equals_the_native_kernels(tmp_path, devices, options):
    case = _case(tmp_path, 41, **options)
    expected = _run(case, ())
    found = _run(case, devices)
    _compare(expected, found, 1e-9)
    for name in ("affine_mean", "affine_inverse_scale", "variant_stratum"):
        np.testing.assert_array_equal(getattr(found, name), getattr(expected, name))
    record = found.telemetry["device"]
    assert found.telemetry["backend"] == "device_fixed_point" and record["devices"] == list(devices)
    assert record["recomputed_products"] == 0 and expected.telemetry["device"] is None
    assert found.ledger["missing_genotype_calls"] == expected.ledger["missing_genotype_calls"] == 4
    assert found.ledger["observed_retained_variant_visits"] == 2 * case[3].shape[0]
    for name in ("symmetric_aggregate_cancellation", "symmetric_maximum_row_cancellation"):
        if name in expected.telemetry:
            np.testing.assert_allclose(found.telemetry[name], expected.telemetry[name], rtol=1e-6)


@pytest.mark.parametrize("devices", DEVICES)
def test_short_word_and_block_width(tmp_path, devices):
    case = _case(tmp_path, 43, singleton=True)
    expected = _run(case, ())
    short = _run(case, devices, precision="fp32")
    assert short.telemetry["target_precision"] == "fp32" and short.telemetry["device"]["target_digits"] == 3
    _compare(expected, short, 2e-5)
    # The targets are the same bits for any block width up to float64 reductions, and with one block in all.
    _compare(short, _run(case, devices, precision="fp32", width=None), 1e-11)


@pytest.mark.parametrize("devices", DEVICES)
def test_people_kept_and_lean_outputs(tmp_path, devices):
    prefix, basis, fixed, annotations, blocks, partitions = _case(tmp_path, 47)
    rows = np.sort(np.random.default_rng(3).permutation(basis.shape[0])[:61])
    fixed = np.linalg.qr(fixed[rows])[0]
    case = prefix, basis[rows], fixed, annotations, blocks, partitions
    lean = dict(rows=rows, third_moments=False, write_directional_panel=False)
    expected, found = _run(case, (), **lean), _run(case, devices, **lean)
    assert found.directional_ldscores is None and found.third_moment_cubic is None
    _compare(expected, found, 1e-9)


def test_plan_takes_its_width_from_the_device():
    def plan(**options):
        return plan_generalized_gxe_variant_work(GeneralizedGxEPlanInputs(**{**dict(
            num_samples=490_000, num_variants=10_000_000, num_basis=10, num_annotations=4, num_probes=128,
            memory_limit_bytes=200 << 30, genotype_format="bed", fixed_effect_rank=30, threads=8, target_layout="symmetric",
            write_directional_panel=False, num_inference_blocks=200, device_count=1, device_memory_bytes=44 << 30), **options}))
    large, small = plan(), plan(device_memory_bytes=11 << 30)
    assert large.tiling["variant_block_width"] == 16384 and 2048 <= small.tiling["variant_block_width"] < 8192
    assert "decoded_genotype_block" not in large.memory and large.tiling["target_precision"] == "fp32"
    assert large.memory["device_blocks"] == 2 * 16384 * (122_500 + 128 + 8 * 55 * 220)
    assert plan(preferred_variant_block_width=512).tiling["variant_block_width"] == 512
    assert plan(device_count=0, device_memory_bytes=0).tiling["variant_block_width"] == 4096
    with pytest.raises(MemoryError, match="GPU memory"):
        plan(device_memory_bytes=4 << 30)
    with pytest.raises(ValueError, match="devices form"):
        plan(rhs_policy="precompute")


def test_a_failing_block_stops_the_run_after_the_others_end(tmp_path, monkeypatch):
    import threading
    import time

    from summit.core.products import ProductError
    from summit.ldscore.generalized_gxe_device import _Worker

    running, whole = [], _Worker.target

    def target(self, start, packed, rows, record):
        if start == 16:
            raise ProductError("a genotype product failed its integrity check twice")
        running.append(threading.current_thread().name)
        time.sleep(0.2)                                                   # still at work when the other block fails
        result = whole(self, start, packed, rows, record)
        running.pop()
        return result
    monkeypatch.setattr(_Worker, "target", target)
    with pytest.raises(ProductError, match="twice"):
        _run(_case(tmp_path, 53), ("cpu", "cpu"))
    assert not running
