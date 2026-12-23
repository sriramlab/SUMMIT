"""The device engine of the G×E variant reference (summit.ldscore.generalized_gxe_device) against the native kernels.

Every output of a run whose genotype products come from the engine must equal that of the native run: to rounding with
the 38-bit word, and to the error of the 22-bit word otherwise. The engine runs with NumPy here; set
SUMMIT_TEST_DEVICE=cuda to run it on a GPU as well. Synthetic data only.
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from summit.context.masses import annotation_masses
from summit.core import genotype as G
from summit.ldscore.generalized_gxe_native import GeneralizedGxENativeBEDExecutor
from summit.ldscore.generalized_gxe_variant import (
    GeneralizedGxEPlanInputs,
    GlobalVariantProbeSpec,
    plan_generalized_gxe_variant_work,
)
import gwas_helpers as H
from test_generalized_gxe_control_variate import _native_fixture
from test_gwas_pgen import write_pgen

gxeldcore = pytest.importorskip("summit.gxeldcore")
DEVICES = [("cpu",), ("cpu", "cpu")] + [tuple(d.split("+")) for d in os.environ.get("SUMMIT_TEST_DEVICE", "").split(",") if d]
ARRAYS = ("directional_ldscores", "directed_numerator", "symmetric_numerator", "genetic_gram", "same_person",
          "affine_mean", "affine_inverse_scale", "component_kernel_diagonal", "base_sources",
          "probe_directed_numerator", "group_directed_numerator", "variant_intercept", "variant_stratum",
          "variant_stratum_edges", "stratum_directed_numerator", "third_moment_cubic", "third_moment_square",
          "third_moment_trace", "third_moment_probe_deleted")


def _run(case, devices, *, precision="fp64", width=16, rows=None, genotypes=None, **options):
    """`genotypes`: a reader, in place of the descriptors of the .bed."""
    prefix, basis, fixed, annotations, blocks, partitions = case
    (n, q), (m, k) = basis.shape, annotations.shape
    settings = dict(third_moments=True, same_person_control_variate=None)
    settings.update(options)
    plan = plan_generalized_gxe_variant_work(GeneralizedGxEPlanInputs(
        num_samples=n, num_variants=m, num_basis=q, num_annotations=k, num_probes=9,
        memory_limit_bytes=1 << 30, genotype_format="pgen" if isinstance(genotypes, G.PgenFile) else "bed",
        fixed_effect_rank=fixed.shape[1], preferred_variant_block_width=width, target_layout="symmetric", target_precision=precision,
        num_inference_blocks=int(blocks.max()) + 1, variant_layer_strata=3,
        num_variant_partitions=int(partitions.max()) + 1, device_count=len(devices),
        device_memory_bytes=(1 << 30) * bool(devices), **settings))
    threads = int(gxeldcore.configured_blas_threads()) or 1
    descriptors = {suffix: os.open(str(prefix) + suffix, os.O_RDONLY) for suffix in (".bed", ".bim", ".fam")}
    try:
        return GeneralizedGxENativeBEDExecutor(
            stable_descriptors=descriptors if genotypes is None else None, genotypes=genotypes, row_selection=rows, ddof=1, basis=basis, fixed_effect_basis=fixed,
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


@pytest.mark.parametrize("devices", [(), *DEVICES])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_a_variant_with_both_homozygotes_equally_often_counts(tmp_path, devices, precision):
    """With one other person its mean is 1 and its scale would be 1, as for a variant without variation."""
    case = _case(tmp_path, 41, n=71)
    bed = np.fromfile(str(case[0]) + ".bed", np.uint8)
    codes = np.r_[np.random.default_rng(1).permutation([0] * 35 + [3] * 35 + [2]), 0].astype(np.uint8)
    bed[3 + 5 * 18: 3 + 6 * 18] = codes[0::4] | codes[1::4] << 2 | codes[2::4] << 4 | codes[3::4] << 6
    bed.tofile(str(case[0]) + ".bed")
    found = _run(case, devices, precision=precision)
    assert found.affine_mean[5] == 1.0 and found.affine_inverse_scale[5] == np.nextafter(1.0, 2.0)
    assert found.telemetry["variants_without_variation"] == 0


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
    # With the short word, sums of products are float32 products added in float64, so the block width shows at 1e-7.
    _compare(short, _run(case, devices, precision="fp32", width=None), 1e-6)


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


@pytest.mark.parametrize("devices", DEVICES)
@pytest.mark.parametrize("precision, tolerance", [("fp64", 1e-9), ("fp32", 2e-5)])
def test_singletons_and_invariant_variants(tmp_path, devices, precision, tolerance):
    """Variants with 0 to 3 copies of either allele, a third of them, next to common ones."""
    prefix, basis, *rest = _case(tmp_path, 61, singleton=True)
    rng, (n, m) = np.random.default_rng(7), (basis.shape[0], rest[1].shape[0])
    counts = rng.binomial(2, 0.3, size=(n, m)).astype(float)
    for j in range(0, m, 3):
        counts[:, j] = 0.0
        counts[rng.choice(n, j // 3 % 4, replace=False), j] = 1.0
        counts[:, j] = 2.0 - counts[:, j] if j % 2 else counts[:, j]
    H.write_bed(prefix, counts)
    case = prefix, basis, *rest
    invariant = np.array([np.ptp(column) == 0 for column in counts.T])
    assert invariant.sum() == 4
    expected, found = _run(case, ()), _run(case, devices, precision=precision)
    assert np.all(np.isfinite(expected.group_directed_numerator))
    _compare(expected, found, tolerance)
    # The reference is the one with annotation weight 0 for the variants that do not vary, in every array.
    rest[1] = rest[1] * ~invariant[:, None]
    for having, run in ((expected, ()), (found, devices)):
        without = _run((prefix, basis, *rest), run, precision="fp64" if run == () else precision)
        assert having.telemetry["variants_without_variation"] == 4 and without.telemetry["variants_without_variation"] == 0
        np.testing.assert_array_equal(having.annotation_masses, annotation_masses(rest[1]))
        _compare(without, having, 1e-14)


def test_an_annotation_needs_a_variant_that_varies(tmp_path):
    prefix, basis, *rest = _case(tmp_path, 67)
    counts = np.random.default_rng(8).binomial(2, 0.3, size=(basis.shape[0], rest[1].shape[0])).astype(float)
    counts[:, rest[1][:, 1] > 0] = 0.0
    H.write_bed(prefix, counts)
    with pytest.raises(RuntimeError, match="no variant of annotation 2 varies"):
        _run((prefix, basis, *rest), ())


@pytest.mark.parametrize("devices", [()] + DEVICES)
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_a_reader_serves_either_format(tmp_path, devices, precision):
    """The native kernels and the devices read the same records from a .bed and from the .pgen of the same calls."""
    prefix, basis, fixed, annotations, blocks, partitions = _case(tmp_path, 53, singleton=True)
    n_total, m = basis.shape[0], annotations.shape[0]
    rows = np.sort(np.random.default_rng(5).permutation(n_total)[:58])
    case = prefix, basis[rows], np.linalg.qr(fixed[rows])[0], annotations, blocks, partitions
    expected = _run(case, devices, precision=precision, rows=rows)
    bed = G.BedFile(f"{prefix}.bed", n_total, m)
    codes = np.unpackbits(bed.variant_bytes(0, m), axis=1, bitorder="little").reshape(m, -1, 2)[:, :n_total] @ [1, 2]
    write_pgen(tmp_path / "same", np.array([2.0, np.nan, 1.0, 0.0])[codes].T, range(n_total))
    pgen = G.PgenFile(tmp_path / "same.pgen", n_total, m)
    try:
        for reader in (bed, pgen):
            found = _run(case, devices, precision=precision, rows=rows, genotypes=reader)
            for name in ARRAYS:
                if getattr(expected, name) is not None:
                    np.testing.assert_array_equal(getattr(found, name), getattr(expected, name), err_msg=name)
            assert found.ledger["missing_genotype_calls"] == expected.ledger["missing_genotype_calls"]
        with pytest.raises(TypeError, match="either"):
            GeneralizedGxENativeBEDExecutor(
                row_selection=None, ddof=1, basis=basis, fixed_effect_basis=fixed, annotations=annotations,
                annotation_names=["a", "b"], annotation_masses=annotation_masses(annotations),
                probe_spec=None, work_plan=None)
    finally:
        bed.close()
        pgen.close()


def test_a_file_that_changes_during_the_run_is_refused(tmp_path):
    prefix, basis, fixed, annotations, blocks, partitions = case = _case(tmp_path, 59)

    class Changing(G.BedFile):
        def read_into(self, out, start, part=0):
            super().read_into(out, start, part)
            os.utime(self.path, ns=(1, 1))

    reader = Changing(f"{prefix}.bed", basis.shape[0], annotations.shape[0])
    try:
        with pytest.raises(G.GenotypeError, match="changed while it was being read"):
            _run(case, (), genotypes=reader)
    finally:
        reader.close()


def test_plan_takes_its_width_from_the_device():
    def plan(**options):
        return plan_generalized_gxe_variant_work(GeneralizedGxEPlanInputs(**{**dict(
            num_samples=490_000, num_variants=10_000_000, num_basis=10, num_annotations=4, num_probes=128,
            memory_limit_bytes=200 << 30, genotype_format="bed", fixed_effect_rank=30, threads=8, target_layout="symmetric",
            write_directional_panel=False, num_inference_blocks=200, device_count=1, device_memory_bytes=44 << 30), **options}))
    large, small = plan(), plan(device_memory_bytes=11 << 30)
    assert large.tiling["variant_block_width"] == 16384 and 2048 <= small.tiling["variant_block_width"] < 8192
    assert "decoded_genotype_block" not in large.memory and large.tiling["target_precision"] == "fp32"
    assert large.memory["device_blocks"] == 2 * 16384 * (122_500 + 128)
    assert plan(preferred_variant_block_width=512).tiling["variant_block_width"] == 512
    assert plan(device_count=0, device_memory_bytes=0).tiling["variant_block_width"] == 4096
    with pytest.raises(MemoryError, match="GPU memory"):
        plan(device_memory_bytes=4 << 30)
    with pytest.raises(ValueError, match="devices form"):
        plan(rhs_policy="precompute")


def test_blocks_in_flight_write_into_memory_that_is_still_there(tmp_path):
    """When one device fails, the other finishes its block. The arrays it writes must not have been freed. A process of
    its own gives freed arrays back to the system at once (MALLOC_MMAP_THRESHOLD_), and looks their addresses up."""
    script = f"""
import pathlib, sys, time
sys.path[:0] = {sys.path!r}
import numpy as np
import test_generalized_gxe_device as T
from summit.core.products import ProductError
from summit.ldscore.generalized_gxe_device import _Worker

whole = _Worker.target
def target(self, start, packed, record):
    if start == 4096:
        raise ProductError("a wrong product")
    if start == 8192:
        time.sleep(0.5)
        for name in ("magnitude", "result"):
            values = self.out[name]
            first = values.ctypes.data
            ranges = [[int(end, 16) for end in line.split()[0].split("-")] for line in open("/proc/self/maps")]
            held = sum(max(0, min(b, first + values.nbytes) - max(a, first)) for a, b in ranges)
            print(name, held == values.nbytes, flush=True)
        return
    whole(self, start, packed, record)
_Worker.target = target
try:
    T._run(T._case(pathlib.Path({str(tmp_path)!r}), 53, m=65536), ("cpu", "cpu"), width=4096)
except ProductError as error:
    print(error)
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                            env={**os.environ, "MALLOC_MMAP_THRESHOLD_": "4096"})
    assert result.stdout.splitlines() == ["magnitude True", "result True", "a wrong product"], result.stderr[-2000:]


def test_a_failing_block_stops_the_run_after_the_others_end(tmp_path, monkeypatch):
    import threading
    import time

    from summit.core.products import ProductError
    from summit.ldscore.generalized_gxe_device import _Worker

    running, whole = [], _Worker.target

    def target(self, start, packed, record):
        if start == 16:
            raise ProductError("a genotype product failed its integrity check twice")
        running.append(threading.current_thread().name)
        time.sleep(0.2)                                                   # still at work when the other block fails
        whole(self, start, packed, record)
        running.pop()
    monkeypatch.setattr(_Worker, "target", target)
    with pytest.raises(ProductError, match="twice"):
        _run(_case(tmp_path, 53), ("cpu", "cpu"))
    assert not running
