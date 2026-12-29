"""Behaviour that must not depend on the machine, the BLAS library or the operating system."""
from __future__ import annotations

import builtins
import math
from pathlib import Path

import numpy as np

from summit.core import runtime
from summit.ldscore.generalized_gxe_reference_v1 import _person_sums_agree

ROOT = Path(__file__).resolve().parents[1]


def _gram_in_order(x: np.ndarray, order: np.ndarray) -> np.ndarray:
    """X'X summed row by row in the given order (another summation order than any BLAS)."""
    out = np.zeros((x.shape[1], x.shape[1]))
    for row in order:
        out += np.outer(x[row], x[row])
    return 0.5 * (out + out.T)


def _gram_exact(x: np.ndarray) -> np.ndarray:
    p = x.shape[1]
    return np.array([[math.fsum((x[:, i] * x[:, j]).tolist()) for j in range(p)] for i in range(p)])


def test_context_moments_from_other_summation_orders_compose() -> None:
    rng = np.random.default_rng(20261219)
    n = 3000
    phi = np.column_stack((np.ones(n), rng.standard_normal(n), rng.standard_normal(n) ** 2 - 1.0))
    products = np.column_stack([phi[:, q] * phi[:, r] * (1.0 if q == r else 2.0)
                                for q in range(3) for r in range(q, 3)])
    blas = 0.5 * (products.T @ products + (products.T @ products).T)
    forward = _gram_in_order(products, np.arange(n))
    backward = _gram_in_order(products, np.arange(n)[::-1])
    exact = _gram_exact(products)
    assert not np.array_equal(forward, backward)  # the orders do give other bits
    for left in (blas, forward, backward, exact):
        for right in (blas, forward, backward, exact):
            assert _person_sums_agree(left, right, n)


def test_context_moments_of_other_samples_do_not_compose() -> None:
    rng = np.random.default_rng(7)
    n = 3000
    x = rng.standard_normal((n, 4))
    full = x.T @ x
    assert not _person_sums_agree(full, x[1:].T @ x[1:], n)
    assert not _person_sums_agree(full, full * (1.0 + 1.0e-9), n)
    shifted = full.copy()
    shifted[0, 1] = shifted[1, 0] = full[0, 1] + 1.0e-9 * math.sqrt(full[0, 0] * full[1, 1])
    assert not _person_sums_agree(full, shifted, n)
    assert not _person_sums_agree(full, full[:3, :3], n)
    nonfinite = full.copy()
    nonfinite[2, 2] = np.nan
    assert not _person_sums_agree(full, nonfinite, n)


def test_memory_budget_without_proc_uses_psutil(monkeypatch) -> None:
    import psutil

    # psutil reads /proc itself on Linux; on macOS it asks the kernel, so give it its Linux answer up front.
    observed = psutil.virtual_memory()
    monkeypatch.setattr(psutil, "virtual_memory", lambda: observed)
    real_open = builtins.open

    def no_proc(path, *args, **kwargs):
        if str(path).startswith(("/proc/", "/sys/")):
            raise FileNotFoundError(2, "absent", str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", no_proc)
    assert runtime._available_bytes() == observed.available
    assert runtime.memory_budget() == int(0.9 * observed.available)
    assert runtime.memory_budget(1.0) == min(1 << 30, int(0.9 * observed.available))


def test_cpu_list_without_affinity_api(monkeypatch) -> None:
    monkeypatch.delattr("os.sched_getaffinity", raising=False)
    cpus = runtime.allowed_cpus()
    assert cpus and cpus == sorted(set(cpus))


def test_build_refuses_ilp64_blas_and_defaults_to_portable_code() -> None:
    cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    compat = (ROOT / "src" / "native" / "common" / "blas_compat.hpp").read_text(encoding="utf-8")
    assert 'if (_summit_bla_vendor_lower MATCHES "ilp")' in cmake
    assert 'MATCHES "ilp64|openblas64_|blas64"' in cmake
    assert "NAMES openblas openblas64_" not in cmake
    assert "#if defined(MKL_ILP64) || defined(OPENBLAS_USE64BITINT)" in compat
    assert "USE64BITINT" in compat
    for module in ("gwldcore.cpp", "winldcore.cpp", "gxeldcore.cpp"):
        assert "summit_require_lp64_blas_runtime();" in (ROOT / "src" / "native" / module).read_text(encoding="utf-8")
    assert "if (WIN32)" in cmake
    # a build without OpenMP runs only with --threads 1, so it is never made silently
    missing = cmake.index("if (GWLDCORE_USE_OPENMP AND NOT OpenMP_CXX_FOUND)")
    assert cmake[missing:].split("endif()")[0].count("FATAL_ERROR") == 1
    # icpx 2026.2 crashes on genotype.cpp under -fiopenmp
    assert 'set(OpenMP_CXX_FLAGS "-fopenmp" CACHE STRING' in cmake
    # an icpx build imports without the oneAPI environment
    assert "target_link_options(${target_name} PRIVATE -static-intel)" in cmake
    assert 'APPEND PROPERTY INSTALL_RPATH "${SUMMIT_INTEL_RUNTIME_DIR}"' in cmake


def test_build_links_cblas_from_the_runtime_environment_and_refuses_fast_math() -> None:
    cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    utils = (ROOT / "src" / "native" / "common" / "nb_utils.hpp").read_text(encoding="utf-8")
    assert 'list(PREPEND CMAKE_PREFIX_PATH "$ENV{CONDA_PREFIX}")' in cmake
    assert "check_cxx_source_compiles(\"${_summit_cblas_probe}\" SUMMIT_BLAS_HAS_CBLAS)" in cmake
    assert "find_library(SUMMIT_CBLAS_LIBRARY NAMES cblas" in cmake
    assert 'string(APPEND CMAKE_CXX_FLAGS " -fp-model=precise")' in cmake
    # the default BLAS is NumPy's in a conda environment, whatever an HPC module's MKLROOT says
    assert 'file(REAL_PATH "$ENV{CONDA_PREFIX}/lib/libblas.so.3" _summit_conda_blas)' in cmake
    assert cmake.index('elseif (_summit_conda_blas MATCHES "^libblas")') < cmake.index("elseif (DEFINED ENV{MKLROOT})")
    assert "#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)" in utils


def test_shared_blis_runtime_matches_the_flame_build(monkeypatch) -> None:
    from summit.ldscore import gwe_ldscore

    monkeypatch.setattr(gwe_ldscore, "threadpool_info", lambda: [
        {"user_api": "blas", "internal_api": "blis", "version": "2.0", "filepath": "/x/libblis.so.4",
         "num_threads": 1, "threading_layer": "pthreads"}])
    record = gwe_ldscore._validate_native_blas_runtime({"blas_vendor": "FLAME"})
    assert record["internal_api"] == "blis"


def test_table_numbers_are_writable(tmp_path) -> None:
    from summit.core.tables import read_table

    path = tmp_path / "covar.tsv"
    path.write_text("FID IID x\n1 1 -9\n2 2 0.5\n3 3 NA\n", encoding="utf-8")
    table = read_table(path, label="covariates")
    values = np.asarray(table.values)
    assert values.shape == (3, 1)
    assert np.isnan(values[0, 0]) and values[1, 0] == 0.5 and np.isnan(values[2, 0])


def test_annotation_masses_are_exact_sums() -> None:
    from summit.prediction.annotations import AnnotationDesign

    weights = np.column_stack((np.full(10, 0.1), np.linspace(0.1, 1.0, 10)))
    design = AnnotationDesign(weights=weights, names=("a", "b"), variant_identity="v")
    assert design.masses.tolist() == [math.fsum(weights[:, 0].tolist()), math.fsum(weights[:, 1].tolist())]


def test_undetectable_blas_runtime_is_refused_with_a_reason(monkeypatch) -> None:
    import pytest
    from summit.ldscore import gwe_ldscore

    monkeypatch.setattr(gwe_ldscore, "threadpool_info", lambda: [])
    with pytest.raises(RuntimeError, match="no BLAS runtime that threadpoolctl can identify"):
        gwe_ldscore._validate_native_blas_runtime({"blas_vendor": "Generic"})


def test_fits_keep_blis_on_one_thread(monkeypatch) -> None:
    import threadpoolctl
    from summit import cli

    calls = []
    monkeypatch.setattr(threadpoolctl, "threadpool_limits", lambda limits: calls.append(limits))
    monkeypatch.setattr(threadpoolctl, "threadpool_info", lambda: [
        {"user_api": "blas", "internal_api": "openblas", "prefix": "libopenblas", "num_threads": 8}])
    assert cli._keep_blis_single_threaded() is False and calls == []
    monkeypatch.setattr(threadpoolctl, "threadpool_info", lambda: [
        {"user_api": "blas", "internal_api": "blis", "prefix": "libblis", "num_threads": 8},
        {"user_api": "openmp", "internal_api": "openmp", "prefix": "libgomp", "num_threads": 8}])
    assert cli._keep_blis_single_threaded() is True and calls == [{"libblis": 1}]
    # only fits (no --geno) are limited: native LD-score kernels set their own BLAS threads
    source = Path(cli.__file__).read_text(encoding="utf-8")
    assert "        if args.geno is None:\n            _keep_blis_single_threaded(log=log)" in source


def test_numactl_reexecution_keeps_its_own_log(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    from summit.commands import translate

    monkeypatch.delenv("SUMMIT_NUMACTL_WRAPPED", raising=False)
    monkeypatch.delenv("SUMMIT_CHECKED_OUT", raising=False)
    out = str(tmp_path / "ref")
    ctx = SimpleNamespace(args=SimpleNamespace(out=out, overwrite=False), step=SimpleNamespace(replaces=True, resumes=False))
    assert translate.existing_outputs_error(ctx) is None         # the first process passes the check
    (tmp_path / "ref.gxe.log").write_text("[io] ...\n")         # and opens its files before the engine re-executes
    (tmp_path / "ref.gxe.tsv").write_text("")
    assert "already start with" in translate.existing_outputs_error(ctx)
    monkeypatch.setenv("SUMMIT_NUMACTL_WRAPPED", "1")            # the numactl re-execution of the same command
    assert translate.existing_outputs_error(ctx) is None
    other = SimpleNamespace(args=SimpleNamespace(out=str(tmp_path / "ref.gxe"), overwrite=False), step=ctx.step)
    (tmp_path / "ref.gxe.x").write_text("")
    assert "already start with" in translate.existing_outputs_error(other)   # another --out is still checked


def test_the_log_of_a_failed_run_does_not_block_the_next(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    from summit.commands import translate

    monkeypatch.delenv("SUMMIT_CHECKED_OUT", raising=False)
    ctx = SimpleNamespace(args=SimpleNamespace(out=str(tmp_path / "f"), overwrite=False), step=SimpleNamespace(replaces=True, resumes=False))
    for name in ("f.log", "f.factor.log", "f.run.json"):
        (tmp_path / name).write_text("{}")
    assert translate.existing_outputs_error(ctx) is None
    (tmp_path / "f.results.tsv").write_text("")
    assert "1 file(s) already start with" in translate.existing_outputs_error(ctx)


def test_inputs_that_start_with_the_output_prefix_are_never_offered_for_overwriting(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    from summit.commands import translate

    monkeypatch.delenv("SUMMIT_CHECKED_OUT", raising=False)
    out = str(tmp_path / "study")
    for name in ("study.bed", "study.contexts.tsv", "study.old.tsv"):
        (tmp_path / name).write_text("")
    def told(**options):
        return translate.existing_outputs_error(SimpleNamespace(args=SimpleNamespace(out=out, overwrite=False, **options),
                                                                step=SimpleNamespace(replaces=True, resumes=False)))
    for options, first in ((dict(geno=out), "study.bed"), (dict(geno=None, contexts=out + ".contexts.tsv"), "study.contexts.tsv")):
        text = told(**options)
        assert "1 input file(s)" in text and first in text and "--overwrite" not in text
    assert "3 file(s) already start with" in told(geno=str(tmp_path / "other")) and "--overwrite" in told(geno=None)


def test_numactl_reexecution_only_for_summits_own_command_on_numa_machines(monkeypatch) -> None:
    """Re-executing under numactl replaces the whole process. It must happen only when SUMMIT's own command is the
    program (never in a Python session, notebook, test runner or user script that calls SUMMIT), and only when the
    machine has more than one NUMA node."""
    import ctypes
    import os
    import shutil as shutil_module
    from unittest import mock

    import threadpoolctl

    from summit.ldscore import gw_ldscore

    class Reexecuted(Exception):
        pass

    calls = []

    def fake_exec(path, args):
        calls.append(list(args))
        raise Reexecuted

    def which(name):
        return "/usr/bin/numactl" if name == "numactl" else shutil_module.which(name)

    def no_libnuma(*_args, **_kwargs):
        raise OSError("libnuma is not loaded in this test")

    monkeypatch.setattr(gw_ldscore.shutil, "which", which)
    monkeypatch.setattr(gw_ldscore.os, "execv", fake_exec)
    # apply_env asks threadpoolctl for the BLAS thread counts. threadpoolctl opens each library with ctypes.CDLL and
    # remembers, for the rest of the process, a library it could not open as not being a BLAS; with CDLL replaced
    # below it would forget the process's MKL, and the direct GxE backend of every later test would find no BLAS.
    # Give it what it reports before CDLL is replaced.
    blas_runtimes = threadpoolctl.threadpool_info()
    monkeypatch.setattr(threadpoolctl, "threadpool_info", lambda: blas_runtimes)
    monkeypatch.setattr(ctypes, "CDLL", no_libnuma)  # keep the test process's memory policy unchanged
    monkeypatch.setenv("SUMMIT_NUMACTL_WRAPPED", "0")
    config = {"numa_mode": "interleave", "numa_nodes": "all", "force_affinity_all": False,
              "num_threads": 1, "decode_threads_cap": 1}

    def run(*, nodes: int, summit_main: bool) -> None:
        monkeypatch.delenv("SUMMIT_NUMACTL_WRAPPED", raising=False)
        monkeypatch.setattr(gw_ldscore, "numa_node_count", lambda *_: nodes)
        monkeypatch.setattr(gw_ldscore, "summit_command_is_main", lambda: summit_main)
        # apply_env sets the thread variables of the process; give later tests the environment they had.
        with mock.patch.dict(os.environ):
            try:
                gw_ldscore.apply_env(dict(config))
            except Reexecuted:
                pass

    run(nodes=2, summit_main=False)                  # a caller that is not SUMMIT's command keeps its process
    run(nodes=1, summit_main=True)                   # one NUMA node: nothing to interleave
    assert calls == []
    run(nodes=2, summit_main=True)                   # SUMMIT's own command on a NUMA machine
    assert len(calls) == 1 and calls[0][1] == "--interleave=all"


def test_summit_command_is_recognized_and_numa_nodes_are_counted(monkeypatch, tmp_path) -> None:
    import sys
    from types import SimpleNamespace

    from summit.ldscore import gw_ldscore

    cases = [
        ("summit.cli", ["/usr/bin/python"], True),                  # internal worker: python -m summit.cli
        ("summit", ["/usr/bin/python"], True),                      # python -m summit
        (None, ["/opt/env/bin/summit", "--h2", "x"], True),         # the summit script
        (None, ["summit.exe"], True),                               # the Windows launcher
        ("pytest.__main__", ["/opt/env/bin/pytest"], False),        # a test runner that calls SUMMIT
        ("ipykernel_launcher", ["/opt/env/bin/python"], False),     # a notebook
        (None, ["analysis.py"], False),                            # a user script
    ]
    for name, argv, expected in cases:
        spec = None if name is None else SimpleNamespace(name=name)
        monkeypatch.setitem(sys.modules, "__main__", SimpleNamespace(__spec__=spec))
        monkeypatch.setattr(sys, "argv", argv)
        assert gw_ldscore.summit_command_is_main() is expected, (name, argv)

    for entry in ("node0", "node1", "node3", "nodefoo", "possible"):
        (tmp_path / entry).mkdir()
    assert gw_ldscore.numa_node_count(str(tmp_path)) == 3
    assert gw_ldscore.numa_node_count(str(tmp_path / "missing")) == 0
