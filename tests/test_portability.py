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
