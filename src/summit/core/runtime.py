"""Threads and memory for a command, set before numerical libraries start.

``configure_threads`` must run before NumPy is imported so that the BLAS and OpenMP pools start at the right size; after
import it also caps the pools through threadpoolctl. The CPU mask inherited from the caller (taskset, a scheduler) is read
and never widened: asking for more threads than allowed CPUs gives as many threads as CPUs.
"""
from __future__ import annotations

import os
import sys

_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                     "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def allowed_cpus() -> list[int]:
    try:
        return sorted(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover - not Linux
        return list(range(os.cpu_count() or 1))


def configure_threads(threads: int | None) -> int:
    """Set the thread count for BLAS and OpenMP; returns the count used."""
    available = len(allowed_cpus())
    count = available if threads is None else max(1, min(int(threads), available))
    for name in _THREAD_VARIABLES:
        os.environ[name] = str(count)
    if "numpy" in sys.modules:
        try:
            from threadpoolctl import threadpool_limits
            threadpool_limits(count)
        except Exception:  # pragma: no cover - threadpoolctl missing
            pass
    return count


def add_threads_option(subparsers) -> None:
    """Give every subcommand of an older command a --threads option (BLAS and OpenMP threads, at most the CPUs of the
    inherited mask). Call apply_threads_option(args) after parsing."""
    for parser in dict.fromkeys(subparsers.choices.values()):
        if not any("--threads" in action.option_strings for action in parser._actions):
            parser.add_argument("--threads", type=int, default=None,
                                help="BLAS and OpenMP threads (default: every CPU this process may use)")


def apply_threads_option(args) -> int | None:
    threads = getattr(args, "threads", None)
    if threads is None:
        return None
    if int(threads) <= 0:
        raise SystemExit("--threads must be a positive integer")
    return configure_threads(threads)


def _cgroup_limit_bytes() -> int | None:
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            text = open(path).read().strip()
        except OSError:
            continue
        if text.isdigit() and int(text) < (1 << 60):
            return int(text)
    return None


def _available_bytes() -> int | None:
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    # macOS and other systems without /proc: psutil reads the same quantity.
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:  # pragma: no cover - psutil missing or unsupported
        return None


def memory_budget(requested_gib: float | None = None) -> int:
    """Bytes a command may use: the request, capped by the cgroup limit and 90% of available memory."""
    limits = [value for value in (_cgroup_limit_bytes(), _available_bytes()) if value is not None]
    ceiling = int(0.9 * min(limits)) if limits else None
    if requested_gib is None:
        return ceiling if ceiling is not None else 8 << 30
    requested = int(float(requested_gib) * (1 << 30))
    return requested if ceiling is None else min(requested, ceiling)
