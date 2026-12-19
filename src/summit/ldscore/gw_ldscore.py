# gw_ldscore.py
from .. import utils
import math
import numpy as np
import pandas as pd
from bed_reader import open_bed
from tqdm import tqdm
import sys, shutil
import gc
import gzip
import os, psutil
import ctypes
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Mapping
from pathlib import Path
import time
try:
    from .. import gwldcore
except Exception:
    import gwldcore

from contextlib import contextmanager, nullcontext
from threadpoolctl import threadpool_limits

from .._early_numa import attest_numa_policy_request

from .genotype_source import (
    PgenBlockReader,
    check_bed_size,
    read_fam_sample_ids,
    read_psam_sample_ids,
    read_pvar_variants,
    read_aligned_annotations,
    resolve_genotype_input,
    validate_variant_metadata,
)


_CPU_PLACEMENT_SCHEMA = "summit.openmp_placement_attestation.v1"
_CPU_PLACEMENT_KEYS = {
    "schema",
    "schema_version",
    "verified",
    "immutable",
    "requested_threads",
    "expected_cpu_ids",
    "omp_dynamic",
    "omp_thread_limit",
    "omp_max_active_levels",
    "omp_proc_bind",
    "omp_binding_active",
    "omp_num_places",
    "effective_openmp_capacity",
    "place_cpu_ids",
    "team_size",
    "exact_singleton_places",
    "exact_team_coverage",
    "workers",
    "vendor_calls",
}
_CPU_PLACEMENT_WORKER_KEYS = {
    "thread_num",
    "place_num",
    "place_cpu_ids",
    "sched_affinity_cpu_ids",
    "current_cpu",
    "verified",
}


def _is_builtin_int(value) -> bool:
    return type(value) is int


def _validate_cpu_placement_attestation(
    raw: Mapping,
    *,
    expected_cpu_ids=None,
    expected_threads: int | None = None,
) -> dict:
    """Validate the exact native singleton-place OpenMP attestation."""
    if not isinstance(raw, Mapping):
        raise RuntimeError("CPU placement attestation is not a mapping.")
    record = dict(raw)
    if set(record) != _CPU_PLACEMENT_KEYS:
        raise RuntimeError("CPU placement attestation has a noncanonical key set.")
    cpu_ids = record.get("expected_cpu_ids")
    if (
        not isinstance(cpu_ids, list)
        or not cpu_ids
        or any(not _is_builtin_int(cpu) or cpu < 0 for cpu in cpu_ids)
        or cpu_ids != sorted(set(cpu_ids))
    ):
        raise RuntimeError("CPU placement attestation has invalid expected CPU IDs.")
    if expected_cpu_ids is not None:
        expected_cpu_list = list(expected_cpu_ids)
        if (
            not expected_cpu_list
            or any(
                not _is_builtin_int(cpu) or cpu < 0 for cpu in expected_cpu_list
            )
            or expected_cpu_list != sorted(set(expected_cpu_list))
            or cpu_ids != expected_cpu_list
        ):
            raise RuntimeError(
                "CPU placement attestation disagrees with the caller CPU contract."
            )
    threads = record.get("requested_threads")
    if not _is_builtin_int(threads) or threads <= 0:
        raise RuntimeError("CPU placement attestation has an invalid thread count.")
    if expected_threads is not None and (
        not _is_builtin_int(expected_threads)
        or expected_threads <= 0
        or threads != expected_threads
    ):
        raise RuntimeError("CPU placement attestation disagrees with the requested threads.")
    if threads != len(cpu_ids):
        raise RuntimeError("CPU placement thread count differs from its CPU list.")
    expected_places = [[cpu] for cpu in cpu_ids]
    place_cpu_ids = record.get("place_cpu_ids")
    workers = record.get("workers")
    integer_fields = {
        "schema_version": 1,
        "omp_thread_limit": threads,
        "omp_max_active_levels": 1,
        "omp_num_places": threads,
        "effective_openmp_capacity": threads,
        "team_size": threads,
        "vendor_calls": 0,
    }
    if (
        record.get("schema") != _CPU_PLACEMENT_SCHEMA
        or any(
            not _is_builtin_int(record.get(key)) or record.get(key) != expected
            for key, expected in integer_fields.items()
        )
        or record.get("verified") is not True
        or record.get("immutable") is not True
        or record.get("omp_dynamic") is not False
        or record.get("omp_proc_bind") != "spread"
        or record.get("omp_binding_active") is not True
        or not isinstance(place_cpu_ids, list)
        or len(place_cpu_ids) != threads
        or any(
            not isinstance(place, list)
            or len(place) != 1
            or not _is_builtin_int(place[0])
            for place in place_cpu_ids
        )
        or place_cpu_ids != expected_places
        or record.get("exact_singleton_places") is not True
        or record.get("exact_team_coverage") is not True
        or not isinstance(workers, list)
        or len(workers) != threads
    ):
        raise RuntimeError("CPU placement attestation is incomplete or noncanonical.")
    for thread_num, (cpu, worker) in enumerate(zip(cpu_ids, workers, strict=True)):
        worker_place_cpu_ids = (
            worker.get("place_cpu_ids") if isinstance(worker, Mapping) else None
        )
        worker_affinity_cpu_ids = (
            worker.get("sched_affinity_cpu_ids")
            if isinstance(worker, Mapping) else None
        )
        if not isinstance(worker, Mapping) or (
            set(worker) != _CPU_PLACEMENT_WORKER_KEYS
            or not _is_builtin_int(worker.get("thread_num"))
            or worker.get("thread_num") != thread_num
            or not _is_builtin_int(worker.get("place_num"))
            or worker.get("place_num") != thread_num
            or not isinstance(worker_place_cpu_ids, list)
            or len(worker_place_cpu_ids) != 1
            or not _is_builtin_int(worker_place_cpu_ids[0])
            or worker_place_cpu_ids != [cpu]
            or not isinstance(worker_affinity_cpu_ids, list)
            or len(worker_affinity_cpu_ids) != 1
            or not _is_builtin_int(worker_affinity_cpu_ids[0])
            or worker_affinity_cpu_ids != [cpu]
            or not _is_builtin_int(worker.get("current_cpu"))
            or worker.get("current_cpu") != cpu
            or worker.get("verified") is not True
        ):
            raise RuntimeError(
                "CPU placement worker evidence is incomplete or noncanonical."
            )
    return record


def _validate_openmp_placement_build_contract(
    raw: Mapping, placement: Mapping
) -> dict:
    """Require the exact native API/build contract behind an attestation."""
    if not isinstance(raw, Mapping):
        raise RuntimeError("Native OpenMP placement build information is not a mapping.")
    build_info = dict(raw)
    placement_record = _validate_cpu_placement_attestation(placement)
    build_evidence_raw = build_info.get("openmp_placement_contract_evidence")
    build_evidence = (
        _validate_cpu_placement_attestation(build_evidence_raw)
        if isinstance(build_evidence_raw, Mapping)
        else None
    )
    required_strings = {
        "backend_version": "1.9",
        "openmp_effective_capacity_policy": (
            "bound_places_else_sched_affinity_v1"
        ),
        "openmp_placement_contract_schema": _CPU_PLACEMENT_SCHEMA,
    }
    blas_vendor = build_info.get("blas_vendor")
    threading_layer = build_info.get("blas_runtime_threading_layer")
    if blas_vendor == "BLIS":
        threading_contract_valid = (
            type(threading_layer) is str
            and threading_layer == "pthreads"
            and build_info.get("blas_runtime_worker_affinity_policy")
            == "inherit_authenticated_selected_cpu_set_per_call"
        )
    else:
        # The compatibility OpenBLAS placement contract still requires its
        # existing OpenMP runtime.  Accepted private BLIS deliberately uses
        # pthread workers so vendor execution is independent of libgomp.
        threading_contract_valid = (
            type(threading_layer) is str and threading_layer == "openmp"
        )
    if (
        not _is_builtin_int(build_info.get("api_version"))
        or build_info.get("api_version") != 9
        or any(build_info.get(key) != value for key, value in required_strings.items())
        or not threading_contract_valid
        or build_info.get("openmp_placement_contract_supported") is not True
        or build_info.get("openmp_placement_contract_configured") is not True
        or build_info.get("openmp_placement_contract_immutable") is not True
        or not _is_builtin_int(build_info.get("openmp_placement_probe_vendor_calls"))
        or build_info.get("openmp_placement_probe_vendor_calls") != 0
        or build_evidence != placement_record
    ):
        raise RuntimeError("Native OpenMP placement build contract is noncanonical.")
    return build_info


def _validated_thread_capacity(cfg: Mapping, caller_affinity_capacity: int) -> int:
    """Permit a placement capacity only for an authenticated native record."""
    caller_capacity = max(1, int(caller_affinity_capacity))
    record = cfg.get("_gxe_cpu_placement")
    complete = cfg.get("_gxe_cpu_placement_complete")
    authenticated = cfg.get("_gxe_group_worker_authenticated")
    if record is None:
        if (
            (complete is not None and complete is not False)
            or (authenticated is not None and authenticated is not False)
        ):
            raise RuntimeError("Authenticated group worker lacks CPU placement evidence.")
        return caller_capacity
    if complete is not True or authenticated is not True:
        raise RuntimeError(
            "CPU placement capacity requires an authenticated complete group-worker contract."
        )
    expected_cpu_ids = cfg.get("_gxe_worker_cpu_ids")
    if (
        not isinstance(expected_cpu_ids, (tuple, list))
        or not expected_cpu_ids
        or any(not _is_builtin_int(cpu) or cpu < 0 for cpu in expected_cpu_ids)
    ):
        raise RuntimeError("Authenticated group worker lacks its expected CPU list.")
    expected_threads = cfg.get("num_threads")
    if not _is_builtin_int(expected_threads) or expected_threads <= 0:
        raise RuntimeError("Authenticated group worker lacks its expected thread count.")
    attestation = _validate_cpu_placement_attestation(
        record,
        expected_cpu_ids=expected_cpu_ids,
        expected_threads=expected_threads,
    )
    return int(attestation["effective_openmp_capacity"])


def _parse_device_str(s: str) -> tuple[str, int | None]:
    from ..cli_options import parse_device

    return parse_device(s)


def _pick_cuda_index_auto(gcu):
    gpus = gcu.list_gpus()
    if not gpus:
        raise RuntimeError("CUDA requested but no GPUs are visible.")
    best = max(gpus, key=lambda d: int(d["free_bytes"]))
    return int(best["id"]), int(best["free_bytes"]), int(best["total_bytes"])


def _parse_cpu_list(text: str) -> set[int]:
    cpus = set()
    for part in str(text).strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            left, right = part.split("-", 1)
            cpus.update(range(int(left), int(right) + 1))
        else:
            cpus.add(int(part))
    return cpus


def numa_node_cpus(nodes: str, root: str = "/sys/devices/system/node") -> set[int] | None:
    """CPUs of the NUMA nodes named by `nodes` ('all' or a list such as '1,3-4'), read from sysfs; None if unknown."""
    try:
        present = sorted(int(name[4:]) for name in os.listdir(root) if name.startswith("node") and name[4:].isdigit())
    except OSError:
        return None
    text = str(nodes).strip().lower()
    wanted = present if text == "all" else sorted(_parse_cpu_list(text))
    cpus = set()
    for node in wanted:
        try:
            with open(os.path.join(root, f"node{node}", "cpulist")) as handle:
                cpus |= _parse_cpu_list(handle.read())
        except OSError:
            return None
    return cpus


def numa_node_count(root: str = "/sys/devices/system/node") -> int:
    """Number of NUMA nodes listed in sysfs; 0 when sysfs does not describe any (other systems, or no NUMA support)."""
    try:
        return sum(1 for name in os.listdir(root) if name.startswith("node") and name[4:].isdigit())
    except OSError:
        return 0


def summit_command_is_main() -> bool:
    """True when the program running is SUMMIT's own command (the summit script, ``python -m summit...`` or an
    internal worker), so that re-executing it under numactl reruns only that command. A Python session, notebook,
    test runner or user script that calls SUMMIT is not re-executed: replacing it would rerun the caller's own code
    and discard its state."""
    main = sys.modules.get("__main__")
    name = getattr(getattr(main, "__spec__", None), "name", None) or ""
    if name == "summit" or name.startswith("summit."):
        return True
    program = os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else ""
    stem = program[:-4] if program.lower().endswith(".exe") else program
    return stem == "summit"


def cpunodebind_would_widen(nodes: str, inherited: set[int] | None = None, node_cpus: set[int] | None = None) -> bool:
    """Binding to the CPUs of `nodes` replaces the inherited affinity mask. It must not add CPUs the caller left out
    (a taskset or scheduler mask that excludes some cores), so it is skipped whenever it would."""
    if inherited is None:
        try:
            inherited = set(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            return True
    if node_cpus is None:
        node_cpus = numa_node_cpus(nodes)
    if node_cpus is None:
        return True
    return not node_cpus <= set(inherited)


def apply_env(cfg: dict) -> int:
    import os, sys, shutil, ctypes

    if cfg.get("_runtime_preconfigured"):
        preconfigured_numa_mode = cfg.get("numa_mode")
        if str(preconfigured_numa_mode).strip().lower() == "membind":
            preconfigured_numa_nodes = str(cfg.get("numa_nodes", "all"))
            if not attest_numa_policy_request(
                preconfigured_numa_mode, preconfigured_numa_nodes
            ):
                raise RuntimeError(
                    "Preconfigured NUMA membind lacks a verified "
                    "pre-numeric-import in-process attestation."
                )
        try:
            caller_capacity = max(1, len(os.sched_getaffinity(0)))
        except (AttributeError, OSError):
            caller_capacity = max(1, os.cpu_count() or 1)
        validated_capacity = _validated_thread_capacity(cfg, caller_capacity)
        observed = cfg.get("_actual_runtime_threads")
        if observed is not None:
            observed_threads = max(1, int(observed))
            if (
                cfg.get("_gxe_group_worker_authenticated") is True
                and observed_threads != validated_capacity
            ):
                raise RuntimeError(
                    "Preconfigured runtime threads disagree with verified OpenMP capacity."
                )
            return observed_threads
        requested = cfg.get("num_threads")
        if requested is not None:
            requested_threads = max(1, int(requested))
            if (
                cfg.get("_gxe_group_worker_authenticated") is True
                and requested_threads > validated_capacity
            ):
                raise RuntimeError(
                    "Requested runtime threads exceed verified OpenMP capacity."
                )
            return requested_threads
        return validated_capacity

    def maybe_wrap_with_numactl(mode: str | None, nodes: str = "all") -> None:
        if not mode or os.name != "posix":
            return
        if os.environ.get("SUMMIT_NUMACTL_WRAPPED") == "1":
            return
        exe = shutil.which("numactl")
        if not exe:
            return
        # With one NUMA node every policy is a no-op, so the command is not re-executed. A caller that is not
        # SUMMIT's own command keeps its process; the libnuma route below then applies the policy in place.
        if numa_node_count() < 2 or not summit_command_is_main():
            return
        flag = {
            "interleave":  "--interleave",
            "membind":     "--membind",
            "cpunodebind": "--cpunodebind",
            "preferred":   "--preferred",
        }.get(str(mode).lower())
        if not flag:
            return
        if flag == "--cpunodebind" and cpunodebind_would_widen(nodes):
            sys.stderr.write(
                f"[numa] --numa-mode cpunodebind on nodes {nodes} would add CPUs outside this process's CPU mask; "
                "the mask is kept and no CPU binding is applied.\n"
            )
            return
        if sys.argv and sys.argv[0] in {"-c", "-"}:
            # The code supplied to `python -c` or standard input is not
            # present in sys.argv, so its invocation cannot be reconstructed.
            return

        # Preserve the original interpreter flags whenever Python exposes
        # them. In particular, dropping ``-S`` here can make a clean installed
        # SUMMIT invocation resolve a different site-packages checkout after
        # the NUMA re-exec. ``sys.argv`` alone cannot distinguish ``-m`` from a
        # directly executed module file and omits interpreter flags entirely.
        original_argv = getattr(sys, "orig_argv", None)
        if isinstance(original_argv, list) and original_argv:
            # orig_argv[0] may be a PATH-resolved spelling such as ``python``
            # rather than sys.executable. Replace only that first element and
            # retain every original interpreter switch and invocation token.
            python_args = [sys.executable, *original_argv[1:]]
        else:
            # Python <3.10 has no sys.orig_argv. Retain the isolation flags
            # that affect import resolution and bytecode identity, then use
            # the existing module-aware reconstruction.
            python_args = [sys.executable]
            if bool(getattr(sys.flags, "isolated", 0)):
                python_args.append("-I")
            else:
                if bool(getattr(sys.flags, "ignore_environment", 0)):
                    python_args.append("-E")
                if bool(getattr(sys.flags, "no_user_site", 0)):
                    python_args.append("-s")
            if bool(getattr(sys.flags, "no_site", 0)):
                python_args.append("-S")
            if bool(getattr(sys.flags, "dont_write_bytecode", 0)):
                python_args.append("-B")
            if bool(getattr(sys.flags, "safe_path", 0)):
                python_args.append("-P")
            optimize = int(getattr(sys.flags, "optimize", 0))
            if optimize > 0:
                python_args.append("-" + "O" * min(optimize, 2))

            # With `python -m package.module`, sys.argv[0] is the resolved
            # module filename rather than the original `-m` invocation.
            main_spec = getattr(sys.modules.get("__main__"), "__spec__", None)
            main_module = getattr(main_spec, "name", None)
            if isinstance(main_module, str) and main_module:
                python_args.extend(["-m", main_module, *sys.argv[1:]])
            else:
                python_args.extend(sys.argv)

        os.environ["SUMMIT_NUMACTL_WRAPPED"] = "1"
        args = [exe, f"{flag}={nodes}", *python_args]
        os.execv(exe, args)

    def maybe_apply_numa_with_libnuma(mode: str | None, nodes: str = "all") -> None:
        """Apply the requested policy when the numactl executable is absent."""
        if (
            not mode
            or os.name != "posix"
            or os.environ.get("SUMMIT_NUMACTL_WRAPPED") == "1"
        ):
            return
        try:
            library = ctypes.CDLL("libnuma.so.1", use_errno=True)
        except OSError:
            return
        library.numa_available.restype = ctypes.c_int
        if library.numa_available() < 0:
            return
        library.numa_max_node.restype = ctypes.c_int
        maximum_node = int(library.numa_max_node())

        def parse_nodes(value: str) -> list[int]:
            text = str(value).strip().lower()
            if text == "all":
                return list(range(maximum_node + 1))
            parsed = set()
            for part in text.split(","):
                part = part.strip()
                if not part:
                    raise ValueError("NUMA node list contains an empty component.")
                if "-" in part:
                    left, right = part.split("-", 1)
                    start, stop = int(left), int(right)
                    if stop < start:
                        raise ValueError("NUMA node range is reversed.")
                    parsed.update(range(start, stop + 1))
                else:
                    parsed.add(int(part))
            result = sorted(parsed)
            if not result or result[0] < 0 or result[-1] > maximum_node:
                raise ValueError(
                    f"NUMA nodes must lie in [0, {maximum_node}]; got {value!r}."
                )
            return result

        selected = parse_nodes(nodes)
        normalized_mode = str(mode).lower()
        ctypes.set_errno(0)
        if normalized_mode == "preferred":
            if len(selected) != 1:
                raise ValueError("The preferred NUMA policy requires exactly one node.")
            library.numa_set_preferred.argtypes = [ctypes.c_int]
            library.numa_set_preferred(selected[0])
        else:
            library.numa_allocate_nodemask.restype = ctypes.c_void_p
            library.numa_bitmask_setbit.argtypes = [ctypes.c_void_p, ctypes.c_uint]
            library.numa_bitmask_free.argtypes = [ctypes.c_void_p]
            mask = library.numa_allocate_nodemask()
            if not mask:
                raise MemoryError("libnuma could not allocate a node mask.")
            try:
                for node in selected:
                    library.numa_bitmask_setbit(mask, node)
                if normalized_mode == "interleave":
                    library.numa_set_interleave_mask.argtypes = [ctypes.c_void_p]
                    library.numa_set_interleave_mask(mask)
                elif normalized_mode == "membind":
                    library.numa_set_membind.argtypes = [ctypes.c_void_p]
                    library.numa_set_membind(mask)
                elif normalized_mode == "cpunodebind":
                    if cpunodebind_would_widen(",".join(str(node) for node in selected)):
                        sys.stderr.write(
                            f"[numa] --numa-mode cpunodebind on nodes {nodes} would add CPUs outside this process's "
                            "CPU mask; the mask is kept and no CPU binding is applied.\n"
                        )
                        return
                    library.numa_run_on_node_mask.argtypes = [ctypes.c_void_p]
                    library.numa_run_on_node_mask.restype = ctypes.c_int
                    if library.numa_run_on_node_mask(mask) != 0:
                        error = ctypes.get_errno()
                        raise OSError(error, os.strerror(error))
                else:
                    return
            finally:
                library.numa_bitmask_free(mask)
        error = ctypes.get_errno()
        if error:
            raise OSError(error, os.strerror(error))
        os.environ["SUMMIT_NUMA_POLICY_APPLIED"] = (
            f"libnuma:{normalized_mode}:{','.join(str(node) for node in selected)}"
        )

    def _cpu_set_allowed():
        try:
            return set(os.sched_getaffinity(0))
        except Exception:
            return set(range(os.cpu_count() or 1))

    def _cpu_count_affinity() -> int:
        return len(_cpu_set_allowed())

    def _detect_blas_threads_fallback() -> int:
        for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            v = os.environ.get(k)
            if v and v.isdigit():
                return max(1, int(v))
        return _cpu_count_affinity()

    def _detect_blas_threads() -> int:
        try:
            from threadpoolctl import threadpool_info  # type: ignore
            tot = 0
            for lib in threadpool_info():
                api = str(lib.get("internal_api", "")).lower()
                path = str(lib.get("filepath", "")).lower()
                if any(k in api for k in ("openblas", "mkl", "blis", "accelerate")) or \
                   any(k in path for k in ("openblas", "mkl", "blis", "veclib", "accelerate")):
                    tot += int(lib.get("num_threads", 0))
            return tot if tot > 0 else _detect_blas_threads_fallback()
        except Exception:
            return _detect_blas_threads_fallback()

    numa_mode = cfg.get("numa_mode")
    numa_nodes = str(cfg.get("numa_nodes", "all"))
    early_numa_attested = attest_numa_policy_request(numa_mode, numa_nodes)
    if not early_numa_attested:
        if str(numa_mode).strip().lower() == "membind":
            raise RuntimeError(
                "NUMA membind was requested without a verified pre-numeric-import "
                "in-process attestation."
            )
        maybe_wrap_with_numactl(mode=numa_mode, nodes=numa_nodes)
        maybe_apply_numa_with_libnuma(mode=numa_mode, nodes=numa_nodes)

    n_aff = _cpu_count_affinity()
    validated_capacity = _validated_thread_capacity(cfg, n_aff)
    if cfg.get("num_threads") is not None:
        requested_threads = max(1, int(cfg["num_threads"]))
        if (
            cfg.get("_gxe_group_worker_authenticated") is True
            and requested_threads > validated_capacity
        ):
            raise RuntimeError(
                "Requested runtime threads exceed verified OpenMP capacity."
            )
        n_threads = max(1, min(requested_threads, validated_capacity))
    else:
        n_threads = max(1, validated_capacity)

    # Genotype decoding stays within the compute thread count (--num-threads, else the CPUs the process may use).
    if "decode_threads" in cfg and cfg["decode_threads"] is not None:
        dec = max(1, min(int(cfg["decode_threads"]), n_threads))
    else:
        dec = min(max(1, int(cfg.get("decode_threads_cap", 16))), n_threads)

    decode_mem_cap_mb = int(cfg.get("decode_mem_cap_mb", 2048))
    if decode_mem_cap_mb < 64:
        decode_mem_cap_mb = 64
    os.environ["SUMMIT_DECODE_THREADS"] = str(dec)
    os.environ["SUMMIT_DECODE_MEM_CAP_MB"] = str(decode_mem_cap_mb)

    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["OMP_DYNAMIC"] = "FALSE"
    # The private OpenBLAS build is NO_AFFINITY. Preserve the process cpuset
    # and let the scheduler place its fixed team inside that cpuset; libgomp's
    # early OMP_PROC_BIND initialization can otherwise narrow the main
    # thread's visible affinity to a single place before native validation.
    os.environ.setdefault("OMP_PROC_BIND", str(cfg.get("omp_proc_bind", "FALSE")))
    if os.environ["OMP_PROC_BIND"].strip().upper() not in {"FALSE", "0", "OFF"}:
        os.environ.setdefault("OMP_PLACES", str(cfg.get("omp_places", "cores")))
    os.environ.setdefault("KMP_BLOCKTIME", str(cfg.get("kmp_blocktime", 0)))
    os.environ.setdefault("MKL_ENABLE_INSTRUCTIONS", "AVX512")

    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = str(n_threads)
    os.environ["OPENBLAS_DYNAMIC"] = "0"
    os.environ["MKL_DYNAMIC"] = "FALSE"

    if not cfg.get("_runtime_threadpool_capped"):
        try:
            import mkl  # type: ignore
            mkl.set_num_threads(n_threads)
        except Exception:
            pass

        try:
            for soname in ("libopenblas.so", "libopenblas.so.0", "libopenblas64_.so", "libopenblas64_.so.0"):
                try:
                    lib = ctypes.CDLL(soname)
                    for sym in ("openblas_set_num_threads", "openblas_set_num_threads64_"):
                        try:
                            getattr(lib, sym)(int(n_threads))
                            break
                        except AttributeError:
                            continue
                    break
                except OSError:
                    continue
        except Exception:
            pass

    actual = _detect_blas_threads()
    os.environ["SUMMIT_BLAS_THREADS"] = str(actual)

    if cfg.get("q_panel") is not None:
        os.environ["SUMMIT_P2_QPANEL"] = str(int(cfg["q_panel"]))
    else:
        os.environ.pop("SUMMIT_P2_QPANEL", None)

    if cfg.get("reduce_blk") is not None:
        os.environ["SUMMIT_P2_IBLK"] = str(int(cfg["reduce_blk"]))
    else:
        os.environ.pop("SUMMIT_P2_IBLK", None)

    if cfg.get("reduce_threads") is not None:
        os.environ["SUMMIT_P2_REDUCE_THREADS"] = str(int(cfg["reduce_threads"]))
    else:
        os.environ.pop("SUMMIT_P2_REDUCE_THREADS", None)

    sockets = cfg.get("sockets")
    if sockets is not None:
        os.environ["SUMMIT_SOCKETS"] = str(int(sockets))

    if cfg.get("malloc_arena_max") is not None:
        os.environ["MALLOC_ARENA_MAX"] = str(int(cfg["malloc_arena_max"]))
    if cfg.get("malloc_trim_threshold") is not None:
        os.environ["MALLOC_TRIM_THRESHOLD_"] = str(int(cfg["malloc_trim_threshold"]))
    if cfg.get("malloc_mmap_threshold") is not None:
        os.environ["MALLOC_MMAP_THRESHOLD_"] = str(int(cfg["malloc_mmap_threshold"]))

    return actual


def _resolve_mailman_selection(use_mailman, *, nvecs: int, impute_method: str):
    if isinstance(use_mailman, str):
        requested = use_mailman.strip().lower()
        if requested == "auto":
            mode = "auto"
            selected = int(nvecs) <= 10
        elif requested in {"true", "1", "yes", "y", "on"}:
            mode = "explicit"
            selected = True
        elif requested in {"false", "0", "no", "n", "off"}:
            mode = "explicit"
            selected = False
        else:
            raise ValueError("use_mailman must be true, false, or 'auto'.")
    else:
        mode = "explicit"
        selected = bool(use_mailman)
    if str(impute_method).strip().lower() != "hwe":
        selected = False
    return selected, mode


def _bounded_vtile_sizes(nvecs: int, vmax: int, granularity: int = 64) -> list[int]:
    """Partition probes without allowing alignment to exceed the memory ceiling."""
    nvecs = int(nvecs)
    vmax = int(vmax)
    granularity = int(granularity)
    if nvecs <= 0 or vmax <= 0 or granularity <= 0:
        raise ValueError("nvecs, vmax, and granularity must be positive integers.")
    width = min(nvecs, vmax)
    if width >= granularity:
        width = max(granularity, (width // granularity) * granularity)
    return [min(width, nvecs - start) for start in range(0, nvecs, width)]


def _set_openmp_threads_runtime(n: int) -> None:
    n = max(1, int(n))
    os.environ["OMP_NUM_THREADS"] = str(n)
    os.environ["OMP_DYNAMIC"] = "FALSE"
    try:
        gwldcore.set_num_threads(n)
    except Exception:
        pass


def _get_openmp_threads_runtime() -> int | None:
    try:
        return int(gwldcore.get_max_threads())
    except Exception:
        v = os.environ.get("OMP_NUM_THREADS")
        return int(v) if (v and v.isdigit()) else None


def _set_blas_env_vars(n: int) -> None:
    n = max(1, int(n))
    os.environ["OPENBLAS_NUM_THREADS"] = str(n)
    os.environ["OPENBLAS_DYNAMIC"] = "0"
    os.environ["MKL_NUM_THREADS"] = str(n)
    os.environ["MKL_DYNAMIC"] = "FALSE"
    os.environ["BLIS_NUM_THREADS"] = str(n)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(n)


def _set_blas_threads_runtime(n: int) -> None:
    n = max(1, int(n))
    _set_blas_env_vars(n)
    try:
        import mkl  # type: ignore
        mkl.set_num_threads(n)
    except Exception:
        pass
    try:
        for soname in ("libopenblas.so", "libopenblas.so.0", "libopenblas64_.so", "libopenblas64_.so.0"):
            try:
                lib = ctypes.CDLL(soname)
                for sym in ("openblas_set_num_threads", "openblas_set_num_threads64_"):
                    try:
                        getattr(lib, sym)(int(n))
                        break
                    except AttributeError:
                        continue
                break
            except OSError:
                continue
    except Exception:
        pass


@contextmanager
def set_parallelism(omp_threads: int | None = None, blas_threads: int | None = None):
    prev_env = {}
    for key in (
        "OMP_NUM_THREADS", "OMP_DYNAMIC",
        "OPENBLAS_NUM_THREADS", "OPENBLAS_DYNAMIC",
        "MKL_NUM_THREADS", "MKL_DYNAMIC",
        "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    ):
        prev_env[key] = os.environ.get(key)

    prev_omp = _get_openmp_threads_runtime() if omp_threads is not None else None
    b = None
    if omp_threads is not None:
        _set_openmp_threads_runtime(int(omp_threads))
    if blas_threads is not None:
        b = max(1, int(blas_threads))
        _set_blas_env_vars(b)
        if threadpool_limits is None:
            _set_blas_threads_runtime(b)

    ctl = threadpool_limits(limits=b, user_api="blas") if (b is not None and threadpool_limits is not None) else nullcontext()
    try:
        with ctl:
            yield
    finally:
        if prev_omp is not None and omp_threads is not None:
            _set_openmp_threads_runtime(prev_omp)
        for key, val in prev_env.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val


def _clear_phase1_native_scratch() -> None:
    try:
        gwldcore.clear_phase1_native_scratch()
    except AttributeError:
        pass


def _clear_phase2_native_scratch() -> None:
    try:
        gwldcore.clear_phase2_native_scratch()
    except AttributeError:
        pass


def _clear_gwld_native_scratch() -> None:
    try:
        gwldcore.clear_gwld_native_scratch()
        return
    except AttributeError:
        pass
    _clear_phase1_native_scratch()
    _clear_phase2_native_scratch()
    try:
        gwldcore.clear_gwld_genotype_scratch()
    except AttributeError:
        pass


def _round_up_to(x, gran):
    return int(((x + gran - 1) // gran) * gran)


def _build_balanced_vtiles(V, vmax, gran=64, max_tiles=4):
    vmax = max(gran, (vmax // gran) * gran)
    if vmax >= V:
        return [(0, V)]
    tiles = int(math.ceil(V / vmax))
    tiles = min(max_tiles, max(2, tiles))
    q, r = divmod(V, tiles)
    sizes = []
    for t in range(tiles):
        sz = q + (1 if t < r else 0)
        sz = min(vmax, _round_up_to(sz, gran))
        sizes.append(sz)

    total = sum(sizes)
    over = total - V
    t = len(sizes) - 1
    while over > 0 and t >= 0:
        bleed = min(over, sizes[t] - max(gran, q))
        bleed = (bleed // gran) * gran
        if bleed > 0:
            sizes[t] -= bleed
            over -= bleed
        t -= 1

    vtiles, v0 = [], 0
    for sz in sizes:
        if sz <= 0:
            continue
        if v0 + sz > V:
            sz = V - v0
        if sz <= 0:
            break
        vtiles.append((v0, sz))
        v0 += sz
    if v0 < V:
        vtiles.append((v0, V - v0))
    return vtiles


def _zero_colmajor_bin_runs(X: np.ndarray, zero_bins: np.ndarray, vcount: int) -> None:
    zero_bins = np.asarray(zero_bins, dtype=np.int64)
    if zero_bins.size == 0 or vcount <= 0:
        return
    start = prev = int(zero_bins[0])
    for k in zero_bins[1:]:
        k = int(k)
        if k == prev + 1:
            prev = k
            continue
        X[:, start * vcount:(prev + 1) * vcount].fill(0)
        start = prev = k
    X[:, start * vcount:(prev + 1) * vcount].fill(0)


def _mc_variance_from_probe_sums(
    probe_sum: np.ndarray,
    probe_sumsq: np.ndarray,
    nvecs: int,
    *,
    chunk_rows: int = 65536,
    return_info: bool = False,
    out: np.ndarray | None = None,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Estimate the MC variance of a probe mean from first/second sums.

    ``probe_sum`` and ``probe_sumsq`` contain ``sum_v Y_v`` and
    ``sum_v Y_v**2`` along their implicit probe dimension.  The returned
    quantity is ``sample_var(Y_v) / nvecs``.  Rows are reduced in chunks so an
    optional per-SNP diagnostic does not create additional full-size products.
    When ``out`` is supplied, it may alias ``probe_sumsq`` so the second-moment
    sufficient-statistic array is converted to variances in place.
    """
    first = np.asarray(probe_sum)
    second = np.asarray(probe_sumsq)
    if first.shape != second.shape:
        raise ValueError("probe_sum and probe_sumsq must have identical shapes")
    if first.ndim != 2:
        raise ValueError("probe_sum and probe_sumsq must be two-dimensional")
    v = int(nvecs)
    if v < 2:
        result = np.full(first.shape, np.nan, dtype=np.float64)
        info = {
            "n_roundoff_clipped": np.zeros(first.shape[1], dtype=np.int64),
            "n_numerical_failures": np.full(first.shape[1], first.shape[0], dtype=np.int64),
        }
        return (result, info) if return_info else result

    chunk_rows = max(1, int(chunk_rows))
    first_eps = (
        np.finfo(first.dtype).eps
        if np.issubdtype(first.dtype, np.floating)
        else np.finfo(np.float64).eps
    )
    if out is None:
        result = np.empty(first.shape, dtype=np.float64)
    else:
        result = np.asarray(out)
        if result.shape != first.shape or result.dtype != np.float64:
            raise ValueError("out must be a float64 array with the input shape")
        if not result.flags.writeable:
            raise ValueError("out must be writeable")
    n_roundoff = np.zeros(first.shape[1], dtype=np.int64)
    n_fail = np.zeros(first.shape[1], dtype=np.int64)
    denom = float(v * (v - 1))
    for start in range(0, first.shape[0], chunk_rows):
        end = min(first.shape[0], start + chunk_rows)
        f = np.asarray(first[start:end], dtype=np.float64)
        s = np.asarray(second[start:end], dtype=np.float64)
        correction = (f * f) / float(v)
        centered = s - correction
        scale = np.maximum.reduce([np.abs(s), np.abs(correction), np.ones_like(s)])
        tolerance = 512.0 * first_eps * scale
        finite = np.isfinite(centered) & np.isfinite(tolerance)
        tiny = finite & (centered < 0.0) & (centered >= -tolerance)
        bad = (~finite) | (centered < -tolerance)
        n_roundoff += np.count_nonzero(tiny, axis=0)
        n_fail += np.count_nonzero(bad, axis=0)
        centered[tiny] = 0.0
        centered[bad] = np.nan
        result[start:end] = centered / denom
    info = {
        "n_roundoff_clipped": n_roundoff,
        "n_numerical_failures": n_fail,
    }
    return (result, info) if return_info else result


def _integrated_mc_variance_from_probe_sums(
    per_snp_probe_sum: np.ndarray,
    aggregate_probe_sumsq: np.ndarray,
    nvecs: int,
    *,
    chunk_rows: int = 65536,
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Sum the per-SNP MC variances without storing per-SNP second sums."""
    first = np.asarray(per_snp_probe_sum)
    second = np.asarray(aggregate_probe_sumsq, dtype=np.float64)
    if first.ndim != 2 or second.shape != (first.shape[1],):
        raise ValueError("aggregate MC sufficient-statistic shapes are inconsistent")
    v = int(nvecs)
    if v < 2:
        result = np.full(second.shape, np.nan, dtype=np.float64)
        info = {
            "n_roundoff_clipped": np.zeros(second.shape, dtype=np.int64),
            "n_numerical_failures": np.ones(second.shape, dtype=np.int64),
        }
        return (result, info) if return_info else result
    chunk_rows = max(1, int(chunk_rows))
    first_sq_sum = np.zeros(first.shape[1], dtype=np.float64)
    for start in range(0, first.shape[0], chunk_rows):
        block = np.asarray(
            first[start:min(first.shape[0], start + chunk_rows)], dtype=np.float64
        )
        first_sq_sum += np.einsum("ij,ij->j", block, block, dtype=np.float64)
    centered_ss = second - first_sq_sum / float(v)
    scale = np.maximum.reduce(
        [np.abs(second), np.abs(first_sq_sum / float(v)), np.ones_like(second)]
    )
    first_eps = (
        np.finfo(first.dtype).eps
        if np.issubdtype(first.dtype, np.floating)
        else np.finfo(np.float64).eps
    )
    roundoff = 512.0 * first_eps * scale
    finite = np.isfinite(centered_ss) & np.isfinite(roundoff)
    tiny = finite & (centered_ss < 0.0) & (centered_ss >= -roundoff)
    bad = (~finite) | (centered_ss < -roundoff)
    centered_ss[tiny] = 0.0
    centered_ss[bad] = np.nan
    result = centered_ss / float(v * (v - 1))
    info = {
        "n_roundoff_clipped": tiny.astype(np.int64),
        "n_numerical_failures": bad.astype(np.int64),
    }
    return (result, info) if return_info else result


def _column_rms_chunked(values: np.ndarray, chunk_rows: int = 65536) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim != 2:
        raise ValueError("values must be two-dimensional")
    sumsq = np.zeros(values.shape[1], dtype=np.float64)
    for start in range(0, values.shape[0], max(1, int(chunk_rows))):
        block = np.asarray(
            values[start:min(values.shape[0], start + chunk_rows)], dtype=np.float64
        )
        sumsq += np.einsum("ij,ij->j", block, block, dtype=np.float64)
    return np.sqrt(sumsq / float(values.shape[0]))


def _orthonormal_covariate_basis(C64: np.ndarray):
    C64 = np.asarray(C64, dtype=np.float64)
    if C64.ndim != 2 or C64.shape[0] == 0 or C64.shape[1] == 0:
        raise ValueError("Covariate matrix must be non-empty.")

    gram = C64.T @ C64
    gram = (gram + gram.T) * 0.5
    evals, evecs = np.linalg.eigh(gram)
    if evals.size == 0:
        raise ValueError("Covariate matrix must contain at least one column.")

    lam_max = float(max(evals[-1], 0.0))
    tol = float(max(C64.shape) * np.finfo(np.float64).eps * lam_max) if lam_max > 0.0 else 0.0
    keep = evals > tol
    rank = int(np.count_nonzero(keep))
    if rank == 0:
        raise ValueError("After cleaning, covariates have numerical rank zero.")

    basis = evecs[:, keep] / np.sqrt(evals[keep])[None, :]
    Q = C64 @ basis

    # Remove roundoff from the Gram eigensolve without changing the selected
    # covariate column space.
    Q, _ = np.linalg.qr(Q, mode='reduced')
    return np.asfortranarray(Q), rank, tol, float(evals[0]), lam_max


def _bytes_human(n):
    if n is None:
        return "n/a"
    if n < 1024:
        return f"{n} B"
    for unit in ["KB", "MB", "GB", "TB", "PB"]:
        n /= 1024.0
        if n < 1024.0:
            return f"{n:,.2f} {unit}"
    return f"{n:,.2f} EB"


def _rss_snapshot(label, logger=None, include_children=True):
    rss = pss = None
    try:
        pid = os.getpid()
        with open(f"/proc/{pid}/smaps_rollup", "r") as f:
            for line in f:
                if line.startswith("Pss:"):
                    pss = int(line.split()[1]) * 1024
                elif line.startswith("Rss:"):
                    rss = int(line.split()[1]) * 1024
    except Exception:
        try:
            p = psutil.Process()
            rss = p.memory_info().rss
        except Exception:
            pass

    msg = f"[mem] {label}: RSS={_bytes_human(rss)}; PSS≈{_bytes_human(pss)}"
    if logger:
        try:
            logger._log(msg)
        except Exception:
            print(msg, file=sys.stderr, flush=True)
    else:
        print(msg, file=sys.stderr, flush=True)


def _canonical_bfile_prefix(x: str) -> str:
    s = str(x)
    for ext in (".bed", ".bim", ".fam"):
        if s.endswith(ext):
            return s[: -len(ext)]
    return s


def read_cov(
    cov_filename: str,
    fam_filename: str | None,
    std: bool = True,
    cov_impute_method: str = "ignore",
    one_hot_conversion: bool = False,
    categorical_threshold: int = 100,
    logger=None,
    verbose=False,
    sample_idx=None,
    ddof=1,
    sample_ids=None,
):
    if sample_ids is None:
        if fam_filename is None:
            raise ValueError("fam_filename or sample_ids must be provided.")
        fam = read_fam_sample_ids(fam_filename)
    else:
        fam = pd.DataFrame(sample_ids)[['FID', 'IID']].copy()
        fam[['FID', 'IID']] = fam[['FID', 'IID']].astype(str)
    cov = pd.read_csv(
        cov_filename,
        sep=r'\s+',
        dtype={'FID': str, 'IID': str},
        keep_default_na=False,
    )
    if not {'FID', 'IID'}.issubset(cov.columns):
        raise ValueError("Covariate file must contain FID and IID columns.")
    cov[['FID', 'IID']] = cov[['FID', 'IID']].astype(str)
    if cov.duplicated(subset=['FID', 'IID']).any():
        raise ValueError("Covariate file contains duplicate FID/IID rows.")

    merged = fam.merge(cov, on=['FID','IID'], how='left', indicator=True)
    n_missing_in_cov = (merged['_merge'] != 'both').sum()
    if n_missing_in_cov:
        raise ValueError(
            f"{n_missing_in_cov} genotype samples not found in covariate file "
            "(FID/IID mismatch)."
        )
    merged.drop(columns=['_merge'], inplace=True)

    if sample_idx is not None:
        sample_idx = np.asarray(sample_idx, dtype=int)
        merged = merged.iloc[sample_idx].reset_index(drop=True)

    df = merged.drop(columns=['FID','IID']).copy()
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    if one_hot_conversion:
        small = [c for c in df.columns if df[c].nunique() <= categorical_threshold]
        if small:
            df = pd.get_dummies(df, columns=small, drop_first=True)

    if cov_impute_method == "ignore":
        keep_mask = ~df.isna().any(axis=1)
        dropped = (~keep_mask).sum()
        if logger:
            logger._log(f"Dropping {dropped} samples due to missing covariates.")
        df = df.loc[keep_mask].reset_index(drop=True)
    else:
        df = df.apply(lambda s: s.fillna(s.mean()), axis=0)
        keep_mask = np.ones(len(df), dtype=bool)

    zvc = df.std(ddof=0) == 0
    if zvc.any():
        drop_cols = zvc.index[zvc].tolist()
        if logger:
            logger._log(f"Dropping {len(drop_cols)} constant covariates: {drop_cols[:10]}{'...' if len(drop_cols)>10 else ''}")
        df.drop(columns=drop_cols, inplace=True)

    if std and not df.empty:
        df = (df - df.mean()) / df.std(ddof=ddof)
        bad_cols = [c for c in df.columns if df[c].isna().all()]
        if bad_cols:
            if logger:
                logger._log(f"Dropping malformed covariate columns after standardization: {bad_cols}")
            df.drop(columns=bad_cols, inplace=True)

    if df.empty:
        raise ValueError("After cleaning, no usable covariates remain.")

    C64 = df.to_numpy(dtype=np.float64)
    C, cov_rank, rank_tol, min_eval, max_eval = _orthonormal_covariate_basis(C64)
    R = np.asfortranarray(C.T)

    km = np.flatnonzero(keep_mask.values) if isinstance(keep_mask, pd.Series) else np.flatnonzero(keep_mask)
    if sample_idx is not None:
        keep_idx_global = np.asarray(sample_idx, dtype=int)[km]
    else:
        keep_idx_global = km

    if logger:
        if cov_rank < C64.shape[1]:
            logger._log(
                f"Dropped {C64.shape[1] - cov_rank} linearly dependent covariate direction(s) "
                f"by Gram eigendecomposition (tol={rank_tol:.6e}, min_eval={min_eval:.6e}, max_eval={max_eval:.6e})."
            )
        logger._log(f"Read {cov_filename}: kept {C.shape[0]} samples, {C.shape[1]} effective covariates. C shape={C.shape}, R shape=({R.shape[0]},{R.shape[1]}).")

    return C, R, keep_idx_global


def write_gw_ldscore_table(outpath, snpdf, scores_df, *, snp_var=None, ld_rel=None):
    """Write `<outpath>.gw.ldscore.gz`: CHR SNP BP, V (when given), one column per annotation, and LD_REL_<column>
    (when given), tab-separated with six decimals. `snpdf` and `scores_df` share a row index."""
    parts = [snpdf]
    if snp_var is not None:
        parts.append(pd.DataFrame({"V": snp_var}))
    parts.append(scores_df)
    if ld_rel is not None:
        parts.append(pd.DataFrame(ld_rel, columns=[f"LD_REL_{c}" for c in scores_df.columns]))
    out_df = pd.concat(parts, axis=1)
    # gzip level 6: the same text as level 9 in about half the time, about 1% larger
    out_df.to_csv(f'{outpath}.gw.ldscore.gz', index=False, compression={'method': 'gzip', 'compresslevel': 6},
                  sep='\t', float_format='%.6f')
    return f'{outpath}.gw.ldscore.gz'


def write_gw_annotation_masses(outpath, masses):
    """Write `<outpath>.gw.M`, the annotation masses (one line, tab-separated)."""
    out_M = f"{outpath}.gw.M"
    with open(out_M, "w") as fout:
        fout.write("\t".join(f"{float(x):.10g}" for x in masses) + "\n")
    return out_M


class GenomewideLDScore:
    def __init__(self,
                bed_path,
                annot_path,
                out_path,
                log,
                rand_dist,
                low_level,
                covar_path=None,
                num_vecs=10,
                step_size=1000,
                seed=None,
                verbose=False,
                dtype='float32',
                num_threads: int | None = None,
                eps_var: float = 1e-10,
                rand_samp=None,
                ddof=1,
                target_xz_mem="auto",
                target_mem=None,
                device='cpu',
                use_tp32=False,
                correct_skew: bool = False,
                write_kmoments: bool = False,
                skip_kmoments=None,
                estimate_mc_noise: bool = True,
                write_ld_mc_var: bool = False,
                use_mailman: bool | str = "auto",
                impute_method: str = 'mean',
                snp_var_weights: bool = True,
                relative_pairs: str | None = None,
                kinship_col: str | None = None,
                kinship_min: float | None = None,
                pair_closure: bool = True):

        self.eps_var = float(eps_var)
        self.genotype_input = resolve_genotype_input(bed_path)
        self.genotype_format = self.genotype_input.format
        self.genotype_prefix = self.genotype_input.prefix
        self.bed_prefix = self.genotype_prefix if self.genotype_format == "bed" else None
        self.fam_path = self.genotype_input.sample_path if self.genotype_format == "bed" else None
        self.bim_path = self.genotype_input.variant_path if self.genotype_format == "bed" else None
        self.pgen_path = self.genotype_input.genotype_path if self.genotype_format == "pgen" else None
        self.pvar_path = self.genotype_input.variant_path if self.genotype_format == "pgen" else None
        self.psam_path = self.genotype_input.sample_path if self.genotype_format == "pgen" else None
        self._pgen_reader = None

        if self.genotype_format == "bed":
            self.G = open_bed(self.genotype_input.genotype_path)
            self.nsamp, self.nsnps = self.G.shape
            check_bed_size(self.genotype_input.genotype_path, self.nsamp, self.nsnps)
            self.sample_ids = read_fam_sample_ids(self.fam_path)
        else:
            self.G = None
            self.sample_ids = read_psam_sample_ids(self.psam_path)
            self.snplist = validate_variant_metadata(
                read_pvar_variants(self.pvar_path), source=f"PVAR '{self.pvar_path}'"
            )
            self.nsamp = int(len(self.sample_ids))
            self.nsnps = int(len(self.snplist))
        self.raw_nsamp = int(self.nsamp)
        self.nvecs = int(num_vecs)
        self.step_size = int(step_size)
        if self.nvecs <= 0:
            raise ValueError("num_vecs must be positive.")
        if self.step_size <= 0:
            raise ValueError("step_size must be positive.")
        self.log = log
        self.verbose = verbose
        gwldcore.set_verbose(bool(self.verbose))
        self.rand_dist = rand_dist
        self.ddof = int(ddof)
        if self.ddof != 1:
            raise ValueError(
                "Genome-wide LD estimation currently requires ddof=1. "
                "Its residual normalization, phase-2 scaling, and null subtraction "
                "are defined on N-1 (or N-p-1 after covariate projection)."
            )
        self.target_mem = target_mem
        requested_memory = target_xz_mem if target_mem is None else target_mem
        self.target_xz_mem, self.memory_budget = utils.resolve_memory_budget_gib(
            requested_memory
        )
        self.log._log(
            f"[memory] sketch budget={self.target_xz_mem:.3f} GiB "
            f"(mode={self.memory_budget['mode']})."
        )

        self._mu22_precomputed = None

        self.correct_skew = bool(correct_skew)
        if skip_kmoments is not None:
            write_kmoments = bool(write_kmoments) and not bool(skip_kmoments)
        self.write_kmoments = bool(write_kmoments)
        self.write_ld_mc_var = bool(write_ld_mc_var)
        self.estimate_mc_noise = bool(estimate_mc_noise) or self.write_ld_mc_var
        self.ld_mc_variance = None
        self.ld_mc_diagnostic = None
        self._ld_mc_numerical_info = None
        if self.nvecs < 2 and self.write_ld_mc_var:
            raise ValueError(
                "Per-SNP LD-score MC variance/CI requires at least two random vectors."
            )
        if self.nvecs < 2 and self.estimate_mc_noise:
            self.log._log(
                "[mc][warn] A Monte Carlo variance cannot be estimated from one "
                "random vector; omitting the default MC diagnostic."
            )
            self.estimate_mc_noise = False
        if self.genotype_format == "pgen":
            unsupported = []
            if str(impute_method).strip().lower() != "mean":
                unsupported.append("HWE imputation")
            if _parse_device_str(device)[0] != "cpu":
                unsupported.append("CUDA")
            if self.correct_skew:
                unsupported.append("finite-sample skew correction")
            if self.write_kmoments:
                unsupported.append("K-moment output")
            if unsupported:
                raise ValueError(
                    "PGEN dosage input currently supports dense CPU mean-imputation only; "
                    "unsupported option(s): " + ", ".join(unsupported) + "."
                )
        if self.correct_skew:
            self.log._log(f"[fs-corr] Fourth-moment correction enabled: {self.correct_skew}")
        if self.write_kmoments:
            self.log._log("[kmom] Higher-order GRM moment estimation enabled.")
        else:
            self.log._log("[kmom] Higher-order GRM moment estimation disabled.")
        if self.estimate_mc_noise:
            self.log._log(
                "[mc] Annotation-level integrated LD-score MC noise diagnostic enabled"
                + ("; per-SNP MC variances will also be written." if self.write_ld_mc_var else ".")
            )
        else:
            self.log._log("[mc] LD-score MC noise diagnostic disabled by request.")

        if seed is None:
            self.root_seed = int(np.random.SeedSequence().generate_state(1, dtype=np.uint64)[0])
            self.log._log(f"[seed] No seed provided; using generated root seed {self.root_seed}")
        else:
            self.root_seed = int(seed)

        self.impute_method = str(impute_method).strip().lower()
        if self.impute_method not in ("hwe", "mean"):
            raise ValueError("impute_method must be 'hwe' or 'mean'.")
        self.use_mailman, self.mailman_mode = _resolve_mailman_selection(
            use_mailman, nvecs=self.nvecs, impute_method=self.impute_method
        )
        self.impute_seed = int((np.uint64(self.root_seed) ^ np.uint64(0xA24BAED4963EE407)) & np.uint64(0xFFFFFFFFFFFFFFFF))
        if self.impute_method != "hwe" and self.use_mailman:
            self.log._log(
                "[mailman] Disabled because the existing Mailman implementation "
                "requires discrete HWE-imputed hard calls."
            )
        self.log._log(
            f"[mailman] mode={self.mailman_mode}, probes={self.nvecs}, "
            f"selected={'on' if self.use_mailman else 'off'}."
        )
        self.log._log(f"[impute] method={self.impute_method} (seed={self.impute_seed})")

        rng = np.random.default_rng(self.root_seed)

        explicit_threads = num_threads is not None and int(num_threads) > 0
        if explicit_threads:
            low_level["num_threads"] = int(num_threads)

        actual_blas_threads = apply_env(low_level)
        if explicit_threads:
            self.num_threads = int(num_threads)
        else:
            self.num_threads = max(1, int(actual_blas_threads))

        try:
            gwldcore.set_num_threads(self.num_threads)
            self.log._log(f"[gwldcore] OpenMP threads set to {self.num_threads}")
        except Exception as e:
            self.log._log(f"[gwldcore] set_num_threads failed (non-fatal): {e}")

        self.device_raw = device
        self.device_kind, self.device_index = _parse_device_str(device)
        self.dtype = np.float32 if dtype in (np.float32, 'float32', 'f4') else np.float64
        self.use_tp32 = bool(use_tp32)
        if self.use_tp32 and self.dtype is np.float64:
            self.log._log("[warn] --use-tp32 only affects float32; ignored for float64.")
            self.use_tp32 = False

        if self.device_kind == "cuda":
            try:
                import gwldcore_cuda as _gcu
                gpus = _gcu.list_gpus()
                if not gpus:
                    raise RuntimeError("CUDA requested but no GPUs are visible.")
                if self.device_index is None:
                    self.device_index = int(max(gpus, key=lambda d: int(d["free_bytes"]))["id"])
                else:
                    ids = {int(d["id"]) for d in gpus}
                    if self.device_index not in ids:
                        raise RuntimeError(f"Requested cuda:{self.device_index} not visible; available: {sorted(ids)}")
                self.use_cuda = True
                self.log._log(f"GPU backend enabled on cuda:{self.device_index} (TP32={'on' if self.use_tp32 else 'off'})")
            except Exception as e:
                self.use_cuda = False
                self.device_kind = "cpu"
                self.device_index = None
                self.log._log(f"[GPU] disabled: {e} (falling back to CPU)")
        else:
            self.use_cuda = False

        if self.use_cuda and (self.impute_method == "hwe" or self.use_mailman):
            self.log._log("[GPU] HWE-imputation / Mailman path is CPU-only; falling back to CPU.")
            self.use_cuda = False
            self.device_kind = "cpu"
            self.device_index = None

        self.device = "cpu" if self.device_kind == "cpu" else f"cuda:{self.device_index}"

        self.start_time = utils._get_time()
        self.log._log("Genome-wide LD score calculation started at: " + utils._get_timestr(self.start_time))

        base_idx = np.arange(self.nsamp, dtype=int)
        sel_idx = None
        if rand_samp is not None:
            if isinstance(rand_samp, (float, np.floating)):
                if not (0.0 < rand_samp <= 1.0):
                    raise ValueError("--rand-samp float must be in (0,1].")
                k = int(np.floor(rand_samp * self.nsamp))
                k = max(1, min(k, self.nsamp))
            else:
                k = int(rand_samp)
                if not (100 <= k <= self.nsamp):
                    raise ValueError("--rand-samp int must be in [100, N].")
            sel_idx = np.sort(rng.choice(base_idx, size=k, replace=False))
            self.log._log(f"Randomly subsampling individuals: {k}/{self.nsamp} ({k/self.nsamp:.1%})")

        if self.genotype_format == "bed":
            self._read_bim(self.bim_path)
        else:
            self.log._log(f"Reading {self.pvar_path} for variants")
            if len(self.snplist) != self.nsnps:
                raise ValueError("PGEN/PVAR variant count mismatch.")
        if annot_path is not None:
            self._read_annot(annot_path)
        else:
            self._read_annot(None)

        if covar_path is not None:
            C, R, keep_idx_global = read_cov(
                cov_filename=covar_path,
                fam_filename=self.fam_path,
                std=True,
                cov_impute_method="ignore",
                one_hot_conversion=False,
                categorical_threshold=100,
                logger=self.log,
                verbose=self.verbose,
                sample_idx=sel_idx if sel_idx is not None else None,
                ddof=self.ddof,
                sample_ids=self.sample_ids,
            )
            self.row_sel = np.asarray(keep_idx_global, dtype=int)
            self.C = np.asarray(C, dtype=self.dtype, order='F')
            self.cov_R = np.asarray(R, dtype=self.dtype, order='F')
            self.cov_gram = np.ascontiguousarray(
                (np.asarray(self.C, dtype=np.float64).T @ np.asarray(self.C, dtype=np.float64)).astype(self.dtype, copy=False)
            )
            self.nsamp = self.C.shape[0]
            self.log._log(f"Final sample count after covariate filtering/subsample: {self.nsamp}")
        else:
            self.row_sel = sel_idx if sel_idx is not None else None
            self.C = None
            self.cov_R = None
            self.cov_gram = None
            if self.row_sel is not None:
                self.nsamp = len(self.row_sel)
                self.log._log(f"No covariates. Using random subsample: {self.nsamp} individuals.")
            else:
                self.log._log("No covariates and no subsampling: using all individuals.")

        self.p_eff = self.C.shape[1] if self.C is not None else 0
        self.N_eff = self.nsamp - self.p_eff
        if self.N_eff <= 1:
            raise ValueError(f"N_eff={self.N_eff} is too small after projection.")

        # SNP-variance weights: V_j = 1 - adjusted R2 of SNP j on the covariates, (||P x_j||^2 / ||x_j||^2)(N - 1) /
        # (N - p - 1), which is 1 for a SNP the covariates explain no better than chance. Re-standardized projected
        # genotypes have squared norm N - p - 1, so P x_j = x~_j sqrt(V_j) on the N - 1 scale of the unadjusted
        # standardized genotypes: weighting the partner SNPs by V gives the LD scores of the kernel P X X' P / M, and
        # the V column lets the fit report h2 on the scale of the genotypes before adjustment.
        self.snp_var = None
        self.annot_mass = None
        self.snp_var_weights = bool(snp_var_weights) and self.C is not None
        if self.snp_var_weights:
            unsupported = [name for name, on in (("--correct-skew", self.correct_skew),
                                                 ("--write-kmoments", self.write_kmoments)) if on]
            if unsupported:
                raise ValueError(
                    f"{' and '.join(unsupported)} cannot be combined with SNP-variance weights; "
                    "add --snp-var-weights-off for ordinary LD scores."
                )
            self.log._log(
                "[snp-var] SNP-variance weights on: the output has a V column (1 - adjusted R2 of each SNP on the "
                "covariates, the share of its variance left after covariate adjustment relative to chance) and the "
                "LD scores weight partner SNPs by V. --snp-var-weights-off writes ordinary LD scores."
            )
        elif snp_var_weights:
            self.log._log("[snp-var] No covariates, so every SNP keeps its full variance; no V column is written.")
        else:
            self.log._log("[snp-var] SNP-variance weights off (--snp-var-weights-off): ordinary LD scores.")

        # Related pairs of the LD sample, whose share of each LD score is written as LD_REL_<column>.
        self.ld_rel = None
        self._rel_pairs = None
        if relative_pairs is not None:
            from ..relatives.moments import pairs_within_sample, read_relative_pairs
            rp = read_relative_pairs(relative_pairs, self.sample_ids, kinship_col=kinship_col,
                                     kinship_min=kinship_min, closure=pair_closure)
            rows = self.row_sel if self.row_sel is not None else np.arange(self.raw_nsamp)
            a, b = pairs_within_sample(rp, rows, self.raw_nsamp)
            if a.size == 0:
                raise ValueError(f"None of the {rp.npairs} related pairs in {relative_pairs} is in the LD sample.")
            self._rel_pairs = (a, b)
            self.log._log(
                f"[relatives] {rp.npairs} unordered related pairs ({'family closure' if pair_closure else 'as listed'}); "
                f"{a.size} with both members in the LD sample. Their share of each LD score is written as LD_REL_<column>."
            )

        self.outpath = out_path
        self.inv_sqrt_resvar_all = None
        if self.genotype_format == "pgen":
            self._pgen_reader = PgenBlockReader(
                pgen_path=self.pgen_path,
                raw_sample_ct=self.raw_nsamp,
                variant_ct=self.nsnps,
                sample_subset=self.row_sel,
                step_size=self.step_size,
                dtype=self.dtype,
                ddof=self.ddof,
                standardize_threads=int(os.environ.get("SUMMIT_DECODE_THREADS", self.num_threads)),
            )
            if self._pgen_reader.sample_ct != self.nsamp:
                self._pgen_reader.close()
                self._pgen_reader = None
                raise ValueError("Selected PGEN sample count does not match estimator sample count.")
            buffer_mib = (
                self._pgen_reader.block_capacity * self.nsamp * np.dtype(self.dtype).itemsize
            ) / (1024 ** 2)
            self.log._log(
                f"[pgen] Persistent dosage reader ready: allele=REF (allele_idx=0), "
                f"buffer={self._pgen_reader.block_capacity}x{self.nsamp} "
                f"({buffer_mib:.2f} MiB), dtype={np.dtype(self.dtype).name}."
            )

    def close(self):
        reader = getattr(self, "_pgen_reader", None)
        if reader is not None:
            reader.close()
            self._pgen_reader = None

    def _precompute_residual_variances(self):
        if self.genotype_format != "bed":
            if self.snp_var_weights:
                return self._precompute_residual_variances_pgen()
            raise RuntimeError("The standalone residual-variance pass is BED-only.")
        self.log._log(
            "[resvar] Using fused gwldcore C++ kernel for projected residual variances"
            + (" + μ22." if self.correct_skew else ".")
            + (" + V." if self.snp_var_weights else "")
        )

        snp_var = np.zeros(int(self.nsnps), dtype=np.float64) if self.snp_var_weights else None
        inv_all, mu22 = gwldcore.precompute_residual_variances_bed(
            bed_prefix=self.bed_prefix,
            fam_path=self.fam_path,
            nsnps=int(self.nsnps),
            step_size=int(self.step_size),
            row_sel=(self.row_sel if self.row_sel is not None else None),
            ddof=int(self.ddof),
            eps=float(self.eps_var),
            compute_mu22=bool(self.correct_skew),
            annot_all=(self.annot if self.correct_skew else None),
            C=(self.C if self.C is not None else None),
            R=(self.cov_R if self.C is not None else None),
            impute_mode=self.impute_method,
            impute_seed=int(self.impute_seed),
            snp_var_out=snp_var,
        )

        self._mu22_precomputed = None if mu22 is None else np.asarray(mu22, dtype=np.float64, order="C")
        if snp_var is not None:
            self.snp_var = snp_var * self._adjusted_r2_scale()
        return np.ascontiguousarray(inv_all.astype(self.dtype, copy=False))

    def _adjusted_r2_scale(self) -> float:
        """(N - 1) / (N - p - 1), taking 1 - R2 to 1 - adjusted R2."""
        return float(self.nsamp - 1) / float(self.nsamp - self.C.shape[1] - 1)

    def _precompute_residual_variances_pgen(self):
        """PGEN residual variances and V before phase 1, from the reader's standardized dosages."""
        self.log._log("[resvar] Projected residual variances + V from standardized PGEN dosages.")
        C = np.asarray(self.C, dtype=np.float64)
        proj_df = float(self.nsamp - C.shape[1] - 1)
        inv_all = np.empty(int(self.nsnps), dtype=np.float64)
        snp_var = np.empty(int(self.nsnps), dtype=np.float64)
        for s, e in self._make_compute_blocks():
            X = np.array(self._pgen_reader.read_standardized_block(s, e), dtype=np.float64)
            raw = np.einsum("ij,ij->j", X, X)
            X -= C @ (C.T @ X)
            ss = np.einsum("ij,ij->j", X, X)
            var = ss / proj_df
            inv_all[s:e] = 1.0 / np.sqrt(np.where(np.isnan(var), np.nan, np.maximum(var, self.eps_var)))
            with np.errstate(divide="ignore", invalid="ignore"):
                snp_var[s:e] = np.where((raw > 0.0) & np.isfinite(ss), np.minimum(1.0, ss / raw), 0.0)   # 1 - R2
        self.snp_var = snp_var * self._adjusted_r2_scale()
        return np.ascontiguousarray(inv_all.astype(self.dtype, copy=False))

    def _apply_snp_var_weights(self):
        """Weight every annotation column by V, so partner SNPs enter the LD scores with weight a_jk V_j."""
        v = np.asarray(self.snp_var, dtype=np.float64)
        self.annot_mass = np.asarray(self.nsnps_bin, dtype=np.float64).copy()
        weighted = np.asarray(self.annot, dtype=np.float64) * v[:, None]
        self.nsnps_bin = weighted.sum(axis=0, dtype=np.float64)
        self.annot = np.ascontiguousarray(weighted.astype(self.dtype, copy=False))
        q = np.quantile(v, [0.0, 0.01, 0.5])
        self.log._log(
            f"[snp-var] V: mean {v.mean():.6f}, min {q[0]:.6f}, 1st percentile {q[1]:.6f}, median {q[2]:.6f}; "
            f"{int(np.sum(v == 0.0))} monomorphic SNP(s) have V = 0."
        )

    def _compute_ld_rel(self):
        """Related pairs' share of each LD score, with the LD scores' samples, covariates and partner weights."""
        from ..relatives.moments import relative_pair_ld_rel
        a, b = self._rel_pairs
        rows = self.row_sel if self.row_sel is not None else np.arange(self.raw_nsamp)
        step = max(1, min(int(self.step_size), int(2 ** 28 // (8 * max(1, len(rows))))))
        if self.genotype_format == "bed":
            def read_block(s, e):
                return self.G.read(index=np.s_[rows, s:e], dtype="float64", num_threads=int(self.num_threads))
        else:
            def read_block(s, e):
                return self._pgen_reader.read_standardized_block(s, e)
        C = None if self.C is None else np.asarray(self.C, dtype=np.float64)
        n_eff = float(self.N_eff - 1.0) if C is not None else float(self.nsamp - self.ddof)
        t0 = time.perf_counter()
        out = relative_pair_ld_rel(read_block, int(self.nsnps), a, b, np.asarray(self.annot, dtype=np.float64),
                                   C, n_eff, step_size=step)
        self.log._log(
            f"[relatives] LD_REL for {a.size} pairs in {time.perf_counter() - t0:.1f}s; column sums: "
            + ", ".join(f"{c}={v:.6g}" for c, v in zip(self.l2cols, out.sum(axis=0)))
        )
        return out

    def _estimate_mu22_bins(self, blocks=None):
        mu22 = getattr(self, "_mu22_precomputed", None)
        if mu22 is None:
            raise RuntimeError("μ22 was not precomputed in the fused residual-variance pass.")
        self.log._log("[mu22] Using μ̄22 from the fused gwldcore residual-variance pass.")
        return np.asarray(mu22, dtype=np.float64, order="C")

    def _compute_block_corrections(self, meansq_raw, mu22, bin_idx=None):
        B = int(self.nbins)
        N = int(self.nsamp)
        d = float(self.N_eff) if self.C is not None else float(self.nsamp - self.ddof)

        (R2_block,
         rho2_block,
         bias_block,
         delta_block) = gwldcore.compute_block_corrections_binary(
            meansq_raw=np.asarray(meansq_raw, dtype=np.float64, order="C"),
            mu22=np.asarray(mu22, dtype=np.float64, order="C"),
            annot_all=self.annot,
            N=int(N),
            d=float(d),
        )

        self.r2_block    = np.asarray(R2_block,   dtype=np.float64, order="C").reshape(B, B)
        self.rho2_block  = np.asarray(rho2_block, dtype=np.float64, order="C").reshape(B, B)
        self.bias_block  = np.asarray(bias_block, dtype=np.float64, order="C").reshape(B, B)
        self.mu22_block  = np.asarray(mu22,       dtype=np.float64, order="C").reshape(B, B)
        self.delta_block = np.asarray(delta_block, dtype=np.float64, order="C").reshape(B, B)

        self.log._log("[fs-corr] Estimated block-level R2, ρ2, bias, μ22 and δ (μ̄22 - (1 + 2ρ²)).")

        try:
            df_delta = pd.DataFrame(self.delta_block, index=self.l2cols, columns=self.l2cols)
            with pd.option_context('display.width', 140, 'display.max_columns', None, 'display.float_format', '{:.6e}'.format):
                self.log._log("[fs-corr] Block-level δ matrix (rows/cols = annotation bins):")
                self.log._log("\n" + df_delta.to_string())
        except Exception as e:
            self.log._log(f"[fs-corr] Failed to pretty-print δ matrix via pandas ({e}); using numpy.")
            self.log._log(repr(self.delta_block))

    def _make_compute_blocks(self):
        return [(s, min(self.nsnps, s + self.step_size)) for s in range(0, self.nsnps, self.step_size)]

    def _read_annot(self, annot_path):
        if annot_path is None:
            self.l2cols = None
            self.annot = np.ones((self.nsnps, 1), dtype=np.float64)
            self.nbins = 1
            self.l2cols = [f"L2_{i}" for i in range(self.nbins)]
            self.nsnps_bin = self.annot.sum(axis=0, dtype=np.float64)
            self.annot = np.ascontiguousarray(self.annot.astype(self.dtype, copy=False))
            self.log._log("Calculating genome-wide (non-partitioned) LD score")
            self.log._log(f"Number of samples: {self.nsamp}")
            self.log._log(f"Number of total SNPs: {self.nsnps}, annotation shape: {self.annot.shape}")
            return

        self.l2cols, self.annot, self.is_continuous = read_aligned_annotations(
            annot_path,
            self.snplist,
            log=self.log,
            source_label=("BIM" if self.genotype_format == "bed" else "PVAR"),
        )
        self.nbins = int(self.annot.shape[1])
        self.log._log(f"Read aligned annotation matrix with shape {self.annot.shape}")
        reserved = [c for c in self.l2cols if str(c) == "V" or str(c).startswith("LD_REL")]
        if reserved:
            raise ValueError(
                f"Annotation column name(s) {reserved} are reserved in LD-score files (V and LD_REL_*); rename them."
            )

        self.nsnps_bin = self.annot.sum(axis=0, dtype=np.float64)
        self.annot = np.ascontiguousarray(self.annot.astype(self.dtype, copy=False))
        self.log._log(f"Number of samples: {self.nsamp}")
        self.log._log(f"Number of total SNPs: {self.nsnps}, annotation shape: {self.annot.shape}")
        self.log._log(f"Nbins: {self.nbins}")

    def _read_bim(self, bim_path):
        if bim_path is None:
            self.log._log("No .bim file is provided; all (anonymous) SNPs will be used")
            self.snplist = None
        else:
            self.log._log(f"Reading {bim_path} for SNPs")
            self.snplist = pd.read_csv(bim_path, header=None, sep=r'\s+')
            self.snplist.columns = ['CHR', 'SNP', 'CM', 'BP', 'A1', 'A2']
            self.snplist = validate_variant_metadata(
                self.snplist, source=f"BIM '{bim_path}'"
            )
        if len(self.snplist) != self.nsnps:
            self.log._log(f"!!! The number of SNPs in the .bed file ({self.nsnps}) does not match the .bim file ({len(self.snplist)}) !!!")
            sys.exit(1)

    def _compute_ldscore(self):
        self.log._log(f"num_vecs: {self.nvecs}, step_size: {self.step_size}, seed: {self.root_seed}")
        self.log._log(f"Using {self.rand_dist} random vectors.")
        self.log._log(
            f"[backend] genotype={self.genotype_format.upper()} ; "
            f"Mailman={'on' if self.use_mailman else 'off'} ; impute={self.impute_method}"
        )
        if self.C is not None:
            self.log._log(f"Covariate-adjusted partial correlations (N_eff={self.N_eff}, p={self.p_eff}).")
        else:
            self.log._log("No covariates: standard LD scores (squared correlations).")

        H = self.num_threads
        # Phase 1 calls BLAS on small per-tile products from inside an OpenMP team. A multithreaded BLAS called from
        # several OpenMP threads at once (pthreads OpenBLAS) serialises those calls, so the team runs one BLAS thread
        # per member. 50,000 samples, 32 threads: single-component LD scores 321 s -> 195 s, 24-bin 467 s -> 399 s,
        # identical output. SUMMIT_P1_OMP and SUMMIT_P1_BLAS override the split.
        t_blas1 = max(1, int(os.environ.get("SUMMIT_P1_BLAS", "1")))
        t_omp1 = max(1, int(os.environ.get("SUMMIT_P1_OMP", str(max(1, H // t_blas1)))))

        self._mu22_precomputed = None
        gwldcore.clear_phase1_csr_cache()

        fuse_resvar = (
            not self.correct_skew
            and str(os.environ.get("SUMMIT_FUSE_RESVAR", "1")).strip().lower() not in {"0", "false", "no", "off"}
        )
        if self.genotype_format == "pgen":
            fuse_resvar = True
        if self.snp_var_weights:
            # V weights the partner SNPs in phase 1, so it is computed in a separate pass first.
            fuse_resvar = False
        if fuse_resvar:
            self.log._log("[resvar] Fusing residual-variance estimation into the first phase-1 genotype pass.")
            self.inv_sqrt_resvar_all = np.empty(int(self.nsnps), dtype=self.dtype, order="C")
        else:
            try:
                with set_parallelism(omp_threads=min(self.num_threads, 16), blas_threads=t_blas1):
                    inv_all = self._precompute_residual_variances()
                    self.inv_sqrt_resvar_all = np.ascontiguousarray(inv_all.astype(self.dtype, copy=False))
            except Exception:
                _clear_gwld_native_scratch()
                raise
            if self.snp_var_weights:
                self._apply_snp_var_weights()

        blocks = self._make_compute_blocks()
        self.nblks = len(blocks)

        kmax_per_block = []
        for (s, e) in blocks:
            blk = self.annot[s:e]
            Kmax = int((blk != 0).sum(axis=0).max())
            kmax_per_block.append(Kmax)

        if any(k == 0 for k in kmax_per_block):
            zc = sum(1 for k in kmax_per_block if k == 0)
            self.log._log(f"[info] {zc} block(s) have Kmax=0 (phase-1 only skip).")
        if kmax_per_block:
            self.log._log(f"Kmax per block (min/median/max): {min(kmax_per_block)}/{int(np.median(kmax_per_block))}/{max(kmax_per_block)}")

        target_gib = float(getattr(self, "target_xz_mem", 16.0))
        itemsize = np.dtype(self.dtype).itemsize
        denom = max(1, int(self.nsamp) * int(self.nbins) * itemsize)
        vtile_guess = int((target_gib * (1024**3)) // denom)
        if vtile_guess < 1:
            raise RuntimeError(
                "The configured sketch-memory limit cannot hold one probe: "
                f"required={denom} bytes, limit={int(target_gib * (1024**3))} bytes."
            )
        vtiles = _bounded_vtile_sizes(self.nvecs, vtile_guess)
        assert sum(vtiles) == self.nvecs

        if len(vtiles) == 1:
            self.log._log(f"[auto_vchunk] dtype={self.dtype} target≈{target_gib:.1f} GiB, v_tiles=[{vtiles[0]}] → Xz≈{(self.nsamp * self.nbins * vtiles[0] * itemsize) / (1024**3):.2f} GiB")
        else:
            self.log._log(f"[auto_vchunk] dtype={self.dtype} target≈{target_gib:.1f} GiB, v_tiles={vtiles[0]}×{(len(vtiles) - 1)}+{vtiles[-1]} → Xz≈{(self.nsamp * self.nbins * vtiles[0] * itemsize) / (1024**3):.2f} GiB")
        self.log._log(f"Streaming with BALANCED V-tiles: {vtiles} (total V = {self.nvecs})")

        bed_prefix = self.bed_prefix
        fam_path   = self.fam_path
        row_sel    = self.row_sel if self.row_sel is not None else None
        ddof       = int(self.ddof)
        B          = int(self.nbins)

        meansq_accum = np.zeros((self.nsnps, self.nbins), dtype=self.dtype, order='C')
        mc_aggregate_sumsq = (
            np.zeros(self.nbins, dtype=np.float64)
            if self.estimate_mc_noise else None
        )
        mc_per_snp_sumsq = (
            np.zeros((self.nsnps, self.nbins), dtype=np.float64, order='C')
            if self.write_ld_mc_var else None
        )
        Vmax = max(vtiles) if vtiles else 0
        Xz_chunk = None

        ann_blocks = [self.annot[s:e] for (s, e) in blocks]
        inv_blocks = [self.inv_sqrt_resvar_all[s:e] for (s, e) in blocks]

        dev_kind, dev_idx_req = _parse_device_str(getattr(self, "device", "cpu"))
        use_tf32 = bool(getattr(self, "use_tp32", False))
        use_cuda_backend = False
        gcu = None
        dev_idx = None
        if dev_kind == "cuda":
            try:
                import gwldcore_cuda as gcu
                if dev_idx_req is None:
                    dev_idx, _, _ = _pick_cuda_index_auto(gcu)
                else:
                    gl = gcu.list_gpus()
                    ids = {int(g["id"]) for g in gl}
                    if dev_idx_req not in ids:
                        raise RuntimeError(f"Requested cuda:{dev_idx_req} not visible among {sorted(ids)}")
                    dev_idx = dev_idx_req
                if self.verbose:
                    self.log._log(f"[GPU] Using cuda:{dev_idx} (TF32={'on' if use_tf32 else 'off'})")
                use_cuda_backend = True
            except Exception as e:
                self.log._log(f"[GPU] Falling back to CPU: {e}")
                use_cuda_backend = False

        if use_cuda_backend and self.estimate_mc_noise:
            self.log._log(
                "[mc] CUDA phase 2 does not yet expose probe fourth-moment accumulators; "
                "using a CPU phase-2 backend so the requested MC diagnostic is not omitted."
            )
            use_cuda_backend = False

        meansq_chunk = np.zeros_like(meansq_accum, dtype=self.dtype, order='C') if use_cuda_backend else None
        use_mailman_backend = bool((not use_cuda_backend) and self.use_mailman and self.impute_method == "hwe")
        phase1_init = None
        if not use_mailman_backend:
            Xz_chunk = np.empty((self.nsamp, int(self.nbins) * int(Vmax)), dtype=self.dtype, order='F')
            phase1_init = np.empty(B, dtype=np.uint8)

        if self.C is not None:
            N_denom = int(self.N_eff)
        else:
            N_denom = int(self.nsamp - self.ddof + 1)

        total_units = len(vtiles) * len(blocks)
        bar = tqdm(total=total_units, desc="GW-LD progress", unit="task", smoothing=0.2, miniters=1)
        trim_period = int(os.environ.get("SUMMIT_TRIM_PERIOD", "0") or "0")

        ema_p1 = 0.0
        ema_p2 = 0.0
        w1 = 0.5

        try:
            v_start = 0
            for vt_idx, Vt in enumerate(vtiles):
                fuse_resvar_tile = bool(fuse_resvar and vt_idx == 0)
                used_cols = B * Vt
                if use_mailman_backend:
                    Xz_view = np.zeros((self.nsamp, used_cols), dtype=self.dtype, order='C')
                else:
                    Xz_view = Xz_chunk[:, :used_cols]
                    phase1_init.fill(0)

                t1_total = 0.0
                phase1_pref_ex = ThreadPoolExecutor(max_workers=1)
                try:
                    with set_parallelism(omp_threads=t_omp1, blas_threads=t_blas1):
                        try:
                            for blk_idx, (s, e) in enumerate(blocks):
                                if self.genotype_format == "bed" and blk_idx + 1 < len(blocks):
                                    s2, e2 = blocks[blk_idx + 1]
                                    phase1_pref_ex.submit(gwldcore.prefetch_bed_block, bed_prefix, fam_path, int(s2), int(e2), 1)
                                kmax_hint = int(kmax_per_block[blk_idx])
                                if kmax_hint == 0 and not fuse_resvar_tile:
                                    bar.update(w1)
                                    continue
                                annot_blk = ann_blocks[blk_idx]
                                inv_right = inv_blocks[blk_idx]
                                inv_out = inv_right if fuse_resvar_tile else None
                                resvar_C = self.C if (fuse_resvar_tile and self.C is not None) else None
                                resvar_R = self.cov_R if (fuse_resvar_tile and self.C is not None) else None
                                resvar_gram = self.cov_gram if (fuse_resvar_tile and self.C is not None) else None
                                t0 = time.perf_counter()
                                if use_mailman_backend:
                                    gwldcore.phase1_compute_Xz_bed_chunk_rowmajor(
                                        bed_prefix=bed_prefix,
                                        fam_path=fam_path,
                                        blk_start=int(s), blk_end=int(e),
                                        row_sel=row_sel,
                                        ddof=ddof,
                                        annot_blk=annot_blk,
                                        inv_right=inv_right,
                                        v_start=int(v_start),
                                        v_count=int(Vt),
                                        kmax_hint=kmax_hint,
                                        rand_dist=self.rand_dist,
                                        seed=self.root_seed,
                                        Xz2d_chunk=Xz_view,
                                        project_right=False,
                                        C=resvar_C,
                                        R=resvar_R,
                                        impute_mode=self.impute_method,
                                        impute_seed=int(self.impute_seed),
                                        resvar_gram=resvar_gram,
                                        inv_out=inv_out,
                                        resvar_eps=float(self.eps_var),
                                    )
                                elif self.genotype_format == "bed":
                                    gwldcore.phase1_compute_Xz_bed_chunk(
                                        bed_prefix=bed_prefix,
                                        fam_path=fam_path,
                                        blk_start=int(s), blk_end=int(e),
                                        row_sel=row_sel,
                                        ddof=ddof,
                                        annot_blk=annot_blk,
                                        inv_right=inv_right,
                                        v_start=int(v_start),
                                        v_count=int(Vt),
                                        kmax_hint=kmax_hint,
                                        rand_dist=self.rand_dist,
                                        seed=self.root_seed,
                                        Xz2d_chunk=Xz_view,
                                        bin_init_mask=phase1_init,
                                        project_right=False,
                                        C=resvar_C,
                                        R=resvar_R,
                                        impute_mode=self.impute_method,
                                        impute_seed=int(self.impute_seed),
                                        resvar_gram=resvar_gram,
                                        inv_out=inv_out,
                                        resvar_eps=float(self.eps_var),
                                    )
                                else:
                                    Geno = self._pgen_reader.read_standardized_block(s, e)
                                    gwldcore.phase1_compute_Xz_geno_chunk(
                                        Geno=Geno,
                                        blk_start=int(s),
                                        annot_blk=annot_blk,
                                        inv_right=inv_right,
                                        v_start=int(v_start),
                                        v_count=int(Vt),
                                        kmax_hint=kmax_hint,
                                        rand_dist=self.rand_dist,
                                        seed=self.root_seed,
                                        Xz2d_chunk=Xz_view,
                                        bin_init_mask=phase1_init,
                                        C=resvar_C,
                                        R=resvar_R,
                                        resvar_gram=resvar_gram,
                                        inv_out=inv_out,
                                        resvar_eps=float(self.eps_var),
                                    )
                                t1_total += (time.perf_counter() - t0)
                                bar.update(w1)
                        finally:
                            _clear_phase1_native_scratch()
                finally:
                    phase1_pref_ex.shutdown(wait=True)

                if use_mailman_backend:
                    with set_parallelism(omp_threads=self.num_threads, blas_threads=1):
                        if self.C is not None:
                            sum_Xz_view = gwldcore.project_rowmajor_inplace_and_col_sums(Xz_view, self.C, self.cov_R)
                        else:
                            sum_Xz_view = gwldcore.compute_col_sums_rowmajor(Xz_view)
                else:
                    zero_bins = np.flatnonzero(phase1_init == 0)
                    if zero_bins.size:
                        _zero_colmajor_bin_runs(Xz_view, zero_bins, int(Vt))
                    sum_Xz_view = None
                    if self.C is not None:
                        with set_parallelism(omp_threads=1, blas_threads=self.num_threads):
                            gwldcore.project_colmajor_inplace(Xz_view, self.C, self.cov_R)

                t2_total = 0.0
                if use_cuda_backend:
                    meansq_chunk.fill(0)
                    with set_parallelism(omp_threads=1, blas_threads=1):
                        for blk_idx, (s, e) in enumerate(blocks):
                            inv_left = inv_blocks[blk_idx]
                            t0 = time.perf_counter()
                            gcu.phase2_compute_XtXz_bed(
                                bed_prefix=bed_prefix,
                                fam_path=fam_path,
                                blk_start=int(s), blk_end=int(e),
                                row_sel=row_sel,
                                ddof=ddof,
                                inv_left=inv_left,
                                nvecs=int(Vt),
                                vchunk=int(Vt),
                                Xz2d=Xz_view,
                                meansq=meansq_chunk,
                                C=None,
                                R=None,
                                N_denom=int(N_denom),
                                use_tf32=use_tf32,
                                device_index=int(dev_idx),
                            )
                            t2_total += (time.perf_counter() - t0)
                            bar.update(1.0 - w1)
                    meansq_accum += (meansq_chunk * Vt)
                else:
                    if use_mailman_backend:
                        pref_ex = ThreadPoolExecutor(max_workers=1)
                        try:
                            with set_parallelism(omp_threads=self.num_threads, blas_threads=1):
                                for blk_idx, (s, e) in enumerate(blocks):
                                    inv_left = inv_blocks[blk_idx]
                                    if blk_idx + 1 < len(blocks):
                                        s2, e2 = blocks[blk_idx + 1]
                                        pref_ex.submit(gwldcore.prefetch_bed_block, bed_prefix, fam_path, int(s2), int(e2), 1)
                                    t0 = time.perf_counter()
                                    gwldcore.phase2_accum_XtXz_bed_mailman_rowmajor(
                                        bed_prefix=bed_prefix,
                                        fam_path=fam_path,
                                        blk_start=int(s),
                                        blk_end=int(e),
                                        row_sel=row_sel,
                                        ddof=ddof,
                                        inv_left=inv_left,
                                        tile_nvecs=int(Vt),
                                        Xz2d=Xz_view,
                                        meansq_accum=meansq_accum,
                                        mc_aggregate_sumsq=mc_aggregate_sumsq,
                                        mc_per_snp_sumsq=mc_per_snp_sumsq,
                                        sum_Xz=sum_Xz_view,
                                        N_denom=int(N_denom),
                                        impute_seed=int(self.impute_seed),
                                    )
                                    t2_total += (time.perf_counter() - t0)
                                    bar.update(1.0 - w1)
                        finally:
                            pref_ex.shutdown(wait=True)
                    else:
                        pref_ex = ThreadPoolExecutor(max_workers=1)
                        try:
                            with set_parallelism(omp_threads=1, blas_threads=self.num_threads):
                                for blk_idx, (s, e) in enumerate(blocks):
                                    inv_left = inv_blocks[blk_idx]
                                    if self.genotype_format == "bed" and blk_idx + 1 < len(blocks):
                                        s2, e2 = blocks[blk_idx + 1]
                                        pref_ex.submit(gwldcore.prefetch_bed_block, bed_prefix, fam_path, int(s2), int(e2), 1)

                                    t0 = time.perf_counter()
                                    if self.genotype_format == "bed":
                                        gwldcore.phase2_accum_XtXz_bed(
                                            bed_prefix=bed_prefix,
                                            fam_path=fam_path,
                                            blk_start=int(s),
                                            blk_end=int(e),
                                            row_sel=row_sel,
                                            ddof=ddof,
                                            inv_left=inv_left,
                                            tile_nvecs=int(Vt),
                                            Xz2d=Xz_view,
                                            meansq_accum=meansq_accum,
                                            mc_aggregate_sumsq=mc_aggregate_sumsq,
                                            mc_per_snp_sumsq=mc_per_snp_sumsq,
                                            C=None,
                                            R=None,
                                            N_denom=int(N_denom),
                                            impute_mode=self.impute_method,
                                            impute_seed=int(self.impute_seed),
                                        )
                                    else:
                                        Geno = self._pgen_reader.read_standardized_block(s, e)
                                        gwldcore.phase2_accum_XtXz_geno(
                                            Geno=Geno,
                                            blk_start=int(s),
                                            inv_left=inv_left,
                                            tile_nvecs=int(Vt),
                                            Xz2d=Xz_view,
                                            meansq_accum=meansq_accum,
                                            mc_aggregate_sumsq=mc_aggregate_sumsq,
                                            mc_per_snp_sumsq=mc_per_snp_sumsq,
                                            C=None,
                                            R=None,
                                            N_denom=int(N_denom),
                                        )
                                    t2_total += (time.perf_counter() - t0)
                                    bar.update(1.0 - w1)
                        finally:
                            pref_ex.shutdown(wait=True)

                _clear_phase2_native_scratch()

                ema_p1 = 0.85 * ema_p1 + 0.15 * max(t1_total, 1e-9)
                ema_p2 = 0.85 * ema_p2 + 0.15 * max(t2_total, 1e-9)
                w1 = float(ema_p1 / (ema_p1 + ema_p2))
                bar.set_postfix_str(f"tile {vt_idx+1}/{len(vtiles)} | w1={w1:.2f} | P1={t1_total:.1f}s P2={t2_total:.1f}s")

                if trim_period > 0 and ((vt_idx + 1) % trim_period == 0):
                    try:
                        ctypes.CDLL("libc.so.6").malloc_trim(0)
                    except Exception:
                        pass
                v_start += Vt
        finally:
            try:
                bar.close()
            except Exception:
                pass
            try:
                gwldcore.clear_phase1_csr_cache()
            except Exception:
                pass
            _clear_gwld_native_scratch()

        if self.genotype_format == "pgen":
            decode_seconds = float(self._pgen_reader.decode_seconds)
            rate = (
                self._pgen_reader.variants_read / decode_seconds
                if decode_seconds > 0.0 else float("inf")
            )
            self.log._log(
                f"[pgen] Decode/standardize totals: blocks={self._pgen_reader.blocks_read}, "
                f"variant-records={self._pgen_reader.variants_read}, "
                f"missing-values-across-scans={self._pgen_reader.missing_values}, "
                f"time={decode_seconds:.3f}s, rate={rate:.1f} variants/s."
            )

        if self.estimate_mc_noise:
            integrated_var, aggregate_info = _integrated_mc_variance_from_probe_sums(
                meansq_accum,
                mc_aggregate_sumsq,
                self.nvecs,
                return_info=True,
            )
            per_snp_info = None
            if self.write_ld_mc_var:
                self.ld_mc_variance, per_snp_info = _mc_variance_from_probe_sums(
                    meansq_accum,
                    mc_per_snp_sumsq,
                    self.nvecs,
                    return_info=True,
                    out=mc_per_snp_sumsq,
                )
            self._ld_mc_integrated_variance = np.asarray(integrated_var, dtype=np.float64)
            self._ld_mc_numerical_info = {
                "aggregate": aggregate_info,
                "per_snp": per_snp_info,
            }
        else:
            self._ld_mc_integrated_variance = None
            self._ld_mc_numerical_info = None

        meansq = (meansq_accum / float(self.nvecs)).astype(self.dtype, copy=False)

        trace_k2_from_ldscore = None
        is_unpartitioned = (self.nbins == 1 and np.isclose(float(self.nsnps_bin[0]), float(self.nsnps)))
        if is_unpartitioned:
            proj_rank = float(self.N_eff - 1.0)
            trace_k2_from_ldscore = (proj_rank * proj_rank) * float(meansq[:, 0].sum(dtype=np.float64)) / float(self.nsnps * self.nsnps)

        if not self.correct_skew:
            self.mu22_block = self.delta_block = self.r2_block = self.rho2_block = self.bias_block = None
        else:
            meansq_raw = np.asarray(meansq, dtype=np.float64, order="C")
            try:
                mu22 = self._estimate_mu22_bins(None)
                if not getattr(self, "is_continuous", False):
                    self._compute_block_corrections(meansq_raw, mu22, None)
                else:
                    self.mu22_block = mu22
                    self.log._log("[fs-corr] Continuous / overlapping annotations detected; stored μ22_block but skipped block-level bias correction.")
            except Exception as e:
                self.log._log(f"[fs-corr] Failed to compute 4th-moment-based corrections: {e}")
                self.mu22_block = self.delta_block = self.r2_block = self.rho2_block = self.bias_block = None

        N_denom = float(self.N_eff - 1.0 if self.C is not None else self.nsamp - self.ddof)
        self.log._log("Applying correlation null: subtracting M_k / N_denom per bin.")
        meansq -= (self.nsnps_bin / N_denom).astype(meansq.dtype, copy=False)[None, :]
        self.gwldscore = meansq.astype(np.float64, copy=False)
        if self.gwldscore is not meansq_accum:
            del meansq_accum

        if self._rel_pairs is not None:
            self.ld_rel = self._compute_ld_rel()

        self.log._log(f"Saving the genome-wide (partitioned) LD scores into: {self.outpath}.gw.ldscore.gz")
        snpcols = ['CHR', 'SNP', 'BP']
        if self.snplist is None:
            self.snpdf = pd.DataFrame(np.nan * np.ones((self.nsnps, 3)), columns=snpcols)
        else:
            self.snpdf = self.snplist[['CHR', 'SNP', 'BP']].copy()
            self.snpdf.columns = snpcols

        scores_df = pd.DataFrame(self.gwldscore, columns=self.l2cols)
        write_gw_ldscore_table(self.outpath, self.snpdf, scores_df, snp_var=self.snp_var, ld_rel=self.ld_rel)

        if self.estimate_mc_noise:
            integrated_var = self._ld_mc_integrated_variance
            rms_mcse = np.sqrt(np.maximum(integrated_var, 0.0) / float(self.nsnps))
            ld_rms = _column_rms_chunked(self.gwldscore)
            relative_rms = rms_mcse / np.maximum(ld_rms, np.finfo(np.float64).tiny)
            aggregate_info = self._ld_mc_numerical_info["aggregate"]
            roundoff_count = np.asarray(
                aggregate_info["n_roundoff_clipped"], dtype=np.int64
            )
            failure_count = np.asarray(
                aggregate_info["n_numerical_failures"], dtype=np.int64
            )
            per_snp_info = self._ld_mc_numerical_info["per_snp"]
            if per_snp_info is None:
                per_roundoff_count = np.zeros(self.nbins, dtype=np.int64)
                per_failure_count = np.zeros(self.nbins, dtype=np.int64)
                per_status = np.full(self.nbins, "not_requested", dtype=object)
            else:
                per_roundoff_count = np.asarray(
                    per_snp_info["n_roundoff_clipped"], dtype=np.int64
                )
                per_failure_count = np.asarray(
                    per_snp_info["n_numerical_failures"], dtype=np.int64
                )
                per_status = np.full(self.nbins, "ok", dtype=object)
                per_status[per_roundoff_count > 0] = "roundoff_clipped"
                per_status[per_failure_count > 0] = "numerical_failure"
            status = np.full(self.nbins, "ok", dtype=object)
            status[(roundoff_count > 0) | (per_roundoff_count > 0)] = "roundoff_clipped"
            status[(failure_count > 0) | (per_failure_count > 0)] = "numerical_failure"
            self.ld_mc_diagnostic = pd.DataFrame({
                "annotation": self.l2cols,
                "annotation_mass": self.nsnps_bin,
                "nvecs": int(self.nvecs),
                "nsnps": int(self.nsnps),
                "seed": int(self.root_seed),
                "probe_distribution": str(self.rand_dist),
                "dtype": np.dtype(self.dtype).name,
                "residual_correlation_denom": float(N_denom),
                "integrated_mc_variance": integrated_var,
                "rms_mc_se": rms_mcse,
                "ldscore_rms": ld_rms,
                "relative_rms_mc_se": relative_rms,
                "numerical_status": status,
                "roundoff_clipped_terms": roundoff_count,
                "numerical_failure_terms": failure_count,
                "per_snp_numerical_status": per_status,
                "per_snp_roundoff_clipped_terms": per_roundoff_count,
                "per_snp_numerical_failure_terms": per_failure_count,
            })
            mc_out = f"{self.outpath}.gw.mc.tsv"
            self.ld_mc_diagnostic.to_csv(mc_out, sep='\t', index=False, float_format='%.10e')
            self.log._log(f"[mc] Saved annotation-level integrated MC noise diagnostic to: {mc_out}")
            for row in self.ld_mc_diagnostic.itertuples(index=False):
                self.log._log(
                    f"[mc] {row.annotation}: integrated_var={row.integrated_mc_variance:.6e}, "
                    f"RMS_MCSE={row.rms_mc_se:.6e}, LD_RMS={row.ldscore_rms:.6e}, "
                    f"relative_RMS={row.relative_rms_mc_se:.3%}, "
                    f"status={row.numerical_status}"
                )
            if self.write_ld_mc_var:
                mc_var_out = f"{self.outpath}.gw.mcvar.gz"
                z95 = 1.959963984540054
                # Keep the temporary wide-frame payload bounded as annotation
                # count grows.  The optional persistent cost remains one
                # float64 M-by-K sufficient-statistic/variance array.
                bytes_per_row = max(1, 8 * (6 * self.nbins + 3))
                writer_rows = max(1, min(65536, (64 * 1024**2) // bytes_per_row))
                with gzip.open(mc_var_out, "wt", encoding="utf-8") as handle:
                    for start in range(0, self.nsnps, writer_rows):
                        end = min(self.nsnps, start + writer_rows)
                        payload = self.snpdf.iloc[start:end].reset_index(drop=True)
                        var = np.asarray(self.ld_mc_variance[start:end], dtype=np.float64)
                        score = np.asarray(self.gwldscore[start:end], dtype=np.float64)
                        se = np.sqrt(var)
                        columns = {}
                        for k, name in enumerate(self.l2cols):
                            columns[f"{name}_MC_VAR"] = var[:, k]
                            columns[f"{name}_MC_SE"] = se[:, k]
                            columns[f"{name}_MC_CI95_LO"] = score[:, k] - z95 * se[:, k]
                            columns[f"{name}_MC_CI95_HI"] = score[:, k] + z95 * se[:, k]
                        payload = pd.concat(
                            [payload, pd.DataFrame(columns)], axis=1
                        )
                        payload.to_csv(
                            handle,
                            index=False,
                            header=(start == 0),
                            sep='\t',
                            float_format='%.10e',
                        )
                self.log._log(
                    f"[mc] Saved optional per-SNP MC variances, SEs, and "
                    f"pointwise 95% conditional MC intervals to: {mc_var_out}"
                )
        masses = self.nsnps_bin if self.annot_mass is None else self.annot_mass
        out_M = write_gw_annotation_masses(self.outpath, masses)
        self.log._log(f"Saved fixed reference annotation masses to: {out_M}")

        if trace_k2_from_ldscore is not None and self.write_kmoments:
            self._estimate_unpartitioned_kmoments(trace_k2_from_ldscore=trace_k2_from_ldscore, num_probes=256)

        if self.correct_skew:
            try:
                if getattr(self, "delta_block", None) is not None:
                    delta_df = pd.DataFrame(self.delta_block, index=self.l2cols, columns=self.l2cols)
                    delta_out = f"{self.outpath}.gw.delta"
                    delta_df.to_csv(delta_out, sep='\t', float_format='%.8e')
                    self.log._log(f"[fs-corr] Saved block-level δ matrix to: {delta_out}")
                else:
                    self.log._log("[fs-corr] delta_block not available; skipping .gw.delta write.")
            except Exception as e:
                self.log._log(f"[fs-corr] Failed to save δ matrix (.gw.delta): {e}")

        try:
            desc = scores_df.describe(percentiles=[0.25, 0.5, 0.75]).loc[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']]
            self.log._log("Per-bin LD score summary (count/mean/std/min/25%/50%/75%/max):")
            with pd.option_context('display.width', 140, 'display.max_columns', None, 'display.float_format', '{:.6f}'.format):
                self.log._log(desc.to_string() + "\n")

            corr = scores_df.corr(method='pearson')
            self.log._log("Correlation matrix across bins (Pearson):")
            with pd.option_context('display.width', 140, 'display.max_columns', None, 'display.float_format', '{:.4f}'.format):
                self.log._log("\n" + corr.to_string())

            col_sums = pd.Series(self.nsnps_bin, index=self.l2cols)
            title = "Annotation Column Sums" + (" (weighted by V)" if self.snp_var is not None else "")
            lines = [title] + [f"{k:<35} {v:.6f}" for k, v in col_sums.items()]
            self.log._log("\n" + "\n".join(lines))

            row_sums = self.annot.sum(axis=1, dtype=np.float64)
            desc2 = pd.Series(row_sums).describe(percentiles=[0.25, 0.5, 0.75])
            self.log._log("\nSummary of Annotation Matrix Row Sums")
            with pd.option_context('display.float_format', '{:.4f}'.format):
                ordered = ['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']
                lines = [f"{k:<6} {desc2[k]:.4f}" for k in ordered]
                self.log._log("\n".join(lines))
        except Exception as e:
            self.log._log(f"[warn] Failed to compute summary stats / correlation: {e}")

        self.end_time = utils._get_time()
        self.log._log(f"Calculation of genome-wide LD score ended at " + utils._get_timestr(self.end_time))
        self.runtime = self.end_time - self.start_time
        self.log._log("Runtime: " + format(self.runtime, '.3f') + f" s ({self.runtime // 3600} hr {(self.runtime % 3600) // 60} m {(self.runtime % 60):.3f} s)")
        self.log._save_log(self.outpath + ".gw.log")

    def _estimate_unpartitioned_kmoments(self, trace_k2_from_ldscore, num_probes: int = 128):
        if trace_k2_from_ldscore is None:
            raise ValueError("trace_k2_from_ldscore must be provided for K-moment estimation.")
        if not np.isfinite(trace_k2_from_ldscore):
            raise ValueError(f"trace_k2_from_ldscore is not finite: {trace_k2_from_ldscore}")

        q = int(num_probes)
        if q <= 0:
            raise ValueError("num_probes must be positive.")

        proj_rank = float(self.N_eff - 1.0)
        if proj_rank <= 0.0:
            raise ValueError(f"Projected rank must be positive; got {proj_rank}")

        N = int(self.nsamp)
        mom_dtype = np.float64

        probe_seed = int((np.uint64(self.root_seed) ^ np.uint64(0xD1B54A32D192ED03)) & np.uint64(0xFFFFFFFFFFFFFFFF))
        rng = np.random.default_rng(probe_seed)

        if self.rand_dist == "rademacher":
            Z = rng.integers(0, 2, size=(N, q), dtype=np.int8).astype(mom_dtype, copy=False)
            Z = np.asfortranarray(2.0 * Z - 1.0)
        elif self.rand_dist in ("gaussian", "normal"):
            Z = np.asfortranarray(rng.standard_normal(size=(N, q)).astype(mom_dtype, copy=False))
        elif self.rand_dist == "spherical":
            Z = np.asfortranarray(rng.standard_normal(size=(N, q)).astype(mom_dtype, copy=False))
            norms = np.linalg.norm(Z, axis=0)
            good = norms > 0
            Z[:, good] *= (np.sqrt(N) / norms[good])
        else:
            raise ValueError(f"Unsupported rand_dist for K-moment estimation: {self.rand_dist}")

        Y1 = np.zeros((N, q), dtype=mom_dtype, order="F")
        Y2 = np.zeros((N, q), dtype=mom_dtype, order="F")

        inv_all = np.ascontiguousarray(self.inv_sqrt_resvar_all.astype(mom_dtype, copy=False))
        C_mom = None if self.C is None else np.asfortranarray(self.C.astype(mom_dtype, copy=False))
        R_mom = None if self.cov_R is None else np.asfortranarray(self.cov_R.astype(mom_dtype, copy=False))

        self.log._log(f"[kmom] Estimating unpartitioned GRM moments with {q} sample-space probes (CPU, dtype=float64, seed={probe_seed}, dist={self.rand_dist}).")

        try:
            with set_parallelism(omp_threads=(self.num_threads if (self.use_mailman and self.impute_method == "hwe") else 1),
                                 blas_threads=(1 if (self.use_mailman and self.impute_method == "hwe") else self.num_threads)):
                if self.use_mailman and self.impute_method == "hwe":
                    gwldcore.apply_grm_bed_panel_mailman(
                        bed_prefix=self.bed_prefix,
                        fam_path=self.fam_path,
                        nsnps=int(self.nsnps),
                        step_size=int(self.step_size),
                        row_sel=(self.row_sel if self.row_sel is not None else None),
                        ddof=int(self.ddof),
                        inv_all=inv_all,
                        panel_in=Z,
                        panel_out=Y1,
                        C=(C_mom if C_mom is not None else None),
                        R=(R_mom if R_mom is not None else None),
                        impute_seed=int(self.impute_seed),
                    )
                    gwldcore.apply_grm_bed_panel_mailman(
                        bed_prefix=self.bed_prefix,
                        fam_path=self.fam_path,
                        nsnps=int(self.nsnps),
                        step_size=int(self.step_size),
                        row_sel=(self.row_sel if self.row_sel is not None else None),
                        ddof=int(self.ddof),
                        inv_all=inv_all,
                        panel_in=Y1,
                        panel_out=Y2,
                        C=(C_mom if C_mom is not None else None),
                        R=(R_mom if R_mom is not None else None),
                        impute_seed=int(self.impute_seed),
                    )
                else:
                    gwldcore.apply_grm_bed_panel(
                        bed_prefix=self.bed_prefix,
                        fam_path=self.fam_path,
                        nsnps=int(self.nsnps),
                        step_size=int(self.step_size),
                        row_sel=(self.row_sel if self.row_sel is not None else None),
                        ddof=int(self.ddof),
                        inv_all=inv_all,
                        panel_in=Z,
                        panel_out=Y1,
                        C=(C_mom if C_mom is not None else None),
                        R=(R_mom if R_mom is not None else None),
                        impute_mode=self.impute_method,
                        impute_seed=int(self.impute_seed),
                    )
                    gwldcore.apply_grm_bed_panel(
                        bed_prefix=self.bed_prefix,
                        fam_path=self.fam_path,
                        nsnps=int(self.nsnps),
                        step_size=int(self.step_size),
                        row_sel=(self.row_sel if self.row_sel is not None else None),
                        ddof=int(self.ddof),
                        inv_all=inv_all,
                        panel_in=Y1,
                        panel_out=Y2,
                        C=(C_mom if C_mom is not None else None),
                        R=(R_mom if R_mom is not None else None),
                        impute_mode=self.impute_method,
                        impute_seed=int(self.impute_seed),
                    )
        finally:
            _clear_gwld_native_scratch()

        k1_each = np.sum(Z * Y1, axis=0, dtype=np.float64)
        k2_each = np.sum(Y1 * Y1, axis=0, dtype=np.float64)
        k3_each = np.sum(Y1 * Y2, axis=0, dtype=np.float64)
        k4_each = np.sum(Y2 * Y2, axis=0, dtype=np.float64)

        trace_K_probe = float(k1_each.mean())
        trace_K2_probe = float(k2_each.mean())
        trace_K3_probe = float(k3_each.mean())
        trace_K4_probe = float(k4_each.mean())

        trace_K_probe_se = float(k1_each.std(ddof=1) / np.sqrt(q)) if q > 1 else 0.0
        trace_K2_probe_se = float(k2_each.std(ddof=1) / np.sqrt(q)) if q > 1 else 0.0
        trace_K3_probe_se = float(k3_each.std(ddof=1) / np.sqrt(q)) if q > 1 else 0.0
        trace_K4_probe_se = float(k4_each.std(ddof=1) / np.sqrt(q)) if q > 1 else 0.0

        trace_K2_used = float(trace_k2_from_ldscore)
        t0_rank = float(trace_K2_used - proj_rank)
        t1_rank = float(trace_K3_probe - 2.0 * trace_K2_used + proj_rank)
        t2_rank = float(trace_K4_probe - 2.0 * trace_K3_probe + trace_K2_used)

        alpha_probe = float(trace_K_probe / proj_rank)
        t0_probealpha = float(trace_K2_used - (trace_K_probe * trace_K_probe) / proj_rank)
        t1_probealpha = float(trace_K3_probe - 2.0 * alpha_probe * trace_K2_used + (alpha_probe * alpha_probe) * trace_K_probe)
        t2_probealpha = float(trace_K4_probe - 2.0 * alpha_probe * trace_K3_probe + (alpha_probe * alpha_probe) * trace_K2_used)

        alpha_probe_err = float(abs(alpha_probe - 1.0))
        k2_probe_relerr = float(abs(trace_K2_probe - trace_K2_used) / max(abs(trace_K2_used), 1e-12))
        s4_rank = float(t2_rank - 2.0 * t1_rank + t0_rank)
        delta_reff_rank = float((t0_rank * t0_rank) / s4_rank) if np.isfinite(s4_rank) and s4_rank > 0.0 else np.nan

        alpha_flag = "OK" if alpha_probe_err <= 5e-3 else ("WARN" if alpha_probe_err <= 1e-2 else "BAD")
        mc_flag = "OK" if k2_probe_relerr <= 5e-2 else ("WARN" if k2_probe_relerr <= 1e-1 else "BAD")
        if np.isfinite(delta_reff_rank):
            spike_flag = "LOW_EFFECTIVE_RANK" if delta_reff_rank < 50.0 else ("MODERATE" if delta_reff_rank < 200.0 else "DIFFUSE")
        else:
            spike_flag = "NA"

        out_df = pd.DataFrame([{
            "nsnps": int(self.nsnps), "proj_rank": proj_rank, "num_probes": q, "probe_seed": probe_seed,
            "trace_K_probe": trace_K_probe, "trace_K_probe_se": trace_K_probe_se,
            "trace_K_target_rank": proj_rank, "trace_K2_from_ldscore": trace_K2_used,
            "trace_K2_probe": trace_K2_probe, "trace_K2_probe_se": trace_K2_probe_se,
            "trace_K3_probe": trace_K3_probe, "trace_K3_probe_se": trace_K3_probe_se,
            "trace_K4_probe": trace_K4_probe, "trace_K4_probe_se": trace_K4_probe_se,
            "alpha_rank": 1.0, "alpha_probe": alpha_probe,
            "t0_rank": t0_rank, "t1_rank": t1_rank, "t2_rank": t2_rank,
            "t0_probealpha": t0_probealpha, "t1_probealpha": t1_probealpha, "t2_probealpha": t2_probealpha,
            "alpha_probe_err": alpha_probe_err, "k2_probe_relerr": k2_probe_relerr,
            "delta_reff_rank": delta_reff_rank, "alpha_flag": alpha_flag, "mc_flag": mc_flag, "spike_flag": spike_flag,
        }])

        kmom_out = f"{self.outpath}.gw.kmoments"
        out_df.to_csv(kmom_out, sep="\t", index=False, float_format="%.10e")
        row = out_df.iloc[0]
        self.log._log(f"[kmom] Saved higher-order GRM moments to: {kmom_out}")
        self.log._log(
            "[kmom] "
            f"tr(K) probe={row['trace_K_probe']:.8e} (mcse {row['trace_K_probe_se']:.3e}), "
            f"target rank={row['trace_K_target_rank']:.8e}, "
            f"tr(K^2) used={row['trace_K2_from_ldscore']:.8e}, "
            f"tr(K^2) probe={row['trace_K2_probe']:.8e} (mcse {row['trace_K2_probe_se']:.3e}), "
            f"tr(K^3)={row['trace_K3_probe']:.8e} (mcse {row['trace_K3_probe_se']:.3e}), "
            f"tr(K^4)={row['trace_K4_probe']:.8e} (mcse {row['trace_K4_probe_se']:.3e})"
        )
        self.log._log(
            "[kmom] "
            f"alpha_rank=1.00000000e+00, alpha_probe={row['alpha_probe']:.8e}, "
            f"t0_rank={row['t0_rank']:.8e}, t1_rank={row['t1_rank']:.8e}, t2_rank={row['t2_rank']:.8e}, "
            f"t0_probealpha={row['t0_probealpha']:.8e}, t1_probealpha={row['t1_probealpha']:.8e}, t2_probealpha={row['t2_probealpha']:.8e}"
        )
        self.log._log(
            "[kmom:diag] "
            f"alpha_probe_err={alpha_probe_err:.3e} [{alpha_flag}] ; "
            f"k2_probe_relerr={k2_probe_relerr:.3%} [{mc_flag}] ; "
            f"delta_reff_rank={delta_reff_rank:.3g} [{spike_flag}]"
        )

        return out_df.iloc[0].to_dict()
