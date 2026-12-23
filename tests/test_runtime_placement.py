"""Device names and CPU placement at startup."""
import json
import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("value,expected", [
    ("cpu", "cpu"), ("auto", "auto"), ("cuda", "cuda"), ("cuda:0", "cuda:0"), (" CUDA:12 ", "cuda:12"),
    ("cuda:01", "cuda:1"), ("cuda:1,0", "cuda:1,0"),
])
def test_device_names(value, expected):
    from summit.cli import build_parser
    assert build_parser().parse_args(["--device", value]).device == expected


@pytest.mark.parametrize("value", ["gpu", "", "cuda:", "cuda:x", "cuda:-1", "cuda:1:2", "cpu:0", "cuda0", "cuda:1,1"])
def test_unknown_devices_stop(value):
    from summit.cli import build_parser
    from summit.core.devices import parse_device
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(["--device", value])
    assert error.value.code == 2
    with pytest.raises(ValueError, match="device must be cpu, auto, cuda, or cuda:N"):
        parse_device(value)


def test_decoding_stays_within_the_compute_threads_and_the_launch_cpus():
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < 4:
        pytest.skip("needs four allowed CPUs")
    code = f"""
import json, os
os.sched_setaffinity(0, {allowed[:4]!r})
from summit.ldscore import gw_ldscore
decode = {{}}
for threads, cap in ((2, 32), (None, 3), (None, 32), (8, 32)):
    gw_ldscore.apply_env({{"num_threads": threads, "decode_threads_cap": cap, "force_affinity_all": True}})
    decode[f"{{threads}}/{{cap}}"] = int(os.environ["SUMMIT_DECODE_THREADS"])
print(json.dumps({{"decode": decode, "cpus": sorted(os.sched_getaffinity(0))}}))
"""
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.pop("SUMMIT_DECODE_THREADS", None)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    result = json.loads(out.stdout.strip().splitlines()[-1])
    # --num-threads bounds decoding; without it the four launch CPUs do. An 8-thread request does not widen it.
    assert result["decode"] == {"2/32": 2, "None/3": 3, "None/32": 4, "8/32": 4}
    assert result["cpus"] == allowed[:4]                           # the launch mask is kept


def test_a_gpu_that_is_not_there_stops(tmp_path):
    """--device cuda never falls back to the CPU without a word."""
    pytest.importorskip("bed_reader")
    from summit.core.products_cuda import gpu_count
    if gpu_count():
        pytest.skip("this machine has a GPU")
    run = subprocess.run([sys.executable, "-m", "summit", "--geno", str(tmp_path / "g"), "--device", "cuda",
                          "--out", str(tmp_path / "o")], capture_output=True, text=True)
    assert run.returncode == 2 and ("CuPy" in run.stderr or "no usable NVIDIA GPU" in run.stderr)
    run = subprocess.run([sys.executable, "-m", "summit", "--h2", str(tmp_path / "s"), "--device", "cuda",
                          "--out", str(tmp_path / "o")], capture_output=True, text=True)
    assert run.returncode == 2 and "genome-wide LD scores" in run.stderr
