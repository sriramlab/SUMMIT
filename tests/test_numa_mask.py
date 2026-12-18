"""NUMA CPU binding may narrow the CPU mask a run inherits but never widen it."""

import os

import pytest

from summit.ldscore.gw_ldscore import cpunodebind_would_widen, numa_node_cpus


def _fake_sysfs(root, layout):
    for node, cpus in layout.items():
        (root / f"node{node}").mkdir(parents=True)
        (root / f"node{node}" / "cpulist").write_text(cpus + "\n")


def test_node_cpus_from_sysfs(tmp_path):
    _fake_sysfs(tmp_path, {0: "0-3,8-11", 1: "4-7,12-15"})
    assert numa_node_cpus("all", root=str(tmp_path)) == set(range(16))
    assert numa_node_cpus("1", root=str(tmp_path)) == {4, 5, 6, 7, 12, 13, 14, 15}
    assert numa_node_cpus("2", root=str(tmp_path)) is None


def test_binding_that_adds_cpus_is_refused():
    node0 = {0, 1, 2, 3}
    # a caller that excluded CPUs 0-1 keeps its mask
    assert cpunodebind_would_widen("0", inherited={2, 3, 4}, node_cpus=node0)
    # a caller whose mask covers the node may be narrowed to it
    assert not cpunodebind_would_widen("0", inherited={0, 1, 2, 3, 4, 5}, node_cpus=node0)
    # a node that sysfs does not list: no binding
    assert cpunodebind_would_widen("99", inherited={0, 1})


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="needs Linux affinity")
def test_this_process_mask_is_respected():
    inherited = set(os.sched_getaffinity(0))
    every = numa_node_cpus("all")
    if every is None or inherited >= every:
        pytest.skip("the process may use every CPU of every node")
    assert cpunodebind_would_widen("all")
