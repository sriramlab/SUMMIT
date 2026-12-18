"""Outputs appear whole or not at all: a failure while writing leaves the previous file (or none) and no temporary."""

import json
import os

import numpy as np
import pytest

from summit.admixed_ld.bins import write_record
from summit.context.cross_trait_zpass import load_array_artifact, write_array_artifact
from summit.core.io import atomic_path


def test_failed_write_leaves_the_old_file(tmp_path):
    target = tmp_path / "out.tsv"
    target.write_text("old\n")
    with pytest.raises(RuntimeError):
        with atomic_path(target) as tmp:
            open(tmp, "w").write("half")
            raise RuntimeError("killed")
    assert target.read_text() == "old\n"
    assert os.listdir(tmp_path) == ["out.tsv"]
    with atomic_path(target) as tmp:
        assert tmp.endswith(".tsv")
        open(tmp, "w").write("new\n")
    assert target.read_text() == "new\n" and os.listdir(tmp_path) == ["out.tsv"]


def test_array_artifact_is_exclusive_and_whole(tmp_path, monkeypatch):
    path = tmp_path / "a.npz"
    write_array_artifact(path, kind="k", arrays={"x": np.arange(3)}, provenance={"run": 1})
    arrays, provenance = load_array_artifact(path, kind="k")
    assert arrays["x"].tolist() == [0, 1, 2] and provenance == {"run": 1}
    with pytest.raises(FileExistsError):
        write_array_artifact(path, kind="k", arrays={"x": np.arange(4)}, provenance={"run": 2})
    assert load_array_artifact(path, kind="k")[0]["x"].size == 3

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez", broken)
    with pytest.raises(OSError):
        write_array_artifact(tmp_path / "b.npz", kind="k", arrays={"x": np.arange(3)}, provenance={"run": 3})
    assert sorted(os.listdir(tmp_path)) == ["a.npz"]


def test_bins_record_text_is_unchanged(tmp_path):
    record = {"bins": [1, 2], "note": "x"}
    write_record(str(tmp_path / "r.bins.json"), record)
    assert (tmp_path / "r.bins.json").read_text() == json.dumps(record, indent=1)
