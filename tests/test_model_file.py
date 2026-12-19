"""The model file (summit.core.model): writing, strict reading, block definitions and pairing, on synthetic numbers."""
from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest

from summit.core import jackknife
from summit.core.model import (GENETIC_COVARIANCE, Group, Model, ModelError, block_definition, describe, is_model,
                               matrix_group, model_path, pairable, read_model, show, unique_identifiers, write_model)


def _model(rng=None, B=12, crossblock=True, snp_axis=None, sizes=None):
    rng = rng or np.random.default_rng(5)
    labels = ["intercept", "age"]
    # omega over two classes: parameters omega_c0 (3) and omega_c1 (3), then two residual terms
    names = ["o0_ii", "o0_ia", "o0_aa", "o1_ii", "o1_ia", "o1_aa", "psi_0", "psi_1"]
    p = len(names)
    estimate = rng.normal(size=p)
    replicates = estimate + 0.05 * rng.normal(size=(B, p))
    by_class = np.array([[[0, 1], [1, 2]], [[3, 4], [4, 5]]])
    groups = {"omega": matrix_group(labels, np.moveaxis(by_class, 0, -1), axis_name="feature",
                                    role=GENETIC_COVARIANCE, component="total"),
              "omega_by_class": Group(axes=(("c0", "c1"), tuple(labels), tuple(labels)), index=by_class,
                                      axis_names=("class", "feature", "feature")),
              "psi": Group(axes=(("r0", "r1"),), index=np.array([6, 7]), axis_names=("residual term",))}
    sizes = np.arange(10, 10 + B) if sizes is None else sizes
    blocks, weights = block_definition(B, weights="sizes", sizes=sizes, rule="contiguous", n_snps=int(np.sum(sizes)),
                                       snp_axis=snp_axis, weights_source="test")
    W = rng.normal(size=(p, p))
    return Model(parameters=names, estimate=estimate, replicates=replicates, block_weights=weights, blocks=blocks,
                 groups=groups, added={"crossblock": 1e-4 * W @ W.T} if crossblock else {},
                 extra={"normal_matrix": np.eye(p)}, keywords=["gxe", "nxe"], status="experimental",
                 traits=["ldl"], features=labels, classes=["c0", "c1"], sample={"n": 5000},
                 counts={"people in the fit of ldl": 5000}, source={"made_from": "test"}, notes=["a note"])


def test_round_trip_keeps_every_array_and_the_header(tmp_path):
    m = _model()
    path = write_model(tmp_path / "fit", m)
    assert path == tmp_path / "fit.model.npz" and is_model(path)
    with np.load(path, allow_pickle=False) as archive:          # readable without pickle
        assert set(archive.files) == {"header", "estimate", "replicates", "block_weights", "crossblock",
                                      "extra_normal_matrix"}
        header = json.loads(str(archive["header"].item()))
    assert header["summit_file"] == "model" and header["schema"] == 1 and header["content"] == "aggregate"
    assert header["command"] == "fit" and header["keywords"] == ["gxe", "nxe"] and header["status"] == "experimental"
    assert header["parameters"] == m.parameters and header["arrays"]["replicates"] == [12, 8]
    assert header["blocks"]["fingerprint"] is None and header["blocks"]["n_blocks"] == 12
    r = read_model(path)
    for name in ("estimate", "replicates", "block_weights", "crossblock"):
        np.testing.assert_array_equal(getattr(r, name), getattr(m, name))
    assert list(r.added) == ["crossblock"]
    np.testing.assert_array_equal(r.extra["normal_matrix"], np.eye(8))
    assert r.groups["omega"].axes == m.groups["omega"].axes and r.counts == m.counts
    np.testing.assert_array_equal(r.group_values("omega_by_class").sum(0), r.group_values("omega"))
    assert not list(tmp_path.glob("*.tmp*"))
    with pytest.raises(FileExistsError, match="already exists"):
        write_model(path, m)
    write_model(path, m, overwrite=True)


def test_jackknife_is_the_size_weighted_formula_and_crossblock_adds():
    m = _model()
    expect = jackknife.delete_one(m.estimate, m.replicates, np.arange(10, 22))
    np.testing.assert_allclose(m.jackknife().covariance, expect.covariance, rtol=1e-13)
    np.testing.assert_allclose(m.covariance(), expect.covariance + m.crossblock, rtol=1e-13)
    assert m.n_eff == pytest.approx(expect.n_eff)


def test_group_values_and_positions():
    m = _model()
    g = m.groups["omega"]
    assert g.position(("age", "intercept")) == (1, 0) and g.position((1, 1)) == (1, 1)
    np.testing.assert_array_equal(g.terms((0, 1)), [1, 4])
    assert m.group_values("omega")[0, 1] == pytest.approx(m.estimate[1] + m.estimate[4])
    with pytest.raises(ModelError, match="no label 'bmi'"):
        g.position(("bmi", "age"))
    with pytest.raises(ModelError, match="2 subscripts"):
        g.position(("age",))
    empty = Group(axes=(("a", "b"),), index=np.array([[0], [-1]]))
    assert np.isnan(empty.values(np.array([1.0]))[1])


def _rewrite(path, tmp_path, change_header=None, arrays=None, name="bad.model.npz"):
    with np.load(path, allow_pickle=False) as archive:
        header = json.loads(str(archive["header"].item()))
        data = {k: archive[k] for k in archive.files if k != "header"}
    if change_header:
        change_header(header)
    if arrays:
        arrays(data)
    out = tmp_path / name
    np.savez(out, header=np.array(json.dumps(header)), **data)
    return out


@pytest.mark.parametrize("change, arrays, message", [
    (lambda h: h.update(schema=3), None, "newer than this SUMMIT reads"),
    (None, lambda d: d.update(person=np.eye(8)), "not listed: person"),
    (lambda h: h["arrays"].__setitem__("added_probe", [8, 8]), lambda d: d.update(added_probe=np.eye(8)),
     "unknown arrays added_probe"),
    (lambda h: h.update(content="participant-level"), None, "aggregate statistics only"),
    (lambda h: h.update(summit_file="sumstats"), None, "not a model file"),
    (lambda h: h.pop("blocks"), None, "lacks blocks"),
    (lambda h: h["parameters"].__setitem__(1, "o0_ii"), None, "repeat"),
    (lambda h: h["parameters"].__setitem__(1, "a b"), None, "identifiers"),
    (lambda h: h["groups"]["psi"].__setitem__("index", [[6], [8]]), None, "outside"),
    (lambda h: h["blocks"].__setitem__("fingerprint", "0" * 64), None, "fingerprint"),
    (lambda h: h["counts"].__setitem__("people", 2.5), None, "whole number"),
    (None, lambda d: d.update(extra_more=np.zeros(2)), "not listed: extra_more"),
    (None, lambda d: d.pop("crossblock"), "missing: crossblock"),
    (None, lambda d: d.update(block_weights=d["block_weights"] * 2), "sum to one"),
    (None, lambda d: d.update(estimate=d["estimate"].astype(np.float32)), "float64"),
])
def test_reading_is_strict(tmp_path, change, arrays, message):
    path = write_model(tmp_path / "ok", _model())
    bad = _rewrite(path, tmp_path, change, arrays)
    with pytest.raises(ModelError, match=message) as error:
        read_model(bad)
    assert str(error.value).startswith(str(bad)) and "\n" not in str(error.value)


def test_not_a_model(tmp_path):
    (tmp_path / "x.npz").write_bytes(b"not a zip")
    with pytest.raises(ModelError, match="not an .npz"):
        read_model(tmp_path / "x.npz")
    np.savez(tmp_path / "y.npz", a=np.zeros(2))
    assert not is_model(tmp_path / "y.npz") and not is_model(tmp_path / "missing.npz")
    with pytest.raises(ModelError, match="no header"):
        read_model(tmp_path / "y.npz")
    with pytest.raises(FileNotFoundError):
        read_model(tmp_path / "missing.model.npz")


def test_block_definitions_fingerprints_and_pairing():
    a, wa = block_definition(4, sizes=[1, 2, 3, 4], rule="contiguous", snp_axis="abc")
    np.testing.assert_allclose(wa, [0.1, 0.2, 0.3, 0.4])
    b, _ = block_definition(4, sizes=[1, 2, 3, 4], rule="contiguous", snp_axis="abc")
    c, _ = block_definition(4, sizes=[1, 2, 3, 4], rule="contiguous", snp_axis="abd")
    assert a["fingerprint"] == b["fingerprint"] != c["fingerprint"] and len(a["fingerprint"]) == 64
    none, we = block_definition(4, weights="equal", rule="balanced")
    assert none["fingerprint"] is None and np.allclose(we, 0.25)
    with pytest.raises(ModelError, match="needs the block sizes"):
        block_definition(4)
    with pytest.raises(ModelError, match="at least two"):
        block_definition(1, weights="equal")
    m1, m2 = _model(snp_axis="axis1"), _model(np.random.default_rng(9), snp_axis="axis1")
    assert pairable(m1, m2)
    assert not pairable(m1, _model(snp_axis="axis2")) and not pairable(_model(), _model())


def test_names_and_paths():
    assert unique_identifiers(["a-b", "a b", "1x"]) == ["a_b", "a_b_2", "p1x"]
    assert model_path("out/x").name == "x.model.npz" and model_path("out/x.model.npz").name == "x.model.npz"


def test_describe_and_show(tmp_path, capsys):
    path = write_model(tmp_path / "fit", _model())
    d = describe(read_model(path))
    assert d["n_eff"] == pytest.approx(read_model(path).n_eff) and d["crossblock"]
    assert [g["name"] for g in d["groups"]] == ["omega", "omega_by_class", "psi"]
    import io
    out = io.StringIO()
    assert show(d, out) == 0
    text = out.getvalue()
    assert text.startswith(f"{path}: model (schema 1), aggregate statistics only")
    assert "made by summit" in text and "summit fit gxe nxe" in text and "status: experimental" in text
    assert "between-block covariance: yes" in text and "omega" in text and "note: a note" in text
    assert zipfile.is_zipfile(path)


def test_named_added_covariances_are_schema_2_and_add(tmp_path):
    m = _model()
    p = m.n_parameters
    m.added = {"probe": 2e-3 * np.eye(p), "crossblock": m.crossblock, "person_level": 1e-3 * np.eye(p)}
    m.validate()
    assert list(m.added) == ["crossblock", "person_level", "probe"]          # the order of ADDED_TERMS
    path = write_model(tmp_path / "fit", m)
    with np.load(path, allow_pickle=False) as archive:
        assert {"added_crossblock", "added_person_level", "added_probe"} <= set(archive.files)
        assert "crossblock" not in archive.files and json.loads(str(archive["header"].item()))["schema"] == 2
    r = read_model(path)
    assert list(r.added) == ["crossblock", "person_level", "probe"]
    for name in r.added:
        np.testing.assert_array_equal(r.added[name], m.added[name])
    jk = r.jackknife().covariance
    np.testing.assert_allclose(r.covariance(), jk + m.crossblock + 1e-3 * np.eye(p) + 2e-3 * np.eye(p), rtol=1e-13)
    np.testing.assert_allclose(r.covariance(["crossblock", "probe"]), jk + m.crossblock + 2e-3 * np.eye(p),
                               rtol=1e-13)
    assert r.added_covariance(["nothing"]) is None
    # a schema-1 header cannot carry the named arrays
    bad = _rewrite(path, tmp_path, lambda h: h.update(schema=1))
    with pytest.raises(ModelError, match="unknown arrays added_crossblock"):
        read_model(bad)
    d = describe(r)
    assert d["added"] == ["crossblock", "person_level", "probe"] and d["crossblock"]
    import io
    out = io.StringIO()
    show(d, out)
    text = out.getvalue()
    assert "between-block covariance: yes" in text and "se (jackknife + added)" in text
    assert "also added to the jackknife: person-level, probe (random vectors) covariance" in text
    # without the between-block term
    m.added = {"person_level": 1e-3 * np.eye(p)}
    r = read_model(write_model(tmp_path / "pl", m))
    assert r.crossblock is None and list(r.added) == ["person_level"]
    assert describe(read_model(write_model(tmp_path / "plain", _model())))["added"] == ["crossblock"]


def test_crossblock_only_and_plain_models_stay_schema_1(tmp_path):
    for crossblock in (True, False):
        path = write_model(tmp_path / f"cb{crossblock}", _model(crossblock=crossblock))
        with np.load(path, allow_pickle=False) as archive:
            header = json.loads(str(archive["header"].item()))
            assert header["schema"] == 1 and ("crossblock" in archive.files) == crossblock
            assert not [n for n in archive.files if n.startswith("added_")]
        r = read_model(path)
        assert list(r.added) == (["crossblock"] if crossblock else [])


def test_added_covariances_are_checked():
    m = _model()
    p = m.n_parameters
    for value, message in ((np.ones((p, p + 1)), "probe"), (np.full((p, p), np.nan), "finite"),
                           (np.triu(np.ones((p, p))), "symmetric")):
        m.added = {"probe": value}
        with pytest.raises(ModelError, match=message):
            m.validate()
    m.added = {"a b": np.eye(p)}
    with pytest.raises(ModelError, match="not an identifier"):
        m.validate()
