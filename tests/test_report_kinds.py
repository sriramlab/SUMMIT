"""summit report through the registry of file kinds: model files, functions of their parameters, release checks and the
hand-offs (synthetic files only; nothing here holds data on people, and outputs are checked to carry counts only)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from summit.core import artifacts
from summit.core.model import GENETIC_COVARIANCE, Model, block_definition, matrix_group, write_model
from summit.entrypoint import main

import gwas_helpers as H


def _model(path, *, seed=1, counts=None, snp_axis=None, crossblock=False):
    rng = np.random.default_rng(seed)
    B = 25
    estimate = np.array([0.3, 0.2, 0.05, 0.1])
    blocks, w = block_definition(B, sizes=np.arange(40, 40 + B), rule="contiguous", snp_axis=snp_axis)
    m = Model(parameters=["h2", "o_ii", "o_ia", "o_aa"], estimate=estimate,
              replicates=estimate + 0.01 * rng.normal(size=(B, 4)), block_weights=w, blocks=blocks,
              groups={"omega": matrix_group(["intercept", "age"], np.array([[1, 2], [2, 3]]), axis_name="feature",
                                            role=GENETIC_COVARIANCE, component="total")},
              added={"crossblock": 1e-5 * np.eye(4)} if crossblock else {}, keywords=["gxe"], status="experimental",
              traits=["ldl"], counts=counts or {})
    return write_model(path, m)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    from summit.gwas.run import run_sumstats

    tmp = tmp_path_factory.mktemp("bundle")
    d = H.synthetic(tmp, n=300, m=80, seed=3)
    out = run_sumstats(geno=str(d["prefix"]), pheno=str(tmp / "pheno.tsv"), covar=str(tmp / "covar.tsv"),
                       out=str(tmp / "gw"), binary=True, quiet=True)
    return Path(out), d


def test_registry_order_and_resolution(tmp_path):
    import summit.commands.kinds  # noqa: F401  (registers the kinds)

    names = [k.name for k in artifacts.KINDS]
    assert names[:8] == ["sumstats", "genes", "loco", "gwas-parts", "run", "model", "units", "pgs"] and names[-1] == "participant"
    path = _model(tmp_path / "fit")
    kind, resolved = artifacts.find(tmp_path / "fit")
    assert kind.name == "model" and resolved == path
    assert artifacts.find(tmp_path / "nothing")[0] is None
    # a later kind goes where it is declared: here before the hand-offs
    toy = artifacts.Kind("toykind", "toy (OUT.toy)", lambda p: (p / "toy.json").is_file(), lambda p: {},
                         lambda d, out: 0)
    try:
        artifacts.register(toy, before="pgs")
        (tmp_path / "u").mkdir()
        (tmp_path / "u" / "toy.json").write_text("{}")
        assert artifacts.find(tmp_path / "u")[0].name == "toykind"
        assert [k.name for k in artifacts.KINDS].index("toykind") == names.index("pgs")
    finally:
        artifacts.KINDS[:] = [k for k in artifacts.KINDS if k.name != "toykind"]


def test_report_describes_a_model(tmp_path, capsys):
    path = _model(tmp_path / "fit", crossblock=True)
    assert main(["report", str(path)]) == 0
    text = capsys.readouterr().out
    assert text.startswith(f"{path}: model (schema 1), aggregate statistics only")
    assert "summit fit gxe" in text and "status: experimental" in text and "effective number of blocks" in text
    assert "omega" in text and "genetic covariance (total)" in text and "between-block covariance: yes" in text
    assert main(["report", str(tmp_path / "fit"), "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["kind"] == "model" and [p["name"] for p in d["parameters"]] == ["h2", "o_ii", "o_ia", "o_aa"]


def test_functions_print_and_write_a_table(tmp_path, capsys):
    path = _model(tmp_path / "fit")
    assert main(["report", str(path), "--function", "ratio=omega['age', 'age'] / omega[0, 0]",
                 "--function", "h=h2", "--out", str(tmp_path / "res")]) == 0
    text = capsys.readouterr().out
    assert "functions of" in text and re.search(r"ratio\s+0\.5\s", text) and "jackknife blocks: one fit" in text
    rows = (tmp_path / "res.functions.tsv").read_text().splitlines()
    head = rows[0].split("\t")
    assert head[:4] == ["name", "expression", "estimate", "se"] and len(rows) == 3
    assert float(rows[2].split("\t")[head.index("estimate")]) == 0.3
    # never replaced
    assert main(["report", str(path), "--function", "h=h2", "--out", str(tmp_path / "res")]) == 2
    assert "already exists" in capsys.readouterr().err
    assert main(["report", str(path), "--function", "h=h2", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out[0]["name"] == "h" and out[0]["df"] > 0


def test_functions_across_models(tmp_path, capsys):
    a = _model(tmp_path / "a", seed=1, snp_axis="ref")
    b = _model(tmp_path / "b", seed=2, snp_axis="ref")
    c = _model(tmp_path / "c", seed=3)
    assert main(["report", "--model", f"a={a}", "--model", f"b={b}", "--function", "d=a.h2 - b.h2"]) == 0
    assert "paired by block (a, b)" in capsys.readouterr().out
    assert main(["report", str(a), "--model", f"c={c}", "--function", "d=h2 - c.h2"]) == 0
    text = capsys.readouterr().out
    assert "independent fits" in text and "the SE assumes independent fits" in text


@pytest.mark.parametrize("argv, message", [
    (["--function", "x=h2"], "give a SUMMIT output"),
    (["{model}", "--function", "x=h2 +"], "not a valid expression"),
    (["{model}", "--function", "x=nope"], "no parameter"),
    (["{model}", "--function", "x=h2", "--function", "x=o_ii"], "given twice"),
    (["{model}", "--model", "a={model}"], "add --function"),
    (["{model}", "--out", "x"], "add --function"),
    (["{model}", "--min-count", "5"], "goes with --release-check"),
    (["{model}", "--release-check", "--min-count", "0"], "1 or more"),
    (["{model}", "--release-check", "--function", "x=h2"], "checks one file"),
    (["--model", "a={model}", "--model", "a={model}", "--function", "x=a.h2"], "given twice"),
    (["--model", "a{model}", "--function", "x=a.h2"], "LABEL=PATH"),
])
def test_errors_are_one_line(tmp_path, capsys, argv, message):
    path = str(_model(tmp_path / "fit"))
    assert main(["report", *[a.replace("{model}", path) for a in argv]]) == 2
    err = capsys.readouterr().err
    assert message in err and err.count("\n") == 1


def test_function_on_a_file_that_is_not_a_model(bundle, capsys):
    path, _ = bundle
    assert main(["report", str(path), "--function", "x=h2"]) == 2
    assert "not a model" in capsys.readouterr().err


def test_release_check_of_models(tmp_path, capsys):
    clean = _model(tmp_path / "clean", counts={"people in the fit of ldl": 5000})
    assert main(["report", str(clean), "--release-check"]) == 0
    out = capsys.readouterr().out
    assert "nothing flagged" in out and "1 count field(s) checked against the minimum 20" in out
    small = _model(tmp_path / "small", counts={"people in the fit of ldl": 12, "people in the reference": 900})
    assert main(["report", str(small), "--release-check"]) == 1
    out = capsys.readouterr().out
    assert "flagged: people in the fit of ldl: 12" in out and "reference" not in out.split("flagged:")[-1]
    assert main(["report", str(small), "--release-check", "--min-count", "10"]) == 0
    capsys.readouterr()


def test_release_check_of_summary_statistics(bundle, capsys):
    path, data = bundle
    assert main(["report", str(path), "--release-check"]) == 1
    out = capsys.readouterr().out
    assert "variants with a minor-allele count from 1 to below 20" in out and "do not release" in out
    assert not re.search(r"\bf?p\d+\b", out)                       # counts only, no identifiers
    from summit.gwas.bundle import Bundle
    b = Bundle(path)
    af, n = b.array("af"), b.array("n")
    mac = np.rint(2 * n * np.minimum(af, 1 - af))
    for t, name in enumerate(b.traits):
        expect = int(np.sum((mac[t] >= 1) & (mac[t] < 20)))
        if expect:
            assert f"flagged: {name}: variants with a minor-allele count from 1 to below 20: {expect}" in out
    cases = {t["name"]: t.get("n_cases") for t in b.manifest["traits"] if t.get("n_cases") is not None}
    for name, k in cases.items():
        assert (f"flagged: {name}: cases: {k}" in out) == (0 < k < 20)


def test_release_check_refuses_files_with_people(bundle, tmp_path, capsys):
    _, data = bundle
    fam = Path(str(data["prefix"]) + ".fam")
    assert main(["report", str(fam), "--release-check"]) == 1
    out = capsys.readouterr().out
    assert "participant-level" in out and "cannot be released" in out
    assert main(["report", str(fam)]) == 2
    assert "holds data on people" in capsys.readouterr().err
    bed = Path(str(data["prefix"]) + ".bed")
    assert main(["report", str(bed), "--release-check"]) == 1
    capsys.readouterr()
    regions = tmp_path / "regions.bed"
    regions.write_text("chr1\t100\t200\n")
    assert main(["report", str(regions), "--release-check"]) == 2         # not PLINK genotypes, and not known
    assert "cannot be checked" in capsys.readouterr().err
    table = tmp_path / "pheno.tsv"
    table.write_text("FID\tIID\ty\n")
    assert main(["report", str(table), "--release-check"]) == 2
    assert main(["report", str(table)]) == 2
    capsys.readouterr()


def test_release_check_of_handoffs(tmp_path, capsys):
    for mode, n, code, said in (("composable", 5000, 1, "participant-level"), ("aggregate", 15, 1, "flagged"),
                                ("aggregate", 5000, 0, "nothing flagged")):
        path = tmp_path / f"{mode}{n}.generalized-gxe-variant-ldscore-v1.npz"
        manifest = {"publication_mode": mode, "axes": {"samples": {"count": n}}}
        np.savez(path, manifest_json=np.array(json.dumps(manifest)))
        assert main(["report", str(path), "--release-check"]) == code
        assert said in capsys.readouterr().out
    path = tmp_path / "rare.generalized-gxe-variant-ldscore-v1.npz"
    head = np.array(json.dumps({"publication_mode": "aggregate", "axes": {"samples": {"count": 5000}}}))
    copies = np.array([0, 10000, 5000, 1, 19, 20, 10000 - 3])
    np.savez(path, manifest_json=head, affine_mean=copies / 5000, directional_ldscores=np.ones((7, 1)))
    assert main(["report", str(path), "--release-check"]) == 1
    assert "minor-allele count from 1 to below 20: 3" in capsys.readouterr().out
    np.savez(path, manifest_json=head, affine_mean=copies[[0, 1, 2, 5]] / 5000)
    assert main(["report", str(path), "--release-check"]) == 0
    np.savez(path, manifest_json=head, directional_ldscores=np.ones((7, 1)))
    assert main(["report", str(path), "--release-check"]) == 1
    assert "allele counts the file does not hold: 7" in capsys.readouterr().out
    pgs = tmp_path / "weights"
    pgs.mkdir()
    (pgs / "COMPLETE.json").write_text(json.dumps({"kind": "summit.prediction.models"}))
    (pgs / "manifest.json").write_text(json.dumps({"traits": [{}], "run_report": {"plan": {"union_samples": 12}}}))
    assert main(["report", str(pgs), "--release-check"]) == 1
    assert "flagged: people in the fit (all traits): 12" in capsys.readouterr().out


def test_unknown_files(tmp_path, capsys):
    assert main(["report", str(tmp_path / "nothing_here")]) == 2
    err = capsys.readouterr().err
    assert "nothing_here: no such file, and no SUMMIT output has this --out" in err
    (tmp_path / "fits.log").write_text("x")
    assert main(["report", str(tmp_path / "fits")]) == 2
    assert "the files that start with it are fits.log" in capsys.readouterr().err
    assert main(["report", str(tmp_path / "fits.log")]) == 2
    err = capsys.readouterr().err
    assert "is not a file this version of summit report reads" in err and "model file (OUT.model.npz)" in err


def test_handoffs_run_their_inspect_commands(tmp_path, monkeypatch):
    import summit.commands.translate as translate

    calls = []
    monkeypatch.setattr(translate, "run_engine", lambda tokens: calls.append(list(tokens)) or 0)
    pgs = tmp_path / "weights"
    pgs.mkdir()
    (pgs / "COMPLETE.json").write_text(json.dumps({"kind": "summit.prediction.models"}))
    ref = tmp_path / "r.generalized-gxe-variant-ldscore-v1.npz"
    np.savez(ref, manifest_json=np.array("{}"))
    for argv, tokens in (([str(pgs)], ["pgs", "inspect", str(pgs)]), ([str(pgs), "--json"], ["pgs", "inspect", str(pgs)]),
                         ([str(ref)], ["reference", "inspect", str(ref)])):
        assert main(["report", *argv]) == 0
        assert calls[-1] == tokens


def test_fits_that_read_as_models(tmp_path, capsys):
    from summit.context.oracle import omegas_to_coefficients
    from summit.context.spec import ContextComponentIndex, ContextPairIndex
    from test_model_adapters import _matrix

    rng = np.random.default_rng(2)
    idx = ContextComponentIndex(annotation_names=("c0",), pair_index=ContextPairIndex(2))
    om = np.array([[[0.3, 0.02], [0.02, 0.01]]])
    coef = omegas_to_coefficients(om, idx)
    np.savez(tmp_path / "fit.npz", omega=om, coefficients=coef, loo_coefficients=coef + 0.001 * rng.normal(size=(8, 3)))
    assert main(["report", str(tmp_path / "fit.npz")]) == 0
    assert "read as a model from a SUMMIT-GxE fit.npz" in capsys.readouterr().out
    assert main(["report", str(tmp_path / "fit.npz"), "--function", "r=omega[1, 1] / omega[0, 0]"]) == 0
    assert re.search(r"r\s+0\.0333333", capsys.readouterr().out)
    path, _ = _matrix(tmp_path)
    assert main(["report", path]) == 0
    assert "read as a model from a cross-quantile matrix" in capsys.readouterr().out
