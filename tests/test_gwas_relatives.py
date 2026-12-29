"""`summit sumstats --pairs` against the pedigree's matrices written out, and against the statistics without it. Simulated families
only; the device pass runs with NumPy here (set SUMMIT_TEST_DEVICE=cuda to run it on a GPU as well)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from summit.core.tables import TableError
from summit.entrypoint import main
from summit.gwas import bundle as bundle_mod
from summit.gwas import parts
from summit.gwas.engine import Options
from summit.gwas.run import run_sumstats

import gwas_helpers as H
from test_gwas_device import devices  # noqa: F401  (a fixture)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return H.families(tmp_path_factory.mktemp("gwas_relatives"))


def _run(d, name, pairs="pairs.txt", **kw):
    t = d["tmp"]
    options = Options(**{"block": 64, "firth_threshold": 0.02, "precision": "double", **kw.pop("options", {})})
    return bundle_mod.Bundle(run_sumstats(
        geno=str(d["prefix"]), pheno=str(t / "pheno.tsv"), covar=str(t / "covar.tsv"), out=str(t / name), binary=["b"], quiet=True,
        options=options, pairs=str(t / pairs) if pairs else None, **kw))


@pytest.fixture(scope="module")
def runs(data):
    return _run(data, "with"), _run(data, "without", pairs=None)


def _projection(Z):
    Z = np.column_stack([np.ones(len(Z)), Z])
    return np.eye(len(Z)) - Z @ np.linalg.solve(Z.T @ Z, Z.T)


def _residuals(d):
    out = np.zeros_like(d["Y"])
    for t in range(out.shape[1]):
        s = np.isfinite(d["Y"][:, t])
        out[s, t] = _projection(d["covar"][s]) @ d["Y"][s, t]
    return out


def test_standard_errors_have_the_factor_of_the_pedigree(data, runs):
    (a, b), S, residuals = runs, data["S"], _residuals(data)
    for t, name in enumerate(data["names"]):
        s = np.isfinite(data["Y"][:, t])
        P, V, r = _projection(data["covar"][s]), np.eye(s.sum()) + S[np.ix_(s, s)], residuals[s, t]
        factor = r @ V @ r / (r @ r) * np.trace(P) / np.trace(P @ V)
        assert a.relatives["inflation"][name] == pytest.approx(factor, rel=1e-9)
        np.testing.assert_allclose(a.array("se")[t], b.array("se")[t] * np.sqrt(factor), rtol=1e-6)
    for name in ("beta", "af", "n", "overlap_c", "overlap_n"):
        assert np.array_equal(a.array(name), b.array(name), equal_nan=True)


def test_score_tests(data, runs):
    a, b = runs
    factor = a.relatives["score_inflation"]["logistic"]["b"]
    assert 1.1 < factor < 2
    z, before = a.array("logistic_z"), b.array("logistic_z")
    np.testing.assert_allclose(z, before / np.sqrt(factor), rtol=1e-6)
    np.testing.assert_allclose(a.array("logistic_u") / a.array("logistic_info"), b.array("logistic_u") / b.array("logistic_info"), rtol=1e-6)
    np.testing.assert_allclose(np.square(a.array("logistic_u")) / a.array("logistic_info"), np.square(z), rtol=1e-5)
    # the normal score of the P value: divided by the root of the factor where it is small, and by nearly that elsewhere, as these
    # variants are common
    size, ours = (stats.norm.isf(np.asarray(x.array("logistic_p"), float) / 2) for x in (b, a))
    small = np.abs(before) < 1.5
    np.testing.assert_allclose(ours[small], size[small] / np.sqrt(factor), rtol=1e-6)
    np.testing.assert_allclose(ours, size / np.sqrt(factor), rtol=0.02)
    assert not np.allclose(ours[~small], size[~small] / np.sqrt(factor), rtol=1e-6)
    ours, plain = (pd.read_csv(x.path / "firth.tsv", sep="\t") for x in runs)
    assert len(ours) and set(ours.SNP) <= set(plain.SNP)
    # Firth's likelihood ratio, as a squared normal score, is reduced as the P value of the score is
    both = ours.merge(plain, on=["VARIANT_INDEX", "SNP"], suffixes=("", "_plain"))
    ratio = stats.norm.isf(both.P / 2) / stats.norm.isf(both.P_plain / 2)
    np.testing.assert_allclose(ratio, (stats.norm.isf(np.asarray(a.array("logistic_p"), float)[0] / 2)
                                       / stats.norm.isf(np.asarray(b.array("logistic_p"), float)[0] / 2))[both.VARIANT_INDEX], rtol=2e-3)


def _shared(d):
    """K from the genotypes, over everyone analysed, with 0 for the pairs that are not listed."""
    X = np.where(np.isfinite(d["X"]), d["X"] - np.nanmean(d["X"], 0), 0.0)
    g = _projection(d["covar"]) @ (X / np.sqrt(np.square(X).sum(0)))
    return (len(g) - 3) * (g @ g.T) / np.square(g).sum() * (d["S"] > 0)


def test_the_term_of_the_pairs_is_that_of_the_genotypes(data, runs):
    a, r = runs[0], _residuals(data)
    expected = r.T @ _shared(data) @ r / np.sqrt(np.outer(np.square(r).sum(0), np.square(r).sum(0)))
    np.testing.assert_allclose(a.array("related_c"), expected, rtol=1e-8)
    assert a.relatives["genotype_relatedness"] == pytest.approx(1.0, abs=0.05)
    assert a.relatives["pairs"] == (data["S"] > 0).sum() // 2


def test_the_fits_read_what_the_tools_for_related_pairs_write(data, runs):
    pytest.importorskip("bed_reader")
    from summit.relatives.moments import compute_relative_pair_totals
    a, b = runs
    t = data["tmp"]
    compute_relative_pair_totals(str(data["prefix"]), str(t / "pheno.tsv"), str(t / "old"), pairs=str(t / "pairs.txt"),
                                 covar=str(t / "covar.tsv"), closure=False, cross=True)
    old = pd.read_csv(t / "old.rel_m.tsv", sep="\t").set_index("PHENO").REL_M
    cross = pd.read_csv(t / "old.rel_m12.tsv", sep="\t").set_index(["PHENO1", "PHENO2"]).REL_M12
    for name in data["names"]:
        ours, plain = (bundle_mod.frame_for_fit(x.path, name) for x in runs)
        np.testing.assert_allclose(ours.REL_M, old[name], rtol=0.02)      # K of the trait's people there, of everyone here
        for column in ("SE", "Z"):
            np.testing.assert_allclose(ours[column], plain[column], rtol=1e-6)
        assert "REL_M" not in plain
    assert bundle_mod.stored_related(f"{a.path}:q1", f"{a.path}:q2") == pytest.approx(cross["q1", "q2"], rel=0.03)
    assert bundle_mod.stored_related(f"{b.path}:q1", f"{b.path}:q2") is None
    assert bundle_mod.stored_related(f"{a.path}:q1", f"{b.path}:q2") is None


def test_null_variants_have_the_right_size(tmp_path):
    d = H.families(tmp_path, sibships=200, alone=0, m=6000, causal=100, sibs=4, seed=5)
    a, b = _run(d, "with"), _run(d, "without", pairs=None)
    null, error = np.s_[:, 100:], np.sqrt(2 / 5900)
    ours, plain = (np.square(x.array("beta")[null] / x.array("se")[null]).mean(axis=1) for x in (a, b))
    assert (np.abs(ours - 1) < 4 * error).all()
    assert (plain[:2] > 1 + 8 * error).all()
    assert abs(np.square(a.array("logistic_z")[null]).mean() - 1) < 4 * error


def test_devices_and_parts_give_the_same(data, runs, devices):  # noqa: F811
    t = data["tmp"]
    label = "-".join(devices)
    whole = _run(data, f"dev-{label}", options=dict(device="cuda"))
    for name in ("beta", "se", "related_c", "logistic_z", "logistic_p"):
        np.testing.assert_allclose(whole.array(name), runs[0].array(name), rtol=1e-5, atol=1e-5 if name in ("beta", "logistic_z") else 0)
    np.testing.assert_allclose(whole.array("related_c"), runs[0].array("related_c"), rtol=1e-7)
    for k in (1, 2, 3):
        _run(data, f"parts-{label}", part=(k, 3), options=dict(device="cuda"))
    joined = bundle_mod.Bundle(parts.merge_parts(str(t / f"parts-{label}")))
    for name in ("beta", "se", "logistic_z", "logistic_p"):
        assert np.array_equal(joined.array(name), whole.array(name), equal_nan=True)
    np.testing.assert_allclose(joined.array("related_c"), whole.array("related_c"), rtol=1e-7)
    assert joined.relatives["weight"] == pytest.approx(whole.relatives["weight"])


def test_command_and_messages(data, capsys):
    t = data["tmp"]
    argv = ["sumstats", "--geno", str(data["prefix"]), "--pheno", str(t / "pheno.tsv"), "--covar", str(t / "covar.tsv"), "--trait", "q1",
            "--out", str(t / "cli")]
    assert main(argv + ["--pairs", str(t / "pairs.txt")]) == 0
    log = (t / "cli.log").read_text()
    assert "pair(s) of related people among those analyzed" in log and "p1 " not in log
    entry = json.loads((t / "cli.sumstats" / "manifest.json").read_text())["relatives"]
    assert entry["pairs"] == (data["S"] > 0).sum() // 2 and list(entry["inflation"]) == ["q1"]
    # relatedness under the name of kinship
    table = (t / "pairs.txt").read_text().split("\n")
    k = table[0].split().index("KINSHIP")
    twice = [" ".join(str(2 * float(v)) if j == k else v for j, v in enumerate(row.split())) for row in table[1:] if row]
    (t / "twice.txt").write_text("\n".join([table[0], *twice]) + "\n")
    argv[-1] = str(t / "named")
    assert main(argv + ["--pairs", str(t / "twice.txt")]) == 0
    assert "the genotypes show half the relatedness that --pairs lists" in " ".join((t / "named.log").read_text().split())
    (t / "far.txt").write_text("IID1 IID2 KINSHIP\np0 p1 0.001\n")
    with pytest.raises(TableError, match="none of the 1 pairs"):
        _run(data, "far", pairs="far.txt")


def test_no_listed_pair_among_the_people_analysed(data):
    t = data["tmp"]
    a, b = np.nonzero(np.triu(data["S"]))
    (t / "one.txt").write_text(f"IID1 IID2 KINSHIP\np{a[0]} p{b[0]} 0.25\n")
    (t / "keep.txt").write_text("".join(f"fp{i} p{i}\n" for i in range(len(data["Y"])) if i != a[0]))
    ours, plain = (_run(data, f"kept{k}", pairs=pairs, keep=str(t / "keep.txt")) for k, pairs in enumerate(("one.txt", None)))
    assert ours.relatives["pairs"] == 0 and not ours.array("related_c").any()
    for name in ("beta", "se", "logistic_z"):
        assert np.array_equal(ours.array(name), plain.array(name), equal_nan=True)
