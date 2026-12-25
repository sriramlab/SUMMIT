"""`summit sumstats --loco` against direct fits of the traits less their predictors. Synthetic data only; the device pass runs
with NumPy here (set SUMMIT_TEST_DEVICE=cuda to run it on a GPU as well)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from summit.core import io as core_io
from summit.core import loco as core_loco
from summit.core.genotype import read_fam
from summit.core.tables import TableError
from summit.entrypoint import main
from summit.gwas import bundle as bundle_mod
from summit.gwas import parts
from summit.gwas.engine import Options
from summit.gwas.run import run_sumstats

import gwas_helpers as H
from test_gwas_device import devices  # noqa: F401  (a fixture)

CHROMOSOMES = ("1", "2", "4")                                             # 3 is only in the genotypes, 4 only in the predictors
LINEAR = ("beta", "se", "af", "n")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("gwas_loco")
    d = H.synthetic(tmp)
    m = d["X"].shape[1]
    d["chrom"] = np.repeat([1, 2, 3], [100, 90, m - 190])
    H.write_bed(d["prefix"], d["X"], chrom=d["chrom"])
    d["tmp"], d["scores"] = tmp, _predictors(tmp / "pred", d)
    return d


def _predictors(prefix, d, people=None, traits=None):
    """Predictors with some of each trait in them (traits x chromosomes x people), written with the people reversed."""
    rng = np.random.default_rng(3)
    fid, iid = read_fam(d["prefix"].with_suffix(".fam"))
    names = list(traits or d["names"])
    filled = np.where(np.isfinite(d["Y"]), d["Y"] - np.nanmean(d["Y"], 0), 0.0)
    scores = np.stack([[0.15 * filled[:, d["names"].index(name)] + rng.normal(0, 0.2, len(fid)) for _ in CHROMOSOMES]
                       for name in names]).astype(np.float32)
    order = np.arange(len(fid))[::-1] if people is None else np.asarray(people)
    with core_io.staged_directory(core_loco.store_path(prefix)) as stage:
        out = core_loco.create_scores(stage, len(names), len(CHROMOSOMES), order.size)
        out[:] = scores[:, :, order]
        core_loco.finish_store(stage, out, [{"name": name} for name in names], CHROMOSOMES, fid[order], iid[order])
    return scores


def _run(d, name, predictors="pred", **kw):
    t = d["tmp"]
    options = Options(**{"block": 64, "firth_threshold": 0.01, **kw.pop("options", {})})
    path = run_sumstats(geno=str(d["prefix"]), pheno=str(t / "pheno.tsv"), covar=str(t / "covar.tsv"), out=str(t / name),
                        options=options, quiet=True, predictors=str(t / predictors) if predictors else None, **kw)
    loco = str(path).replace(name, name + ".loco")                         # before the label of a part
    return bundle_mod.Bundle(path), bundle_mod.Bundle(loco) if predictors else None


@pytest.fixture(scope="module")
def runs(data):
    return _run(data, "both", binary=True, options=dict(precision="double"))


def _designs(d, t):
    """People of trait t, their standardized covariates and values, and for each chromosome what the predictors explain of it (of
    every trait, or of its own when it has few people), with the slope on its own."""
    use, Y = H.analysis_people(d)
    s = use & np.isfinite(Y[:, t])
    Z = np.column_stack([np.ones(s.sum()), d["covar"][s]])
    Z = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1)
    Z[:, 0] = 1
    y, of = Y[s, t], d["scores"].astype(float)[:, :, s]
    several = s.sum() - np.unique(y, return_counts=True)[1].max() >= 100 * len(of)
    left = {}
    for c in (1, 2, 3):
        every = (of.sum(1) - (of[:, CHROMOSOMES.index(str(c))] if str(c) in CHROMOSOMES else 0.0)).T
        use = every if several else every[:, [t]]
        slope = np.linalg.lstsq(np.column_stack([Z, use]), y, rcond=None)[0][Z.shape[1]:]
        left[c] = use @ slope, slope[t if several else 0]
    return s, Z, y, left, several


def _less_predictor(d):
    """The traits less what the predictors explain for the tests on each chromosome, and the slopes."""
    out, slopes = {}, {}
    for c in (1, 2, 3):
        Y = np.full_like(d["Y"], np.nan)
        for t in range(Y.shape[1]):
            s, _, y, left, _ = _designs(d, t)
            slopes[c, t] = left[c][1]
            Y[s, t] = y - left[c][0]
        out[c] = Y
    return out, slopes


def _close(found, expected, rtol):
    assert np.array_equal(np.isnan(found), np.isnan(expected))
    np.testing.assert_allclose(found, expected, rtol=rtol, atol=1e-12, equal_nan=True)


def test_linear_statistics_are_least_squares_on_the_residual(data, runs):
    traits, slopes = _less_predictor(data)
    assert all(slopes[c, 0] > 0.3 for c in (1, 2, 3)) and {_designs(data, t)[-1] for t in range(6)} == {True, False}
    for c, Y in traits.items():
        beta, se, n = H.oracle_linear({**data, "Y": Y, "keep_rows": np.arange(len(Y))})
        at = data["chrom"] == c
        _close(np.asarray(runs[1].array("beta"))[:, at], beta[:, at].astype(np.float32), 2e-5)
        _close(np.asarray(runs[1].array("se"))[:, at], se[:, at].astype(np.float32), 2e-5)
        assert np.array_equal(np.asarray(runs[1].array("n"))[:, at], n[:, at])
    entry = runs[1].predictor["traits"]
    for t, name in enumerate(data["names"]):
        np.testing.assert_allclose(entry[name]["slope"][:2], [slopes[1, t], slopes[2, t]], rtol=1e-9, atol=1e-12)
    assert min(entry["q1"]["variance_explained"]) > 0.1 and runs[1].predictor["predictors"] == data["names"]


def test_x_is_left_out_under_each_of_its_names(data, tmp_path):
    """The predictors say 23 and 25 (PLINK 1), the tested files X (PLINK 2): X is tested less the autosome's predictions only."""
    d = {**data, "tmp": tmp_path, "prefix": tmp_path / "g", "chrom": np.where(data["chrom"] == 1, "1", "X")}
    H.write_bed(d["prefix"], d["X"], chrom=d["chrom"])
    for name in ("pheno.tsv", "covar.tsv"):
        (tmp_path / name).symlink_to(data["tmp"] / name)
    fid, iid = read_fam(d["prefix"].with_suffix(".fam"))
    scores = np.concatenate([data["scores"], data["scores"][:, :1] * 0.5], axis=1)
    for prefix, kept, names in (("coded", [0, 1, 2], ["1", "23", "25"]), ("autosome", [0], ["1"])):
        with core_io.staged_directory(core_loco.store_path(tmp_path / prefix)) as stage:
            out = core_loco.create_scores(stage, len(d["names"]), len(kept), len(fid))
            out[:] = scores[:, kept]
            core_loco.finish_store(stage, out, [{"name": name} for name in d["names"]], names, fid, iid)
    x = d["chrom"] == "X"
    coded, autosome = (_run(d, name, name)[1] for name in ("coded", "autosome"))
    np.testing.assert_allclose(np.asarray(coded.array("beta"))[:, x], np.asarray(autosome.array("beta"))[:, x], rtol=1e-5, equal_nan=True)
    said = [[w for w in json.loads((tmp_path / f"{name}.run.json").read_text())["warnings"] if "is not in" in w] for name in ("coded", "autosome")]
    assert not said[0] and len(said[1]) == 1 and said[1][0].startswith("chromosome X is not in autosome.loco")


def test_the_other_output_is_that_of_a_run_without_predictors(data, runs):
    plain, _ = _run(data, "plain", predictors=None, options=dict(precision="double"))
    for name in LINEAR:
        np.testing.assert_allclose(runs[0].array(name), plain.array(name), rtol=1e-6, equal_nan=True)
    assert runs[0].traits == plain.traits and not runs[0].families and runs[0].predictor is None
    assert np.array_equal(np.load(runs[0].path / "overlap_c.npy"), np.load(plain.path / "overlap_c.npy"))
    assert runs[0].trait_info("b1")["n_cases"] == runs[1].trait_info("b1")["n_cases"] > 0


def test_logistic_statistics_have_the_predictor_in_the_null_model(data, runs):
    use, _ = H.analysis_people(data)
    X = data["X"]
    mean = np.nanmean(X[use], 0)
    x = np.where(np.isfinite(X), X, mean)
    checked = 0
    for t, name in ((3, "b1"), (4, "b2"), (5, "b3")):
        s, Z, y, left, _ = _designs(data, t)
        for c in (1, 2, 3):
            part = (left[c][0] - left[c][0].mean()) / left[c][0].std()
            D = np.column_stack([Z, part, part ** 2 - 1])
            b = minimize(lambda b: np.logaddexp(0, D @ b).sum() - y @ (D @ b), np.zeros(D.shape[1]), method="trust-exact", tol=1e-9,
                         jac=lambda b: D.T @ (1 / (1 + np.exp(-D @ b)) - y),
                         hess=lambda b: (D / (2 + 2 * np.cosh(D @ b))[:, None]).T @ D).x
            fixed = D[:, -2:] @ b[-2:]
            mu = 1 / (1 + np.exp(-D @ b))
            w = mu * (1 - mu)
            at = np.flatnonzero(data["chrom"] == c)
            xs = x[np.ix_(s, at)]
            gt = xs - Z @ np.linalg.solve((Z * w[:, None]).T @ Z, (Z * w[:, None]).T @ xs)
            u, info = gt.T @ (y - mu), (gt * gt * w[:, None]).sum(0)
            valid = np.isfinite(runs[1].score_array(name, "z")[at])
            assert valid.sum() > 0.6 * at.size
            np.testing.assert_allclose(runs[1].score_array(name, "u")[at][valid], u[valid], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(runs[1].score_array(name, "info")[at][valid], info[valid], rtol=1e-5)
            table = runs[1].firth()
            table = table[(table.TRAIT == name) & table.VARIANT_INDEX.isin(at) & (table.CONVERGED == 1)]
            for _, row in table.iterrows():
                j = int(row.VARIANT_INDEX)
                full = np.column_stack([Z, fixed, x[s, j]])
                found = _firth(full, y, [True] * Z.shape[1] + [False, True], np.r_[b[:-2], 1.0, 0.0])
                null = _firth(full, y, [True] * Z.shape[1] + [False, False], np.r_[b[:-2], 1.0, 0.0])
                np.testing.assert_allclose(row.BETA, found[0][-1], rtol=1e-4)
                np.testing.assert_allclose((row.BETA / row.SE) ** 2, 2 * (found[1] - null[1]), rtol=1e-3)
                checked += 1
    assert checked >= 3


def _firth(D, y, free, start):
    """Largest penalized log-likelihood over the coefficients `free`, whose information is that of every column but the fixed
    predictor (the one before the last)."""
    free, columns = np.array(free), np.r_[np.arange(D.shape[1] - 2), D.shape[1] - 1]

    def loss(part):
        b = np.array(start, float)
        b[free] = part
        eta = D @ b
        p = 1 / (1 + np.exp(-eta))
        A = D[:, columns]
        return -(y @ eta - np.logaddexp(0, eta).sum() + 0.5 * np.linalg.slogdet((A * (p * (1 - p))[:, None]).T @ A)[1])

    best = minimize(loss, np.array(start, float)[free], method="BFGS", options={"gtol": 1e-7})
    b = np.array(start, float)
    b[free] = best.x
    return b, -best.fun


def test_devices_and_parts_give_the_same(data, runs, devices):  # noqa: F811
    found = _run(data, f"device_{len(devices)}_{devices[0].replace(':', '')}", binary=True, options=dict(precision="double", device="cuda"))
    for ours, theirs, names in ((found[0], runs[0], LINEAR),
                                (found[1], runs[1], (*LINEAR, "logistic_z", "logistic_p", "logistic_u", "logistic_info"))):
        for name in names:
            np.testing.assert_allclose(ours.array(name), theirs.array(name), rtol=2e-5, atol=1e-6, equal_nan=True)
    assert len(found[1].firth()) == len(runs[1].firth())


def test_parts_join_into_both_outputs(data):
    whole = _run(data, "whole", binary=True)
    for k in (1, 2, 3):
        _run(data, "split", binary=True, part=(k, 3))
    out = str(data["tmp"] / "split")
    assert parts.outputs(out) == [out, out + ".loco"]
    assert main(["sumstats", "--merge", "--out", out, "--quiet"]) in (0, None)
    for merged, one in ((bundle_mod.Bundle(out + ".sumstats"), whole[0]), (bundle_mod.Bundle(out + ".loco.sumstats"), whole[1])):
        for file in sorted(one.path.glob("*.npy")):
            assert np.array_equal(np.load(merged.path / file.name), np.load(file), equal_nan=True), file.name
        assert merged.firth().equals(one.firth()) and merged.predictor == one.predictor


def test_command_and_what_reads_its_output(data, capsys):
    t = data["tmp"]
    common = ["--geno", str(data["prefix"]), "--pheno", str(t / "pheno.tsv"), "--covar", str(t / "covar.tsv"), "--loco",
              str(t / "pred.loco"), "--out", str(t / "cli")]
    assert main(["sumstats", "binary", *common, "--dry-run"]) in (0, None)
    text = capsys.readouterr().out
    assert "3 chromosome(s), 6 trait(s)" in text and "the same with .loco" in text
    assert main(["sumstats", "binary", *common, "--text", "--quiet"]) in (0, None)
    assert (t / "cli.loco.sumstats" / "text").is_dir() and (t / "cli.sumstats" / "text").is_dir()
    capsys.readouterr()
    assert main(["report", str(t / "cli.loco.sumstats")]) in (0, None)
    assert "predictor" in capsys.readouterr().out
    with pytest.raises(ValueError, match="no longer show the heritability; use .*cli.sumstats"):
        bundle_mod.frame_for_fit(t / "cli.loco.sumstats", "q1")
    assert len(bundle_mod.frame_for_fit(t / "cli.sumstats", "q1")) == data["X"].shape[1]
    text = (t / "cli.loco.sumstats" / "manifest.json").read_text()
    assert "p17" not in text and str(t) not in text


def test_input_errors(data):
    people = np.arange(data["X"].shape[0])
    _predictors(data["tmp"] / "few", data, people=people[50:])
    with pytest.raises(TableError, match=r"\d+ of the \d+ people analysed are not in"):
        _run(data, "e1", "few")
    _predictors(data["tmp"] / "one", data, traits=["q1"])
    with pytest.raises(TableError, match="no predictor of q2, q3"):
        _run(data, "e2", "one")
    with pytest.raises(TableError, match="is not the output of summit pgs loco"):
        _run(data, "e3", "nothing")
    assert not list(data["tmp"].glob("e?.*sumstats")) and not list(data["tmp"].glob(".e?.*partial*"))
