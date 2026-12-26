"""G×E with one context and --pairs against the kernels written out for every pair of people. Simulated families only; the device pass
runs with NumPy here (set SUMMIT_TEST_DEVICE=cuda to run it on a GPU as well)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from summit.entrypoint import main
from summit.inference.gxe import fit_from_files
from summit.ldscore import gwe_ldscore_device, gxe_score

import gwas_helpers as H
from test_gwas_device import devices  # noqa: F401  (a fixture)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = H.families(tmp_path_factory.mktemp("gxe_relatives"), sibships=60, alone=100, m=240, causal=40)
    t, n = d["tmp"], len(d["X"])
    rng = np.random.default_rng(3)
    S = d["S"] + 1e-9 * np.eye(n)
    shared = np.linalg.cholesky(S + np.eye(n)) @ rng.normal(size=n)          # a context that relatives share in part
    d["E"] = shared + rng.normal(size=n)
    people = pd.DataFrame({"FID": [f"fp{i}" for i in range(n)], "IID": [f"p{i}" for i in range(n)]})
    people.assign(E=d["E"]).to_csv(t / "context.tsv", sep="\t", index=False)
    y = d["Y"][:, 0] + 0.5 * d["E"] * d["Y"][:, 0]
    d["T"] = np.column_stack([d["Y"][:, 0], y])
    people.assign(q=d["T"][:, 0], w=d["T"][:, 1]).to_csv(t / "traits.tsv", sep="\t", index=False)
    d["common"] = ["--geno", str(d["prefix"]), "--contexts", str(t / "context.tsv"), "--covar", str(t / "covar.tsv"), "--threads", "1"]
    assert main(["ldscore", "gxe", *d["common"], "--seed", "7", "--memory-gib", "1", "--nvecs", "40", "--out", str(t / "ref")]) == 0
    assert main(["ldscore", "gxe", *d["common"], "--seed", "7", "--memory-gib", "1", "--nvecs", "40", "--pairs", str(t / "pairs.txt"),
                 "--out", str(t / "near")]) == 0
    for name, more in (("all", []), ("without", ["--pairs", str(t / "pairs.txt")])):
        assert main(["sumstats", "gxe", *d["common"], "--ldscores", str(t / "ref"), "--pheno", str(t / "traits.tsv"), *more,
                     "--out", str(t / name)]) == 0
    return d


def _dense(d, rows=None):
    """The features X and W of the people `rows`, each with the sum of squares r, the traits, and the context."""
    rows = np.arange(len(d["X"])) if rows is None else rows
    G = d["X"][rows]
    G = np.where(np.isfinite(G), G - np.nanmean(G, 0), 0.0)
    e = d["E"][rows]
    e = (e - e.mean()) / e.std(ddof=1)
    Z = np.column_stack([np.ones(len(e)), e, d["covar"][rows]])
    P = np.eye(len(e)) - Z @ np.linalg.solve(Z.T @ Z, Z.T)
    r = len(e) - Z.shape[1]
    unit = lambda F: F * np.sqrt(r / np.square(F).sum(0))
    return unit(P @ G), unit(P @ (e[:, None] * G)), unit(P @ d["T"][rows]), e, r


def _kernels(X, W, rows=None, d=None):
    """Of the genetic values, G×E, N×E and the residual."""
    rows = np.arange(len(d["X"])) if rows is None else rows
    e = d["E"][rows]
    e = (e - e.mean()) / e.std(ddof=1)
    Z = np.column_stack([np.ones(len(e)), e, d["covar"][rows]])
    P = np.eye(len(e)) - Z @ np.linalg.solve(Z.T @ Z, Z.T)
    return [X @ X.T / X.shape[1], W @ W.T / W.shape[1], P @ (e[:, None] ** 2 * P), P]


def _moments(path):
    return json.loads(Path(f"{path}.gxe.moments.json").read_text())


def test_the_pairs_of_every_sum_over_people(data):
    X, W, Y, e, r = _dense(data)
    near, S = data["S"] > 0, data["S"]
    kernels = _kernels(X, W, d=data)
    design = np.column_stack([e * e, np.ones_like(e), np.ones_like(e)])
    for t, name in enumerate(("q", "w")):
        y, entry, full = Y[:, t], _moments(data["tmp"] / f"without.{name}"), _moments(data["tmp"] / f"all.{name}")
        related, person = entry["relatives"], entry["person_level"]
        assert "relatives" not in full and related["pairs"] == near.sum() // 2
        assert 0.8 < related["genotype_relatedness"] < 1.2
        np.testing.assert_allclose(related["moments"], [y @ (K * near) @ y for K in kernels], rtol=1e-6)
        np.testing.assert_allclose(related["gram"], [[(K * L * near).sum() for L in kernels] for K in kernels], rtol=1e-6)
        u = np.column_stack([np.ones_like(e), e * e, 2 * e])
        np.testing.assert_allclose(related["fourth_moments"], u.T @ np.square(S) @ u, rtol=1e-9)
        eps = y * y - design @ np.linalg.lstsq(design, y * y, rcond=None)[0]
        own = design * eps[:, None]
        with_others = own + near @ own
        np.testing.assert_allclose(person["s_ff"], own.T @ with_others, rtol=1e-8)
        np.testing.assert_allclose(person["w_fh"], with_others.T @ (design[:, :2] * (y * y)[:, None]), rtol=1e-8)
        smooth = np.column_stack([(K * ~near) @ y for K in kernels[:2]])
        np.testing.assert_allclose(person["y_fc"], with_others.T @ (y[:, None] * smooth), rtol=1e-5, atol=1e-5 * np.abs(person["y_fc"]).max())
        for kind in ("gwas", "gwis"):                                        # the scores are those of the run without --pairs
            a, b = (pd.read_csv(f"{data['tmp']}/{run}.{name}.gxe.{kind}.tsv.gz", sep="\t") for run in ("all", "without"))
            np.testing.assert_allclose(a.SCORE, b.SCORE, rtol=1e-6, atol=1e-7)


def test_the_fit_leaves_the_pairs_out(data):
    t = data["tmp"]
    files = lambda run, ref: (t / f"{ref}.gxe.ref.json", f"{t}/{run}.q.gxe.moments.json", f"{t}/{run}.q.gxe.gwas.tsv.gz",
                              f"{t}/{run}.q.gxe.gwis.tsv.gz")
    options = dict(njack=20, allow_ill_conditioned=True)
    fits = {(run, ref): fit_from_files(*files(run, ref), **options) for run, ref in (("all", "ref"), ("without", "ref"), ("without", "near"))}
    related = _moments(t / "without.q")["relatives"]
    before, after = fits["all", "ref"][1], fits["without", "ref"][1]
    np.testing.assert_allclose(before.matrix - after.matrix, related["gram"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(before.rhs - after.rhs, related["moments"], rtol=1e-6, atol=1e-6)
    a, b = fits["without", "ref"][0], fits["without", "near"][0]
    np.testing.assert_allclose(a.coefficients, b.coefficients, rtol=1e-5)
    np.testing.assert_allclose(a.coefficient_standard_errors, b.coefficient_standard_errors, rtol=1e-4)
    np.testing.assert_allclose(a.jackknife_coefficients.mean(0), a.coefficients, atol=0.1 * a.coefficient_standard_errors.max())
    assert a.relatives["pairs"] == related["pairs"] and fits["all", "ref"][0].relatives is None
    with pytest.raises(ValueError, match="made without --pairs"):
        fit_from_files(*files("all", "near"), **options)
    assert main(["fit", "gxe", "--ldscores", str(t / "near"), "--sumstats", str(t / "without.q"), "--njack", "20", "--out",
                 str(t / "fit")]) == 0
    assert json.loads((t / "fit.gxe.fit.json").read_text())["relatives"]["pairs"] == related["pairs"]


def test_a_trait_of_some_of_the_people_of_the_ld_scores(data, tmp_path):
    t, rng = data["tmp"], np.random.default_rng(5)
    kept = np.sort(rng.choice(len(data["X"]), 300, replace=False))
    table = pd.read_csv(t / "traits.tsv", sep="\t")
    table.loc[~np.isin(np.arange(len(table)), kept), "q"] = np.nan
    table[["FID", "IID", "q"]].to_csv(tmp_path / "some.tsv", sep="\t", index=False, na_rep="NA")
    score = lambda **kw: gxe_score.score_phenotype_from_reference(
        reference_manifest=t / "near.gxe.ref.json", bed_path=str(data["prefix"]), env_path=t / "context.tsv", covar_path=t / "covar.tsv",
        pheno_path=tmp_path / "some.tsv", pheno_col="q", population_transfer=True, num_threads=1, **kw)
    found = score(output_prefix=tmp_path / "some", pairs=t / "pairs.txt")
    related = json.loads(Path(found.moments).read_text())["relatives"]
    X, W, Y, e, r = _dense(data, kept)
    near = data["S"][np.ix_(kept, kept)] > 0
    np.testing.assert_allclose(related["moments"], [Y[:, 0] @ (K * near) @ Y[:, 0] for K in _kernels(X, W, kept, data)], rtol=1e-6)
    fit, equations = fit_from_files(t / "near.gxe.ref.json", found.moments, found.gwas, found.gwis, njack=20, allow_ill_conditioned=True)
    assert np.isfinite(fit.coefficient_standard_errors[:2]).all()
    assert not any("--pairs" in note for note in fit.notes)
    plain = score(output_prefix=tmp_path / "plain")
    fit, _ = fit_from_files(t / "near.gxe.ref.json", plain.moments, plain.gwas, plain.gwis, njack=20, allow_ill_conditioned=True)
    assert any("the statistics of the trait were made without --pairs" in note for note in fit.notes)
    # the products of the kernels of these people without their pairs, up to the noise of the random vectors and of the transfer
    dense = [[((F @ F.T) * (H @ H.T) * ~near).sum() / F.shape[1] ** 2 for H in (X, W)] for F in (X, W)]
    np.testing.assert_allclose(equations.matrix[:2, :2], dense, rtol=0.08)


def test_nobody_analysed_has_a_relative(data, tmp_path):
    t, fits = data["tmp"], []
    first, second = np.argwhere(np.triu(data["S"]) > 0)[0]
    (tmp_path / "pair.txt").write_text(f"IID1 IID2 KINSHIP\np{first} p{second} 0.25\n")
    context = pd.read_csv(t / "context.tsv", sep="\t")
    context.loc[first, "E"] = np.nan
    context.to_csv(tmp_path / "context.tsv", sep="\t", index=False, na_rep="NA")
    common = [str(tmp_path / "context.tsv") if v == str(t / "context.tsv") else v for v in data["common"]]
    for name, pairs in (("all", []), ("one", ["--pairs", str(tmp_path / "pair.txt")])):
        ref, run = tmp_path / f"{name}_ref", tmp_path / name
        assert main(["ldscore", "gxe", *common, "--seed", "7", "--memory-gib", "1", "--nvecs", "40", *pairs, "--out", str(ref)]) == 0
        assert main(["sumstats", "gxe", *common, "--ldscores", str(ref), "--pheno", str(t / "traits.tsv"), *pairs, "--out", str(run)]) == 0
        fits.append(fit_from_files(f"{ref}.gxe.ref.json", f"{run}.q.gxe.moments.json", f"{run}.q.gxe.gwas.tsv.gz",
                                   f"{run}.q.gxe.gwis.tsv.gz", njack=20, allow_ill_conditioned=True)[0])
    assert fits[0].relatives is None and fits[1].relatives["pairs"] == 0
    np.testing.assert_allclose(fits[0].coefficients, fits[1].coefficients, rtol=1e-5)
    np.testing.assert_allclose(fits[0].coefficient_standard_errors, fits[1].coefficient_standard_errors, rtol=1e-4)


def test_a_device_finds_the_same_pairs(data, tmp_path, monkeypatch, devices):  # noqa: F811
    t = data["tmp"]
    monkeypatch.setattr("summit.core.devices.resolve_devices", lambda request: () if request == "cpu" else devices)
    monkeypatch.setattr(gxe_score, "free_device_memory", lambda devices: 1 << 40)
    monkeypatch.setattr(gwe_ldscore_device, "WIDEST_BLOCK", 37)
    gxe_score.score_phenotypes_from_reference(
        reference_manifest=t / "ref.gxe.ref.json", bed_path=data["prefix"], env_path=t / "context.tsv", covar_path=t / "covar.tsv",
        pheno_path=t / "traits.tsv", pheno_cols=("w",), output_prefix=tmp_path / "x", pairs=t / "pairs.txt", device="cuda")
    a, b = _moments(tmp_path / "x.w"), _moments(t / "without.w")
    assert a["score_backend"]["execution_mode"] == "devices_one_pass" and b["score_backend"]["execution_mode"] == "products_one_pass"
    for group in ("relatives", "person_level"):
        for key, value in b[group].items():
            if isinstance(value, list) and not isinstance(value[0], str):
                np.testing.assert_allclose(a[group][key], value, rtol=1e-6, atol=1e-6)
