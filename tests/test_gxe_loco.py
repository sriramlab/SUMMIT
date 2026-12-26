"""G×E with one context after whole-genome predictors (summit sumstats gxe --loco) against the kernels written out for every pair of
people. Simulated families only."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from summit.core import loco as core_loco
from summit.core.relatives import Relatives
from summit.core.tables import TableError
from summit.entrypoint import main
from summit.inference.gxe import fit_from_files
from summit.ldscore import gwe_ldscore_device, gxe_score

from test_gwas_device import devices  # noqa: F401  (a fixture)
from test_gxe_relatives import _dense, _kernels, _moments, data  # noqa: F401  (a fixture)

TRAITS = ("q", "w")


def _store(path, d, predictors, chromosomes, relatives=None):
    """The files of summit pgs loco with these predictors (traits x chromosomes x people), their people in another order."""
    directory = core_loco.store_path(path)
    directory.mkdir()
    n = predictors.shape[2]
    order = np.random.default_rng(8).permutation(n)
    scores = core_loco.create_scores(directory, *predictors.shape)
    scores[:] = predictors[:, :, order]
    where = np.argsort(order)
    if relatives is not None:
        relatives = Relatives(n, *(np.asarray(v) for v in (where[relatives[0]], where[relatives[1]], relatives[2])))
    core_loco.finish_store(directory, scores, [{"name": name} for name in TRAITS], chromosomes, [f"fp{i}" for i in order],
                           [f"p{i}" for i in order], relatives)


@pytest.fixture(scope="module")
def after(data, tmp_path_factory):  # noqa: F811
    t, rng, n = tmp_path_factory.mktemp("gxe_loco"), np.random.default_rng(4), len(data["X"])
    bim = pd.read_csv(f"{data['prefix']}.bim", sep=r"\s+", header=None, dtype=str)
    chromosomes = list(dict.fromkeys(bim[0]))
    predictors = np.stack([0.3 * data["T"][:, [k]].T * rng.random((len(chromosomes), 1)) + 0.2 * rng.normal(size=(len(chromosomes), n))
                           for k in range(2)])
    predictors = predictors.astype(np.float32).astype(np.float64)
    pairs = [np.asarray(v) for v in np.nonzero(np.triu(data["S"], 1) > 0)]
    _store(t / "pred_alone", data, predictors, chromosomes)
    _store(t / "pred_families", data, predictors, chromosomes, (*pairs, data["S"][tuple(pairs)]))
    listed = ["--pairs", str(data["tmp"] / "pairs.txt")]
    for name, more in (("alone", []), ("families", listed)):
        assert main(["sumstats", "gxe", *data["common"], "--ldscores", str(data["tmp"] / "ref"), "--pheno", str(data["tmp"] / "traits.tsv"),
                     *more, "--loco", str(t / f"pred_{name}"), "--out", str(t / name)]) == 0
    return {"tmp": t, "chr": bim[0].to_numpy(), "chromosomes": chromosomes, "predictors": predictors, "listed": listed}


def _left(d, after, chromosome):
    """The traits less their least-squares fit on the predictors of the other chromosomes, by definition."""
    e = (d["E"] - d["E"].mean()) / d["E"].std(ddof=1)
    Z = np.column_stack([np.ones(len(e)), e, d["covar"]])
    others = after["predictors"][:, [c != chromosome for c in after["chromosomes"]]].sum(axis=1).T
    others = np.column_stack([others, e[:, None] * others])
    x = others - Z @ np.linalg.lstsq(Z, others, rcond=None)[0]
    y = _dense(d)[2]
    used = lambda t: x if len(e) - 1 >= 4 * core_loco.FEWEST else x[:, [t, 2 + t]]
    return np.column_stack([y[:, t] - used(t) @ np.linalg.lstsq(used(t), y[:, t], rcond=None)[0] for t in range(2)])


@pytest.mark.parametrize("run", ("alone", "families"))
def test_scores_and_moments_by_definition(data, after, run):  # noqa: F811
    X, W, Y, e, r = _dense(data)
    near = data["S"] > 0 if run == "families" else np.zeros_like(data["S"], dtype=bool)
    q = np.square(e)
    design = np.column_stack([q, np.ones_like(e)])
    functions = np.column_stack([design, np.ones_like(e)])
    own = dict(X=np.ones_like(e), W=q * r / q.sum())
    person, total = {name: np.zeros((3, 2)) for name in TRAITS}, len(after["chr"])
    for chromosome in after["chromosomes"]:
        here, left = after["chr"] == chromosome, _left(data, after, chromosome)
        for t, name in enumerate(TRAITS):
            y, y_c = Y[:, t], left[:, t]
            eps = y * y - functions @ np.linalg.lstsq(functions, y * y, rcond=None)[0]
            weights = functions * eps[:, None]
            weights = weights + near @ weights
            for k, (kind, F) in enumerate((("gwas", X[:, here]), ("gwis", W[:, here]))):
                table = pd.read_csv(after["tmp"] / f"{run}.loco.{name}.gxe.{kind}.tsv.gz", sep="\t")
                found = table[here]
                np.testing.assert_allclose(found.SCORE, F.T @ y_c / np.sqrt(r), rtol=1e-5, atol=1e-6)
                K = F @ F.T / F.shape[1]
                diagonal = own["XW"[k]]
                expected = (diagonal @ (y_c ** 2 - y ** 2) + y_c @ (K * near) @ y_c) / r
                np.testing.assert_allclose(found.REL_M, expected, rtol=1e-5, atol=1e-7)
                products = weights.T @ (y[:, None] * (K @ y_c)[:, None])[:, 0]
                products -= weights.T @ (y * diagonal * (y_c - y)) + weights.T @ (y * ((K * near) @ y_c))
                person[name][:, k] += products * here.sum() / total
    for t, name in enumerate(TRAITS):
        moments, plain = _moments(after["tmp"] / f"{run}.loco.{name}"), _moments(after["tmp"] / f"{run}.{name}")
        np.testing.assert_allclose(moments["person_level"]["y_fc"], person[name], rtol=1e-4, atol=1e-4 * np.abs(person[name]).max())
        assert moments["phenotype"] == plain["phenotype"] == name and "predictor" not in plain
        assert all(moments[key] == plain[key] for key in ("q_nxe", "q_residual", "phenotype_residual_variance_fraction"))
        assert moments["predictor"]["chromosomes"] == after["chromosomes"]
        if run == "families":
            assert moments["relatives"]["moments"] == [0.0, 0.0, *plain["relatives"]["moments"][2:]]


@pytest.mark.parametrize("run", ("alone", "families"))
def test_the_other_files_are_those_of_a_run_without_predictors(data, after, run):  # noqa: F811
    old = {"alone": "all", "families": "without"}[run]
    for name in TRAITS:
        for kind in ("gwas", "gwis"):
            a, b = (pd.read_csv(f"{prefix}.{name}.gxe.{kind}.tsv.gz", sep="\t") for prefix in (after["tmp"] / run, data["tmp"] / old))
            assert list(a) == list(b)
            np.testing.assert_allclose(a.SCORE, b.SCORE, rtol=1e-6, atol=1e-7)
        a, b = _moments(after["tmp"] / f"{run}.{name}"), _moments(data["tmp"] / f"{old}.{name}")
        for group in ("person_level", "relatives"):
            assert (group in a) == (group in b)
            for key, value in b.get(group, {}).items():
                if isinstance(value, list) and not isinstance(value[0], str):
                    np.testing.assert_allclose(a[group][key], value, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("run", ("alone", "families"))
def test_the_equations_have_the_products_of_different_people(data, after, run):  # noqa: F811
    X, W, Y, e, r = _dense(data)
    near = data["S"] > 0 if run == "families" else np.zeros_like(data["S"], dtype=bool)
    other = ~near & ~np.eye(len(e), dtype=bool)
    q = np.square(e)
    ref, out = data["tmp"] / "ref.gxe.ref.json", after["tmp"]
    files = lambda name: (out / f"{name}.gxe.moments.json", out / f"{name}.gxe.gwas.tsv.gz", out / f"{name}.gxe.gwis.tsv.gz")
    for t, name in enumerate(TRAITS):
        fit, equations = fit_from_files(ref, *files(f"{run}.loco.{name}"), njack="chr", allow_ill_conditioned=True)
        plain, before = fit_from_files(ref, *files(f"{run}.{name}"), njack="chr", allow_ill_conditioned=True)
        np.testing.assert_allclose(equations.matrix, before.matrix, rtol=1e-12)
        np.testing.assert_allclose(equations.rhs[2:], before.rhs[2:], rtol=1e-12)
        for k, F in enumerate((X, W)):
            total, y = 0.0, Y[:, t]
            for chromosome in after["chromosomes"]:
                here, y_c = after["chr"] == chromosome, _left(data, after, chromosome)[:, t]
                K = F[:, here] @ F[:, here].T / F.shape[1]
                total += y_c @ (K * other) @ y_c + (np.diag(K) * y_c ** 2).sum()
                total += here.mean() * ((np.ones_like(e), q * r / q.sum())[k] @ (y ** 2 - y_c ** 2))
            np.testing.assert_allclose(equations.rhs[k], total, rtol=1e-5)
        assert fit.predictor["directory"] == f"pred_{run}.loco" and plain.predictor is None
        assert any("leave out what the other chromosomes predict" in note for note in fit.notes)
        assert np.isfinite(fit.coefficients).all()


def test_the_commands_take_the_files(data, after, tmp_path):  # noqa: F811
    assert main(["fit", "gxe", "--ldscores", str(data["tmp"] / "ref"), "--sumstats", str(after["tmp"] / "families.loco.q"), "--out",
                 str(tmp_path / "fit")]) == 0
    assert json.loads((tmp_path / "fit.gxe.fit.json").read_text())["predictor"]["predictors"] == ["q", "w"]


def test_what_does_not_belong_together_is_refused(data, after, tmp_path):  # noqa: F811
    common = dict(reference_manifest=data["tmp"] / "ref.gxe.ref.json", bed_path=str(data["prefix"]), env_path=data["tmp"] / "context.tsv",
                  covar_path=data["tmp"] / "covar.tsv", pheno_path=data["tmp"] / "traits.tsv", num_threads=1)
    with pytest.raises(TableError, match="was made without --pairs"):
        gxe_score.score_phenotypes_from_reference(**common, output_prefix=tmp_path / "a", predictors=after["tmp"] / "pred_alone",
                                                  pairs=data["tmp"] / "pairs.txt")
    few = pd.read_csv(data["tmp"] / "pairs.txt", sep=r"\s+", dtype=str).iloc[:-1]
    few.to_csv(tmp_path / "few.txt", sep="\t", index=False)
    with pytest.raises(TableError, match="lists other related people"):
        gxe_score.score_phenotypes_from_reference(**common, output_prefix=tmp_path / "b", predictors=after["tmp"] / "pred_families",
                                                  pairs=tmp_path / "few.txt")
    assert not list(tmp_path.glob("*.gxe.*"))


def test_the_pairs_come_with_the_predictors(data, after, tmp_path):  # noqa: F811
    assert main(["sumstats", "gxe", *data["common"], "--ldscores", str(data["tmp"] / "ref"), "--pheno", str(data["tmp"] / "traits.tsv"),
                 "--trait", "w", "--loco", str(after["tmp"] / "pred_families"), "--out", str(tmp_path / "x")]) == 0
    a, b = (_moments(f"{prefix}.loco.w") for prefix in (tmp_path / "x", after["tmp"] / "families"))
    assert a["relatives"]["pairs_sha256"] == b["relatives"]["pairs_sha256"] and a["predictor"]["predictors"] == ["w", "q"]


def test_a_device_gives_the_same(data, after, tmp_path, monkeypatch, devices):  # noqa: F811
    monkeypatch.setattr("summit.core.devices.resolve_devices", lambda request: () if request == "cpu" else devices)
    monkeypatch.setattr(gxe_score, "free_device_memory", lambda devices: 1 << 40)
    monkeypatch.setattr(gwe_ldscore_device, "WIDEST_BLOCK", 37)
    t = data["tmp"]
    gxe_score.score_phenotypes_from_reference(
        reference_manifest=t / "ref.gxe.ref.json", bed_path=str(data["prefix"]), env_path=t / "context.tsv", covar_path=t / "covar.tsv",
        pheno_path=t / "traits.tsv", output_prefix=tmp_path / "x", pairs=t / "pairs.txt", predictors=after["tmp"] / "pred_families", device="cuda")
    for name in TRAITS:
        for kind in ("gwas", "gwis"):
            a, b = (pd.read_csv(f"{prefix}.loco.{name}.gxe.{kind}.tsv.gz", sep="\t") for prefix in (tmp_path / "x", after["tmp"] / "families"))
            np.testing.assert_allclose(a.SCORE, b.SCORE, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(a.REL_M, b.REL_M, rtol=1e-6, atol=1e-7)
        a, b = (_moments(f"{prefix}.loco.{name}") for prefix in (tmp_path / "x", after["tmp"] / "families"))
        np.testing.assert_allclose(a["person_level"]["y_fc"], b["person_level"]["y_fc"], rtol=1e-6, atol=1e-5)
