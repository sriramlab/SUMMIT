"""Score-test families of the association engine: a Poisson family defined here (not shipped) runs through the same
products as the logistic one, and its score and information match a direct numpy computation of the Poisson score test
with covariates (synthetic data only)."""
from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import stats

from summit.core.tables import TableError
from summit.entrypoint import main
from summit.gwas import bundle as bundle_mod
from summit.gwas import families
from summit.gwas.engine import Options
from summit.gwas.parts import merge_parts
from summit.gwas.run import run_sumstats

import gwas_helpers as H


class Poisson(families.Family):
    """Counts with a log link: mean exp(Z beta), weight equal to the mean, no calibration and no refit."""
    name = "poisson"

    def code(self, values, trait):
        seen = values[np.isfinite(values)]
        if (seen < 0).any() or (seen % 1 != 0).any():
            raise TableError(f"trait {trait!r} is not a count")
        return values

    def fit_null(self, design, y, names, *, trait):
        beta = np.zeros(design.shape[1])
        beta[0] = np.log(y.mean())
        for iteration in range(1, 101):
            mu = np.exp(design @ beta)
            step = np.linalg.solve((design * mu[:, None]).T @ design, design.T @ (y - mu))
            beta += step
            if np.max(np.abs(step)) < 1e-12:
                break
        mu = np.exp(design @ beta)
        return families.NullFit(beta, mu, mu, iteration)


@pytest.fixture(scope="module")
def poisson():
    family = families.register(Poisson())
    yield family
    families.unregister("poisson")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("families")
    d = H.synthetic(tmp)
    rng = np.random.default_rng(23)
    n = d["X"].shape[0]
    age, sex = d["covar"][:, 0], d["covar"][:, 1]
    g = np.nan_to_num(d["X"][:, :20] - np.nanmean(d["X"][:, :20], 0)) @ rng.normal(0, 0.1, 20)
    c1 = rng.poisson(np.exp(0.5 + 0.02 * (age - 55) + 0.3 * sex + g)).astype(float)
    c2 = rng.poisson(np.exp(-1.2 + 0.4 * sex + 2 * g)).astype(float)       # mostly zeros: a skewed score
    c2[rng.random(n) < 0.15] = np.nan
    b2 = d["Y"][:, 4]
    counts = np.column_stack([c1, c2, b2])
    with open(tmp / "counts.tsv", "w") as fh:
        fh.write("FID IID c1 c2 b2\n")
        for i in range(n):
            fh.write(f"fp{i} p{i} " + " ".join("NA" if not np.isfinite(v) else f"{v:g}" for v in counts[i]) + "\n")
    d["counts"], d["tmp"] = counts, tmp
    return d


def _run(data, out, **kw):
    t = data["tmp"]
    return bundle_mod.Bundle(run_sumstats(geno=str(data["prefix"]), pheno=str(t / "counts.tsv"),
                                          covar=str(t / "covar.tsv"), out=str(t / out), quiet=True, **kw))


def poisson_oracle(data, t):
    """U and I of the Poisson score test of every variant (A1 counts, missing calls at the analysed people's mean),
    from an explicit fit and projection in float64, and the engine's validity rule."""
    X, covar, Y = data["X"], data["covar"], data["counts"]
    use = np.isfinite(covar).all(1) & np.isfinite(Y).any(1)
    use[3] = False                                        # this person's covariate row has a missing age
    Xa = np.where(np.isfinite(X), X, np.nanmean(X[use], 0))
    s = use & np.isfinite(Y[:, t])
    Z = np.column_stack([np.ones(s.sum()), covar[s]])
    y = Y[s, t]
    beta = np.zeros(Z.shape[1])
    beta[0] = np.log(y.mean())
    for _ in range(100):
        mu = np.exp(Z @ beta)
        step = np.linalg.solve((Z * mu[:, None]).T @ Z, Z.T @ (y - mu))
        beta += step
        if np.abs(step).max() < 1e-13:
            break
    mu = np.exp(Z @ beta)
    x = Xa[s]
    U = x.T @ (y - mu)
    B = (Z * mu[:, None]).T @ x
    I = (x * x * mu[:, None]).sum(0) - (B * np.linalg.solve((Z * mu[:, None]).T @ Z, B)).sum(0)
    xo = X[s]
    nobs = np.isfinite(xo).sum(0)
    cnt = np.nansum(xo, 0)
    mac = np.minimum(cnt, 2 * nobs - cnt)
    centered = np.nansum(xo * xo, 0) - cnt ** 2 / np.maximum(nobs, 1)
    Vw = (x * x * mu[:, None]).sum(0) - (mu @ x) ** 2 / mu.sum()
    valid = (mac >= 5) & (centered > 1e-8) & (I > 0) & (Vw <= 50 * I)
    return U, I, valid


# outputs are stored in float32, so double-precision products agree to float32 rounding
@pytest.mark.parametrize("precision, tol, device", [("double", 3e-7, "cpu"), ("single", 1e-4, "cpu"), ("double", 3e-7, "cuda")])
def test_poisson_score_matches_numpy(data, poisson, monkeypatch, precision, tol, device):
    monkeypatch.setattr("summit.gwas.run.choose_devices", lambda name, *_: ("cpu",) if name == "cuda" else ())
    b = _run(data, f"pois_{precision}_{device}", families={"poisson": ["c1", "c2"]},
             options=Options(precision=precision, block=64, device=device))
    assert b.families == {"poisson": ["c1", "c2"]} and b.logistic == []
    assert b.trait_info("c2")["model"] == "poisson" and b.trait_info("b2")["model"] == "linear"
    assert b.array("poisson_u").shape == (2, 240) and b.array("poisson_p").dtype == np.float64
    assert b.manifest["poisson"]["test"] == "score" and b.manifest["logistic"] is None
    for j, t in enumerate((0, 1)):
        U, I, valid = poisson_oracle(data, t)
        u = np.asarray(b.array("poisson_u")[j], float)
        info = np.asarray(b.array("poisson_info")[j], float)
        assert np.array_equal(np.isfinite(u), valid) and valid.sum() > 150
        np.testing.assert_allclose(u[valid], U[valid], rtol=tol, atol=tol * np.abs(U).max())
        np.testing.assert_allclose(info[valid], I[valid], rtol=tol)
        z = np.asarray(b.array("poisson_z")[j], float)
        np.testing.assert_allclose(z[valid], U[valid] / np.sqrt(I[valid]), rtol=tol, atol=tol)
        np.testing.assert_allclose(b.array("poisson_p")[j][valid], 2 * stats.norm.sf(np.abs(z[valid])), rtol=2e-5)
    frame = b.score_frame("c1")
    ok = np.isfinite(frame["Z"])
    np.testing.assert_allclose(frame["BETA"][ok], (frame["Z"] / frame["SE"])[ok] * frame["SE"][ok] ** 2, rtol=1e-5)
    assert np.isfinite(b.array("beta")[:2]).sum() > 300          # the count traits keep their linear statistics


def test_families_share_one_pass(data, poisson, tmp_path, capsys):
    both = _run(data, "both", binary=["b2"], families={"poisson": ["c1", "c2"]}, text=True,
                options=Options(firth_threshold=0.05))
    alone = _run(data, "pois_alone", families={"poisson": ["c1", "c2"]})
    assert both.families == {"logistic": ["b2"], "poisson": ["c1", "c2"]}
    for role in ("z", "p", "u", "info"):
        np.testing.assert_array_equal(both.array(f"poisson_{role}"), alone.array(f"poisson_{role}"))
    summary = both.manifest["summary"]
    assert summary["spa"] > 0 and summary["firth"] > 0 and len(both.firth()) == summary["firth"]
    assert {p.name.split(".")[0] for p in (both.path / "text").iterdir()} == {"c1", "c2", "b2"}
    assert main(["report", str(both.path)]) == 0
    text = capsys.readouterr().out
    assert "poisson model: score test for 2 trait(s)" in text and "problem" not in text
    with pytest.raises(TableError, match="given to the logistic and poisson models"):
        _run(data, "clash", binary=["b2"], families={"poisson": ["b2"]})
    with pytest.raises(TableError, match="no score-test family named 'gamma'"):
        _run(data, "unknown", families={"gamma": ["c1"]})


def test_poisson_parts_merge_bitwise(data, poisson, tmp_path):
    kw = dict(families={"poisson": ["c1", "c2"]}, binary=["b2"], options=Options(block=32, firth_threshold=0.05))
    whole = _run(data, "pw", **kw)
    for k in (1, 2, 3):
        _run(data, "pp", part=(k, 3), **kw)
    merged = bundle_mod.Bundle(merge_parts(data["tmp"] / "pp", quiet=True))
    for name in sorted(p.name for p in whole.path.iterdir() if p.suffix in (".npy", ".tsv")):
        assert (whole.path / name).read_bytes() == (merged.path / name).read_bytes(), name
    m = merged.manifest
    assert [x["trait"] for x in json.loads((data["tmp"] / "pp.part-1-of-3.sumstats" / "manifest.json").read_text())
            ["part"]["null_models"]] == ["b2", "c1", "c2"]
    assert m["summary"] == whole.manifest["summary"]
