"""The association engine of `summit sumstats` against float64 oracles on synthetic PLINK data."""
from __future__ import annotations

import json

import numpy as np
import pytest

from summit.core.tables import TableError
from summit.gwas import bundle as bundle_mod
from summit.gwas.engine import Options
from summit.gwas.null import SeparationError
from summit.gwas.run import run_sumstats

import gwas_helpers as H


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("gwas")
    d = H.synthetic(tmp)
    d["tmp"] = tmp
    return d


def _run(data, name, **kw):
    opts = kw.pop("options", Options())
    return bundle_mod.Bundle(run_sumstats(geno=str(data["prefix"]), pheno=str(data["tmp"] / "pheno.tsv"),
                                          covar=str(data["tmp"] / "covar.tsv"), out=str(data["tmp"] / name),
                                          options=opts, quiet=True, **kw))


@pytest.fixture(scope="module")
def linear_oracle(data):
    return H.oracle_linear(data)


@pytest.fixture(scope="module")
def logistic_oracle(data):
    return H.oracle_logistic(data)


@pytest.fixture(scope="module")
def binary_run(data):
    return _run(data, "binary", binary=True, options=Options(firth_threshold=0.01))


def _close(a, b, rtol, atol=0.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert np.array_equal(np.isnan(a), np.isnan(b)), f"NA pattern differs at {np.flatnonzero(np.isnan(a) != np.isnan(b))[:10]}"
    ok = np.isfinite(a)
    np.testing.assert_allclose(a[ok], b[ok], rtol=rtol, atol=atol)


@pytest.mark.parametrize("anchor_min", [512, 40])
@pytest.mark.parametrize("precision", ["single", "double"])
def test_linear_matches_least_squares(data, linear_oracle, anchor_min, precision):
    b = _run(data, f"lin_{anchor_min}_{precision}", anchor_min=anchor_min,
             options=Options(precision=precision, block=64))
    beta, se, nn = linear_oracle
    tol = 2e-4 if precision == "single" else 2e-6
    _close(b.array("beta"), beta, rtol=tol, atol=tol * np.nanmax(np.abs(beta)))
    _close(b.array("se"), se, rtol=tol)
    np.testing.assert_array_equal(b.array("n"), nn)
    info = b.trait_info("q3")
    assert info["dropped"] == ["sex"] and info["design_rank"] == 4
    assert b.trait_info("q1")["design_rank"] == 5


@pytest.mark.parametrize("anchor_min", [512, 1])
def test_a_covariate_category_without_any_call(tmp_path, anchor_min):
    """At each variant every call of one category (a genotyping batch, say) is missing, so that the category's indicator
    has no variation left: the estimates are those of the people called with the other covariates."""
    rng = np.random.default_rng(3)
    n, m = 900, 60
    X = rng.binomial(2, rng.uniform(0.05, 0.95, m), size=(n, m)).astype(float)
    batch = rng.integers(0, 7, n)
    for j in range(m):
        X[(batch == 1 + j % 6) | (rng.random(n) < 0.01 * (j % 3)), j] = np.nan
    C = np.column_stack([rng.normal(size=(n, 2)), batch[:, None] == np.arange(1, 7)]).astype(float)
    Y = np.column_stack([C @ rng.normal(size=8) + rng.normal(size=n) for _ in range(2)])
    Y[rng.random(n) < 0.2, 1] = np.nan
    H.write_bed(tmp_path / "geno", X)
    for name, table in (("y", Y), ("c", C)):
        with open(tmp_path / f"{name}.tsv", "w") as fh:
            fh.write("FID IID " + " ".join(f"{name}{k}" for k in range(table.shape[1])) + "\n")
            for i, row in enumerate(table):
                fh.write(f"fp{i} p{i} " + " ".join("NA" if np.isnan(v) else f"{v:.17g}" for v in row) + "\n")
    out = run_sumstats(geno=str(tmp_path / "geno"), pheno=str(tmp_path / "y.tsv"), covar=str(tmp_path / "c.tsv"),
                       out=str(tmp_path / "o"), quiet=True, anchor_min=anchor_min, options=Options(precision="double"))
    beta, se = np.load(out / "beta.npy"), np.load(out / "se.npy")
    for t in range(2):
        for j in range(m):
            s = np.isfinite(X[:, j]) & np.isfinite(Y[:, t])
            Q, _ = np.linalg.qr(np.column_stack([np.ones(s.sum()), np.delete(C[s], 2 + j % 6, axis=1)]))
            x, y = (v - Q @ (Q.T @ v) for v in (X[s, j], Y[s, t]))
            b = x @ y / (x @ x)
            np.testing.assert_allclose([beta[t, j], se[t, j]], [b, np.sqrt((y @ y - b * (x @ y)) / (s.sum() - 9) / (x @ x))],
                                       rtol=2e-6, atol=1e-7)


def test_code_paths_agree(data):
    """Dense and carrier paths, block sizes and thread counts give the same numbers."""
    ref = _run(data, "path_ref", binary=True, options=Options(precision="double", sparse_maf=0.0, block=4096))
    for name, opts in {"sparse": Options(precision="double", sparse_maf=0.6, block=17),
                       "threads": Options(precision="double", sparse_maf=0.2, block=33, threads=4)}.items():
        other = _run(data, f"path_{name}", binary=True, options=opts)
        for arr in ("beta", "se", "af", "logistic_u", "logistic_info", "logistic_z"):
            _close(other.array(arr), ref.array(arr), rtol=2e-6, atol=1e-7)
        np.testing.assert_array_equal(other.array("n"), ref.array("n"))
        np.testing.assert_allclose(other.array("logistic_p"), ref.array("logistic_p"), rtol=1e-6, equal_nan=True)


def test_logistic_score_matches_oracle(data, logistic_oracle, binary_run):
    b = binary_run
    assert b.logistic == ["b1", "b2", "b3"]
    for j, t in enumerate((3, 4, 5)):
        o = logistic_oracle[t]
        valid = o["valid"]
        U = np.asarray(b.array("logistic_u")[j], float)
        I = np.asarray(b.array("logistic_info")[j], float)
        assert np.array_equal(np.isfinite(U), valid)
        np.testing.assert_allclose(U[valid], o["U"][valid], rtol=1e-4, atol=1e-4 * np.abs(o["U"]).max())
        np.testing.assert_allclose(I[valid], o["I"][valid], rtol=1e-4)
        z = np.asarray(b.array("logistic_z")[j], float)
        np.testing.assert_allclose(z[valid], o["z"][valid], rtol=1e-4, atol=1e-5)


def test_saddlepoint_p_values(data, logistic_oracle, binary_run):
    b = binary_run
    checked_exact = checked_fast = 0
    for j, t in enumerate((3, 4, 5)):
        o = logistic_oracle[t]
        p = np.asarray(b.array("logistic_p")[j], float)
        z = o["z"]
        valid = o["valid"]
        af = np.asarray(b.array("af")[t], float)
        maf = np.minimum(af, 1 - af)
        for v in np.flatnonzero(valid & (np.abs(z) > 1.96)):
            g = o["gt"][:, v]
            expect = H.spa_two_sided(g, o["mu"], o["U"][v] * (-1 if o["flip"][v] else 1), o["I"][v])
            if maf[v] >= 0.012:
                assert abs(np.log10(p[v]) - np.log10(expect)) < 2e-3, (v, p[v], expect)
                checked_exact += 1
            elif maf[v] < 0.008:
                assert abs(np.log10(p[v]) - np.log10(expect)) < 0.1, (v, p[v], expect)
                checked_fast += 1
        normal = valid & (np.abs(z) <= 1.96)
        from scipy import stats
        np.testing.assert_allclose(p[normal], 2 * stats.norm.sf(np.abs(z[normal])), rtol=1e-4)
    assert checked_exact >= 5 and checked_fast >= 1, (checked_exact, checked_fast)


def _trait_design(data, t):
    """The oracle's design for trait t: intercept and standardized covariates over the trait's people."""
    use, Y = H.analysis_people(data)
    s = use & np.isfinite(Y[:, t])
    Z = np.column_stack([np.ones(s.sum()), data["covar"][s]])
    Z = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1)
    Z[:, 0] = 1
    return s, Z


def test_firth_exact_matches_logistf(data, logistic_oracle, binary_run):
    table = binary_run.firth()
    assert len(table) >= 3 and (table.CONVERGED == 1).all()
    for row in table.itertuples():
        t = binary_run.traits.index(row.TRAIT)
        o = logistic_oracle[t]
        v = row.VARIANT_INDEX
        s, Zt = _trait_design(data, t)
        xm = np.where(o["flip"][v], 2 - data["X"][s, v], data["X"][s, v])
        use, _ = H.analysis_people(data)
        mean = np.nanmean(np.where(o["flip"][v], 2 - data["X"][use, v], data["X"][use, v]))
        xm = np.where(np.isfinite(xm), xm, mean)
        null = H.firth_logistf(Zt, o["y"], np.arange(Zt.shape[1]), np.zeros(Zt.shape[1]))[0]
        b, lrt = H.firth_exact(Zt, xm, o["y"], null)
        sign = -1.0 if o["flip"][v] else 1.0
        assert abs(row.BETA - sign * b) < 1e-6 * max(1.0, abs(b)), (row.BETA, sign * b)
        from scipy import stats
        assert abs(np.log10(row.P) - np.log10(stats.chi2.sf(lrt, 1))) < 1e-6
        assert abs(row.SE - abs(row.BETA) / np.sqrt(lrt)) < 1e-6 * row.SE
    frame = binary_run.logistic_frame(table.TRAIT.iloc[0])
    assert (frame["FIRTH"] == "Y").sum() == (table.TRAIT == table.TRAIT.iloc[0]).sum()


def test_firth_approx_matches_one_dimensional_fit(data, logistic_oracle):
    b = _run(data, "firth_approx", binary=True, options=Options(firth_threshold=0.01, firth="approx"))
    table = b.firth()
    assert len(table) >= 3
    for row in table.itertuples():
        t = b.traits.index(row.TRAIT)
        o = logistic_oracle[t]
        v = row.VARIANT_INDEX
        b_minor, lrt = H.firth_offset(o["gt"][:, v], o["mu"], o["y"])
        sign = -1.0 if o["flip"][v] else 1.0
        assert row.CONVERGED == 1
        assert abs(row.BETA - sign * b_minor) < 1e-5 * max(1.0, abs(b_minor))
        from scipy import stats
        assert abs(np.log10(row.P) - np.log10(stats.chi2.sf(lrt, 1))) < 1e-4
    assert b.manifest["logistic"]["firth"].endswith("(approximate)")


def test_binary_traits_keep_linear_probability_estimates(data, linear_oracle, binary_run):
    beta, se, _ = linear_oracle
    _close(binary_run.array("beta")[3:], beta[3:], rtol=2e-4, atol=2e-4 * np.nanmax(np.abs(beta[3:])))
    info = binary_run.trait_info("b3")
    assert info["model"] == "logistic" and info["n_cases"] + info["n_controls"] == info["n"]
    assert binary_run.trait_info("q1")["model"] == "linear"


def test_manifest_and_text_tables(data, tmp_path):
    b = _run(data, "text", binary=["b2"], text=True, options=Options(firth_threshold=0))
    m = b.manifest
    assert m["summit_file"] == "sumstats" and m["content"] == "aggregate"
    assert [t["name"] for t in m["traits"]] == data["names"]
    files = sorted(p.name for p in (b.path / "text").iterdir())
    assert len(files) == 6 and all(f.endswith((".tsv.zst", ".tsv.gz")) for f in files)
    import pandas as pd
    lin = pd.read_csv(next((b.path / "text").glob("q1.tsv*")), sep="\t")
    assert list(lin.columns) == bundle_mod.TEXT_LINEAR
    assert (lin["COV_RANK"] == 4).all()
    log_frame = pd.read_csv(next((b.path / "text").glob("b2.tsv*")), sep="\t")
    assert {"Z", "P", "FIRTH"} <= set(log_frame.columns)
    from summit.sumstats.sumstats import Sumstats
    ss = Sumstats.from_file(str(next((b.path / "text").glob("q1.tsv*"))), name="q1")
    assert ss is not None


def test_outputs_hold_no_participant_identifiers(data):
    b = _run(data, "ids", binary=True)
    texts = [(b.path / "manifest.json").read_text(), (data["tmp"] / "ids.log").read_text(),
             (data["tmp"] / "ids.run.json").read_text(), (b.path / "variants.tsv").read_text()]
    if (b.path / "firth.tsv").exists():
        texts.append((b.path / "firth.tsv").read_text())
    import re
    for text in texts:
        assert not re.search(r"\bf?p\d+\b", text)


def test_refuses_existing_output_and_bad_inputs(data, tmp_path):
    with pytest.raises(FileExistsError):
        _run(data, "binary", binary=True)
    bad = tmp_path / "pheno_text.tsv"
    lines = (data["tmp"] / "pheno.tsv").read_text().splitlines()
    lines[1] = " ".join(lines[1].split()[:2] + ["high"] + lines[1].split()[3:])
    bad.write_text("\n".join(lines) + "\n")
    with pytest.raises(TableError, match="q1"):
        run_sumstats(geno=str(data["prefix"]), pheno=str(bad), out=str(tmp_path / "x"), quiet=True)
    with pytest.raises(TableError, match="binary"):
        run_sumstats(geno=str(data["prefix"]), pheno=str(data["tmp"] / "pheno.tsv"), traits=["q1"], binary=True,
                     out=str(tmp_path / "y"), quiet=True)
    assert not (tmp_path / "y.sumstats").exists()
    run = json.loads((tmp_path / "y.run.json").read_text())
    assert run["status"] == "failed"


def test_separated_trait_is_refused(data, tmp_path):
    lines = (data["tmp"] / "pheno.tsv").read_text().splitlines()
    cov = {l.split()[1]: l.split() for l in (data["tmp"] / "covar.tsv").read_text().splitlines()[1:]}
    out = [lines[0]]
    for line in lines[1:]:
        f = line.split()
        sex = cov[f[1]][3]
        f[6] = sex                        # b2 (column 7) equals sex: perfect separation
        out.append(" ".join(f))
    path = tmp_path / "sep.tsv"
    path.write_text("\n".join(out) + "\n")
    with pytest.raises(SeparationError, match="sex"):
        run_sumstats(geno=str(data["prefix"]), pheno=str(path), covar=str(data["tmp"] / "covar.tsv"),
                     traits=["b2"], binary=True, out=str(tmp_path / "sep"), quiet=True)


def test_null_fit_with_few_cases_and_a_strong_covariate():
    """A finite maximum that whole Newton steps from the intercept overshoot."""
    from scipy.optimize import minimize
    from summit.gwas.null import fit_logistic_null

    failed = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        y = np.r_[np.ones(20), np.zeros(700)]
        x = rng.normal(size=720) + 1.8 * y
        D = np.column_stack([np.ones(720), x, x * x - 1])
        loss = lambda b: np.logaddexp(0, D @ b).sum() - y @ (D @ b)
        best = minimize(loss, np.r_[-3.5, 0, 0], method="BFGS")
        if np.abs(D @ best.x).max() > 25:                                 # reported as separation
            continue
        found = fit_logistic_null(D, y, ["1", "x", "x2"], trait="t")
        assert loss(found.coefficients) <= best.fun + 1e-6
        b = np.r_[np.log(20 / 700), 0, 0]
        with np.errstate(all="ignore"):
            for _ in range(60):
                mu = 1 / (1 + np.exp(-D @ b))
                try:
                    b = b + np.linalg.solve((D * (mu * (1 - mu))[:, None]).T @ D, D.T @ (y - mu))
                except np.linalg.LinAlgError:
                    break
            failed += not (loss(b) <= best.fun + 1e-6)
    assert failed                                                         # whole steps alone do not always get there
