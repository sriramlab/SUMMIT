"""The whole-genome predictor (summit.loco) against dense algebra and refits without a person. The part that a GPU runs is run
with NumPy here; set SUMMIT_TEST_DEVICE=cuda to run it on a GPU as well. Synthetic data only."""
from __future__ import annotations

import os

import numpy as np
import pytest

from summit import gwldcore
from summit.core.products import Products
from summit.gwas.setup import prepare
from summit.loco import fit as loco_fit
from summit.loco.products import HostResiduals, Residuals

import gwas_helpers as H

DEVICES = ["cpu"] + [d for d in os.environ.get("SUMMIT_TEST_DEVICE", "").replace("+", ",").split(",") if d]


def _codes(X):
    n, m = X.shape
    code = np.where(np.isnan(X), 1, np.select([X == 2, X == 1], [0, 2], 3)).astype(np.uint8)
    padded = np.zeros((m, (n + 3) // 4 * 4), np.uint8)
    padded[:, :n] = code.T
    return padded[:, 0::4] | padded[:, 1::4] << 2 | padded[:, 2::4] << 4 | padded[:, 3::4] << 6


def _standardized(X):
    Z = X - np.nanmean(X, 0)
    sd = np.sqrt(np.nansum(Z * Z, 0) / len(X))
    return np.nan_to_num(Z / np.where(sd > 0, sd, np.inf))


@pytest.mark.parametrize("rows", [None, np.r_[3:900, 950:2301]])
@pytest.mark.parametrize("kind", [HostResiduals, Residuals])
def test_person_products_match_dense_algebra(rows, kind):
    rng = np.random.default_rng(2)
    n_file, m, T, K = 2301, 300, 3, 4
    X = rng.binomial(2, rng.uniform(0.02, 0.9, m), (n_file, m)).astype(float)
    X[rng.random(X.shape) < 0.01] = np.nan
    X[:, 7] = 1.0                                                         # no variation
    used = X if rows is None else X[rows]
    n, G, Q = len(used), _standardized(used), 2 * T                       # two probes of each trait
    seen = rng.random((n, T)) < 0.9
    w = np.where(np.tile(seen, 2), rng.choice([-1.0, 1.0], (n, Q)), 0.0)
    e = np.where(np.tile(seen, 3), rng.normal(size=(n, T + Q)), 0.0)
    z = rng.normal(size=(n, K))
    r = kind(Products(n_file, rows, ddof=0), e, w, z, 1)
    block = r.block(_codes(X))
    np.testing.assert_allclose(r.gram(block), G.T @ G, atol=2e-3 * np.sqrt(n))
    if kind is HostResiduals:                                             # from some of the people: n times their correlations
        r.gram_skip, some = 2, (np.arange(n) // 2048) % 2 == 0
        got = r.gram(block)
        part = G[some] / np.sqrt(np.maximum(np.square(G[some]).sum(0), 1e-30))
        np.testing.assert_allclose(np.diag(got), np.where(block.varies, n, 0))
        np.testing.assert_allclose(got - np.diag(np.diag(got)), n * (part.T @ part) * (1 - np.eye(m)), atol=2e-3 * np.sqrt(n))
    np.testing.assert_allclose(r.scores(block), G.T @ e, atol=1e-3)
    change, shift, own = rng.normal(0, 0.05, (m, T + Q)), rng.normal(0, 0.1, (K, T + Q)), np.ones(Q)
    block = r.block(_codes(X), block)
    cross, squares = r.advance(block, change, shift, own)
    moved = G @ change
    after = np.where(np.tile(seen, 3), e - moved - z @ shift, 0.0)
    np.testing.assert_allclose(r.host(), after[:, :T], atol=1e-5)
    np.testing.assert_allclose(cross, z.T @ after, atol=2e-3)
    np.testing.assert_allclose(squares, np.square(after[:, :T]).sum(0), rtol=1e-5)
    np.testing.assert_allclose(own, 1.0 + (w * moved[:, T:]).sum(0), rtol=1e-5)
    np.testing.assert_allclose(r.take_predicted(), moved[:, :T], atol=1e-5)
    assert not r.take_predicted().any()
    product = r.zeros(2)
    r.add_product(block, change[:, 1:3], product)
    np.testing.assert_allclose(product, moved[:, 1:3], atol=1e-5)
    np.testing.assert_allclose(r.scores(block, z), G.T @ np.column_stack([after, z]), atol=3e-3)


def _posterior(gram, score, noise, prior, variance, beta, sweeps=400, tolerance=1e-24, weight=None):
    change = np.empty_like(beta)
    gwldcore.wg_posterior(gram.astype(np.float32), score, np.ones(noise.size), noise, prior, variance,
                          np.ones(len(beta)) if weight is None else weight, beta, change, sweeps, tolerance)
    return change


def test_one_component_is_ridge_regression_and_its_derivative():
    rng = np.random.default_rng(4)
    n, m = 500, 40
    X = rng.normal(size=(n, m)) + rng.normal(size=(n, 1))
    X = (X - X.mean(0)) / X.std(0)
    columns = np.column_stack([X[:, :5].sum(1) * 0.2 + rng.normal(size=n), rng.choice([-1.0, 1.0], (n, 3))])
    noise, v, beta, weight = np.array([0.9]), 0.01, np.zeros((m, 4)), rng.uniform(0.5, 2, m)
    change = _posterior(X.T @ X, X.T @ columns, noise, np.ones((1, 1)), np.array([[v]]), beta, weight=weight)
    np.testing.assert_allclose(beta, np.linalg.solve(X.T @ X + np.diag(noise[0] / (v * weight)), X.T @ columns), atol=2e-6)
    np.testing.assert_allclose(change, beta, atol=1e-15)


def test_the_probe_is_the_derivative_of_the_mixture_posterior():
    rng = np.random.default_rng(5)
    n, m = 800, 30
    X = rng.normal(size=(n, m)) + 0.7 * rng.normal(size=(n, 1))
    X = (X - X.mean(0)) / X.std(0)
    y, w = X[:, 0] * 0.3 + X[:, 9] * 0.1 + rng.normal(size=n), rng.choice([-1.0, 1.0], n)
    noise, prior, variance = np.array([1.0]), np.array([[0.8, 0.15, 0.05]]), np.array([[0.0, 0.003, 0.05]])

    def solve(target):
        beta = np.zeros((m, 2))
        _posterior(X.T @ X, X.T @ np.column_stack([target, w]), noise, prior, variance, beta)
        return beta

    step = 1e-2
    slope = (solve(y + step * w)[:, 0] - solve(y - step * w)[:, 0]) / (2 * step)
    np.testing.assert_allclose(solve(y)[:, 1], slope, atol=2e-4)
    assert np.abs(slope).max() > 0.01


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    """600 people and 400 variants of three chromosomes with LD, two polygenic traits, one with missing people."""
    tmp = tmp_path_factory.mktemp("loco_fit")
    rng = np.random.default_rng(8)
    n, m = 600, 400
    base = rng.normal(size=(n, m))
    for j in range(1, m):
        base[:, j] = 0.6 * base[:, j - 1] + 0.8 * base[:, j]
    X = (base > 0.3).astype(float) + (base > 1.2)
    X[rng.random(X.shape) < 0.005] = np.nan
    chrom = np.repeat([1, 2, 5], [160, 130, 110])
    H.write_bed(tmp / "g", X, chrom=chrom)
    G, covar = _standardized(X), rng.normal(size=(n, 2))
    b = np.where(rng.random((m, 2)) < 0.3, rng.normal(0, 0.09, (m, 2)), 0.0)
    Y = 5.0 + covar @ rng.normal(size=(2, 2)) + 2.0 * (G @ b + rng.normal(0, 0.7, (n, 2)))
    Y[rng.random(n) < 0.1, 1] = np.nan
    for name, table in (("y", Y), ("c", covar)):
        with open(tmp / f"{name}.tsv", "w") as handle:
            handle.write("FID IID " + " ".join(f"{name}{k}" for k in range(table.shape[1])) + "\n")
            handle.writelines(f"fp{i} p{i} " + " ".join("NA" if np.isnan(v) else repr(float(v)) for v in row) + "\n"
                              for i, row in enumerate(table))
    return dict(tmp=tmp, X=X, G=G, Y=Y, covar=covar, chrom=chrom)


def _fit(cohort, **options):
    t, held = cohort["tmp"], []
    setup = prepare(str(t / "g"), str(t / "y.tsv"), None, str(t / "c.tsv"))

    def create(names):
        held.append(np.zeros((setup.P, len(names), setup.n), np.float32))
        return held[-1]

    found = loco_fit.fit(setup, loco_fit.Options(**{"block": 50, "passes": 60, "tolerance": 1e-6, "sweeps": 50, "settled": 1e-12, **options}),
                         create)
    return setup, found, held[0]


def test_ridge_scores_are_predictions_without_the_person(cohort, monkeypatch):
    """With one normal component and its weight fixed, the exact answer is known: refit without each person."""
    monkeypatch.setattr(loco_fit, "priors", lambda variants: (np.ones(1), np.ones((1, 1))))
    setup, found, scores = _fit(cohort, tolerance=-1.0)
    G, chrom = cohort["G"], cohort["chrom"]
    y, Z = cohort["Y"][:, 0], np.column_stack([np.ones(len(G)), cohort["covar"]])
    P = np.eye(len(G)) - Z @ np.linalg.solve(Z.T @ Z, Z.T)
    size = np.sqrt(y @ P @ y / len(y))
    p = np.nanmean(cohort["X"], 0) / 2
    w = (2 * p * (1 - p)) ** 0.7
    shrink = np.diag((1 - found.heritability[0]) * G.shape[1] / found.heritability[0] * w.mean() / w)
    A = np.linalg.inv(G.T @ P @ G + shrink)
    b, S = A @ (G.T @ P @ y), G @ A @ G.T @ P
    np.testing.assert_allclose(found.own[0, :, 0].sum(), np.trace(P @ S) / len(y), atol=0.01)      # 16 probes in 600 people
    e = P @ (y - G @ b)
    for c, name in enumerate(found.chromosomes):
        at = chrom == int(name)
        rest = 1 - found.own[0, :, 0].sum() - Z.shape[1] / len(y)
        np.testing.assert_allclose(scores[0, c], G[:, at] @ b[at] - found.own[0, c, 0] * e / rest, atol=2e-3 * size)
    left_out = np.array([(y - G @ b)[i] for i in range(3)])
    for i in range(3):                                                    # the same without the person, by refitting
        keep = np.arange(len(y)) != i
        Zi, Gi = Z[keep], G[keep]
        Q = np.eye(keep.sum()) - Zi @ np.linalg.solve(Zi.T @ Zi, Zi.T)
        bi = np.linalg.solve(Gi.T @ Q @ Gi + shrink, Gi.T @ Q @ y[keep])
        assert abs(scores[0, :, i].sum() - G[i] @ bi) < 0.35 * abs(left_out[i] - (y[i] - G[i] @ bi)) + 0.02 * size


def test_many_covariates_leave_no_part_of_the_person(tmp_path, monkeypatch):
    """With 60 covariates in 600 people, against the predictions of refits without each person (closed form)."""
    monkeypatch.setattr(loco_fit, "priors", lambda variants: (np.ones(1), np.ones((1, 1))))
    rng = np.random.default_rng(21)
    n, m, T, K = 600, 300, 12, 60
    X = rng.binomial(2, 0.4, (n, m)).astype(float)
    G, covar = _standardized(X), rng.normal(size=(n, K))
    Y = G @ rng.normal(0, np.sqrt(0.5 / m), (m, T)) + covar @ rng.normal(0, 0.1, (K, T)) + rng.normal(0, 0.7, (n, T))
    H.write_bed(tmp_path / "g", X, chrom=np.repeat([1, 2], m // 2))
    for name, table in (("y", Y), ("c", covar)):
        with open(tmp_path / f"{name}.tsv", "w") as handle:
            handle.write("FID IID " + " ".join(f"{name}{k}" for k in range(table.shape[1])) + "\n")
            handle.writelines(f"fp{i} p{i} " + " ".join(map(repr, map(float, row))) + "\n" for i, row in enumerate(table))
    _, found, scores = _fit(dict(tmp=tmp_path), tolerance=-1.0, probe_people=10 ** 9)
    p, part = X.mean(0) / 2, []
    w = (2 * p * (1 - p)) ** 0.7
    W = np.column_stack([np.ones(n), covar, G])
    for t in range(T):
        h2 = found.heritability[t]
        A = np.linalg.inv(W.T @ W + np.diag(np.r_[np.zeros(K + 1), (1 - h2) * m / h2 * w.mean() / w]))
        b = A @ (W.T @ Y[:, t])
        without = (Y[:, t] - W @ b) / (1 - np.einsum("ij,jk,ik->i", W, A, W))                      # the residuals of the refits
        fitted = G @ b[K + 1:] - np.einsum("ij,jk,ik->i", G, A[K + 1:], W) * without
        extra = scores[t].sum(0) - fitted
        part.append((extra @ without) / (found.own[0, :, t].sum() * without @ without))
    assert abs(np.mean(part)) < 0.02                                      # 0.1 when h leaves out the covariates


def test_a_fit_that_repeats_the_people_is_not_used(cohort, monkeypatch):
    monkeypatch.setattr(loco_fit, "LEAST", 2.0)
    _, found, scores = _fit(cohort, passes=2)
    assert not found.combined.any() and not found.explained.any() and not scores.any()


def test_high_heritability_is_used_as_far_as_it_is_certain():
    people, traits = np.full(5, 1000.0), np.array([0.02, 0.5, 0.9, 0.9, 1.6])
    square = np.array([1e5, 1e5, 1e5, 20.0, 20.0]) + people ** 2 / people   # tr(PKPK); the last two have a standard error of 0.32
    related = people + traits * (square - people)
    found = loco_fit._heritability(related, people, square, people, people)
    np.testing.assert_allclose(found, [0.02, 0.5, 0.9 - 2 * np.sqrt(2 / 1e5), 0.7, 0.7], atol=1e-12)


def test_priors_have_the_average_variance_and_equal_shares_by_size():
    for variants in (300, 450_000, 9_000_000):
        ratio, weights = loco_fit.priors(variants)
        np.testing.assert_allclose([weights.sum(1), weights @ ratio], 1.0)
        assert (weights >= 0).all() and ratio[0] == 0 and (weights[0] > 0).sum() == 1
        shares = (weights[1] * ratio)[1:]
        np.testing.assert_allclose(shares, shares[0])
    assert ratio[-1] / variants > 1 / 1000


def test_predictions_are_combined_as_nonnegative_least_squares():
    from scipy.optimize import nnls

    rng = np.random.default_rng(12)
    n, T = 500, 6
    a, b = rng.normal(size=(2, n, T))
    y = 0.4 * a + 0.3 * b * np.array([1, 0, -1, 1, 1, 0]) + rng.normal(size=(n, T))
    b[:, 3], a[:, 4], b[:, 4] = a[:, 3], 0.0, 0.0                         # the same prediction twice; no prediction
    predicted = np.stack([a, b])
    weights, explained = loco_fit._combine(y, np.concatenate([a, b], axis=1))
    for t in range(T):
        exact, left = nnls(predicted[:, :, t].T, y[:, t])
        np.testing.assert_allclose(1 - explained[t], left ** 2 / (y[:, t] @ y[:, t]), rtol=1e-6)
        if t not in (3, 4):
            np.testing.assert_allclose(weights[:, t], exact, atol=1e-6)
    assert (weights >= 0).all() and np.isfinite(weights).all()
    one, share = loco_fit._combine(y, a)
    assert (one == 1).all() and np.isclose(share[0], 1 - np.square(y - a)[:, 0].sum() / (y[:, 0] @ y[:, 0]))


def test_heritability_is_haseman_elston_regression(cohort, monkeypatch):
    """Against the dense relatedness matrix, up to the random probes in tr(PKPK) and the scaling of tr(PK) to the people."""
    monkeypatch.setattr(loco_fit, "LIMITS", (-10.0, 10.0, 10.0))
    monkeypatch.setattr(loco_fit, "priors", lambda variants, own=loco_fit.priors: (own(variants)[0], own(variants)[1][1:]))
    fits = [_fit(cohort, passes=1, sweeps=1, seed=seed)[1] for seed in range(12)]
    assert fits[0].variants == 400
    heritability = np.array([found.heritability for found in fits])
    p = np.nanmean(cohort["X"], 0) / 2
    w = (2 * p * (1 - p)) ** 0.7
    K = (cohort["G"] * w) @ cohort["G"].T / w.sum()
    for t in range(2):
        seen = np.isfinite(cohort["Y"][:, t])
        Z = np.column_stack([np.ones(seen.sum()), cohort["covar"][seen]])
        P = np.eye(seen.sum()) - Z @ np.linalg.solve(Z.T @ Z, Z.T)
        y, A = P @ cohort["Y"][seen, t], P @ K[np.ix_(seen, seen)] @ P
        y /= np.sqrt(np.mean(y * y))
        df = seen.sum() - Z.shape[1]
        exact = (y @ A @ y - np.trace(A) * (y @ y) / df) / (np.trace(A @ A) - np.trace(A) ** 2 / df)
        spread = heritability[:, t].std(ddof=1) / np.sqrt(len(fits))
        assert spread < 0.05 * exact and abs(heritability[:, t].mean() - exact) < 3 * spread + 0.02 * exact


def test_a_list_of_variants_is_the_same_as_files_with_them(cohort, tmp_path):
    chosen = np.flatnonzero(np.random.default_rng(3).random(400) < 0.4)
    t = cohort["tmp"]
    H.write_bed(tmp_path / "part", cohort["X"][:, chosen], chrom=cohort["chrom"][chosen])
    out = []
    for geno, variants in ((t / "g", chosen), (tmp_path / "part", None)):
        setup, held = prepare(str(geno), str(t / "y.tsv"), None, str(t / "c.tsv")), []
        loco_fit.fit(setup, loco_fit.Options(block=37), lambda names: held.append(np.zeros((2, len(names), setup.n), np.float32))
                     or held[-1], None, variants)
        out.append(held[0])
    np.testing.assert_array_equal(*out)


@pytest.mark.parametrize("device", DEVICES)
def test_a_fit_with_the_products_of_a_gpu_is_that_of_the_cpu(cohort, monkeypatch, device):
    setup, found, scores = _fit(cohort, passes=6, tolerance=0.0)
    monkeypatch.setattr(loco_fit, "open_residuals",
                        lambda products, start, probes, design, gram_people: Residuals(products, start, probes, design, 1))
    _, other, same = _fit(cohort, passes=6, tolerance=0.0, device=device)
    np.testing.assert_allclose(other.heritability, found.heritability, rtol=1e-4)
    np.testing.assert_allclose(other.own, found.own, atol=1e-4)
    np.testing.assert_allclose(same, scores, atol=2e-3 * np.nanstd(cohort["Y"]))


def test_from_files_to_association(cohort, tmp_path):
    from summit.core.loco import LocoStore
    from summit.entrypoint import main

    t, out = cohort["tmp"], tmp_path / "out"
    common = ["--pheno", str(t / "y.tsv"), "--covar", str(t / "c.tsv"), "--geno", str(t / "g"), "--threads", "2", "--quiet"]
    assert main(["pgs", "loco", *common, "--block", "50", "--out", str(out), "--dry-run"]) == 0 and not list(tmp_path.iterdir())
    assert main(["pgs", "loco", *common, "--block", "50", "--out", str(out)]) == 0
    store = LocoStore(out)
    assert store.traits == ["y0", "y1"] and store.chromosomes == ["1", "2", "5"] and store.scores.shape == (2, 3, 600)
    assert (store.path.stat().st_mode & 0o077) == 0                       # values of people: for the owner only
    record = store.manifest
    assert record["content"] == "participant-level" and record["variants"] == 400 and 0 < record["traits"][0]["explained"] < 1
    assert main(["pgs", "loco", *common, "--out", str(out)]) == 2          # exists
    assert main(["pgs", "loco", *common, "--out", str(out) + "2", "--memory-gib", "0.0001"]) == 2 and not store.path.with_name("out2.loco").exists()
    assert main(["sumstats", *common, "--loco", str(out), "--out", str(tmp_path / "gwas")]) == 0
    assert (tmp_path / "gwas.sumstats").is_dir() and (tmp_path / "gwas.loco.sumstats").is_dir()
    assert main(["report", str(out) + ".loco"]) == 0


def test_scores_predict_as_well_as_held_out_people_say(cohort):
    setup, found, scores = _fit(cohort)
    assert (np.diff([h[0] for h in found.history]) > -5e-3).all()
    for t in range(2):
        seen = np.isfinite(cohort["Y"][:, t])
        Z = np.column_stack([np.ones(seen.sum()), cohort["covar"][seen]])
        clean = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
        y, s = clean(cohort["Y"][seen, t]), clean(scores[t].sum(0)[seen].astype(float))
        assert np.isclose(1 - np.square(y - s).sum() / (y @ y), found.explained[t], atol=0.01)
        assert found.explained[t] > 0.05 and 0.75 < (y @ s) / (s @ s) < 1.3
