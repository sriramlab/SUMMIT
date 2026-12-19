"""summit.propagate: scales, targets, loadings, sources and predictions, against direct simulation with genotypes (synthetic
people only)."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from summit.entrypoint import main as summit_main
from summit.propagate.loadings import compute_loadings, load_loadings, residual_sd
from summit.propagate.predict import (Source, gxe_source, matrix_source, parse_source, predict, propagate,
                                      quantile_statistics, split_omega)
from summit.propagate.scales import Scale
from summit.propagate.targets import Expression, RankMap, psi_from_u, stratum_index
from summit.quantile.phenotypes import SUFFIXES, group_codes, scale_free_phenotypes


def _ids(n):
    return np.array([f"p{i}" for i in range(n)])


def _genotypes(rng, N, M):
    p = rng.uniform(0.05, 0.5, M)
    X = np.empty((N, M), dtype=np.float32)
    for j0 in range(0, M, 50):
        pj = p[j0:j0 + 50]
        x = (rng.random((N, len(pj))) < pj).astype(np.float32) + (rng.random((N, len(pj))) < pj).astype(np.float32)
        X[:, j0:j0 + 50] = (x - 2 * pj) / np.sqrt(2 * pj * (1 - pj))
    return X


def _empirical(X, Psi, rng, covariates=None, nboot=100):
    """Genetic covariance of the columns of Psi from per-variant regressions (noise-corrected), with a variant bootstrap."""
    N, M = X.shape
    Psi = np.asarray(Psi, dtype=float)
    if covariates is not None:
        C = np.column_stack([np.ones(N), covariates])
        Psi = Psi - C @ np.linalg.lstsq(C, Psi, rcond=None)[0]
    Ps = ((Psi - Psi.mean(0)) / Psi.std(0)).astype(np.float32)
    bh = (X.T @ Ps).astype(float) / N
    R = np.corrcoef(Ps.T).reshape(Ps.shape[1], Ps.shape[1])
    G = bh.T @ bh - M * R / N
    boot = np.array([bh[i].T @ bh[i] - M * R / N for i in (rng.integers(0, M, M) for _ in range(nboot))])
    return G, boot


# ---------------------------------------------------------------- units

def test_scales_round_trip_and_validity():
    x = np.array([0.5, 1.0, 2.0, 7.5])
    for spec in ("raw", "log", "log1p", "boxcox:0.5", "boxcox:0", "boxcox:-1"):
        s = Scale.parse(spec)
        np.testing.assert_allclose(s.frm(s.to(x)), x, rtol=1e-12)
    np.testing.assert_allclose(Scale.parse("boxcox:0").to(x), np.log(x))
    assert Scale.parse("boxcox:0.25").label == "boxcox:0.25"
    assert not Scale.parse("log").valid(np.array([0.0])).any() and Scale.parse("log1p").valid(np.array([-0.5])).all()
    ref = np.array([3.0, 1.0, 2.0, 2.0])
    s = Scale("irnt", ref=ref)
    np.testing.assert_allclose(s.to(np.array([1.0, 2.0, 3.0])), norm.ppf([0.125, 0.5, 0.875]))
    np.testing.assert_allclose(s.frm(s.to(np.array([1.0, 2.0, 3.0]))), [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        Scale.parse("sqrt")


def test_rank_map_positions_and_rank_functions():
    rng = np.random.default_rng(1)
    y = np.round(rng.normal(size=3000), 1)                # many ties
    st = (np.arange(3000) % 2).astype(int)
    rm = RankMap(y, st)
    u = rm.positions(y, stratum_index(st))
    for s in (0, 1):
        m = st == s
        from scipy.stats import rankdata
        np.testing.assert_allclose(u[m], (rankdata(y[m]) - 0.5) / m.sum())          # mid-ranks at ties
    ps = psi_from_u(np.array([0.004, 0.3, 0.996]))
    assert len(ps) == 11 and ps[SUFFIXES.index("lo01")].tolist() == [1, 0, 0] and ps[SUFFIXES.index("hi01")].tolist() == [0, 0, 1]
    with pytest.raises(ValueError):
        RankMap(y[:500], st[:500])


def test_expression_is_restricted():
    e = Expression("weight / (height / 100) ** 2 - log(height)", ["weight", "height"])
    V = np.array([[80.0, 180.0], [60.0, 160.0]])
    np.testing.assert_allclose(e(V), V[:, 0] / (V[:, 1] / 100) ** 2 - np.log(V[:, 1]))
    for bad in ("__import__('os')", "weight.real", "bmi + 1", "max(weight, 1)", "weight if 1 else 2", "[weight]"):
        with pytest.raises(ValueError):
            Expression(bad, ["weight", "height"])


def test_split_omega_and_predict():
    rng = np.random.default_rng(2)
    A0 = rng.normal(size=(4, 4))
    Om = A0 @ A0.T
    A, H = split_omega(Om)
    np.testing.assert_allclose(A + H, Om, atol=1e-12)
    assert np.linalg.matrix_rank(A) == 1 and np.allclose(H[0], 0)
    L = rng.normal(size=(3, 4))
    sd = np.array([1.0, 2.0, 0.5])
    np.testing.assert_allclose(predict(L, Om, sd), L @ Om @ L.T / np.outer(sd, sd))
    reps = np.stack([Om, 2 * Om])
    np.testing.assert_allclose(predict(L, reps, sd)[1], 2 * predict(L, Om, sd))


def test_gxe_source_uses_summit_coefficient_layout(tmp_path):
    from summit.context.oracle import omegas_to_coefficients
    from summit.context.spec import ContextComponentIndex, ContextPairIndex

    rng = np.random.default_rng(3)
    idx = ContextComponentIndex(annotation_names=("a", "b"), pair_index=ContextPairIndex(3))

    def om():
        X = rng.normal(size=(2, 3, 3))
        return X + np.swapaxes(X, 1, 2)
    full = om()
    loo = [om() for _ in range(5)]
    resid = rng.normal(size=4)                                          # residual coefficients after the genetic ones
    coef = np.r_[omegas_to_coefficients(full, idx), resid]
    np.savez(tmp_path / "fit.npz", omega=full, coefficients=coef,
             loo_coefficients=np.array([np.r_[omegas_to_coefficients(o, idx), resid] for o in loo]))
    src = gxe_source(tmp_path / "fit.npz")
    np.testing.assert_allclose(src.omega, full.sum(0))
    np.testing.assert_allclose(src.replicates, np.array([o.sum(0) for o in loo]))
    bad = full.copy()
    bad[0, 0, 1] = bad[0, 1, 0] = 9.0
    np.savez(tmp_path / "bad.npz", omega=bad, coefficients=coef)
    with pytest.raises(ValueError, match="layout"):
        gxe_source(tmp_path / "bad.npz")
    with pytest.raises(ValueError, match="intercept"):
        parse_source(f"gxe:{tmp_path / 'fit.npz'}", ["age", "bmi", "sex"])


def test_matrix_source_selects_names_and_component(tmp_path):
    G = np.arange(9.0).reshape(3, 3)
    G = G + G.T
    np.savez(tmp_path / "m.npz", names=np.array(["a", "b", "c"]), comps=np.array(["bin0", "total"]), G=np.stack([0 * G, G]),
             Gr=np.stack([np.stack([G] * 4) * 0, np.stack([G, G, 2 * G, G])]))
    s = matrix_source(tmp_path / "m.npz", ["c", "a"])
    np.testing.assert_allclose(s.omega, G[np.ix_([2, 0], [2, 0])])
    assert s.replicates.shape == (4, 2, 2)
    with pytest.raises(ValueError):
        matrix_source(tmp_path / "m.npz", ["d"])


def test_residual_sd():
    rng = np.random.default_rng(4)
    c = rng.normal(size=(500, 2))
    y = 2 * c[:, 0] + rng.normal(size=500)
    adj, raw = residual_sd([y], c)
    r = y - np.column_stack([np.ones(500), c]) @ np.linalg.lstsq(np.column_stack([np.ones(500), c]), y, rcond=None)[0]
    np.testing.assert_allclose(adj, r.std())
    np.testing.assert_allclose(raw, y.std())
    with pytest.raises(ValueError):
        residual_sd([y], np.column_stack([c, c[:, 0]]))


# ---------------------------------------------------------------- analytic checks

def test_threshold_of_a_normal_trait_gives_the_liability_conversion():
    """h2 on the observed 0/1 scale = h2 phi(t)^2 / (K (1 - K)), the classical liability-to-observed conversion."""
    n = 200_000
    y = norm.ppf((np.arange(n) + 0.5) / n)
    ph = pd.DataFrame({"FID": _ids(n), "IID": _ids(n), "y": np.random.default_rng(5).permutation(y)})
    h2 = 0.4
    for t in (0.0, 0.84, 1.64, 2.33):
        ld = compute_loadings(ph, traits=["y"], target=f"threshold:{t}", deltas=[0.05])
        G = propagate(ld, Source("h2", "h2", np.array([[h2]])))["G"][0, 0]
        K = norm.sf(t)
        assert G == pytest.approx(h2 * norm.pdf(t) ** 2 / (K * (1 - K)), rel=1e-2)
    ld = compute_loadings(ph, traits=["y"], target="transform:raw")
    assert propagate(ld, Source("h2", "h2", np.array([[h2]])))["G"][0, 0] == pytest.approx(h2, rel=1e-9)


# ---------------------------------------------------------------- simulations with genotypes

def _gxe_cohort(scenario, N=100_000, M=200, seed=0):
    """A reduced G×E simulation: four exposures with main effects, additive + amplification (+ heterogeneity), residual
    SD rising with one exposure, trait measured on a log-normal scale; realized Omega of this draw."""
    rng = np.random.default_rng([7, seed])
    age = rng.normal(0, 1, N)
    bmi = rng.gamma(4.0, 1.0, N)
    statin = (rng.random(N) < 0.15).astype(float)
    sex = (rng.random(N) < 0.5).astype(float)
    E = np.column_stack([age, bmi, statin, sex])
    phi = np.column_stack([np.ones(N), (E - E.mean(0)) / E.std(0)])
    a = 0.30
    v = np.r_[1.0, 0.05, 0.06, -0.20, 0.05]
    S = np.diag([0.004, 0.010, 0.010, 0.030]) * (0.0 if scenario == "ampl" else 3.0)
    S[1, 3] = S[3, 1] = 0.3 * np.sqrt(S[1, 1] * S[3, 3])
    X = _genotypes(rng, N, M)
    B = np.sqrt(a / M) * rng.normal(0, 1, M)[:, None] * v[None, :]
    ZH = rng.normal(0, 1, (M, 4))
    if np.any(S != 0):
        B[:, 1:] += ZH @ np.linalg.cholesky(S).T / np.sqrt(M)
    gen = (phi * (X @ B.astype(np.float32))).sum(1)
    L = phi[:, 1:] @ np.array([0.25, 0.35, -0.9, 0.8]) + gen + np.sqrt(0.6) * np.exp(0.15 * phi[:, 2]) * rng.normal(0, 1, N)
    raw = np.exp(0.5 * L)
    y = np.log(raw)
    s = (y - phi @ np.linalg.lstsq(phi, y, rcond=None)[0]).std()
    CB = (X.T @ (X @ B.astype(np.float32))).astype(float) / N
    ids = _ids(N)
    feat = pd.DataFrame(phi, columns=["intercept", "age", "bmi", "statin", "sex"])
    feat.insert(0, "IID", ids)
    feat.insert(0, "FID", ids)
    return dict(X=X, raw=raw, sex=sex, s=s, Om=0.25 * (CB.T @ CB) / s ** 2, rng=rng,
                pheno=pd.DataFrame({"FID": ids, "IID": ids, "y": raw, "sex": sex}), features=feat)


@pytest.mark.parametrize("scenario", ["full", "ampl"])
def test_gxe_source_predicts_spread_and_tails(scenario):
    c = _gxe_cohort(scenario)
    got = {}
    for dname, grp in (("within", "sex"), ("pooled", None)):
        ld = compute_loadings(c["pheno"], traits=["y"], target="quantile", name="y", features=c["features"], group=grp,
                              scales=["log"], source_sd=[c["s"]])
        pr = propagate(ld, Source("gxe", "sim", c["Om"], None))
        ph, _, _ = scale_free_phenotypes(c["raw"], name="y", groups=group_codes(c["sex"]) if grp else None)
        Ge, Gb = _empirical(c["X"], np.column_stack([ph[k] for k in SUFFIXES]), c["rng"])
        sp, se, sb = quantile_statistics(pr["G"]), quantile_statistics(Ge), quantile_statistics(Gb)
        for k in ("h2_z", "P_hz2_rel", "rg_hz2_z"):
            assert abs(se[k] - sp[k]) < 3 * np.nanstd(sb[k], ddof=1), (dname, k, sp[k], se[k])
        ev = np.linalg.eigvalsh(pr["G"])
        if scenario == "ampl":           # amplification only: one genetic index, so the predicted matrix has rank one
            assert ev[-2] / ev[-1] < 1e-10 and abs(sp["P_hz2_rel"]) < 1e-10
            np.testing.assert_allclose(pr["G_heterogeneity"], 0, atol=1e-12)
        else:
            assert ev[-2] / ev[-1] > 1e-2
            for k in ("H_lo20", "H_hi20", "H_lo05", "H_hi05"):
                assert sp[k] == pytest.approx(se[k], rel=0.2), (dname, k, sp[k], se[k])
        got[dname] = (sp["P_hz2_rel"], se["P_hz2_rel"])
    if scenario == "full":               # ranks pooled over sex add off-level spread; predicted and measured alike
        assert got["pooled"][0] > 2 * got["within"][0] and got["pooled"][1] > 2 * got["within"][1]


def test_ratio_of_two_traits_from_an_rg_source():
    rng = np.random.default_rng(11)
    N, M = 100_000, 200
    X = _genotypes(rng, N, M)
    C = np.array([[0.5, 0.2], [0.2, 0.4]])
    B = rng.normal(size=(M, 2)) @ np.linalg.cholesky(C).T / np.sqrt(M)
    g = (X @ B.astype(np.float32)).astype(float)
    A = 5 + g[:, 0] + rng.normal(0, np.sqrt(0.5), N)                 # analysis scale raw
    lB = 0.3 * (g[:, 1] + rng.normal(0, np.sqrt(0.6), N))              # analysis scale log
    Bm = np.exp(lB)
    ph = pd.DataFrame({"FID": _ids(N), "IID": _ids(N), "A": A, "B": Bm})
    ld = compute_loadings(ph, traits=["A", "B"], target="derived:A / B", name="ratio", scales=["raw", "log"])
    CB = (X.T @ (X @ B.astype(np.float32))).astype(float) / N * np.array([1.0, 0.3])
    Om = CB.T @ CB / np.outer(ld.source_sd, ld.source_sd)          # realized G of the standardized analysis-scale traits
    pred = propagate(ld, Source("rg", "sim", Om, None, ["A", "B"]))["G"][0, 0]
    Ge, Gb = _empirical(X, (A / Bm)[:, None], rng)
    assert abs(Ge[0, 0] - pred) < 3 * Gb[:, 0, 0].std(ddof=1) and pred == pytest.approx(Ge[0, 0], rel=0.1)
    assert ld.features == ["A", "B"] and ld.feature_trait.tolist() == [0, 1]


def test_targets_are_standardized_after_the_gwas_covariates():
    """Ranks pooled over two groups that differ in mean: the GWAS adjusts for the group, so the prediction must divide by
    the SD of each rank function after the covariates; the raw SD gives the wrong scale."""
    rng = np.random.default_rng(13)
    N, M = 100_000, 200
    X = _genotypes(rng, N, M)
    sex = (rng.random(N) < 0.5).astype(float)
    b = rng.normal(size=M) * np.sqrt(0.4 / M)
    g = (X @ b.astype(np.float32)).astype(float)
    y = g + 1.5 * sex + rng.normal(0, np.sqrt(0.6), N)
    ids = _ids(N)
    ph = pd.DataFrame({"FID": ids, "IID": ids, "y": y, "sex": sex})
    cov = pd.DataFrame({"FID": ids, "IID": ids, "sex": sex})
    ld = compute_loadings(ph, traits=["y"], target="quantile", name="y", covar=cov)
    cb = (X.T @ (X @ b.astype(np.float32))).astype(float) / N
    h2 = float(cb @ cb) / ld.source_sd[0] ** 2                       # realized h2 of y after the covariate
    pr = propagate(ld, Source("h2", "sim", np.array([[h2]])))
    ph_, _, _ = scale_free_phenotypes(y, name="y")
    Ge, Gb = _empirical(X, np.column_stack([ph_[k] for k in SUFFIXES]), rng, covariates=sex)
    assert pr["G"][0, 0] == pytest.approx(Ge[0, 0], rel=0.05)
    wrong = pr["G"][0, 0] * (ld.sd[0] / ld.sd_raw[0]) ** 2
    assert abs(wrong / Ge[0, 0] - 1) > 0.25 and ld.sd[0] < 0.9 * ld.sd_raw[0]


# ---------------------------------------------------------------- command line

def test_command_line_matches_the_api(tmp_path):
    rng = np.random.default_rng(17)
    n = 6000
    ids = _ids(n)
    age = rng.integers(40, 44, n) + rng.random(n)
    sex = rng.integers(0, 2, n)
    e1 = rng.normal(size=n)
    y = np.exp(0.3 * rng.normal(size=n) + 0.1 * e1)
    pd.DataFrame({"FID": ids, "IID": ids, "y": y, "age": age, "sex": sex}).to_csv(tmp_path / "ph.tsv", sep="\t", index=False)
    pd.DataFrame({"FID": ids, "IID": ids, "c1": rng.normal(size=n)}).to_csv(tmp_path / "cov.tsv", sep="\t", index=False)
    order = rng.permutation(n)[: n - 300]                               # the feature table: other people order, some missing
    feat = pd.DataFrame({"FID": ids[order], "IID": ids[order], "intercept": 1.0, "e1": e1[order]})
    feat.to_csv(tmp_path / "feat.tsv", sep="\t", index=False)
    feat = pd.read_csv(tmp_path / "feat.tsv", sep="\t", dtype={"FID": str, "IID": str})     # as the command line reads it
    out = str(tmp_path / "o" / "y")
    assert summit_main(["propagate", "loadings", "--pheno", str(tmp_path / "ph.tsv"), "--trait", "y", "--target", "quantile",
                        "--group", "sex", "--covar", str(tmp_path / "cov.tsv"), "--features", str(tmp_path / "feat.tsv"),
                        "--scale", "log", "--source-sd", "0.3", "--deltas", "0.05,0.1", "--out", out]) == 0
    ld = load_loadings(out + ".loadings.npz")
    api = compute_loadings(pd.read_csv(tmp_path / "ph.tsv", sep="\t", dtype={"FID": str, "IID": str}), traits=["y"],
                           target="quantile", name="y", group="sex", features=feat,
                           covar=pd.read_csv(tmp_path / "cov.tsv", sep="\t", dtype={"FID": str, "IID": str}),
                           scales=["log"], source_sd=[0.3], deltas=[0.05, 0.1])
    np.testing.assert_array_equal(ld.L, api.L)
    np.testing.assert_array_equal(ld.Lg, api.Lg)
    np.testing.assert_array_equal(ld.sd, api.sd)
    assert ld.counts["n_eval"] == n - 300 and ld.features == ["intercept", "e1"] and ld.targets[0] == "y_z"
    # the mean loadings do not depend on the order of the feature table
    api2 = compute_loadings(pd.read_csv(tmp_path / "ph.tsv", sep="\t", dtype={"FID": str, "IID": str}), traits=["y"],
                            target="quantile", name="y", group="sex", features=feat.iloc[::-1],
                            covar=pd.read_csv(tmp_path / "cov.tsv", sep="\t", dtype={"FID": str, "IID": str}),
                            scales=["log"], source_sd=[0.3], deltas=[0.05, 0.1])
    np.testing.assert_allclose(api2.L, api.L, rtol=1e-12, atol=1e-15)
    # predict with an rg-style matrix as the measured one
    G = predict(ld.L[1], np.array([[0.3, 0.02], [0.02, 0.01]]), ld.sd)
    np.savez(tmp_path / "fit_like.npz", names=np.array(ld.targets), G=G, Gr=np.stack([G * (1 + 0.01 * k) for k in range(10)]))
    from summit.context.oracle import omegas_to_coefficients
    from summit.context.spec import ContextComponentIndex, ContextPairIndex
    idx = ContextComponentIndex(annotation_names=("c0",), pair_index=ContextPairIndex(2))
    Om = np.array([[[0.3, 0.02], [0.02, 0.01]]])
    np.savez(tmp_path / "fit.npz", omega=Om, coefficients=omegas_to_coefficients(Om, idx),
             loo_coefficients=np.array([omegas_to_coefficients(Om * (1 + 0.01 * k), idx) for k in range(10)]))
    assert summit_main(["propagate", "predict", "--loadings", out + ".loadings.npz", "--source", f"gxe:{tmp_path / 'fit.npz'}",
                        "--measured", str(tmp_path / "fit_like.npz"), "--out", str(tmp_path / "p" / "y")]) == 0
    st = pd.read_csv(tmp_path / "p" / "y.statistics.tsv", sep="\t").set_index("statistic")
    assert st.loc["h2_z", "predicted"] == pytest.approx(G[0, 0]) and abs(st.loc["h2_z", "difference"]) < 1e-12
    ent = pd.read_csv(tmp_path / "p" / "y.entries.tsv", sep="\t")
    assert len(ent) == 66 + 55 and {"se_source", "se_groups", "measured", "z", "predicted_amplification_only"} <= set(ent.columns)
    Z = np.load(tmp_path / "p" / "y.propagate.npz")
    assert {"G", "G_se_source", "G_se_groups", "G_amplification", "G_heterogeneity", "G_measured"} <= set(Z.files)
    with pytest.raises(ValueError):
        summit_main(["propagate", "predict", "--loadings", out + ".loadings.npz", "--source", "h2:0.3", "--out",
                     str(tmp_path / "p" / "bad")])
    # the log says whether the source SEs include the fit's between-block term
    coef = omegas_to_coefficients(Om, idx)
    loo = np.array([omegas_to_coefficients(Om * (1 + 0.01 * k), idx) for k in range(10)])
    for name, cross, said in (("none", None, "has no crossblock_covariance"),
                              ("zero", np.zeros((coef.size, coef.size)), "between-block term is zero"),
                              ("some", 1e-4 * np.eye(coef.size), "with the fit's between-block term")):
        extra = {} if cross is None else {"crossblock_covariance": cross}
        np.savez(tmp_path / f"fit_{name}.npz", omega=Om, coefficients=coef, loo_coefficients=loo, **extra)
        target = tmp_path / "p" / f"cb_{name}"
        assert summit_main(["propagate", "predict", "--loadings", out + ".loadings.npz", "--source",
                            f"gxe:{tmp_path / f'fit_{name}.npz'}", "--out", str(target)]) == 0
        assert said in (tmp_path / "p" / f"cb_{name}.log").read_text()


def test_gxe_source_adds_the_between_block_term(tmp_path):
    """With crossblock_covariance in the fit file, the source part of each SE adds the delta-method variance of the
    between-block covariance to the jackknife: exactly for covariances (linear in the coefficients), and to numerical
    precision for genetic correlations. A zero between-block covariance changes nothing."""
    from types import SimpleNamespace
    from summit.context.oracle import omegas_to_coefficients
    from summit.context.spec import ContextComponentIndex, ContextPairIndex
    from summit.quantile.matrix import jack_se

    rng = np.random.default_rng(11)
    Q, P, B = 3, 4, 12
    idx = ContextComponentIndex(annotation_names=("all",), pair_index=ContextPairIndex(Q))
    A = rng.normal(size=(Q, Q))
    full = (A @ A.T + Q * np.eye(Q))[None]
    ng = len(idx)
    resid = rng.normal(size=2)
    coef = np.r_[omegas_to_coefficients(full, idx), resid]
    loo = np.array([coef + 0.05 * rng.normal(size=coef.size) for _ in range(B)])
    W = rng.normal(size=(coef.size, coef.size))
    cross = 0.01 * W @ W.T
    L = rng.normal(size=(P, Q))
    Lg = np.stack([L + 0.01 * rng.normal(size=(P, Q)) for _ in range(B)])
    ld = SimpleNamespace(at=lambda delta: (L, Lg), sd=np.ones(P), targets=[f"t{i}" for i in range(P)],
                         target_kind="other")
    np.savez(tmp_path / "jk.npz", omega=full, coefficients=coef, loo_coefficients=loo)
    np.savez(tmp_path / "cb.npz", omega=full, coefficients=coef, loo_coefficients=loo, crossblock_covariance=cross)
    np.savez(tmp_path / "zero.npz", omega=full, coefficients=coef, loo_coefficients=loo,
             crossblock_covariance=np.zeros_like(cross))
    plain, aug, zero = (propagate(ld, gxe_source(tmp_path / f)) for f in ("jk.npz", "cb.npz", "zero.npz"))
    for a, z in zip(plain["entries"], zero["entries"]):
        assert a["se_source"] == z["se_source"]
    # covariances: jackknife variance plus g' C g, with g the exact derivative of L Omega L' in each coefficient
    from summit.context.oracle import coefficients_to_omegas
    D = np.stack([coefficients_to_omegas(e, idx).sum(0) for e in np.eye(ng)])
    dG = np.einsum("aq,kqr,br->kab", L, D, L)
    Gs = np.einsum("aq,bqr,cr->bac", L, np.stack([coefficients_to_omegas(c[:ng], idx).sum(0) for c in loo]), L)
    expect = np.sqrt(jack_se(Gs) ** 2 + np.einsum("kab,kl,lab->ab", dG, cross[:ng, :ng], dG))
    np.testing.assert_allclose(aug["G_se_source"], expect, rtol=1e-10)
    # genetic correlations: compare with a separate central difference in the coefficients
    G = L @ full[0] @ L.T

    def rg(M):
        d = np.sqrt(np.diag(M))
        return M / np.outer(d, d)
    rows = {(r["a"], r["b"]): r for r in aug["entries"] if r["quantity"] == "rg"}
    base = {(r["a"], r["b"]): r for r in plain["entries"] if r["quantity"] == "rg"}
    h = 1e-6
    grad = np.stack([(rg(G + h * dG[k]) - rg(G - h * dG[k])) / (2 * h) for k in range(ng)])
    var = np.einsum("kab,kl,lab->ab", grad, cross[:ng, :ng], grad)
    for (a, b), r in rows.items():
        i, j = int(a[1:]), int(b[1:])
        assert r["se_source"] == pytest.approx(np.hypot(base[(a, b)]["se_source"], np.sqrt(var[i, j])), rel=1e-5)
        assert r["se_source"] > base[(a, b)]["se_source"]
