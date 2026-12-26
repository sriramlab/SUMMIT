"""The whole-genome predictor and the tests after it with related people. Synthetic data only."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from summit.core.loco import LocoStore
from summit.core.relatives import Relatives
from summit.core.tables import TableError
from summit.gwas import related as related_mod
from summit.gwas.bundle import Bundle
from summit.gwas.run import run_sumstats
from summit.gwas.setup import prepare
from summit.loco import family as family_mod, fit as loco_fit
from summit.loco.products import Residuals
from summit.loco.run import run_loco

import gwas_helpers as H


def _standardized(X):
    Z = np.nan_to_num(X - np.nanmean(X, 0))
    return Z / np.sqrt(np.square(Z).mean(0))


def _relatives(S):
    a, b = np.nonzero(np.triu(S))
    return Relatives(len(S), a, b, S[a, b])


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    d = H.families(tmp_path_factory.mktemp("loco_relatives"), sibships=120, alone=100, m=500, seed=4, causal=200, sibs=2)
    d["relatives"] = _relatives(d["S"])
    return d


def _setup(d, traits):
    return prepare(str(d["prefix"]), str(d["tmp"] / "pheno.tsv"), traits, str(d["tmp"] / "covar.tsv"))


def _fit(setup, relatives, **options):
    held = []
    found = loco_fit.fit(setup, loco_fit.Options(**{"block": 50, "passes": 60, "tolerance": -1.0, "sweeps": 50, "settled": 1e-12,
                                                   "probe_people": 10 ** 9, **options}),
                         lambda names: held.append(np.zeros((setup.P, len(names), setup.n), np.float32)) or held[-1], None, None, relatives)
    return found, held[0]


@pytest.mark.parametrize("sibs, sibships, passes", [(2, 120, 60), (6, 60, 60), (6, 60, 12)])
def test_scores_are_those_of_fits_without_the_family(tmp_path, monkeypatch, sibs, sibships, passes):
    """One normal component: the fit without a family F has the residuals [(I - H)_FF]^-1 (I - H) y in it, for the hat matrix H. With
    12 passes the fit stops as it does by default, before it has converged."""
    monkeypatch.setattr(loco_fit, "priors", lambda variants: (np.ones(1), np.ones((1, 1))))
    d = H.families(tmp_path, sibships=sibships, alone=60, m=900, seed=4, causal=300, sibs=sibs)
    setup = _setup(d, ["q1", "q2"])
    order = np.argsort(setup.rows)                                        # scores are in the order of the .fam
    np.testing.assert_array_equal(setup.rows[order], np.arange(setup.n_fam))
    found, scores = _fit(setup, _relatives(d["S"]), passes=passes, tolerance=-1.0 if passes > 12 else loco_fit.Options().tolerance)
    assert found.heritability[0] > 0.1
    plain = _fit(setup, None)[1]
    G, p = _standardized(d["X"]), np.nanmean(d["X"], 0) / 2
    chrom, w = np.sort(np.resize((1, 2, 3), G.shape[1])), (2 * p * (1 - p)) ** 0.7
    for t in np.flatnonzero(found.heritability > 0.1):
        seen = setup.obs[order, t]
        y, family = setup.Ytilde[order][seen, t], d["family"][seen]
        Z, g = setup.Z[order][seen], G[seen]
        P = np.eye(len(y)) - Z @ np.linalg.solve(Z.T @ Z, Z.T)
        shrink = np.diag((1 - found.heritability[t]) * len(w) / found.heritability[t] * w.mean() / w)
        A = np.linalg.solve(g.T @ P @ g + shrink, g.T @ P)
        left = P @ (np.eye(len(y)) - g @ A)                               # I - H, with the covariates
        hats = [P @ g[:, chrom == c] @ A[chrom == c] for c in (1, 2, 3)]
        exact = np.array([hat @ y for hat in hats])
        for f in np.unique(family):
            F = np.flatnonzero(family == f)
            u = np.linalg.solve(left[np.ix_(F, F)], left[F] @ y)
            exact[:, F] -= [hat[np.ix_(F, F)] @ u for hat in hats]
        related = np.bincount(family)[family] > 1
        for c in range(3):
            mine, whole = ((v[t, c, seen] - Z @ np.linalg.solve(Z.T @ Z, Z.T @ v[t, c, seen]))[related] for v in (scores, plain))
            goal = (P @ exact[c])[related]
            assert np.corrcoef(goal, mine)[0, 1] > 0.98
            assert np.polyfit(mine, goal, 1)[0] == pytest.approx(1.0, abs=0.05)
            assert np.std(mine - goal) < 0.12 * np.std(whole - goal)


def test_the_spectrum_of_the_relatedness(monkeypatch):
    """Traits seen in different people: the function that places r and g needs mean 1 / (1 + r k) and mean k / (1 + r k) over the
    eigenvalues k of S among the people who have the trait."""
    rng, S = np.random.default_rng(2), np.zeros((900, 900))
    for start, size, value in [(4 * i, 2, 0.5) for i in range(100)] + [(400 + 10 * i, 6, 0.5) for i in range(30)] + [(700 + 4 * i, 3, 0.25) for i in range(50)]:
        S[start: start + size, start: start + size] = value * (1 - np.eye(size))
    observed = rng.random((900, 3)) < np.array([1.0, 0.8, 0.3])
    monkeypatch.setattr(family_mod, "SIGNS", 3000)                        # of which traits of fewer people would take more draws
    held = SimpleNamespace(probes=lambda people: np.zeros((len(people), 3)))
    found = family_mod.Families(_relatives(S), observed, np.zeros((900, 3)), np.ones((900, 1)), 1, held)
    for t in range(3):
        o = observed[:, t]
        k = np.linalg.eigvalsh(S[np.ix_(o, o)])
        assert found.square[t] == pytest.approx(np.square(k).sum())
        for r in (0.3, 0.9):
            alone = o.sum() - found.weights[:, t].sum()
            assert (found.weights[:, t] / (1 + r * found.values[:, t])).sum() + alone == pytest.approx((1 / (1 + r * k)).sum(), rel=0.005)
            assert (found.weights[:, t] * found.values[:, t] / (1 + r * found.values[:, t])).sum() == pytest.approx(
                (k / (1 + r * k)).sum(), rel=0.03)


def test_a_fit_without_pairs_does_not_change_and_devices_agree(cohort, monkeypatch):
    setup = _setup(cohort, ["q1", "q2"])
    options = dict(passes=5, probe_people=1000)
    nobody = Relatives(setup.n_fam, *np.zeros((2, 0), np.int64), np.zeros(0))
    np.testing.assert_array_equal(_fit(setup, None, **options)[1], _fit(setup, nobody, **options)[1])
    one, scores = _fit(setup, cohort["relatives"], **options)
    monkeypatch.setattr(loco_fit, "open_residuals",
                        lambda products, start, probes, design, gram_people: Residuals(products, start, probes, design, 1))
    other, same = _fit(setup, cohort["relatives"], **options)
    np.testing.assert_allclose(same, scores, atol=2e-3)


def test_heritability_leaves_the_listed_pairs_out(tmp_path):
    """Traits that sibs share for reasons other than genes: the regression over all pairs takes that for heritability."""
    rng = np.random.default_rng(3)
    n, m, T = 1200, 800, 12
    found = {}
    d = H.families(tmp_path, sibships=300, alone=0, m=m, seed=6, causal=10, sibs=2, missing_rate=0.0)
    S, family = d["S"], d["family"]
    Y = rng.normal(0, np.sqrt(0.5), (family.max() + 1, T))[family] + rng.normal(0, np.sqrt(0.5), (n, T))
    with open(tmp_path / "y.tsv", "w") as handle:
        handle.write("FID IID " + " ".join(f"t{k}" for k in range(T)) + "\n")
        handle.writelines(f"fp{i} p{i} " + " ".join(map(repr, map(float, row))) + "\n" for i, row in enumerate(Y))
    setup = prepare(str(d["prefix"]), str(tmp_path / "y.tsv"), None, None)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(loco_fit, "LIMITS", (-10.0, 10.0, 10.0))
        patch.setattr(loco_fit, "priors", lambda variants, own=loco_fit.priors: (own(variants)[0], own(variants)[1][1:]))
        for name, relatives in (("all", None), ("listed out", _relatives(S))):
            found[name] = _fit(setup, relatives, passes=1, sweeps=1)[0].heritability
    se = np.std(found["listed out"], ddof=1) / np.sqrt(T)
    assert abs(found["listed out"].mean()) < 3 * se and found["all"].mean() > 0.2, (found, se)


def test_family_weights_against_dense_algebra(cohort):
    setup = _setup(cohort, ["q1", "q2"])
    relatives = cohort["relatives"].among(setup.rows)
    weights = related_mod.FamilyWeights(setup, relatives)
    a, found = weights(setup.Ytilde)
    plain = weights._weighted(setup.Ytilde, np.zeros((1, 2)))[1]
    assert (found["power"] > plain["power"]).all()
    for t in range(2):
        seen = setup.obs[:, t]
        S, y, Z = cohort["S"][np.ix_(setup.rows[seen], setup.rows[seen])], setup.Ytilde[seen, t], setup.Z[seen]
        n, P = len(y), np.eye(seen.sum()) - Z @ np.linalg.solve(Z.T @ Z, Z.T)
        tau = (y @ S @ y) / (np.sum(S * S) * (y @ y) / n)
        share = float(found["tau"][0, t] / tau)
        assert min(abs(share - q) for q in (1.0, 0.5, 0.25, 0.125)) < 1e-9
        tau *= share
        W = np.linalg.inv(np.eye(n) + tau * S)
        np.testing.assert_allclose(a[seen, t], P @ W @ y, atol=1e-7)
        assert not a[~seen, t].any()
        kinship = np.eye(n) + S
        slope = np.trace(W @ kinship) / n
        np.testing.assert_allclose(found["slope"][t], slope, atol=0.005)
        np.testing.assert_allclose(slope, np.trace(P @ W @ P @ kinship) / np.trace(P @ kinship), atol=0.005)
        x = a[seen, t]
        np.testing.assert_allclose(found["inflation"][t], (x @ kinship @ x) / (x @ x) * (n - Z.shape[1]) / np.trace(P @ kinship))
        np.testing.assert_allclose(found["power"][t], slope ** 2 / (x @ kinship @ x) * np.trace(P @ kinship) / (n - Z.shape[1]), rtol=0.02)
        D = (W / slope - np.eye(n)) @ kinship
        np.testing.assert_allclose(found["deviation"][t], np.sqrt(np.sum(D * D)) / n, rtol=0.1)


@pytest.fixture(scope="module")
def many(tmp_path_factory):
    """800 sib pairs and 30 traits, half of whose variance the sibs share: half of 600 variants have effects."""
    tmp = tmp_path_factory.mktemp("loco_many")
    rng = np.random.default_rng(12)
    pairs, m, T = 800, 600, 30
    freq = rng.uniform(0.1, 0.5, m)
    parents = rng.random((pairs, 4, m)) < freq
    pick = lambda a, b: np.where(rng.random((pairs, m)) < 0.5, parents[:, a], parents[:, b])
    X = np.concatenate([pick(0, 1) * 1.0 + pick(2, 3) for _ in range(2)])
    causal = rng.permutation(m)[: m // 2]
    beta = np.zeros((m, T))
    beta[causal] = rng.normal(0, np.sqrt(0.4 / causal.size), (causal.size, T))
    shared = rng.normal(0, np.sqrt(0.3), (pairs, T))
    Y = _standardized(X) @ beta + np.concatenate([shared, shared]) + rng.normal(0, np.sqrt(0.3), (2 * pairs, T))
    H.write_bed(tmp / "geno", X, chrom=np.sort(np.resize(np.arange(1, 9), m)))
    with open(tmp / "pheno.tsv", "w") as handle:
        handle.write("FID IID " + " ".join(f"t{k}" for k in range(T)) + "\n")
        handle.writelines(f"fp{i} p{i} " + " ".join(map(repr, map(float, row))) + "\n" for i, row in enumerate(Y))
    with open(tmp / "pairs.txt", "w") as handle:
        handle.write("FID1 IID1 FID2 IID2 KINSHIP\n")
        handle.writelines(f"fp{i} p{i} fp{i + pairs} p{i + pairs} 0.25\n" for i in range(pairs))
    base = dict(geno=str(tmp / "geno"), pheno=str(tmp / "pheno.tsv"), quiet=True)
    run_loco(**base, out=str(tmp / "alone"))
    run_loco(**base, out=str(tmp / "family"), pairs=str(tmp / "pairs.txt"))
    return dict(tmp=tmp, base=base, X=X, Y=Y, beta=beta, null=np.setdiff1d(np.arange(m), causal), causal=causal, sd=_standardized(X))


def _chisq(b):
    return np.square(b.array("beta") / b.array("se"))


def test_statistics_after_a_predictor_are_calibrated_for_variants_in_it(many):
    tmp = many["tmp"]
    store = LocoStore(tmp / "family")
    assert store.relatives.pairs == 800 and LocoStore(tmp / "alone").relatives is None
    run_sumstats(**many["base"], out=str(tmp / "gwas"), predictors=str(tmp / "family"))     # the pairs come with the predictors
    plain, loco = Bundle(tmp / "gwas.sumstats"), Bundle(tmp / "gwas.loco.sumstats")
    z2, null = _chisq(loco), many["null"]
    mean = z2[:, null].mean(axis=1)
    se = mean.std(ddof=1) / np.sqrt(mean.size)
    least = _chisq(plain)[:, null].mean()                                 # the same variants and people: the sampling of the genotypes
    assert abs(mean.mean() - 1.0) < 3 * se + 0.02 and abs(mean.mean() - least) < 0.03, (mean.mean(), se, least)
    signal = [_chisq(b)[:, many["causal"]].mean() - 1.0 for b in (plain, loco)]
    assert signal[1] > 1.4 * signal[0], signal
    given = many["beta"].T / np.where(many["X"].std(0) > 0, many["X"].std(0), 1.0)
    for b in (plain, loco):                                               # the effects keep the trait's scale
        x, y = given[:, many["causal"]].ravel(), np.asarray(b.array("beta"))[:, many["causal"]].ravel()
        assert abs((x @ y) / (x @ x) - 1.0) < 0.05
    record = loco.manifest["predictor"]["traits"]["t0"]["related"]
    assert set(record) == {*map(str, range(1, 9)), "all"}
    r = 0.5 * record["3"]["correlation"][0]                               # between sibs
    np.testing.assert_allclose(record["3"]["effect_scale"], (1.0 - 0.5 * r) / (1.0 - r * r), atol=0.005)
    noise, left, deviation = loco.scale("t0", np.array(["3", "17"]))
    assert noise[0] == record["3"]["inflation"] and left[1] == record["all"]["variance_left"] and 0 < deviation[0] < 0.05


def test_predictors_and_pairs_go_together(many, tmp_path):
    tmp, base = many["tmp"], many["base"]
    with pytest.raises(TableError, match="made without --pairs"):
        run_sumstats(**base, out=str(tmp_path / "x"), predictors=str(tmp / "alone"), pairs=str(tmp / "pairs.txt"))
    with open(tmp / "pairs.txt") as source, open(tmp_path / "fewer.txt", "w") as out:
        out.writelines(line for k, line in enumerate(source) if k < 700)
    with pytest.raises(TableError, match="lists other related people"):
        run_sumstats(**base, out=str(tmp_path / "x"), predictors=str(tmp / "family"), pairs=str(tmp_path / "fewer.txt"))
    with open(tmp / "pairs.txt") as source, open(tmp_path / "values.txt", "w") as out:
        out.writelines(line.replace("0.25", "0.2") for line in source)
    with pytest.raises(TableError, match="other values for them"):
        run_sumstats(**base, out=str(tmp_path / "x"), predictors=str(tmp / "family"), pairs=str(tmp_path / "values.txt"))
    run_sumstats(**base, traits=["t0"], out=str(tmp_path / "a"), predictors=str(tmp / "family"), pairs=str(tmp / "pairs.txt"))
    run_sumstats(**base, traits=["t0"], out=str(tmp_path / "b"), predictors=str(tmp / "family"))
    for suffix in ("", ".loco"):
        a, b = (Bundle(tmp_path / f"{name}{suffix}.sumstats") for name in "ab")
        np.testing.assert_array_equal(a.array("se"), b.array("se"))
        assert a.relatives == b.relatives and a.relatives["pairs"] == 800


def test_parts_and_a_device_pass_give_the_same(cohort, tmp_path, monkeypatch, capsys):
    """q1, q2 with missing people and the 0/1 trait b, over two parts, and with the pass that a GPU runs."""
    from summit.entrypoint import main
    from summit.gwas import run as gwas_run
    from summit.gwas.engine import Options

    t = cohort["tmp"]
    base = dict(geno=str(cohort["prefix"]), pheno=str(t / "pheno.tsv"), covar=str(t / "covar.tsv"), quiet=True)
    run_loco(**base, out=str(tmp_path / "pred"), pairs=str(t / "pairs.txt"))
    run = lambda name, **kw: run_sumstats(**base, binary=["b"], predictors=str(tmp_path / "pred"), out=str(tmp_path / name),
                                          options=Options(block=50, precision="double", device=kw.pop("device", "cpu")), **kw)
    run("whole")
    for k in (1, 2):
        run("split", part=(k, 2))
    assert main(["sumstats", "--merge", "--out", str(tmp_path / "split"), "--quiet"]) in (0, None)
    monkeypatch.setattr(gwas_run, "choose_devices", lambda name, unsupported, log: ("cpu",) if name != "cpu" else ())
    run("device", device="cuda")
    for suffix in ("", ".loco"):
        whole, split, device = (Bundle(tmp_path / f"{name}{suffix}.sumstats") for name in ("whole", "split", "device"))
        for file in sorted(whole.path.glob("*.npy")):
            name = file.stem
            np.testing.assert_allclose(split.array(name), whole.array(name), rtol=1e-6, atol=1e-7, equal_nan=True, err_msg=name)
            np.testing.assert_allclose(device.array(name), whole.array(name), rtol=2e-5, atol=1e-6, equal_nan=True, err_msg=name)
        assert split.predictor == whole.predictor
    after = Bundle(tmp_path / "whole.loco.sumstats")
    z, p = np.asarray(after.array("logistic_z"))[0], np.asarray(after.array("logistic_p"))[0]
    assert np.isfinite(z).all() and (p > 0).all()
    capsys.readouterr()
    for path in ("whole.sumstats", "whole.loco.sumstats", "pred.loco"):
        assert main(["report", str(tmp_path / path)]) in (0, None)
        assert "pair(s) among" in capsys.readouterr().out
