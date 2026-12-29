"""Factor models of a genetic covariance matrix and the association statistics of factors. Synthetic data only."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

from summit.core.model import Group, Model, block_definition, genetic_matrix, read_model, unique_identifiers, write_model
from summit.entrypoint import main
from summit.factor import fit as factor_fit, model as factor_model, statistics
from summit.factor.gwas import leads, read_factors
from summit.gwas.bundle import Bundle, frame_for_fit, stored_overlap, stored_related
from summit.gwas.run import run_sumstats
from summit.loco.run import run_loco

import gwas_helpers as H

TRAITS = [f"t{k}" for k in range(8)]
LOADINGS = np.zeros((8, 2))
LOADINGS[:5, 0], LOADINGS[4:, 1] = [0.45, 0.5, 0.35, 0.4, 0.2], [0.3, 0.42, 0.5, 0.38]
RG = np.array([[1.0, 0.4], [0.4, 1.0]])
SPECIFIC = np.array([0.1, 0.15, 0.08, 0.2, 0.1, 0.12, 0.09, 0.14])


def _matrix(tmp, *, noise=0.004, blocks=60, seed=1, same=None, names=TRAITS, overlap=0.2):
    """A model file with the covariance matrix of the traits: the truth, with noise of independent blocks."""
    G = LOADINGS @ RG @ LOADINGS.T + np.diag(SPECIFIC)
    if same:
        G[same] += 0.06
        G[same[::-1]] += 0.06
    rng, K = np.random.default_rng(seed), len(G)
    e = rng.normal(0, noise * np.sqrt(blocks), (blocks, K, K))
    own = G + (e + e.transpose(0, 2, 1)) / np.sqrt(2)
    full = own.mean(0)
    replicates = (full * blocks - own) / (blocks - 1)
    write_matrix(tmp / "g.model.npz", names, full, replicates, np.full((K, K), overlap) + np.eye(K) * (1 - overlap))
    return full


def write_matrix(path, names, G, replicates, overlap):
    parameters, estimate, columns, groups = genetic_matrix(names, ["total"], G[None], replicates[None])
    B = len(replicates)
    definition, weights = block_definition(B, sizes=[10] * B, rule="contiguous, equal SNP counts", n_snps=10 * B, snp_axis="test")
    write_model(path, Model(parameters=parameters, estimate=estimate, replicates=columns, block_weights=weights, blocks=definition, groups=groups,
                            command="fit", traits=list(names), extra={"overlap_covariance": overlap}), overwrite=True)


def _run(*argv, status=0):
    assert main([str(a) for a in argv]) == status


NAMED = ["--factor", "A=t0,t1,t2,t3,t4", "--factor", "B=t4,t5,t6,t7"]


# ------------------------------------------------------------------------------------------------------- the model
@pytest.mark.parametrize("together", [(), ((0, 1),)])
def test_a_matrix_without_noise_gives_its_parameters(together):
    design = factor_model.Design(LOADINGS != 0, True, together)
    S = np.diag(SPECIFIC)
    for i, j in together:
        S[i, j] = S[j, i] = 0.05
    truth = design.join(LOADINGS, RG, S)
    G = design.implied(truth)
    found = factor_model.fit(G, np.full(G.shape, 1e-4), design)
    np.testing.assert_allclose(found.t, truth, atol=1e-8)
    assert factor_model.identified(found) and design.df == 36 - (9 + 1 + 8 + len(together))
    # From a start nearby, the short way gives the same as the general solver.
    other = G + 0.003 * np.outer(np.arange(8), np.arange(8)) / 49
    a = factor_model.fit(other, np.full(G.shape, 1e-4), design, found.t)
    b = factor_model.fit(other, np.full(G.shape, 1e-4), design)
    np.testing.assert_allclose(a.t, b.t, atol=1e-6)


def test_derivatives():
    design = factor_model.Design(LOADINGS != 0, True, ((2, 3),))
    t = design.join(LOADINGS, RG, np.diag(SPECIFIC) + 0.0) + 0.01
    entries = np.triu_indices(8)
    each = [(design.implied(t + h) - design.implied(t - h))[entries] / 2e-6 for h in 1e-6 * np.eye(design.parameters)]
    np.testing.assert_allclose(design.derivatives(t, entries), np.array(each).T, atol=1e-8)


def test_named_factors_from_a_model_file(tmp_path):
    G = _matrix(tmp_path)
    _run("factor", "fit", "--model", tmp_path / "g.model.npz", *NAMED, "--out", tmp_path / "f", "--quiet")
    table = pd.read_csv(tmp_path / "f.factor.tsv", sep="\t").set_index("TRAIT")
    truth = LOADINGS / np.sqrt(np.diag(LOADINGS @ RG @ LOADINGS.T) + SPECIFIC)[:, None]
    for f, name in enumerate("AB"):
        on = truth[:, f] > 0
        assert table[name].notna().tolist() == on.tolist()
        z = (table[name] - truth[:, f])[on] / table[f"{name}_SE"][on]
        assert (z.abs() < 4).all() and (table[f"{name}_SE"][on] < 0.1).all()
    rg = pd.read_csv(tmp_path / "f.factor_rg.tsv", sep="\t").iloc[0]
    assert abs(rg.RG - 0.4) < 4 * rg.SE
    fit = pd.read_csv(tmp_path / "f.factor_fit.tsv", sep="\t").iloc[0]
    assert fit.DF == 18 and fit.P > 1e-3 and 0 < fit.EFFECTIVE_DF <= 18
    left = pd.read_csv(tmp_path / "f.factor_residuals.tsv", sep="\t")
    np.testing.assert_allclose(left.RG_MODEL + left.RESIDUAL, left.RG, atol=2e-6)
    m = read_model(tmp_path / "f.model.npz")
    assert m.keywords == ["factor"] and m.status == "experimental"
    np.testing.assert_allclose(m.standard_errors()[m.index("correlation_A_B")], rg.SE, rtol=1e-4)
    found = read_factors(str(tmp_path / "f"))
    np.testing.assert_allclose(found.loadings @ np.array([[1, rg.RG], [rg.RG, 1]]) @ found.loadings.T + found.specific, G, atol=0.02)
    _run("report", tmp_path / "f.model.npz")
    _run("report", tmp_path / "f.model.npz", "--function", "d=loading['t0', 'A'] - loading['t1', 'A']")


def test_number_of_factors_and_rotation(tmp_path):
    _matrix(tmp_path)
    _run("factor", "fit", "--model", tmp_path / "g.model.npz", "--factors", "1-3", "--out", tmp_path / "n", "--quiet")
    table = pd.read_csv(tmp_path / "n.factor_fit.tsv", sep="\t")
    assert table.FACTORS.tolist()[:2] == [1, 2] and table.GAIN[1] > 5 * table.GAIN_SE[1]
    assert len(table) == 2 or not table.GAIN[2] > 2 * table.GAIN_SE[2]
    assert not os.path.exists(tmp_path / "n.model.npz")
    _run("factor", "fit", "--model", tmp_path / "g.model.npz", "--factors", "2", "--out", tmp_path / "e", "--quiet")
    L = pd.read_csv(tmp_path / "e.factor.tsv", sep="\t")[["F1", "F2"]].to_numpy()
    truth = LOADINGS / np.sqrt(np.diag(LOADINGS @ RG @ LOADINGS.T) + SPECIFIC)[:, None]
    match = [int(np.argmax([abs(np.corrcoef(L[:, k], truth[:, f])[0, 1]) for k in range(2)])) for f in range(2)]
    assert sorted(match) == [0, 1]
    np.testing.assert_allclose(L[:, match], truth, atol=0.12)


def test_traits_that_share_more_than_the_factors(tmp_path):
    _matrix(tmp_path, same=(1, 2))
    p = {}
    for name, more in (("without", []), ("with", ["--same", "t1,t2"])):
        _run("factor", "fit", "--model", tmp_path / "g.model.npz", *NAMED, *more, "--out", tmp_path / name, "--quiet")
        p[name] = pd.read_csv(tmp_path / f"{name}.factor_fit.tsv", sep="\t").iloc[0]
    assert p["without"].P < 1e-6 < 1e-3 < p["with"].P and p["with"].DF == p["without"].DF - 1
    assert p["without"].RESIDUAL_PAIR == "t1,t2"
    found = read_factors(str(tmp_path / "with"))
    assert found.together == [(1, 2)] and found.groups == [[0], [1, 2], [3], [4], [5], [6], [7]]
    assert abs(found.specific[1, 2] - 0.06) < 0.02


def test_traits_of_no_factor_are_not_used(tmp_path):
    _matrix(tmp_path)
    for name, more in (("a", []), ("b", ["--trait", "t0,t1,t2,t3"])):
        _run("factor", "fit", "--model", tmp_path / "g.model.npz", "--factor", "A=t0,t1,t2,t3", *more, "--out", tmp_path / name, "--quiet")
    a, b = (pd.read_csv(tmp_path / f"{name}.factor.tsv", sep="\t") for name in "ab")
    pd.testing.assert_frame_equal(a, b)
    assert a.TRAIT.tolist() == TRAITS[:4]


@pytest.mark.parametrize("blocks", [22, 60, 200])
def test_a_dominant_block_is_reported_whatever_the_number_of_blocks(tmp_path, blocks, capsys):
    G = _matrix(tmp_path, blocks=blocks)
    fit = ["factor", "fit", *NAMED, "--model"]
    _run(*fit, tmp_path / "g.model.npz", "--out", tmp_path / "f")
    assert "jackknife block gives much" not in "".join(capsys.readouterr())
    replicates = factor_fit.read_matrix(str(tmp_path / "g.model.npz")).replicates.copy()
    replicates[0, 3, 3] -= 40 * np.abs(replicates[:, 3, 3] - G[3, 3]).max() / np.sqrt(blocks)
    write_matrix(tmp_path / "one.model.npz", TRAITS, G, replicates, np.eye(8))
    _run(*fit, tmp_path / "one.model.npz", "--out", tmp_path / "o")
    text = "".join(capsys.readouterr())
    assert "much of the variance of the heritability of t3" in text and "(approximate)" in text


def test_what_is_refused(tmp_path, capsys):
    _matrix(tmp_path)
    model = tmp_path / "g.model.npz"
    for argv, message in (
            (["--factors", "2", *NAMED], "--factors N for factors"), (["--factor", "A=t0"], "at least two traits"),
            (["--factor", "A=t0,x"], "no trait x"), (["--factors", "5"], "more parameters"), (["--factor", "A=t0,t1"], "at least three traits"), (["--factor", "A=t0,t1", "--factor", "B=t2,t3", "--uncorrelated"], "do not determine"),
            ([*NAMED, "--trait", "t0,t1"], "at least three traits"), (["--factors", "0"], "number of factors")):
        _run("factor", "fit", "--model", model, *argv, "--out", tmp_path / "x", "--quiet", "--overwrite", status=2)
        assert message in capsys.readouterr().err, argv
    m = read_model(model)
    m.blocks, m.block_weights = block_definition(60, sizes=[0] + [10] * 59, rule="contiguous, equal SNP counts", n_snps=590, snp_axis="test")
    write_model(tmp_path / "empty.model.npz", m, overwrite=True)
    _run("factor", "fit", "--model", tmp_path / "empty.model.npz", *NAMED, "--out", tmp_path / "x", "--quiet", status=2)
    assert "blocks without SNPs" in capsys.readouterr().err
    _run("factor", "fit", "--model", model, "--factors", "1-5", "--trait", "t0,t1,t2,t3,t4", "--out", tmp_path / "range", "--quiet")
    assert pd.read_csv(tmp_path / "range.factor_fit.tsv", sep="\t").FACTORS.max() < 5
    before = model.read_bytes()
    _run("factor", "fit", "--model", model, *NAMED, "--out", tmp_path / "g", "--overwrite", status=2)
    assert "the matrix itself" in capsys.readouterr().err and model.read_bytes() == before
    _run("factor", "fit", "--model", model, *NAMED, "--out", tmp_path / "f", "--quiet")
    _run("factor", "fit", "--model", model, *NAMED, "--out", tmp_path / "f", status=2)
    assert "already exists" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------------- the statistics of factors
def test_weights_do_not_respond_to_the_other_factor():
    C = np.full((8, 8), 0.3) + 0.7 * np.eye(8)
    groups = [[0], [1, 2], [3], [4], [5], [6], [7]]
    w = statistics.weights(LOADINGS, np.diag(SPECIFIC), C / 1e5, 1 / 5e4, groups)
    np.testing.assert_allclose(w.all.T @ LOADINGS, np.eye(2), atol=1e-12)
    for left, W in zip(groups, w.without):
        assert not W[left].any()
        np.testing.assert_allclose(W.T @ LOADINGS, np.eye(2), atol=1e-12)
    # A factor that hangs on one trait cannot be formed without it.
    L = np.zeros((4, 2))
    L[:3, 0], L[3, 1] = 0.4, 0.4
    w = statistics.weights(L, 0.1 * np.eye(4), C[:4, :4] / 1e5, 1 / 5e4, [[k] for k in range(4)])
    assert np.isnan(w.without[3][:3, 1]).all() and np.isfinite(w.without[3][:, 0]).all() and np.isfinite(w.without[0]).all()


def test_calibration_and_what_leaving_out_a_trait_removes():
    rng, M = np.random.default_rng(4), 60000
    C = np.full((8, 8), 0.3) + 0.7 * np.eye(8)
    se = 1 / np.sqrt(rng.uniform(0.7, 1.0, (M, 8)) * 3e5)
    f, d = np.zeros((M, 2)), np.zeros((M, 8))
    f[:20000, 1] = rng.normal(0, 0.03, 20000)                                    # through the second factor
    d[20000:40000, 2] = rng.normal(0, 0.03, 20000)                               # on one trait
    b = f @ LOADINGS.T + d + se * (rng.standard_normal((M, 8)) @ np.linalg.cholesky(C).T)
    w = statistics.weights(LOADINGS, np.diag(SPECIFIC), C / 3e5, 1 / 5e4, [[k] for k in range(8)])
    found = statistics.combine(b, se, C, w, LOADINGS, None)
    z = (found.effect - f) / found.se
    assert abs(z[:20000].std() - 1) < 0.02 and abs(z[40000:].std() - 1) < 0.02
    big = lambda x, t: (np.abs(x) > t).mean()
    assert big(z[20000:40000, 0], 5.45) > 0.2                                    # the plain statistic takes the one trait for the factor
    assert big(found.without[20000:40000, 0], 1.96) < 0.05 and big(found.without[20000:40000, 0], 3.29) < 0.002
    assert (found.left_out[20000:40000, 0][np.abs(z[20000:40000, 0]) > 5.45] == 2).all()
    assert big(found.without[:20000, 1], 5.45) > 0.6 * big(found.effect[:20000, 1] / found.se[:20000, 1], 5.45)
    assert abs((found.heterogeneity[40000:] < 0.05).mean() - 0.05) < 0.006 and abs((found.heterogeneity[:20000] < 0.05).mean() - 0.05) < 0.006
    assert (found.heterogeneity[20000:40000] < 1e-6).mean() > 0.5


def test_errors_of_the_loadings_enter_the_heterogeneity():
    rng, M = np.random.default_rng(5), 1000
    L, C, se = LOADINGS[:, :1] + 0.1, np.eye(8), np.full((M, 8), 1 / np.sqrt(3e5))
    f = np.full((M, 1), 0.15)
    V = np.diag(np.full(8, 0.03 ** 2))
    p = {name: [] for name in ("ignored", "used")}
    for k in range(40):
        wrong = L + rng.normal(0, 0.03, L.shape)
        b = f @ L.T + se * rng.standard_normal((M, 8))
        for name, v in (("ignored", None), ("used", V)):
            p[name].append((statistics.heterogeneity(b, se, C, wrong, v) < 0.05).mean())
    assert np.mean(p["ignored"]) > 0.9 and np.mean(p["used"]) < 0.12


def test_variants_that_lack_most_traits():
    rng, C, se = np.random.default_rng(9), np.eye(8), np.full((50, 8), 1 / np.sqrt(3e5))
    b = 9 * se * rng.choice([-1, 1], (50, 8))
    V = np.diag(np.where((LOADINGS != 0).ravel(), 0.02 ** 2, 0.0))
    # One trait: associated, and with P = 1 without it. The factor without any trait has no statistic.
    w = statistics.weights(LOADINGS[:1], np.diag(SPECIFIC[:1]), C[:1, :1] / 3e5, 1 / 5e4, [[0]])
    found = statistics.combine(b[:, :1], se[:, :1], C[:1, :1], w, LOADINGS[:1], V[:2, :2])
    assert (np.abs(found.effect[:, 0] / found.se[:, 0]) > 8).all() and np.isnan(found.effect[:, 1]).all()
    assert (found.without[:, 0] == 0).all() and np.isnan(found.without[:, 1]).all() and (found.left_out[:, 1] == -1).all()
    # The traits of the first factor only.
    first, flat = np.arange(4), np.arange(8)
    w = statistics.weights(LOADINGS[first], np.diag(SPECIFIC[first]), C[:4, :4] / 3e5, 1 / 5e4, [[k] for k in range(4)])
    found = statistics.combine(b[:, first], se[:, first], C[:4, :4], w, LOADINGS[first], V[np.ix_(flat, flat)])
    alone = statistics.combine(b[:, first], se[:, first], C[:4, :4], statistics.weights(LOADINGS[first, :1], np.diag(SPECIFIC[first]), C[:4, :4] / 3e5, 1 / 5e4,
                                                                                      [[k] for k in range(4)]), LOADINGS[first, :1], V[np.ix_(flat[::2], flat[::2])])
    for name in ("effect", "se", "without"):
        np.testing.assert_allclose(getattr(found, name)[:, 0], getattr(alone, name)[:, 0], rtol=1e-9)
    np.testing.assert_allclose(found.heterogeneity, alone.heterogeneity, rtol=1e-9)
    assert np.isnan(found.effect[:, 1]).all() and np.isfinite(found.heterogeneity).all()


def test_errors_of_the_loadings_without_one_trait():
    """A direct effect on a trait that cancels the second factor's effect in the statistic from all traits, but not in the one without it."""
    rng, on = np.random.default_rng(7), LOADINGS != 0
    C, se = np.eye(8), np.full((200, 8), 1 / np.sqrt(3e5))
    V = np.diag(np.where(on.ravel(), 0.02 ** 2, 0.0))
    exact = statistics.weights(LOADINGS, np.diag(SPECIFIC), C / 3e5, 1 / 5e4, [[k] for k in range(8)])
    f, d = np.array([0.0, 0.45]), np.zeros(8)
    d[5] = -0.45 / exact.all[5, 1]
    passed = []
    for _ in range(200):
        b = LOADINGS @ f + d + se * rng.standard_normal((200, 8))
        wrong = LOADINGS + rng.normal(0, 0.02, LOADINGS.shape) * on
        w = statistics.weights(wrong, np.diag(SPECIFIC), C / 3e5, 1 / 5e4, [[k] for k in range(8)])
        passed.append((np.abs(statistics.combine(b, se, C, w, wrong, V).without[:, 0]) > 1.96).mean())
    assert np.mean(passed) < 0.06


def test_leads():
    chromosome, position = np.array([0, 0, 0, 0, 1]), np.array([1, 400_000, 900_000, 1_500_000, 400_000])
    assert leads(chromosome, position, np.array([1e-9, 1e-10, 1e-9, 1e-8, 1e-9])) == [1, 3, 4]
    assert leads(chromosome, position, np.array([1e-9, 1e-7, 1e-9, 1.0, 1.0])) == [0, 2]


# ------------------------------------------------------------------------------------------------------- against a GWAS of the index
@pytest.fixture(scope="module")
def gwas(tmp_path_factory):
    """600 sib pairs with four traits of two factors, their GWAS with and without the pairs, and a factor model."""
    tmp = tmp_path_factory.mktemp("factor")
    rng = np.random.default_rng(8)
    pairs, m, K = 600, 400, 4
    freq = rng.uniform(0.1, 0.5, m)
    parents = rng.random((pairs, 4, m)) < freq
    pick = lambda a, b: np.where(rng.random((pairs, m)) < 0.5, parents[:, a], parents[:, b])
    X = np.concatenate([pick(0, 1) * 1.0 + pick(2, 3) for _ in range(2)])
    f = (X - X.mean(0)) / X.std(0) @ np.where(rng.random(m) < 0.5, rng.normal(0, np.sqrt(2 / m), m), 0.0)
    shared = np.repeat(rng.normal(0, 0.6, (1, pairs, K)), 2, 0).reshape(-1, K)
    Y = (0.6 * f[:, None] + shared + rng.standard_normal((2 * pairs, 1)) * 0.4 + rng.normal(0, 0.6, (2 * pairs, K))) * [1.0, 5.0, 0.2, 2.0]
    H.write_bed(tmp / "geno", X, chrom=np.sort(np.resize(np.arange(1, 5), m)))
    people = pd.DataFrame({"FID": [f"f{i}" for i in range(2 * pairs)], "IID": [f"p{i}" for i in range(2 * pairs)]})
    # The .fam of write_bed names the people.
    people[["FID", "IID"]] = pd.read_csv(str(tmp / "geno") + ".fam", sep=r"\s+", header=None, dtype=str)[[0, 1]].to_numpy()
    covar = rng.standard_normal((2 * pairs, 1))
    names = ["a", "b", "c", "d"]
    people.assign(**dict(zip(names, Y.T))).to_csv(tmp / "pheno.tsv", sep="\t", index=False)
    people.assign(x=covar).to_csv(tmp / "covar.tsv", sep="\t", index=False)
    first, second = people.iloc[:pairs].reset_index(drop=True), people.iloc[pairs:].reset_index(drop=True)
    pd.DataFrame({"FID1": first.FID, "IID1": first.IID, "FID2": second.FID, "IID2": second.IID, "KINSHIP": 0.25}).to_csv(tmp / "pairs.tsv", sep="\t", index=False)
    base = dict(geno=str(tmp / "geno"), covar=str(tmp / "covar.tsv"), quiet=True)
    run_sumstats(**base, pheno=str(tmp / "pheno.tsv"), out=str(tmp / "plain"), text=True)
    run_sumstats(**base, pheno=str(tmp / "pheno.tsv"), out=str(tmp / "pairs"), pairs=str(tmp / "pairs.tsv"))
    L = np.array([0.5, 0.45, 0.55, 0.4])
    G = np.outer(L, L) + np.diag([0.1, 0.12, 0.08, 0.15])
    e = rng.normal(0, 0.02, (50, 4, 4))
    e = e + e.transpose(0, 2, 1)
    write_matrix(tmp / "g.model.npz", names, G, G + (e - e.mean(0)) / 7, np.eye(4))
    _run("factor", "fit", "--model", tmp / "g.model.npz", "--factor", "F=a,b,c,d", "--out", tmp / "f", "--quiet")
    return dict(tmp=tmp, base=base, people=people, Y=Y, names=names, X=X, covar=covar)


def _index(gwas, bundle, name="F"):
    """The phenotype whose GWAS the statistics of a factor are: the traits, each in units of its SD after the covariates, times the weights."""
    weights = bundle.manifest["factor"]["weights"][name]
    source = Bundle(gwas["tmp"] / "plain.sumstats")
    return sum(weights[t] * gwas["Y"][:, k] / np.sqrt(source.trait_info(t)["residual_variance"]) for k, t in enumerate(gwas["names"]))


@pytest.mark.parametrize("which", ["plain", "pairs"])
def test_the_statistics_are_those_of_a_gwas_of_the_index(gwas, tmp_path, which, capsys):
    tmp = gwas["tmp"]
    _run("factor", "sumstats", "--model", tmp / "f", "--sumstats", tmp / f"{which}.sumstats", "--out", tmp_path / "s", "--quiet", "--text")
    ours = Bundle(tmp_path / "s.sumstats")
    gwas["people"].assign(F=_index(gwas, ours)).to_csv(tmp_path / "index.tsv", sep="\t", index=False)
    run_sumstats(**gwas["base"], pheno=str(tmp_path / "index.tsv"), out=str(tmp_path / "i"),
                 **({"pairs": str(tmp / "pairs.tsv")} if which == "pairs" else {}))
    direct = Bundle(tmp_path / "i.sumstats")
    np.testing.assert_allclose(ours.array("beta"), direct.array("beta"), rtol=2e-4, atol=1e-6)
    np.testing.assert_allclose(ours.array("se"), direct.array("se"), rtol=0.03)
    np.testing.assert_array_equal(ours.array("n"), direct.array("n"))
    a, b = ours.trait_info("F"), direct.trait_info("F")
    assert a["n"] == b["n"] == 1200 and a["design_rank"] == b["design_rank"] == 2
    np.testing.assert_allclose(a["residual_variance"], b["residual_variance"], rtol=2e-3)
    if which == "pairs":
        np.testing.assert_allclose(ours.relatives["inflation"]["F"], direct.relatives["inflation"]["F"], rtol=0.01)
        np.testing.assert_allclose(ours.related_term("F", "F"), direct.related_term("F", "F"), rtol=1e-3)
        assert direct.relatives["inflation"]["F"] > 1.1
    x, y = (frame_for_fit(p, "F") for p in (ours.path, direct.path))            # what summit fit reads
    assert list(x) == list(y)
    np.testing.assert_allclose(x.Z, y.Z, rtol=0.03, atol=1e-3)
    text = pd.read_csv(next((ours.path / "text").iterdir()), sep="\t")
    assert {"P_WITHOUT_ONE", "WITHOUT", "P_HETEROGENEITY"} <= set(text) and set(text.WITHOUT) <= set(gwas["names"])
    _run("report", ours.path)
    assert "F = " in capsys.readouterr().out
    _run("report", ours.path, "--release-check")


def test_after_whole_genome_predictors(gwas, tmp_path):
    tmp = gwas["tmp"]
    run_loco(geno=gwas["base"]["geno"], covar=gwas["base"]["covar"], pheno=str(tmp / "pheno.tsv"), out=str(tmp_path / "p"), quiet=True, pairs=str(tmp / "pairs.tsv"))
    run_sumstats(**gwas["base"], pheno=str(tmp / "pheno.tsv"), out=str(tmp_path / "g"), predictors=str(tmp_path / "p"))
    _run("factor", "sumstats", "--model", tmp / "f", "--sumstats", tmp_path / "g.loco.sumstats", "--out", tmp_path / "s", "--quiet")
    source, ours = Bundle(tmp_path / "g.loco.sumstats"), Bundle(tmp_path / "s.sumstats")
    # The variance of the statistic of a chromosome: w' of what the predictors leave of the traits, w.
    w = np.array([ours.manifest["factor"]["weights"]["F"][t] for t in gwas["names"]])
    left, whole = source.array("overlap_left"), source.array("overlap_c")
    share = np.array([w @ x @ w for x in left]) / (w @ whole @ w)
    explained = np.array(ours.predictor["traits"]["F"]["variance_explained"])
    np.testing.assert_allclose(1 - explained, share[:len(explained)], rtol=0.02)
    assert 0.02 < explained.mean() < 0.6
    x = gwas["X"]
    expected = np.sqrt(share[np.repeat(np.arange(4), 100)] * (w @ whole @ w) / (1200 * x.var(0)))
    np.testing.assert_allclose(ours.array("se")[0], expected, rtol=0.03)
    noise, share, _ = ours.scale("F", ours.variants.CHR.to_numpy())
    np.testing.assert_allclose(noise * share, 1 - explained[np.repeat(np.arange(4), 100)], rtol=1e-6)
    theirs = [source.scale(t, ours.variants.CHR.to_numpy())[0] for t in gwas["names"]]
    assert (noise >= np.min(theirs, axis=0) - 1e-9).all() and (noise <= np.max(theirs, axis=0) + 1e-9).all() and abs(noise.mean() - 1) > 0.05
    frame = frame_for_fit(ours.path, "F", after_predictor=True)
    assert (frame.LOCO == "PAIRS").all()
    assert np.isfinite(frame.REL_M).all()
    assert stored_overlap(f"{ours.path}:F", f"{ours.path}:F")[0] == pytest.approx(1.0) and stored_related(f"{ours.path}:F", f"{ours.path}:F") is not None


def test_text_tables_and_variants_that_lack_a_trait(gwas, tmp_path):
    tmp = gwas["tmp"]
    whole = tmp_path / "whole"
    _run("factor", "sumstats", "--model", tmp / "f", "--sumstats", tmp / "plain.sumstats", "--out", whole, "--quiet")
    files = {}
    for name in gwas["names"]:
        frame = Bundle(tmp / "plain.sumstats").linear_frame(name)
        if name == "b":                                                         # other alleles counted, some variants missing, another order
            frame = frame.assign(A1=frame.A2, A2=frame.A1, BETA=-frame.BETA, Z=-frame.Z).iloc[20:].sample(frac=1, random_state=1)
        files[name] = tmp_path / f"{name}.sumstats.gz"
        frame.to_csv(files[name], sep="\t", index=False, float_format="%.10g")
    # The overlapping covariance then comes from the model file.
    G = np.outer([0.5, 0.45, 0.55, 0.4], [0.5, 0.45, 0.55, 0.4]) + np.diag([0.1, 0.12, 0.08, 0.15])
    e = np.random.default_rng(1).normal(0, 0.02, (50, 4, 4))
    e = e + e.transpose(0, 2, 1)
    write_matrix(tmp_path / "g.model.npz", gwas["names"], G, G + (e - e.mean(0)) / 7, np.array(Bundle(tmp / "plain.sumstats").array("overlap_c")))
    _run("factor", "fit", "--model", tmp_path / "g.model.npz", "--factor", "F=a,b,c,d", "--out", tmp_path / "f", "--quiet")
    _run("factor", "sumstats", "--model", tmp_path / "f", "--sumstats", *(f"{n}={p}" for n, p in files.items()), "--out", tmp_path / "t", "--quiet", "--keep-ambiguous")
    a, b = Bundle(tmp_path / "t.sumstats"), Bundle(str(whole) + ".sumstats")
    za, zb = (np.asarray(x.array("beta")[0] / x.array("se")[0], float) for x in (a, b))
    assert np.isfinite(za).all() and np.corrcoef(za[20:], zb[20:])[0, 1] > 0.9999
    np.testing.assert_allclose(za[20:], zb[20:], atol=0.05 + 0.02 * np.abs(zb[20:]).max())
    # A summit sumstats output together with text tables: one scale, the variants of the first file.
    _run("factor", "sumstats", "--model", tmp_path / "f", "--sumstats", *(f"{tmp / 'plain.sumstats'}:{t}" for t in "acd"), f"b={files['b']}", "--out", tmp_path / "x",
         "--quiet", "--keep-ambiguous")
    _run("factor", "sumstats", "--model", tmp_path / "f", "--sumstats", tmp / "plain.sumstats", "--out", tmp_path / "one", "--quiet")
    mixed, direct = Bundle(tmp_path / "x.sumstats"), Bundle(tmp_path / "one.sumstats")
    np.testing.assert_allclose(mixed.array("beta")[0, 20:], direct.array("beta")[0, 20:], rtol=0.02, atol=1e-3)
    np.testing.assert_allclose(mixed.array("se")[0, 20:], direct.array("se")[0, 20:], rtol=0.01)
    assert mixed.manifest["factor"]["effects"] == "per copy of A1" and a.manifest["factor"]["effects"] == "per standard deviation of the genotype"
    _run("factor", "sumstats", "--model", tmp_path / "f", "--sumstats", f"b={files['b']}", *(f"{tmp / 'plain.sumstats'}:{t}" for t in "acd"), "--out", tmp_path / "y",
         "--quiet", "--keep-ambiguous")
    turned = Bundle(tmp_path / "y.sumstats")
    assert len(turned.variants) == len(direct.variants) - 20 and turned.variants.SNP[0] != direct.variants.SNP[20]
    joined = turned.frame("F").set_index("SNP").Z.reindex(direct.variants.SNP[20:]).to_numpy()
    np.testing.assert_allclose(-joined, mixed.frame("F").Z.to_numpy()[20:], atol=5e-3)
    left_out = tmp_path / "nob"
    _run("factor", "sumstats", "--model", tmp_path / "f", "--sumstats", *(f"{n}={p}" for n, p in files.items() if n != "b"), "--leave-out", "b", "--out", left_out,
         "--quiet", "--keep-ambiguous")
    zc = np.asarray(Bundle(str(left_out) + ".sumstats").array("beta")[0] / Bundle(str(left_out) + ".sumstats").array("se")[0], float)
    np.testing.assert_allclose(za[:20], zc[:20], atol=0.02)
    assert Bundle(str(left_out) + ".sumstats").manifest["factor"]["left_out"] == ["b"]


def test_the_routes_from_summary_statistics_to_factors(tmp_path, capsys):
    rng, n, m = np.random.default_rng(1), 1500, 1200
    X = rng.binomial(2, rng.uniform(0.1, 0.5, m), size=(n, m)).astype(float)
    H.write_bed(tmp_path / "g", X)
    factor = (X - X.mean(0)) / X.std(0) @ rng.normal(size=m) / np.sqrt(m)
    fam = pd.read_csv(str(tmp_path / "g") + ".fam", sep=r"\s+", header=None, dtype=str)
    table = pd.DataFrame({"FID": fam[0], "IID": fam[1], **{k: factor + 0.8 * rng.normal(size=n) for k in "abcd"}})
    table.to_csv(tmp_path / "p.tsv", sep="\t", index=False)
    _run("sumstats", "--geno", tmp_path / "g", "--pheno", tmp_path / "p.tsv", "--out", tmp_path / "gw", "--quiet")
    _run("ldscore", "--geno", tmp_path / "g", "--out", tmp_path / "ld", "--nvecs", 50, "--seed", 1, "--quiet")
    fit = ["fit", "factor", "--sumstats", tmp_path / "gw.sumstats", "--ldscores", tmp_path / "ld", "--factor", "F=a,b,c,d", "--njack", 25, "--out", tmp_path / "f"]
    _run(*fit, "--dry-run")
    assert "summit factor fit --model" in capsys.readouterr().out and not (tmp_path / "f.pairs.tsv").exists()
    _run(*fit, "--quiet")
    loadings = pd.read_csv(tmp_path / "f.factor.tsv", sep="\t")
    assert (loadings.F > 0.75).all() and len(loadings) == 4
    model = read_model(tmp_path / "f.pairs.model.npz")
    np.testing.assert_allclose(model.extra["overlap_covariance"], np.array(Bundle(tmp_path / "gw.sumstats").array("overlap_c")), atol=1e-6)
    _run("sumstats", "factor", "--model", tmp_path / "f", "--sumstats", tmp_path / "gw.sumstats", "--out", tmp_path / "s", "--quiet")
    _run("fit", "--sumstats", f"{tmp_path / 's.sumstats'}:F", "--ldscores", tmp_path / "ld", "--njack", 25, "--out", tmp_path / "h", "--quiet")
    # The traits of one output keep their A/T and C/G variants, in a fit of two traits or more as in the fit of one.
    H.write_bed(tmp_path / "at", X, alleles=("A", "T"))
    _run("sumstats", "--geno", tmp_path / "at", "--pheno", tmp_path / "p.tsv", "--out", tmp_path / "at", "--quiet")
    single = ["--ldscores", tmp_path / "ld", "--njack", 25]
    _run("fit", "--sumstats", tmp_path / "at.sumstats:a", *single, "--out", tmp_path / "one")
    _run("fit", "--sumstats", tmp_path / "at.sumstats", "--matrix", *single, "--out", tmp_path / "all", "--write-model")
    assert "A/T and C/G SNPs are kept" in "".join(capsys.readouterr())
    kept = read_model(tmp_path / "all.model.npz")
    np.testing.assert_allclose(kept.group_values("G"), read_model(tmp_path / "f.pairs.model.npz").group_values("G"), rtol=1e-10)
    tables = {}
    for name in "ab":
        tables[name] = tmp_path / f"{name}.of.at.tsv"
        Bundle(tmp_path / "at.sumstats").linear_frame(name).to_csv(tables[name], sep="\t", index=False, float_format="%.12g")
    files = [f"{name}={path}" for name, path in tables.items()]
    _run("fit", "--sumstats", *files, "--matrix", *single, "--out", tmp_path / "none", "--no-overlap", status=2)
    _run("fit", "--sumstats", *files, "--matrix", *single, "--out", tmp_path / "text", "--no-overlap", "--keep-ambiguous", "--write-model")
    assert read_model(tmp_path / "text.model.npz").traits == ["a", "b"]
    _run("fit", "--sumstats", tmp_path / "at.sumstats:a", tmp_path / "at.sumstats:b", *single, "--out", tmp_path / "dropped", "--drop-ambiguous", status=2)
    capsys.readouterr()
    # The factor of the matrix again, with the matrix as it is, and three of the traits.
    _run("fit", "factor", "--model", tmp_path / "f.pairs.model.npz", "--factors", "1", "--trait", "a,b,c", "--out", tmp_path / "e", "--quiet")
    assert len(pd.read_csv(tmp_path / "e.factor.tsv", sep="\t")) == 3
    for argv, message in ((["--model", tmp_path / "f.pairs.model.npz", "--ldscores", tmp_path / "ld"], "nothing is fitted again"), ([], "needs --model")):
        _run("fit", "factor", *argv, "--factors", "1", "--out", tmp_path / "z", status=2)
        assert message in capsys.readouterr().err


def test_one_trait_given_others(gwas, tmp_path, capsys):
    tmp = gwas["tmp"]
    run = ["sumstats", "factor", "--model", tmp / "g.model.npz", "--sumstats", tmp / "pairs.sumstats", "--quiet"]
    _run(*run, "--adjust", "rest=a,b,c", "--out", tmp_path / "r")
    ours = Bundle(tmp_path / "r.sumstats")
    G = read_model(tmp / "g.model.npz")
    G = G.group_values(G.genetic_covariance()[0])[:3, :3]
    slopes = np.linalg.solve(G[1:, 1:], G[1:, 0])
    left = np.sqrt(G[0, 0] - slopes @ G[1:, 0])
    weights = ours.manifest["factor"]["weights"]
    assert list(weights) == ["rest"]
    np.testing.assert_allclose([weights["rest"][t] for t in "abc"], np.append(1, -slopes) / left, rtol=1e-6)
    names, gwas["names"] = gwas["names"], ["a", "b", "c"]
    gwas["people"].assign(F=_index(gwas, ours, "rest")).to_csv(tmp_path / "index.tsv", sep="\t", index=False)
    gwas["names"] = names
    run_sumstats(**gwas["base"], pheno=str(tmp_path / "index.tsv"), out=str(tmp_path / "i"), pairs=str(tmp / "pairs.tsv"))
    direct = Bundle(tmp_path / "i.sumstats")
    np.testing.assert_allclose(ours.array("beta"), direct.array("beta"), rtol=2e-3, atol=2e-5)
    ratio = np.array(ours.array("se") / direct.array("se"))
    assert abs(np.median(ratio) - 1) < 0.01 and (ratio > 0.95).all()             # larger where the errors of the slopes matter
    # Without the statistics of one of the others, a variant has no statistic.
    frame = Bundle(tmp / "pairs.sumstats").linear_frame("b").iloc[30:]
    frame.to_csv(tmp_path / "b.tsv", sep="\t", index=False, float_format="%.10g")
    _run(*run[:4], "--sumstats", f"{tmp / 'pairs.sumstats'}:a", f"b={tmp_path / 'b.tsv'}", f"{tmp / 'pairs.sumstats'}:c", "--quiet", "--keep-ambiguous",
         "--adjust", "rest=a,b,c", "--out", tmp_path / "m")
    beta = np.array(Bundle(tmp_path / "m.sumstats").array("beta")[0])
    assert np.isnan(beta[:30]).all() and np.isfinite(beta[30:]).all() and (np.array(Bundle(tmp_path / "m.sumstats").array("n")[0, :30]) == 0).all()
    assert "P_WITHOUT_ONE" not in ours.frame("rest") and "WITHOUT" not in pd.read_csv(tmp_path / "r.hits.tsv", sep="\t")
    _run("report", ours.path)
    for argv, message in ((["--adjust", "a=a,b"], "with a new NAME"), (["--adjust", "x=a"], "NAME=TRAIT,OTHER"), (["--adjust", "x=a,q"], "no trait q"), ([], "a genetic covariance matrix goes with --adjust"),
                          (["--adjust", "x=a,b", "--leave-out", "b"], "--leave-out goes with")):
        _run(*run, *argv, "--out", tmp_path / "z", status=2)
        assert message in capsys.readouterr().err, argv


def test_errors_of_the_loadings_on_other_factors_enter_the_standard_errors():
    rng, V = np.random.default_rng(6), np.diag(np.where((LOADINGS != 0).ravel(), 0.02 ** 2, 0.0))
    C, se = np.full((8, 8), 0.3) + 0.7 * np.eye(8), np.full((250, 8), 1 / np.sqrt(3e5))
    f = np.array([0.0, 0.45])                                                    # the second factor, at 100 standard errors
    share = {"ignored": [], "used": []}
    for k in range(200):
        b = f @ LOADINGS.T + se * (rng.standard_normal((250, 8)) @ np.linalg.cholesky(C).T)
        wrong = LOADINGS + rng.normal(0, 0.02, LOADINGS.shape) * (LOADINGS != 0)
        w = statistics.weights(wrong, np.diag(SPECIFIC), C / 3e5, 1 / 5e4, [[k] for k in range(8)])
        for name, v in (("ignored", None), ("used", V)):
            found = statistics.combine(b, se, C, w, wrong, v)
            share[name].append((np.abs(found.effect[:, 0] / found.se[:, 0]) > 1.96).mean())
    assert np.mean(share["ignored"]) > 0.12 and np.mean(share["used"]) < 0.08


def test_specification_files_and_tables_of_runs_with_options_of_the_factors(gwas, tmp_path):
    """--spec gives the options that the command line leaves out, and --each takes the model and the traits left out by run."""
    from summit.commands.translate import merge_options

    assert merge_options(["--a", "1", "--b", "2", "3", "--c", "--b", "4"], ["--b=5"]) == ["--a", "1", "--c", "--b=5"]
    tmp = gwas["tmp"]
    common = ["--sumstats", tmp / "plain.sumstats", "--quiet"]
    _run("sumstats", "factor", "--model", tmp / "f", *common, "--leave-out", "d", "--text", "--out", tmp_path / "a", "--dump-spec", tmp_path / "a.json")
    _run("sumstats", "factor", "--spec", tmp_path / "a.json", "--model", tmp / "f.model.npz", "--out", tmp_path / "again", "--quiet")
    a, again = Bundle(tmp_path / "a.sumstats"), Bundle(tmp_path / "again.sumstats")
    assert again.manifest["factor"]["left_out"] == ["d"] and (tmp_path / "again.sumstats" / "text").is_dir()
    np.testing.assert_array_equal(a.array("beta"), again.array("beta"))
    (tmp_path / "runs.tsv").write_text(f"unit\tmodel\tleave-out\nall\t{tmp / 'f'}\t\nnod\t{tmp / 'f'}\td\n")
    _run("sumstats", "factor", *common, "--each", tmp_path / "runs.tsv", "--out", tmp_path / "runs")
    left = {name: Bundle(tmp_path / "runs" / f"{name}.sumstats").manifest["factor"]["left_out"] for name in ("all", "nod")}
    assert left == {"all": [], "nod": ["d"]}
    np.testing.assert_array_equal(Bundle(tmp_path / "runs" / "nod.sumstats").array("beta"), a.array("beta"))


def test_messages_of_the_statistics(gwas, tmp_path, capsys):
    tmp = gwas["tmp"]
    # Noise of the model file that is known badly.
    m = read_model(tmp / "f.model.npz")
    m.extra["overlap_covariance_se"] = np.full((4, 4), 0.08)
    write_model(tmp_path / "f.model.npz", m, overwrite=True)
    table = tmp_path / "d.tsv"
    Bundle(tmp / "plain.sumstats").linear_frame("d").to_csv(table, sep="\t", index=False)
    _run("factor", "sumstats", "--model", tmp_path / "f", "--sumstats", *(f"{tmp / 'plain.sumstats'}:{t}" for t in "abc"), f"d={table}", "--out", tmp_path / "w")
    assert "standard error of 0.08" in "".join(capsys.readouterr())
    _run("factor", "sumstats", "--model", tmp / "f", "--sumstats", f"{tmp / 'plain.sumstats'}:a", "--out", tmp_path / "x", "--quiet", status=2)
    assert "no trait b, c, d" in capsys.readouterr().err
    # an output is not written over an input, and a factor needs a trait
    for out, extra in ((tmp / "plain", ["--overwrite"]), (str(tmp / "plain") + ".sumstats", [])):
        _run("factor", "sumstats", "--model", tmp / "f", "--sumstats", tmp / "plain.sumstats", "--out", out, *extra, "--quiet", status=2)
        assert "would replace" in capsys.readouterr().err and Bundle(tmp / "plain.sumstats").traits[:4] == ["a", "b", "c", "d"]
    _run("sumstats", "factor", "--model", tmp / "f", "--sumstats", tmp / "plain.sumstats", "--out", tmp / "plain", "--quiet", status=2)
    said = capsys.readouterr().err
    assert "no result can replace an input" in said and "--overwrite" not in said
    _run("factor", "sumstats", "--model", tmp / "f", "--sumstats", tmp / "plain.sumstats", "--leave-out", "a,b,c,d", "--out", tmp_path / "x", "--quiet", status=2)
    assert "no trait of F is left" in capsys.readouterr().err
    # an input that gives no trait of the model, a part of a GWAS, and a factor model where the matrix of the traits belongs
    other = tmp_path / "height.tsv.gz"
    Bundle(tmp / "plain.sumstats").linear_frame("a").to_csv(other, sep="\t", index=False)
    _run("factor", "sumstats", "--model", tmp / "f", "--sumstats", tmp / "plain.sumstats", other, "--out", tmp_path / "x", "--quiet", status=2)
    assert "height.tsv.gz has none of the traits of the model (a, b, c, d)" in capsys.readouterr().err
    for argv in (("fit", "--model", tmp / "f", "--factors", "1"), ("sumstats", "--model", tmp / "f", "--sumstats", tmp / "plain.sumstats", "--adjust", "x=a,b")):
        _run("factor", *argv, "--out", tmp_path / "x", "--quiet", status=2)
        assert "is a factor model; give the genetic covariance matrix" in capsys.readouterr().err
    _run("factor", "sumstats", "--model", tmp / "g.model.npz", "--sumstats", tmp / "plain.sumstats", "--out", tmp_path / "x", "--quiet", status=2)
    assert "not a model of summit fit factor" in capsys.readouterr().err
    _run("factor", "sumstats", "--model", tmp / "f", "--sumstats", tmp / "plain.sumstats", "--leave-out", "z", "--out", tmp_path / "x", "--quiet", status=2)
    assert "no trait z" in capsys.readouterr().err
    assert not (tmp_path / "x.sumstats").exists()
