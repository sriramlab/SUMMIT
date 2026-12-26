"""summit sumstats genes and summit fit genes against dense computations (synthetic data only)."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats

from summit.core.chisquares import tail
from summit.core.cli import CommandError
from summit.core.tables import TableError
from summit.core.model import read_model
from summit.entrypoint import main
from summit.genes import fit, pairs
from summit.genes.run import run_genes
from summit.genes.sets import read_annotations, read_masks
from summit.genes.store import GeneStore
from summit.genes.variance import combine
from summit.gwas.engine import Options

import gwas_helpers as H

N, GENES, EACH, SINGLE = 900, 24, 14, 12
LIMITS = (0.05, 0.01)
MASKS = {"lof": ("LoF",), "coding": ("LoF", "missense")}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp, rng = tmp_path_factory.mktemp("genes"), np.random.default_rng(11)
    M = GENES * EACH
    p = np.where(rng.random(M) < 0.7, rng.uniform(0.0008, 0.004, M), rng.uniform(0.008, 0.06, M))
    p[rng.random(M) < 0.1] *= -1
    X = rng.binomial(2, np.where(p < 0, 1 + p, p), (N, M)).astype(float)
    X[:, 5] = X[:, 4]                                                    # always together
    X[rng.random(X.shape) < 0.003] = np.nan
    H.write_bed(tmp / "g", X, chrom=np.where(np.arange(M) < M // 2, 1, 2))
    gene, kind = np.repeat(np.arange(GENES), EACH), rng.choice(["LoF", "missense", "synonymous"], M, p=[0.4, 0.4, 0.2])
    entries = [(j, f"G{gene[j]:02d}", kind[j]) for j in range(M)] + [(j, "G01", "LoF") for j in range(3)]   # in two genes
    entries += [(j, f"G{GENES + k}", "LoF") for k, j in enumerate(range(20, 20 + 7 * SINGLE, 7))]        # one variant each
    with open(tmp / "anno.txt", "w") as f:
        f.writelines(f"v{j}\t{g}\t{k}\n" for j, g, k in entries)
        f.write("absent\tG03\tLoF\n")
    (tmp / "masks.txt").write_text("".join(f"{m} {','.join(c)}\n" for m, c in MASKS.items()))
    sex, age = (rng.random(N) < 0.5).astype(float), rng.normal(size=N)
    signal = np.nan_to_num(np.where(p < 0, 2 - X, X)) @ rng.normal(0, 0.8, M)
    y = np.column_stack([signal + 0.4 * sex + rng.normal(size=N), signal + rng.normal(size=N), age + rng.normal(size=N),
                         signal + rng.logistic(size=N) > 1.0]).astype(float)
    y[rng.random(N) < 0.25, 1] = np.nan
    y[sex == 1, 2] = np.nan                                              # sex is constant and left out for this trait
    ids = pd.DataFrame({"FID": [f"fp{i}" for i in range(N)], "IID": [f"p{i}" for i in range(N)]})
    pd.concat([ids, pd.DataFrame(y, columns=["a", "b", "women", "case"])], axis=1).to_csv(tmp / "y.tsv", sep="\t", index=False,
                                                                                         na_rep="NA")
    pd.concat([ids, pd.DataFrame({"sex": sex, "age": age})], axis=1).to_csv(tmp / "c.tsv", sep="\t", index=False)
    return dict(tmp=tmp, X=X, y=y, Z=np.column_stack([np.ones(N), sex, age]), entries=entries)


@pytest.fixture(scope="module")
def result(data):
    tmp = data["tmp"]
    run_genes(geno=str(tmp / "g"), pheno=str(tmp / "y.tsv"), covar=str(tmp / "c.tsv"), annotations=str(tmp / "anno.txt"),
              masks=str(tmp / "masks.txt"), max_af=LIMITS, out=str(tmp / "out"), options=Options(threads=2), binary=["case"],
              text=True, quiet=True)
    return GeneStore(tmp / "out")


def minor(X):
    """Copies of the minor allele, none without a call, and its frequency among the calls."""
    called, a1 = np.isfinite(X).sum(0), np.nansum(X, axis=0)
    swap = a1 > called
    return np.nan_to_num(np.where(swap, 2 - X, X)), np.where(swap, 2 * called - a1, a1) / (2 * called)


def normal_score(z, copies, r):
    """The normal score with the P value of |z| or more in either direction, for a sum of residuals drawn from r."""
    if abs(z) <= 1.5:
        return abs(z)
    times, count = np.unique(copies[copies > 0], return_counts=True)
    r, p = r - r.mean(), 0.0
    target = abs(z) * np.sqrt((count * times ** 2).sum() * r.var())
    for y in (r, -r):
        def cumulants(s):
            e = np.exp(np.outer(times * s, y) - (times * s * y.max())[:, None])
            total, first = e.sum(1), e @ y
            return ((np.log(total / y.size) + times * s * y.max()) @ count, (first / total * times) @ count,
                    ((e @ y ** 2 / total - (first / total) ** 2) * times ** 2) @ count)
        end = 40 / y.max()
        reached = cumulants(end)[1] > target
        s = optimize.brentq(lambda s: cumulants(s)[1] - target, 0, end, xtol=1e-13) if reached else end
        k0, k1, k2 = cumulants(s)
        a, b = np.sqrt(2 * max(s * target - k0, 0)), s * np.sqrt(k2)
        bound = np.exp(-a ** 2 / 2)                                      # Chernoff's, for every s
        p += min(stats.norm.sf(a + np.log(b / a) / a), bound) if reached and b > 0 else bound
    return stats.norm.isf(min(p, 1) / 2)


def variants_of(data, row, frequency, among=None):
    classes = among or MASKS[row.MASK]
    return [j for j, g, k in data["entries"] if g == row.GENE and k in classes and frequency[j] <= row.MAX_AF]


def test_sets_are_the_variants_of_the_masks(data, result):
    G, frequency = minor(data["X"])
    sets, expected = result.sets, 0
    for name in {g for _, g, _ in data["entries"]}:
        for mask in MASKS:
            for limit in LIMITS:
                row = pd.Series(dict(GENE=name, MASK=mask, MAX_AF=limit))
                v = [j for j in variants_of(data, row, frequency) if G[:, j].any()]
                found = sets[(sets.GENE == name) & (sets.MASK == mask) & (sets.MAX_AF == limit)]
                assert len(found) == bool(v)
                if v:
                    expected, f, b = expected + 1, found.iloc[0], G[:, v]
                    assert (f.VARIANTS, f.SINGLETONS, f.ALLELES, f.CARRIERS) == \
                        (len(v), (b.sum(0) == 1).sum(), b.sum(), (b.sum(1) > 0).sum())
    assert len(sets) == expected


@pytest.mark.parametrize("trait", ["a", "b", "women", "case"])
def test_tests_and_pairs_match_dense_matrices(data, result, trait):
    G, frequency = minor(data["X"])
    y = data["y"][:, ["a", "b", "women", "case"].index(trait)]
    use = np.isfinite(y)
    Z = data["Z"][use][:, [0, 2] if trait == "women" else [0, 1, 2]]
    P = np.eye(use.sum()) - Z @ np.linalg.solve(Z.T @ Z, Z.T)
    r, df = P @ y[use], use.sum() - Z.shape[1]
    s2 = r @ r / df
    frame, t = result.frame(trait), result.traits.index(trait)
    d = result.design(trait)[0]
    products, coefficient, variation = (result.array(n) for n in ("pair_products", "pair_coefficient", "variation"))
    checked = 0
    for k, row in frame.iterrows():
        v = [j for j in variants_of(data, row, frequency) if G[:, j].any()]
        x = G[use][:, v]
        b = x.sum(1)
        bPb = b @ P @ b
        if bPb < 1e-6:
            assert np.isnan(row.BETA)
            continue
        beta = b @ r / bPb
        se = np.sqrt((r @ r - beta ** 2 * bPb) / (df - 1) / bPb)
        if trait != "case":
            assert np.allclose([row.BETA, row.SE], [beta, se], rtol=1e-4)
            assert np.isclose(row.P, 2 * stats.t.sf(abs(beta / se), df - 1), rtol=1e-3)
        ours = normal_score(b @ r / np.sqrt(s2 * bPb), b, r)
        assert np.isclose(row.P_BURDEN, 2 * stats.norm.sf(ours), rtol=2e-3)
        # pairs of people without a variant of the gene in common
        gene = [j for j, g, c in data["entries"] if g == row.GENE and frequency[j] <= max(LIMITS)]
        apart = (G[use][:, gene] @ G[use][:, gene].T == 0).astype(float)
        f, e = b * r, b * (P @ b)
        c = e @ apart @ e
        assert np.isclose(variation[d, k], bPb, rtol=1e-5) and np.isclose(coefficient[d, k], c, rtol=1e-4, atol=1e-3)
        exact = f @ apart @ f / s2 - np.einsum("i,ij,j,ij", b, apart, b, P)
        if c > 0.02 * bPb ** 2:                                              # the others are not used
            assert abs(products[t, k] - exact) < 0.15 * np.sqrt(2 * c)
        # the tests with different effects: few alleles enter as one variant
        few = G[:, v].sum(0) <= 10
        w = np.column_stack([x[:, ~few], x[:, few].sum(1)]) if few.any() else x
        phi, score = w.T @ P @ w, w.T @ r / np.sqrt(s2)
        size = np.sqrt(np.maximum(np.diag(phi), 1e-6))
        score = np.where(np.diag(phi) > 1e-6, [normal_score(u / v, x, r) * v for u, v, x in zip(score, size, w.T)], 0.0)
        q, p = score @ score, row.P_SKAT
        exact = tail(np.maximum(np.linalg.eigvalsh(phi), 0), q)[0]
        assert np.isclose(p, exact, rtol=2e-3 if exact < 0.09 else 0, atol=0 if exact < 0.09 else 0.08)
        v2 = np.diag(phi)
        keep = v2 > 1e-6
        single = np.minimum(stats.chi2.sf(score[keep] ** 2 / v2[keep], 1), 0.99)
        T = np.average(np.tan(np.pi * (0.5 - single)), weights=v2[keep])
        assert np.isclose(row.P_ACATV, stats.cauchy.sf(T), rtol=2e-3)
        checked += 1
    assert checked > 50


def test_a_set_of_one_variant_is_that_variant(data, result):
    """The burden goes through the pass of summit sumstats, with its logistic model."""
    from summit.gwas.run import run_sumstats
    from summit.gwas.bundle import Bundle

    tmp, G = data["tmp"], minor(data["X"])[0]
    H.write_bed(tmp / "one", G)
    run_sumstats(geno=str(tmp / "one"), pheno=str(tmp / "y.tsv"), covar=str(tmp / "c.tsv"), out=str(tmp / "one"), binary=["case"],
                 options=Options(threads=2, block=64), quiet=True)
    single, frequency, seen = Bundle(tmp / "one.sumstats"), minor(data["X"])[1], 0
    for trait in ("a", "b", "case"):
        ours, theirs = result.frame(trait), single.frame(trait)
        for k, row in ours[ours.VARIANTS == 1].iterrows():
            j, = [j for j in variants_of(data, row, frequency) if G[:, j].any()]
            assert np.allclose(row[["BETA", "SE", "P"]].astype(float), theirs.loc[j, ["BETA", "SE", "P"]].astype(float),
                               rtol=1e-5, equal_nan=True)
            seen += 1
    assert seen > 10
    assert (data["tmp"] / "out.genes" / "text").is_dir() and len(list((data["tmp"] / "out.genes" / "text").iterdir())) == 4


def test_gene_p_combines_every_test(result):
    frame = result.frame("b")
    for _, rows in frame.groupby("GENE"):
        p = np.minimum(rows[["P_BURDEN", "P_SKAT", "P_ACATV"]].to_numpy().ravel(), 0.99)
        assert np.allclose(rows.P_GENE, stats.cauchy.sf(np.nanmean(np.tan(np.pi * (0.5 - p)))), rtol=1e-9, equal_nan=True)


def test_heritability_and_correlations_are_weighted_sums_over_genes(data, result):
    table = fit.explained([result], max_af=[0.05], masks=["coding"])
    sets, names, tau = result.sets, result.traits, table.estimate[0]
    use = ((sets.MASK == "coding") & (sets.MAX_AF == 0.05)).to_numpy()
    order = pd.DataFrame(data["entries"]).groupby(1)[0].min().reset_index().sort_values([0, 1])[1].tolist()
    gene, held = np.array([order.index(g) for g in sets.GENE[use]]), {order.index(g) for g in sets.GENE}
    size, count = np.bincount(np.array(sorted(held)) // pairs.GENES).astype(float), len(held)
    parts = {}
    for name in names:
        t, (d, df) = names.index(name), result.design(name)
        c, v, q = (np.asarray(result.array(n)[i][use], float) for n, i in (("pair_coefficient", d), ("variation", d), ("pair_products", t)))
        kept = c > 0.02 * v ** 2
        parts[name] = (kept, np.where(kept, v / np.where(kept, c, 1), 0), df)
        assert np.isclose(tau[t, t], (parts[name][1] * q).sum() / df, rtol=1e-5)
        each = np.bincount(gene // pairs.GENES, parts[name][1] * q / df)
        w, pseudo = size / count, each * count / size                       # size-weighted jackknife of a sum
        row = fit.burden_heritability([result], table).set_index("TRAIT").loc[name]
        assert np.isclose(row.SE_JACKKNIFE, np.sqrt((w ** 2 / (1 - w) * (pseudo - w @ pseudo) ** 2).sum()), rtol=1e-5)
        assert np.isclose(row.H2, tau[t, t]) and row.GENES == kept.sum()
    # a pair of traits seen in different people, over every pair of people
    G, frequency = minor(data["X"])
    residual, total = {}, 0.0
    for name, columns in (("b", [0, 1, 2]), ("women", [0, 2])):
        y = data["y"][:, ["a", "b", "women", "case"].index(name)]
        o = np.isfinite(y)
        Z = data["Z"][:, columns] * o[:, None]
        r = np.nan_to_num(y) - Z @ np.linalg.solve(Z.T @ Z, Z.T @ np.nan_to_num(y))
        residual[name] = np.where(o, r, 0) / np.sqrt((r[o] @ r[o]) / (o.sum() - len(columns)))
    for k, row in enumerate(sets[use].itertuples()):
        gene_variants = [j for j, g, c in data["entries"] if g == row.GENE and frequency[j] <= max(LIMITS)]
        b = G[:, variants_of(data, row, frequency)].sum(1)
        total += (b * residual["b"]) @ (G[:, gene_variants] @ G[:, gene_variants].T == 0) @ (b * residual["women"]) * np.sqrt(
            parts["b"][1][k] * parts["women"][1][k])
    total /= np.sqrt(parts["b"][2] * parts["women"][2])
    assert abs(tau[names.index("b"), names.index("women")] - total) < 0.01
    r = fit.correlations([result], fit.explained([result], max_af=[0.05], masks=["coding"], traits=["women", "b", "a"]))
    row = r[(r.TRAIT1 == "women") & (r.TRAIT2 == "b")].iloc[0]
    assert np.isclose(row.GCOV, tau[names.index("b"), names.index("women")]) and len(r) == 3
    # the standard errors, at effects that a covariance matrix can have: the covariance of the sums for two variances and the
    # covariance, traits a and b
    i, j = names.index("a"), names.index("b")
    tau = np.array([[4, 2, 1, 2], [2, 3, -1, 1], [1, -1, 5, 0], [2, 1, 0, 2]]) * 0.05
    table = replace(table, estimate=tau[None])
    r = fit.correlations([result], table)
    corr = np.array([[1, result.overlap("a", "b")[0]]] * 2)
    corr[1] = corr[0][::-1]
    h, d = tau[np.ix_([i, j], [i, j])], np.sqrt(np.outer(*[[parts[t][2] for t in "ab"]] * 2))
    c, v = (np.asarray(result.array(n)[[result.design(t)[0] for t in "ab"]][:, use], float) for n in ("pair_coefficient", "variation"))
    each = np.where(c > 0.02 * v ** 2, v / np.sqrt(np.maximum(c, 1e-9)), 0)
    noise = each @ each.T / d ** 2
    def cov(t, u, v, w):
        k = noise[0, 1] if {t, u, v, w} == {0, 1} else noise[t, t]
        s = np.sqrt(d[t, u] * d[v, w]) if t != u or v != w else d[t, v]
        return k * (corr[t, v] * corr[u, w] + corr[t, w] * corr[u, v]) + (
            h[t, v] * corr[u, w] + h[t, w] * corr[u, v] + h[u, v] * corr[t, w] + h[u, w] * corr[t, v]) / s
    rows = fit.burden_heritability([result], table).set_index("TRAIT")
    assert np.allclose(rows.SE[["a", "b"]], np.sqrt([cov(0, 0, 0, 0), cov(1, 1, 1, 1)]), rtol=1e-4)
    row = r[(r.TRAIT1 == "a") & (r.TRAIT2 == "b")].iloc[0]
    assert np.isclose(row.SE, np.sqrt(cov(0, 1, 0, 1)), rtol=1e-4)
    index = [(0, 0), (1, 1), (0, 1)]
    whole = np.array([[cov(*x, *y) for y in index] for x in index])
    f = lambda x: x[2] / np.sqrt(x[0] * x[1])
    x = np.array([h[k] for k in index])
    slope = np.array([(f(x + e) - f(x - e)) / 2e-7 for e in np.eye(3) * 1e-7])
    assert np.isclose(row.RG, f(x)) and np.isclose(row.RG_SE, np.sqrt(slope @ whole @ slope), rtol=0.02)


def test_traits_are_read_in_parts_without_their_covariances(data, result, monkeypatch):
    monkeypatch.setattr(pairs, "MATRIX", 3)
    monkeypatch.setattr(pairs, "TRAITS", 3)
    tmp = data["tmp"]
    run_genes(geno=str(tmp / "g"), pheno=str(tmp / "y.tsv"), covar=str(tmp / "c.tsv"), annotations=str(tmp / "anno.txt"),
              masks=str(tmp / "masks.txt"), max_af=LIMITS, out=str(tmp / "many"), options=Options(threads=2), quiet=True)
    many = GeneStore(tmp / "many")
    for name in ("pair_products", "pair_coefficient", "variation", "skat_p"):
        here, there = many.array(name), result.array(name)
        assert np.allclose(here, there, rtol=1e-4, atol=1e-3, equal_nan=True)
    a, b = (fit.explained([s], max_af=[0.05]) for s in (many, result))
    assert np.allclose(np.einsum("ktt->kt", a.estimate), np.einsum("ktt->kt", b.estimate), rtol=1e-5)
    assert np.isnan(a.estimate[:, 0, 1]).all()


def test_outputs_by_chromosome_are_one_analysis(data, result):
    tmp = data["tmp"]
    lines = (tmp / "anno.txt").read_text().splitlines(keepends=True)
    for c in "12":
        on = lambda name: name != "absent" and (int(name[1:]) < GENES * EACH // 2) == (c == "1")
        (tmp / f"anno{c}.txt").write_text("".join(x for x in lines if on(x.split()[0])))
        run_genes(geno=str(tmp / "g"), pheno=str(tmp / "y.tsv"), covar=str(tmp / "c.tsv"), annotations=str(tmp / f"anno{c}.txt"),
                  masks=str(tmp / "masks.txt"), max_af=LIMITS, out=str(tmp / f"chr{c}"), options=Options(threads=1), quiet=True)
    stores = fit.open_stores([str(tmp / "chr@")])
    parts, whole = (fit.explained(s, max_af=[0.05], traits=["a", "b"]) for s in (stores, [result]))
    assert len(stores) == 2 and np.allclose(parts.estimate, whole.estimate, rtol=1e-6) and parts.sizes.sum() == whole.sizes.sum()
    with pytest.raises(CommandError, match="more than one of the outputs"):
        fit.open_stores([str(tmp / "chr1"), str(tmp / "chr1")])


def test_commands(data, result, capsys):
    tmp = data["tmp"]
    common = ["--geno", str(tmp / "g"), "--pheno", str(tmp / "y.tsv"), "--covar", str(tmp / "c.tsv"), "--annotations",
              str(tmp / "anno.txt"), "--masks", str(tmp / "masks.txt"), "--max-af", "0.05,0.01", "--trait", "a,case", "--quiet",
              "--threads", "2"]
    assert main(["sumstats", "binary", "genes", *common, "--out", str(tmp / "cli")]) in (0, None)
    again = GeneStore(tmp / "cli")
    assert again.manifest["keywords"] == ["binary", "genes"] and again.traits == ["a", "case"]
    for name in ("beta", "pair_products", "skat_p"):
        assert np.allclose(again.array(name), result.array(name)[[0, 3]], rtol=1e-4, atol=1e-5, equal_nan=True)
    assert main(["fit", "genes", "--sumstats", str(tmp / "cli.genes"), "--max-af", "0.05", "--mask", "lof", "--matrix", "--write-model", "--out",
                 str(tmp / "clifit"), "--quiet"]) in (0, None)
    table = pd.read_csv(tmp / "clifit.results.tsv", sep="\t")
    assert table.TRAIT.tolist() == ["a", "case"] and (table.MASK == "lof").all()
    rg = pd.read_csv(tmp / "clifit.rg.tsv", sep="\t")
    model = read_model(tmp / "clifit.model.npz")
    assert np.allclose(model.group_values("G_lof")[[0, 1, 0], [0, 1, 1]], [*table.H2, rg.GCOV[0]], rtol=1e-4)
    assert np.isclose(model.standard_errors()[model.index("G_lof_a_a")], table.SE_JACKKNIFE[0], rtol=1e-4)
    capsys.readouterr()
    assert main(["report", str(tmp / "clifit.model.npz")]) in (0, None) and "lof" in capsys.readouterr().out
    assert main(["fit", "genes", "--sumstats", str(tmp / "cli.genes"), "--mask", "none", "--out", str(tmp / "x"), "--quiet"]) == 2
    assert "none is not in --sumstats" in capsys.readouterr().err


def test_report(result, capsys):
    path = str(result.path)
    assert main(["report", path]) in (0, None)
    text = capsys.readouterr().out
    assert "rare variants by gene, aggregate statistics only" in text and "LoF, missense" in text and "women: genes" in text
    assert main(["report", path, "--json"]) in (0, None)
    d = json.loads(capsys.readouterr().out)
    frame = result.frame("a")
    assert np.isclose(d["top"]["a"][0]["P_GENE"], frame.P_GENE.min()) and len(d["top"]["a"]) == 10
    main(["report", path, "--release-check"])
    assert "sets of variants with fewer than" in capsys.readouterr().out


def test_input_errors(tmp_path):
    variants = pd.DataFrame({"CHR": ["1", "1"], "POS": [5, 9], "SNP": ["v0", "v1"]})
    for text, message in (("v0 A LoF\nv0 A missense\n", "two classes"), ("z A LoF\n", "none of its variants"), ("", "empty")):
        (tmp_path / "a.txt").write_text(text)
        with pytest.raises((TableError, pd.errors.EmptyDataError), match=None if text == "" else message):
            read_annotations(tmp_path / "a.txt", variants)
    for text, message in (("m LoF,other\n", "other"), ("m LoF\nm LoF\n", "twice"), ("m\n", "line 1"), ("\n", "no mask")):
        (tmp_path / "m.txt").write_text(text)
        with pytest.raises(TableError, match=message):
            read_masks(tmp_path / "m.txt", ("LoF",))
    assert read_masks(None, ("LoF", "x")) == {"LoF": ("LoF",), "x": ("x",)}


def test_combination_of_p_values():
    p = np.array([1e-200, 0.5, 0.2, np.nan, 1.0])
    assert np.allclose(combine(p, np.array([0, 0, 1, 1, 2]), 4), [2e-200, 0.2, 0.99, np.nan], equal_nan=True)
