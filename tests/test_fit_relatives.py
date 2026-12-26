"""summit fit on what summit sumstats stores for related people and for a whole-genome predictor. Synthetic data only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from summit.entrypoint import main
from summit.gwas.bundle import Bundle, frame_for_fit, stored_related

import gwas_helpers as H


def _ok(*argv):
    assert main([str(a) for a in argv]) in (0, None)


def _results(path):
    return pd.read_csv(f"{path}.results.tsv", sep="\t")


@pytest.fixture(scope="module")
def related(tmp_path_factory):
    d = H.families(tmp_path_factory.mktemp("fit_relatives"), sibships=300, alone=300, m=800, causal=800, seed=5, missing_rate=0.0)
    t = d["tmp"]
    common = ["--geno", d["prefix"], "--covar", t / "covar.tsv", "--quiet"]
    _ok("sumstats", *common, "--pheno", t / "pheno.tsv", "--pairs", t / "pairs.txt", "--out", t / "new")
    _ok("ldscore", *common, "--pairs", t / "pairs.txt", "--nvecs", "200", "--seed", "3", "--out", t / "ld")
    return d


def test_one_run_stores_what_five_commands_made(related):
    """--pairs of sumstats and ldscore, against the moments of the pairs computed and appended by the older commands."""
    t, geno = related["tmp"], related["prefix"]
    listed = ("--kinship-col", "KINSHIP", "--kinship-min", "0.0221", "--no-closure")
    _ok("--geno", geno, "--covar", t / "covar.tsv", "--relative-pairs", t / "pairs.txt", *listed, "--nvecs", "200", "--seed", "3",
        "--out", t / "old_ld", "--suppress")
    pd.testing.assert_frame_equal(*(pd.read_csv(t / f"{name}.gw.ldscore.gz", sep=r"\s+") for name in ("ld", "old_ld")))
    _ok("sumstats", "--geno", geno, "--covar", t / "covar.tsv", "--pheno", t / "pheno.tsv", "--text", "--out", t / "plain", "--quiet")
    _ok("sumstats", "relatives", "--geno", geno, "--covar", t / "covar.tsv", "--pheno", t / "pheno.tsv", "--trait", "q1,q2", "--pairs",
        t / "pairs.txt", *listed, "--cross", "--out", t / "rel")
    for name in ("q1", "q2"):
        source = next((t / "plain.sumstats" / "text").glob(f"{name}.tsv.*"))
        _ok("sumstats", "relatives", "--step", "append", "--sumstats", source, "--rel", str(t / "rel") + ".rel_m.tsv", "--trait", name,
            "--out", t / f"{name}.rel.txt.gz")
    _ok("sumstats", "relatives", "--step", "cross-m12", "--rel", str(t / "rel") + ".rel_m12.tsv", "--trait", "q1,q2", "--out", t / "m12.txt")
    bundle = t / "new.sumstats"
    c = Bundle(bundle).overlap("q1", "q2")[0]
    _ok("fit", "--sumstats", t / "q1.rel.txt.gz", t / "q2.rel.txt.gz", "--ldscores", t / "ld", "--rel-m12", t / "m12.txt",
        "--overlap-covariance-rg", c, "--out", t / "old_fit", "--quiet")
    _ok("fit", "--sumstats", f"{bundle}:q1", f"{bundle}:q2", "--ldscores", t / "ld", "--out", t / "new_fit", "--quiet")
    old, new = _results(t / "old_fit").iloc[0], _results(t / "new_fit").iloc[0]
    columns = [c for c in new.index if isinstance(new[c], float) and np.isfinite(new[c]) and c.startswith(("h2", "rg", "gcov"))]
    assert len(columns) >= 4
    for column in columns:
        np.testing.assert_allclose(new[column], old[column], rtol=0.02, atol=0.01, err_msg=column)
    kept = _fit_h2(t, t / "plain.sumstats", "kept")
    assert kept["q1"] > _fit_h2(t, bundle, "h2")["q1"] + 0.1              # what the family shares counts as heritability


def _fit_h2(t, bundle, name, ld="ld"):
    _ok("fit", "--sumstats", bundle, "--ldscores", t / ld, "--out", t / name, "--quiet")
    table = _results(t / name)
    column = next(c for c in table.columns if c.lower() in ("h2", "h2_total", "total_h2"))
    return dict(zip(table["phen"], table[column]))


def test_text_tables_and_ld_scores_that_leave_no_pairs_out(related, capsys):
    t = related["tmp"]
    common = ["--geno", related["prefix"], "--covar", t / "covar.tsv", "--quiet"]
    _ok("sumstats", *common, "--pheno", t / "pheno.tsv", "--trait", "q1", "--pairs", t / "pairs.txt", "--text", "--out", t / "text")
    _ok("ldscore", *common, "--nvecs", "200", "--seed", "3", "--out", t / "ld_all")
    table = next((t / "text.sumstats" / "text").glob("q1.tsv.*"))
    frame = pd.read_csv(table, sep="\t")
    factor = Bundle(t / "text.sumstats").relatives["inflation"]["q1"]
    assert np.allclose(frame.REL_F, factor) and np.allclose(frame.Z, frame.BETA / frame.SE, rtol=1e-4)
    _ok("fit", "--sumstats", table, "--ldscores", t / "ld", "--out", t / "from_text", "--quiet")
    found, h2 = _results(t / "from_text"), _fit_h2(t, t / "text.sumstats", "from_output")["q1"]
    column = next(c for c in found.columns if c.lower() in ("h2", "h2_total", "total_h2"))
    assert found[column][0] == pytest.approx(h2, rel=1e-3)
    assert "WARNING" not in (t / "from_output.log").read_text()
    assert _fit_h2(t, t / "text.sumstats", "all_pairs", "ld_all")["q1"] < h2 - 0.03
    assert "made again" not in (t / "all_pairs.log").read_text() and "WARNING" in (t / "all_pairs.log").read_text()


def test_a_matrix_of_traits_and_the_one_command_route(related):
    t = related["tmp"]
    _ok("fit", "--matrix", "--sumstats", t / "new.sumstats", "--trait", "q1,q2", "--write-model", "--ldscores", t / "ld", "--out",
        t / "matrix", "--quiet")
    _ok("fit", "--geno", related["prefix"], "--pheno", t / "pheno.tsv", "--covar", t / "covar.tsv", "--pairs", t / "pairs.txt", "--trait",
        "q1", "--out", t / "one", "--quiet")
    assert Bundle(t / "one.gwas.sumstats").relatives["pairs"] == Bundle(t / "new.sumstats").relatives["pairs"]
    assert _results(t / "one").shape[0] == 1


@pytest.fixture(scope="module")
def unrelated(tmp_path_factory):
    """3,000 people, 1,500 variants of ten chromosomes, ten traits: five of heritability 0.6 and five of 0.3, whose genetic
    correlation with the first five is 0.5. The noise of the two groups is correlated too."""
    t, rng = tmp_path_factory.mktemp("fit_loco"), np.random.default_rng(17)
    n, m, k = 3000, 1500, 5
    X = rng.binomial(2, rng.uniform(0.1, 0.5, m), (n, m)).astype(float)
    G = (X - X.mean(0)) / X.std(0)
    b = rng.normal(0, np.sqrt(0.6 / m), (m, k))
    other = 0.5 * b / np.sqrt(0.6) + np.sqrt(0.75) * rng.normal(0, np.sqrt(1 / m), (m, k))
    e = rng.normal(0, np.sqrt(0.4), (n, k))
    Y = np.column_stack([G @ b + e, G @ other * np.sqrt(0.3) + 0.5 * e + rng.normal(0, np.sqrt(0.6), (n, k))])
    H.write_bed(t / "g", X, chrom=np.sort(np.resize(np.arange(1, 11), m)))
    with open(t / "y.tsv", "w") as handle:
        handle.write("FID IID " + " ".join(f"{a}{j}" for a in "ab" for j in range(k)) + "\n")
        handle.writelines(f"fp{i} p{i} " + " ".join(map(repr, map(float, row))) + "\n" for i, row in enumerate(Y))
    common = ["--geno", t / "g", "--pheno", t / "y.tsv", "--quiet"]
    _ok("pgs", "loco", *common, "--out", t / "pred")
    _ok("sumstats", *common, "--loco", t / "pred", "--out", t / "gwas")
    _ok("ldscore", "--geno", t / "g", "--nvecs", "200", "--quiet", "--out", t / "ld")
    return t


def test_heritability_after_a_predictor(unrelated):
    t = unrelated
    plain, after = (_fit_h2(t, t / name, name.replace(".", "_")) for name in ("gwas.sumstats", "gwas.loco.sumstats"))
    for group, true in (("a", 0.6), ("b", 0.3)):
        x, y = (np.array([found[f"{group}{j}"] for j in range(5)]) for found in (plain, after))
        assert abs(y.mean() - true) < 0.045 and abs((y - x).mean()) < 0.03, (group, x, y)
    log = (t / "gwas_loco_sumstats.log").read_text()
    assert "[loco] [a0]" in log and "leave related pairs out" not in log and "[loco]" not in (t / "gwas_sumstats.log").read_text()
    # the moments: those of dense algebra, for one trait
    b, frame = Bundle(t / "gwas.loco.sumstats"), frame_for_fit(t / "gwas.loco.sumstats", "a0", True)
    left = 1.0 - np.array(b.predictor["traits"]["a0"]["variance_explained"])[frame.CHR.astype(int) - 1]
    raw = b.linear_frame("a0")
    n = raw.N - raw.COV_RANK - 1.0
    r2 = raw.Z ** 2 / (raw.Z ** 2 + n - 1.0)
    given = frame.BETA ** 2 / frame.SE ** 2 / (frame.BETA ** 2 / frame.SE ** 2 + n - 1.0)
    np.testing.assert_allclose(given, left * r2, rtol=1e-6)
    np.testing.assert_allclose(1 + n * given - 1 - frame.REL_M, 1 + left * (n * r2 - 1), rtol=1e-6)
    assert left.min() < 0.8


def test_genetic_correlation_after_a_predictor(unrelated):
    t = unrelated
    found = {}
    for name in ("gwas", "gwas.loco"):
        rows = [f"a{j}\tb{j}\t{t / name}.sumstats:a{j}\t{t / name}.sumstats:b{j}" for j in range(5)]
        (t / f"{name}.pairs.tsv").write_text("\n".join(["phen1\tphen2\tsumstats1\tsumstats2", *rows]) + "\n")
        _ok("fit", "--sumstats", t / f"{name}.pairs.tsv", "--ldscores", t / "ld", "--out", t / f"{name}.rg", "--quiet")
        found[name] = pd.read_csv(t / f"{name}.rg" / "manifest.results.tsv", sep="\t")
    column = next(c for c in found["gwas"].columns if c in ("rg", "rg_total", "total_rg"))
    plain, after = (found[name][column].to_numpy() for name in ("gwas", "gwas.loco"))
    assert abs(after.mean() - 0.5) < 0.06 and abs((after - plain).mean()) < 0.04, (plain, after)
    term = stored_related(f"{t}/gwas.loco.sumstats:a0", f"{t}/gwas.loco.sumstats:b0")
    b = Bundle(t / "gwas.loco.sumstats")
    left = np.load(b.path / "overlap_left.npy")
    assert left.shape == (11, 10, 10) and term.iloc[0] == left[0, 0, 5] - b.overlap("a0", "b0")[0] and term.max() < 0
    np.testing.assert_allclose(1.0 - left[:10, 0, 0], b.predictor["traits"]["a0"]["variance_explained"])
    # one pair alone reads the same terms
    _ok("fit", "--sumstats", *(f"{t}/gwas.loco.sumstats:{name}0" for name in "ab"), "--ldscores", t / "ld", "--out", t / "single", "--quiet")
    np.testing.assert_allclose(_results(t / "single")[column].iloc[0], after[0], rtol=1e-6)


def test_statistics_of_other_mixed_model_programs(unrelated, capsys):
    """The tests on the residuals of a chromosome in the formats of REGENIE and BOLT-LMM, for a trait in other units, against the same
    statistics in the output of summit sumstats, which says what the predictors explain."""
    t, b = unrelated, Bundle(unrelated / "gwas.loco.sumstats")
    y, units = pd.read_csv(t / "y.tsv", sep=" ").a0, 3.0
    frame = b.linear_frame("a0")
    X = pd.DataFrame({"CHROM": frame.CHR, "GENPOS": frame.POS, "ID": frame.SNP, "ALLELE0": frame.A2, "ALLELE1": frame.A1, "A1FREQ": frame.AF1,
                      "N": frame.N, "TEST": "ADD", "BETA": units * frame.BETA, "SE": units * frame.SE, "EXTRA": "NA"})
    pd.concat([X, X.assign(TEST="ADD-INT_SNP", SE=1.0)]).to_csv(t / "a0.regenie", sep=" ", index=False)
    X.drop(columns=["N", "TEST", "EXTRA"]).rename(columns={"ID": "SNP", "CHROM": "CHR", "GENPOS": "BP"}).assign(GENPOS=0.1).to_csv(
        t / "a0.bolt.gz", sep="\t", index=False)
    variance, true = units ** 2 * y.var(), _fit_h2(t, t / "gwas.loco.sumstats", "own")["a0"]
    left = 1.0 - np.array(b.predictor["traits"]["a0"]["variance_explained"])
    for name, more in (("regenie", []), ("bolt.gz", ["--n", len(y)])):
        _ok("sumstats", "mixed", "--sumstats", t / f"a0.{name}", "--variance", variance, *more, "--out", t / name, "--quiet")
        out = pd.read_csv(t / f"{name}.scaled.tsv.gz", sep="\t")
        assert len(out) == len(frame) and np.array_equal(out.BP, frame.POS)
        np.testing.assert_allclose(1.0 + out.REL_M.groupby(out.CHR).first().to_numpy(), left, rtol=0.01)
        assert next(iter(_fit_h2(t, t / f"{name}.scaled.tsv.gz", "of_" + name).values())) == pytest.approx(true, abs=0.004)
    unscaled = t / "a0.unscaled.tsv"
    X.rename(columns={"ALLELE1": "A1", "ALLELE0": "A2"}).to_csv(unscaled, sep="\t", index=False)
    assert next(iter(_fit_h2(t, unscaled, "unscaled").values())) > true + 0.03
    # genetic correlation: the term of the pair is part of the overlapping covariance that is estimated from the statistics (which these
    # variants without LD do not separate from the genetic part), and 0 when no one is in both samples
    pair = lambda name, *more: main([str(a) for a in ("fit", "--sumstats", t / "regenie.scaled.tsv.gz", f"{t}/gwas.sumstats:b0", "--ldscores",
                                                      t / "ld", "--out", t / name, "--quiet", *more)])
    assert pair("free") == 0 and pair("apart", "--overlap-covariance-rg", 0) == 0
    free, apart = _results(t / "free"), _results(t / "apart")
    column = next(c for c in free.columns if c in ("rg", "rg_total", "total_rg"))
    assert np.isfinite(free[column][0]) and apart.overlap_covariance[0] == 0 != free.overlap_covariance[0]
    root = np.sqrt(0.6 * 0.3)                                                # the same people were declared different: M / n times the covariance
    assert apart[column][0] == pytest.approx(0.5 + 1500 / 3000 * (0.5 * root + 0.2) / root, abs=0.35)
    capsys.readouterr()
    assert pair("fixed", "--overlap-covariance-rg", 0.3) != 0 and "--rel-m12, or leave out" in capsys.readouterr().err
    run = lambda *more: main([str(a) for a in ("sumstats", "mixed", "--sumstats", t / "a0.bolt.gz", "--out", t / "no", "--quiet", "--overwrite", *more)])
    assert run("--variance", 1.0, "--n", 3000) == 2 and "more than the trait's variance" in capsys.readouterr().err
    assert run("--variance", variance) == 2 and "--n" in capsys.readouterr().err
    X.drop(columns="A1FREQ").to_csv(t / "a0.bolt.gz", sep="\t", index=False)
    assert run("--variance", variance) == 2 and "A1FREQ" in capsys.readouterr().err
    assert not (t / "no.scaled.tsv.gz").exists()


@pytest.fixture(scope="module")
def families(tmp_path_factory):
    """900 pairs of sibs and 1,200 other people, with the traits of `unrelated`. Sibs share 0.2 of each trait's variance besides their
    genes, and that part of the traits of the two groups is correlated."""
    t, rng = tmp_path_factory.mktemp("fit_loco_families"), np.random.default_rng(23)
    pairs, alone, m, k = 900, 1200, 1500, 5
    n, freq = 2 * pairs + alone, rng.uniform(0.1, 0.5, m)
    parents = rng.binomial(1, freq, (pairs, 4, m))
    pick = lambda a: np.where(rng.random((pairs, m)) < 0.5, parents[:, a], parents[:, a + 1])
    X = np.concatenate([np.stack([pick(0) + pick(2), pick(0) + pick(2)], axis=1).reshape(2 * pairs, m),
                        rng.binomial(2, freq, (alone, m))]).astype(float)
    G = (X - X.mean(0)) / X.std(0)
    home = np.concatenate([np.repeat(np.arange(pairs), 2), pairs + np.arange(alone)])
    b = rng.normal(0, np.sqrt(0.5 / m), (m, k))
    other = 0.5 * b + np.sqrt(0.75) * rng.normal(0, np.sqrt(0.5 / m), (m, k))
    noise = lambda: np.sqrt(0.2) * rng.normal(size=(n, k))[home] + np.sqrt(0.3) * rng.normal(size=(n, k))
    e = noise()
    Y = np.column_stack([G @ b + e, G @ other + 0.6 * e + 0.8 * noise()])
    H.write_bed(t / "g", X, chrom=np.sort(np.resize(np.arange(1, 11), m)))
    with open(t / "y.tsv", "w") as handle:
        handle.write("FID IID " + " ".join(f"{a}{j}" for a in "ab" for j in range(k)) + "\n")
        handle.writelines(f"fp{i} p{i} " + " ".join(map(repr, map(float, row))) + "\n" for i, row in enumerate(Y))
    (t / "pairs.txt").write_text("FID1 IID1 FID2 IID2 KINSHIP\n" + "".join(
        f"fp{2 * i} p{2 * i} fp{2 * i + 1} p{2 * i + 1} 0.25\n" for i in range(pairs)))
    common = ["--geno", t / "g", "--pheno", t / "y.tsv", "--quiet", "--pairs", t / "pairs.txt"]
    _ok("pgs", "loco", *common, "--out", t / "pred")
    _ok("sumstats", *common, "--loco", t / "pred", "--text", "--out", t / "gwas")
    _ok("ldscore", "--geno", t / "g", "--nvecs", "200", "--quiet", "--pairs", t / "pairs.txt", "--out", t / "ld")
    return t


def test_heritability_and_correlation_after_a_predictor_with_relatives(families):
    t, found = families, {}
    for name in ("gwas", "gwas.loco"):
        h2 = _fit_h2(t, t / f"{name}.sumstats", "h2_" + name.replace(".", "_"))
        rows = [f"a{j}\tb{j}\t{t / name}.sumstats:a{j}\t{t / name}.sumstats:b{j}" for j in range(5)]
        (t / f"{name}.pairs.tsv").write_text("\n".join(["phen1\tphen2\tsumstats1\tsumstats2", *rows]) + "\n")
        _ok("fit", "--sumstats", t / f"{name}.pairs.tsv", "--ldscores", t / "ld", "--out", t / f"{name}.rg", "--quiet")
        rg = pd.read_csv(t / f"{name}.rg" / "manifest.results.tsv", sep="\t")
        found[name] = np.array(list(h2.values())), rg[next(c for c in rg if c in ("rg", "rg_total", "total_rg"))].to_numpy()
    (h2, rg), (h2_after, rg_after) = found["gwas"], found["gwas.loco"]
    assert abs(h2_after.mean() - 0.5) < 0.04 and abs((h2_after - h2).mean()) < 0.025, (h2, h2_after)
    assert abs(rg_after.mean() - 0.5) < 0.06 and abs((rg_after - rg).mean()) < 0.04, (rg, rg_after)
    # The noise is the variance that is left times the factor of the relatives, and without either the estimates are off
    b, frame = Bundle(t / "gwas.loco.sumstats"), frame_for_fit(t / "gwas.loco.sumstats", "a0", True)
    of, raw = b.predictor["traits"]["a0"]["related"], b.linear_frame("a0")
    noise, left = (np.array([of[c][key] for c in raw.CHR]) for key in ("inflation", "variance_left"))
    n = raw.N - raw.COV_RANK - 1.0
    r2 = noise * raw.Z ** 2 / (noise * raw.Z ** 2 + n - 1.0)
    given = frame.BETA ** 2 / frame.SE ** 2 / (frame.BETA ** 2 / frame.SE ** 2 + n - 1.0)
    np.testing.assert_allclose(given, left * r2, rtol=1e-6)
    np.testing.assert_allclose(frame.REL_M, noise * left - 1.0, rtol=1e-6)
    held = np.load(b.path / "overlap_left.npy")
    np.testing.assert_allclose(held[0, 0, 0], of["1"]["inflation"] * of["1"]["variance_left"], rtol=1e-9)
    assert np.abs(noise - 1.0).max() > 0.02
    # a table has what a fit needs
    text = next((t / "gwas.loco.sumstats" / "text").glob("a0.tsv*"))
    one = _fit_h2(t, text, "text")
    assert "subtracting the LD_REL columns" in (t / "text.log").read_text() and set(pd.read_csv(text, sep="\t").LOCO) == {"PAIRS"}
    np.testing.assert_allclose(next(iter(one.values())), h2_after[0], rtol=1e-4)


def test_readers_that_cannot_take_such_statistics_say_so(unrelated, related):
    with pytest.raises(ValueError, match="no longer show the heritability"):
        frame_for_fit(unrelated / "gwas.loco.sumstats", "a0")
    t, geno = related["tmp"], related["prefix"]
    assert main([str(a) for a in ("ldscore", "--geno", geno, "--pairs", t / "pairs.txt", "--ld-wind-kb", "100", "--out", t / "no",
                                  "--quiet")]) != 0
