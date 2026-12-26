"""summit.core.kinship: the related people found from the genotypes. Synthetic data only."""
from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

import gwas_helpers as H
from summit import gwascore
from summit.core import genotype, kinship
from summit.core.relatives import read_relatives
from summit.entrypoint import main


class Lines:
    def __init__(self):
        self.info_lines, self.warnings = [], []

    def info(self, text):
        self.info_lines.append(text)

    def warn(self, text):
        self.warnings.append(text)


def dense(search, X, people):
    """The kinship of some people with everyone from its definition, on the variants that both have: that given their ancestry, and KING-robust."""
    held = np.isfinite(X)
    x = np.where(held, X - 1.0, 0.0)
    e = -(search.ancestry.astype(float) @ search.effect[: X.shape[1]].T)               # the planes count A2
    pc, king = np.full((len(X),) * 2, np.nan), np.full((len(X),) * 2, np.nan)
    for a in people:
        both = held[a] & held
        used = both & (np.abs(e[a]) <= 0.98) & (np.abs(e) <= 0.98)
        pc[a] = np.sum(used * (x[a] - e[a]) * (x - e), 1) / np.sum(used * np.sqrt(np.maximum((1 - e[a] ** 2) * (1 - e ** 2), 0)), 1)
        het = np.minimum(np.sum(both & (x[a] == 0), 1), np.sum(both & (x == 0), 1))
        king[a] = 0.5 - np.sum(both * (x[a] - x) ** 2, 1) / (4.0 * het)
    return pc, king


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    d = H.families(tmp_path_factory.mktemp("kinship"), sibships=60, alone=300, m=9000, causal=10, seed=3, missing_rate=0.02,
                   chromosomes=tuple(range(1, 11)))
    d["true"] = np.argwhere(np.triu(d["S"]) > 0)
    return d


def _everyone(search, first=0, stop=None, least=-9.0, king=-9.0, threads=2):
    """The kernel without leaving a pair early."""
    c = search.common
    return gwascore.kinship_pairs(c.planes, c.missing, search.ancestry, search.effect, search.end, search.square, search.toward, search.norm,
                                  np.full(search.end.size, -9.0), least, king, first, c.people if stop is None else stop, threads)


def test_the_kernel_gives_the_kinship_of_the_definition(cohort):
    files, n = genotype.resolve_genotypes(cohort["prefix"]), len(cohort["X"])
    common = kinship.read_common(files, np.arange(n), 3, 2)
    maf = np.nanmean(cohort["X"], 0) / 2
    usable = (np.minimum(maf, 1 - maf) >= 0.1) & (np.isfinite(cohort["X"]).mean(0) >= 0.95)
    assert usable[common.chosen].all() and np.unique(common.chosen).size == common.chosen.size and common.chromosomes == 10
    assert 4 * kinship.CHUNK // 2 < common.chosen.size <= 3 * kinship.CHUNK and len(common.planes) == 3
    search = kinship.Search(common, 2)
    assert list(search.end) == [1, 2, 3]
    pc, king = dense(search, cohort["X"][:, common.chosen], range(100, 200))
    a, b, k, r = _everyone(search)
    assert a.size == n * (n - 1) // 2 and (a < b).all()
    here = (a >= 100) & (a < 200)
    np.testing.assert_allclose(k[here], pc[a[here], b[here]], atol=2e-5)
    np.testing.assert_allclose(r[here], king[a[here], b[here]], atol=1e-12)
    # some rows; both limits
    a, b, k, r = _everyone(search, 130, 200, 0.1, 0.12)
    i, j = np.nonzero(np.triu((pc >= 0.1) & (king >= 0.12), 1))
    held = (i >= 130) & (i < 200)
    np.testing.assert_array_equal(np.c_[a, b], np.c_[i, j][held])
    # what the stages use is the same quantity, but for missing calls
    x = np.where(np.isfinite(cohort["X"]), cohort["X"] - 1.0, 0.0)[:, common.chosen]
    e = -(search.ancestry.astype(float) @ search.effect[: common.chosen.size].T)
    for t, end in enumerate(search.end):
        used = slice(0, end * kinship.CHUNK)
        q, u = search.ancestry.astype(float), search.toward[t].astype(float)
        product = x[:, used] @ x[:, used].T - q @ u.T - u @ q.T
        np.testing.assert_allclose(product, (x - e)[:, used] @ (x - e)[:, used].T, atol=0.05)
        np.testing.assert_allclose(search.norm[t] ** 2, (1 - e[:, used] ** 2).sum(1), rtol=1e-4)
        np.testing.assert_array_equal(search.square[t], (x[:, used] ** 2).sum(1))


def test_the_standard_deviation_and_the_early_exit(cohort):
    files, alone = genotype.resolve_genotypes(cohort["prefix"]), np.flatnonzero(cohort["family"] >= 60)
    common = kinship.read_common(files, alone, 16, 2)
    search = kinship.Search(common, 2)
    assert search.components == 0
    k, sd = _everyone(search)[2], common.deviation(len(common.planes))
    assert k.std() == pytest.approx(sd, rel=0.04) and abs(k.mean()) < 0.5 * sd and np.sort(k)[int(0.999 * k.size)] == pytest.approx(3.09 * sd, rel=0.1)
    assert common.independent == pytest.approx(common.chosen.size, rel=0.15)
    assert [part.size for part in search.pairs(0.2, 0, alone.size)] == [0, 0, 0]
    # leaving pairs early loses none of the relatives
    everyone = kinship.Search(kinship.read_common(files, np.arange(len(cohort["X"])), 16, 2), 2)
    a, b, _ = everyone.pairs(0.1, 0, len(cohort["X"]))
    np.testing.assert_array_equal(np.c_[a, b], cohort["true"])
    # linked variants count less: each variant four times
    t = cohort["tmp"] / "linked"
    X = np.repeat(np.random.default_rng(2).binomial(2, np.random.default_rng(3).uniform(0.2, 0.5, 700), (400, 700)), 4, axis=1).astype(float)
    H.write_bed(t, X, chrom=np.sort(np.resize(np.arange(1, 11), 2800)))
    linked = kinship.read_common(genotype.resolve_genotypes(t), np.arange(400), 16, 2)
    assert linked.chosen.size == 2800 and linked.independent == pytest.approx(700, rel=0.1)


def test_variants_come_from_all_over_the_genome():
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"CHR": np.repeat(["1", "2"], [9000, 1000]), "POS": np.r_[np.sort(rng.integers(1, 10 ** 6, 8000)),
                          np.sort(rng.integers(10 ** 6, 10 ** 8, 1000)), np.sort(rng.integers(1, 10 ** 8, 1000))]})
    at = kinship._coordinate(table, np.arange(10000))
    assert at.min() == 0 and at.max() < 1 and (np.diff(at[:9000]) >= 0).all() and at[9000] == pytest.approx(0.5, abs=0.01)
    order, first, count = kinship._rounds(at, 256)
    assert np.array_equal(np.sort(order), np.arange(10000)) and count.sum() == 10000 and count.max() > 5000
    here = np.sort(at[order[first[:32]]])                                      # of the first 32 parts
    assert np.diff(here).max() < 3 / 32
    flat = kinship._coordinate(pd.DataFrame({"CHR": ["1"] * 10, "POS": [0] * 10}), np.arange(10))
    assert (np.diff(flat) > 0).all()


def _admixed(tmp, seed, sizes, relatives=20, m=12000, fst=0.15):
    """People of ancestry A, of B, with one parent of each, and of both in varying shares; then `relatives` pairs of half siblings among
    the last, and as many full siblings. The pairs of relatives are returned."""
    rng = np.random.default_rng(seed)
    ancestral = rng.uniform(0.1, 0.9, m)
    a = (1 - fst) / fst
    f = [np.clip(rng.beta(ancestral * a, (1 - ancestral) * a), 0.01, 0.99) for _ in range(2)]
    gamete = lambda share: rng.random(m) < np.where(rng.random(m) < share, f[0], f[1])
    people, pairs = [], []
    for share, count in zip(((1, 1), (0, 0), (1, 0)), sizes):
        people += [gamete(share[0]).astype(float) + gamete(share[1]) for _ in range(count)]
    people += [gamete(s).astype(float) + gamete(s) for s in rng.beta(2, 2, sizes[3])]
    child = lambda *parents: sum(np.where(rng.random(m) < 0.5, h[0], h[1]).astype(float) for h in parents)
    for k in range(2 * relatives):
        one, two, three = ((gamete(s), gamete(s)) for s in rng.beta(2, 2, 3))
        pairs.append((len(people), len(people) + 1))
        people += [child(one, two), child(one, two if k < relatives else three)]
    H.write_bed(tmp, np.array(people), chrom=np.sort(np.resize(np.arange(1, 11), m)))
    return pairs


def test_ancestry_is_not_taken_for_relatedness(tmp_path, monkeypatch):
    """KING-robust takes people with parents of two ancestries for relatives, and a genomic relationship matrix those of one ancestry."""
    pairs = _admixed(tmp_path / "g", 4, (120, 120, 50, 150))
    files, n = genotype.resolve_genotypes(tmp_path / "g"), 440 + 80
    search = kinship.Search(kinship.read_common(files, np.arange(n), 16, 2), 2)
    assert search.components == 1
    a, b, k, king = _everyone(search)
    related = np.isin(a * n + b, [x * n + y for x, y in pairs])
    mixed = (a >= 240) & (b < 290) & ~related
    sd = search.common.deviation(len(search.common.planes))
    assert king[mixed].mean() > 0.044 and abs(k[mixed].mean()) < 0.006
    assert abs(k[~related].mean()) < 0.002 and k[~related].std() < 1.3 * sd
    assert k[related][:20].mean() == pytest.approx(0.25, abs=0.015) and k[related][20:].mean() == pytest.approx(0.125, abs=0.015)
    a, b, _ = search.pairs(search.common.least(kinship.THIRD, n * n / 2), 0, n)
    assert list(zip(a, b)) == pairs
    # KING-robust holds when the components do not describe the ancestry of some people
    monkeypatch.setattr(kinship, "_ancestry", lambda common, threads: np.ones((common.people, 1)))
    few = np.arange(125)
    small = kinship.Search(kinship.read_common(files, few, 16, 2), 2)
    a, b, k, king = _everyone(small)
    assert k[a >= 120].min() > 0.05 and king[a >= 120].max() < 0.03
    assert small.pairs(small.common.least(kinship.THIRD, 125 * 62), 0, 125)[0].size == 0


def test_sibs_in_a_small_group_of_ancestry(tmp_path):
    """The genotypes expected of the people of a small group lean on their own."""
    rng, m = np.random.default_rng(8), 12000
    ancestral = rng.uniform(0.1, 0.9, m)
    f = [np.clip(rng.beta(ancestral * 5, (1 - ancestral) * 5), 0.02, 0.98) for _ in range(2)]
    gamete = lambda group: rng.random(m) < f[group]
    people = [gamete(0).astype(float) + gamete(0) for _ in range(300)] + [gamete(1).astype(float) + gamete(1) for _ in range(6)]
    for _ in range(3):
        parents = [(gamete(1), gamete(1)) for _ in range(2)]
        people += [sum(np.where(rng.random(m) < 0.5, *h).astype(float) for h in parents) for _ in range(2)]
    H.write_bed(tmp_path / "g", np.array(people), chrom=np.sort(np.resize(np.arange(1, 11), m)))
    search = kinship.Search(kinship.read_common(genotype.resolve_genotypes(tmp_path / "g"), np.arange(312), 16, 2), 2)
    assert search.components == 1
    a, b, k = search.pairs(search.common.least(kinship.THIRD, 312 * 156), 0, 312)
    assert list(zip(a, b)) == [(306, 307), (308, 309), (310, 311)]
    np.testing.assert_allclose(k, 0.25, atol=0.02)


def test_plink2_files_give_the_same_table(cohort):
    from test_gwas_pgen import write_pgen
    t = cohort["tmp"]
    write_pgen(t / "two", cohort["X"], genotype.read_samples(genotype.resolve_genotypes(cohort["prefix"]))[1])
    bim = pd.read_csv(f"{cohort['prefix']}.bim", sep="\t", header=None)
    pvar = pd.read_csv(t / "two.pvar", sep="\t", skiprows=1).assign(**{"#CHROM": bim[0], "POS": bim[3]})
    pvar.to_csv(t / "two.pvar", sep="\t", index=False)
    for name, geno in (("bed", cohort["prefix"]), ("pgen", t / "two")):
        kinship.run_find(str(geno), str(t / f"from_{name}"), threads=2, quiet=True)
    a, b = (pd.read_csv(t / f"from_{name}.relatives.tsv", sep="\t") for name in ("bed", "pgen"))
    assert len(a) == len(cohort["true"])
    pd.testing.assert_frame_equal(a[["IID1", "IID2", "KINSHIP"]], b[["IID1", "IID2", "KINSHIP"]])


def test_gxe_finds_them_once_for_its_contexts(cohort):
    t, geno = cohort["tmp"], str(cohort["prefix"])
    ok = lambda *argv: main([str(a) for a in argv]) in (0, None)
    table = pd.read_csv(t / "covar.tsv", sep=r"\s+")
    table[["FID", "IID", "age", "sex"]].to_csv(t / "contexts.tsv", sep="\t", index=False)
    common = ["--geno", geno, "--contexts", t / "contexts.tsv"]
    assert ok("ldscore", "gxe", *common, "--context", "age", "--nvecs", 10, "--seed", 1, "--memory-gib", 1, "--out", t / "gref")
    pd.read_csv(t / "pheno.tsv", sep=r"\s+")[["FID", "IID", "q1"]].to_csv(t / "q1.tsv", sep="\t", index=False)
    run = ["sumstats", "gxe", *common, "--context", "age", "--ldscores", t / "gref", "--pheno", t / "q1.tsv"]
    assert ok(*run, "--pairs", "auto", "--out", t / "grun") and (t / "grun.relatives.tsv").exists()
    assert not list(t.glob("gother*")) and ok(*run, "--out", t / "gother")


def test_pairs_auto_is_the_table_of_the_search(cohort, capsys):
    t, geno = cohort["tmp"], str(cohort["prefix"])
    ok = lambda *argv: main([str(a) for a in argv]) in (0, None)
    common = ["--geno", geno, "--pheno", t / "pheno.tsv", "--covar", t / "covar.tsv", "--quiet"]
    assert ok("relatives", "find", "--geno", geno, "--out", t / "once", "--quiet")
    for command, name in ((["sumstats"], "gwas"), (["pgs", "loco"], "pred")):
        assert ok(*command, *common, "--pairs", "auto", "--out", t / name)
        assert (t / f"{name}.relatives.tsv").read_bytes() == (t / "once.relatives.tsv").read_bytes()
    from summit.gwas.bundle import Bundle
    assert Bundle(t / "gwas.sumstats").relatives["pairs"] == len(cohort["true"])
    assert "close relative" not in (t / "gwas.log").read_text()
    assert not ok("sumstats", *common, "--pairs", "auto", "--part", "1/2", "--out", t / "parts")
    assert "to every part" in capsys.readouterr().err
    # the whole fit finds them once for its two steps
    assert ok("fit", "--geno", geno, "--pheno", t / "pheno.tsv", "--trait", "q1", "--covar", t / "covar.tsv", "--pairs", "auto", "--out",
              t / "one", "--quiet")
    assert (t / "one.relatives.tsv").exists() and not (t / "one.gwas.relatives.tsv").exists()
    assert Bundle(t / "one.gwas.sumstats").relatives["pairs"] == len(cohort["true"])
    assert "LD_REL_L2" in "".join(pd.read_csv(t / "one.ld.gw.ldscore.gz", sep=r"\s+", nrows=1).columns)


def test_the_look_at_some_people(cohort, monkeypatch):
    files, log = genotype.resolve_genotypes(cohort["prefix"]), Lines()
    everyone = np.arange(len(cohort["X"]))
    assert kinship.look(files, everyone, 2, log) == 300 and "300 of 600 people" in log.warnings[0]
    alone = np.flatnonzero(cohort["family"] >= 60)
    log = Lines()
    assert kinship.look(files, alone, 2, log) == 0 and not log.warnings and "no sign of relatives" in log.info_lines[0]
    # the warning depends on what the relatives add to the squared statistics: two siblings among 300 people, 2 x 0.25 / 300
    some, log = np.sort(np.r_[alone[:298], np.flatnonzero(cohort["family"] == 0)[:2]]), Lines()
    assert kinship.look(files, some, 2, log) == 2 and "2 of 300 people" in log.warnings[0]
    monkeypatch.setattr(kinship, "SHARED", 0.0025)
    log = Lines()
    assert kinship.look(files, some, 2, log) == 2 and not log.warnings and "too few or too distant" in log.info_lines[0]
    # nobody is listed: the commands go on without a table
    t = cohort["tmp"]
    fid, iid = genotype.read_samples(files)
    (t / "alone.txt").write_text("".join(f"{f} {i}\n" for f, i in zip(fid[alone], iid[alone])))
    assert kinship.run_find(str(cohort["prefix"]), str(t / "alone"), keep=str(t / "alone.txt"), least=0.1, threads=2,
                            quiet=True) == 0
    assert kinship.given(str(t / "alone.relatives.tsv"), str(cohort["prefix"]), str(t / "x")) is None
