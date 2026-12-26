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


def dense(X):
    """KING-robust kinship of every two people from its definition, on the variants that both have."""
    held, het, X0 = np.isfinite(X).astype(float), (X == 1).astype(float), np.nan_to_num(X)
    square = (X0 ** 2) @ held.T
    distance = square + square.T - 2.0 * X0 @ X0.T
    h = het @ held.T
    return 0.5 - distance / (4.0 * np.minimum(h, h.T))


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    d = H.families(tmp_path_factory.mktemp("kinship"), sibships=60, alone=300, m=9000, causal=10, seed=3, missing_rate=0.02,
                   chromosomes=tuple(range(1, 11)))
    d["true"] = np.argwhere(np.triu(d["S"]) > 0)
    return d


def test_the_kernel_gives_the_kinship_of_the_definition(cohort):
    files = genotype.resolve_genotypes(cohort["prefix"])
    n = len(cohort["X"])
    common = kinship.read_common(files, np.arange(n), 2, 2)
    maf = np.nanmean(cohort["X"], 0) / 2
    usable = np.flatnonzero((np.minimum(maf, 1 - maf) >= 0.1) & (np.isfinite(cohort["X"]).mean(0) >= 0.95))
    step = kinship._spread(9000)
    order = np.arange(9000) * step % 9000
    chosen = order[np.isin(order, usable)][:2 * kinship.CHUNK]
    assert common.variants == chosen.size and common.chromosomes == 10 and len(np.unique(order)) == 9000
    expected = dense(cohort["X"][:, chosen])
    everyone = np.full(2, -9.0)                                                # no pair is left early
    a, b, k = gwascore.kinship_pairs(common.planes, common.missing, common.het, everyone, -9.0, 0, n, 2)
    assert a.size == n * (n - 1) // 2 and (a < b).all()
    np.testing.assert_allclose(k, expected[a, b], atol=1e-12)
    # some rows, and people in any order
    a, b, k = gwascore.kinship_pairs(common.planes, common.missing, common.het, everyone, 0.1, 130, 300, 2)
    i, j = np.nonzero(np.triu(expected, 1) >= 0.1)
    held = (i >= 130) & (i < 300)
    np.testing.assert_array_equal(np.c_[a, b], np.c_[i, j][held])
    rows = np.random.default_rng(1).permutation(n)[:101]
    other = kinship.read_common(files, rows, 2, 3)
    a, b, k = gwascore.kinship_pairs(other.planes, other.missing, other.het, everyone, -9.0, 0, 101, 1)
    assert np.abs(k - expected[rows[a], rows[b]]).max() < 0.03                 # a few other variants pass among fewer people


def test_the_standard_deviation_and_the_early_exit(cohort):
    files, alone = genotype.resolve_genotypes(cohort["prefix"]), np.flatnonzero(cohort["family"] >= 60)
    common = kinship.read_common(files, alone, 8, 2)
    _, _, k = gwascore.kinship_pairs(common.planes, common.missing, common.het, np.full(len(common.planes), -9.0), -9.0, 0, alone.size, 2)
    sd = common.deviation(len(common.planes))
    upper = np.sort(k)[int(0.999 * k.size)]                                     # the smaller H lowers the kinship a little
    assert k.std() == pytest.approx(sd, rel=0.08) and -0.6 * sd < k.mean() < 0 and 2.6 * sd < upper < 3.2 * sd
    assert common.independent == pytest.approx(common.variants, rel=0.15)
    assert [part.size for part in common.pairs(0.2, 0, alone.size, 2)] == [0, 0, 0]
    # linked variants count less: each variant four times
    t = cohort["tmp"] / "linked"
    X = np.repeat(np.random.default_rng(2).binomial(2, np.random.default_rng(3).uniform(0.2, 0.5, 700), (400, 700)), 4, axis=1).astype(float)
    H.write_bed(t, X, chrom=np.sort(np.resize(np.arange(1, 11), 2800)))
    linked = kinship.read_common(genotype.resolve_genotypes(t), np.arange(400), 8, 2)
    assert linked.variants == 2800 and linked.independent == pytest.approx(700, rel=0.1)


def test_relatives_find_and_plink(cohort, capsys):
    t = cohort["tmp"]
    assert main(["relatives", "find", "--geno", str(cohort["prefix"]), "--out", str(t / "found"), "--threads", "2", "--quiet"]) == 0
    table = pd.read_csv(t / "found.relatives.tsv", sep="\t", dtype=str)
    assert list(table.columns) == ["FID1", "IID1", "FID2", "IID2", "KINSHIP"]
    fid, iid = genotype.read_samples(genotype.resolve_genotypes(cohort["prefix"]))
    found = read_relatives(t / "found.relatives.tsv", fid, iid)
    np.testing.assert_array_equal(np.c_[found.first, found.second], cohort["true"])
    np.testing.assert_allclose(found.relatedness, 0.5, atol=0.12)
    assert (t / "found.relatives.log").exists() and "of the first degree" in (t / "found.relatives.log").read_text()
    with pytest.raises(FileExistsError):
        main(["relatives", "find", "--geno", str(cohort["prefix"]), "--out", str(t / "found"), "--quiet"])
    plink = shutil.which("plink2")
    if plink is None:
        pytest.skip("plink2 is not here to compare with")
    subprocess.run([plink, "--bfile", str(cohort["prefix"]), "--maf", "0.1", "--geno", "0.05", "--make-king-table", "--king-table-filter",
                    "0.1", "--threads", "2", "--out", str(t / "plink")], check=True, capture_output=True)
    given = read_relatives(t / "plink.kin0", fid, iid)
    np.testing.assert_array_equal(np.c_[given.first, given.second], cohort["true"])
    np.testing.assert_allclose(found.relatedness, given.relatedness, atol=1e-4)


def test_plink2_files_give_the_same_table(cohort):
    from test_gwas_pgen import write_pgen
    t = cohort["tmp"]
    write_pgen(t / "two", cohort["X"], genotype.read_samples(genotype.resolve_genotypes(cohort["prefix"]))[1])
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


def test_the_look_at_some_people(cohort):
    files, log = genotype.resolve_genotypes(cohort["prefix"]), Lines()
    everyone = np.arange(len(cohort["X"]))
    assert kinship.look(files, everyone, 2, log) == 300 and "300 of 600 people" in log.warnings[0]
    alone = np.flatnonzero(cohort["family"] >= 60)
    log = Lines()
    assert kinship.look(files, alone, 2, log) == 0 and not log.warnings and "no close relatives" in log.info_lines[0]
    # nobody is listed: the commands go on without a table
    t = cohort["tmp"]
    fid, iid = genotype.read_samples(files)
    (t / "alone.txt").write_text("".join(f"{f} {i}\n" for f, i in zip(fid[alone], iid[alone])))
    assert kinship.run_find(str(cohort["prefix"]), str(t / "alone"), keep=str(t / "alone.txt"), least=0.1, threads=2,
                            quiet=True) == 0
    assert kinship.given(str(t / "alone.relatives.tsv"), str(cohort["prefix"]), str(t / "x")) is None
