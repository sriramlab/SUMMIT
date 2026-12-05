"""Input checks and option handling: sample-size column, PLINK 2 allele columns, covariate duplicates, .bed size,
blank .fam lines, jackknife replicates without a solution, --h2-batch-fast refusals and the class GRM cache."""
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from bed_reader import to_bed

from summit.inference.rgcore import _replicate_totals
from summit.ldscore.genotype_source import check_bed_size
from summit.ldscore.gw_ldscore import read_cov
from summit.sumstats.sumstats import Sumstats


def _summit(*args, cwd):
    return subprocess.run([sys.executable, "-m", "summit", *args], cwd=cwd, capture_output=True, text=True)


def _write_bed(prefix, G, chrom):
    n, m = G.shape
    ids = [f"s{i}" for i in range(n)]
    to_bed(f"{prefix}.bed", G.astype(np.float32), properties=dict(
        fid=ids, iid=ids, sid=[f"rs{j}" for j in range(m)], chromosome=[str(c) for c in chrom],
        bp_position=np.arange(1, m + 1) * 1000, allele_1=["A"] * m, allele_2=["G"] * m))
    return ids


def test_sumstats_without_a_sample_size_column_are_refused(tmp_path):
    # BOLT-LMM layout: no N column; its fourth column (GENPOS) must not be taken as N
    path = tmp_path / "bolt.tsv"
    pd.DataFrame({"SNP": ["rs1", "rs2"], "CHR": [1, 1], "BP": [10, 20], "GENPOS": [0.1, 0.2], "ALLELE1": ["A", "C"],
                  "ALLELE0": ["G", "T"], "A1FREQ": [0.3, 0.4], "BETA": [0.01, -0.02], "SE": [0.01, 0.01]}
                 ).to_csv(path, sep="\t", index=False)
    with pytest.raises(RuntimeError, match="N or OBS_CT"):
        Sumstats.from_file(str(path), name="bolt")


def test_plink2_glm_a2_is_the_other_of_ref_and_alt(tmp_path):
    path = tmp_path / "glm.tsv"
    pd.DataFrame({"#CHROM": [1, 1, 1], "POS": [10, 20, 30], "ID": ["rs1", "rs2", "rs3"], "REF": ["G", "C", "T"],
                  "ALT": ["A", "T", "G"], "A1": ["A", "C", "G"], "OBS_CT": [1000] * 3,
                  "BETA": [0.01, -0.02, 0.03], "SE": [0.01] * 3}).to_csv(path, sep="\t", index=False)
    ss = Sumstats.from_file(str(path), name="glm", require_alleles=True)
    order = np.argsort(ss.snps)
    assert list(np.asarray(ss.a1)[order]) == ["A", "C", "G"]
    assert list(np.asarray(ss.a2)[order]) == ["G", "T", "T"]


def test_genome_wide_covariates_refuse_duplicate_people(tmp_path):
    ids = _write_bed(str(tmp_path / "g"), np.random.default_rng(0).binomial(2, 0.3, (6, 4)), [1] * 4)
    cov = pd.DataFrame({"FID": ids + [ids[1]], "IID": ids + [ids[1]], "c": np.arange(7.0)})
    cov.to_csv(tmp_path / "cov.txt", sep=" ", index=False)
    with pytest.raises(ValueError, match="duplicate FID/IID"):
        read_cov(str(tmp_path / "cov.txt"), str(tmp_path / "g.fam"))


def test_bed_size_must_match_fam_and_bim(tmp_path):
    prefix = str(tmp_path / "g")
    _write_bed(prefix, np.random.default_rng(1).binomial(2, 0.3, (7, 5)), [1] * 5)
    check_bed_size(prefix + ".bed", 7, 5)
    with pytest.raises(ValueError, match="do not belong together"):
        check_bed_size(prefix + ".bed", 3, 5)
    with pytest.raises(ValueError, match="do not belong together"):
        check_bed_size(prefix + ".bed", 7, 6)


def test_blank_fam_line_does_not_change_windowed_ld_scores(tmp_path):
    rng = np.random.default_rng(2)
    G = rng.binomial(2, rng.uniform(0.1, 0.5, 30)[None, :], (103, 30)).astype(float)
    out = {}
    for name in ("plain", "blank"):
        d = tmp_path / name
        d.mkdir()
        _write_bed(str(d / "g"), G, [1] * 30)
        if name == "blank":
            with open(d / "g.fam", "a") as fh:
                fh.write("\n")
        r = _summit("--geno", str(d / "g.bed"), "--ld-wind-kb", "10", "--out", str(d / "w"), cwd=d)
        assert r.returncode == 0, r.stderr[-2000:]
        out[name] = pd.read_csv(next(d.glob("w*.ldscore.gz")), sep="\t")
    pd.testing.assert_frame_equal(out["plain"], out["blank"])


def test_replicate_totals_of_failed_replicates_are_nan():
    tot = _replicate_totals(np.array([[np.nan, np.nan], [1.0, np.nan], [1.0, 2.0]]))
    assert np.isnan(tot[0]) and tot[1] == 1.0 and tot[2] == 3.0


def _partitioned_setting(tmp_path, N=300, M=150):
    """Three chromosomes, exact LD scores of a base annotation (all SNPs) and of 10 SNPs on chromosome 3."""
    rng = np.random.default_rng(4)
    G = rng.binomial(2, rng.uniform(0.1, 0.5, M)[None, :], (N, M)).astype(float)
    X = (G - G.mean(0)) / G.std(0, ddof=1)
    chrom = np.repeat([1, 2, 3], M // 3)
    tiny = np.zeros(M, int)
    tiny[-10:] = 1
    R2 = (X.T @ X / (N - 1)) ** 2
    meta = pd.DataFrame({"CHR": chrom, "SNP": [f"rs{j}" for j in range(M)], "BP": np.arange(1, M + 1) * 1000})
    ld = meta.assign(L2_base=R2.sum(1) - M / (N - 1), L2_tiny=R2[:, tiny == 1].sum(1) - 10 / (N - 1))
    ld.to_csv(tmp_path / "p.gw.ldscore.gz", sep="\t", index=False, float_format="%.12g")
    meta.assign(base=1, tiny=tiny).to_csv(tmp_path / "annot.tsv", sep="\t", index=False)
    y = X @ rng.normal(0, np.sqrt(0.5 / M), M) + rng.normal(0, np.sqrt(0.5), N)
    r = X.T @ (y - y.mean()) / np.sqrt((N - 1) * ((y - y.mean()) ** 2).sum())
    (tmp_path / "ss").mkdir()
    pd.DataFrame({"SNP": meta.SNP, "A1": "A", "A2": "G", "N": N, "BETA": r, "SE": np.sqrt((1 - r ** 2) / (N - 2))}
                 ).to_csv(tmp_path / "ss" / "t.tsv", sep="\t", index=False, float_format="%.15g")


def test_total_h2_skips_replicates_without_a_solution(tmp_path):
    """Deleting chromosome 3 leaves the tiny annotation empty, so that replicate has no solution. The base annotation
    covers every SNP, so its h2 is the total h2 in every replicate, and their estimates and SEs must agree."""
    _partitioned_setting(tmp_path)
    r = _summit("--h2", str(tmp_path / "ss"), "--ldscores", str(tmp_path / "p.gw.ldscore.gz"), "--annot",
                str(tmp_path / "annot.tsv"), "--njack", "chr", "--out", str(tmp_path / "h"), cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    t = pd.read_csv(tmp_path / "h.results.tsv", sep="\t").iloc[0]
    assert np.isfinite(t["h2_se"])
    assert t["h2"] == pytest.approx(t["h2bin_0"], rel=1e-6)
    assert t["h2_se"] == pytest.approx(t["h2bin_se_0"], rel=1e-6)


def test_batch_fast_refuses_long_range_and_jackknife_traces(tmp_path):
    _partitioned_setting(tmp_path)
    for flag in ("--long-range-se", "--jk-traces"):
        r = _summit("--h2", str(tmp_path / "ss"), "--ldscores", str(tmp_path / "p.gw.ldscore.gz"), "--annot",
                    str(tmp_path / "annot.tsv"), "--h2-batch-fast", "--njack", "chr", flag, str(tmp_path / "missing"),
                    "--out", str(tmp_path / "f"), cwd=tmp_path)
        assert r.returncode != 0
        assert "not available with --h2-batch-fast" in r.stdout + r.stderr + (tmp_path / "f.log").read_text()


def test_class_grm_cache_is_rebuilt_for_other_genotypes(tmp_path):
    from summit.relatives.direct import Layout, class_grms
    rng = np.random.default_rng(5)
    N, M = 40, 60
    ids = _write_bed(str(tmp_path / "g1"), rng.binomial(2, 0.3, (N, M)), [1] * M)
    _write_bed(str(tmp_path / "g2"), rng.binomial(2, 0.5, (N, M)), [1] * M)
    fam = np.repeat(np.arange(N // 2), 2).astype(str)
    lay = Layout(pd.DataFrame({"IID": ids, "SIBSHIP": fam, "FAMILY": fam}))
    cls = np.zeros(M, int)
    quiet = lambda *a: None
    class_grms(str(tmp_path / "g1"), lay, cls, ["all"], str(tmp_path / "grm"), log=quiet)
    reused, _ = class_grms(str(tmp_path / "g2"), lay, cls, ["all"], str(tmp_path / "grm"), log=quiet)
    fresh, _ = class_grms(str(tmp_path / "g2"), lay, cls, ["all"], str(tmp_path / "grm_fresh"), log=quiet)
    np.testing.assert_array_equal(np.asarray(reused[0]), np.asarray(fresh[0]))


def test_clean_panels_into_an_existing_reference_keeps_its_log(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "manifest.json").write_text("{}")
    (out / "clean-panels.log").write_text("the earlier run\n")
    r = _summit("admixed-ld", "clean-panels", "--ref", str(tmp_path / "ref"), "--panel", str(tmp_path / "p"),
                "--names", "A", "--out", str(out), cwd=tmp_path)
    assert r.returncode != 0
    assert "already holds a reference" in r.stdout + r.stderr
    assert (out / "clean-panels.log").read_text() == "the earlier run\n"
