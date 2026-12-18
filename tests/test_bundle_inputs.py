"""The heritability and genetic-correlation fits read a `summit sumstats` directory as PREFIX.sumstats:TRAIT and give
the same estimates as the equivalent text table. Synthetic data only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from summit.entrypoint import main
from summit.gwas.bundle import Bundle, parse_trait_spec
from summit.gwas.run import run_sumstats
from summit import utils

import gwas_helpers as H


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bundle_inputs")
    d = H.synthetic(tmp, n=600, m=300, seed=11)
    out = run_sumstats(geno=str(d["prefix"]), pheno=str(tmp / "pheno.tsv"), covar=str(tmp / "covar.tsv"),
                       out=str(tmp / "gw"), binary=True, quiet=True)
    assert main(["--geno", str(d["prefix"]), "--out", str(tmp / "ld"), "--nvecs", "10", "--seed", "1",
                 "--suppress"]) in (0, None)
    b = Bundle(out)
    for trait in ("q1", "b2", "q3"):
        b.linear_frame(trait).to_csv(tmp / f"{trait}.txt", sep="\t", index=False)
    return {"tmp": tmp, "bundle": out, "ld": str(tmp / "ld.gw.ldscore.gz"), "synthetic": d}


def _fit(argv):
    assert main([*argv, "--suppress"]) in (0, None)


def test_trait_specs_resolve(data):
    path = data["bundle"]
    assert parse_trait_spec(f"{path}:b2") == (path, "b2")
    assert parse_trait_spec(f"{str(path)[:-len('.sumstats')]}:b2") == (path, "b2")
    assert parse_trait_spec(str(path)) == (path, None)
    assert parse_trait_spec(str(data["tmp"] / "q1.txt")) is None
    assert utils._parse_sumdir(str(path)) == [f"{path}:{t}" for t in Bundle(path).traits]
    assert utils._phen_name_from_path(f"{path}:b2") == "b2"


def test_h2_from_directory_equals_text(data):
    t = data["tmp"]
    _fit(["--h2", f"{data['bundle']}:q1", "--ldscores", data["ld"], "--out", str(t / "h2_dir")])
    _fit(["--h2", str(t / "q1.txt"), "--ldscores", data["ld"], "--out", str(t / "h2_txt")])
    a = pd.read_csv(t / "h2_dir.results.tsv", sep="\t")
    b = pd.read_csv(t / "h2_txt.results.tsv", sep="\t")
    assert a["phen"].tolist() == ["q1"]
    pd.testing.assert_frame_equal(a.drop(columns="phen"), b.drop(columns="phen"), rtol=1e-9)


def test_h2_over_every_trait(data):
    t = data["tmp"]
    _fit(["--h2", str(data["bundle"]), "--ldscores", data["ld"], "--out", str(t / "h2_all")])
    a = pd.read_csv(t / "h2_all.results.tsv", sep="\t")
    assert a["phen"].tolist() == Bundle(data["bundle"]).traits


def test_rg_from_directory_equals_text(data):
    """Both traits from one summit sumstats output: rg uses the stored overlapping covariance, so the text route
    gives the same result when it is handed that value."""
    t, p = data["tmp"], data["bundle"]
    c = Bundle(p).overlap("q1", "b2")[0]
    _fit(["--rg", f"{p}:q1,{p}:b2", "--ldscores", data["ld"], "--out", str(t / "rg_dir"), "--write-jack"])
    _fit(["--rg", f"{t / 'q1.txt'},{t / 'b2.txt'}", "--ldscores", data["ld"], "--out", str(t / "rg_txt"),
          "--write-jack", "--overlap-covariance-rg", repr(c)])
    def total(name):
        line = [x for x in (t / f"{name}.log").read_text().splitlines() if "Total genetic correlation" in x][-1]
        return line.split("(rg):")[1]
    assert total("rg_dir") == total("rg_txt")


def test_directory_with_several_traits_needs_a_name(data):
    with pytest.raises(ValueError, match="name one as"):
        utils._read_csv_maybe_chr_split(str(data["bundle"]), sep=r"\s+", nrows=0)
    with pytest.raises(ValueError, match="has no trait"):
        utils._read_csv_maybe_chr_split(f"{data['bundle']}:nope", sep=r"\s+", nrows=0)


def _oracle_overlap(d, i, j):
    use, Y = H.analysis_people(d)
    res = []
    for t in (i, j):
        s = use & np.isfinite(Y[:, t])
        Z = np.column_stack([np.ones(s.sum()), d["covar"][s]])
        r = np.zeros(len(s))
        r[s] = Y[s, t] - Z @ np.linalg.lstsq(Z, Y[s, t], rcond=None)[0]
        res.append(r)
    c = res[0] @ res[1] / np.sqrt((res[0] @ res[0]) * (res[1] @ res[1]))
    both = use & np.isfinite(Y[:, i]) & np.isfinite(Y[:, j])
    return c, int(both.sum()), use, Y


def _total_rg(path):
    return [x for x in path.read_text().splitlines() if "Total genetic correlation" in x][-1].split("(rg):")[1]


@pytest.mark.parametrize("pair", [("q1", "b2"), ("q1", "q3")])
def test_stored_overlap_is_the_phenotype_overlap(data, pair):
    """The overlapping covariance stored for each pair equals the value from the phenotypes, and rg from the stored
    value equals rg with the phenotype and covariate files (the default mode of summit --rg)."""
    t, p, d = data["tmp"], data["bundle"], data["synthetic"]
    b = Bundle(p)
    i, j = (d["names"].index(x) for x in pair)
    c, n, use, Y = _oracle_overlap(d, i, j)
    stored = b.overlap(*pair)
    assert stored[1] == n
    assert abs(stored[0] - c) < 1e-10
    tag = "_".join(pair)
    _fit(["--rg", f"{p}:{pair[0]},{p}:{pair[1]}", "--ldscores", data["ld"], "--out", str(t / f"ov_auto_{tag}")])
    log = (t / f"ov_auto_{tag}.log").read_text()
    assert "stored by summit sumstats" in log and "summary-only estimation skipped" in log
    _fit(["--rg", f"{p}:{pair[0]},{p}:{pair[1]}", "--ldscores", data["ld"], "--overlap-covariance-rg",
          repr(stored[0]), "--out", str(t / f"ov_given_{tag}")])
    assert _total_rg(t / f"ov_auto_{tag}.log") == _total_rg(t / f"ov_given_{tag}.log")
    # the phenotype-file route: each trait's analysed people, with the GWAS covariates
    fam = pd.read_csv(str(d["prefix"]) + ".fam", sep=r"\s+", header=None, dtype=str)
    files = []
    for name, k in zip(pair, (i, j)):
        s = use & np.isfinite(Y[:, k])
        frame = pd.DataFrame({"FID": fam[0][s].to_numpy(), "IID": fam[1][s].to_numpy(), "PHENO": Y[s, k]})
        frame.to_csv(t / f"ov_{name}.pheno", sep="\t", index=False)
        files.append(str(t / f"ov_{name}.pheno"))
    cov = pd.DataFrame(d["covar"][use], columns=[f"c{k}" for k in range(d["covar"].shape[1])])
    cov.insert(0, "IID", fam[1][use].to_numpy())
    cov.insert(0, "FID", fam[0][use].to_numpy())
    cov.to_csv(t / "ov.covar", sep="\t", index=False)
    _fit(["--rg", f"{t / (pair[0] + '.txt')},{t / (pair[1] + '.txt')}", "--ldscores", data["ld"],
          "--pheno-rg", ",".join(files), "--pheno-rg-cov", f"{t / 'ov.covar'},{t / 'ov.covar'}",
          "--out", str(t / f"ov_pheno_{tag}")])
    plog = (t / f"ov_pheno_{tag}.log").read_text()
    assert f"c={stored[0]:.6g}" in plog and f"from {n} overlapping samples" in plog
    assert _total_rg(t / f"ov_auto_{tag}.log") == _total_rg(t / f"ov_pheno_{tag}.log")


def test_overlap_reader_takes_plink2_headers_and_text_ids(data, tmp_path):
    """--pheno-rg files whose header is '#FID IID ...' keep their first person, and IDs such as '007' stay text."""
    from summit.inference.sumcore import Sumcore

    path = tmp_path / "p.tsv"
    path.write_text("#FID\tIID\tPHENO\n007\t007\t1.5\n8\t8\t2.5\n# a comment line\n9\t9\tNA\n")
    frame, info = Sumcore._read_overlap_phenotype_file(str(path), Sumcore._parse_missing_tokens(None))
    assert info["n_raw"] == 3 and info["n_used"] == 2
    assert frame["IID"].tolist() == ["007", "8"]
    cov = tmp_path / "c.tsv"
    cov.write_text("#FID IID age\n007 007 40\n8 8 50\n")
    frame, info = Sumcore._read_overlap_covariate_file(str(cov), Sumcore._parse_missing_tokens(None))
    assert info["n_used"] == 2 and frame["FID"].tolist() == ["007", "8"]
