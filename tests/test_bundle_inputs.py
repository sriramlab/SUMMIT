"""The heritability and genetic-correlation fits read a `summit sumstats` directory as PREFIX.sumstats:TRAIT and give
the same estimates as the equivalent text table. Synthetic data only."""
from __future__ import annotations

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
    for trait in ("q1", "b2"):
        b.linear_frame(trait).to_csv(tmp / f"{trait}.txt", sep="\t", index=False)
    return {"tmp": tmp, "bundle": out, "ld": str(tmp / "ld.gw.ldscore.gz")}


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
    t, p = data["tmp"], data["bundle"]
    _fit(["--rg", f"{p}:q1,{p}:b2", "--ldscores", data["ld"], "--out", str(t / "rg_dir"), "--write-jack"])
    _fit(["--rg", f"{t / 'q1.txt'},{t / 'b2.txt'}", "--ldscores", data["ld"], "--out", str(t / "rg_txt"),
          "--write-jack"])
    def total(name):
        line = [x for x in (t / f"{name}.log").read_text().splitlines() if "Total genetic correlation" in x][-1]
        return line.split("(rg):")[1]
    assert total("rg_dir") == total("rg_txt")


def test_directory_with_several_traits_needs_a_name(data):
    with pytest.raises(ValueError, match="name one as"):
        utils._read_csv_maybe_chr_split(str(data["bundle"]), sep=r"\s+", nrows=0)
    with pytest.raises(ValueError, match="has no trait"):
        utils._read_csv_maybe_chr_split(f"{data['bundle']}:nope", sep=r"\s+", nrows=0)
