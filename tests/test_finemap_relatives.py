"""Fine-mapping with related people, and with the statistics of a GWAS after a whole-genome predictor. Simulated data only."""
import json

import numpy as np
import pandas as pd
import pytest

from summit.core import io as core_io
from summit.core import loco as core_loco
from summit.core.genotype import read_fam
from summit.entrypoint import main
from summit.gwas import bundle as bundle_mod

import gwas_helpers as H

EFFECT = {30: 0.35, 170: -0.30}                                           # variants of chromosome 1, in standard deviations of y


def summit(*argv):
    assert main([str(a) for a in argv]) == 0


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = H.families(tmp_path_factory.mktemp("finemap_relatives"), sibships=300, alone=300, m=600, causal=400, missing_rate=0.0,
                   chromosomes=(1, 2), seed=8)
    t, X, rng = d["tmp"], d["X"], np.random.default_rng(2)
    std = (X - X.mean(0)) / X.std(0)
    other = std[:, 300:] @ rng.normal(0, 1, 300)
    other *= np.sqrt(0.5) / other.std()                                   # chromosome 2 explains half of the trait
    y = std[:, list(EFFECT)] @ list(EFFECT.values()) + other
    y += rng.normal(0, np.sqrt(1 - y.var()), len(y))
    who = [f"p{i}" for i in range(len(y))]
    pd.DataFrame({"FID": [f"f{w}" for w in who], "IID": who, "y": y}).to_csv(t / "y.tsv", sep="\t", index=False)
    fid, iid = read_fam(d["prefix"].with_suffix(".fam"))
    with core_io.staged_directory(core_loco.store_path(t / "pred")) as stage:
        out = core_loco.create_scores(stage, 1, 2, len(y))
        out[0, 0], out[0, 1] = 0.0, other + rng.normal(0, 0.2, len(y))
        core_loco.finish_store(stage, out, [{"name": "y"}], ("1", "2"), fid, iid)
    cohort = ("--geno", d["prefix"], "--pheno", t / "y.tsv", "--pairs", t / "pairs.txt", "--quiet")
    summit("ldmatrix", *cohort, "--region", "1:1-30000", "--out", t / "region")
    summit("sumstats", *cohort, "--out", t / "gwas")
    summit("sumstats", *cohort[:4], "--loco", t / "pred", "--quiet", "--out", t / "after")
    return d


def _fit(d, name, *more):
    summit("finemap", "--ld", d["tmp"] / "region", *more, "--out", d["tmp"] / name, "--quiet")
    return (pd.read_csv(d["tmp"] / f"{name}.pip.tsv", sep="\t").set_index("SNP"),
            json.loads((d["tmp"] / f"{name}.finemap.json").read_text())["traits"][0])


def test_the_statistics_beside_the_matrix_are_those_of_the_gwas(data):
    t = data["tmp"]
    own = pd.read_csv(t / "region.z.tsv", sep="\t").set_index("SNP")
    b = bundle_mod.Bundle(t / "gwas.sumstats")
    gwas = b.linear_frame("y").set_index("SNP").loc[own.index]
    np.testing.assert_allclose(own.Z, gwas.Z, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(own.SE, gwas.SE, rtol=1e-4)
    info = json.loads((t / "region.matrix.json").read_text())["relatives"]
    assert info["inflation"]["y"] == pytest.approx(b.relatives["inflation"]["y"], rel=1e-9) and info["inflation"]["y"] > 1.1


def test_effects_and_their_precision(data):
    (own, record), (given, _), (after, loco) = (_fit(data, *run) for run in (
        ("own",), ("given", "--sumstats", data["tmp"] / "gwas.sumstats"), ("loco", "--sumstats", data["tmp"] / "after.loco.sumstats")))
    np.testing.assert_allclose(own.PIP, given.PIP, atol=1e-3)
    factor = bundle_mod.Bundle(data["tmp"] / "gwas.sumstats").relatives["inflation"]["y"]
    assert record["noise_factor"] == pytest.approx(factor) and "variance_left" not in record
    assert loco["variance_left"] < 0.65 and "noise_factor" not in loco
    scale = data["X"].std(0)
    for table in (own, after):
        assert (table.PIP > 0.9).sum() == 2
        for j, effect in EFFECT.items():
            row = table.loc[f"v{j}"]
            assert row.PIP > 0.99 and abs(row.EFFECT - effect) < 4 * row.EFFECT_SD
            assert row.BETA == pytest.approx(row.EFFECT / scale[j], rel=0.06)       # the trait has a variance near 1
    lead = [f"v{j}" for j in EFFECT]
    n = len(data["Y"])
    np.testing.assert_allclose(own.EFFECT_SD[lead], np.sqrt(factor * record["residual_variance"] / n), rtol=0.05)
    np.testing.assert_allclose(after.EFFECT_SD[lead], np.sqrt(loco["variance_left"] * loco["residual_variance"] / n), rtol=0.05)


def test_messages(data, capsys):
    assert main(["ldmatrix", "--geno", str(data["prefix"]), "--region", "1:1-30000", "--pairs", "x", "--out",
                 str(data["tmp"] / "none")]) == 2
    assert "--pheno" in capsys.readouterr().err
