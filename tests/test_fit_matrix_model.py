"""summit fit --matrix --write-model: the joint genetic covariance matrix of several traits as one model file."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gwas_helpers import write_bed
from summit.core.functions import compile_function, evaluate
from summit.core.model import read_model
from summit.entrypoint import main


@pytest.fixture(scope="module")
def fits(tmp_path_factory):
    t = tmp_path_factory.mktemp("matrix")
    rng = np.random.default_rng(1)
    n, m = 900, 1200
    X = rng.binomial(2, rng.uniform(0.1, 0.5, m), size=(n, m)).astype(float)
    write_bed(t / "g", X)
    Z = (X - X.mean(0)) / X.std(0)
    effects = rng.normal(size=(m, 2)) / np.sqrt(m)
    a = Z @ effects[:, 0]
    traits = pd.DataFrame({"FID": [f"fp{i}" for i in range(n)], "IID": [f"p{i}" for i in range(n)],
                           "a": a + 0.7 * rng.normal(size=n), "b": 3 * a + rng.normal(size=n),
                           "c": 0.5 * a + Z @ effects[:, 1] + rng.normal(size=n)})
    traits.to_csv(t / "p.tsv", sep="\t", index=False)
    with open(t / "annot.txt", "w") as handle:
        handle.write("low high\n" + "".join(f"{int(k % 3 == 0)} {int(k % 3 > 0)}\n" for k in range(m)))
    ok = lambda tokens: main([str(x) for x in tokens]) in (0, None)
    assert ok(["sumstats", "--geno", t / "g", "--pheno", t / "p.tsv", "--out", t / "gw", "--quiet"])
    assert ok(["ldscore", "--geno", t / "g", "--out", t / "ld", "--nvecs", 50, "--seed", 1, "--quiet"])
    assert ok(["ldscore", "--geno", t / "g", "--annot", t / "annot.txt", "--out", t / "ld2", "--nvecs", 50, "--seed", 1,
               "--quiet"])
    fit = lambda *extra, ld="ld", out="m": ok(["fit", "--matrix", "--sumstats", t / "gw.sumstats", "--ldscores", t / ld,
                                              "--njack", 20, "--out", t / out, "--quiet", *extra])
    assert fit(out="plain") and fit("--write-model") and fit("--write-model", "--annot", t / "annot.txt",
                                                                           ld="ld2", out="m2")
    return t


def test_the_matrix_holds_every_pair_and_reproduces_the_fits(fits):
    model = read_model(fits / "m.model.npz")
    table = pd.read_csv(fits / "m" / "manifest.results.tsv", sep="\t")
    pd.testing.assert_frame_equal(table.drop(columns=["out_prefix"], errors="ignore"),
                                  pd.read_csv(fits / "plain" / "manifest.results.tsv", sep="\t").drop(
                                      columns=["out_prefix"], errors="ignore"))
    assert len(table) == 3 and model.traits == ["a", "b", "c"] and model.n_blocks == 20
    G = model.group_values("G")
    assert np.isfinite(G).all() and np.array_equal(G, G.T)
    for row in table.to_dict("records"):
        i, j = model.traits.index(row["phen1"]), model.traits.index(row["phen2"])
        assert G[i, j] == pytest.approx(row["gamma_g_total"], rel=1e-6)
        f = compile_function("rg", f"G['{row['phen1']}','{row['phen2']}'] / sqrt(G[{i},{i}] * G[{j},{j}])", [model], [None])
        r = evaluate(f, [model], ["m"])
        # the rg of the fit divides by the h2 of the variance equation, which differs a little from the covariance equation
        assert r["estimate"] == pytest.approx(row["rg_total"], rel=0.01)
        assert r["se"] == pytest.approx(row["rg_total_se"], rel=0.05)


def test_classes_add_to_the_total(fits):
    model = read_model(fits / "m2.model.npz")
    assert len(model.classes) == 2
    parts = sum(model.group_values(f"G_{c}", model.replicates) for c in model.classes)
    np.testing.assert_allclose(parts, model.group_values("G", model.replicates), rtol=1e-12)


def test_gwas_without_people_in_common(fits, capsys):
    text = str(fits / "other.tsv")
    from summit.gwas.bundle import Bundle
    Bundle(fits / "gw.sumstats").linear_frame("c").to_csv(text, sep="\t", index=False)
    run = ["fit", "--matrix", "--sumstats", f"{fits}/gw.sumstats:a", f"{fits}/gw.sumstats:b", text, "--ldscores", f"{fits}/ld", "--njack", "20", "--quiet",
           "--write-model", "--out"]
    assert main([*run, f"{fits}/apart", "--no-overlap"]) in (0, None) and main([*run, f"{fits}/unknown"]) in (0, None)
    apart, unknown = (read_model(fits / f"{name}.model.npz") for name in ("apart", "unknown"))
    c, se = apart.extra["overlap_covariance"], apart.extra["overlap_covariance_se"]
    assert (c[:2, 2] == 0).all() and (se == 0).all()
    np.testing.assert_allclose(c[0, 1], Bundle(fits / "gw.sumstats").overlap("a", "b")[0])
    assert (unknown.extra["overlap_covariance_se"][:2, 2] > 0).all() and unknown.extra["overlap_covariance_se"][0, 1] == 0
    assert main(["fit", "--sumstats", f"{fits}/gw.sumstats:a", text, "--ldscores", f"{fits}/ld", "--no-overlap", "--out", f"{fits}/x"]) == 2
    assert "--no-overlap goes with --matrix" in capsys.readouterr().err


def test_write_model_needs_the_matrix(fits, capsys):
    assert main(["fit", "--sumstats", f"{fits}/gw.sumstats:a", "--ldscores", f"{fits}/ld", "--write-model", "--out",
                 f"{fits}/x"]) == 2
    assert "--write-model goes with --matrix" in capsys.readouterr().err
