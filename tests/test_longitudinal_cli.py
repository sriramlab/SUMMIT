"""summit sumstats longitudinal and summit fit longitudinal, from tables of readings to genetic variances."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from gwas_helpers import write_bed
from longitudinal_helpers import noise, schedule
from summit.core.model import read_model
from summit.entrypoint import main
from summit.gwas.bundle import Bundle
from summit.longitudinal import covariance as cov

RESIDUAL = cov.Parameters(np.array([[0.4, 0.0], [0.0, 0.04]]), np.array([0.05, 0.1]), 0.08, 0.3)


def ok(tokens):
    return main([str(x) for x in tokens]) in (0, None)


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    """1,500 people, 1,000 variants; two traits with genetic level (variance 0.4) and change (0.04), correlation 0.5."""
    t = tmp_path_factory.mktemp("longitudinal")
    rng = np.random.default_rng(3)
    n, m = 1500, 1000
    X = rng.binomial(2, rng.uniform(0.1, 0.5, m), size=(n, m)).astype(float)
    write_bed(t / "g", X)
    Z = (X - X.mean(0)) / X.std(0)
    s = schedule(rng, n, mean_more=8)
    i = s.person
    first = 50 + 8 * rng.random(n)
    age_effect = rng.normal(size=n)
    out = pd.DataFrame({"FID": np.array([f"fp{k}" for k in range(n)])[i], "IID": np.array([f"p{k}" for k in range(n)])[i],
                        "age": first[i] + s.since, "clinic": np.array(["ward", "home"])[s.source]})
    for name in ("x", "y"):
        effects = rng.normal(size=(m, 2)) / np.sqrt(m) @ np.linalg.cholesky([[0.4, 0.5 * np.sqrt(0.016)],
                                                                            [0.5 * np.sqrt(0.016), 0.04]]).T
        g = Z @ effects
        own = rng.normal(size=(n, 2)) * np.sqrt(np.diag(RESIDUAL.D))
        out[name] = 20 + 4 * (0.3 * age_effect[i] + (g + own)[i, 0] + s.since * (0.2 + (g + own)[i, 1]) + 0.2 * s.source
                              + noise(rng, s, RESIDUAL))
    out.loc[rng.random(len(out)) < 0.1, "y"] = np.nan
    order = rng.permutation(len(out))
    out.iloc[order].to_csv(t / "readings.tsv", sep="\t", index=False, na_rep="NA")
    pd.DataFrame({"FID": [f"fp{k}" for k in range(n)], "IID": [f"p{k}" for k in range(n)], "a": age_effect,
                  "sex": rng.integers(0, 2, n)}).to_csv(t / "covar.tsv", sep="\t", index=False)
    assert ok(["ldscore", "--geno", t / "g", "--out", t / "ld", "--nvecs", 50, "--seed", 1, "--quiet"])
    assert ok(["sumstats", "longitudinal", "--geno", t / "g", "--readings", t / "readings.tsv", "--time", "age", "--source",
               "clinic", "--covar", t / "covar.tsv", "--out", t / "gw", "--quiet"])
    assert ok(["fit", "longitudinal", "--sumstats", t / "gw.sumstats", "--ldscores", t / "ld", "--njack", 20, "--out",
               t / "fit", "--quiet"])
    return t


def test_the_summary_statistics_name_the_phenotypes_and_keep_what_the_readings_said(cohort):
    b = Bundle(cohort / "gw.sumstats")
    assert b.traits == [f"{t}_{f}" for t in "xy" for f in ("level", "change", "start")]
    assert b.manifest["keywords"] == ["longitudinal"]
    made = b.manifest["made_by"]
    assert made["content"] == "aggregate" and list(made["traits"]) == ["x", "y"] and made["time"] == "age"
    x = made["traits"]["x"]
    assert set(x["noise_variance"]) == {"ward", "home"} and x["converged"]
    assert x["person_covariance"]["level"] == pytest.approx(16 * 0.8, rel=0.15)
    assert x["people"] == 1500 and made["counts"]["x: people with readings"] == 1500
    P = pd.read_csv(cohort / "gw.phenotypes.pheno.tsv", sep="\t")
    # the variance of a trait after its covariates, the unit of its heritability
    C = pd.read_csv(cohort / "covar.tsv", sep="\t")
    W = np.column_stack([np.ones(len(C)), C["a"], C["sex"]])
    r = P["x_change"] - W @ np.linalg.lstsq(W, P["x_change"], rcond=None)[0]
    assert b.trait_info("x_change")["residual_variance"] == pytest.approx(float(r @ r) / (len(r) - 3), rel=1e-6)


def test_the_genetic_variances_are_in_the_units_of_the_trait(cohort):
    table = pd.read_csv(cohort / "fit.results.tsv", sep="\t").set_index(["trait", "name"])
    for trait in "xy":
        row = lambda name: table.loc[(trait, name)]
        for name, truth in (("genetic_variance_level", 16 * 0.4), ("genetic_variance_change", 16 * 0.04),
                            ("rg_level_change", 0.5), ("h2_level", 0.4 / (0.8 + RESIDUAL.serial))):
            r = row(name)
            assert abs(r["estimate"] - truth) < 4 * r["se"], (trait, name)
        made = Bundle(cohort / "gw.sumstats").manifest["made_by"]["traits"][trait]
        follow = made["follow_up_mean"]
        drift = 2 * made["serial_variance"] * (1 - np.exp(-follow / made["serial_time"])) / follow ** 2
        assert row("h2_change")["estimate"] == pytest.approx(
            row("genetic_variance_change")["estimate"] / (made["person_covariance"]["change"] + drift))
        assert row("genetic_sd_change")["estimate"] == pytest.approx(np.sqrt(row("genetic_variance_change")["estimate"]))
    model = read_model(cohort / "fit.model.npz")
    pairs = read_model(cohort / "fit.pairs.model.npz")
    sd = np.sqrt([Bundle(cohort / "gw.sumstats").trait_info(t)["residual_variance"] for t in model.traits])
    np.testing.assert_allclose(model.group_values("G"), pairs.group_values("G") * np.outer(sd, sd), rtol=1e-12)
    G = model.group_values("G")
    assert np.isnan(G[0, 3]) and np.isfinite(G[:3, :3]).all() and np.isfinite(G[3:, 3:]).all()     # pairs within a trait
    assert table.loc[("x", "genetic_variance_level"), "estimate"] == pytest.approx(G[0, 0], rel=1e-9)
    assert "x: people with readings" in model.counts and "y: people with readings" in model.counts


def test_the_matrix_of_all_traits_and_one_trait_alone(cohort):
    assert ok(["fit", "longitudinal", "--matrix", "--sumstats", cohort / "gw", "--ldscores", cohort / "ld", "--njack", 20,
               "--out", cohort / "all", "--quiet"])
    G = read_model(cohort / "all.model.npz").group_values("G")
    assert np.isfinite(G).all()
    assert ok(["fit", "longitudinal", "--trait", "y", "--sumstats", cohort / "gw", "--ldscores", cohort / "ld", "--njack",
               20, "--out", cohort / "only", "--quiet"])
    np.testing.assert_allclose(read_model(cohort / "only.model.npz").group_values("G"), G[3:, 3:], rtol=1e-9)
    assert set(pd.read_csv(cohort / "only.results.tsv", sep="\t").trait) == {"y"}


def test_parts_share_the_phenotypes_and_merge_to_the_same_statistics(cohort, capsys):
    t = cohort
    common = ["--geno", t / "g", "--covar", t / "covar.tsv", "--quiet"]
    assert not ok(["sumstats", "longitudinal", *common, "--readings", t / "readings.tsv", "--time", "age", "--out",
                   t / "split", "--part", "1/2"])
    assert "summit longitudinal phenotypes" in capsys.readouterr().err
    for k in (1, 2):
        assert ok(["sumstats", "longitudinal", *common, "--pheno", t / "gw.phenotypes.pheno.tsv", "--out", t / "split",
                   "--part", f"{k}/2"])
    assert ok(["sumstats", "longitudinal", "--merge", "--out", t / "split", "--quiet"])
    one, two = Bundle(t / "gw.sumstats"), Bundle(t / "split.sumstats")
    assert two.manifest["made_by"] == one.manifest["made_by"] and two.manifest["keywords"] == ["longitudinal"]
    for name in ("beta", "se", "n"):
        np.testing.assert_allclose(two.array(name)[:], one.array(name)[:], rtol=1e-5, atol=1e-7)


def test_the_gwas_must_use_the_people_and_covariates_of_the_phenotypes(cohort, capsys):
    t = cohort
    base = ["sumstats", "longitudinal", "--geno", t / "g", "--pheno", t / "gw.phenotypes.pheno.tsv", "--covar", t / "covar.tsv",
            "--out", t / "other", "--quiet"]
    (t / "keep.txt").write_text("".join(f"fp{k} p{k}\n" for k in range(1000)))
    assert not ok([*base, "--keep", t / "keep.txt"])
    error = capsys.readouterr().err
    assert "other people" in error and "1500 people, here 1000" in error
    assert not ok([*base, "--covariates", "a", "--overwrite"])
    assert "2 covariate(s) and this GWAS has 1" in capsys.readouterr().err
    assert not (t / "other.sumstats").exists()


def test_shared_options_reach_both_steps_and_stray_ones_are_refused(cohort, capsys):
    t = cohort
    base = ["sumstats", "longitudinal", "--geno", t / "g", "--readings", t / "readings.tsv", "--time", "age", "--source",
            "clinic", "--trait", "x", "--covar", t / "covar.tsv"]
    assert ok([*base, "--covariates", "a", "--no-serial", "--precision", "double", "--out", t / "one", "--quiet"])
    b = Bundle(t / "one.sumstats")
    assert b.manifest["covariates"] == ["a"] == b.manifest["made_by"]["covariates"]
    assert b.manifest["linear"]["precision"] == "double" and b.manifest["made_by"]["serial"] is False
    assert b.manifest["made_by"]["traits"]["x"]["serial_time"] is None
    capsys.readouterr()
    assert not ok(["sumstats", "longitudinal", "--geno", t / "g", "--readings", t / "readings.tsv", "--out", t / "no"])
    assert "--readings needs --time" in capsys.readouterr().err
    assert not ok([*base[:-2], "--time", "agee", "--out", t / "no", "--quiet"])
    assert "agee" in capsys.readouterr().err
    assert not ok(["fit", "longitudinal", "--sumstats", t / "gw", "--trait", "z", "--ldscores", t / "ld", "--out", t / "no"])
    assert "no readings of z" in capsys.readouterr().err


def test_report_and_release_check(cohort, capsys):
    t = cohort
    assert main(["report", f"{t}/gw.sumstats"]) == 0
    assert "readings over age" in capsys.readouterr().out
    assert main(["report", f"{t}/gw.phenotypes.longitudinal.json"]) == 0
    assert "SD change" in capsys.readouterr().out
    main(["report", f"{t}/gw.phenotypes.longitudinal.json", "--release-check", "--min-count", "2000"])
    assert "x: people with readings" in capsys.readouterr().out
    assert main(["report", f"{t}/gw.phenotypes.pheno.tsv", "--release-check"]) != 0
    capsys.readouterr()
    assert main(["report", f"{t}/fit.model.npz", "--function",
                 "at60=G['x_level','x_level'] + 2 * 5 * G['x_level','x_change'] + 25 * G['x_change','x_change']"]) == 0
    assert "at60" in capsys.readouterr().out


def test_no_identifier_or_value_of_a_person_in_logs_and_records(cohort):
    for path in cohort.glob("gw*"):
        if path.is_file() and not path.name.endswith(".pheno.tsv"):
            text = path.read_text()
            assert "fp1" not in text and "p12" not in text, path.name
    json.loads((cohort / "gw.run.json").read_text())
