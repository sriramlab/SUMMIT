"""--pairs of the quantile and longitudinal summary statistics, through their fits. Synthetic data only."""
from __future__ import annotations

import shlex

import numpy as np
import pandas as pd
import pytest

import gwas_helpers as H
from longitudinal_helpers import noise, schedule
from summit.entrypoint import main
from summit.gwas.bundle import Bundle
from summit.longitudinal import covariance as cov
from summit.quantile.matrix import load_matrix

RESIDUAL = cov.Parameters(np.array([[0.3, 0.0], [0.0, 0.03]]), np.array([0.05, 0.1]), 0.08, 0.3)


def ok(*argv):
    assert main([str(a) for a in argv]) in (0, None)


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    """300 sibships of five and 300 people alone, 800 variants; a trait x of genetic (0.5) and shared family effects (0.3), and
    readings whose level and change have genetic variances 0.3 and 0.03 and as much from the family."""
    d = H.families(tmp_path_factory.mktemp("models_relatives"), sibships=300, alone=300, m=800, causal=800, seed=8, missing_rate=0.0)
    t, rng, n = d["tmp"], np.random.default_rng(4), len(d["Y"])
    table = pd.read_csv(t / "pheno.tsv", sep=r"\s+", usecols=["FID", "IID", "q1"]).rename(columns={"q1": "x"})
    table.to_csv(t / "x.tsv", sep="\t", index=False)
    Z = (d["X"] - d["X"].mean(0)) / d["X"].std(0)
    scale = np.sqrt([0.3, 0.03])
    g = Z @ rng.normal(0, np.sqrt(1 / Z.shape[1]), (Z.shape[1], 2)) * scale
    home = rng.normal(size=(d["family"].max() + 1, 2))[d["family"]] * scale
    own = rng.normal(size=(n, 2)) * np.sqrt(np.diag(RESIDUAL.D))
    s = schedule(rng, n, mean_more=8)
    i, person = s.person, g + home + own
    y = 20 + person[i, 0] + s.since * person[i, 1] + 0.2 * s.source + noise(rng, s, RESIDUAL)
    pd.DataFrame({"FID": table.FID.to_numpy()[i], "IID": table.IID.to_numpy()[i], "age": 50 + 8 * rng.random(n)[i] + s.since,
                  "clinic": np.array(["ward", "home"])[s.source], "y": y}).to_csv(t / "readings.tsv", sep="\t", index=False)
    ok("ldscore", "--geno", d["prefix"], "--covar", t / "covar.tsv", "--pairs", t / "pairs.txt", "--nvecs", 200, "--seed", 3, "--out",
       t / "ld", "--quiet")
    return d


def test_the_quantile_matrix_leaves_the_pairs_out(cohort, capsys):
    t = cohort["tmp"]
    ok("sumstats", "quantile", "--geno", cohort["prefix"], "--pheno", t / "x.tsv", "--trait", "x", "--covar", t / "covar.tsv", "--pairs",
       t / "pairs.txt", "--out", t / "q", "--quiet")
    b = Bundle(t / "q.sumstats")
    assert b.relatives["pairs"] == len(cohort["S"].nonzero()[0]) // 2 and b.related_term("x_z", "x_z") > 0.05
    plan = ("--trait", "x", "--pheno", t / "q.phenotypes", "--covar", t / "covar.tsv", "--ldscores", t / "ld", "--njack", 40)
    ok("fit", "quantile", "--sumstats", t / "q.sumstats", *plan, "--pairs", "ref", "--out", t / "plan")
    commands = [shlex.split(line)[1:] for line in (t / "plan" / "commands.sh").read_text().splitlines()]
    given = {c[c.index("--out") + 1].rsplit("/", 1)[1]: c for c in commands}
    assert given["x_z.x_hi20"][-1] == f"--rel-m12={b.related_term('x_z', 'x_hi20')!r}"
    for command in commands:
        assert main(command) in (0, None)
    ok("quantile", "collect", "--trait", "x", "--fits", t / "plan" / "fits", "--pairs", "ref", "--njack", 40, "--out", t / "matrix")
    m = load_matrix(t / "matrix.gmat.npz")
    # the same numbers as a fit that reads both phenotypes from the output of summit sumstats
    ok("fit", "--sumstats", f"{t}/q.sumstats:x_z", f"{t}/q.sumstats:x_hi20", "--ldscores", t / "ld", "--njack", 40, "--out", t / "pair",
       "--quiet")
    fit = pd.read_csv(t / "pair.results.tsv", sep="\t").iloc[0]
    i, j = (list(m.names).index(name) for name in ("x_z", "x_hi20"))
    rg = next(c for c in fit.index if c in ("rg", "rg_total", "total_rg"))
    assert m.G[0, i, j] / np.sqrt(m.G[0, i, i] * m.G[0, j, j]) == pytest.approx(fit[rg], rel=1e-4)
    # and without the pairs the family's part counts as genetic
    assert b.related_term("x_z", "x_hi20") > 0.02
    capsys.readouterr()
    pd.DataFrame({"phenotype": ["other"], "sumstats": [t / "plan" / "sumstats" / "x_lo20.sumstat"], "pheno": [t / "x.tsv"],
                  "covar": [t / "covar.tsv"]}).to_csv(t / "partners.tsv", sep="\t", index=False)
    assert main([str(a) for a in ("fit", "quantile", "--sumstats", t / "q.sumstats", *plan, "--partners", t / "partners.tsv", "--out",
                                  t / "refused")]) not in (0, None)
    assert "one summit sumstats run" in capsys.readouterr().err


def test_the_longitudinal_fit_leaves_the_pairs_out(cohort):
    t = cohort["tmp"]
    found = {}
    for name, pairs in (("with", ("--pairs", t / "pairs.txt")), ("without", ())):
        ok("sumstats", "longitudinal", "--geno", cohort["prefix"], "--readings", t / "readings.tsv", "--time", "age", "--source", "clinic",
           "--covar", t / "covar.tsv", *pairs, "--out", t / name, "--quiet")
        ok("fit", "longitudinal", "--sumstats", t / f"{name}.sumstats", "--ldscores", t / "ld", "--njack", 40, "--out", t / f"{name}.fit",
           "--quiet")
        found[name] = pd.read_csv(t / f"{name}.fit.results.tsv", sep="\t").set_index("name")
    for name, truth in (("genetic_variance_level", 0.3), ("genetic_variance_change", 0.03)):
        kept, left = found["without"].loc[name], found["with"].loc[name]
        assert abs(left.estimate - truth) < 3 * left.se, (name, left.estimate, left.se)
        assert kept.estimate > left.estimate + 0.15 * truth, (name, kept.estimate, left.estimate)
