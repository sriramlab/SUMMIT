"""`summit quantile plan` with partner phenotypes and `summit quantile report --pool` through the main entry point."""
import shlex

import numpy as np
import pandas as pd

from summit.entrypoint import main as summit_main
from summit.quantile.matrix import GeneticCovariance, save_matrix
from summit.quantile.phenotypes import INDICATORS, SUFFIXES, phenotype_names


def _matrix(path, trait, scale, partners=()):
    p = 11 + len(partners)
    i = np.arange(p)[:, None]
    k = np.arange(3)[None, :]
    L = np.sin(1.1 * i + 0.5 * k + scale) * np.array([0.5, 0.1, 0.04])
    G = L @ L.T + 0.003 * np.eye(p)
    Gr = np.stack([(L * (1 + 0.02 * np.cos(b + i + k))) @ (L * (1 + 0.02 * np.cos(b + i + k))).T + 0.003 * np.eye(p)
                   for b in range(25)])
    save_matrix(str(path), GeneticCovariance(names=phenotype_names(trait) + list(partners), comps=["total"], G=G[None],
                                             Gr=Gr[None], cov=np.eye(p), se_summit=np.ones((p, p)), n_snps=np.array([100])))


def test_report_and_pool(tmp_path):
    _matrix(tmp_path / "a.npz", "a", 0.1, ["d_x"])
    _matrix(tmp_path / "b.npz", "b", 0.3)
    _matrix(tmp_path / "c.npz", "c", 0.2)
    pd.DataFrame({"trait": ["a", "b", "c"], "group": ["g1", "g1", "g2"]}).to_csv(tmp_path / "groups.tsv", sep="\t",
                                                                                 index=False)
    out = str(tmp_path / "r" / "all")
    assert summit_main(["quantile", "report", "--matrix", str(tmp_path / "a.npz"), str(tmp_path / "b.npz"),
                        str(tmp_path / "c.npz"), "--pool", "--groups", str(tmp_path / "groups.tsv"), "--n-boot", "100",
                        "--out", out]) == 0
    per = pd.read_csv(out + ".per_phenotype.tsv", sep="\t")
    assert len(per) == 33 and list(per.phenotype[:11]) == list(SUFFIXES)
    assert len(pd.read_csv(out + ".partners.tsv", sep="\t")) == 11
    pooled = pd.read_csv(out + ".pooled.tsv", sep="\t")
    assert list(pooled.cutoff) == list(INDICATORS) and (pooled.n_traits == 3).all() and (pooled.n_groups == 2).all()
    assert {"H", "H_jse", "H_lo", "H_hi", "rg_pooled"} <= set(pooled.columns)
    cut = pd.read_csv(out + ".cutoffs.tsv", sep="\t")
    assert len(cut) == 21 and np.allclose(cut.shortfall, 1 - cut.proj)


def test_plan_with_a_partner(tmp_path):
    snps = [f"rs{j}" for j in range(30)]
    own = phenotype_names("t")
    for n in own + ["x_z"]:
        pd.DataFrame({"SNP": snps, "CHR": 1, "BP": np.arange(30) * 1000, "A1": "A", "A2": "G", "N": 5000,
                      "BETA": 0.01, "SE": 0.014}).to_csv(tmp_path / f"{n}.ss", sep="\t", index=False)
        (tmp_path / f"{n}.ph").write_text("FID IID PHENO\n")
    (tmp_path / "t.cov").write_text("FID IID c1 c2 c3\n")
    (tmp_path / "x.cov").write_text("FID IID c1 c2\n")
    pd.DataFrame({"phenotype": ["x_z"], "sumstats": [str(tmp_path / "x_z.ss")], "pheno": [str(tmp_path / "x_z.ph")],
                  "covar": [str(tmp_path / "x.cov")]}).to_csv(tmp_path / "partners.tsv", sep="\t", index=False)
    plan = tmp_path / "plan"
    assert summit_main(["quantile", "plan", "--trait", "t", "--sumstats", str(tmp_path / "{phenotype}.ss"), "--pheno",
                        str(tmp_path / "{phenotype}.ph"), "--covar", str(tmp_path / "t.cov"), "--partners",
                        str(tmp_path / "partners.tsv"), "--ldscores", "ld.gz", "--out", str(plan)]) == 0
    pairs = pd.read_csv(plan / "pairs.tsv", sep="\t")
    assert len(pairs) == 66 + 1 + 11
    common = pd.read_csv(plan / "common_snps.tsv", sep="\t").set_index("phenotype")
    assert common.loc["t_z", "cov_rank"] == 3 and common.loc["x_z", "cov_rank"] == 2
    cmds = [shlex.split(line) for line in (plan / "commands.sh").read_text().splitlines()]
    partner = [c for c in cmds if c[c.index("--rg") + 1].endswith("x_z.sumstat")]
    assert len(partner) == 12 and all(c[c.index("--pheno-rg-cov") + 1].endswith(f"t.cov,{tmp_path / 'x.cov'}")
                                      for c in partner if c[c.index("--rg") + 1].startswith(str(plan / "sumstats" / "t_")))
    assert all(c[c.index("--out") + 1].startswith(str(plan / "fits")) for c in cmds)


def test_collect_names_planned_partners_left_out(tmp_path):
    from summit.quantile.matrix import _planned_partners
    own = phenotype_names("t")
    plan = tmp_path / "plan"
    (plan / "fits").mkdir(parents=True)
    assert _planned_partners(str(plan / "fits"), own) == []          # no plan beside the fits
    pd.DataFrame({"pheno1": own[:2] + ["x_z"], "pheno2": own[1:3] + ["t_z"]}).to_csv(plan / "pairs.tsv", sep="\t",
                                                                                     index=False)
    assert _planned_partners(str(plan / "fits"), own) == ["x_z"]
    assert _planned_partners(str(plan / "fits") + "/", own + ["x_z"]) == []
