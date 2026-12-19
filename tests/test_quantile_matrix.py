"""summit.quantile.plan and summit.quantile.matrix: pairs, common SNP set, assembly of the matrix from rg fits and its checks."""
import os
import shlex

import numpy as np
import pandas as pd
import pytest

from summit import cli as summit_cli
from summit.quantile.cli import main as quantile_main
from summit.quantile.matrix import (GeneticCovariance, assemble, block_sizes, collect, jack_se, load_matrix,
                                    parse_log, read_jack,
                                    save_matrix)
from summit.quantile.phenotypes import SUFFIXES, phenotype_names
from summit.quantile.plan import common_snp_set, pairs, rg_command


def test_pairs_cover_the_matrix():
    own = phenotype_names("tr")
    P = pairs("tr")
    assert len(P) == 11 + 55 and P[:11] == [(a, a) for a in own]
    assert P[11] == ("tr_z", "tr_lo01") and P[-1] == ("tr_hz3", "tr_expz")
    Q = pairs("tr", ["x_z", "d_a"])
    assert len(Q) == 66 + 2 + 22 + 1 and ("tr_lo05", "x_z") in Q and ("x_z", "d_a") in Q and ("x_z", "x_z") in Q
    R = pairs("tr", ["x_z"], "ref")
    assert set(R) == {(a, a) for a in own} | {("tr_z", b) for b in own[1:]} | {("x_z", "x_z")} | {(a, "x_z") for a in own}
    with pytest.raises(ValueError):
        pairs("tr", ["tr_z"])


def test_rg_command_options():
    files = {n: dict(sumstats=f"s/{n}", pheno=f"p/{n}", covar="c.tsv") for n in ("a", "b")}
    cmd = rg_command("a", "b", files, "fits/a.b", ldscores="ld.gz")
    assert cmd[:3] == ["summit", "--rg", "s/a,s/b"]
    for opt in ("--pheno-rg", "--pheno-rg-cov", "--write-jack", "--keep-ambiguous"):
        assert opt in cmd
    assert cmd[cmd.index("--njack") + 1] == "200" and cmd[cmd.index("--max-chisq") + 1] == "auto"
    assert cmd[cmd.index("--rg-se-method") + 1] == "jackknife" and cmd[cmd.index("--out") + 1] == "fits/a.b"
    assert "--keep-ambiguous" not in rg_command("a", "b", files, "o", ldscores="l", keep_ambiguous=False)


def _sumstats(path, snps, n, beta, se, bp=None):
    d = pd.DataFrame({"SNP": snps, "CHR": 1, "BP": np.arange(len(snps)) * 10_000 if bp is None else bp, "A1": "A",
                      "A2": "G", "N": n, "BETA": beta, "SE": se})
    d.to_csv(path, sep="\t", index=False)


def test_common_snp_set_removes_the_union_of_the_chisq_rule(tmp_path):
    snps = [f"rs{j}" for j in range(50)]
    n = 10_000
    se = np.full(50, 0.01)
    b1 = np.full(50, 0.01)
    b1[3] = 0.2                              # chi2 400 > max(80, n_scale/1000)
    b2 = np.full(50, -0.01)
    b2[40] = 0.1                             # chi2 100 > 80
    _sumstats(tmp_path / "a.tsv", snps, n, b1, se)
    _sumstats(tmp_path / "b.tsv", snps, n, b2, se)
    _sumstats(tmp_path / "c.tsv", snps[:-1], n, b2[:-1], se[:-1])     # one SNP absent
    rows = common_snp_set({"a": tmp_path / "a.tsv", "b": tmp_path / "b.tsv", "c": tmp_path / "c.tsv"}, 5, tmp_path / "out")
    kept = pd.read_csv(tmp_path / "out" / "a.sumstat", sep="\t")
    assert len(kept) == 47 and not {"rs3", "rs40", "rs49"} & set(kept.SNP)
    for x in ("b", "c"):
        assert list(pd.read_csv(tmp_path / "out" / f"{x}.sumstat", sep="\t").SNP) == list(kept.SNP)
    assert rows[0]["n_above_threshold"] == 1 and rows[0]["threshold"] == 80.0 and rows[0]["n_scale"] == n - 5 - 1
    assert rows[0]["n_snps_common"] == 47 and rows[0]["n_flagged_union"] == 2
    # windows: everything within 25 kb of a dropped SNP leaves (positions 10 kb apart: two neighbours on each side)
    common_snp_set({"a": tmp_path / "a.tsv", "b": tmp_path / "b.tsv"}, 5, tmp_path / "w", window_kb=25)
    w = set(pd.read_csv(tmp_path / "w" / "a.sumstat", sep="\t").SNP)
    assert not {f"rs{j}" for j in (1, 2, 3, 4, 5, 38, 39, 40, 41, 42)} & w and len(w) == 40


def _write_fit(fits, a, b, gamma, gamma_reps, h2a, h2b, c_self, *, njack, n_snps=1000, drop_ambiguous=False, overlap=True,
               rg_shift=0.0):
    """One pair's .rg.jack and .log in SUMMIT's formats (one component). gamma, gamma_reps: covariance; h2 = gamma_ii / c."""
    reps = np.r_[gamma_reps, gamma]
    h1 = np.r_[h2a[1], h2a[0]]                # replicates, then the full data
    h2 = np.r_[h2b[1], h2b[0]]
    rg = reps / np.sqrt(h1 * h2) + rg_shift
    pre = os.path.join(fits, f"{a}.{b}")
    with open(pre + ".rg.jack", "w") as fh:
        fh.write("# replicate\tintercept_c\tgamma_g_0\tgamma_g_total\trg_0\trg_total\n")
        for r in range(njack + 1):
            vals = [0.3, reps[r], reps[r], rg[r], rg[r]]
            fh.write(("full" if r == njack else str(r)) + "\t" + "\t".join(f"{x:.10g}" for x in vals) + "\n")
    # the SE SUMMIT's rg engine prints: size-weighted over the even blocks of the final SNP set
    se = jack_se(np.array([float(f"{x:.10g}") for x in gamma_reps]), float(f"{gamma:.10g}"), block_sizes(n_snps, njack))
    lines = [f"[jackknife] block mode with {njack} contiguous blocks; balance=snp",
             f"Allele alignment: checked {n_snps} shared SNPs; dropping 0 (drop_ambiguous={drop_ambiguous}); flipping 0",
             f"Final SNP set for SUMCORE: keeping {n_snps} SNPs out of {n_snps} Trace SNPs.",
             "[cov-rank] using cov_rank derived from --pheno-rg-cov: 3, 3.",
             "[rg:c] --pheno-rg-cov => fixed covariate-adjusted c=0.3 (SE: 0.001) from 5000 overlapping samples",
             ("[rg:c] using supplied sample-overlap covariance c_ov=0.3 (SE: 0.001, source=pheno); summary-only estimation "
              "skipped." if overlap else "[rg:c] estimated"),
             f"^^^ Phenotype [{a}] Total SNP heritability (h^2): {h1[-1]:.6g} SE: 0.01",
             f"^^^ Phenotype [{b}] Total SNP heritability (h^2): {h2[-1]:.6g} SE: 0.01",
             f"^^^ Phenotype [{a}] & [{b}] Total genetic covariance (gamma_g): {gamma:.6g} (SE: {se:.6g})",
             f"^^^ Phenotype [{a}] & [{b}] Total genetic correlation (rg): {rg[-1]:.6g} (SE: 0.01)",
             "Analysis ended at: now"]
    with open(pre + ".log", "w") as fh:
        fh.write("\n".join(lines) + "\n")


def _synthetic_fits(fits, names, G, Gr, c=1.00007, **kw):
    os.makedirs(fits, exist_ok=True)
    ix = {n: i for i, n in enumerate(names)}
    for a, b in pairs(names[0][:-2], names[len(SUFFIXES):]):
        i, j = ix[a], ix[b]
        _write_fit(fits, a, b, G[i, j], Gr[:, i, j], (G[i, i] / c, Gr[:, i, i] / c), (G[j, j] / c, Gr[:, j, j] / c), c,
                   njack=len(Gr), **kw)


def _random_matrix(p, B, seed=0):
    rng = np.random.default_rng(seed)
    L = rng.normal(size=(p, 3)) * [0.5, 0.15, 0.05]
    G = L @ L.T + 0.01 * np.eye(p)
    Gr = np.array([(L * (1 + 0.02 * rng.normal(size=L.shape))) @ (L * (1 + 0.02 * rng.normal(size=L.shape))).T
                   for _ in range(B)])
    Gr = (Gr + np.transpose(Gr, (0, 2, 1))) / 2 + 0.01 * np.eye(p)
    return G, Gr


def test_assemble_reads_every_entry_and_passes_its_checks(tmp_path):
    names = phenotype_names("tr") + ["d_x"]
    G, Gr = _random_matrix(12, 30)
    _synthetic_fits(tmp_path / "fits", names, G, Gr)
    m, R, checks = assemble(names, pairs("tr", ["d_x"]), str(tmp_path / "fits"), njack=30)
    assert checks["ok"] and checks["snp_sets"] == [1000] and checks["components"] == 1
    assert m.comps == ["total"] and m.G.shape == (1, 12, 12) and m.Gr.shape == (1, 30, 12, 12)
    np.testing.assert_allclose(m.G[0], G, rtol=1e-9)              # the diagonal stays on the covariance scale (gamma_ii)
    np.testing.assert_allclose(m.Gr[0], Gr, rtol=1e-9)
    assert np.all(m.cov == 0.3) and len(R) == 66 + 1 + 11
    assert abs(checks["self_constant_min"] - 1.00007) < 1e-9
    out = str(tmp_path / "m" / "tr")
    mm, ck = collect("tr", str(tmp_path / "fits"), out, partners=["d_x"], njack=30)
    assert ck["ok"] and os.path.exists(out + ".gmat.npz") and os.path.exists(out + ".pairs.tsv")
    back = load_matrix(out + ".gmat.npz")
    assert back.trait == "tr" and back.partners == ["d_x"] and np.array_equal(back.Gr, mm.Gr)


@pytest.mark.parametrize("fault", ["snp_set", "rg_mismatch", "ambiguous", "overlap", "blocks"])
def test_failed_checks_write_no_matrix(tmp_path, fault):
    names = phenotype_names("tr")
    G, Gr = _random_matrix(11, 20, seed=1)
    _synthetic_fits(tmp_path / "fits", names, G, Gr)
    out = str(tmp_path / "tr")
    assert collect("tr", str(tmp_path / "fits"), out, njack=20)[1]["ok"]
    kw = dict(snp_set=dict(n_snps=999), rg_mismatch=dict(rg_shift=1e-3), ambiguous=dict(drop_ambiguous=True),
              overlap=dict(overlap=False), blocks={})[fault]
    i, j = 0, 3
    _write_fit(str(tmp_path / "fits"), names[i], names[j], G[i, j], Gr[:, i, j], (G[i, i] / 1.00007, Gr[:, i, i] / 1.00007),
               (G[j, j] / 1.00007, Gr[:, j, j] / 1.00007), 1.00007, njack=20, **kw)
    njack = 20
    if fault == "blocks":
        log = os.path.join(tmp_path, "fits", f"{names[i]}.{names[j]}.log")
        text = open(log).read().replace("block mode with 20 contiguous", "block mode with 21 contiguous")
        open(log, "w").write(text)
    m, ck = collect("tr", str(tmp_path / "fits"), out, njack=njack)
    assert not ck["ok"] and not os.path.exists(out + ".gmat.npz") and os.path.exists(out + ".gmat.failed_check")


def test_read_jack_and_parse_log(tmp_path):
    _write_fit(str(tmp_path), "a", "a", 0.2, np.full(5, 0.2), (0.19998, np.full(5, 0.19998)), (0.19998, np.full(5, 0.19998)),
               1.0001, njack=5)
    g, r, c = read_jack(str(tmp_path / "a.a.rg.jack"), 5)
    assert g.shape == (6, 2) and r.shape == (6, 2) and c == 0.3 and g[-1, -1] == 0.2
    with pytest.raises(ValueError):
        read_jack(str(tmp_path / "a.a.rg.jack"), 4)
    row = parse_log(open(tmp_path / "a.a.log").read(), "a", "a", 5)
    assert row["overlap_mode_pheno"] and row["jack_blocks"] and row["drop_ambiguous"] == "False"
    assert row["n_snps"] == 1000 and row["n_overlap"] == 5000 and (row["cov_rank1"], row["cov_rank2"]) == (3, 3)
    self_line = "[rg:c] using supplied sample-overlap covariance c_ov=1 (source=pheno); summary-only estimation skipped."
    assert parse_log(self_line, "a", "a")["overlap_mode_pheno"]


def test_matrix_file_round_trip_and_validation(tmp_path):
    G, Gr = _random_matrix(11, 10, seed=2)
    m = GeneticCovariance(names=phenotype_names("t"), comps=["total"], G=G[None], Gr=Gr[None], cov=np.eye(11),
                          se_summit=np.ones((11, 11)), n_snps=np.array([5]))
    save_matrix(str(tmp_path / "x.npz"), m)
    back = load_matrix(str(tmp_path / "x.npz"))
    assert back.names == m.names and np.array_equal(back.G, m.G) and np.array_equal(back.Gr, m.Gr)
    bad = GeneticCovariance(names=phenotype_names("t")[::-1], comps=["total"], G=G[None], Gr=Gr[None], cov=np.eye(11),
                            se_summit=np.ones((11, 11)), n_snps=np.array([5]))
    with pytest.raises(ValueError):
        bad.validate()


def _cohort(tmp_path, N=2400, M=240, p=3, seed=5):
    """Synthetic people, exact in-sample LD scores and covariates; a trait that depends on one genetic index through a
    monotone transform, with one SNP of large effect (removed by the chi-square rule)."""
    rng = np.random.default_rng(seed)
    f = rng.uniform(0.1, 0.5, M)
    Gt = rng.binomial(2, f[None, :], size=(N, M)).astype(np.float64)
    covs = rng.normal(size=(N, p))
    Q, _ = np.linalg.qr(np.column_stack([np.ones(N), covs]))
    ne = N - p - 1
    X = (Gt - Gt.mean(0)) / Gt.std(0, ddof=1)
    PX = X - Q @ (Q.T @ X)
    ss = (PX ** 2).sum(0)
    Xt = PX * np.sqrt(ne / ss)[None, :]
    meta = pd.DataFrame({"CHR": np.repeat([1, 2], [M // 2, M - M // 2]), "SNP": [f"rs{j}" for j in range(M)],
                         "BP": np.arange(1, M + 1) * 1000})
    ld = meta.copy()
    ld["L2_0"] = ((Xt.T @ Xt / ne) ** 2).sum(1) - M / ne
    ld.to_csv(tmp_path / "in.gw.ldscore.gz", sep="\t", index=False, float_format="%.12g")
    iid = [f"s{i}" for i in range(N)]
    cov = pd.DataFrame(covs, columns=[f"c{k}" for k in range(p)])
    cov.insert(0, "IID", iid)
    cov.insert(0, "FID", iid)
    cov.to_csv(tmp_path / "covar.tsv", sep="\t", index=False)
    g = X @ rng.normal(0, np.sqrt(0.5 / M), M) + 0.4 * X[:, 7]
    y = np.exp((g + covs[:, 0] + rng.normal(0, 0.8, N)) / 2)
    pd.DataFrame({"FID": iid, "IID": iid, "y": y, "grp": np.arange(N) % 2}).to_csv(tmp_path / "table.tsv", sep="\t",
                                                                                    index=False)
    return dict(N=N, p=p, iid=iid, Q=Q, PX=PX, ss=ss, meta=meta)


def _gwas(tmp_path, c, names):
    """Linear-regression summary statistics of each phenotype file (the values SUMMIT reads with --pheno-rg)."""
    (tmp_path / "gwas").mkdir()
    for n in names:
        ph = pd.read_csv(tmp_path / "ph" / f"tr.{n}.pheno.tsv", sep="\t", dtype={"FID": str, "IID": str}).set_index("IID")
        y = ph.loc[c["iid"], "PHENO"].to_numpy(float)
        yp = y - c["Q"] @ (c["Q"].T @ y)
        r = (c["PX"].T @ yp) / np.sqrt(c["ss"] * (yp @ yp))
        d = c["meta"].assign(A1="A", A2="G", N=c["N"], BETA=r, SE=np.sqrt((1 - r ** 2) / (c["N"] - c["p"] - 2)))
        d.to_csv(tmp_path / "gwas" / f"{n}.tsv", sep="\t", index=False, float_format="%.15g")


def test_end_to_end_with_summit_rg(tmp_path, monkeypatch):
    c = _cohort(tmp_path)
    names = phenotype_names("tr")
    assert quantile_main(["phenotypes", "--pheno", str(tmp_path / "table.tsv"), "--trait", "y", "--name", "tr", "--group",
                          "grp", "--covar", str(tmp_path / "covar.tsv"), "--out", str(tmp_path / "ph" / "tr")]) == 0
    _gwas(tmp_path, c, names)
    plan = tmp_path / "plan"
    assert quantile_main(["plan", "--trait", "tr", "--sumstats", str(tmp_path / "gwas" / "{phenotype}.tsv"), "--pheno",
                          str(tmp_path / "ph" / "tr.{phenotype}.pheno.tsv"), "--covar", str(tmp_path / "covar.tsv"),
                          "--ldscores", str(tmp_path / "in.gw.ldscore.gz"), "--njack", "20", "--out", str(plan)]) == 0
    common = pd.read_csv(plan / "common_snps.tsv", sep="\t")
    assert (common.n_union_removed >= 1).all() and (common.n_snps_common < 240).all()
    lines = (plan / "commands.sh").read_text().splitlines()
    assert len(lines) == 66
    monkeypatch.setenv("SUMMIT_NUMACTL_WRAPPED", "1")
    for line in lines:
        monkeypatch.setattr("sys.argv", ["summit"] + shlex.split(line)[1:] + ["--suppress"])
        summit_cli.main()
    out = str(tmp_path / "m" / "tr")
    assert quantile_main(["collect", "--trait", "tr", "--fits", str(plan / "fits"), "--njack", "20", "--out", out]) == 0
    m = load_matrix(out + ".gmat.npz")
    R = pd.read_csv(out + ".pairs.tsv", sep="\t")
    assert R.overlap_mode_pheno.all() and R.jack_blocks.all() and R.n_snps.nunique() == 1
    assert int(R.n_snps.iloc[0]) == int(common.n_snps_common.iloc[0]) and (R.cov_rank1 == 3).all()
    # every entry of G is the genetic covariance that SUMMIT logged for its pair, the diagonal included
    ix = {n: i for i, n in enumerate(names)}
    for row in R.itertuples():
        assert m.G[0, ix[row.pheno1], ix[row.pheno2]] == pytest.approx(row.gcov, rel=1e-5)
    self_pairs = R[R.pheno1 == R.pheno2]
    assert ((self_pairs.c_self - 1).abs() < 1e-3).all()
    assert quantile_main(["report", "--matrix", out + ".gmat.npz", "--out", str(tmp_path / "r" / "tr")]) == 0
    per = pd.read_csv(tmp_path / "r" / "tr.per_phenotype.tsv", sep="\t")
    assert list(per.phenotype) == list(SUFFIXES) and per.h2.iloc[0] > 0
    cut = pd.read_csv(tmp_path / "r" / "tr.cutoffs.tsv", sep="\t")
    assert len(cut) == 7 and np.allclose(cut["T"], cut["rg"] ** 2 * cut["H"])
