"""Pairs of phenotypes, one common SNP set, and the SUMMIT rg commands that give the cross-quantile genetic covariance matrix.

Every entry of the matrix, the diagonal included, comes from a SUMMIT rg fit of a pair (a phenotype paired with itself gives
its diagonal entry on the scale of the covariance equation, with jackknife replicates on the same blocks as the other pairs).
All fits of a trait must use the same SNPs and blocks, so that the delete-one-block replicates of different entries are aligned.
``--max-chisq auto`` drops, per phenotype, the SNPs whose chi-square exceeds max(80, n_scale / 1000); different phenotypes
would then use different SNPs. ``common_snp_set`` therefore removes, before the fits, every SNP that the rule drops for any
phenotype of the trait (computed with SUMMIT's own functions), and keeps only SNPs present for all of them.
"""
from __future__ import annotations

import os
import shlex

import numpy as np

from .phenotypes import phenotype_names

# Settings of every pair fit: overlap covariance from the participant-level phenotypes and covariates (the phenotypes of a
# trait are measured on the same people), 200 contiguous jackknife blocks with the replicates written, jackknife SE, the
# chi-square rule, and strand-ambiguous SNPs kept (all phenotypes come from one GWAS sample with one allele coding).
NJACK = 200
COVAR_MISSING = "NA,NaN,nan,.,None,NONE,null,NULL"


def pairs(trait, partners=(), which="all"):
    """Pairs fitted for a trait. 'all': every phenotype with itself, every pair among the trait's 11 phenotypes, and for each
    partner phenotype: the partner with itself, with every phenotype of the trait, and with the other partners. 'ref': only
    the pairs that involve the trait's z or a partner, and all self-pairs (enough for the one-factor statistics)."""
    if which not in ("all", "ref"):
        raise ValueError("which must be 'all' or 'ref'")
    own = phenotype_names(trait)
    q = list(partners)
    if len(set(own + q)) != len(own) + len(q):
        raise ValueError("partner phenotypes must be distinct and differ from the trait's own phenotypes")
    P = [(a, a) for a in own] + [(own[i], own[j]) for i in range(len(own)) for j in range(i + 1, len(own))]
    P += [(x, x) for x in q] + [(a, x) for x in q for a in own] + [(q[i], q[j]) for i in range(len(q))
                                                                  for j in range(i + 1, len(q))]
    if which == "ref":
        zn = f"{trait}_z"
        P = [(a, b) for a, b in P if a == b or zn in (a, b) or a in q or b in q]
    if len(set(P)) != len(P):
        raise RuntimeError("duplicate pair")
    return P


def fit_prefix(fits, a, b):
    """Output prefix of the rg fit of a pair: FITS/<pheno1>.<pheno2>."""
    return os.path.join(fits, f"{a}.{b}")


def _read_sumstats(path):
    import pandas as pd

    from ..gwas.bundle import read_like_csv
    frame = read_like_csv(path)              # a `summit sumstats` directory given as PREFIX.sumstats:PHENOTYPE
    if frame is not None:
        return frame.rename(columns={"POS": "BP"})
    return pd.read_csv(path, sep=r"\s+")


def common_snp_set(sumstats, cov_rank, out_dir, *, positions_from=None, window_kb=0, log=None):
    """Write the sumstats of every phenotype restricted to one SNP set (``out_dir``/<phenotype>.sumstat, same SNP order).

    sumstats: dict phenotype -> path (SUMMIT format with SNP, N, BETA, SE; CHR and BP for ``window_kb``).
    cov_rank: the rank of the GWAS covariates (not counting the intercept), one value or a dict phenotype -> value; it sets
    n_scale = max N - cov_rank - 1 of the chi-square rule, as in the fits.
    The kept SNPs are those present for every phenotype, minus the union of the SNPs that ``--max-chisq auto`` drops for any of
    them. With ``window_kb`` > 0 every SNP within that distance of a dropped SNP (positions of ``positions_from``, by default the
    first phenotype) is removed as well, so that whole large-effect loci leave the fit.
    Returns a list of per-phenotype summary dicts (aggregates)."""
    import pandas as pd

    from ..sumstats.moments import derived_wald_z, effective_n_scale
    from ..utils import _resolve_chisq_threshold

    names = list(sumstats)
    if not names:
        raise ValueError("no sumstats given")
    D = {n: _read_sumstats(sumstats[n]) for n in names}
    rows = []
    drop = set()
    present = None
    for n, d in D.items():
        missing = {"SNP", "N", "BETA", "SE"} - set(d.columns)
        if missing:
            raise ValueError(f"{n}: sumstats lack column(s) {sorted(missing)}")
        if not d["SNP"].is_unique:
            raise ValueError(f"{n}: SNP IDs are not unique")
        k = cov_rank[n] if isinstance(cov_rank, dict) else cov_rank
        ns = effective_n_scale(d["N"].max(), k)
        thr, mode = _resolve_chisq_threshold(ns, "auto")
        if mode != "auto":
            raise RuntimeError("SUMMIT's chi-square rule did not resolve to 'auto'")
        c = derived_wald_z(d["BETA"].values, d["SE"].values, d["N"].values, ns) ** 2
        bad = ~(np.isfinite(c) & (c <= thr))
        drop |= set(d.loc[bad, "SNP"])
        present = set(d["SNP"]) if present is None else present & set(d["SNP"])
        rows.append(dict(phenotype=n, n_snps=len(d), cov_rank=k, n_scale=ns, threshold=thr, n_above_threshold=int(bad.sum())))
    nflag = len(drop)
    if window_kb > 0 and drop:
        ref = D[positions_from or names[0]]
        if not {"CHR", "BP"} <= set(ref.columns):
            raise ValueError("window_kb needs CHR and BP columns")
        zf = ref[["SNP", "CHR", "BP"]]
        fl = zf[zf["SNP"].isin(drop)]
        if len(fl) != len(drop):
            raise ValueError("a dropped SNP is missing from the file that gives positions")
        wide = set()
        for c, g in zf.groupby("CHR"):
            fb = np.sort(fl.loc[fl["CHR"] == c, "BP"].values)
            if len(fb) == 0:
                continue
            bp = g["BP"].values
            i = np.searchsorted(fb, bp)
            near = np.minimum(np.abs(bp - fb[np.clip(i, 0, len(fb) - 1)]),
                              np.abs(bp - fb[np.clip(i - 1, 0, len(fb) - 1)])) <= window_kb * 1000
            wide |= set(g["SNP"].values[near])
        if not drop <= wide:
            raise RuntimeError("a dropped SNP is outside its own window")
        drop = wide
    keep = present - drop
    if not keep:
        raise ValueError("no SNP is left in the common set")
    os.makedirs(out_dir, exist_ok=True)
    ref_order = None
    for n, d in D.items():
        o = d[d["SNP"].isin(keep)]
        if o["N"].max() != d["N"].max():
            raise RuntimeError(f"{n}: the common set changes max N, and with it the chi-square threshold")
        if len(o) != len(keep):
            raise RuntimeError(f"{n}: SNP count differs from the common set")
        if ref_order is None:
            ref_order = o["SNP"].values
        if not (o["SNP"].values == ref_order).all():
            raise ValueError(f"{n}: SNP order differs between phenotypes; give every phenotype's sumstats in one order")
        path = os.path.join(out_dir, f"{n}.sumstat")
        o.to_csv(path + ".tmp", sep="\t", index=False)
        os.replace(path + ".tmp", path)
    for r in rows:
        r.update(n_flagged_union=nflag, n_union_removed=len(drop), n_snps_common=len(keep), window_kb=window_kb)
    if log is not None:
        log(f"common SNP set: {len(keep)} SNPs kept of {len(present)} present for all {len(names)} phenotypes; "
            f"{nflag} flagged by the chi-square rule, {len(drop)} removed")
    return rows


def rg_command(a, b, files, out_prefix, *, ldscores, annot=None, ldscores_reg=None, njack=NJACK, keep_ambiguous=True,
               num_threads=1, executable="summit", related=None):
    """The SUMMIT rg command of one pair (a list of arguments). ``files``: dict phenotype -> dict(sumstats, pheno, covar).
    ``related``: what the listed pairs of related people add to the products of the two phenotypes (REL_M of the pair)."""
    fa, fb = files[a], files[b]
    cmd = [executable, "--rg", f"{fa['sumstats']},{fb['sumstats']}", "--ldscores", ldscores]
    if annot:
        cmd += ["--annot", annot]
    if ldscores_reg:
        cmd += ["--ldscores-reg", ldscores_reg]
    cmd += ["--pheno-rg", f"{fa['pheno']},{fb['pheno']}", "--pheno-rg-cov", f"{fa['covar']},{fb['covar']}",
            "--pheno-rg-cov-missing-values", COVAR_MISSING, "--out", out_prefix, "--njack", str(njack),
            "--rg-se-method", "jackknife", "--num-threads", str(num_threads), "--write-jack", "--max-chisq", "auto"]
    cmd.insert(cmd.index("--max-chisq"), "--keep-ambiguous" if keep_ambiguous else "--drop-ambiguous")
    if related is not None:
        cmd.append(f"--rel-m12={float(related)!r}")
    return cmd


def write_plan(out_dir, trait, files, *, partners=(), which="all", fits=None, related=None, **command_options):
    """Write OUT/pairs.tsv (one row per pair with its inputs and output prefix) and OUT/commands.sh (one SUMMIT rg command
    per line, to run in any order or in parallel). ``related``: a function of two phenotypes that gives the ``related`` of
    their command. Returns the pairs table."""
    import pandas as pd

    fits = fits or os.path.join(out_dir, "fits")
    rows = []
    lines = []
    for a, b in pairs(trait, partners, which):
        pre = fit_prefix(fits, a, b)
        cmd = rg_command(a, b, files, pre, related=None if related is None else related(a, b), **command_options)
        rows.append(dict(pheno1=a, pheno2=b, sumstats1=files[a]["sumstats"], sumstats2=files[b]["sumstats"],
                         pheno_file1=files[a]["pheno"], pheno_file2=files[b]["pheno"], covar1=files[a]["covar"],
                         covar2=files[b]["covar"], out_prefix=pre))
        lines.append(shlex.join(cmd))
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fits, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out_dir, "pairs.tsv"), sep="\t", index=False)
    with open(os.path.join(out_dir, "commands.sh"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return table
