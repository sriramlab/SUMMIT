"""Genetic covariance matrix of a trait's rank-function phenotypes, assembled from SUMMIT rg fits of all pairs.

Each pair a.b was fitted with ``summit --rg ... --write-jack`` (``plan.rg_command``), which writes FITS/a.b.log and
FITS/a.b.rg.jack (the full-data estimate and the delete-one-block replicates of every component's genetic covariance and rg).
Entry (i, j) of G and of every replicate is the genetic covariance of the pair, so the replicates of all entries are aligned
when the fits share one SNP set and one block design.

The diagonal. A phenotype paired with itself gives gamma_ii = c * h2_i, where c (the 'rg' that SUMMIT prints for the pair, close
to 1) is the ratio of SUMMIT's covariance and h2 equations. G_ii is gamma_ii, so that every entry of G comes from the
covariance equation and proportional genetic effects give G_ii - G_iz^2 / G_zz = 0 exactly; dividing the diagonal by c would
leave an offset of -2 (c - 1) G_ii in that difference. The in-run h2 (gamma_ii / c, replicate by replicate) is used only to check
the assembly: on every cross pair and replicate, gamma_ij / sqrt(h2_i h2_j) must reproduce the rg that SUMMIT wrote.

A matrix is written only when every check passes; a failed assembly renames an older matrix file to ``*.failed_check``.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import re

import numpy as np

from .phenotypes import SUFFIXES, phenotype_names
from .plan import NJACK, fit_prefix

_NUM = r"([-+0-9.eE]+|nan|inf|-inf)"


# The SE a rg fit prints in its log has six significant digits (relative rounding up to 5e-6), and the replicates of its
# .rg.jack ten; a recomputed SE must match the printed one to this tolerance.
SE_TOLERANCE = 1e-5


def jack_se(reps, full=None, sizes=None):
    """Delete-one jackknife SE over the first axis of ``reps``.

    With ``sizes``, the SNPs of each block, it is SUMMIT's size-weighted formula around the full-data value ``full``
    (``core.jackknife.delete_one_se``), the one the rg fits report. Without, every block weighs the same:
    sqrt((B - 1) / B * sum_b (theta_b - mean)^2), for blocks (or groups) of equal size."""
    reps = np.asarray(reps, dtype=float)
    if sizes is not None:
        from ..core.jackknife import delete_one_se

        if full is None:
            raise ValueError("the size-weighted jackknife needs the full-data value")
        return delete_one_se(full, reps, sizes)
    B = reps.shape[0]
    return np.sqrt((B - 1) / B * ((reps - reps.mean(0)) ** 2).sum(0))


def block_sizes(n_snps, n_blocks):
    """SNPs of each block of a rg fit on ``n_snps`` SNPs with ``--njack n_blocks``: summit cuts the fit's SNP set into
    contiguous blocks of equal counts (``core.jackknife.Blocks.even``). None when the count is unknown or too small."""
    from ..core.jackknife import Blocks

    try:
        n = int(n_snps)
    except (TypeError, ValueError):
        return None
    return Blocks.even(n, int(n_blocks)).sizes() if n >= int(n_blocks) >= 2 else None


def replicate_sizes(G, Gr, se_summit, n_snps):
    """The SNPs of each jackknife block of a matrix's rg fits, as SUMMIT weighs them, or None for equal weights.

    G (p x p) and Gr (B x p x p) are the total genetic covariances, se_summit (p x p or None) the SEs the rg logs
    printed. Sizes from n_snps (``block_sizes``) unless equal weights, and not the sizes, reproduce the logged SEs of
    the covariances (a matrix collected before SUMMIT weighted blocks by size); without logged SEs, the sizes.
    """
    sizes = block_sizes(n_snps, Gr.shape[0]) if n_snps else None
    if sizes is None or se_summit is None:
        return sizes
    iu = np.triu_indices(G.shape[0], 1)
    se = np.asarray(se_summit, dtype=float)[iu]
    ok = np.isfinite(se) & (se > 0) & np.isfinite(G[iu])
    if not ok.any():
        return sizes
    full, reps, se = G[iu][ok], Gr[:, iu[0], iu[1]][:, ok], se[ok]
    for weights in (sizes, None):
        with np.errstate(invalid="ignore", divide="ignore"):
            worst = np.nanmax(np.abs(jack_se(reps, full, weights) / se - 1.0))
        if worst <= SE_TOLERANCE:
            return weights
    return sizes


@dataclass
class GeneticCovariance:
    """names: p phenotype names (the trait's 11, then any partners); comps: component labels ('total' last); G: (n_comp, p, p)
    genetic covariance on the standardized-phenotype scale; Gr: (n_comp, B, p, p) delete-one-block replicates; cov: (p, p)
    sample-overlap covariance; se_summit: (p, p) SUMMIT's SE of the total covariance (h2 SE on the diagonal); n_snps."""
    names: list
    comps: list
    G: np.ndarray
    Gr: np.ndarray
    cov: np.ndarray
    se_summit: np.ndarray
    n_snps: np.ndarray

    @property
    def trait(self):
        first = str(self.names[0])
        if not first.endswith("_z"):
            raise ValueError("the first phenotype of a matrix must be the trait's z")
        return first[:-2]

    @property
    def own(self):
        """Names of the trait's 11 phenotypes."""
        return phenotype_names(self.trait)

    @property
    def partners(self):
        return list(self.names[len(SUFFIXES):])

    @property
    def block_sizes(self):
        """SNPs of each jackknife block (``replicate_sizes``), or None for equal weights: when the fits used several SNP
        sets, or the matrix's logged SEs were computed with equal weights."""
        sets = [int(x) for x in np.atleast_1d(self.n_snps) if int(x) > 0]
        if len(sets) != 1:
            return None
        G, Gr = self.component("total") if "total" in self.comps else (self.G[0], self.Gr[0])
        se = self.se_summit if np.shape(self.se_summit) == G.shape else None
        return replicate_sizes(G, Gr, se, sets[0])

    def component(self, comp="total"):
        """(G, Gr) of one component."""
        c = list(self.comps).index(comp)
        return self.G[c], self.Gr[c]

    def validate(self):
        p = len(self.names)
        nc = len(self.comps)
        if len(set(self.names)) != p or list(self.names[:len(SUFFIXES)]) != self.own:
            raise ValueError("names must start with the trait's 11 phenotypes in order and be unique")
        if "total" not in self.comps or len(set(self.comps)) != nc:
            raise ValueError("components must be unique and include 'total'")
        if self.G.shape != (nc, p, p) or self.Gr.ndim != 4 or self.Gr.shape[0] != nc or self.Gr.shape[2:] != (p, p):
            raise ValueError("G must be (n_comp, p, p) and Gr (n_comp, B, p, p)")
        if self.Gr.shape[1] < 2:
            raise ValueError("at least two jackknife replicates are needed")
        if not (np.allclose(self.G, np.swapaxes(self.G, -1, -2), equal_nan=True)
                and np.allclose(self.Gr, np.swapaxes(self.Gr, -1, -2), equal_nan=True)):
            raise ValueError("G and its replicates must be symmetric")
        return self


def save_matrix(path, m):
    """Write a matrix file (.npz; keys names, comps, G, Gr, cov, se_summit, n_snps), atomically."""
    m.validate()
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, names=np.array(m.names), comps=np.array(m.comps), G=m.G, Gr=m.Gr, cov=m.cov,
                        se_summit=m.se_summit, n_snps=np.asarray(m.n_snps))
    os.replace(tmp, path)


def load_matrix(path):
    """Read and validate a matrix file written by ``save_matrix`` (or by the analysis scripts with the same keys)."""
    with np.load(path, allow_pickle=False) as Z:
        m = GeneticCovariance(names=[str(x) for x in Z["names"]], comps=[str(x) for x in Z["comps"]], G=Z["G"],
                              Gr=Z["Gr"], cov=Z["cov"], se_summit=Z["se_summit"], n_snps=Z["n_snps"])
    return m.validate()


def read_jack(path, njack=NJACK):
    """Columns gamma_g_* and rg_* of a SUMMIT .rg.jack file (rows 0..njack-1 replicates, row njack the full data; the totals
    are the last column of each) and the full-data overlap covariance."""
    import pandas as pd

    d = pd.read_csv(path, sep="\t")
    d.columns = [c.lstrip("# ") for c in d.columns]
    if list(d["replicate"].astype(str)) != [str(i) for i in range(njack)] + ["full"]:
        raise ValueError(f"{path}: replicates are not 0..{njack - 1} and full")
    gc = [c for c in d.columns if c.startswith("gamma_g_")]
    rc = [c for c in d.columns if c.startswith("rg_")]
    if not (gc and gc[-1] == "gamma_g_total" and rc[-1] == "rg_total" and len(gc) == len(rc)):
        raise ValueError(f"{path}: unexpected columns")
    return d[gc].values.astype(float), d[rc].values.astype(float), float(d["intercept_c"].iloc[-1])


def _fl(x):
    try:
        return float(x)
    except Exception:
        return np.nan


def parse_log(text, a, b, njack=NJACK):
    """Quantities and settings of one rg fit read from its SUMMIT log."""
    row = dict(pheno1=a, pheno2=b)
    m = re.search(r"Total genetic correlation \(rg\): " + _NUM + r" \(SE: " + _NUM + r"\)", text)
    row["rg"], row["rg_se"] = (_fl(m.group(1)), _fl(m.group(2))) if m else (np.nan, np.nan)
    m = re.search(r"Total genetic covariance \(gamma_g\): " + _NUM + r" \(SE: " + _NUM + r"\)", text)
    row["gcov"], row["gcov_se"] = (_fl(m.group(1)), _fl(m.group(2))) if m else (np.nan, np.nan)
    m = re.search(r"Sample-overlap covariance \(c_ov\): " + _NUM, text)
    row["c_ov"] = _fl(m.group(1)) if m else np.nan
    for i, n in ((1, a), (2, b)):
        m = re.search(r"Phenotype \[" + re.escape(n) + r"\] Total SNP heritability \(h\^2\): " + _NUM + r" SE: " + _NUM, text)
        row[f"h2_{i}"], row[f"h2_{i}_se"] = (_fl(m.group(1)), _fl(m.group(2))) if m else (np.nan, np.nan)
    m = re.search(r"Final SNP set for SUMCORE: keeping (\d+) SNPs", text)
    row["n_snps"] = int(m.group(1)) if m else -1
    m = re.search(r"from (\d+) overlapping samples", text)
    row["n_overlap"] = int(m.group(1)) if m else -1
    row["overlap_mode_pheno"] = bool(re.search(
        r"using supplied sample-overlap covariance c_ov=\S+ \((SE: \S+ )?source=pheno\); summary-only estimation skipped", text))
    row["jack_blocks"] = f"[jackknife] block mode with {njack} contiguous blocks" in text
    m = re.search(r"drop_ambiguous=(True|False)", text)
    row["drop_ambiguous"] = m.group(1) if m else ""
    m = re.search(r"cov_rank derived from --pheno-rg-cov: (\d+), (\d+)", text)
    row["cov_rank1"], row["cov_rank2"] = (int(m.group(1)), int(m.group(2))) if m else (-1, -1)
    return row


def assemble(names, pair_list, fits, *, njack=NJACK, keep_ambiguous=True):
    """Assemble the matrix of ``names`` from the fits FITS/<a>.<b>.{log,rg.jack} of ``pair_list``.

    Returns (GeneticCovariance, table of pairs with the log values and checks, dict of checks with 'ok')."""
    import pandas as pd

    p = len(names)
    ix = {n: i for i, n in enumerate(names)}
    NB = njack
    rows = []
    G = Gr = COV = SES = None
    nc = None
    cself = {}
    crep = {}
    for a, b in pair_list:
        pre = fit_prefix(fits, a, b)
        with open(pre + ".log") as fh:
            L = fh.read()
        if "Analysis ended" not in L:
            raise RuntimeError(f"{pre}.log: the fit did not finish")
        g, r, c = read_jack(pre + ".rg.jack", NB)
        if G is None:
            nc = g.shape[1]
            G = np.full((nc, p, p), np.nan)
            Gr = np.full((nc, NB, p, p), np.nan)
            COV = np.full((p, p), np.nan)
            SES = np.full((p, p), np.nan)
        if g.shape[1] != nc:
            raise ValueError(f"{pre}: number of components differs between pairs")
        row = parse_log(L, a, b, NB)
        sizes = block_sizes(row["n_snps"], NB)          # the rg fit's own blocks, weighed by size as it does
        row["jack_se_gcov_recomputed"] = float(jack_se(g[:NB, -1], g[NB, -1], sizes) if sizes is not None
                                               else jack_se(g[:NB, -1]))
        row["gcov_full_jackfile"] = float(g[NB, -1])
        i, j = ix[a], ix[b]
        if a == b:
            cs = r[NB, -1]
            if not (np.isfinite(cs) and abs(cs - 1) < 1e-3):
                cs = np.nan
            cself[a] = cs
            row["c_self"] = cs
            crep[a] = r[:NB, -1].copy()
        G[:, i, j] = G[:, j, i] = g[NB]
        Gr[:, :, i, j] = Gr[:, :, j, i] = g[:NB].T
        COV[i, j] = COV[j, i] = c
        SES[i, j] = SES[j, i] = row["gcov_se"] if a != b else row["h2_1_se"]
        row["rg_full_jackfile"] = float(r[NB, -1])
        row["_rgreps"] = r[:NB, -1]
        rows.append(row)
    if not rows:
        raise ValueError("no pairs")
    # in-run h2 for the checks only: gamma_ii / c_self with the constant of the same replicate. A self-pair whose h2 is not
    # positive has no usable constant; the median of the trait's other constants is used there (they agree to about the
    # seventh decimal unless h2 is close to zero), and the number of such cases is reported.
    fallback = np.nanmedian(list(cself.values())) if np.isfinite(list(cself.values())).any() else 1.0
    nfb = 0
    H = {}
    Hr = {}
    for n, cs in cself.items():
        if not np.isfinite(cs):
            cs = fallback
            nfb += 1
        i = ix[n]
        cr = crep[n].copy()
        bad = ~(np.isfinite(cr) & (np.abs(cr - 1) < 1e-3))
        cr[bad] = cs
        H[n] = G[-1, i, i] / cs
        Hr[n] = Gr[-1, :, i, i] / cr
        Hr[n][bad] = np.nan                     # replicates without their own constant are not checked
    maxd = 0.0
    maxh = 0.0
    maxse = 0.0
    nchk = 0
    nrep_chk = 0
    for row in rows:
        a, b = row["pheno1"], row["pheno2"]
        i, j = ix[a], ix[b]
        if np.isfinite(row["gcov_se"]) and row["gcov_se"] > 0:
            maxse = max(maxse, abs(row["jack_se_gcov_recomputed"] / row["gcov_se"] - 1))
        if a == b:
            if np.isfinite(row["h2_1"]) and abs(row["h2_1"]) > 1e-4:
                maxh = max(maxh, abs(H[a] / row["h2_1"] - 1))
            continue
        if a not in H or b not in H:
            continue
        d = H[a] * H[b]
        dr = Hr[a] * Hr[b]
        okr = np.isfinite(dr) & (dr > 0) & np.isfinite(row["_rgreps"])
        if d > 0 and np.isfinite(row["rg_full_jackfile"]):
            maxd = max(maxd, abs(G[-1, i, j] / np.sqrt(d) - row["rg_full_jackfile"]))
            nchk += 1
        if okr.any():
            maxd = max(maxd, float(np.abs(Gr[-1, okr, i, j] / np.sqrt(dr[okr]) - row["_rgreps"][okr]).max()))
            nrep_chk += int(okr.sum())
    R = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    comps = [f"bin{k}" for k in range(nc - 1)] + ["total"] if nc > 2 else ["total"]
    if nc == 2:                     # one component: columns gamma_g_0 and gamma_g_total are the same thing
        if not np.allclose(G[0], G[1], equal_nan=True):
            raise RuntimeError("a single-component fit whose component and total differ")
        G = G[1:]
        Gr = Gr[1:]
    expect_drop = "False" if keep_ambiguous else "True"
    checks = dict(
        pairs=len(R), phenotypes=p, components=len(comps), snp_sets=sorted(int(x) for x in R["n_snps"].unique()),
        overlap_from_phenotypes=bool(R["overlap_mode_pheno"].all()), jackknife_blocks=bool(R["jack_blocks"].all()),
        ambiguous_setting=bool((R["drop_ambiguous"] == expect_drop).all()),
        cov_ranks=sorted(set(R["cov_rank1"]) | set(R["cov_rank2"])),
        max_rg_difference=maxd, rg_checks=nchk, rg_replicate_checks=nrep_chk, max_h2_relative_difference=maxh,
        max_se_relative_difference=maxse,
        self_constant_min=float(np.nanmin(list(cself.values()))) if np.isfinite(list(cself.values())).any() else np.nan,
        self_constant_max=float(np.nanmax(list(cself.values()))) if np.isfinite(list(cself.values())).any() else np.nan,
        self_constant_fallbacks=nfb)
    checks["ok"] = bool(checks["overlap_from_phenotypes"] and checks["jackknife_blocks"] and checks["ambiguous_setting"]
                        and R["n_snps"].nunique() == 1 and (R["n_snps"] > 0).all()
                        and maxd < 1e-6 and maxh < 1e-4 and maxse < SE_TOLERANCE)
    m = GeneticCovariance(names=list(names), comps=comps, G=G, Gr=Gr, cov=COV, se_summit=SES,
                          n_snps=np.array(sorted(R["n_snps"].unique())))
    return m, R, checks


def _planned_partners(fits, names):
    """Phenotypes that the plan written beside ``fits`` (its pairs.tsv) pairs with the trait but ``names`` leaves out."""
    import pandas as pd

    plan = os.path.join(os.path.dirname(os.path.normpath(fits)), "pairs.tsv")
    if not os.path.isfile(plan):
        return []
    table = pd.read_csv(plan, sep="\t", dtype=str)
    if not {"pheno1", "pheno2"} <= set(table.columns):
        return []
    planned = list(dict.fromkeys(table["pheno1"].tolist() + table["pheno2"].tolist()))
    return [n for n in planned if n not in names]


def collect(trait, fits, out_prefix, *, partners=(), which="all", njack=NJACK, keep_ambiguous=True, log=None):
    """Assemble the matrix of a trait from its fits (``plan.pairs``) and write OUT.pairs.tsv (always) and OUT.gmat.npz (only
    when every check passes; otherwise an older OUT.gmat.npz is renamed OUT.gmat.failed_check). Returns (matrix, checks)."""
    from .plan import pairs

    names = phenotype_names(trait) + list(partners)
    left_out = _planned_partners(fits, names)
    if left_out:
        note = (f"{trait}: the plan beside {fits} also pairs the phenotypes with {', '.join(left_out)}; give "
                f"--partners {','.join(left_out)} to include them (they are left out of this matrix)")
        if log is not None:
            log("note: " + note)
        else:
            import warnings
            warnings.warn(note, stacklevel=2)
    m, R, checks = assemble(names, pairs(trait, partners, which), fits, njack=njack, keep_ambiguous=keep_ambiguous)
    d = os.path.dirname(out_prefix)
    if d:
        os.makedirs(d, exist_ok=True)
    R.to_csv(out_prefix + ".pairs.tsv", sep="\t", index=False)
    gf = out_prefix + ".gmat.npz"
    if checks["ok"]:
        save_matrix(gf, m)
    elif os.path.exists(gf):
        os.replace(gf, out_prefix + ".gmat.failed_check")
    if log is not None:
        log(f"{trait}: pairs {checks['pairs']}, phenotypes {checks['phenotypes']}, components {checks['components']} | "
            f"SNP sets {checks['snp_sets']} | overlap from phenotypes in all: {checks['overlap_from_phenotypes']} | "
            f"{njack} blocks in all: {checks['jackknife_blocks']} | drop_ambiguous={not keep_ambiguous} in all: "
            f"{checks['ambiguous_setting']} | covariate ranks {checks['cov_ranks']}")
        log(f"{trait}: max |rg from G - rg in the jackknife file| over {checks['rg_checks']} cross pairs and "
            f"{checks['rg_replicate_checks']} replicates: {checks['max_rg_difference']:.2e} | max relative h2 difference "
            f"(diagonal vs log): {checks['max_h2_relative_difference']:.2e} | max relative difference of the recomputed "
            f"jackknife SE of the covariance vs SUMMIT's: {checks['max_se_relative_difference']:.2e} | self-pair constants "
            f"{checks['self_constant_min']:.8f}-{checks['self_constant_max']:.8f} | fallback used: "
            f"{checks['self_constant_fallbacks']}")
        log(f"{trait}: " + ("all checks passed; wrote " + gf if checks["ok"] else "CHECKS FAILED; no matrix written"))
    return m, checks


def matrix_model(m, *, snp_axis=None, made_from="cross-quantile genetic covariance matrix"):
    """The matrix as a model (``summit.core.model``) for summit report and summit propagate.

    Parameters are the entries on and above the diagonal of every component's G (entries without a fit are left out).
    Groups: ``G``, the total over the phenotypes (role genetic covariance), and ``G_<component>`` for the others. The
    block weights are the sizes of contiguous blocks of equal SNP counts when they reproduce SUMMIT's SEs of the
    covariances (as SUMMIT's jackknife weighs blocks by size), else equal weights when those do."""
    from ..core.jackknife import delete_one
    from ..core.model import (GENETIC_COVARIANCE, Model, ModelError, block_definition, identifier, matrix_group,
                              unique_identifiers)
    from ..commands.registry import route_status

    m.validate()
    p, B = len(m.names), m.Gr.shape[1]
    names, estimate, columns = [], [], []
    groups = {}
    for c, comp in enumerate(m.comps):
        index = np.full((p, p), -1, dtype=np.int64)
        for i in range(p):
            for j in range(i, p):
                if not np.isfinite(m.G[c, i, j]):
                    continue
                index[i, j] = index[j, i] = len(names)
                names.append(identifier("G", *(() if comp == "total" else (comp,)), m.names[i], m.names[j]))
                estimate.append(m.G[c, i, j])
                columns.append(m.Gr[c, :, i, j])
        groups["G" if comp == "total" else identifier("G", comp)] = matrix_group(
            m.names, index, axis_name="phenotype", role=GENETIC_COVARIANCE, component=comp)
    if not names:
        raise ModelError("the matrix has no finite entry")
    estimate = np.asarray(estimate, dtype=np.float64)
    reps = np.column_stack(columns)
    snp_sets = [int(x) for x in np.atleast_1d(m.n_snps) if int(x) > 0]
    sizes = m.block_sizes
    G = groups["G"].index[..., 0]
    check = [(G[i, j], m.se_summit[i, j]) for i in range(p) for j in range(i + 1, p)
             if G[i, j] >= 0 and np.isfinite(m.se_summit[i, j]) and m.se_summit[i, j] > 0]
    n_snps = snp_sets[0] if len(snp_sets) == 1 else None
    candidates = ([("sizes", sizes, "contiguous, equal SNP counts", "sizes of contiguous blocks of equal SNP counts")]
                  if sizes is not None else []) + [("equal", None, "unknown", "equal weights")]
    chosen, notes, tried = None, [], []
    for kind, s, rule, where in candidates:
        if not check:
            notes.append("the standard errors were not checked against SUMMIT's (the matrix has no SE of a covariance)")
            chosen = block_definition(B, weights=kind, sizes=s, rule=rule, n_snps=n_snps, snp_axis=snp_axis,
                                      weights_source=where)
            break
        _, weights = block_definition(B, weights=kind, sizes=s)
        k = np.array([c[0] for c in check])
        se = delete_one(estimate[k], reps[:, k], weights).se
        worst = float(np.max(np.abs(se / np.array([c[1] for c in check]) - 1.0)))
        if worst <= SE_TOLERANCE:
            chosen = block_definition(B, weights=kind, sizes=s, rule=rule, n_snps=n_snps, snp_axis=snp_axis,
                                      weights_source=f"{where}, which reproduce SUMMIT's SEs of the covariances")
            break
        tried.append(f"{where} differ by up to {worst:.2g}")
    if chosen is None:
        raise ModelError("the replicates do not reproduce SUMMIT's SEs of the covariances (" + "; ".join(tried) + ")")
    model = Model(
        parameters=unique_identifiers(names), estimate=estimate, replicates=reps, block_weights=chosen[1],
        blocks=chosen[0], groups=groups, extra={"overlap_covariance": np.asarray(m.cov, dtype=np.float64)},
        command="fit", keywords=["quantile"], status=route_status("fit", ("quantile",)), traits=list(m.names),
        sample={} if n_snps is None else {"n_snps": n_snps}, source={"made_from": made_from},
        notes=notes + ["G is the genetic covariance of the standardized phenotypes; its diagonal is the covariance of "
                       "each phenotype with itself (close to its h2)"])
    return model.validate()


def model_from_matrix_file(path, *, snp_axis=None):
    """The model of a matrix file OUT.gmat.npz (``matrix_model``)."""
    from ..core.model import ModelError

    try:
        m = load_matrix(path)
    except (KeyError, ValueError) as error:
        raise ModelError(f"{path}: not a cross-quantile matrix file ({error})") from None
    try:
        model = matrix_model(m, snp_axis=snp_axis, made_from=f"cross-quantile matrix {os.fspath(path)}")
    except ModelError as error:
        raise ModelError(f"{path}: {error}") from None
    model.path = os.fspath(path)
    return model
