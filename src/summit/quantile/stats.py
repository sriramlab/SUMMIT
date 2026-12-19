"""Statistics of the cross-quantile genetic covariance matrix, with delete-one-block jackknife SEs.

One genetic index. If a trait depends on genotype through one aggregate G = sum_j a_j x_j, in any way (any monotone scale, any
shape of the non-genetic part, any amplification of G by non-genetic factors), then to first order in the per-variant effects
every function of rank has per-variant effects proportional to a_j, and the genetic covariance matrix of the rank-function
phenotypes has rank one. With z as the reference, the off-factor genetic variance of phenotype i,

    P_i = G_ii - G_iz^2 / G_zz = G_ii (1 - rg_iz^2),

is zero under that null and positive otherwise; Z_i = P_i / SE, one-sided (``onefactor``). Omnibus tests sum the Z of a set of
phenotypes, with the weights fixed at the full-data SEs. ``beyond`` asks the same question after removing a reference set such
as (z, hz2): the genetics of the level and of the spread.

The liability scale. For a cut-off crossed by a fraction K of the population, with threshold density phi = pdf(ppf(K)),
c = K (1 - K) / phi^2 turns the observed-scale (co)variance of the indicator into the liability scale, on which an additive
normal trait has the same heritability at every cut-off (``liab_conv``). With z the rank-normal trait, at each cut-off
(``parts``):

    H  = c G_ii / G_zz              heritability of crossing the cut-off relative to that of the whole trait (1 expected)
    rg = G_iz / sqrt(G_ii G_zz)     genetic correlation with the whole trait, signed so that 1 is expected at both ends
    T  = c G_iz^2 / G_zz^2 = rg^2 H   the part carried by the genetics of the level
    S  = c (G_is.z)^2 / (P_s G_zz)  the part carried by the genetics of the spread (hz2) after the level is removed
    R  = H - T - S                  what is left
    proj = sign sqrt(c) G_iz / G_zz   first-order ratio of the mean genetic level in the extreme to its expectation
                                      (= sqrt(T) with the expected sign), and shortfall = 1 - proj

A pooled analysis over traits (``pool``) weighs each trait by the heritability of z, and splits the squared accuracy of a perfect
common-variant score at an extreme, T = H rg^2, into the part due to lower heritability, log H / log T.
"""
from __future__ import annotations

import numpy as np

from .matrix import jack_se
from .phenotypes import FRACTION, INDICATORS, PERCENTILE, SIGN, SUFFIXES, TAILS4

STRUCT_PAIRS = (("lo01", "hi01"), ("lo05", "hi05"), ("lo20", "hi20"), ("lo05", "lo01"), ("hi05", "hi01"), ("lo20", "lo05"),
                ("hi20", "hi05"), ("hz2", "lo05"), ("hz2", "hi05"), ("hz2", "lo01"), ("hz2", "hi01"), ("hz3", "lo05"),
                ("hz3", "hi05"), ("hz3", "lo01"), ("hz3", "hi01"), ("hz2", "hz3"))
OMNIBUS_SETS = (("ind7", INDICATORS), ("tails4", TAILS4), ("hermite2", ("hz2", "hz3")))
PREVALENCE = {k: FRACTION[k] for k in INDICATORS}
PARTS = ("H", "T", "S", "R")


def liab_conv(K):
    """Observed-scale to liability-scale factor for a population-sampled indicator of prevalence K: K (1 - K) / phi(t)^2."""
    from scipy.stats import norm

    return K * (1 - K) / norm.pdf(norm.ppf(K)) ** 2


CONV = {k: liab_conv(FRACTION[k]) for k in INDICATORS}


def _apply(fun, G, Gr, sizes=None):
    full = np.asarray(fun(G), dtype=float)
    reps = np.array([fun(g) for g in Gr], dtype=float)
    return full, jack_se(reps, full, sizes), reps


def onefactor(names, G, Gr, ref="z", prev=None, sizes=None):
    """One-factor statistics of a matrix. names: p phenotype names (suffixes); G: p x p genetic covariance (standardized
    phenotypes, h2 on the diagonal); Gr: (B, p, p) delete-one replicates; prev: dict name -> prevalence of the indicators (for
    the liability-scale profile); sizes: SNPs of each block (the matrix's ``block_sizes``), which weigh the jackknife as the
    rg fits do (equal weights when None). Returns (dict per phenotype, dict of omnibus tests ind7, tails4, hermite2,
    all10)."""
    names = list(names)
    G = np.asarray(G, dtype=float)
    Gr = np.asarray(Gr, dtype=float)
    p = len(names)
    r = names.index(ref)
    if G.shape != (p, p) or Gr.shape[1:] != (p, p):
        raise ValueError("G must be p x p and Gr (B, p, p)")
    if not (np.allclose(G, G.T) and np.allclose(Gr, np.transpose(Gr, (0, 2, 1)))):
        raise ValueError("G and its replicates must be symmetric")
    per = {}
    Pse = {}
    Preps = {}
    Pfull = {}
    for i, nm in enumerate(names):
        d = {}
        d["h2"], d["h2_se"], _ = _apply(lambda g: g[i, i], G, Gr, sizes)
        if i == r:
            per[nm] = {k: float(v) for k, v in d.items()}
            continue
        d["gcov_ref"], d["gcov_ref_se"], _ = _apply(lambda g: g[i, r], G, Gr, sizes)
        d["rg_ref"], d["rg_ref_se"], _ = _apply(
            lambda g: g[i, r] / np.sqrt(g[i, i] * g[r, r]) if g[i, i] > 0 and g[r, r] > 0 else np.nan, G, Gr, sizes)
        d["P"], d["P_se"], reps = _apply(lambda g: g[i, i] - g[i, r] ** 2 / g[r, r], G, Gr, sizes)
        d["P_z"] = d["P"] / d["P_se"]
        d["P_jackbias_corrected"] = len(Gr) * d["P"] - (len(Gr) - 1) * reps.mean()
        d["frac_off"], d["frac_off_se"], _ = _apply(lambda g: 1 - g[i, r] ** 2 / (g[i, i] * g[r, r]), G, Gr, sizes)
        if prev is not None and nm in prev:
            c = liab_conv(prev[nm])
            d["h2_liab"], d["h2_liab_se"], _ = _apply(lambda g: c * g[i, i], G, Gr, sizes)
            d["h2ratio"], d["h2ratio_se"], _ = _apply(lambda g: c * g[i, i] / g[r, r], G, Gr, sizes)
            d["proj"], d["proj_se"], _ = _apply(lambda g: np.sqrt(c) * abs(g[i, r]) / g[r, r], G, Gr, sizes)
        per[nm] = {k: float(v) for k, v in d.items()}
        Pse[nm] = float(d["P_se"])
        Preps[nm] = reps
        Pfull[nm] = float(d["P"])
    omni = {}
    sets = dict(OMNIBUS_SETS)
    sets["all10"] = [n for n in names if n != ref]
    for key, members in sets.items():
        mem = [m for m in members if m in Pfull]
        if len(mem) != len(members):
            continue
        s = sum(Pfull[m] / Pse[m] for m in mem)          # sum of Z, weights fixed at the full-data SEs
        sr = sum(Preps[m] / Pse[m] for m in mem)
        se = float(jack_se(sr, s, sizes))
        omni[key] = dict(sumZ=float(s), se=se, z=float(s / se), k=len(mem))
    return per, omni


def partial_matrix(names, G, Gr, ref=("z",), sizes=None):
    """Genetic covariance of the other phenotypes after removing the reference set (Schur complement), with jackknife SEs.
    Returns (names of the others, P, P_se, P replicates)."""
    names = list(names)
    ri = [names.index(x) for x in ref]
    oi = [i for i in range(len(names)) if i not in ri]

    def f(g):
        g = np.asarray(g, dtype=float)
        return g[np.ix_(oi, oi)] - g[np.ix_(oi, ri)] @ np.linalg.solve(g[np.ix_(ri, ri)], g[np.ix_(ri, oi)])
    full, se, reps = _apply(f, G, Gr, sizes)
    return [names[i] for i in oi], full, se, reps


def beyond(names, G, Gr, ref=("z", "hz2"), sizes=None):
    """Sequential test: genetic variance of each remaining phenotype left after removing a reference set R,
    P_i|R = G_ii - g_iR G_RR^-1 g_Ri (zero if the matrix has rank len(R) and R spans it). With R = (z, hz2): signal beyond the
    genetics of the level and the spread. Meaningful only when the last reference phenotype has clear genetic variance after
    removing the earlier ones (otherwise G_RR is close to singular); check that first. Returns (dict per phenotype of P, P_se,
    P_z; omnibus over the seven indicators and the four 1% and 5% tails)."""
    nm, P, Pse, Pr = partial_matrix(names, G, Gr, ref=tuple(ref), sizes=sizes)
    per = {n: dict(P=float(P[i, i]), P_se=float(Pse[i, i]), P_z=float(P[i, i] / Pse[i, i])) for i, n in enumerate(nm)}
    omni = {}
    for key, members in (("ind7", INDICATORS), ("tails4", TAILS4)):
        if all(m in nm for m in members):
            ii = [nm.index(m) for m in members]
            s = sum(P[i, i] / Pse[i, i] for i in ii)
            sr = sum(Pr[:, i, i] / Pse[i, i] for i in ii)
            se = float(jack_se(sr, s, sizes))
            omni[key] = dict(sumZ=float(s), se=se, z=float(s / se), k=len(ii))
    return per, omni


def parts(nm, g):
    """H, T, S, R, signed rg and proj, and the shift of the quantile per genetic SD of level and of spread, at the seven
    cut-offs. ``nm``: phenotype names with the trait's suffixes; ``g``: (..., p, p), a matrix or a stack of replicates."""
    z, s = nm.index("z"), nm.index("hz2")
    gz = g[..., z, z]
    Ps = g[..., s, s] - g[..., s, z] ** 2 / gz
    o = {}
    for k in INDICATORS:
        i = nm.index(k)
        c = CONV[k]
        a = g[..., i, z]
        H = c * g[..., i, i] / gz
        T = c * a ** 2 / gz ** 2
        q = g[..., i, s] - a * g[..., s, z] / gz
        with np.errstate(invalid="ignore", divide="ignore"):
            o[k] = dict(H=H, T=T, S=c * q ** 2 / Ps / gz, rg=SIGN[k] * a / np.sqrt(g[..., i, i] * gz),
                        proj=SIGN[k] * np.sqrt(c) * a / gz, qlevel=SIGN[k] * np.sqrt(c) * a / np.sqrt(gz),
                        qspread=SIGN[k] * np.sqrt(c) * q / np.sqrt(Ps))
        o[k]["R"] = o[k]["H"] - o[k]["T"] - o[k]["S"]
    return o


def _jk(fun, G, Gr, sizes=None):
    f = float(fun(G))
    r = np.array([fun(g) for g in Gr], dtype=float)
    return f, float(jack_se(r, f, sizes))


def analyze(m):
    """All statistics of one matrix (``matrix.GeneticCovariance``). Returns a dict of lists of rows: per_phenotype, omnibus
    (one row per component), beyond, structure, partners, cutoffs (total component), and ``replicates`` for ``pool``."""
    from scipy.stats import norm

    t = m.trait
    names = list(m.names)
    own = m.own
    part = m.partners
    nsnp = int(np.asarray(m.n_snps).reshape(-1)[0])
    sizes = m.block_sizes                   # SNPs per block: the jackknife weighs blocks as the rg fits did
    PP, OM, ST, PA, BY = [], [], [], [], []
    o = list(range(len(own)))
    for ci, comp in enumerate(m.comps):
        G = m.G[ci]
        Gr = m.Gr[ci]
        have = np.isfinite(G[np.ix_(o, o)]).all()
        if have:
            per, omni = onefactor(SUFFIXES, G[np.ix_(o, o)], Gr[:, o][:, :, o], ref="z", prev=PREVALENCE, sizes=sizes)
        else:       # 'ref' pairs only: the one-factor statistics use the diagonal and the z row; other entries are unused
            Gs = G[np.ix_(o, o)].copy()
            Grs = Gr[:, o][:, :, o].copy()
            off = ~np.isfinite(Gs)
            Gs[off] = 0.0
            Grs[:, off] = 0.0
            per, omni = onefactor(SUFFIXES, Gs, Grs, ref="z", prev=PREVALENCE, sizes=sizes)
        for s in SUFFIXES:
            d = dict(trait=t, comp=comp, phenotype=s, n_snps=nsnp)
            d.update(per[s])
            d["h2_over_se"] = per[s]["h2"] / per[s]["h2_se"] if per[s]["h2_se"] > 0 else np.nan
            PP.append(d)
        row = dict(trait=t, comp=comp, n_snps=nsnp, h2_z=per["z"]["h2"], h2_z_se=per["z"]["h2_se"])
        for k, d in omni.items():
            row[f"{k}_z"] = d["z"]
            row[f"{k}_p"] = float(norm.sf(d["z"]))
        OM.append(row)
        if have and comp == "total":
            Go, Gro = G[np.ix_(o, o)], Gr[:, o][:, :, o]
            for tag, ref in (("z+hz2", ("z", "hz2")), ("z+hz2+hz3", ("z", "hz2", "hz3"))):
                pb, ob = beyond(SUFFIXES, Go, Gro, ref=ref, sizes=sizes)
                last = ref[-1]
                lastz = per[last]["P_z"] if len(ref) == 2 else beyond(SUFFIXES, Go, Gro, ref=ref[:-1], sizes=sizes)[0][last]["P_z"]
                for s, d in pb.items():
                    BY.append(dict(trait=t, removed=tag, phenotype=s, ref_last_z=lastz, **d))
                for k, d in ob.items():
                    BY.append(dict(trait=t, removed=tag, phenotype="omnibus_" + k, ref_last_z=lastz, P=np.nan, P_se=np.nan,
                                   P_z=d["z"]))
            nm, P, Pse, Pr = partial_matrix(SUFFIXES, Go, Gro, ref=("z",), sizes=sizes)
            for a, b in STRUCT_PAIRS:
                i, j = nm.index(a), nm.index(b)
                r = dict(trait=t, a=a, b=b, pcov=P[i, j], pcov_se=Pse[i, j], pcov_z=P[i, j] / Pse[i, j],
                         pvar_a_z=P[i, i] / Pse[i, i], pvar_b_z=P[j, j] / Pse[j, j])
                if P[i, i] > 0 and P[j, j] > 0 and (Pr[:, i, i] > 0).all() and (Pr[:, j, j] > 0).all():
                    r["pcor"] = P[i, j] / np.sqrt(P[i, i] * P[j, j])
                    r["pcor_se"] = float(jack_se(Pr[:, i, j] / np.sqrt(Pr[:, i, i] * Pr[:, j, j]), r["pcor"], sizes))
                ST.append(r)
        iz = names.index(f"{t}_z")
        for q in part:
            iq = names.index(q)
            if not np.isfinite(G[iq, iq]):
                continue
            h2q, h2q_se = _jk(lambda g: g[iq, iq], G, Gr, sizes)
            rzq, rzq_se = _jk(lambda g: g[iz, iq] / np.sqrt(g[iz, iz] * g[iq, iq]) if g[iz, iz] > 0 and g[iq, iq] > 0
                              else np.nan, G, Gr, sizes)
            for s in SUFFIXES:
                i = names.index(f"{t}_{s}")
                r = dict(trait=t, comp=comp, partner=q, phenotype=s, h2_partner=h2q, h2_partner_se=h2q_se,
                         rg_z_partner=rzq, rg_z_partner_se=rzq_se)
                r["gcov"], r["gcov_se"] = _jk(lambda g: g[i, iq], G, Gr, sizes)
                r["rg"], r["rg_se"] = _jk(lambda g: g[i, iq] / np.sqrt(g[i, i] * g[iq, iq]) if g[i, i] > 0 and g[iq, iq] > 0
                                          else np.nan, G, Gr, sizes)
                if s != "z":
                    # D = rg(pheno, partner) - rg(pheno, z) rg(z, partner) = [G_iq - G_iz G_zq / G_zz] / sqrt(G_ii G_qq)
                    r["D"], r["D_se"] = _jk(lambda g: (g[i, iq] - g[i, iz] * g[iz, iq] / g[iz, iz]) / np.sqrt(g[i, i] * g[iq, iq])
                                            if g[i, i] > 0 and g[iq, iq] > 0 else np.nan, G, Gr, sizes)
                    r["Q"], r["Q_se"] = _jk(lambda g: g[i, iq] - g[i, iz] * g[iz, iq] / g[iz, iz], G, Gr, sizes)
                    r["Q_z"] = r["Q"] / r["Q_se"]
                    r["rg_pheno_z"] = per[s]["rg_ref"]
                PA.append(r)
    CU, reps = cutoffs(m)
    return dict(per_phenotype=PP, omnibus=OM, beyond=BY, structure=ST, partners=PA, cutoffs=CU, replicates=reps)


def cutoffs(m):
    """Per cut-off rows of the liability-scale profile (total component) and the replicate parts for ``pool``."""
    G, Gr = m.component("total")
    sizes = m.block_sizes
    t = m.trait
    nm = list(SUFFIXES) + m.partners
    f = parts(nm, G)
    r = parts(nm, Gr)
    z, s = nm.index("z"), nm.index("hz2")
    Ps = G[s, s] - G[s, z] ** 2 / G[z, z]
    Psr = Gr[:, s, s] - Gr[:, s, z] ** 2 / Gr[:, z, z]
    rows = []
    for k in INDICATORS:
        i = nm.index(k)
        d = dict(trait=t, cutoff=k, percentile=PERCENTILE[k], h2_z=G[z, z], h2_z_se=jack_se(Gr[:, z, z], G[z, z], sizes),
                 h2_spread=Ps, h2_spread_z=Ps / jack_se(Psr, Ps, sizes),
                 h2_cut_z=G[i, i] / jack_se(Gr[:, i, i], G[i, i], sizes))
        for q in ("H", "T", "S", "R", "rg", "proj", "qlevel", "qspread"):
            d[q] = float(f[k][q])
            d[q + "_se"] = float(jack_se(r[k][q], f[k][q], sizes))
        for q in PARTS:
            d[q + "_bc"] = float(len(Gr) * f[k][q] - (len(Gr) - 1) * np.mean(r[k][q]))
        d["shortfall"] = 1 - d["proj"]
        d["shortfall_se"] = float(jack_se(1 - r[k]["proj"], 1 - f[k]["proj"], sizes))
        rows.append({k_: (float(v) if isinstance(v, (np.floating, np.ndarray)) else v) for k_, v in d.items()})
    # for ``pool``: replicates of h2_z and of the parts, then the block sizes and the full-data values
    reps = (Gr[:, z, z], {k: np.column_stack([r[k][q] for q in PARTS]) for k in INDICATORS}, sizes, G[z, z],
            {k: np.array([f[k][q] for q in PARTS], dtype=float) for k in INDICATORS})
    return rows, reps


def pool(results, *, groups=None, n_boot=10000, rng=None, spread_alpha=0.05, label="all"):
    """Pooled liability-scale parts over traits, at each cut-off.

    results: list of ``analyze`` outputs, one per trait. Each trait weighs by the heritability of its z (a ratio of sums on
    the liability scale); the parts are corrected for noise bias with the jackknife (B theta - (B - 1) mean of the replicates).
    S is used only where the trait has heritable spread (one-sided P < ``spread_alpha``); elsewhere it is 0 and the difference
    H - T counts as R. SEs (``*_jse``) are block-jackknife SEs of the pooled ratio with the traits taken as given.
    With ``groups`` (dict trait -> group label), 95% intervals resample the groups of similar traits ``n_boot`` times with
    ``rng`` (one draw per cut-off, in the order of the cut-offs). At the four 1% and 5% extremes with T < 1:
    share_h2 = log H / log T, the share of the lost squared accuracy of a perfect score that is lower heritability, with the
    two ordered splits (1 - H) / (1 - T) and (1 - H) T / H / (1 - T), and shortfall = 1 - sqrt(T) (1 when T <= 0, in the
    estimate and in each bootstrap draw; the percentiles are those of T, mapped).
    Returns a list of rows, one per cut-off."""
    import pandas as pd
    from scipy.stats import norm

    ts = [res["cutoffs"][0]["trait"] for res in results]
    if len(set(ts)) != len(ts):
        raise ValueError("each trait may be pooled once")
    C = pd.DataFrame([row for res in results for row in res["cutoffs"]])
    REP = {res["cutoffs"][0]["trait"]: res["replicates"] for res in results}
    # the replicates of all traits pair block by block (one SNP set); they weigh blocks by size when all share the sizes
    sizes_of = [REP[t][2] if len(REP[t]) > 2 else None for t in ts]
    pooled_sizes = (sizes_of[0] if all(x is not None and np.array_equal(x, sizes_of[0]) for x in sizes_of)
                    else None)
    spread_ok = C[C.cutoff == "hi05"].set_index("trait").h2_spread_z > norm.isf(spread_alpha)
    if groups is not None:
        if rng is None:
            rng = np.random.default_rng(1)
        GR = pd.Series({t: groups[t] for t in ts})
    out = []
    for k in INDICATORS:
        d = C[(C.cutoff == k) & C.trait.isin(ts)].set_index("trait").loc[ts]
        w = d.h2_z.values
        V = d[["H_bc", "T_bc", "S_bc", "R_bc"]].values.copy()
        no = ~spread_ok.loc[ts].values
        V[no, 2] = 0
        V[no, 3] = V[no, 0] - V[no, 1]
        V = V * w[:, None]
        est = V.sum(0) / w.sum()
        e = dict(set=label, n_traits=len(ts), n_with_spread=int((~no).sum()), cutoff=k, percentile=PERCENTILE[k])
        num = 0
        den = 0
        fnum = 0
        fden = 0
        for i_, t in enumerate(ts):
            rr = REP[t][1][k].copy()
            rr = np.column_stack([rr[:, 0], rr[:, 1], 0 * rr[:, 2], rr[:, 0] - rr[:, 1]]) if no[i_] else rr
            num = num + rr * REP[t][0][:, None]
            den = den + REP[t][0]
            if pooled_sizes is not None:
                ff = REP[t][4][k].copy()
                ff = np.array([ff[0], ff[1], 0.0, ff[0] - ff[1]]) if no[i_] else ff
                fnum = fnum + ff * REP[t][3]
                fden = fden + REP[t][3]
        ratio = num / den[:, None]
        js = [float(jack_se(ratio[:, j], None if pooled_sizes is None else fnum[j] / fden, pooled_sizes))
              for j in range(4)]
        for j, q in enumerate(PARTS):
            e[q + "_jse"] = js[j]
        for j, q in enumerate(PARTS):
            e[q] = est[j]
        if groups is not None:
            gi = [np.flatnonzero(GR.loc[ts].values == g) for g in pd.unique(GR.loc[ts].values)]
            VG = np.array([V[j].sum(0) for j in gi])
            wg = np.array([w[j].sum() for j in gi])
            J = rng.integers(0, len(gi), (n_boot, len(gi)))
            B = VG[J].sum(1) / wg[J].sum(1)[:, None]
            for j, q in enumerate(PARTS):
                e[q + "_lo"], e[q + "_hi"] = np.percentile(B[:, j], [2.5, 97.5])
            e["n_groups"] = len(gi)
        if k in TAILS4 and est[1] < 1:
            with np.errstate(invalid="ignore", divide="ignore"):
                e["share_h2"] = np.log(est[0]) / np.log(est[1])      # NaN when T <= 0, as in the bootstrap draws
            e["share_h2_first"] = (1 - est[0]) / (1 - est[1])
            e["share_h2_last"] = (1 - est[0]) * est[1] / est[0] / (1 - est[1])
            e["shortfall"] = 1 - np.sqrt(max(est[1], 0.0))      # T at or below 0: no accuracy, shortfall 1
            if groups is not None:
                with np.errstate(invalid="ignore", divide="ignore"):
                    b = np.log(B[:, 0]) / np.log(B[:, 1])
                e["share_h2_lo"], e["share_h2_hi"] = np.nanpercentile(b, [2.5, 97.5])
                e["shortfall_lo"], e["shortfall_hi"] = np.percentile(1 - np.sqrt(np.maximum(B[:, 1], 0.0)), [2.5, 97.5])
        with np.errstate(invalid="ignore", divide="ignore"):
            e["rg_pooled"] = np.sqrt(est[1] / est[0])   # NaN when T / H < 0
        out.append({k_: (float(v) if isinstance(v, np.floating) else v) for k_, v in e.items()})
    return out
