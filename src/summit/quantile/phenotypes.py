"""Rank-function phenotypes of one trait for the cross-quantile genetic covariance.

Eleven phenotypes per trait, all functions of the rank of the trait within a stratum:

  z                     rank-based inverse normal score, Phi^-1((rank - 0.5) / n_stratum)
  lo01 lo05 lo20        1 if the rank is in the lowest 1, 5 or 20% of the stratum
  hi50 hi20 hi05 hi01   1 if the rank is in the highest 50, 20, 5 or 1% of the stratum
  hz2                   (z^2 - 1) / sqrt(2), the second normalized Hermite polynomial (spread; even)
  hz3                   (z^3 - 3 z) / sqrt(6), the third normalized Hermite polynomial (odd)
  expz                  exp(z)

An indicator at level tau regressed on genotype is, up to a constant, the score of quantile regression at tau, and ranking
within strata makes the quantile the conditional quantile given the stratum.

Two definitions of the rank:

* scale-free (``scale_free_phenotypes``): ranks of the raw trait within strata, with ties ordered at random by a seeded
  stream. The phenotypes are then exactly invariant to any monotone transformation of the trait, and covariates enter only
  through the GWAS. With an age column the strata are single years of age (within groups such as sex); years at the two ends
  are pooled until every group has at least 2,000 people there, and if a year still has fewer than 1,000 people of a group,
  adjacent years are merged from the youngest until every bin holds at least 2,000 of each group (``year_of_age_bins``).
* residual (``residual_phenotypes``): average ranks of the OLS residual of the trait on covariates, within groups by age band.
"""
from __future__ import annotations

import zlib

import numpy as np

LEVELS = (("lo01", 0.01), ("lo05", 0.05), ("lo20", 0.20), ("hi50", 0.50), ("hi20", 0.20), ("hi05", 0.05),
          ("hi01", 0.01))
INDICATORS = tuple(n for n, _ in LEVELS)
FRACTION = dict(LEVELS)
SMOOTH = ("hz2", "hz3", "expz")
SUFFIXES = ("z",) + INDICATORS + SMOOTH            # 11 phenotypes per trait, in this order
TAILS4 = ("lo01", "lo05", "hi05", "hi01")
PERCENTILE = dict(lo01=1, lo05=5, lo20=20, hi50=50, hi20=80, hi05=95, hi01=99)
SIGN = {k: (-1 if k.startswith("lo") else 1) for k in INDICATORS}   # sign that makes +1 the expected rg at both ends
DEFAULT_SEED = 20261214
AGE_EDGES = (45, 50, 55, 60, 65)                   # residual definition: <45, 45-49, 50-54, 55-59, 60-64, >=65
MIN_STRATUM = 1000


def phenotype_names(trait):
    """The 11 phenotype names of a trait, ``<trait>_<suffix>``, in the order of SUFFIXES."""
    return [f"{trait}_{s}" for s in SUFFIXES]


def rank_phenotypes(values, strata=None, *, min_stratum=MIN_STRATUM):
    """The 11 rank-function phenotypes of ``values`` (finite, 1-d) with average ranks within ``strata`` (labels of the same
    length, or None for one stratum). Returns a dict suffix -> array in the order of SUFFIXES.

    Every stratum needs at least ``min_stratum`` people (1,000 by default, so that a 1% tail holds at least 10), and the
    fraction of people above each cut-off must be within 2 x (number of strata) / n of its nominal value."""
    from scipy.stats import norm, rankdata

    values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if not np.isfinite(values).all():
        raise ValueError("values must be finite (remove missing values before ranking)")
    n = len(values)
    strata = np.zeros(n, dtype=np.int64) if strata is None else np.asarray(strata)
    if strata.shape != (n,):
        raise ValueError("strata must have one label per value")
    z = np.empty(n)
    ind = {nm: np.zeros(n) for nm in INDICATORS}
    labels = np.unique(strata)
    for s in labels:
        m = np.flatnonzero(strata == s)
        ns = len(m)
        if ns < min_stratum:
            raise ValueError(f"a stratum holds {ns} people; at least {min_stratum} are needed for a 1% tail")
        rk = rankdata(values[m])
        z[m] = norm.ppf((rk - 0.5) / ns)
        for nm in INDICATORS:
            k = FRACTION[nm]
            ind[nm][m] = (rk <= k * ns) if nm.startswith("lo") else (rk > (1 - k) * ns)
    out = {"z": z}
    for nm in INDICATORS:
        if not abs(ind[nm].mean() - FRACTION[nm]) < 2.0 * len(labels) / n + 1e-9:
            raise ValueError(f"{nm}: fraction {ind[nm].mean():.6f} is too far from {FRACTION[nm]} (ties at the cut-off?)")
        out[nm] = ind[nm]
    out["hz2"] = (z ** 2 - 1) / np.sqrt(2.0)
    out["hz3"] = (z ** 3 - 3 * z) / np.sqrt(6.0)
    out["expz"] = np.exp(z)
    return out


def group_codes(*columns):
    """Integer codes 0..k-1 of the combinations of one or more label columns (sorted order), or None without columns."""
    columns = [np.asarray(c) for c in columns if c is not None]
    if not columns:
        return None
    code = np.zeros(len(columns[0]), dtype=np.int64)
    for c in columns:
        if c.shape != code.shape:
            raise ValueError("grouping columns must have one label per person")
        _, inv = np.unique(c, return_inverse=True)
        code = code * (int(inv.max()) + 1) + inv.reshape(-1)
    return np.unique(code, return_inverse=True)[1].reshape(-1).astype(np.int64)


def year_of_age_bins(age, groups=None, *, min_end=2000, min_cell=1000):
    """Age bins of the scale-free definition: single years of age (floor), with the years at each end pooled until the
    cumulative count reaches ``min_end`` in every group (``groups``: integer codes, or None for one group). If a (bin, group)
    cell is still below ``min_cell``, the single years are instead merged in order from the youngest until every bin holds at
    least ``min_end`` people of each group; a short last bin joins the one before.
    Returns (bin per person, info dict with the end years ``lo`` and ``hi`` and ``merged``)."""
    import pandas as pd

    age = np.asarray(age, dtype=float)
    if age.ndim != 1 or not np.isfinite(age).all():
        raise ValueError("age must be finite and one-dimensional")
    n = len(age)
    ay = np.floor(age).astype(int)
    gx = np.zeros(n, dtype=int) if groups is None else np.asarray(groups).astype(int)
    if gx.shape != (n,):
        raise ValueError("groups must have one code per person")
    cnt = pd.crosstab(ay, gx)
    cl = cnt.cumsum()
    cu = cnt[::-1].cumsum()[::-1]
    lows = cl.index[(cl >= min_end).all(axis=1)]
    highs = cu.index[(cu >= min_end).all(axis=1)]
    if len(lows) == 0 or len(highs) == 0:
        raise ValueError(f"a group has fewer than {min_end} people")
    lo = int(lows[0])
    hi = int(highs[-1])
    if not lo < hi:
        raise ValueError(f"too few people to pool the end years to {min_end} per group (ends {lo} and {hi})")
    ayc = np.clip(ay, lo, hi)
    merged = False
    if pd.crosstab(ayc, gx).values.min() < min_cell:
        lab = {}
        cur = []
        acc = np.zeros(cnt.shape[1])
        k = 0
        for yv in cnt.index.values:
            cur.append(yv)
            acc += cnt.loc[yv].values
            if (acc >= min_end).all():
                for c_ in cur:
                    lab[c_] = k
                k += 1
                cur = []
                acc[:] = 0
        if k < 1:
            raise ValueError(f"fewer than {min_end} people of a group")
        for c_ in cur:
            lab[c_] = k - 1
        ayc = np.array([lab[v] for v in ay])
        merged = True
    return ayc, {"lo": lo, "hi": hi, "merged": merged, "n_bins": int(len(np.unique(ayc)))}


def tie_broken_ranks(values, name, seed=DEFAULT_SEED):
    """Ranks 0..n-1 of ``values`` with ties ordered at random, by a stream seeded with (seed, CRC-32 of ``name``), so that
    every cut-off holds its exact fraction of each stratum and a trait's order is reproducible."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    u = np.random.default_rng([int(seed), zlib.crc32(str(name).encode())]).random(n)
    o = np.lexsort((u, values))
    yr = np.empty(n)
    yr[o] = np.arange(n)
    return yr


def scale_free_phenotypes(values, *, name, age=None, groups=None, seed=DEFAULT_SEED, min_end=2000, min_cell=1000,
                          min_stratum=MIN_STRATUM):
    """The 11 phenotypes from ranks of the raw trait within ``groups`` (integer codes or None) by single year of ``age``
    (``year_of_age_bins``; omit ``age`` to rank within groups only). Ties are ordered at random (``tie_broken_ranks``).
    Returns (dict suffix -> array, stratum code per person, info dict)."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("trait values must be finite and one-dimensional")
    info = {"definition": "scale-free"}
    bins = None
    if age is not None:
        bins, b = year_of_age_bins(age, groups, min_end=min_end, min_cell=min_cell)
        info.update(b)
    strata = group_codes(groups, bins)
    ph = rank_phenotypes(tie_broken_ranks(values, name, seed), strata, min_stratum=min_stratum)
    return ph, strata, info


def residual_phenotypes(values, covariates, *, age=None, groups=None, age_edges=AGE_EDGES, min_stratum=MIN_STRATUM):
    """The 11 phenotypes from average ranks of the OLS residual of the trait on ``covariates`` (n x k, an intercept is
    added), within ``groups`` by age band (``np.digitize(age, age_edges)``; omit ``age`` to rank within groups only).
    Returns (dict suffix -> array, stratum code per person, info dict with the covariate R^2)."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    cov = np.asarray(covariates, dtype=float).reshape(n, -1)
    if not (np.isfinite(values).all() and np.isfinite(cov).all()):
        raise ValueError("trait values and covariates must be finite")
    X = np.column_stack([np.ones(n), cov])
    if np.linalg.matrix_rank(X) != X.shape[1]:
        raise ValueError("covariates not of full rank")
    b, *_ = np.linalg.lstsq(X, values, rcond=None)
    res = values - X @ b
    info = {"definition": "residual", "r2_covariates": float(1 - res.var() / values.var())}
    band = None if age is None else np.digitize(np.asarray(age, dtype=float), list(age_edges))
    strata = group_codes(groups, band)
    ph = rank_phenotypes(res, strata, min_stratum=min_stratum)
    return ph, strata, info


def write_phenotypes(prefix, fid, iid, name, ph):
    """Write the phenotypes of trait ``name`` (participant-level files):

    PREFIX.pheno.tsv               FID IID and the 11 phenotypes, for a GWAS (plink2 --pheno); the 0/1 indicators are coded
                                   0.25/1.25 so that plink2 treats them as quantitative and fits linear regression
    PREFIX.<phenotype>.pheno.tsv   FID IID PHENO for each phenotype, exact 0/1 indicators (SUMMIT --pheno-rg)
    Returns the paths written."""
    import pandas as pd

    names = phenotype_names(name)
    if list(ph) != list(SUFFIXES):
        raise ValueError("phenotypes must be the 11 rank functions in the order of SUFFIXES")
    P = pd.DataFrame({"FID": np.asarray(fid, dtype=str), "IID": np.asarray(iid, dtype=str)})
    for nm, s in zip(names, ph):
        P[nm] = ph[s]
    paths = []
    for nm, s in zip(names, ph):
        path = f"{prefix}.{nm}.pheno.tsv"
        P[["FID", "IID", nm]].rename(columns={nm: "PHENO"}).to_csv(
            path, sep="\t", index=False, float_format="%.0f" if s in INDICATORS else "%.7g")
        paths.append(path)
    Q = P.copy()
    for nm, s in zip(names, ph):
        if s in INDICATORS:
            Q[nm] = Q[nm] + 0.25
    Q.to_csv(f"{prefix}.pheno.tsv", sep="\t", index=False, float_format="%.7g")
    return [f"{prefix}.pheno.tsv"] + paths


def summarize(name, ph, strata, info, values=None):
    """Aggregate description of a phenotype set (no participant-level content): sizes, strata and counts above each cut-off."""
    from scipy.stats import skew

    n = len(ph["z"])
    sizes = np.unique(np.zeros(n) if strata is None else strata, return_counts=True)[1]
    row = {"trait": name, "definition": info.get("definition", ""), "n": int(n), "n_strata": int(len(sizes)),
           "min_stratum_n": int(sizes.min()), "max_stratum_n": int(sizes.max())}
    for key in ("lo", "hi", "merged", "n_bins", "r2_covariates"):
        if key in info:
            row[{"lo": "end_year_low", "hi": "end_year_high", "merged": "years_merged", "n_bins": "n_age_bins"}.get(key, key)] = \
                info[key]
    if values is not None:
        values = np.asarray(values, dtype=float)
        row.update(raw_mean=float(values.mean()), raw_sd=float(values.std()), raw_skew=float(skew(values)),
                   n_tied_raw=int(n - len(np.unique(values))))
    row.update(z_mean=float(ph["z"].mean()), z_sd=float(ph["z"].std()))
    for s in INDICATORS:
        row[f"n_{s}"] = int(ph[s].sum())
    return row
