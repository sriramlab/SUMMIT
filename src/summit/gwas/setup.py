"""Everything the genotype pass needs that does not depend on genotypes: the people analysed and their order, the
trait-missingness atoms and anchor groups, per-trait covariate designs and residualized traits, and the null logistic
models of binary traits.

People are analysed when they have every covariate and at least one trait. Traits keep their own missing values.
People are ordered by anchor group, then atom (people with the same pattern of missing traits), then .fam order, so that
each atom and each group is a contiguous range. A group's products are shared by every trait its anchor pattern
observes; people whose pattern differs from their anchor's are corrected individually (section 9.6 of the design notes).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy import linalg

from ..core import design as core_design
from ..core import genotype as core_genotype
from ..core import tables as core_tables
from .null import fit_logistic_null


@dataclass
class TraitDesign:
    name: str
    model: str                     # "linear" or "logistic"
    n: int
    design_rank: int               # covariate columns kept, including the intercept (SUMMIT's COV_RANK is this minus 1)
    dropped: tuple[str, ...]
    n_cases: int | None = None
    n_controls: int | None = None


@dataclass
class Setup:
    files: core_genotype.BedFiles
    bim: object
    n_fam: int
    rows: np.ndarray               # .fam row of each analysis position
    row_byte: np.ndarray
    row_shift: np.ndarray
    traits: list
    designs: list
    Y: np.ndarray                  # n x P values (binary traits coded 0/1), NaN where missing
    obs: np.ndarray                # n x P bool
    atom_start: np.ndarray         # A + 1
    O: np.ndarray                  # A x P uint8: atom observes trait
    group_start: np.ndarray        # G + 1
    OG: np.ndarray                 # G x P uint8: anchor pattern of group
    corr_ptr: np.ndarray           # n + 1
    corr_trait: np.ndarray
    corr_sign: np.ndarray
    corr_rows: list                # per trait: (positions, signs) where the person differs from the anchor
    cov_names: tuple
    Cc: np.ndarray                 # n x k standardized covariates (no intercept), float64
    Z: np.ndarray                  # n x K = [1, Cc]
    colmask: np.ndarray            # P x K uint8 columns kept per trait
    H: np.ndarray                  # P x K x K masked (identity on dropped columns)
    Hinv: np.ndarray
    Ytilde: np.ndarray             # n x P residuals within each trait's people, 0 elsewhere
    yPy: np.ndarray
    n_trait: np.ndarray
    logistic: np.ndarray           # P bool
    log_index: np.ndarray          # indices of logistic traits
    mu: np.ndarray = field(default=None)       # n x T null probabilities (0 outside the trait's people)
    resid: np.ndarray = field(default=None)    # n x T  y - mu
    weight: np.ndarray = field(default=None)   # n x T  mu (1 - mu)
    ybin: np.ndarray = field(default=None)     # n x T
    C_blocks: list = field(default=None)       # per logistic trait: n x r_t, W Z_t L^-T (0 outside)
    L: list = field(default=None)              # per logistic trait: Cholesky factor of Z_t' W Z_t
    kept: list = field(default=None)           # per logistic trait: kept columns of Z
    muZ: np.ndarray = field(default=None)      # T x K  sum_i mu_i z_i over the trait's people
    weight_sum: np.ndarray = field(default=None)  # T  sum_i mu_i (1 - mu_i)
    eta: np.ndarray = field(default=None)      # n x T  logit(mu) (0 outside the trait's people)
    null_coef: np.ndarray = field(default=None)  # T x K  null logistic coefficients on Z (0 on columns not kept)
    sp0: np.ndarray = field(default=None)      # T  sum_i log(1 + exp(eta_i)) over the trait's people

    @property
    def n(self) -> int:
        return int(self.rows.size)

    @property
    def P(self) -> int:
        return len(self.traits)


def prepare(geno: str, pheno: str, traits: Sequence[str] | None, covar: str | None,
            covariates: Sequence[str] | None = None, categorical: Sequence[str] = (), keep: str | None = None,
            binary: bool | Sequence[str] = False, missing: Sequence[str] = core_tables.DEFAULT_MISSING,
            anchor_min: int = 512, log=None) -> Setup:
    """binary: False (linear model only), True (the logistic model too for every trait coded 0/1 or 1/2), or the
    names of the traits that get it."""
    files = core_genotype.resolve_bed(geno, "summit sumstats")
    bim = core_genotype.read_bim(files.bim)
    fid, iid = core_genotype.read_fam(files.fam)
    n_fam = fid.size
    ph = core_tables.read_table(pheno, columns=traits, missing=missing, label="--pheno")
    trait_names = list(ph.columns)
    if not trait_names:
        raise core_tables.TableError(f"{ph.source} has no trait columns")
    Y_all, counts = ph.align(fid, iid)
    if log:
        log.info(f"phenotypes: {len(trait_names)} trait(s); {counts['matched']} of {ph.n_rows} people are in the "
                 f"genotype files")
    if covar is not None:
        cv = core_tables.read_table(covar, columns=covariates, categorical=categorical, missing=missing,
                                    label="--covar")
        C_all, ccounts = cv.align(fid, iid)
        cov_names = cv.columns
        if log:
            log.info(f"covariates: {len(cov_names)} column(s); {ccounts['matched']} of {cv.n_rows} people are in the "
                     f"genotype files")
    else:
        C_all = np.empty((n_fam, 0))
        cov_names = ()
    use = np.all(np.isfinite(C_all), axis=1) & np.any(np.isfinite(Y_all), axis=1)
    if keep is not None:
        use &= core_tables.keep_mask(core_tables.read_keep(keep), fid, iid)
    rows0 = np.flatnonzero(use)
    if rows0.size < 10:
        raise core_tables.TableError(f"only {rows0.size} people have every covariate and at least one trait")
    logistic = np.zeros(len(trait_names), dtype=bool)
    for name in select_binary(ph, binary, log):
        if name not in trait_names:
            raise core_tables.TableError(f"binary trait {name!r} is not among the traits analysed")
        logistic[trait_names.index(name)] = True
    Yr = Y_all[rows0]
    for t in np.flatnonzero(logistic):
        Yr[:, t] = core_tables.binary_coding(Yr[:, t])
    obs_r = np.isfinite(Yr)

    # atoms (identical missingness patterns), numbered by decreasing size; anchors are the atoms of at least
    # anchor_min people (at least one), and every atom joins the anchor nearest in Hamming distance
    key = np.packbits(obs_r, axis=1)
    _, atom, asize = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    atom = atom.ravel()
    order_size = np.argsort(-asize, kind="stable")
    rank_of = np.empty_like(order_size)
    rank_of[order_size] = np.arange(order_size.size)
    atom = rank_of[atom]
    asize = asize[order_size]
    first = np.zeros(asize.size, np.int64)
    first[atom[::-1]] = np.arange(atom.size)[::-1]
    usig = obs_r[first]
    nbig = max(1, int((asize >= anchor_min).sum()))
    dist = (usig[:, None, :] != usig[None, :nbig, :]).sum(2)
    anchor_of = np.argmin(dist, axis=1)
    anchor_of[:nbig] = np.arange(nbig)
    order = np.lexsort((rows0, atom, anchor_of[atom]))
    rows = rows0[order]
    atom_s = atom[order]
    change = np.r_[0, np.flatnonzero(np.diff(atom_s)) + 1, atom_s.size]
    atom_start = change.astype(np.int32)
    O = usig[atom_s[atom_start[:-1]]].astype(np.uint8)
    obs = obs_r[order]
    Y = Yr[order]
    group_s = anchor_of[atom_s]
    gchange = np.r_[0, np.flatnonzero(np.diff(group_s)) + 1, group_s.size]
    group_start = gchange.astype(np.int32)
    gids = group_s[gchange[:-1]]
    OG = usig[gids].astype(np.uint8)
    group_of_row = np.repeat(np.arange(gids.size), np.diff(gchange))
    differs = obs != OG[group_of_row].astype(bool)
    corr_rows = []
    for t in range(len(trait_names)):
        ix = np.flatnonzero(differs[:, t]).astype(np.int64)
        corr_rows.append((ix, np.where(obs[ix, t], 1, -1).astype(np.int8)))
    per_row = differs.sum(1)
    corr_ptr = np.r_[0, np.cumsum(per_row)].astype(np.int64)
    r_idx, t_idx = np.nonzero(differs)
    corr_trait = t_idx.astype(np.int32)
    corr_sign = np.where(obs[r_idx, t_idx], 1, -1).astype(np.int8)
    n = rows.size
    if log:
        log.info(f"{n} people analysed; {atom_start.size - 1} pattern(s) of missing traits in "
                 f"{group_start.size - 1} group(s) of people with the same covariate design; "
                 f"{int(per_row.sum())} individual corrections")

    # covariates standardized over the analysed people; the intercept is column 0
    C = C_all[rows]
    k = C.shape[1]
    mean = C.mean(0) if k else np.empty(0)
    sd = C.std(0) if k else np.empty(0)
    sd_safe = np.where(sd > 0, sd, 1.0)
    Cc = (C - mean) / sd_safe if k else np.empty((n, 0))
    Z = np.column_stack([np.ones(n), Cc])
    K = Z.shape[1]
    names = ("intercept",) + tuple(cov_names)
    P = len(trait_names)
    colmask = np.zeros((P, K), np.uint8)
    H = np.zeros((P, K, K))
    Hinv = np.zeros((P, K, K))
    Ytilde = np.zeros((n, P))
    yPy = np.zeros(P)
    n_trait = obs.sum(0).astype(np.int64)
    designs = []
    for t, name in enumerate(trait_names):
        s = obs[:, t]
        if n_trait[t] < K + 2:
            raise core_tables.TableError(f"trait {name!r} has {int(n_trait[t])} people, too few for {K} covariate columns")
        Zs = Z[s]
        kept = core_design.independent_columns(Zs, first=0)
        colmask[t, kept] = 1
        Hk = Zs[:, kept].T @ Zs[:, kept]
        Ht = np.eye(K)
        Ht[np.ix_(kept, kept)] = Hk
        H[t] = Ht
        Hinv[t] = np.linalg.inv(Ht)
        Q, _ = np.linalg.qr(Zs[:, kept])
        y = Y[s, t]
        res = y - Q @ (Q.T @ y)
        Ytilde[s, t] = res
        yPy[t] = float(res @ res)
        dropped = tuple(names[j] for j in range(1, K) if not colmask[t, j])
        d = TraitDesign(name, "logistic" if logistic[t] else "linear", int(n_trait[t]), int(kept.size), dropped)
        if logistic[t]:
            d.n_cases = int(y.sum())
            d.n_controls = int(y.size - y.sum())
        designs.append(d)
        if log and dropped:
            log.info(f"trait {name!r}: covariate(s) {', '.join(dropped)} constant or collinear among its people; left out")

    setup = Setup(files, bim, n_fam, rows, (rows >> 2).astype(np.uint32), ((rows & 3) << 1).astype(np.uint8),
                  trait_names, designs, Y, obs, atom_start, O, group_start, OG, corr_ptr, corr_trait, corr_sign,
                  corr_rows, tuple(cov_names), Cc, np.ascontiguousarray(Z), colmask, H, Hinv, Ytilde, yPy, n_trait,
                  logistic, np.flatnonzero(logistic))
    if logistic.any():
        _prepare_logistic(setup, names, log)
    return setup


def select_binary(table: core_tables.ParticipantTable, binary: bool | Sequence[str], log=None) -> list:
    """Traits that get the logistic model (see prepare)."""
    if binary is not True and binary:
        return list(binary)
    coded = []
    for name in table.columns:
        values = table.column(name)
        observed = set(np.unique(values[np.isfinite(values)]).tolist())
        if len(observed) == 2 and (observed <= {0.0, 1.0} or observed <= {1.0, 2.0}):
            coded.append(name)
    if not binary:
        if coded and log:
            log.info(f"{len(coded)} trait(s) coded as case/control ({', '.join(coded[:5])}"
                     f"{', ...' if len(coded) > 5 else ''}) get the linear-probability model only; add the keyword "
                     "binary for logistic tests")
        return []
    if not coded:
        raise core_tables.TableError("binary was asked for, but no trait is coded 0/1 (or PLINK's 1/2)")
    others = len(table.columns) - len(coded)
    if others and log:
        log.info(f"{others} trait(s) are not coded 0/1 or 1/2 and get the linear model only")
    return coded


def _prepare_logistic(setup: Setup, names: Sequence[str], log=None) -> None:
    n, K = setup.Z.shape
    T = setup.log_index.size
    mu = np.zeros((n, T))
    resid = np.zeros((n, T))
    weight = np.zeros((n, T))
    ybin = np.zeros((n, T))
    C_blocks, L_list, kept_list = [], [], []
    muZ = np.zeros((T, K))
    null_coef = np.zeros((T, K))
    for j, t in enumerate(setup.log_index):
        s = setup.obs[:, t]
        kept = np.flatnonzero(setup.colmask[t])
        Zt = setup.Z[np.ix_(s, kept)]
        y = setup.Y[s, t]
        null = fit_logistic_null(Zt, y, [names[c] for c in kept], trait=setup.traits[t])
        m = null.mu
        null_coef[j, kept] = null.coefficients
        w = m * (1.0 - m)
        mu[s, j] = m
        resid[s, j] = y - m
        weight[s, j] = w
        ybin[s, j] = y
        Hw = (Zt * w[:, None]).T @ Zt
        L = linalg.cholesky(Hw, lower=True)
        Cb = np.zeros((n, kept.size))
        Cb[s] = linalg.solve_triangular(L, (Zt * w[:, None]).T, lower=True).T
        C_blocks.append(Cb)
        L_list.append(L)
        kept_list.append(kept)
        muZ[j] = m @ setup.Z[s]
        if log:
            log.info(f"trait {setup.traits[t]!r}: {setup.designs[t].n_cases} cases, {setup.designs[t].n_controls} "
                     f"controls; null logistic model converged in {null.iterations} iterations")
    setup.mu, setup.resid, setup.weight, setup.ybin = mu, resid, weight, ybin
    setup.C_blocks, setup.L, setup.kept, setup.muZ = C_blocks, L_list, kept_list, muZ
    setup.weight_sum = weight.sum(0)
    setup.null_coef = null_coef
    with np.errstate(divide="ignore"):
        eta = np.where(mu > 0, np.log(mu) - np.log1p(-mu), 0.0)
    setup.eta = np.ascontiguousarray(eta)
    setup.sp0 = np.array([np.logaddexp(0.0, eta[setup.obs[:, t], j]).sum() for j, t in enumerate(setup.log_index)])
