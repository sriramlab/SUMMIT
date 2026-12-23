"""The genotype pass of `summit sumstats`.

For each block of variants: count the genotypes of every missingness pattern, decide per variant between the dense
path (decode to float32 rows, one BLAS product for all traits) and the carrier path (sum rows of the trait-and-covariate
matrix over the people who carry the minor allele), then assemble every trait's statistics in float64.

Linear model, per variant and trait: exact least squares with the trait's covariates, PLINK 2's rule for missing calls
(dropped per variant), the same estimates as `plink2 --glm`. Score-test families (the logistic model for binary traits;
see summit.gwas.families), per trait: the score test from the null model, U = x'(y - mu), I = x'Wx - |C'x|^2, missing
calls set to the mean; then the family's calibration of the P values (the saddlepoint for the logistic model) and its
refit of pairs with small P values (Firth).
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
from scipy import stats

from .. import gwascore
from . import families as families_mod
from .families import Z_TRIGGER  # noqa: F401  (kept importable from here)
from .setup import Setup


@dataclass
class Options:
    block: int = 2048
    threads: int = 1
    precision: str = "single"          # "single" (float32 products) or "double"
    sparse_maf: float = 0.2            # variants below this minor-allele frequency use the carrier path
    vif: float = 50.0
    min_mac: int = 5                   # logistic model
    spa: bool = True
    spa_fast_maf: float = 0.01
    firth_threshold: float = 1e-4
    firth: str = "exact"               # "exact": all covariates refitted; "approx": covariate effects fixed at the null
    tile: int = 1024
    dense_chunk: int = 65536           # people per float32 product; partial products are summed in double


SCORE_DTYPES = {"z": np.float32, "p": np.float64, "u": np.float32, "info": np.float32}


class Outputs:
    """Arrays the pass fills: traits x variants. ``families``: (name, number of traits) of each score-test family;
    its arrays are score[name][role] for the roles z, p, u and info, and its refit rows refits[name]."""

    def __init__(self, P: int, M: int, alloc, families=()):
        self.beta = alloc("beta", (P, M), np.float32)
        self.se = alloc("se", (P, M), np.float32)
        self.af = alloc("af", (P, M), np.float32)
        self.n = alloc("n", (P, M), np.int32)
        self.score = {}
        self.refits = {}
        for name, T in families:
            self.score[name] = {role: alloc(f"{name}_{role}", (T, M), SCORE_DTYPES[role])
                                for role in families_mod.ARRAYS}
            self.refits[name] = []

    def flush(self) -> None:
        for array in [self.beta, self.se, self.af, self.n] + [a for f in self.score.values() for a in f.values()]:
            flush = getattr(array, "flush", None)
            if flush:
                flush()


def _empty_vals():
    return np.empty(0, np.uint8)


def run(setup: Setup, opts: Options, outputs: Outputs, log=None, progress_every: float = 30.0,
        variants: tuple[int, int] | None = None) -> dict:
    """Fill ``outputs`` for the .bim variants in the range ``variants`` = (first, stop), stop excluded (default: every
    variant).

    Blocks stay where a run over every variant puts them (multiples of opts.block from the first variant), and a block
    that straddles the range is computed whole, so each variant gets the same arithmetic, bit for bit, as in that run
    (BLAS and LAPACK results depend on which rows share a product or a solve; families calibrate and refit every pair of
    such a block for the same reason). Counts and Firth rows cover the range only; output column 0 and Firth variant
    index 0 are the first variant of the range.
    """
    from ..core.genotype import open_genotypes

    bed = open_genotypes(setup.files, setup.n_fam, len(setup.bim))
    n, P = setup.n, setup.P
    K = setup.Z.shape[1]
    k = K - 1
    dtype = np.float32 if opts.precision == "single" else np.float64
    W_ols = np.ascontiguousarray(np.column_stack([setup.Ytilde, setup.Cc]).astype(dtype))
    Cc_w = np.ascontiguousarray(setup.Cc.astype(dtype))
    chunk = opts.dense_chunk if dtype == np.float32 else n
    corr_mats = [(ix, (sg[:, None] * setup.Cc[ix]).astype(dtype)) for ix, sg in setup.corr_rows]
    A = setup.atom_start.size - 1
    G = setup.group_start.size - 1
    O = setup.O.astype(np.float64)
    OG = setup.OG.astype(np.float64)
    # per score-test family: the product columns [r | C | w] of its traits
    columns = []
    for models in setup.score:
        T = models.T
        widths = [blk.shape[1] for blk in models.C_blocks]
        Wb = np.ascontiguousarray(np.column_stack([models.resid] + models.C_blocks + [models.weight]).astype(dtype))
        c_off = np.r_[T, T + np.cumsum(widths)]
        w_off = T + int(np.sum(widths))
        Wt = np.ascontiguousarray(models.weight.astype(dtype))
        L_idx = models.index
        columns.append((models, T, Wb, c_off, w_off, Wt, L_idx))
    whole = np.array([0, n], np.int32)
    # the summary and timing keys of every registered family, in a fixed order, whether or not it has traits here
    stats_out = {"variants": 0, "dense": 0, "sparse": 0, "downdates": 0}
    timing = {"count": 0.0, "fill": 0.0, "products": 0.0, "assemble": 0.0, "downdate": 0.0}
    for family in families_mod.registered():
        stats_out.update({key: 0 for key in family.counts})
        timing.update({key: 0.0 for key in (family.calibration_timing, family.refit_timing) if key})
    M = len(setup.bim)
    first, stop = (0, M) if variants is None else (int(variants[0]), int(variants[1]))
    if not 0 <= first < stop <= M:
        raise ValueError(f"variant range {first}..{stop} is outside the {M} variants")
    last = time.perf_counter()
    for j0 in range(first - first % opts.block, stop, opts.block):
        j1 = min(M, j0 + opts.block)
        b = j1 - j0
        lo, hi = max(first, j0) - j0, min(stop, j1) - j0     # rows of the block inside the range
        c0, c1 = j0 + lo - first, j0 + hi - first             # their output columns
        inside = np.zeros(b, dtype=bool)
        inside[lo:hi] = True
        t0 = time.perf_counter()
        packed = np.ascontiguousarray(bed.variant_bytes(j0, j1))
        counts = np.empty((b, A, 4), np.int32)
        flip = np.empty(b, np.uint8)
        gwascore.count_block(packed, setup.row_byte, setup.row_shift, setup.atom_start, counts, flip, opts.threads)
        t1 = time.perf_counter()
        c = counts.astype(np.float64)
        nobs_a, het_a, homa1_a, mis_a = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
        f = flip.astype(bool)
        homminor_a = np.where(f[:, None], nobs_a - het_a - homa1_a, homa1_a)
        s_a = het_a + 2.0 * homminor_a
        ss_a = het_a + 4.0 * homminor_a
        car_a = het_a + homminor_a
        tot_obs = nobs_a.sum(1)
        tot_s = s_a.sum(1)
        maf = np.where(tot_obs > 0, tot_s / np.maximum(2.0 * tot_obs, 1.0), 0.0)
        mean_x = np.where(tot_obs > 0, tot_s / np.maximum(tot_obs, 1.0), 0.0)
        sparse = (maf < opts.sparse_maf)
        dense_idx = np.flatnonzero(~sparse)
        nd = dense_idx.size
        slot = np.full(b, -1, np.int32)
        slot[dense_idx] = np.arange(nd, dtype=np.int32)
        car_count = np.where(sparse, car_a.sum(1), 0).astype(np.int64)
        car_ptr = np.r_[0, np.cumsum(car_count)].astype(np.int64)
        mis_count = mis_a.sum(1).astype(np.int64)
        mis_ptr = np.r_[0, np.cumsum(mis_count)].astype(np.int64)
        car_idx = np.empty(car_ptr[-1], np.int32)
        car_val = np.empty(car_ptr[-1], np.uint8)
        mis_idx = np.empty(mis_ptr[-1], np.int32)
        dense = np.empty((nd, n), np.float32)
        gwascore.fill_block(packed, setup.row_byte, setup.row_shift, flip, slot, dense, car_ptr, car_idx, car_val,
                            mis_ptr, mis_idx, opts.threads)
        t2 = time.perf_counter()

        # ---------------------------------------------------------------- linear model products
        score = np.zeros((b, P))
        Vg = np.zeros((b, G, k))
        corr = np.zeros((b, P, k))
        if nd:
            Xd = dense if dtype == np.float32 else dense.astype(np.float64)
            for g in range(G):
                R = _product(Xd, W_ols, setup.group_start[g], setup.group_start[g + 1], chunk)
                score[dense_idx] += R[:, :P]
                Vg[dense_idx, g] = R[:, P:]
            for t, (ix, cm) in enumerate(corr_mats):
                if ix.size and k:
                    corr[dense_idx, t] = Xd[:, ix] @ cm
        if car_ptr[-1]:
            out = np.zeros((b, G, P + k))
            gwascore.csr_product(car_ptr, car_idx, car_val, False, W_ols, setup.group_start, out, opts.tile,
                                 opts.threads)
            sp = np.flatnonzero(sparse)
            score[sp] += out[sp, :, :P].sum(1)
            Vg[sp] = out[sp, :, P:]
            if setup.corr_ptr[-1] and k:
                cout = np.zeros((b, P, k))
                gwascore.csr_corrections(car_ptr, car_idx, car_val, setup.corr_ptr, setup.corr_trait,
                                         setup.corr_sign, Cc_w, cout, opts.threads)
                corr[sp] += cout[sp]
        t3 = time.perf_counter()

        # ---------------------------------------------------------------- linear model assembly
        s_t = s_a @ O
        ss_t = ss_a @ O
        nobs_t = nobs_a @ O
        mis_t = mis_a @ O
        a1_t = (het_a + 2.0 * homa1_a) @ O
        w = np.empty((b, P, K))
        w[..., 0] = s_t
        if k:
            w[..., 1:] = np.einsum("bgk,gp->bpk", Vg, OG) + corr
        w *= setup.colmask[None, :, :]
        Hw = np.einsum("pkl,bpl->bpk", setup.Hinv, w)
        xPx = ss_t - np.einsum("bpk,bpk->bp", w, Hw)
        u = score.copy()
        yy = np.broadcast_to(setup.yPy, (b, P)).copy()
        t4 = time.perf_counter()
        if mis_ptr[-1]:
            gwascore.ols_missing_downdate(mis_ptr, mis_idx, setup.Z, np.ascontiguousarray(setup.Ytilde),
                                          setup.group_start, setup.OG, setup.corr_ptr, setup.corr_trait,
                                          setup.corr_sign, setup.colmask, setup.H, np.ascontiguousarray(w),
                                          np.ascontiguousarray(ss_t), setup.yPy, u, xPx, yy, opts.threads)
            stats_out["downdates"] += int((mis_t[lo:hi] > 0).sum())
        t5 = time.perf_counter()
        nn = nobs_t
        rank = np.array([d.design_rank for d in setup.designs], np.float64)
        centered = ss_t - s_t * s_t / np.maximum(nn, 1.0)
        ok = (nn > rank[None, :] + 1) & (centered > 1e-8) & (xPx > 1e-9 * np.maximum(ss_t, 1.0))
        ok &= np.where(ok, centered / np.where(ok, xPx, 1.0), np.inf) <= opts.vif
        ok &= np.isfinite(u) & np.isfinite(xPx) & np.isfinite(yy)
        safe_x = np.where(ok, xPx, 1.0)
        beta = np.where(ok, u / safe_x, np.nan)
        df = nn - rank[None, :] - 1.0
        rss = yy - beta * u
        se = np.where(ok, np.sqrt(np.maximum(rss, 0.0) / np.where(ok, df, 1.0) / safe_x), np.nan)
        sign = np.where(f, -1.0, 1.0)[:, None]
        outputs.beta[:, c0:c1] = (beta * sign)[lo:hi].T
        outputs.se[:, c0:c1] = se[lo:hi].T
        outputs.af[:, c0:c1] = np.where(nobs_t > 0, a1_t / np.maximum(2.0 * nobs_t, 1.0), np.nan)[lo:hi].T
        outputs.n[:, c0:c1] = nn[lo:hi].T.astype(np.int32)
        t6 = time.perf_counter()

        # ---------------------------------------------------------------- score-test families
        if columns and nd:
            Xd = dense if dtype == np.float32 else dense.astype(np.float64)
            Xsq = Xd * Xd
        for models, T, Wb, c_off, w_off, Wt, L_idx in columns:
            family = models.family
            ts = time.perf_counter()
            Pb = np.zeros((b, Wb.shape[1]))
            Psq = np.zeros((b, T))
            if nd:
                Pb[dense_idx] = _product(Xd, Wb, 0, n, chunk)
                Psq[dense_idx] = _product(Xsq, Wt, 0, n, chunk)
            if car_ptr[-1]:
                out = np.zeros((b, 1, Wb.shape[1]))
                gwascore.csr_product(car_ptr, car_idx, car_val, False, Wb, whole, out, opts.tile, opts.threads)
                sp = np.flatnonzero(sparse)
                Pb[sp] = out[sp, 0]
                out2 = np.zeros((b, 1, T))
                gwascore.csr_product(car_ptr, car_idx, car_val, True, Wt, whole, out2, opts.tile, opts.threads)
                Psq[sp] = out2[sp, 0]
            if mis_ptr[-1]:
                outm = np.zeros((b, 1, Wb.shape[1]))
                gwascore.csr_product(mis_ptr, mis_idx, _empty_vals(), False, Wb, whole, outm, opts.tile,
                                     opts.threads)
                Pb += mean_x[:, None] * outm[:, 0]
                Psq += (mean_x * mean_x)[:, None] * outm[:, 0, w_off:w_off + T]
            U = Pb[:, :T]
            I = Psq.copy()
            cx = []
            for j in range(T):
                cj = Pb[:, c_off[j]:c_off[j + 1]]
                cx.append(cj)
                I[:, j] -= np.einsum("bk,bk->b", cj, cj)
            s_l = s_t[:, L_idx]
            nobs_l = nobs_t[:, L_idx]
            mac = np.minimum(s_l, 2.0 * nobs_l - s_l)
            maf_l = np.where(nobs_l > 0, s_l / np.maximum(2.0 * nobs_l, 1.0), 0.0)
            # weighted variance of x before covariate adjustment; I below it / vif means x is nearly a covariate
            Vw = Psq - Pb[:, w_off:w_off + T] ** 2 / models.weight_sum[None, :]
            valid = (mac >= opts.min_mac) & (centered[:, L_idx] > 1e-8) & (I > 0) & (Vw <= opts.vif * I)
            safe_I = np.where(valid, I, 1.0)
            z = np.where(valid, U / np.sqrt(safe_I), np.nan)
            p = np.where(valid, 2.0 * stats.norm.sf(np.abs(z)), np.nan)
            t7 = time.perf_counter()
            block = families_mod.ScoreBlock(setup, models, opts, dense, slot, car_ptr, car_idx, car_val, mis_ptr,
                                            mis_idx, mean_x, f, maf_l, U, safe_I, cx, valid, inside, z, p, j0 - first)
            for key, value in family.calibrate(block).items():
                stats_out[key] = stats_out.get(key, 0) + value
            t8 = time.perf_counter()
            for key, value in family.refit(block, outputs.refits[family.name]).items():
                stats_out[key] = stats_out.get(key, 0) + value
            t9 = time.perf_counter()
            sgn = np.where(f, -1.0, 1.0)[:, None]
            arrays = outputs.score[family.name]
            arrays["z"][:, c0:c1] = (z * sgn)[lo:hi].T
            arrays["p"][:, c0:c1] = p[lo:hi].T
            arrays["u"][:, c0:c1] = np.where(valid, U * sgn, np.nan)[lo:hi].T
            arrays["info"][:, c0:c1] = np.where(valid, I, np.nan)[lo:hi].T
            if family.calibration_timing:
                timing[family.calibration_timing] = timing.get(family.calibration_timing, 0.0) + t8 - t7
            if family.refit_timing:
                timing[family.refit_timing] = timing.get(family.refit_timing, 0.0) + t9 - t8
            timing["products"] += t7 - ts
        timing["count"] += t1 - t0
        timing["fill"] += t2 - t1
        timing["products"] += t3 - t2
        timing["assemble"] += (t4 - t3) + (t6 - t5)
        timing["downdate"] += t5 - t4
        n_dense = int((~sparse[lo:hi]).sum())
        stats_out["variants"] += hi - lo
        stats_out["dense"] += n_dense
        stats_out["sparse"] += hi - lo - n_dense
        now = time.perf_counter()
        if log and now - last > progress_every:
            log.info(f"{c1} of {stop - first} variants")
            last = now
    bed.require_unchanged()
    bed.close()
    stats_out["timing"] = timing
    return stats_out


def _product(X: np.ndarray, W: np.ndarray, r0: int, r1: int, chunk: int) -> np.ndarray:
    """X[:, r0:r1] @ W[r0:r1] in float64, from products over at most ``chunk`` people each."""
    out = np.zeros((X.shape[0], W.shape[1]))
    for a in range(int(r0), int(r1), max(1, int(chunk))):
        e = min(int(r1), a + int(chunk))
        out += X[:, a:e] @ W[a:e]
    return out
