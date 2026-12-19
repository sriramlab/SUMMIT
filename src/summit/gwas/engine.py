"""The genotype pass of `summit sumstats`.

For each block of variants: count the genotypes of every missingness pattern, decide per variant between the dense
path (decode to float32 rows, one BLAS product for all traits) and the carrier path (sum rows of the trait-and-covariate
matrix over the people who carry the minor allele), then assemble every trait's statistics in float64.

Linear model, per variant and trait: exact least squares with the trait's covariates, PLINK 2's rule for missing calls
(dropped per variant), the same estimates as `plink2 --glm`. Logistic model, per binary trait: the score test from the
null model, U = x'(y - mu), I = x'Wx - |C'x|^2, missing calls set to the mean; P values below 0.05 from the normal
approximation are recomputed by the saddlepoint approximation; pairs with P below the Firth threshold also get
Firth-penalized estimates with the null covariate effects held fixed.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
from scipy import linalg, stats

from .. import gwascore
from .setup import Setup

Z_TRIGGER = float(stats.norm.isf(0.025))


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


class Outputs:
    """Arrays the pass fills: traits x variants."""

    def __init__(self, P: int, T: int, M: int, alloc):
        self.beta = alloc("beta", (P, M), np.float32)
        self.se = alloc("se", (P, M), np.float32)
        self.af = alloc("af", (P, M), np.float32)
        self.n = alloc("n", (P, M), np.int32)
        if T:
            self.z = alloc("logistic_z", (T, M), np.float32)
            self.p = alloc("logistic_p", (T, M), np.float64)
            self.u = alloc("logistic_u", (T, M), np.float32)
            self.info = alloc("logistic_info", (T, M), np.float32)
        self.firth = []


def _empty_vals():
    return np.empty(0, np.uint8)


def run(setup: Setup, opts: Options, outputs: Outputs, log=None, progress_every: float = 30.0,
        variants: tuple[int, int] | None = None) -> dict:
    """Fill ``outputs`` for the .bim variants in the range ``variants`` = (first, stop), stop excluded (default: every
    variant).

    Blocks stay where a run over every variant puts them (multiples of opts.block from the first variant), and a block
    that straddles the range is computed whole, so each variant gets the same arithmetic, bit for bit, as in that run
    (BLAS results depend on which rows share a product). Counts, saddlepoint P values and Firth fits cover the range
    only; output column 0 and Firth variant index 0 are the first variant of the range.
    """
    from ..core.genotype import BedFile

    bed = BedFile(setup.files.bed, setup.n_fam, len(setup.bim))
    n, P = setup.n, setup.P
    K = setup.Z.shape[1]
    k = K - 1
    T = setup.log_index.size
    dtype = np.float32 if opts.precision == "single" else np.float64
    W_ols = np.ascontiguousarray(np.column_stack([setup.Ytilde, setup.Cc]).astype(dtype))
    Cc_w = np.ascontiguousarray(setup.Cc.astype(dtype))
    chunk = opts.dense_chunk if dtype == np.float32 else n
    corr_mats = [(ix, (sg[:, None] * setup.Cc[ix]).astype(dtype)) for ix, sg in setup.corr_rows]
    A = setup.atom_start.size - 1
    G = setup.group_start.size - 1
    O = setup.O.astype(np.float64)
    OG = setup.OG.astype(np.float64)
    if T:
        r_cols = [T]
        widths = [blk.shape[1] for blk in setup.C_blocks]
        Wb = np.ascontiguousarray(np.column_stack([setup.resid] + setup.C_blocks + [setup.weight]).astype(dtype))
        c_off = np.r_[T, T + np.cumsum(widths)]
        w_off = T + int(np.sum(widths))
        Wt = np.ascontiguousarray(setup.weight.astype(dtype))
        mu_c = np.ascontiguousarray(setup.mu)
        y_c = np.ascontiguousarray(setup.ybin)
        kept_mask = np.ascontiguousarray(setup.colmask[setup.log_index])
        whole = np.array([0, n], np.int32)
    stats_out = {"variants": 0, "dense": 0, "sparse": 0, "downdates": 0, "spa": 0, "spa_fast": 0, "spa_failed": 0,
                 "firth": 0, "firth_failed": 0}
    timing = {"count": 0.0, "fill": 0.0, "products": 0.0, "assemble": 0.0, "downdate": 0.0, "spa": 0.0, "firth": 0.0}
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

        # ---------------------------------------------------------------- logistic model
        if T:
            L_idx = setup.log_index
            Pb = np.zeros((b, Wb.shape[1]))
            Psq = np.zeros((b, T))
            if nd:
                Xd = dense if dtype == np.float32 else dense.astype(np.float64)
                Pb[dense_idx] = _product(Xd, Wb, 0, n, chunk)
                Psq[dense_idx] = _product(Xd * Xd, Wt, 0, n, chunk)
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
            Vw = Psq - Pb[:, w_off:w_off + T] ** 2 / setup.weight_sum[None, :]
            valid = (mac >= opts.min_mac) & (centered[:, L_idx] > 1e-8) & (I > 0) & (Vw <= opts.vif * I)
            safe_I = np.where(valid, I, 1.0)
            z = np.where(valid, U / np.sqrt(safe_I), np.nan)
            p = np.where(valid, 2.0 * stats.norm.sf(np.abs(z)), np.nan)
            t7 = time.perf_counter()
            if opts.spa:
                vv, jj = np.nonzero(valid & (np.abs(np.nan_to_num(z)) > Z_TRIGGER) & inside[:, None])
                if vv.size:
                    bx = _beta_x(setup, cx, vv, jj, K)
                    fast = (maf_l[vv, jj] < opts.spa_fast_maf).astype(np.uint8)
                    pv = np.empty(vv.size)
                    gwascore.spa_batch(vv.astype(np.int32), jj.astype(np.int32), fast, dense, slot, car_ptr, car_idx,
                                       car_val, mis_ptr, mis_idx, mean_x, setup.Z, mu_c, setup.eta, setup.sp0, bx,
                                       np.ascontiguousarray(U[vv, jj]), np.ascontiguousarray(safe_I[vv, jj]),
                                       setup.muZ, pv, opts.threads)
                    failed = pv < 0
                    p[vv[~failed], jj[~failed]] = pv[~failed]
                    stats_out["spa"] += int(vv.size)
                    stats_out["spa_fast"] += int(fast.sum())
                    stats_out["spa_failed"] += int(failed.sum())
            t8 = time.perf_counter()
            if opts.firth_threshold > 0:
                vv, jj = np.nonzero(valid & (np.nan_to_num(p, nan=1.0) < opts.firth_threshold) & inside[:, None])
                if vv.size:
                    if opts.firth == "exact":
                        # all covariates refitted; started from the one-step estimate U / I
                        start = U[vv, jj] / safe_I[vv, jj]
                        fb = np.empty(vv.size)
                        lrt = np.empty(vv.size)
                        var = np.empty(vv.size)
                        conv = np.empty(vv.size, np.uint8)
                        gwascore.firth_exact_batch(vv.astype(np.int32), jj.astype(np.int32), dense, slot, car_ptr,
                                                   car_idx, car_val, mis_ptr, mis_idx, mean_x, setup.Z, mu_c, y_c,
                                                   kept_mask, setup.null_coef, np.ascontiguousarray(start), fb, lrt,
                                                   var, conv, 100, 5.0, opts.threads)
                    else:
                        bx = _beta_x(setup, cx, vv, jj, K)
                        fb = np.empty(vv.size)
                        lrt = np.empty(vv.size)
                        conv = np.empty(vv.size, np.uint8)
                        gwascore.firth_batch(vv.astype(np.int32), jj.astype(np.int32), dense, slot, car_ptr,
                                             car_idx, car_val, mis_ptr, mis_idx, mean_x, setup.Z, mu_c, setup.eta,
                                             y_c, bx, fb, lrt, conv, 50, 5.0, opts.threads)
                    sgn = np.where(f[vv], -1.0, 1.0)
                    for q in range(vv.size):
                        outputs.firth.append((j0 - first + int(vv[q]), int(jj[q]), float(sgn[q] * fb[q]),
                                              float(lrt[q]), bool(conv[q])))
                    stats_out["firth"] += int(vv.size)
                    stats_out["firth_failed"] += int((conv == 0).sum())
            t9 = time.perf_counter()
            sgn = np.where(f, -1.0, 1.0)[:, None]
            outputs.z[:, c0:c1] = (z * sgn)[lo:hi].T
            outputs.p[:, c0:c1] = p[lo:hi].T
            outputs.u[:, c0:c1] = np.where(valid, U * sgn, np.nan)[lo:hi].T
            outputs.info[:, c0:c1] = np.where(valid, I, np.nan)[lo:hi].T
            timing["spa"] += t8 - t7
            timing["firth"] += t9 - t8
            timing["products"] += t7 - t6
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
    stats_out["timing"] = timing
    return stats_out


def _product(X: np.ndarray, W: np.ndarray, r0: int, r1: int, chunk: int) -> np.ndarray:
    """X[:, r0:r1] @ W[r0:r1] in float64, from products over at most ``chunk`` people each."""
    out = np.zeros((X.shape[0], W.shape[1]))
    for a in range(int(r0), int(r1), max(1, int(chunk))):
        e = min(int(r1), a + int(chunk))
        out += X[:, a:e] @ W[a:e]
    return out


def _beta_x(setup: Setup, cx, vv, jj, K) -> np.ndarray:
    """H_t^{-1} Z'W_t x for each pair, on all K columns (zero on columns the trait leaves out)."""
    out = np.zeros((vv.size, K))
    for j in np.unique(jj):
        sel = np.flatnonzero(jj == j)
        L = setup.L[j]
        coef = linalg.solve_triangular(L.T, cx[j][vv[sel]].T, lower=False).T
        out[np.ix_(sel, setup.kept[j])] = coef
    return np.ascontiguousarray(out)
