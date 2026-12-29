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

from .. import gwascore
from ..core.design import inverse_factors
from . import families as families_mod
from .families import Z_TRIGGER  # noqa: F401  (kept importable from here)
from .linear import KEPT_VARIATION, linear_statistics
from .setup import Setup


@dataclass
class Options:
    block: int = 0                     # variants per block; 0: run_sumstats chooses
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
    device: str = "cpu"                # where the genotype products run (summit.core.devices.DEVICE_HELP)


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


def new_summary(setup=None) -> tuple[dict, dict]:
    """The counts and timings of a pass at 0, with the keys of the registered families in a fixed order. A family that is
    always counted has its keys whether or not it has traits here; the others only when `setup` has traits of theirs."""
    counts = {"variants": 0, "dense": 0, "sparse": 0, "downdates": 0}
    timing = {"count": 0.0, "fill": 0.0, "products": 0.0, "assemble": 0.0, "downdate": 0.0}
    used = set() if setup is None else {models.family.name for models in setup.score}
    for family in families_mod.registered():
        if not family.always_counted and family.name not in used:
            continue
        counts.update({key: 0 for key in family.counts})
        timing.update({key: 0.0 for key in (family.calibration_timing, family.refit_timing) if key})
    return counts, timing


def _empty_vals():
    return np.empty(0, np.uint8)


@dataclass
class Decoded:
    """The genotypes of a block of variants on the host, as minor-allele counts."""
    counts: np.ndarray | None          # variants x atoms x (called, heterozygous, two A1 alleles, missing)
    flip: np.ndarray                   # True where the minor allele is A2
    mean_x: np.ndarray                 # mean count over the people analysed
    sparse: np.ndarray                 # on the carrier path
    dense: np.ndarray                  # the other variants, decoded (float32, 0 at a missing call)
    slot: np.ndarray                   # each variant's row of `dense`, or -1
    car_ptr: np.ndarray                # carriers of the variants on the carrier path, and their counts
    car_idx: np.ndarray
    car_val: np.ndarray
    mis_ptr: np.ndarray                # people without a call, of every variant
    mis_idx: np.ndarray


def decode(setup: Setup, opts: Options, packed: np.ndarray, timing: dict) -> Decoded:
    t0 = time.perf_counter()
    b, n = len(packed), setup.n
    counts = np.empty((b, setup.atom_start.size - 1, 4), np.int32)
    flip = np.empty(b, np.uint8)
    gwascore.count_block(packed, setup.row_byte, setup.row_shift, setup.atom_start, counts, flip, opts.threads)
    t1 = time.perf_counter()
    called, het, two, missing = (part.astype(np.float64).sum(1) for part in np.moveaxis(counts, -1, 0))
    two = np.where(flip, called - het - two, two)
    total = het + 2.0 * two
    maf = np.where(called > 0, total / np.maximum(2.0 * called, 1.0), 0.0)
    mean_x = np.where(called > 0, total / np.maximum(called, 1.0), 0.0)
    sparse = maf < opts.sparse_maf
    dense_idx = np.flatnonzero(~sparse)
    slot = np.full(b, -1, np.int32)
    slot[dense_idx] = np.arange(dense_idx.size, dtype=np.int32)
    car_ptr = np.r_[0, np.cumsum(np.where(sparse, het + two, 0).astype(np.int64))].astype(np.int64)
    mis_ptr = np.r_[0, np.cumsum(missing.astype(np.int64))].astype(np.int64)
    car_idx = np.empty(car_ptr[-1], np.int32)
    car_val = np.empty(car_ptr[-1], np.uint8)
    mis_idx = np.empty(mis_ptr[-1], np.int32)
    dense = np.empty((dense_idx.size, n), np.float32)
    gwascore.fill_block(packed, setup.row_byte, setup.row_shift, flip, slot, dense, car_ptr, car_idx, car_val,
                        mis_ptr, mis_idx, opts.threads)
    timing["count"] += t1 - t0
    timing["fill"] += time.perf_counter() - t1
    return Decoded(counts, flip.astype(bool), mean_x, sparse, dense, slot, car_ptr, car_idx, car_val, mis_ptr, mis_idx)


class FileBlocks:
    """The variants of the genotype files of `setup`, decoded a block at a time."""

    def __init__(self, setup: Setup, opts: Options) -> None:
        from ..core.genotype import open_genotypes
        self.setup, self.opts = setup, opts
        self.files = open_genotypes(setup.files, setup.n_fam, len(setup.bim))
        self.has = setup.O.astype(np.float64)

    def sums(self, block: Decoded):
        """Over the people of each trait: those with a call, their minor alleles and the squares, their A1 alleles, and the
        people without a call (variants x traits)."""
        called, het, a1, missing = np.moveaxis(block.counts.astype(np.float64), -1, 0)
        minor = np.where(block.flip[:, None], called - het - a1, a1)
        return (called @ self.has, (het + 2.0 * minor) @ self.has, (het + 4.0 * minor) @ self.has, (het + 2.0 * a1) @ self.has,
                missing @ self.has)

    def __call__(self, start: int, stop: int, timing: dict) -> Decoded:
        self.packed = np.ascontiguousarray(self.files.variant_bytes(start, stop))
        return decode(self.setup, self.opts, self.packed, timing)

    def close(self) -> None:
        self.files.require_unchanged()
        self.files.close()


def run(setup: Setup, opts: Options, outputs: Outputs, log=None, progress_every: float = 30.0,
        variants: tuple[int, int] | None = None, source=None, pairs=None) -> dict:
    """Fill ``outputs`` for the .bim variants in the range ``variants`` = (first, stop), stop excluded (default: every
    variant).

    Blocks stay where a run over every variant puts them (multiples of opts.block from the first variant), and a block
    that straddles the range is computed whole, so each variant gets the same arithmetic, bit for bit, as in that run
    (BLAS and LAPACK results depend on which rows share a product or a solve; families calibrate and refit every pair of
    such a block for the same reason). Counts and Firth rows cover the range only; output column 0 and Firth variant
    index 0 are the first variant of the range.

    ``source(start, stop, timing)`` gives the Decoded rows start to stop - 1 of `setup.bim`, and its `sums` their counts: by
    default the variants of the genotype files (FileBlocks). Sums of rare variants (summit.genes) come from elsewhere.

    ``pairs`` (summit.gwas.related.PairProducts) collects the products of the genotypes of related people.
    """
    source = source or FileBlocks(setup, opts)
    n, P = setup.n, setup.P
    K = setup.Z.shape[1]
    k = K - 1
    dtype = np.float32 if opts.precision == "single" else np.float64
    W_ols = np.ascontiguousarray(np.column_stack([setup.Ytilde, setup.Cc]).astype(dtype))
    Cc_w = np.ascontiguousarray(setup.Cc.astype(dtype))
    chunk = opts.dense_chunk if dtype == np.float32 else n
    corr_mats = [(ix, (sg[:, None] * setup.Cc[ix]).astype(dtype)) for ix, sg in setup.corr_rows]
    G = setup.group_start.size - 1
    OG = setup.OG.astype(np.float64)
    # per score-test family: the product columns [r | C | w] of its traits
    columns = []
    for models in setup.score:
        T = models.T
        blocks = [families_mod.weighted_covariates(setup, models, j) for j in range(T)]
        widths = [blk.shape[1] for blk in blocks]
        Wb = np.ascontiguousarray(np.column_stack([models.resid] + blocks + [models.weight]).astype(dtype))
        del blocks
        c_off = np.r_[T, T + np.cumsum(widths)]
        w_off = T + int(np.sum(widths))
        Wt = np.ascontiguousarray(models.weight.astype(dtype))
        L_idx = models.index
        columns.append((models, T, Wb, c_off, w_off, Wt, L_idx))
    pivots = np.ascontiguousarray(inverse_factors(np, setup.H)[1])
    rank = np.array([d.design_rank for d in setup.designs], np.float64)
    whole = np.array([0, n], np.int32)
    stats_out, timing = new_summary(setup)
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
        d = source(j0, j1, timing)
        f, dense, slot, mean_x = d.flip, d.dense, d.slot, d.mean_x
        car_ptr, car_idx, car_val, mis_ptr, mis_idx = d.car_ptr, d.car_idx, d.car_val, d.mis_ptr, d.mis_idx
        sparse, dense_idx = d.sparse, np.flatnonzero(~d.sparse)
        nd = dense_idx.size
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
        if pairs is not None:
            _add_pairs(pairs, setup, source.packed, d, Vg, opts, lo, hi)
        t3 = time.perf_counter()

        # ---------------------------------------------------------------- linear model assembly
        nobs_t, s_t, ss_t, a1_t, mis_t = source.sums(d)
        w = np.empty((b, P, K))
        w[..., 0] = s_t
        if k:
            w[..., 1:] = np.einsum("bgk,gp->bpk", Vg, OG) + corr
        w *= setup.colmask[None, :, :]
        Hw = np.einsum("pkl,bpl->bpk", setup.Hinv, w)
        xPx = ss_t - np.einsum("bpk,bpk->bp", w, Hw)
        u = score.copy()
        yy = np.broadcast_to(setup.yPy, (b, P)).copy()
        lost = np.zeros((b, P))                                # covariates without variation among the people called
        t4 = time.perf_counter()
        if mis_ptr[-1]:
            gwascore.ols_missing_downdate(mis_ptr, mis_idx, setup.Z, np.ascontiguousarray(setup.Ytilde),
                                          setup.group_start, setup.OG, setup.corr_ptr, setup.corr_trait,
                                          setup.corr_sign, setup.colmask, setup.H, pivots, KEPT_VARIATION,
                                          np.ascontiguousarray(w), np.ascontiguousarray(ss_t), setup.yPy, u, xPx, yy,
                                          lost, opts.threads)
            stats_out["downdates"] += int((mis_t[lo:hi] > 0).sum())
        t5 = time.perf_counter()
        beta, se, centered = linear_statistics(np, u, xPx, yy, nobs_t, s_t, ss_t, rank - lost, opts.vif)
        sign = np.where(f, -1.0, 1.0)[:, None]
        outputs.beta[:, c0:c1] = (beta * sign)[lo:hi].T
        outputs.se[:, c0:c1] = se[lo:hi].T
        outputs.af[:, c0:c1] = np.where(nobs_t > 0, a1_t / np.maximum(2.0 * nobs_t, 1.0), np.nan)[lo:hi].T
        outputs.n[:, c0:c1] = nobs_t[lo:hi].T.astype(np.int32)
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
            Vw = Psq - Pb[:, w_off:w_off + T] ** 2 / models.weight_sum[None, :]
            maf_l, valid, safe_I, z = families_mod.score_statistics(np, U, I, Vw, s_t[:, L_idx], nobs_t[:, L_idx],
                                                                    centered[:, L_idx], opts)
            p = families_mod.normal_p(z)
            t7 = time.perf_counter()
            families_mod.calibrate_and_refit(
                families_mod.ScoreBlock(setup, models, opts, dense, slot, car_ptr, car_idx, car_val, mis_ptr, mis_idx,
                                        mean_x, f, maf_l, U, safe_I, cx, valid, inside, z, p, np.arange(b) + j0 - first,
                                        np.zeros_like(valid), (nobs_t[:, L_idx], s_t[:, L_idx], ss_t[:, L_idx]),
                                        families_mod.unexplained_share(np, xPx, centered, nobs_t, rank - lost)[:, L_idx]),
                outputs.refits[family.name], stats_out, timing)
            sgn = np.where(f, -1.0, 1.0)[:, None]
            arrays = outputs.score[family.name]
            arrays["z"][:, c0:c1] = (z * sgn)[lo:hi].T
            arrays["p"][:, c0:c1] = p[lo:hi].T
            arrays["u"][:, c0:c1] = np.where(valid, U * sgn, np.nan)[lo:hi].T
            arrays["info"][:, c0:c1] = np.where(valid, I, np.nan)[lo:hi].T
            timing["products"] += t7 - ts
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
    source.close()
    stats_out["timing"] = timing
    return stats_out


def _add_pairs(pairs, setup: Setup, packed: np.ndarray, d: Decoded, products: np.ndarray, opts: Options, lo: int, hi: int) -> None:
    """Give the variants lo to hi - 1 of a block to `pairs`. `products` (variants x groups x covariates) are those of the minor-allele
    counts with the covariates."""
    called, het, two, _ = np.moveaxis(d.counts.astype(np.float64), -1, 0).sum(axis=2)
    minor = np.where(d.flip, called - het - two, two)
    cross = np.concatenate([(het + 2.0 * minor)[:, None], products.sum(axis=1)], axis=1)
    present = np.broadcast_to(pairs.total, cross.shape)
    if d.mis_ptr[-1]:
        absent = np.zeros((len(cross), 1, cross.shape[1]))
        gwascore.csr_product(d.mis_ptr, d.mis_idx, _empty_vals(), False, setup.Z, np.array([0, setup.n], np.int32), absent, opts.tile,
                             opts.threads)
        present = present - absent[:, 0]
    cross -= d.mean_x[:, None] * present
    spread = het + 4.0 * minor - called * np.square(d.mean_x)
    sign = np.where(d.flip, -1.0, 1.0)
    pairs.add(np.ascontiguousarray(packed[lo:hi]), np.where(d.flip, 2.0 - d.mean_x, d.mean_x)[lo:hi], spread[lo:hi],
              (cross * sign[:, None])[lo:hi])


def _product(X: np.ndarray, W: np.ndarray, r0: int, r1: int, chunk: int) -> np.ndarray:
    """X[:, r0:r1] @ W[r0:r1] in float64, from products over at most ``chunk`` people each."""
    out = np.zeros((X.shape[0], W.shape[1]))
    for a in range(int(r0), int(r1), max(1, int(chunk))):
        e = min(int(r1), a + int(chunk))
        out += X[:, a:e] @ W[a:e]
    return out
