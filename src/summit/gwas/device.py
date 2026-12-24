"""The genotype pass of `summit sumstats` on one or more GPUs.

It computes the statistics of `summit.gwas.engine` from sums over people. x is the count of .bim column-5 alleles less its
mean m over the people analysed, and 0 at a missing call. Traits observed in the same people share a pattern of missing
values with its covariates z; y is a trait's residual after them (0 for people without the trait) and o = 1 for the people
of a pattern. A block of variants then needs, by variant,

    over everyone               sum x y  (trait),   sum o x z  (pattern, covariate),   sum o [two alleles]  (pattern)
    over the missing calls      sum y z,  sum y^2  (trait),   sum o z z'  (pattern)

and the engine's least squares follow: x and x less a constant have the same residual after an intercept, and a missing call
leaves the regression by taking its person out of every sum. A score test with residuals r and weights w needs sum x r,
sum w x z and sum w x^2, where 0 stands for the mean that replaces a missing call.

The saddlepoint P values of common variants are computed on the GPU too. Those of rare variants, for which the carriers
suffice, and the Firth fits run on the host, for the variants with a pair that needs them.

The sums over everyone are exact products of rounded columns. Those over the missing calls are floating-point products of
small matrices with a row for each person without a call, in the precision of the traits.

Blocks go to the GPUs in turn, and each is computed whole by one of them. The exact products do not depend on the block; the
others may round differently in blocks of another size.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import time
from typing import Iterator, Sequence

import numpy as np

from ..core.blocks import BlockPipeline, block_width
from ..core.devices import free_device_memory
from ..core.genotype import open_genotypes
from ..core.products import FINE, PERSON_CHUNK, STANDARD, ProductError, factor_type, open_products
from . import families as families_mod
from .engine import Options, Outputs, decode, new_summary
from .linear import inverse_factors, linear_statistics
from .setup import Setup, missing_patterns

WIDEST_BLOCK = 8192


class Inputs:
    """What the pass takes from the traits and covariates: the people in the order of the genotype file, and the traits
    by their pattern of missing values. `opts` is that of the run, with the number of variants per block filled in."""

    def __init__(self, setup: Setup, opts: Options, devices: Sequence[str]) -> None:
        self.setup = setup
        self.order = np.argsort(setup.rows)
        self.rows = setup.rows[self.order]
        first, self.of = missing_patterns(setup.obs)                      # each trait's pattern
        self.member = setup.obs[:, first][self.order].astype(np.float64)
        self.people = self.member.sum(axis=0)
        self.everyone = bool(self.member.all())
        self.rank = np.array([design.design_rank for design in setup.designs], np.float64)[first]
        self.mask = setup.colmask[first].astype(np.float64)
        self.gram = setup.H[first]                                        # identity on the covariates a pattern lacks
        factors, self.pivots, _ = inverse_factors(np, self.gram)
        self.factors = factors * self.mask[:, None, :]
        shared = np.bincount(self.of)
        by_pattern = np.split(np.argsort(self.of, kind="stable"), np.cumsum(shared)[:-1])
        self.sharing = [(np.flatnonzero(shared == count), np.stack([by_pattern[d] for d in np.flatnonzero(shared == count)]))
                        for count in np.unique(shared)]                   # patterns with as many traits, and those traits
        k, d = setup.Z.shape[1], first.size
        self.pairs = k * (k + 1) // 2 < k * d                             # the smaller way to hold the products z z' o
        self.digits = STANDARD if opts.precision == "single" else FINE
        self.opts = opts if opts.block else replace(opts, block=self._width(free_device_memory(devices)))

    def _width(self, free_bytes: int) -> int:
        """Variants per block on GPUs with `free_bytes` of memory."""
        setup = self.setup
        n, k, d, p = setup.n, setup.Z.shape[1], self.people.size, setup.P
        tested = sum(models.T for models in setup.score)
        held = (factor_type(self.digits)().nbytes * (2 * p + k)           # the traits, once more while they are placed
                + 8 * (k + d + 6 + 3 * tested + 2 * k * len(setup.score)))
        sums = 20 * p + 12 * k * d + 12 * d + tested * (8 * k + 24)       # values per variant, of 8 bytes
        return block_width(free_bytes, fixed=n * held + (4 << 30),
                           each=(setup.n_fam + 3 * n) // 4 + 3 * min(n, PERSON_CHUNK) + 8 * sums, widest=WIDEST_BLOCK,
                           what=f"the genotype pass for {n:,} people, {p} trait(s) and {k} covariate columns",
                           less="Give fewer traits at a time")


@dataclass
class _Scores:
    """A family's statistics for a block (traits x variants, effects per .bim column-5 allele), and what its calibration
    and refit need of the variants `rows`."""
    z: np.ndarray
    p: np.ndarray
    u: np.ndarray
    info: np.ndarray
    valid: np.ndarray
    maf: np.ndarray
    calibrated: np.ndarray              # pairs whose P value the GPU replaced
    failed: np.ndarray                  # and those where it could not
    rows: np.ndarray
    packed: np.ndarray
    adjusted: list                      # per trait: rows x covariates, C'x of the minor-allele count


class _Family:
    """The columns of one score-test family on a GPU."""

    def __init__(self, inputs: Inputs, models, products) -> None:
        xp, order = products.xp, inputs.order
        self.models, self.xp = models, xp
        self.residuals = products.columns(models.resid[order])
        self.weights = products.columns(models.weight[order], inputs.setup.Z[order])           # covariate x trait
        size = inputs.setup.Z.shape[1]
        factors = np.zeros((models.T, size, size))                        # L^-1 on the covariates each trait keeps
        for factor, lower, kept in zip(factors, models.L, models.kept):
            factor[np.ix_(kept, kept)] = np.linalg.inv(lower)
        self.factors = xp.asarray(factors)
        self.weight_sum = xp.asarray(models.weight_sum)[:, None]
        self.of = xp.asarray(inputs.of[models.index])
        self.index = xp.asarray(models.index)
        self.calibration = models.family.device_calibration(products, models, order, inputs.setup.obs[order][:, models.index],
                                                            self.weights.right)


class _Worker:
    """The pass on one GPU. Its methods run on the GPU's own thread."""

    def __init__(self, inputs: Inputs, device: str) -> None:
        setup, order = inputs.setup, inputs.order
        self.inputs = inputs
        p = self.p = open_products(device, setup.n_fam, inputs.rows, ddof=0)
        xp = self.xp = p.xp
        z = setup.Z[order]
        self.traits = p.columns(setup.Ytilde[order], z, digits=inputs.digits)                  # covariate x trait
        self.design = p.columns(inputs.member, z)                                               # covariate x pattern
        self.families = [_Family(inputs, models, p) for models in setup.score]
        self.of = xp.asarray(inputs.of)
        self.people, self.rank, self.ypy = (xp.asarray(v)[:, None] for v in (inputs.people, inputs.rank, setup.yPy))
        self.factors, self.mask = xp.asarray(inputs.factors), xp.asarray(inputs.mask)
        self.gram, self.pivots = xp.asarray(inputs.gram), xp.asarray(inputs.pivots)
        self.sharing = [(xp.asarray(patterns), xp.asarray(traits)) for patterns, traits in inputs.sharing]
        # What each person adds to the checks of _over_missing, and the size of the terms behind it.
        y, member = self.traits.left, self.design.left
        sums = lambda values, of=lambda v: v: of(values).sum(axis=1, dtype=xp.float64)
        patterns, z = member.sum(axis=1), self.design.right
        self.expected = xp.stack([sums(z) * patterns, sums(y), sums(y, xp.square)], axis=1)
        self.terms = xp.stack([sums(z, xp.abs) * patterns, sums(y, xp.abs), self.expected[:, 2]], axis=1)

    def block(self, packed: np.ndarray) -> dict:
        p, xp, inputs = self.p, self.xp, self.inputs
        block = p.block(packed)
        products = p.transpose(replace(block, inverse_sd=np.ones(block.width)), (self.traits, 0, 1), self.design,
                               *(columns for family in self.families for columns in (family.residuals, family.weights)))
        u = next(products)[0]                                             # trait x variant
        cross = next(products).transpose(1, 0, 2)                         # pattern x covariate x variant
        tests = [(next(products)[0], next(products)) for _ in self.families]

        # Two alleles, counted for each pattern and weighted for each score test, with the shift that makes the sum of
        # w x^2 out of them (Products.transpose_squares).
        mean = xp.asarray(block.mean)
        shift = 0.5 * (block.mean - np.square(block.mean))
        requests = [] if inputs.everyone else [(self.design, 0, 1)]
        requests += [(family.weights, 0, 1) for family in self.families]
        doubled = p.transpose(p.two_alleles(block, -shift), *requests) if requests else iter(())
        if inputs.everyone:
            called, alleles, twos = (xp.asarray(count, dtype=xp.float64)[None] for count in (
                block.observed, block.heterozygous + 2 * block.homozygous, block.homozygous))
        else:
            called = self.people - p.missing_sums(block, (self.design, 0, 1))[0]
            alleles = xp.rint(cross[:, 0] + mean * called)
            twos = xp.rint(next(doubled)[0] - xp.asarray(shift) * called)

        # The minor allele among everyone analysed: its count, and the sum of squares about its mean.
        copies = block.heterozygous + 2 * block.homozygous
        flip = copies > block.observed
        minor_mean = np.where(flip, 2 * block.observed - copies, copies) / np.maximum(block.observed, 1.0)
        flipped, about = xp.asarray(flip), xp.asarray(minor_mean)
        s = xp.where(flipped, 2.0 * called - alleles, alleles)
        ss = s + 2.0 * xp.where(flipped, called - alleles + twos, twos)
        centred = ss - 2.0 * about * s + about * about * called

        xpx = centred - xp.square(self.factors @ cross).sum(axis=1)
        ypy = xp.repeat(self.ypy, block.width, axis=1)
        rank = xp.repeat(self.rank, block.width, axis=1)
        for at in self._tiles(p.n - block.observed):
            self._drop(block, at, cross, centred, u, xpx, ypy, rank)
        of = self.of
        beta, se, spread = linear_statistics(xp, u, xpx[of], ypy, called[of], s[of], ss[of], rank[of], inputs.opts.vif)
        out = {"beta": p.to_host(beta.astype(xp.float32)), "se": p.to_host(se.astype(xp.float32)),
               "called": p.to_host(called), "alleles": p.to_host(alleles)}
        del beta, se, u, xpx, ypy, rank, cross
        out["scores"] = [self._score(family, *test, 2.0 * next(doubled)[0] + (1.0 - 2.0 * mean) * test[1][0], block, packed,
                                     flip, minor_mean, s, called, spread[family.index])
                         for family, test in zip(self.families, tests)]
        return out

    def _tiles(self, lost: np.ndarray) -> Iterator[np.ndarray]:
        """The variants with missing calls in groups that fit the working memory, those with the most missing calls first,
        so that the variants of a group have about as many."""
        order = np.argsort(-lost, kind="stable")[: np.count_nonzero(lost)]
        k, d, traits = self.mask.shape[1], self.mask.shape[0], self.of.size
        self.per_call = 8 * (3 * k + 2 * d + 8 + min(k * d, k * (k + 1) // 2)) + 2 * self.traits.left.itemsize * traits
        lo = 0
        while lo < order.size:
            each = int(lost[order[lo]]) * self.per_call + 8 * (6 * d * k * k + 5 * k * traits)
            hi = lo + max(1, self.p.scratch_bytes // each)
            yield order[lo:hi]
            lo = hi

    def _over_missing(self, block, at: np.ndarray):
        """Sums over the people without a call at each of the variants `at`: z z' (variant x pattern x k x k), z y (variant x
        k x trait) and y^2 (variant x trait), as products of matrices with a row for each such person, padded with zeros.

        The sums over traits, and over patterns and the last k, are checked against sums over people."""
        p, xp = self.p, self.xp
        z, y, member, kind = self.design.right, self.traits.left, self.design.left, self.traits.left.dtype
        (d, k), traits, width = self.mask.shape, y.shape[1], at.size
        lost = p.n - block.observed[at]
        longest = int(lost.max())
        listed = xp.arange(longest) < xp.asarray(lost)[:, None]
        people = xp.zeros((width, longest), dtype=xp.int64)
        people.reshape(-1)[xp.flatnonzero(listed)] = p.missing_people(block, at)
        rounding = float(np.finfo(kind).eps) * (longest + k * d + traits)
        a, b = (xp.asarray(side) for side in np.tril_indices(k))
        for _ in range(2):
            gram, f, squares = xp.zeros((width, d, k, k)), xp.zeros((width, k, traits)), xp.zeros((width, traits))
            expected, terms = xp.zeros((2, width, k, 3))
            step = max(1, p.scratch_bytes // (width * self.per_call))
            for lo in range(0, longest, step):
                rows, on = people[:, lo: lo + step], listed[:, lo: lo + step, None]
                zm = z[rows] * on
                across = zm.swapaxes(1, 2)
                expected += across @ self.expected[rows]
                terms += xp.abs(across) @ self.terms[rows]
                if self.inputs.pairs:
                    value = (member[rows] * on).swapaxes(1, 2) @ (zm[..., a] * zm[..., b])
                    gram[:, :, a, b] += value
                    gram[:, :, b, a] = gram[:, :, a, b]
                else:
                    value = across @ (member[rows][..., None] * zm[..., None, :]).reshape(width, -1, d * k)
                    gram += value.reshape(width, k, d, k).swapaxes(1, 2)
                ym = y[rows] * on
                f += across.astype(kind) @ ym
                squares += xp.square(ym, out=ym).sum(axis=1, dtype=xp.float64)
            found = xp.stack([gram.sum(axis=(1, 3)), f.sum(axis=2)], axis=2)
            sound = (bool((xp.abs(found - expected[..., :2]) <= rounding * terms[..., :2]).all())
                     and bool((xp.abs(squares.sum(axis=1) - expected[:, 0, 2]) <= rounding * terms[:, 0, 2]).all()))
            p.checks["checked_products"] += 1
            if sound:
                return gram, f, squares
            p.checks["recomputed_products"] += 1
        raise ProductError(f"{p.device}: the sums over missing calls failed their check twice; the GPU or its memory is not "
                           "reliable")

    def _drop(self, block, at: np.ndarray, cross, centred, u, xpx, ypy, rank) -> None:
        """Take the people without a call out of the regressions of the variants `at`."""
        xp, width = self.xp, at.size
        gram, f, squares = self._over_missing(block, at)
        at = xp.asarray(at)
        gram = self.gram - gram * (self.mask[:, :, None] * self.mask[:, None, :])
        factors, _, left_out = inverse_factors(xp, gram, self.pivots)
        factors *= self.mask[:, None, :]
        x = (factors @ cross[:, :, at].transpose(2, 0, 1)[..., None])[..., 0]                     # variant x pattern x k
        xpx[:, at] = centred[:, at] - xp.square(x).sum(axis=-1).T
        rank[:, at] -= left_out.T
        f = f.swapaxes(1, 2)                                              # variant x trait x k
        ypy[:, at] -= squares.T
        for patterns, traits in self.sharing:                             # y of traits x patterns, the same number of traits each
            y = f[:, traits] @ factors[:, patterns].swapaxes(-1, -2)      # variant x pattern x trait x k
            rows = traits.reshape(-1, 1)
            u[rows, at] += (y * x[:, patterns, None]).sum(axis=-1).reshape(width, -1).T
            ypy[rows, at] -= xp.square(y).sum(axis=-1).reshape(width, -1).T

    def _score(self, family: _Family, u, weighted, squares, block, packed, flip, minor_mean, s, called, spread) -> _Scores:
        """`weighted` is sum w x z (covariate x trait x variant) and `squares` sum w x^2 (trait x variant)."""
        p, xp, models, opts = self.p, self.xp, family.models, self.inputs.opts
        adjusted = family.factors @ weighted.transpose(1, 0, 2)           # trait x covariate x variant
        info = squares - xp.square(adjusted).sum(axis=1)
        maf, valid, safe, z = families_mod.score_statistics(
            xp, u, info, squares - xp.square(weighted[0]) / family.weight_sum, s[family.of], called[family.of], spread, opts)
        z, valid, u, info, maf = (p.to_host(value) for value in (z, valid, u, xp.where(valid, info, 1.0), maf))
        values = families_mod.normal_p(z)
        calibrated = models.family.device_pairs(valid, z, maf, opts)
        failed = np.zeros_like(calibrated)
        traits, variants = np.nonzero(calibrated)
        if traits.size:
            on_covariates = (family.factors.swapaxes(-1, -2) @ adjusted)[xp.asarray(traits), :, xp.asarray(variants)]
            found = family.calibration.p_values(block, variants, traits, u[calibrated], info[calibrated], on_covariates)
            failed[calibrated] = np.isnan(found)
            values[calibrated] = np.where(np.isnan(found), values[calibrated], found)
        rows = np.flatnonzero(models.family.candidates(valid, z, values, calibrated, opts).any(axis=0))
        parts = []
        if rows.size:
            sign = np.where(flip[rows], -1.0, 1.0)
            for value, kept, lower in zip(p.to_host(adjusted[:, :, xp.asarray(rows)]), models.kept, models.L):
                part = (value[kept] * sign).T
                part[:, 0] += minor_mean[rows] * lower[0, 0]              # C'1 is the first row of L' (the intercept is kept)
                parts.append(np.ascontiguousarray(part))
        return _Scores(z, values, u, info, valid, maf, calibrated, failed, rows, packed[rows].copy(), parts)


def run(inputs: Inputs, outputs: Outputs, devices: Sequence[str], log=None, progress_every: float = 30.0,
        variants: tuple[int, int] | None = None) -> dict:
    """As `engine.run`, on `devices`."""
    setup, opts = inputs.setup, inputs.opts
    total = len(setup.bim)
    first, stop = (0, total) if variants is None else (int(variants[0]), int(variants[1]))
    if not 0 <= first < stop <= total:
        raise ValueError(f"variant range {first}..{stop} is outside the {total} variants")
    summary, timing = new_summary()
    began = last = time.perf_counter()
    of, people = inputs.of, inputs.people

    def keep(j0: int, j1: int):
        def store(result: dict) -> None:
            nonlocal last
            lo, hi = max(first, j0) - j0, min(stop, j1) - j0              # rows of the block inside the range
            at, inside = slice(j0 + lo - first, j0 + hi - first), slice(lo, hi)
            called, alleles = result["called"][:, inside], result["alleles"][:, inside]
            outputs.beta[:, at], outputs.se[:, at] = result["beta"][:, inside], result["se"][:, inside]
            outputs.af[:, at] = np.where(called > 0, alleles / np.maximum(2.0 * called, 1.0), np.nan).astype(np.float32)[of]
            outputs.n[:, at] = called.astype(np.int32)[of]
            summary["variants"] += hi - lo
            summary["dense"] += hi - lo
            summary["downdates"] += int((called < people[:, None]).sum(axis=1) @ np.bincount(of))
            for models, scores in zip(setup.score, result["scores"]):
                for key, value in models.family.device_counts(scores.calibrated[:, inside], scores.failed[:, inside]).items():
                    summary[key] += value
                if scores.rows.size:
                    _finish(setup, opts, models, scores, j0 - first, (lo, hi), outputs, summary, timing)
                arrays = outputs.score[models.family.name]
                for name, value in (("z", scores.z), ("p", scores.p), ("u", np.where(scores.valid, scores.u, np.nan)),
                                    ("info", np.where(scores.valid, scores.info, np.nan))):
                    arrays[name][:, at] = value[:, inside]
            if log and time.perf_counter() - last > progress_every:
                log.info(f"{at.stop} of {stop - first} variants")
                last = time.perf_counter()
        return store

    genotypes = open_genotypes(setup.files, setup.n_fam, total)
    try:
        pipeline = BlockPipeline(devices, lambda index: _Worker(inputs, devices[index]), genotypes,
                                 reader_threads=max(1, min(16, opts.threads)))
    except BaseException:
        genotypes.close()
        raise
    try:
        for j0 in range(first - first % opts.block, stop, opts.block):
            j1 = min(total, j0 + opts.block)
            pipeline.submit(j0, j1, lambda worker, packed: worker.block(packed), then=keep(j0, j1))
        pipeline.wait()
        checks = pipeline.evidence()
        if log:
            log.info(f"{checks['checked_products']} matrix products passed their integrity check, "
                     f"{checks['recomputed_products']} after being computed again")
    finally:
        pipeline.close()
    timing["products"] = time.perf_counter() - began - sum(timing.values())
    summary["timing"] = timing
    return summary


def _finish(setup, opts, models, scores: _Scores, offset: int, inside: tuple[int, int], outputs, summary, timing) -> None:
    """The family's calibration and refit of a block, on the host: changes scores.p."""
    rows = scores.rows
    d = decode(setup, opts, scores.packed, timing)
    sign = np.where(d.flip, -1.0, 1.0)[:, None]
    u, info, z, p, valid, maf, calibrated = (np.ascontiguousarray(value[:, rows].T) for value in (
        scores.u, scores.info, scores.z, scores.p, scores.valid, scores.maf, scores.calibrated))
    families_mod.calibrate_and_refit(
        families_mod.ScoreBlock(setup, models, opts, d.dense, d.slot, d.car_ptr, d.car_idx, d.car_val, d.mis_ptr, d.mis_idx,
                                d.mean_x, d.flip, maf, u * sign, info, scores.adjusted, valid,
                                (rows >= inside[0]) & (rows < inside[1]), z * sign, p, rows + offset, calibrated),
        outputs.refits[models.family.name], summary, timing)
    scores.p[:, rows] = p.T
