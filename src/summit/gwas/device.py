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

The sums over everyone are exact sums of rounded columns. Those over the missing calls are floating-point sums over the
people without a call, with products in the precision of the traits for y z and in float64 for the others.

Blocks go to the GPUs in turn, and each is computed whole by one of them. The exact products do not depend on the block; the
others may round differently in blocks of another size.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import time
from typing import Iterator, Sequence

import numpy as np

from ..core.blocks import BlockPipeline, block_width
from ..core.design import inverse_factors
from ..core.devices import free_device_memory
from ..core.genotype import open_genotypes
from ..core.products import FINE, PERSON_CHUNK, STANDARD, ProductError, factor_type, open_products
from . import families as families_mod
from .engine import Options, Outputs, decode, new_summary
from .linear import KEPT_VARIATION, linear_statistics
from .setup import Setup, missing_patterns

WIDEST_BLOCK = 8192


class Inputs:
    """What the pass takes from the traits and covariates: the people in the order of the genotype file, and the traits
    by their pattern of missing values. `opts` is that of the run, with the number of variants per block filled in.
    `pairs`: the run collects the products of the genotypes of related people."""

    def __init__(self, setup: Setup, opts: Options, devices: Sequence[str], pairs: bool = False) -> None:
        self.setup, self.pairs = setup, pairs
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
        self.digits = STANDARD if opts.precision == "single" else FINE
        self.opts = opts if opts.block else replace(opts, block=self._width(free_device_memory(devices)))

    def _width(self, free_bytes: int) -> int:
        """Variants per block on GPUs with `free_bytes` of memory."""
        setup = self.setup
        n, k, d, p = setup.n, setup.Z.shape[1], self.people.size, setup.P
        tested = sum(models.T for models in setup.score)
        held = (factor_type(self.digits)().nbytes * (2 * p + k)           # the traits, once more while they are placed
                + 8 * (k + d + 5 + 3 * tested + 2 * k * len(setup.score)))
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
    unexplained: np.ndarray | None = None       # families.unexplained_share of the linear model, traits x variants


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
        self.whole = p.columns(np.ones((len(z), 1)), z) if inputs.pairs and not inputs.everyone else None
        self.families = [_Family(inputs, models, p) for models in setup.score]
        self.of = xp.asarray(inputs.of)
        self.people, self.rank = (xp.asarray(v)[:, None] for v in (inputs.people, inputs.rank))
        self.factors, self.mask = xp.asarray(inputs.factors), xp.asarray(inputs.mask)
        self.gram, self.least = xp.asarray(inputs.gram), xp.asarray(KEPT_VARIATION * inputs.pivots)
        self.sharing = [(xp.asarray(patterns), xp.asarray(traits)) for patterns, traits in inputs.sharing]
        # y'y is that of the y held here, whose squares the sums over missing calls take out of it: a person with an extreme y
        # leaves it whole.
        y, z = self.traits.left, self.design.right
        self.ypy = xp.zeros((setup.P, 1))
        # Per person, the sums over (pattern, covariate) of o z, over traits of y and of y^2, and those of |o z| and |y|:
        # what _over_missing checks its sums with, and their rounding.
        self.expected = xp.empty((p.n, 5))
        for lo in range(0, p.n, PERSON_CHUNK):
            at = slice(lo, lo + PERSON_CHUNK)
            trait, square, patterns = y[at].astype(xp.float64), xp.square(y[at], dtype=xp.float64), self.design.left[at].sum(axis=1)
            self.ypy[:, 0] += square.sum(axis=0)
            self.expected[at] = xp.stack([z[at].sum(axis=1) * patterns, trait.sum(axis=1), square.sum(axis=1),
                                          xp.abs(z[at]).sum(axis=1) * patterns, xp.abs(trait).sum(axis=1)], axis=1)
        self.largest = xp.abs(z).max(axis=0)
        # The people whose z z' are summed for a pattern: those outside it, to be taken from the sum over everyone, or those
        # in it when they are fewer. Person i is marked for the patterns marks[start[i]: start[i + 1]].
        fewer = inputs.people < 0.5 * len(inputs.member)
        marked = (inputs.member == 1.0) == fewer
        self.fewer, self.marks = xp.asarray(fewer), xp.asarray(np.nonzero(marked)[1].astype(np.int32))
        self.start = xp.asarray(np.r_[0, np.cumsum(marked.sum(axis=1))].astype(np.int64))

    def block(self, packed: np.ndarray) -> dict:
        p, xp, inputs = self.p, self.xp, self.inputs
        block = p.block(packed)
        products = p.transpose(replace(block, inverse_sd=np.ones(block.width)), (self.traits, 0, 1), self.design,
                               *(columns for family in self.families for columns in (family.residuals, family.weights)),
                               *([] if self.whole is None else [self.whole]))
        u = next(products)[0]                                             # trait x variant
        cross = next(products).transpose(1, 0, 2)                         # pattern x covariate x variant
        tests = [(next(products)[0], next(products)) for _ in self.families]
        over = None if self.whole is None else next(products)[:, 0]       # covariate x variant, over everyone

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
        left = families_mod.unexplained_share(xp, xpx[of], spread, called[of], rank[of])
        out = {"beta": p.to_host(beta.astype(xp.float32)), "se": p.to_host(se.astype(xp.float32)),
               "called": p.to_host(called), "alleles": p.to_host(alleles)}
        if inputs.pairs:                                                  # what summit.gwas.related.PairProducts.add takes
            squares = copies + 2 * block.homozygous - block.observed * np.square(block.mean)
            out["pairs"] = packed, block.mean, squares, p.to_host(cross[0] if self.whole is None else over).T
        del beta, se, u, xpx, ypy, rank, cross
        out["scores"] = [self._score(family, *test, 2.0 * next(doubled)[0] + (1.0 - 2.0 * mean) * test[1][0], block, packed,
                                     flip, minor_mean, s, called, spread[family.index], left[family.index])
                         for family, test in zip(self.families, tests)]
        return out

    def _tiles(self, lost: np.ndarray) -> Iterator[np.ndarray]:
        """The variants with missing calls, as many at a time as the working memory holds sums and missing calls of."""
        at, (d, k) = np.flatnonzero(lost), self.mask.shape
        size = 8 * (5 * d * k * k + 6 * k * self.of.size) + (48 + 64 * self.marks.size // self.p.n) * lost[at]
        while at.size:
            count = max(1, int(np.searchsorted(np.cumsum(size), self.p.scratch_bytes, side="right")))
            yield at[:count]
            at, size = at[count:], size[count:]

    def _over_missing(self, block, at: np.ndarray):
        """Sums over the people without a call at each of the variants `at`: z z' (variant x pattern x k x k), z y (variant x
        k x trait) and y^2 (variant x trait). The sums of these over patterns and k, and over traits, are checked against
        sums over people."""
        p, xp = self.p, self.xp
        z, y = self.design.right, self.traits.left
        (d, k), traits = self.mask.shape, np.arange(self.of.size)
        rounding = float(np.finfo(y.dtype).eps) * (int((p.n - block.observed[at]).max()) + k * d + traits.size)
        for _ in range(2):
            people, offsets = p.missing_people(block, at)
            gram = xp.repeat(p.missing_grams(people, offsets, z)[:, None], d, axis=1)
            if self.marks.size:
                some = p.missing_grams(*p.marked_lists(people, offsets, self.start, self.marks, d), z).reshape(gram.shape)
                gram = xp.where(self.fewer[:, None, None], some, gram - some)
            f = p.missing_products(people, offsets, self.traits.right, y, np.arange(k))
            squares = p.missing_products(people, offsets, y, self.traits.right[:, :1].copy(), traits, traits, wide=True)[..., 0]
            expected = p.missing_products(people, offsets, z, self.expected, np.arange(k))
            found = xp.stack([gram.sum(axis=(1, 3)), f.sum(axis=2)], axis=2)                       # variant x k x 2
            p.checks["checked_products"] += 1
            if (bool((xp.abs(found - expected[..., :2]) <= rounding * self.largest[:, None] * expected[:, :1, 3:]).all())
                    and bool((xp.abs(squares.sum(axis=1) - expected[:, 0, 2]) <= rounding * expected[:, 0, 2]).all())):
                return gram, f, squares
            p.checks["recomputed_products"] += 1
        raise ProductError(f"{p.device}: the sums over missing calls failed their check twice; the GPU or its memory is not "
                           "reliable")

    def _drop(self, block, at: np.ndarray, cross, centred, u, xpx, ypy, rank) -> None:
        """Take the people without a call out of the regressions of the variants `at`."""
        p, xp, width = self.p, self.xp, at.size
        gram, f, squares = self._over_missing(block, at)
        at = xp.asarray(at)
        gram = self.gram - gram * (self.mask[:, :, None] * self.mask[:, None, :])
        ypy[:, at] -= squares.T
        for patterns, traits in self.sharing:                             # traits: patterns x the traits of each
            some, (kinds, each) = patterns[:, None], traits.shape
            sides = xp.empty((width, kinds, gram.shape[-1], 1 + each))
            sides[..., 0] = cross[patterns][:, :, at].transpose(2, 0, 1)
            sides[..., 1:] = f[:, :, traits].transpose(0, 2, 1, 3)
            sides *= self.mask[patterns][:, :, None]
            solved, left_out = p.factor_solve(gram[:, patterns].reshape(-1, *gram.shape[2:]),
                                              sides.reshape(-1, *sides.shape[2:]), self.least[patterns])
            x, y = solved[..., :1], solved[..., 1:]
            xpx[some, at] = centred[some, at] - xp.square(x).sum(axis=(1, 2)).reshape(width, kinds).T
            rank[some, at] -= left_out.reshape(width, kinds).T
            rows = traits.reshape(-1, 1)
            u[rows, at] += (x * y).sum(axis=1).reshape(width, -1).T
            ypy[rows, at] -= xp.square(y).sum(axis=1).reshape(width, -1).T

    def _score(self, family: _Family, u, weighted, squares, block, packed, flip, minor_mean, s, called, spread, left) -> _Scores:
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
        return _Scores(z, values, u, info, valid, maf, calibrated, failed, rows, packed[rows], parts, p.to_host(left))


def run(inputs: Inputs, outputs: Outputs, devices: Sequence[str], log=None, progress_every: float = 30.0,
        variants: tuple[int, int] | None = None, pairs=None) -> dict:
    """As `engine.run`, on `devices`. With `pairs`, `inputs` must have been made for them."""
    setup, opts = inputs.setup, inputs.opts
    total = len(setup.bim)
    first, stop = (0, total) if variants is None else (int(variants[0]), int(variants[1]))
    if not 0 <= first < stop <= total:
        raise ValueError(f"variant range {first}..{stop} is outside the {total} variants")
    summary, timing = new_summary(setup)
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
            if pairs is not None:
                pairs.add(*(np.ascontiguousarray(value[inside]) for value in result["pairs"]))
            if log and time.perf_counter() - last > progress_every:
                log.info(f"{at.stop} of {stop - first} variants")
                last = time.perf_counter()
        return store

    genotypes = open_genotypes(setup.files, setup.n_fam, total)
    pipeline = None
    try:
        pipeline = BlockPipeline(devices, lambda index: _Worker(inputs, devices[index]), genotypes,
                                 reader_threads=max(1, min(16, opts.threads)))
        for j0 in range(first - first % opts.block, stop, opts.block):
            j1 = min(total, j0 + opts.block)
            pipeline.submit(j0, j1, lambda worker, packed: worker.block(packed), then=keep(j0, j1))
        pipeline.wait()
        checks = pipeline.evidence()
        if log:
            log.info(f"{checks['checked_products']} matrix products passed their integrity check, "
                     f"{checks['recomputed_products']} after being computed again")
    finally:
        if pipeline is not None:
            pipeline.close()
        genotypes.close()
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
    unexplained = None if scores.unexplained is None else np.ascontiguousarray(scores.unexplained[:, rows].T)
    families_mod.calibrate_and_refit(
        families_mod.ScoreBlock(setup, models, opts, d.dense, d.slot, d.car_ptr, d.car_idx, d.car_val, d.mis_ptr, d.mis_idx,
                                d.mean_x, d.flip, maf, u * sign, info, scores.adjusted, valid,
                                (rows >= inside[0]) & (rows < inside[1]), z * sign, p, rows + offset, calibrated,
                                unexplained=unexplained),
        outputs.refits[models.family.name], summary, timing)
    scores.p[:, rows] = p.T
