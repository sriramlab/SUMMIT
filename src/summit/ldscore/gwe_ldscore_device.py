"""One-context genotype-by-environment LD scores on one or more GPUs, and the features of one context on any processor.

`gw_ldscore_device` with two families of features per variant: X = P g_j and W = P (e * g_j), for a context e and the
projection P off the intercept, e and the covariates. What a reference stores about each feature (its norm, the
diagonal of the noise-by-context term, the correlation of X and W) follows from products of g_j with a few person
columns and from sums of g_ij^2. With Q the orthonormal fixed effects, a_h = Q'(e^h * g_j) and M = Q' diag(e^2) Q,

    |X|^2 = g'g - a_0'a_0              sum e^2 X^2 = sum e^2 g^2 - 2 a_0'a_2 + a_0'M a_0
    |W|^2 = sum e^2 g^2 - a_1'a_1      sum e^2 W^2 = sum e^4 g^2 - 2 a_1'a_3 + a_1'M a_1
    X'W   = sum e g^2 - a_0'a_1

so no feature is ever formed. For a rare variant these rest on the people who carry it, whose e^3 and e^4 may be far below
those of an outlier: the columns that hold powers of e take two words (`summit.core.products`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Callable, ClassVar, Sequence

import numpy as np

from ..core.blocks import BlockPipeline, block_width
from ..core.products import PERSON_CHUNK, open_products
from .gw_ldscore_device import WIDEST_BLOCK, LDScoreInputs, StudySums

MOMENT_VALUES = 1 << 23                 # squares of the X_skv formed at once
CPU_BLOCK = 2048                        # variants


def feature_scales(variance_x: np.ndarray, variance_w: np.ndarray, smallest: float, unit_variance: bool) -> np.ndarray:
    """What the projected features X and W of each variant are multiplied by (2 x variants): 1 / sd, or 1 for raw features.
    Both are 0 for a variant with nothing left in one of them, because it does not vary among these people or the fixed
    effects explain it."""
    variances = np.stack([variance_x, variance_w])
    if not np.isfinite(variances).all():
        raise RuntimeError("Projected GxE features have an invalid variance.")
    used = (variances > smallest).all(axis=0)
    return used / np.sqrt(np.where(used & unit_variance, variances, 1.0))


def largest_share(part: np.ndarray, whole: np.ndarray, scale: np.ndarray) -> float:
    """The largest sqrt(part / whole) of the features with a scale."""
    used = scale > 0
    return float(np.sqrt(np.maximum(part[used], 0.0) / whole[used]).max(initial=0.0))


@dataclass(frozen=True)
class ContextInputs(LDScoreInputs):
    """`covariates` holds the intercept as well."""
    context: np.ndarray                 # e, one value per person
    phenotype: np.ndarray | None        # people x traits, residualized, or none
    hwe: bool                           # scale genotypes by the binomial standard deviation, not the sample's
    unit_variance: bool                 # rescale the projected features to variance 1
    pairs: bool = False                 # return what the products of related people take (summit.context.related)

    families: ClassVar[int] = 2

    @property
    def df(self) -> int:
        return self.n - self.fixed

    @property
    def traits(self) -> int:
        return 0 if self.phenotype is None else self.phenotype.shape[1]

    @property
    def person_columns(self) -> int:
        return 12 + 2 * self.annotations.shape[1] + 2 * self.traits

    def on(self, products) -> "ContextSums":
        return ContextSums(self, products)


class ContextSums(StudySums):
    def __init__(self, inputs: ContextInputs, products) -> None:
        xp = products.xp
        self.context = xp.asarray(inputs.context, dtype=xp.float64)
        super().__init__(inputs, products)
        e, basis = self.context, self.covariates.left
        square = xp.square(e)
        self.second = (basis * square[:, None]).T @ basis                   # M
        self.moments = products.columns(xp.stack([e, square, xp.square(square)], axis=1), parts=2)
        self.factors = xp.stack([xp.ones_like(e), e], axis=1)
        self.scores = None if inputs.phenotype is None else products.columns(inputs.phenotype, self.factors)
        kinds = 2 * inputs.annotations.shape[1]
        self.square_sums = xp.zeros((kinds, inputs.n))
        self.same_vector = xp.zeros((kinds, kinds))
        self.leakage = np.zeros(2)

    def _basis(self):
        e = self.context
        return self.p.columns(self.inputs.covariates, self.xp.stack([self.xp.ones_like(e), e, e * e, e * e * e], axis=1),
                              parts=2)

    @cached_property
    def centred(self):
        """The context and the phenotypes less their means."""
        columns = self.context[:, None] if self.scores is None else self.xp.concatenate(
            [self.context[:, None], self.scores.left], axis=1)
        return self.p.columns(columns - columns.mean(axis=0))

    def standardize(self, block) -> dict[str, np.ndarray]:
        """The `features` of the block, and the sums of the centred context and phenotypes over the missing calls of each
        variant."""
        facts = self.features(block)
        facts["missing_sums"] = self.p.to_host(self.p.missing_sums(block, self.centred)[0])
        return facts

    def features(self, block) -> dict[str, np.ndarray]:
        """Facts of the features X and W, first axis: t relative to the genotype standardized in the sample ("scale")
        and relative to the scale asked for ("inverse_sd"), norm / df, sum e^2 feature^2 / df ("diagonal"), and
        feature'phenotype / sqrt(df) for every trait ("scores"); of the variant: X'W / df and missing calls."""
        xp, inputs, df = self.xp, self.inputs, self.inputs.df
        requests = [self.covariates] + ([self.scores] if self.scores else [])
        products = self.p.transpose(block, *requests)
        a = next(products)                                                # a_h, power x fixed effect x variants
        inner = lambda left, right: (left * right).sum(axis=0)
        first, second, fourth = self.p.transpose_squares(block, self.moments)[0]
        total = xp.asarray(np.where(block.varies, self.p.n - inputs.ddof, 0.0))
        norm = xp.stack([total - inner(a[0], a[0]), second - inner(a[1], a[1])])
        diagonal = xp.stack([second - 2 * inner(a[0], a[2]) + inner(a[0], self.second @ a[0]),
                             fourth - 2 * inner(a[1], a[3]) + inner(a[1], self.second @ a[1])])
        cross = first - inner(a[0], a[1])
        norm, diagonal, cross = (self.p.to_host(value) / df for value in (norm, diagonal, cross))
        gain = np.where(block.varies, 1.0, 0.0)
        if inputs.hwe:
            binomial = np.sqrt(np.maximum(block.mean * (1.0 - 0.5 * block.mean), 0.0))
            gain = gain / (np.where(binomial > 0, binomial, 1.0) * block.inverse_sd)
        inverse = feature_scales(*(gain * gain * norm), inputs.smallest_variance, inputs.unit_variance)
        scale = gain * inverse
        facts = {"scale": scale, "inverse_sd": inverse,
                 "norm": scale * scale * norm, "diagonal": scale * scale * diagonal,
                 "correlation": scale[0] * scale[1] * cross, "missing": self.p.n - block.observed}
        if self.scores:
            facts["scores"] = scale[:, None] * self.p.to_host(next(products)) / np.sqrt(df)
        if inputs.pairs:
            facts["pairs"] = block.mean, scale * block.inverse_sd, scale[:, None, None] * self.p.to_host(a[:2])[:, None]
        return facts

    def observe(self) -> None:
        """Gather sum_v X_skv^2 for every person and sum_iv X_skv^2 X_rlv^2 for every two kinds, from which the engine
        estimates the products of the diagonals of the kernels; and see what is left of the fixed effects."""
        xp, count = self.xp, self.inputs.annotations.shape[1]
        parts: dict = {}
        for (k0, _, a, b), sketch in zip(self.tiles, self.sketch):
            parts.setdefault((a, b), []).append(sketch)
            left = xp.sqrt(xp.square(sketch @ self.covariates.left).sum(axis=1) / xp.maximum(xp.square(sketch).sum(axis=1), 1e-300))
            for number, value in enumerate(self.p.to_host(left)):
                family = (k0 + number // (b - a)) // count
                self.leakage[family] = max(self.leakage[family], value)
        kinds = len(self.square_sums)
        for (a, b), sketches in parts.items():
            step = max(1, MOMENT_VALUES // (kinds * (b - a)))
            for lo in range(0, self.p.n, step):
                squares = xp.square(xp.concatenate([sketch[:, lo: lo + step] for sketch in sketches]))
                self.square_sums[:, lo: lo + step] += squares.reshape(kinds, b - a, -1).sum(axis=1)
                squares = squares.reshape(kinds, -1)
                self.same_vector += squares @ squares.T

    def people(self) -> dict:
        return {"square_sums": self.p.to_host(self.square_sums), "same_vector": self.p.to_host(self.same_vector),
                "leakage": self.leakage}


def together(people: Sequence[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What the GPUs gathered: people x kinds, kinds x kinds, and the largest leakage of either family."""
    return (sum(part["square_sums"] for part in people).T, sum(part["same_vector"] for part in people),
            np.max([part["leakage"] for part in people], axis=0))


class _FeatureWorker:
    """The features of one context on one GPU, for a run that needs nothing else."""

    def __init__(self, inputs: ContextInputs, device: str, n_total: int) -> None:
        self.p = open_products(device, n_total, inputs.rows, ddof=inputs.ddof)
        self.sums = inputs.on(self.p)

    def features(self, packed: np.ndarray) -> dict[str, np.ndarray]:
        return {**self.sums.features(self.p.block(packed)), "packed": packed}


def feature_pass(devices: Sequence[str], genotypes, inputs: ContextInputs, keep: Callable[[int, int, dict], None], *,
                 free_bytes: int, reader_threads: int = 4, first: int = 0, stop: int | None = None) -> dict:
    """`ContextSums.features` of every variant, or those from `first` to `stop` - 1, in one pass over `genotypes` (a
    `summit.core.genotype` file): `keep` gets start, stop and the facts of each block, with its genotypes as "packed", in the order of
    the file. `free_bytes` is the memory of each GPU, 0 for the CPU. Returns the evidence of the run."""
    n, n_total, columns = inputs.n, genotypes.n_samples, 2 * (4 * inputs.fixed + 6) + 2 * inputs.traits
    width = CPU_BLOCK if not free_bytes else block_width(
        free_bytes, fixed=16 * n * (inputs.fixed + inputs.person_columns) + (3 << 30),
        each=(n_total + 4 * n) // 4 + 3 * min(n, PERSON_CHUNK) + 50 * columns, widest=WIDEST_BLOCK,
        what=f"scoring {n:,} people and {inputs.traits} phenotype columns", less="Give fewer traits at a time")
    pipeline = BlockPipeline(devices, lambda index: _FeatureWorker(inputs, devices[index], n_total), genotypes,
                             reader_threads=reader_threads)
    try:
        last = genotypes.n_variants if stop is None else stop
        for start in range(first, last, width):
            end = min(last, start + width)
            pipeline.submit(start, end, lambda worker, packed: worker.features(packed),
                            then=lambda facts, start=start, end=end: keep(start, end, facts))
        pipeline.wait()
        return pipeline.evidence()
    finally:
        pipeline.close()
