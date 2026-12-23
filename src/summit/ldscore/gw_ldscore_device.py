"""The genotype work of genome-wide LD scores on one or more GPUs.

`GenomewideLDScore` estimates the LD score of variant j with annotation k from random vectors z_v in two passes:

    pass 1   X_kv = P sum_i sqrt(a_ik) t_i z_iv g_i         people, for annotation k and random vector v
    pass 2   l_jk = the mean over v of (t_j g_j'X_kv)^2 / df^2

g_j is a standardized genotype column, P projects the covariates out, df is the residual degrees of freedom, and
t_j = 1 / the standard deviation of P g_j. With variance weights the partner variants count a_ik V_i instead of a_ik,
where V_i is the share of g_i's variance left after the covariates, relative to chance.

Every GPU reads every block and holds the X_kv of its own random vectors, so nothing moves between GPUs. When the X_kv
do not fit, the vectors take turns in rounds of two passes. The products are those of `summit.core.products`, whose
rounding does not depend on the number of GPUs or rounds.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from ..core.blocks import SLOTS, BlockPipeline
from ..core.products import FINE, PERSON_CHUNK, STANDARD, open_products

WIDEST_BLOCK = 8192                     # variants
TILE = 512                              # person columns of one matrix product


@dataclass(frozen=True)
class LDScoreInputs:
    rows: np.ndarray | None             # retained people, as positions in the genotype file (None: all)
    n: int                              # how many they are
    ddof: int
    covariates: np.ndarray | None       # people x p, orthonormal, orthogonal to the intercept
    annotations: np.ndarray             # variants x K, not negative
    variance_weights: bool
    smallest_variance: float            # of a residual genotype
    vectors: int
    digits: int                         # of the pass-2 product: STANDARD or FINE

    @property
    def df(self) -> int:
        return self.n - self.ddof - (0 if self.covariates is None else self.covariates.shape[1])


@dataclass
class LDScoreSums:
    """Sums over random vectors, and what pass 1 learned about the variants."""
    squares: np.ndarray                 # variants x K, sum over v of (t_j g_j'X_kv)^2 / df^2
    fourth: np.ndarray | None           # the same with fourth powers, when asked for by variant
    fourth_total: np.ndarray            # K, their sum over variants
    inverse_sd: np.ndarray              # t_j
    variance_share: np.ndarray          # V_j


def plan(free_bytes: int, inputs: LDScoreInputs, devices: int, step: int, n_total: int) -> tuple[int, int]:
    """Variants per block (a multiple of `step`) and random vectors per GPU and round for `free_bytes` on each GPU."""
    n, kinds = inputs.n, inputs.annotations.shape[1]
    p = 0 if inputs.covariates is None else inputs.covariates.shape[1]
    share = -(-inputs.vectors // devices)
    width = max(1, WIDEST_BLOCK // step) * step
    while True:
        people = min(n, PERSON_CHUNK)
        fixed = (24 * n * p + 12 * n * TILE + 4 * FINE * max(TILE, p) * people
                 + width * ((n_total + n) // 4 + 3 * people + 40 * TILE + 24 * p))
        each = kinds * (8 * n + 4 * inputs.digits * width) + (4 * FINE + 16) * people
        vectors = int((0.85 * free_bytes - fixed) // each)
        if vectors >= 1:
            return width, min(vectors, share)
        if width == step:
            raise MemoryError(f"LD scores for {n:,} people and {kinds} annotations need at least "
                              f"{(fixed + each) / 0.85 / 2**30:.1f} GiB of free GPU memory; {free_bytes / 2**30:.1f} are free")
        width = max(1, width // step // 2) * step


def _tiles(kinds: int, v0: int, v1: int) -> list[tuple[int, int, int, int]]:
    """(k0, k1, a, b): the columns X_kv of annotations k0..k1-1 and vectors a..b-1, about TILE of them each."""
    out = []
    for a in range(v0, v1, TILE):
        b = min(v1, a + TILE)
        step = max(1, TILE // (b - a))
        out += [(k, min(kinds, k + step), a, b) for k in range(0, kinds, step)]
    return out


class _Worker:
    """The columns X_kv of one GPU. Its methods run on the worker's own thread."""

    def __init__(self, inputs: LDScoreInputs, device: str, n_total: int) -> None:
        self.inputs = inputs
        self.p = open_products(device, n_total, inputs.rows, ddof=inputs.ddof)
        self.xp = self.p.xp
        self.covariates = None if inputs.covariates is None else self.p.columns(inputs.covariates)

    def begin(self, v0: int, v1: int) -> None:
        """Start a round with the random vectors v0..v1-1."""
        self.tiles = _tiles(self.inputs.annotations.shape[1], v0, v1)
        self.columns = None
        self.sketch = [self.xp.zeros(((k1 - k0) * (b - a), self.p.n)) for k0, k1, a, b in self.tiles]

    def source(self, start: int, packed: np.ndarray, vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pass 1 for one block; returns t and V of its variants."""
        inputs = self.inputs
        block = self.p.block(packed)
        before = np.where(block.varies, self.p.n - inputs.ddof, 0.0)
        after = before
        if self.covariates is not None:
            after = before - self.p.to_host(self.xp.square(next(self.p.transpose(block, self.covariates))[0]).sum(axis=0))
        inverse = 1.0 / np.sqrt(np.maximum(after / inputs.df, inputs.smallest_variance))
        share = np.clip(after / np.maximum(before, 1.0), 0.0, 1.0) * ((self.p.n - inputs.ddof) / inputs.df)
        weights = np.asarray(inputs.annotations[start: start + block.width], dtype=np.float64)
        weights = np.sqrt(weights * share[:, None] if inputs.variance_weights else weights) * inverse[:, None]
        members = [np.flatnonzero(column) for column in weights.T]
        for (k0, k1, a, b), sketch in zip(self.tiles, self.sketch):
            for k in range(k0, k1):
                at, first = members[k], (k - k0) * (b - a)
                if at.size:
                    for lo, hi, value in self.p.forward_runs(block, weights[at, k] * vectors[at, a:b].T, at):
                        sketch[first: first + b - a, lo:hi] += value
        return inverse, share

    def seal(self) -> None:
        """Project the covariates out of the columns and round them for pass 2."""
        self.columns = []
        fixed = None if self.covariates is None else self.covariates.left
        while self.sketch:
            sketch = self.sketch.pop(0)
            if fixed is not None:
                coefficients = sketch @ fixed
                for lo in range(0, self.p.n, PERSON_CHUNK):
                    sketch[:, lo: lo + PERSON_CHUNK] -= coefficients @ fixed[lo: lo + PERSON_CHUNK].T
            self.columns.append(self.p.columns(sketch.T, digits=self.inputs.digits))

    def target(self, start: int, packed: np.ndarray, inverse: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pass 2 for one block: the sums of the second and fourth powers, variants x K."""
        xp, kinds = self.xp, self.inputs.annotations.shape[1]
        block = self.p.block(packed)
        second, fourth = xp.zeros((kinds, block.width)), xp.zeros((kinds, block.width))
        scale = xp.asarray(inverse / self.inputs.df)
        for (k0, k1, a, b), value in zip(self.tiles, self.p.transpose(block, *self.columns)):
            square = xp.square(value.reshape(k1 - k0, b - a, block.width) * scale)
            second[k0:k1] += square.sum(axis=1)
            fourth[k0:k1] += xp.square(square).sum(axis=1)
        return self.p.to_host(second.T), self.p.to_host(fourth.T)


def ld_score_sums(devices: Sequence[str], genotypes, inputs: LDScoreInputs, draw: Callable[[int, int], np.ndarray], *,
                  step: int, free_bytes: int, by_variant: bool = False, reader_threads: int = 4,
                  progress: Callable[[float], None] = lambda share: None, log: Callable[[str], None] = lambda text: None,
                  ) -> LDScoreSums:
    """Run the passes. `genotypes` is a `summit.core.genotype` BedFile or PgenFile, `draw(start, stop)` returns the random vectors of variants
    start..stop-1 (variants x vectors; both ends are multiples of `step`, or the last variant), and `progress` gets the
    share of the work done by each block."""
    devices = tuple(devices)[: inputs.vectors]
    variants, kinds = inputs.annotations.shape
    width, vectors = plan(free_bytes, inputs, len(devices), step, genotypes.n_samples)
    rounds = -(-inputs.vectors // (vectors * len(devices)))
    edges = np.linspace(0, inputs.vectors, rounds * len(devices) + 1).astype(int)
    blocks = [(a, min(variants, a + width)) for a in range(0, variants, width)]
    log(f"{len(devices)} GPU{'s' * (len(devices) != 1)}: {rounds} round{'s' * (rounds != 1)} of two passes, up to "
        f"{np.diff(edges).max()} random vectors per GPU, blocks of {width:,} variants")
    out = LDScoreSums(np.zeros((variants, kinds)), np.zeros((variants, kinds)) if by_variant else None,
                      np.zeros(kinds), np.zeros(variants), np.zeros(variants))

    def keep(start: int, stop: int):
        def then(first, *_) -> None:                                         # every GPU computes the same t and V
            out.inverse_sd[start:stop], out.variance_share[start:stop] = first
            progress(0.5 / (rounds * len(blocks)))
        return then

    def add(start: int, stop: int):
        def then(*parts) -> None:
            for second, fourth in parts:
                out.squares[start:stop] += second
                out.fourth_total[:] += fourth.sum(axis=0)
                if by_variant:
                    out.fourth[start:stop] += fourth
            progress(0.5 / (rounds * len(blocks)))
        return then

    pipeline = BlockPipeline(devices, lambda index: _Worker(inputs, devices[index], genotypes.n_samples), genotypes,
                             reader_threads=reader_threads)
    try:
        for r in range(rounds):
            mine = {id(worker): edges[r * len(devices) + i: r * len(devices) + i + 2]
                    for i, worker in enumerate(pipeline.workers)}
            pipeline.each(lambda worker: worker.begin(*mine[id(worker)]))
            for start, stop in blocks:
                z = draw(start, stop)
                pipeline.submit(start, stop, lambda worker, packed, start=start, z=z: worker.source(start, packed, z),
                                every=True, then=keep(start, stop))
            pipeline.each(lambda worker: worker.seal())
            for start, stop in blocks:
                t = out.inverse_sd[start:stop]
                pipeline.submit(start, stop, lambda worker, packed, start=start, t=t: worker.target(start, packed, t),
                                every=True, then=add(start, stop))
            pipeline.wait()
        checks = pipeline.evidence()
        log(f"{checks['checked_products']:,} matrix products passed their integrity check, "
            f"{checks['recomputed_products']} after being computed again")
    finally:
        pipeline.close()
    return out
