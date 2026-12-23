"""The genotype work of genome-wide LD scores on one or more GPUs.

LD scores are estimated from random vectors z_v in two passes over the genotypes. A study has one or more families s of
features, one feature per variant, f_s * g_j: the standardized genotype column g_j times a factor per person (additive
LD scores have one family, f = 1; `gwe_ldscore_device` adds f = e, a context). With P the projection off the fixed
effects, df the residual degrees of freedom and t_sj = 1 / the standard deviation of P (f_s g_j):

    pass 1   X_skv = P (f_s * sum_i sqrt(a_ik) t_si z_iv g_i)          people, for annotation k and random vector v
    pass 2   l_j(r, s, k) = the mean over v of (t_rj (f_r * g_j)'X_skv)^2 / df^2

With variance weights the partner variants count a_ik V_i instead of a_ik, where V_i is the share of g_i's variance
left after the covariates, relative to chance.

Every GPU reads every block and holds the X_skv of its own random vectors, so nothing moves between GPUs. When the
X_skv do not fit, the vectors take turns in rounds of two passes. Several studies of the same people share the blocks.
The products are those of `summit.core.products`, whose rounding does not depend on the number of GPUs or rounds.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, ClassVar, Iterator, Sequence

import numpy as np

from ..core.blocks import BlockPipeline
from ..core.products import FINE, PERSON_CHUNK, Block, Products, open_products

WIDEST_BLOCK = 8192                     # variants
TILE = 512                              # person columns of one matrix product


@dataclass(frozen=True)
class LDScoreInputs:
    """One study. Studies that run together have the same people, annotations and random vectors."""
    rows: np.ndarray | None             # retained people, as positions in the genotype file (None: all)
    n: int                              # how many they are
    ddof: int
    covariates: np.ndarray | None       # people x p, orthonormal, orthogonal to the intercept
    annotations: np.ndarray             # variants x K, not negative
    variance_weights: bool
    smallest_variance: float            # of a residual genotype
    vectors: int
    digits: int                         # of the pass-2 product: products.STANDARD or FINE

    families: ClassVar[int] = 1

    @property
    def fixed(self) -> int:
        """Columns of `covariates`."""
        return 0 if self.covariates is None else self.covariates.shape[1]

    @property
    def df(self) -> int:
        return self.n - self.ddof - self.fixed

    @property
    def person_columns(self) -> int:
        """Values per person, besides the covariates and the X_skv, that a GPU holds."""
        return 0

    def on(self, products: Products) -> "StudySums":
        """The study's part of the work on one GPU."""
        return StudySums(self, products)


@dataclass
class LDScoreSums:
    """Sums over random vectors, and what pass 1 learned about the variants."""
    squares: np.ndarray                 # variants x (families r x families s x K), sum over v of the squares above
    fourth: np.ndarray | None           # the same with fourth powers, when asked for by variant
    fourth_total: np.ndarray            # its sum over variants
    facts: dict = field(default_factory=dict)    # arrays with variants last; "scale" (families x variants) holds t_sj
    people: list = field(default_factory=list)   # what each GPU gathered over people


def plan(free_bytes: int, studies: Sequence[LDScoreInputs], devices: int, step: int, n_total: int) -> tuple[int, int]:
    """Variants per block (a multiple of `step`) and random vectors per GPU and round for `free_bytes` on each GPU."""
    first = studies[0]
    n, p, families = first.n, max(study.fixed for study in studies), first.families
    sources = len(studies) * families * first.annotations.shape[1]
    share = -(-first.vectors // devices)
    width = max(1, WIDEST_BLOCK // step) * step
    while True:
        people = min(n, PERSON_CHUNK)
        fixed = (8 * n * (len(studies) * (p + first.person_columns) + 2 * p) + 12 * n * TILE
                 + 4 * FINE * max(TILE, p) * people
                 + width * ((n_total + 2 * families * n) // 4 + 3 * people + 40 * TILE + 24 * p * families ** 2))
        each = sources * (8 * n + 4 * first.digits * width * families) + (4 * FINE + 16) * people
        vectors = int((0.85 * free_bytes - fixed) // each)
        if vectors >= 1:
            return width, min(vectors, share)
        if width == step:
            raise MemoryError(f"LD scores for {n:,} people and {first.annotations.shape[1]} annotations need at least "
                              f"{(fixed + each) / 0.85 / 2**30:.1f} GiB of free GPU memory; {free_bytes / 2**30:.1f} are free")
        width = max(1, width // step // 2) * step


def _tiles(kinds: int, v0: int, v1: int, most: int) -> list[tuple[int, int, int, int]]:
    """(k0, k1, a, b): the columns X_kv of kinds k0..k1-1 and vectors a..b-1, about `most` of them each."""
    out = []
    for a in range(v0, v1, most):
        b = min(v1, a + most)
        step = max(1, most // (b - a))
        out += [(k, min(kinds, k + step), a, b) for k in range(0, kinds, step)]
    return out


class StudySums:
    """The columns X_skv of one study on one GPU, in the order family, annotation, vector."""

    def __init__(self, inputs: LDScoreInputs, products: Products) -> None:
        self.inputs, self.p, self.xp = inputs, products, products.xp
        self.covariates = None if inputs.covariates is None else self._basis()
        self.factors = None                                               # people x families, f_s (None: ones)

    def _basis(self):
        return self.p.columns(self.inputs.covariates)

    def begin(self, v0: int, v1: int) -> None:
        """Start a round with the random vectors v0..v1-1."""
        families = self.inputs.families
        self.tiles = _tiles(families * self.inputs.annotations.shape[1], v0, v1, max(1, TILE // families))
        self.columns = None
        self.sketch = [self.xp.zeros(((k1 - k0) * (b - a), self.p.n)) for k0, k1, a, b in self.tiles]

    def standardize(self, block: Block) -> dict[str, np.ndarray]:
        """t (families x variants) and the other facts of a block's variants."""
        inputs = self.inputs
        before = np.where(block.varies, self.p.n - inputs.ddof, 0.0)
        after = before
        if self.covariates is not None:
            after = before - self.p.to_host(self.xp.square(next(self.p.transpose(block, self.covariates))[0]).sum(axis=0))
        inverse = 1.0 / np.sqrt(np.maximum(after / inputs.df, inputs.smallest_variance))
        share = np.clip(after / np.maximum(before, 1.0), 0.0, 1.0) * ((self.p.n - inputs.ddof) / inputs.df)
        return {"scale": inverse[None], "variance_share": share}

    def source(self, block: Block, start: int, vectors: np.ndarray, facts: dict | None) -> dict:
        """Pass 1 for one block; returns the facts, which later rounds hand back."""
        facts = self.standardize(block) if facts is None else facts
        weights = np.asarray(self.inputs.annotations[start: start + block.width], dtype=np.float64)
        weights = np.sqrt(weights * facts["variance_share"][:, None] if self.inputs.variance_weights else weights)
        for (k0, k1, a, b), sketch in zip(self.tiles, self.sketch):
            for kind in range(k0, k1):
                family, k = divmod(kind, weights.shape[1])
                at, first = np.flatnonzero(weights[:, k]), (kind - k0) * (b - a)
                if at.size:
                    weight = weights[at, k] * facts["scale"][family, at]
                    for lo, hi, value in self.p.forward_runs(block, weight * vectors[at, a:b].T, at):
                        if family:
                            value *= self.factors[lo:hi, family]
                        sketch[first: first + b - a, lo:hi] += value
        return facts

    def seal(self) -> None:
        """Project the fixed effects out of the columns and round them for pass 2."""
        if self.covariates is not None:
            fixed = self.covariates.left
            for sketch in self.sketch:
                coefficients = sketch @ fixed
                for lo in range(0, self.p.n, PERSON_CHUNK):
                    sketch[:, lo: lo + PERSON_CHUNK] -= coefficients @ fixed[lo: lo + PERSON_CHUNK].T
        self.observe()
        self.columns = []
        while self.sketch:
            self.columns.append(self.p.columns(self.sketch.pop(0).T, self.factors, digits=self.inputs.digits))

    def observe(self) -> None:
        """Look at the projected columns before they are rounded."""

    def target(self, values: Iterator, width: int, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pass 2 for one block of `width` variants: the sums of the second and fourth powers, one row per variant.
        `values` yields the products with `columns`."""
        xp, families = self.xp, self.inputs.families
        shape = families, families * self.inputs.annotations.shape[1], width
        second, fourth = xp.zeros(shape), xp.zeros(shape)
        scale = xp.asarray(scale / self.inputs.df)[:, None, None]
        for (k0, k1, a, b), value in zip(self.tiles, values):
            square = xp.square(value.reshape(families, k1 - k0, b - a, width) * scale)
            second[:, k0:k1] += square.sum(axis=2)
            fourth[:, k0:k1] += xp.square(square).sum(axis=2)
        return tuple(self.p.to_host(part.reshape(-1, width).T) for part in (second, fourth))

    def people(self) -> dict:
        """What the rounds gathered over people."""
        return {}


class _Worker:
    """The studies on one GPU. Its methods run on the GPU's own thread."""

    def __init__(self, studies: Sequence[LDScoreInputs], device: str, n_total: int) -> None:
        self.p = open_products(device, n_total, studies[0].rows, ddof=studies[0].ddof)
        self.studies = [study.on(self.p) for study in studies]

    def begin(self, v0: int, v1: int) -> None:
        for study in self.studies:
            study.begin(v0, v1)

    def source(self, start: int, packed: np.ndarray, vectors: np.ndarray, facts: Sequence[dict | None]) -> list[dict]:
        block = self.p.block(packed)
        return [study.source(block, start, vectors, known) for study, known in zip(self.studies, facts)]

    def seal(self) -> None:
        for study in self.studies:
            study.seal()

    def target(self, packed: np.ndarray, scales: Sequence[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        block = self.p.block(packed)
        values = self.p.transpose(block, *(columns for study in self.studies for columns in study.columns))
        return [study.target(values, block.width, scale) for study, scale in zip(self.studies, scales)]


def ld_score_sums(devices: Sequence[str], genotypes, studies: Sequence[LDScoreInputs],
                  draw: Callable[[int, int], np.ndarray], *, step: int, free_bytes: int, by_variant: bool = False,
                  reader_threads: int = 4, check: Callable[[int, int, dict], None] = lambda study, start, facts: None,
                  progress: Callable[[float], None] = lambda share: None, log: Callable[[str], None] = lambda text: None,
                  ) -> list[LDScoreSums]:
    """Run the passes for every study. `genotypes` is a `summit.core.genotype` BedFile or PgenFile, `draw(start, stop)`
    returns the random vectors of variants start..stop-1 (variants x vectors; both ends are multiples of `step`, or the
    last variant), `check` sees the facts of a study's block and may raise, and `progress` gets the share of the work
    done by each block."""
    first = studies[0]
    devices = tuple(devices)[: first.vectors]
    variants, kinds = first.annotations.shape
    width, vectors = plan(free_bytes, studies, len(devices), step, genotypes.n_samples)
    rounds = -(-first.vectors // (vectors * len(devices)))
    edges = np.linspace(0, first.vectors, rounds * len(devices) + 1).astype(int)
    blocks = [(a, min(variants, a + width)) for a in range(0, variants, width)]
    log(f"{len(devices)} GPU{'s' * (len(devices) != 1)}: {rounds} round{'s' * (rounds != 1)} of two passes, up to "
        f"{np.diff(edges).max()} random vectors per GPU, blocks of {width:,} variants")
    shape = variants, first.families ** 2 * kinds
    out = [LDScoreSums(np.zeros(shape), np.zeros(shape) if by_variant else None, np.zeros(shape[1])) for _ in studies]

    def keep(start: int, stop: int):
        def then(parts, *_) -> None:                                         # every GPU computes the same facts
            for number, (sums, facts) in enumerate(zip(out, parts)):
                check(number, start, facts)
                for name, value in facts.items():
                    whole = sums.facts.setdefault(name, np.zeros((*value.shape[:-1], variants), value.dtype))
                    whole[..., start:stop] = value
            progress(0.5 / (rounds * len(blocks)))
        return then

    def add(start: int, stop: int):
        def then(*parts) -> None:
            for part in parts:
                for sums, (second, fourth) in zip(out, part):
                    sums.squares[start:stop] += second
                    sums.fourth_total += fourth.sum(axis=0)
                    if by_variant:
                        sums.fourth[start:stop] += fourth
            progress(0.5 / (rounds * len(blocks)))
        return then

    pipeline = BlockPipeline(devices, lambda index: _Worker(studies, devices[index], genotypes.n_samples), genotypes,
                             reader_threads=reader_threads)
    try:
        for r in range(rounds):
            mine = {id(worker): edges[r * len(devices) + i: r * len(devices) + i + 2]
                    for i, worker in enumerate(pipeline.workers)}
            pipeline.each(lambda worker: worker.begin(*mine[id(worker)]))
            for start, stop in blocks:
                z = draw(start, stop)
                known = [{name: value[..., start:stop] for name, value in sums.facts.items()} if r else None
                         for sums in out]
                pipeline.submit(start, stop, lambda worker, packed, start=start, z=z, known=known:
                                worker.source(start, packed, z, known), every=True, then=keep(start, stop))
            pipeline.each(lambda worker: worker.seal())
            for start, stop in blocks:
                scales = [sums.facts["scale"][:, start:stop] for sums in out]
                pipeline.submit(start, stop, lambda worker, packed, scales=scales: worker.target(packed, scales),
                                every=True, then=add(start, stop))
            pipeline.wait()
        for number, sums in enumerate(out):
            sums.people = pipeline.each(lambda worker: worker.studies[number].people())
        checks = pipeline.evidence()
        log(f"{checks['checked_products']:,} matrix products passed their integrity check, "
            f"{checks['recomputed_products']} after being computed again")
    finally:
        pipeline.close()
    return out
