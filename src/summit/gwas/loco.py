"""Association on the residual of a whole-genome predictor that leaves out the chromosome tested.

For a trait y with covariates Z and the predictor L_c of the other chromosomes (summit.core.loco), a variant of chromosome
c is tested in y - g_c L_c, where g_c is the least-squares slope of y on L_c given Z (0 when it is negative). The test is that
of `summit sumstats` in every other way, so what the predictor explains leaves the residual variance and the effect keeps the
trait's scale. A 0/1 trait gets the logistic score test with g_c L_c as a fixed term of the null model, g_c being its
coefficient there.

One pass over the genotypes gives these statistics and the least-squares ones. The traits enter the pass twice: as they are,
and with the residuals of the chromosome at hand, on the same people and covariates, whose products they share.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterator

import numpy as np

from ..core import design as core_design
from ..core.genotype import canonical_chromosome
from ..core.loco import LocoStore
from ..core.tables import TableError
from . import families as families_mod
from .setup import Setup, missing_patterns

MOST_RUNS = 200                         # runs of variants of one chromosome in the genotype files


@dataclass
class LocoSetup:
    """The predictors of a GWAS. `single` is its setup without them, `double` has every trait twice."""
    single: Setup
    store: LocoStore
    at: np.ndarray                      # the store's position of each person analysed (-1: absent)
    index: np.ndarray                   # the store's trait of each trait
    double: Setup
    total: np.ndarray                   # people x traits, the sum over chromosomes
    slope: dict = field(default_factory=dict)      # chromosome -> slope of each trait
    explained: dict = field(default_factory=dict)  # chromosome -> share of each trait's variance after covariates

    def runs(self, first: int, stop: int) -> Iterator[tuple[str, int, int]]:
        """The runs of variants of one chromosome from `first` to `stop` - 1, as (chromosome, first, stop)."""
        labels = canonical_chromosome(self.single.bim["CHR"].iloc[first:stop])
        edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, labels.size]
        if edges.size - 1 > MOST_RUNS:
            raise TableError("--loco needs genotype files sorted by chromosome")
        for a, b in zip(edges, edges[1:]):
            yield str(labels[a]), first + int(a), first + int(b)

    def predictor(self, chromosome: str) -> np.ndarray:
        """The sum over the other chromosomes, people x traits (0 for people without the trait)."""
        out = self.total
        if chromosome in self.store.chromosomes:
            out = out - _values(self.store, self.at, self.index, self.store.chromosomes.index(chromosome), self.single.obs)
        return out

    def residuals(self, chromosome: str) -> tuple[np.ndarray, np.ndarray]:
        """The traits less their predictors, after the covariates, and the predictors."""
        single, values = self.single, self.predictor(chromosome)
        out, slope = np.zeros_like(single.Ytilde), np.zeros(single.P)
        first_of, pattern = missing_patterns(single.obs)
        for d, first in enumerate(first_of):
            people, sharing = single.obs[:, first], np.flatnonzero(pattern == d)
            kept, some = np.flatnonzero(single.colmask[first]), np.ix_(people, sharing)
            y = single.Ytilde[some]
            x = core_design.residuals(single.Z[np.ix_(people, kept)], values[some], single.H[first][np.ix_(kept, kept)])
            size = np.einsum("ij,ij->j", x, x)
            slope[sharing] = np.maximum(np.einsum("ij,ij->j", x, y), 0.0) / np.where(size > 0, size, 1.0)
            out[some] = y - x * slope[sharing]
        self.slope[chromosome] = slope
        self.explained[chromosome] = 1.0 - np.einsum("ij,ij->j", out, out) / single.yPy
        return out, values

    def setup(self, chromosome: str, log=None) -> Setup:
        """The setup of the pass over a chromosome."""
        single, P = self.single, self.single.P
        left, values = self.residuals(chromosome)
        score = []
        for models in single.score:                                       # without the predictor: only their traits are used
            score.append(families_mod.prepare_models(
                self.double, models.family, models.index + P, ("intercept",) + single.cov_names, log,
                predictor=values[:, models.index]))
        if log:
            log.info(f"chromosome {chromosome}: the predictors of the other chromosomes explain "
                     f"{100 * np.median(self.explained[chromosome]):.1f}% of a trait's variance after covariates (median of "
                     f"{P} trait(s))")
        return replace(self.double, Ytilde=np.concatenate([single.Ytilde, left], axis=1), score=score,
                       yPy=np.r_[single.yPy, np.einsum("ij,ij->j", left, left)])

    def entry(self) -> dict:
        """What the output says about the predictors."""
        for chromosome in self.store.chromosomes:
            if chromosome not in self.explained:
                self.residuals(chromosome)
        made = {key: self.store.manifest.get(key) for key in ("summit_version", "created", "scores_sha256", "variants", "method")}
        return {"directory": self.store.path.name, **{k: v for k, v in made.items() if v is not None},
                "chromosomes": self.store.chromosomes,
                "traits": {name: {"slope": [float(self.slope[c][t]) for c in self.store.chromosomes],
                                  "variance_explained": [float(self.explained[c][t]) for c in self.store.chromosomes]}
                           for t, name in enumerate(self.single.traits)}}


def _values(store: LocoStore, at: np.ndarray, index: np.ndarray, chromosome: int, obs: np.ndarray) -> np.ndarray:
    """The predictors of one chromosome, people x traits, 0 for people without the trait."""
    out = np.zeros(obs.shape)
    for t, trait in enumerate(index):
        seen = obs[:, t]
        out[seen, t] = store.scores[trait, chromosome][at[seen]]
    return out


def prepare(setup: Setup, prefix: str, fid, iid) -> LocoSetup:
    """Align the predictors PREFIX.loco to the people of `setup`. `fid` and `iid` are those of the genotype files."""
    store = LocoStore(prefix)
    absent = [name for name in setup.traits if name not in store.traits]
    if absent:
        raise TableError(f"{store.path} has no predictor of {', '.join(absent[:5])}{' ...' if len(absent) > 5 else ''}; run "
                         "summit pgs loco with every trait, or choose traits with --trait")
    at = store.find(np.asarray(fid, dtype=object)[setup.rows], np.asarray(iid, dtype=object)[setup.rows])
    lost = int((at < 0).sum())
    if lost:
        raise TableError(f"{lost} of the {setup.n} people analysed are not in {store.path}; make the predictors with the same "
                         "genotype samples, --covar and --keep")
    index = np.array([store.traits.index(name) for name in setup.traits])
    total = np.zeros((setup.n, setup.P))
    for chromosome in range(len(store.chromosomes)):
        total += _values(store, at, index, chromosome, setup.obs)
    bad = [name for t, name in enumerate(setup.traits) if not np.isfinite(total[:, t]).all()]
    if bad:
        raise TableError(f"{store.path} lacks the predictors of some people with {bad[0]}; make them with the same --pheno, "
                         "--covar and --keep")
    return LocoSetup(setup, store, at, index, _twice(setup), total)


def _twice(setup: Setup) -> Setup:
    """The setup with every trait a second time, on the same people and covariates."""
    P = setup.P
    pair = lambda values: np.concatenate([values, values], axis=1)
    count = np.diff(setup.corr_ptr)
    entry = np.repeat(np.arange(setup.n), count)                          # the person of each correction
    order = np.argsort(np.r_[entry, entry], kind="stable")                # by person, the traits before their copies
    return replace(setup, traits=setup.traits * 2, designs=setup.designs * 2, Y=pair(setup.Y), obs=pair(setup.obs),
                   O=pair(setup.O), OG=pair(setup.OG), corr_ptr=2 * setup.corr_ptr,
                   corr_trait=np.r_[setup.corr_trait, setup.corr_trait + P].astype(np.int32)[order],
                   corr_sign=np.r_[setup.corr_sign, setup.corr_sign][order], corr_rows=setup.corr_rows * 2,
                   colmask=np.concatenate([setup.colmask] * 2), H=np.concatenate([setup.H] * 2),
                   Hinv=np.concatenate([setup.Hinv] * 2), Ytilde=pair(setup.Ytilde), yPy=np.r_[setup.yPy, setup.yPy],
                   n_trait=np.r_[setup.n_trait, setup.n_trait], logistic=np.r_[setup.logistic, setup.logistic], score=[])


class _Halves:
    """Assignment to rows of two arrays, those of the first and then those of the second."""

    def __init__(self, first, second) -> None:
        self.first, self.second = first, second

    def __setitem__(self, key, value) -> None:
        rows, columns = key
        if rows != slice(None):
            raise IndexError("a pass writes every trait of a block")
        self.first[:, columns], self.second[:, columns] = value[: len(self.first)], value[len(self.first):]


class SplitOutputs:
    """What a pass over `LocoSetup.setup` fills: the least-squares statistics go to `plain`, the others to `loco`
    (summit.gwas.engine.Outputs), from output column `offset` on."""

    def __init__(self, plain, loco, offset: int, width: int) -> None:
        at = np.s_[:, offset: offset + width]
        for name in ("beta", "se", "af", "n"):
            setattr(self, name, _Halves(getattr(plain, name)[at], getattr(loco, name)[at]))
        self.score = {name: {role: array[at] for role, array in arrays.items()} for name, arrays in loco.score.items()}
        self.refits = {name: _Shifted(rows, offset) for name, rows in loco.refits.items()}


class _Shifted:
    """Appends refit rows (variant index first) to a list, with the index moved by `offset`."""

    def __init__(self, rows: list, offset: int) -> None:
        self.rows, self.offset = rows, offset

    def append(self, row: tuple) -> None:
        self.rows.append((row[0] + self.offset, *row[1:]))
