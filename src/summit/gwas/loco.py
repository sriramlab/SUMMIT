"""Association on the residual of a whole-genome predictor that leaves out the chromosome tested.

For a trait y with covariates Z, a variant of chromosome c is tested in y - L_c g_c, where L_c has what the other chromosomes
predict of every trait of the store (summit.core.loco), and g_c are the least-squares slopes of y on L_c given Z. The
predictor of a genetically correlated trait with more people or a higher heritability adds to that of the trait itself. The
test is that of `summit sumstats` in every other way, so what the predictors explain leaves the residual variance and the
effect keeps the trait's scale. A 0/1 trait gets the logistic score test with L_c g_c and its square as fixed terms of the
null model.

One pass over the genotypes gives these statistics and the least-squares ones. The traits enter the pass twice: as they are,
and with the residuals of the chromosome at hand, on the same people and covariates, whose products they share.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterator

import numpy as np

from ..core import design as core_design
from ..core.genotype import canonical_chromosome, chromosome_group
from ..core.loco import LocoStore
from ..core.tables import TableError
from . import families as families_mod
from .setup import Setup, missing_patterns

MOST_RUNS = 200                         # runs of variants of one chromosome in the genotype files
ALL = "all"                             # no chromosome's name: nothing is left out
FEWEST = 100                            # people (cases of a 0/1 trait) for each predictor in use; a trait with fewer uses its own


@dataclass
class LocoSetup:
    """The predictors of a GWAS. `single` is its setup without them, `double` has every trait twice."""
    single: Setup
    store: LocoStore
    at: np.ndarray                      # the store's position of each person analysed (-1: absent)
    used: np.ndarray                    # the store's traits, those of the GWAS first and in its order
    double: Setup
    total: np.ndarray                   # people x used, the sum over chromosomes
    varied: np.ndarray                  # people of each trait without its most common value
    slope: dict = field(default_factory=dict)      # chromosome -> slope of each trait on its own predictor
    explained: dict = field(default_factory=dict)  # chromosome -> share of each trait's variance after covariates

    def runs(self, first: int, stop: int) -> Iterator[tuple[str, int, int]]:
        """The runs of variants of one chromosome from `first` to `stop` - 1, as (chromosome, first, stop)."""
        labels = canonical_chromosome(self.single.bim["CHR"].iloc[first:stop])
        edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, labels.size]
        if edges.size - 1 > MOST_RUNS:
            raise TableError("--loco needs genotype files sorted by chromosome")
        for a, b in zip(edges, edges[1:]):
            yield str(labels[a]), first + int(a), first + int(b)

    def left_out(self, chromosome: str) -> list[int]:
        """The store's chromosomes that a test of `chromosome` leaves out: that one, whichever name PLINK gave it, and for X also
        the regions it shares with Y."""
        group = chromosome_group(chromosome)
        return [c for c, name in enumerate(self.store.chromosomes) if chromosome_group(name) == group]

    def predictor(self, chromosome: str) -> np.ndarray:
        """The sum over the other chromosomes, people x used."""
        out = self.total
        for c in self.left_out(chromosome):
            out = out - _values(self.store, self.at, self.used, c)
        return out

    def residuals(self, chromosome: str) -> tuple[np.ndarray, np.ndarray]:
        """The traits less what the predictors explain, after the covariates, and that part of each trait before them."""
        single, values = self.single, self.predictor(chromosome)
        out, part, slope = np.zeros_like(single.Ytilde), np.zeros_like(single.Ytilde), np.zeros(single.P)
        whole = np.flatnonzero(np.isfinite(values).all(axis=0))           # a predictor of everyone can serve every trait
        first_of, pattern = missing_patterns(single.obs)
        for d, first in enumerate(first_of):
            people, sharing = np.flatnonzero(single.obs[:, first]), np.flatnonzero(pattern == d)
            kept = np.flatnonzero(single.colmask[first])
            use = np.union1d(whole, sharing)
            raw = values[np.ix_(people, use)]
            x = core_design.residuals(single.Z[np.ix_(people, kept)], raw, single.H[first][np.ix_(kept, kept)])
            y = single.Ytilde[np.ix_(people, sharing)]
            size = np.sqrt(np.einsum("ij,ij->j", x, x))
            size[size == 0] = 1.0
            gram, toward = x.T @ x / np.outer(size, size), x.T @ y / size[:, None]
            own, g = (np.searchsorted(use, sharing), np.arange(sharing.size)), np.zeros(toward.shape)
            g[own] = toward[own]
            many = self.varied[sharing] >= FEWEST * use.size
            if many.any():
                g[:, many] = np.linalg.pinv(gram, rcond=1e-6, hermitian=True) @ toward[:, many]
            g /= size[:, None]
            slope[sharing] = g[own]
            out[np.ix_(people, sharing)] = y - x @ g
            part[np.ix_(people, sharing)] = raw @ g
        self.slope[chromosome] = slope
        self.explained[chromosome] = 1.0 - np.einsum("ij,ij->j", out, out) / single.yPy
        return out, part

    def setup(self, chromosome: str, log=None) -> Setup:
        """The setup of the pass over a chromosome."""
        single, P = self.single, self.single.P
        left, part = self.residuals(chromosome)
        score = []
        for models in single.score:                                       # without the predictor: only their traits are used
            score.append(families_mod.prepare_models(
                self.double, models.family, models.index + P, ("intercept",) + single.cov_names, log,
                predictor=part[:, models.index]))
        if log:
            if not self.left_out(chromosome):
                log.warn(f"chromosome {chromosome} is not in {self.store.path.name}: its variants are tested less the predictions of "
                         "every chromosome there. If one of them is this chromosome under another name, its signal is lost")
            log.info(f"chromosome {chromosome}: the predictors in use explain "
                     f"{100 * np.median(self.explained[chromosome]):.1f}% of a trait's variance after covariates (median of "
                     f"{P} trait(s))")
        return replace(self.double, Ytilde=np.concatenate([single.Ytilde, left], axis=1), score=score,
                       yPy=np.r_[single.yPy, np.einsum("ij,ij->j", left, left)])

    def entry(self) -> dict:
        """What the output says about the predictors."""
        for chromosome in [*self.store.chromosomes, ALL]:
            if chromosome not in self.explained:
                self.residuals(chromosome)
        made = {key: self.store.manifest.get(key) for key in ("summit_version", "created", "scores_sha256", "variants", "method")}
        return {"directory": self.store.path.name, **{k: v for k, v in made.items() if v is not None},
                "chromosomes": self.store.chromosomes, "predictors": [self.store.traits[t] for t in self.used],
                "traits": {name: {"slope": [float(self.slope[c][t]) for c in self.store.chromosomes],
                                  "variance_explained": [float(self.explained[c][t]) for c in self.store.chromosomes],
                                  "variance_explained_by_all": float(self.explained[ALL][t])}
                           for t, name in enumerate(self.single.traits)}}


def _values(store: LocoStore, at: np.ndarray, used: np.ndarray, chromosome: int) -> np.ndarray:
    """The predictors of one chromosome, people x used."""
    out = np.empty((at.size, used.size))
    for column, trait in enumerate(used):
        out[:, column] = store.scores[trait, chromosome][at]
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
    index = [store.traits.index(name) for name in setup.traits]
    used = np.array(index + [t for t in range(len(store.traits)) if t not in index])
    total = np.zeros((setup.n, used.size))
    for chromosome in range(len(store.chromosomes)):
        total += _values(store, at, used, chromosome)
    bad = [name for t, name in enumerate(setup.traits) if not np.isfinite(total[setup.obs[:, t], t]).all()]
    if bad:
        raise TableError(f"{store.path} lacks the predictors of some people with {bad[0]}; make them with the same --pheno, "
                         "--covar and --keep")
    varied = [seen.sum() - np.unique(values[seen], return_counts=True)[1].max() for seen, values in zip(setup.obs.T, setup.Y.T)]
    return LocoSetup(setup, store, at, used, _twice(setup), total, np.array(varied))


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
