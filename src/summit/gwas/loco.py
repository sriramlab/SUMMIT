"""Association on the residual of a whole-genome predictor that leaves out the chromosome tested.

For a trait y with covariates Z, a variant of chromosome c is tested in y - L_c g_c, where L_c has what the other chromosomes
predict of every trait of the store (summit.core.loco), and g_c are the least-squares slopes of y on L_c given Z. The
predictor of a genetically correlated trait with more people or a higher heritability adds to that of the trait itself. The
test is that of `summit sumstats` in every other way, so what the predictors explain leaves the residual variance and the
effect keeps the trait's scale. A 0/1 trait gets the logistic score test with L_c g_c and its square as fixed terms of the
null model.

With related people (summit.gwas.related) the predictor has to be one that leaves families out (summit pgs loco --pairs). The linear
model then weights the relatives, and every statistic is corrected for them, both with numbers of its chromosome.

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
from ..core.relatives import Relatives
from ..core.tables import TableError
from . import families as families_mod
from . import related as related_mod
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
    cross: dict = field(default_factory=dict)      # chromosome -> noise in the products of the statistics of the traits, for traits of variance 1
    relatives: Relatives | None = None             # pairs of the people analysed, if there are any
    weights: related_mod.FamilyWeights | None = None
    related: dict = field(default_factory=dict)    # chromosome -> what the weights change (FamilyWeights) and `left`, by trait
    threads: int = 1

    def allow_for(self, relatives: Relatives) -> None:
        """Correct the statistics for these pairs of the people analysed."""
        if relatives.pairs:
            self.relatives, self.weights = relatives, related_mod.FamilyWeights(self.single, relatives)

    def relatives_of(self, listed: Relatives | None) -> Relatives | None:
        """The related people of the genotype files: those that the predictors leave out of each other's scores. `listed` are those of
        --pairs, which have to be the same."""
        setup, held = self.single, self.store.relatives
        if held is None:
            if listed is not None:
                raise TableError(f"{self.store.path} was made without --pairs, so that the scores of relatives hold each other's "
                                 "traits; run summit pgs loco with the same --pairs first")
            return None
        near = held.among(self.at)
        first, second = np.sort(setup.rows[np.stack([near.first, near.second])], axis=0)
        order = np.lexsort((second, first))
        held = Relatives(setup.n_fam, first[order], second[order], near.relatedness[order])
        if listed is not None:
            ours = listed.among(setup.rows)
            first, second = np.sort(setup.rows[np.stack([ours.first, ours.second])], axis=0)
            order = np.lexsort((second, first))
            if not (np.array_equal(first[order], held.first) and np.array_equal(second[order], held.second)
                    and np.allclose(ours.relatedness[order], held.relatedness, rtol=0.0, atol=1e-3)):
                raise TableError(f"--pairs lists other related people than those of {self.store.path}, or other values for them; leave "
                                 "--pairs out to use those, or make the predictors with this table")
        return held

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
        """The traits less what the predictors explain, after the covariates (and with weights for relatives), and that part of each
        trait before them."""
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
        size = np.sqrt(single.yPy)
        if self.weights:
            out, found = self.weights(out)
            size = size * found["slope"]
            found["left"] = np.einsum("ij,ij->j", out, out) / np.square(size)
            self.related[chromosome] = found
            self.cross[chromosome] = related_mod.noise(self.relatives, out, found["inflation"]) / np.outer(size, size)
        else:
            self.cross[chromosome] = out.T @ out / np.outer(size, size)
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
                     f"{P} trait(s))" + ("" if not self.weights else
                                         f"; the squared statistics are divided by {np.median(self.related[chromosome]['inflation']):.4f} "
                                         "for related people"))
        return replace(self.double, Ytilde=np.concatenate([single.Ytilde, left], axis=1), score=score,
                       yPy=np.r_[single.yPy, np.einsum("ij,ij->j", left, left)])

    def correct(self, outputs, setup: Setup, chromosome: str, columns: slice) -> None:
        """Correct the statistics on the residuals for related people, after the pass of `setup` over the variants `columns`."""
        if not self.weights:
            return
        found = self.related[chromosome]
        related_mod.scale_linear(outputs, found["inflation"], columns, found["slope"])
        for models in setup.score:
            related_mod.ScoreCorrection(setup, models, self.relatives, self.threads).apply(outputs, columns)

    def entry(self) -> dict:
        """What the output says about the predictors."""
        chromosomes = [*self.store.chromosomes, ALL]
        for chromosome in chromosomes:
            if chromosome not in self.explained:
                self.residuals(chromosome)
        made = {key: self.store.manifest.get(key) for key in ("summit_version", "created", "scores_sha256", "variants", "method")}
        return {"directory": self.store.path.name, **{k: v for k, v in made.items() if v is not None},
                "chromosomes": self.store.chromosomes, "predictors": [self.store.traits[t] for t in self.used],
                "traits": {name: {"slope": [float(self.slope[c][t]) for c in self.store.chromosomes],
                                  "variance_explained": [float(self.explained[c][t]) for c in self.store.chromosomes],
                                  "variance_explained_by_all": float(self.explained[ALL][t]),
                                  **({"related": {c: self._weighted(c, t) for c in chromosomes}} if self.weights else {})}
                           for t, name in enumerate(self.single.traits)}}

    def overlaps(self) -> np.ndarray:
        """What the products of the statistics of each two traits have without any genetic effect, by chromosome and last for ALL: the
        products of what the predictors leave of the traits, over the same people and over related ones. Call `entry` first."""
        return np.stack([self.cross[c] for c in (*self.store.chromosomes, ALL)])

    def _weighted(self, chromosome: str, t: int) -> dict:
        found = self.related[chromosome]
        return {"correlation": [float(v) for v in found["tau"][:, t]],
                **{name: float(found[key][t]) for name, key in (("effect_scale", "slope"), ("inflation", "inflation"),
                                                                ("variance_left", "left"), ("deviation", "deviation"))}}


def _values(store: LocoStore, at: np.ndarray, used: np.ndarray, chromosome: int) -> np.ndarray:
    """The predictors of one chromosome, people x used."""
    out = np.empty((at.size, used.size))
    for column, trait in enumerate(used):
        out[:, column] = store.scores[trait, chromosome][at]
    return out


def prepare(setup: Setup, prefix: str, fid, iid, threads: int = 1) -> LocoSetup:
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
    return LocoSetup(setup, store, at, used, _twice(setup), total, np.array(varied), threads=threads)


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
