"""Related people in a GWAS (summit sumstats --pairs).

The genotypes of a variant without an effect are random given the pedigree, whatever makes relatives alike in a trait. The squared
statistic of trait t is then too large by the factor f_t of summit.core.relatives, one number per trait. The GWAS runs as
usual, and its standard errors are multiplied by the square root of f_t afterwards. A score test of a rare variant is calibrated by
the saddlepoint approximation, whose curve the relatives change too: the ratio of the normal scores with and without them, for a
draw of as many alleles as the variant has (summit.gwas.draws), takes the place of 1 / sqrt(f_t). It is that number for a common
variant.

Heritability and genetic correlation are estimated from products over pairs of people, and the pairs listed have to be left out of
them. For the residuals r_s and r_t of two traits this takes

    c_st = sum over the listed pairs, both ways round, of K_ij r_si r_tj / sqrt(<r_s, r_s> <r_t, r_t>),

where K is the relatedness that the genotypes of the GWAS show after its covariates. K is formed in the pass over the genotypes.
"""
from __future__ import annotations

import hashlib

import numpy as np
from scipy import stats

from .. import gwascore
from ..core.relatives import Relatives
from . import draws
from .setup import Setup, missing_patterns

CHUNK = 1 << 16                         # variants of an output that are changed at a time


class PairProducts:
    """K of each listed pair, from the variants of a pass: K_ij = (n - k) sum_j g_ij g_i'j / sum_j V_j, where g_j is the residual
    of variant j after the k covariates, divided by the root of the sum of squares of the variant before them, and V_j is g_j'g_j."""

    def __init__(self, setup: Setup, relatives: Relatives, threads: int = 1) -> None:
        people = relatives.people
        self.relatives, self.threads = relatives, max(1, int(threads))
        self.first, self.second = (np.searchsorted(people, side) for side in (relatives.first, relatives.second))
        self.byte, self.shift = setup.row_byte[people], setup.row_shift[people]
        self.design, self.total = setup.Z[people], setup.Z.sum(axis=0)
        gram = setup.Z.T @ setup.Z
        self.solve, self.free = np.linalg.pinv(gram, hermitian=True), setup.n - np.linalg.matrix_rank(gram, hermitian=True)
        K = gram.shape[0]
        self.products, self.toward, self.square = np.zeros(relatives.pairs), np.zeros((people.size, K)), np.zeros((K, K))
        self.weight = 0.0

    def add(self, packed: np.ndarray, mean: np.ndarray, spread: np.ndarray, cross: np.ndarray) -> None:
        """Add variants. Of the count of .bim column-5 alleles less its mean `mean`, with 0 at a missing call: `spread` is the sum of
        squares and `cross` (variants x covariates) the products with the covariates, over everyone analysed."""
        varies = spread > 1e-8
        scale = np.where(varies, 1.0 / np.sqrt(np.where(varies, spread, 1.0)), 0.0)
        cross = cross * scale[:, None]
        coefficient = np.ascontiguousarray(cross @ self.solve)
        self.weight += float((varies - np.einsum("jk,jk->j", cross, coefficient)).sum())
        self.square += coefficient.T @ coefficient
        gwascore.pair_products(packed, self.byte, self.shift, np.ascontiguousarray(mean, dtype=np.float64), scale, coefficient,
                               self.first, self.second, self.products, self.toward, self.threads)

    def kinship(self) -> Relatives:
        """The listed pairs with K in the place of their relatedness."""
        a, b, z = self.first, self.second, self.design
        out = (self.products - np.einsum("ij,ij->i", z[a], self.toward[b]) - np.einsum("ij,ij->i", z[b], self.toward[a])
               + np.einsum("ij,ij->i", z[a] @ self.square, z[b]))
        return Relatives(self.relatives.n, self.relatives.first, self.relatives.second, self.free * out / max(self.weight, 1e-300))


class Related:
    """The related people of a GWAS: the factors of its traits, and K."""

    def __init__(self, setup: Setup, relatives: Relatives, threads: int = 1, log=None) -> None:
        self.setup, self.digest = setup, digest(relatives)
        self.relatives = relatives.among(setup.rows)
        self.products = PairProducts(setup, self.relatives, threads) if self.relatives.pairs else None
        self.linear = inflation(setup, self.relatives, setup.Ytilde)
        self.scores = {models.family.name: ScoreCorrection(setup, models, self.relatives, threads) for models in setup.score}
        if log:
            log.info(f"{self.relatives.pairs} pair(s) of related people among those analysed, {self.relatives.people.size} people; the "
                     f"squared statistics are divided by {np.median(self.linear):.4f} (median over the traits; {self.linear.min():.4f} "
                     f"to {self.linear.max():.4f})")

    def correct(self, outputs, setup: Setup) -> None:
        """Correct the statistics of a pass over `setup`."""
        scale_linear(outputs, self.linear)
        for models in setup.score:
            self.scores[models.family.name].apply(outputs)

    def cross_terms(self) -> np.ndarray:
        """c_st for every pair of traits, from the variants of the pass."""
        residuals = self.setup.Ytilde
        if not self.relatives.pairs:
            return np.zeros((residuals.shape[1],) * 2)
        size = np.sqrt(np.where(self.setup.yPy > 0, self.setup.yPy, np.nan))
        return self.products.kinship().cross(residuals) / np.outer(size, size)

    def entry(self, log=None) -> dict:
        """What the output says about the related people."""
        listed, found = self.relatives.relatedness, None
        if listed.size and self.products.weight > 0:
            found = float(listed @ self.products.kinship().relatedness / (listed @ listed))
            if log:
                log.info(f"the genotypes show {found:.2f} times the relatedness listed")
                if not 0.8 < found < 1.25:
                    log.warn("the genotypes do not show the relatedness that --pairs lists; check that its column holds what its name "
                             "says and that its people are those of the genotype files")
        return {"pairs": self.relatives.pairs, "people": int(self.relatives.people.size), "pairs_sha256": self.digest,
                "weight": 0.0 if self.products is None else self.products.weight, "genotype_relatedness": found,
                "inflation": {name: float(f) for name, f in zip(self.setup.traits, self.linear)},
                "score_inflation": {name: scores.entry(self.setup.traits) for name, scores in self.scores.items()}}


def inflation(setup: Setup, relatives: Relatives, residuals: np.ndarray) -> np.ndarray:
    """The factor of each trait's squared statistics, for residuals (people x traits of `setup`) after the covariates."""
    out = np.empty(residuals.shape[1])
    first_of, pattern = missing_patterns(setup.obs)
    for d, first in enumerate(first_of):
        sharing, kept = np.flatnonzero(pattern == d), setup.colmask[first].astype(float)
        design = setup.Z * kept * setup.obs[:, first, None]
        out[sharing] = relatives.inflation(residuals[:, sharing], design, setup.Hinv[first] * np.outer(kept, kept))
    return _positive(out, setup.traits)


def _positive(values: np.ndarray, names) -> np.ndarray:
    if not (values > 0).all():
        raise ValueError("the listed relatedness gives a negative variance for a trait; check the kinship column of --pairs")
    return values


def digest(relatives: Relatives) -> str:
    """Identifies a set of pairs and their relatedness among the people of the genotype files, without naming anyone."""
    value = hashlib.sha256()
    for part in (relatives.first.astype("<i8"), relatives.second.astype("<i8"), np.round(relatives.relatedness, 6).astype("<f8")):
        value.update(part.tobytes())
    return value.hexdigest()


def scale_linear(outputs, factor: np.ndarray, columns: slice = slice(None)) -> None:
    """Multiply the standard errors of the variants `columns` by the root of each trait's factor."""
    _in_chunks(outputs.se, np.sqrt(factor), columns)


def _in_chunks(array: np.ndarray, by: np.ndarray, columns: slice) -> None:
    start, stop, _ = columns.indices(array.shape[1])
    for a in range(start, stop, CHUNK):
        part = np.s_[:, a: min(a + CHUNK, stop)]
        array[part] = array[part] * by[:, None]


class ScoreCorrection:
    """What the relatives change in the score tests of a family."""

    def __init__(self, setup: Setup, models, relatives: Relatives, threads: int = 1) -> None:
        self.models, self.threads = models, threads
        self.factor = _positive(relatives.inflation(models.resid), models.index)
        label = np.where(setup.obs[:, models.index], 0, draws.NONE).astype(np.uint8)
        first = np.arange(models.T + 1, dtype=np.int32)
        self.alone, self.related = (draws.cumulants(models.resid, label, first, pairs) for pairs in (None, relatives))

    def entry(self, traits) -> dict:
        return {traits[t]: float(f) for t, f in zip(self.models.index, self.factor)}

    def shrinkage(self, z: np.ndarray, info: np.ndarray) -> np.ndarray:
        """What to multiply the normal score of each P value by (traits x variants, as z and the information)."""
        out = np.repeat(1.0 / np.sqrt(self.factor)[:, None], z.shape[1], axis=1)
        trait, at = np.nonzero(np.isfinite(z) & (np.abs(z) > 1.5) & (info > 0))
        if trait.size:
            size, count = np.abs(z[trait, at]), info[trait, at] / self.alone[2][trait]
            ours, plain = (draws.normal_scores(tables, trait, size, count, self.threads) for tables in (self.related, self.alone))
            out[trait, at] = np.where(plain > 0, ours / np.where(plain > 0, plain, 1.0), out[trait, at])
        return out

    def apply(self, outputs, columns: slice = slice(None)) -> None:
        """Correct the variants `columns` of an output: the score and its variance are divided by the factor, which leaves the effect
        U / I as it is and divides z by the factor's root, and each P value becomes that of a smaller normal score."""
        name, factor = self.models.family.name, self.factor[:, None]
        arrays = outputs.score[name]
        start, stop, _ = columns.indices(arrays["z"].shape[1])
        for a in range(start, stop, CHUNK):
            part = np.s_[:, a: min(a + CHUNK, stop)]
            z, p, info = (np.asarray(arrays[role][part], float) for role in ("z", "p", "info"))
            size = np.where(p > 1e-300, stats.norm.isf(np.clip(p, 1e-300, 1.0) / 2.0), np.abs(z))
            arrays["p"][part] = np.where(np.isfinite(p), 2.0 * stats.norm.sf(size * self.shrinkage(z, info)), np.nan)
            arrays["z"][part] = z / np.sqrt(factor)
            for role in ("u", "info"):
                arrays[role][part] = arrays[role][part] / factor
        rows = outputs.refits[name]
        rows[:] = [(index, j, beta, lrt / factor[j, 0], converged) if start <= index < stop else (index, j, beta, lrt, converged)
                   for index, j, beta, lrt, converged in rows]
