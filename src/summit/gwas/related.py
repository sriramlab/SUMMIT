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

After a whole-genome predictor that leaves families out (summit.loco), what relatives still share is noise that their trait values
can take out of each other. The linear model then tests a = M W^-1 r in place of the residuals r (`FamilyWeights`), with M the
projection off the covariates and

    W = I + q sum_d tau_d S_d,     tau_d = sum over the pairs of degree d of S_ij r_i r_j / (|S_d|^2 r'r / n).

The weights are a function of the trait, so the test is as valid as without them whatever W is, given the factor f of a. An effect b
of a variant gives E[x'a] = b s2 tr(M W^-1 M (I + S)), which for x'x is n s2: the slope of a on x is an estimate of g b with
g = tr(W^-1 (I + S)) / n, and is divided by g. The test then has the power of g^2 n s2 / (f a'a / n) unrelated people and unit
effects, which is known before any variant is tested. q is the one of 1, 1/2, 1/4, 1/8 and 0 (no weights) with the most power. It is
less than 1 where W is wrong, as in families whose parents share what they are not related by.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .. import gwascore
from ..core.relatives import Combination, Relatives, digest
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
        self.setup, self.relatives = setup, relatives.among(setup.rows)
        self.digest = digest(self.relatives)
        self.products = PairProducts(setup, self.relatives, threads) if self.relatives.pairs else None
        self.linear = inflation(setup, self.relatives, setup.Ytilde)
        self.scores = {models.family.name: ScoreCorrection(setup, models, self.relatives, threads) for models in setup.score}
        if log:
            log.info(f"{self.relatives.pairs} pair(s) of related people among those analyzed, {self.relatives.people.size} people; the "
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

    def entry(self, log=None, least_squares: bool = True) -> dict:
        """What an output says about the related people: that of the least-squares statistics with their factors, that of the statistics
        after a predictor without them, since it has its own by chromosome."""
        listed, found = self.relatives.relatedness, None
        if listed.size and self.products.weight > 0:
            found = float(listed @ self.products.kinship().relatedness / (listed @ listed))
            if log:
                log.info(f"the genotypes show {found:.2f} times the relatedness listed")
                if 0.4 < found < 0.6 or 1.7 < found < 2.3:
                    log.warn(f"the genotypes show {'half' if found < 1 else 'twice'} the relatedness that --pairs lists, as when a column "
                             f"of {'relatedness (twice the kinship) is named KINSHIP' if found < 1 else 'kinship is named RELATEDNESS'}. "
                             "The statistics are wrong if so; correct the name and run this again")
                elif not 0.8 < found < 1.25:
                    log.warn("the genotypes do not show the relatedness that --pairs lists; check that its column holds what its name "
                             "says and that its people are those of the genotype files")
        out = {"pairs": self.relatives.pairs, "people": int(self.relatives.people.size), "pairs_sha256": self.digest,
               "weight": 0.0 if self.products is None else self.products.weight, "genotype_relatedness": found}
        if least_squares:
            out.update({"inflation": {name: float(f) for name, f in zip(self.setup.traits, self.linear)},
                        "score_inflation": {name: scores.entry(self.setup.traits) for name, scores in self.scores.items()}})
        return out


def inflation(setup: Setup, relatives: Relatives, residuals: np.ndarray) -> np.ndarray:
    """The factor of each trait's squared statistics, for residuals (people x traits of `setup`) after the covariates."""
    out = np.empty(residuals.shape[1])
    for sharing, design, inverse in _designs(setup):
        out[sharing] = relatives.inflation(residuals[:, sharing], design, inverse)
    return _positive(out, setup.traits)


def noise(relatives: Relatives, residuals: np.ndarray, factor: np.ndarray) -> np.ndarray:
    """a_s'(I + S) a_t for each two columns of residuals, with the factors `factor` of `inflation` on the diagonal after a division by
    a_t'a_t."""
    products = residuals.T @ residuals
    square, out = np.diag(products), products + relatives.cross(residuals)
    root = np.sqrt(factor * square / np.diag(out))                       # what the covariates take out of the genotypes
    return out * np.outer(root, root)


def _designs(setup: Setup):
    """The traits that share their people and covariates, with those covariates (0 for other people) and (Z'Z)^-1."""
    first_of, pattern = missing_patterns(setup.obs)
    for d, first in enumerate(first_of):
        kept = setup.colmask[first].astype(float)
        yield np.flatnonzero(pattern == d), setup.Z * kept * setup.obs[:, first, None], setup.Hinv[first] * np.outer(kept, kept)


def _positive(values: np.ndarray, names) -> np.ndarray:
    if not (values > 0).all():
        raise ValueError("the listed relatedness gives a negative variance for a trait; check the kinship column of --pairs")
    return values


def scale_linear(outputs, factor: np.ndarray, columns: slice = slice(None), slope: np.ndarray | None = None) -> None:
    """Multiply the standard errors of the variants `columns` by the root of each trait's factor, and divide the effects and their
    standard errors by `slope`."""
    root = np.sqrt(factor)
    if slope is not None:
        root = root / slope
        _in_chunks(outputs.beta, 1.0 / slope, columns)
    _in_chunks(outputs.se, root, columns)


def _in_chunks(array: np.ndarray, by: np.ndarray, columns: slice) -> None:
    start, stop, _ = columns.indices(array.shape[1])
    for a in range(start, stop, CHUNK):
        part = np.s_[:, a: min(a + CHUNK, stop)]
        array[part] = array[part] * by[:, None]


class FamilyWeights:
    """Weights for the relatives in the residuals of the traits of `setup`, by trait and for any residuals."""

    def __init__(self, setup: Setup, relatives: Relatives) -> None:
        self.setup, self.relatives = setup, relatives
        self.fits = Combination(relatives, setup.obs)
        self.square, n = self.fits.squares(), relatives.people.size
        draws = int(np.clip(np.ceil(100_000 / n), 1, 16))
        self.signs = np.random.default_rng(1).choice(np.array([-1.0, 1.0]), size=(n, draws))

    def __call__(self, residuals: np.ndarray) -> tuple[np.ndarray, dict]:
        """a for the residuals (people x traits, after the covariates), and by trait: `tau` (q tau_d, degrees x traits), `slope` g,
        `inflation` f, and `deviation`: a bound on the standard deviation, over pairs of variants, of the difference between
        x_j'M W^-1 M x_k / g and x_j'x_k, as a share of n s_j s_k. The latter gives the means of statistics with the LD of the people."""
        size = np.einsum("ij,ij->j", residuals, residuals) / self.setup.n_trait
        tau = self.fits.quadratic(residuals, residuals) / np.where(self.square > 0, self.square * size, np.inf)
        out, best = residuals, self._weighted(residuals, 0.0 * tau)[1]
        for q in (1.0, 0.5, 0.25, 0.125):
            weighted, found = self._weighted(residuals, q * tau)
            better = found["power"] > best["power"]
            out = np.where(better, weighted, out)
            best = {name: np.where(better, found[name], best[name]) for name in best}
            if q < 1.0 and not better.any():
                break
        return out, best

    def _weighted(self, residuals: np.ndarray, tau: np.ndarray) -> tuple[np.ndarray, dict]:
        """a for the coefficients `tau`, or for a share of them with which W is positive definite, and what follows from them."""
        out, kept = self.fits.solve(1.0, tau, residuals)
        for sharing, design, inverse in _designs(self.setup):
            part = out[:, sharing]
            out[:, sharing] = part - design @ (inverse @ (design.T @ part))
        slope, deviation = self._means(tau * kept)
        found = {"tau": tau * kept, "slope": slope, "deviation": deviation, "inflation": inflation(self.setup, self.relatives, out)}
        return out, {**found, "power": np.square(slope) / (found["inflation"] * np.einsum("ij,ij->j", out, out))}

    def _means(self, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """g and the deviation. With T = W - I and B = I + S - W, W^-1 (I + S) = I + W^-1 B and
        tr(W^-1 B) = -tr(T B) + tr(T T W^-1 B), of which random signs measure only the last term."""
        matrices, seen, n = self.relatives.degrees, self.fits.seen, self.setup.n_trait
        trace, square = np.zeros(tau.shape[1]), np.zeros(tau.shape[1])
        times = lambda c, v: seen * sum((s @ v) * by for s, by in zip(matrices, c))
        known, held = -(tau * (1.0 - tau) * self.square).sum(axis=0), []
        for sign in self.signs.T:
            w = sign[:, None] * seen
            v = self.fits.solve_related(np.ones(tau.shape[1]), tau, times(1.0 - tau, w))[0]
            trace += np.einsum("ij,ij->j", times(tau, times(tau, w)), v)
            held.append((w + v, w + times(np.ones_like(tau), w)))
        slope = 1.0 + (known + trace / len(held)) / n
        for inverse, plain in held:
            square += np.square(inverse / slope - plain).sum(axis=0)
        alone = n - seen.sum(axis=0)
        return slope, np.sqrt(square / len(held) + alone * np.square(1.0 / slope - 1.0)) / n


class ScoreCorrection:
    """What the relatives change in the score tests of a family."""

    def __init__(self, setup: Setup, models, relatives: Relatives, threads: int = 1) -> None:
        self.models, self.threads = models, threads
        self.factor = _positive(relatives.inflation(models.resid), models.index)
        label = np.where(setup.obs[:, models.index], 0, draws.NONE).astype(np.uint8)
        first = np.arange(models.T + 1, dtype=np.int32)
        self.alone, self.related = (draws.cumulants(models.resid, label, first, pairs, threads) for pairs in (None, relatives))

    def entry(self, traits) -> dict:
        return {traits[t]: float(f) for t, f in zip(self.models.index, self.factor)}

    def shrinkage(self, trait: np.ndarray, z: np.ndarray, info: np.ndarray) -> np.ndarray:
        """What to multiply the normal score z of a P value by, item by item, for the information of the trait's score test."""
        out, at = 1.0 / np.sqrt(self.factor[trait]), np.flatnonzero(np.isfinite(z) & (np.abs(z) > 1.5) & (info > 0))
        if at.size:
            trait, size = trait[at].astype(np.int32), np.abs(z[at])
            count = info[at] / self.alone[2][trait]
            ours, plain = (draws.normal_scores(tables, trait, size, count, self.threads) for tables in (self.related, self.alone))
            out[at] = np.where(plain > 0, ours / np.where(plain > 0, plain, 1.0), out[at])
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
            trait = np.repeat(np.arange(z.shape[0]), z.shape[1])
            shrinkage = self.shrinkage(trait, z.ravel(), info.ravel()).reshape(z.shape)
            arrays["p"][part] = np.where(np.isfinite(p), 2.0 * stats.norm.sf(size * shrinkage), np.nan)
            arrays["z"][part] = z / np.sqrt(factor)
            for role in ("u", "info"):
                arrays[role][part] = arrays[role][part] / factor
        rows = outputs.refits[name]
        here = [k for k, row in enumerate(rows) if start <= row[0] < stop]
        if here:                                               # the likelihood ratios of Firth's regression, as squared normal scores
            index, trait = (np.array([rows[k][c] for k in here], np.int64) for c in (0, 1))
            z, info = (np.array([arrays[role][t, v] for v, t in zip(index, trait)], float) for role in ("z", "info"))
            shrinkage = self.shrinkage(trait, z * np.sqrt(self.factor[trait]), info * self.factor[trait])      # at the score's own z
            lrt = np.array([rows[k][3] for k in here], float) * np.square(shrinkage)
            for k, value in zip(here, lrt):
                rows[k] = (*rows[k][:3], float(value), rows[k][4])
