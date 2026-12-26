"""P values of a set of variants: of its burden, of SKAT (Wu et al. 2011) and of ACAT-V (Liu et al. 2019), which let the effects
of the variants differ in size and direction. All rest on the scores of the least-squares model, for 0/1 traits too.

A score sums the residuals of a few carriers, so that it is far from normal when the trait is skewed, has heavy tails or is 0/1.
Without an effect the carriers are a random draw of people who are alike, and the distribution of their sum follows from that of
the residuals by the saddlepoint approximation (cumulants). Each score is replaced by the normal score with the same P value.
A rare allele can be more frequent in one ancestry, and the trait can vary more there, as a 0/1 trait does where it is common. The
draw is therefore from the people in whom the covariates predict nearly the same variance of the trait, given how many of the
carriers are among them (strata). Relatives share alleles, which adds their pairs to the distribution.

With U_j = x_j'r / s the score of variant j, Q = sum_j U_j^2 is distributed as sum_k l_k chi2_1 without any effect, where the
l_k are the eigenvalues of X'PX. ACAT-V combines the P values of the variants, each weighted by its variance. The variants with
few minor alleles enter as one, the sum of their alleles (as in SAIGE-GENE+, Zhou et al. 2022), since the score of each alone is
far from normal. All minor alleles have the same weight: the usual weights of SKAT, the Beta(1, 25) density of the frequency,
differ by less than a fifth below 1%.

P values of SKAT come from the eigenvalues where Q is more than a standard deviation above its mean, which includes all below
about 0.1, and elsewhere from the chi-square with the same mean and variance."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse, special

from .. import gwascore
from ..core.carriers import Carriers
from .burden import Sets
from .pairs import Designs

FEW = 10                             # minor alleles up to which variants enter as one
POINTS, BEND, REACH, CELLS = 160, 5.0, 40.0, 2048   # the table of the cumulants; the compiled code has the same BEND
ALIKE, FEWEST, WIDEST = 1.25, 200, 8  # ratio of the variances in a stratum, its least people, and steps of that ratio from the mean
NONE = 255                           # the stratum of a person without the trait, here and in the compiled code


@dataclass
class SetTests:
    burden: np.ndarray               # sets x traits, P values
    skat: np.ndarray                 # sets x traits, P values; NaN where nobody with the trait has a minor allele
    variants: np.ndarray             # ACAT-V
    tested: np.ndarray               # variants of each set that enter, those with few alleles as one


def combine(p, group, groups: int, weights=1.0) -> np.ndarray:
    """One P value for each group of them, whatever their correlation, by the Cauchy combination (Liu and Xie 2020). Missing
    ones are left out, and P values above 0.99 count as 0.99, so that one of them cannot hide a small one."""
    p = np.asarray(p, float)
    held = np.isfinite(p)
    w = np.where(held, weights, 0.0)
    p = np.where(held, np.clip(p, 1e-300, 0.99), 0.5)
    each = np.where(p < 1e-10, 1.0 / (np.pi * p), np.tan(np.pi * (0.5 - p)))  # tan loses its digits near pi / 2
    total = np.bincount(group, w, groups)
    with np.errstate(all="ignore"):
        mean = np.bincount(group, w * each, groups) / total
        out = np.where(mean > 1e10, 1.0 / (np.pi * mean), 0.5 - np.arctan(mean) / np.pi)
    return np.where(total > 0, out, np.nan)


def strata(setup) -> tuple[np.ndarray, np.ndarray]:
    """People x traits, the stratum of each person among those of the trait, and the number of the first stratum of each trait when
    those of all traits are counted one after another. People are together when the covariates predict nearly the same variance of
    the trait for them, by the least squares of the squared residual."""
    label = np.full(setup.obs.shape, NONE, np.uint8)
    for t in range(setup.P):
        s = setup.obs[:, t]
        y, square = setup.Y[s, t], np.square(setup.Ytilde[s, t])
        low, high = y.min(), y.max()
        if ((y == low) | (y == high)).all():                              # with two values, the prediction gives the variance
            fitted = y - setup.Ytilde[s, t]
            variance = (fitted - low) * (high - fitted)
        else:
            x, inverse = setup.Z[s], setup.Hinv[t] * np.outer(setup.colmask[t], setup.colmask[t])
            variance = x @ (inverse @ (x.T @ square))
        variance = variance / max(square.mean(), 1e-300)
        step = np.rint(np.log(np.clip(variance, 1e-6, None)) / np.log(ALIKE)).clip(-WIDEST, WIDEST).astype(np.int64)
        people = np.bincount(step + WIDEST)
        groups = [[k] for k in np.flatnonzero(people)]
        count = [int(people[k]) for k, in groups]
        while len(groups) > 1 and min(count) < FEWEST:                    # a small one joins the smaller of its neighbours
            k = int(np.argmin(count))
            j = min((i for i in (k - 1, k + 1) if 0 <= i < len(groups)), key=count.__getitem__)
            groups[j], count[j] = groups[j] + groups[k], count[j] + count[k]
            del groups[k], count[k]
        of = np.zeros(people.size, np.uint8)
        for g, steps in enumerate(groups):
            of[steps] = g
        label[s, t] = of[step + WIDEST]
    return label, np.r_[0, np.cumsum([label[setup.obs[:, t], t].max() + 1 for t in range(setup.P)])].astype(np.int32)


def cumulants(residuals: np.ndarray, label: np.ndarray, first: np.ndarray, relatives=None) -> tuple[np.ndarray, ...]:
    """The cumulant generating function K(s) of what one minor allele adds to the score of a trait in each stratum, with K' and K'',
    at POINTS values of s on either side of 0. They reach the s at which the most extreme residual, r_max, has all the
    weight: s r_max = REACH, against the logarithm of the number of people. Returns the reach of each trait on either side, the table
    (strata x points x 3) and the variance of the residuals (columns) of each trait.

    A carrier is a random one of the n people of the stratum, and K = log mean exp(s r) for their residuals r less the mean there.
    Relatives i and j with relatedness S_ij carry a copy of the same allele with that probability if one of them does, so that to
    first order in S (summit.core.relatives) the mean gains the sum of S_ij (exp(s r_i) - 1) (exp(s r_j) - 1) over their pairs, over
    n; half of a pair belongs to the stratum of each. The second derivative at 0 is then the variance of the score, r'(I + S) r / n,
    whatever makes the relatives alike."""
    T, step = residuals.shape[1], np.sinh(np.linspace(0.0, BEND, POINTS + 1)[1:]) / np.sinh(BEND)
    scale, table, spread = np.empty((T, 2)), np.zeros((first[-1], 2 * POINTS + 1, 3)), np.empty(T)
    for t in range(T):
        seen, G = np.flatnonzero(label[:, t] != NONE), int(first[t + 1] - first[t])
        r, g = residuals[seen, t], label[seen, t].astype(np.int64)
        spread[t], people = r.var(), np.bincount(g, minlength=G)
        r = r - (np.bincount(g, r, G) / people)[g]
        low, high, cells = r.min(), r.max(), max(CELLS // G, CELLS // 8)
        cell = g * cells + np.minimum((r - low) * (cells / (high - low)), cells - 1).astype(np.int64)
        held, cell, count = np.unique(cell, return_inverse=True, return_counts=True)       # people with nearly the same residual
        mean, begin = np.bincount(cell, r) / count, np.searchsorted(held, np.arange(G) * cells)
        shared = None
        if relatives is not None and relatives.pairs:
            of = np.full(len(residuals), -1, np.int64)
            of[seen] = cell
            a, b = of[relatives.first], of[relatives.second]
            both = (a >= 0) & (b >= 0)
            a, b, half = a[both], b[both], 0.5 * relatives.relatedness[both]
            shared = sparse.csr_matrix((np.r_[half, half], (np.r_[a, b], np.r_[b, a])), shape=(held.size,) * 2)
        reach = np.array([REACH / -low, REACH / high])
        while True:
            s = np.r_[-reach[0] * step[::-1], 0.0, reach[1] * step]
            alone, both = _moments(s, mean, count, shared, begin)
            total = alone + both
            bad = (total[:, :, 0] <= 0.25 * alone[:, :, 0]).any(axis=1)
            if not bad.any():
                break
            # relatives with opposite extreme residuals: the first order in S ends before this s, and the table with it
            reach *= np.where([bad[:POINTS].any(), bad[POINTS + 1:].any()], 0.7, 1.0)
        value, slope, bend = np.moveaxis(total / people[None, :, None], 2, 0)
        slope = slope / value
        table[first[t]: first[t + 1]] = np.stack([np.log(value), slope, bend / value - slope ** 2], axis=2).transpose(1, 0, 2)
        table[first[t]: first[t + 1], POINTS, :2] = 0.0
        scale[t] = reach
    return scale, table, spread


def _moments(s, mean, count, shared, begin) -> tuple[np.ndarray, np.ndarray]:
    """The sums over the people of each stratum of exp(s r), and their first two derivatives (points x strata x 3), and those of
    their pairs. Cells of people with the residual `mean` come stratum by stratum, from `begin` on."""
    e = np.exp(np.outer(s, mean))
    powers = [e, e * mean, e * mean ** 2]
    alone = np.stack([np.add.reduceat(p * count, begin, axis=1) for p in powers], axis=2)
    if shared is None:
        return alone, np.zeros_like(alone)
    powers[0] = e - 1.0
    toward = [(shared @ p.T).T for p in powers]
    terms = [powers[0] * toward[0], powers[1] * toward[0] + powers[0] * toward[1],
             powers[2] * toward[0] + 2.0 * powers[1] * toward[1] + powers[0] * toward[2]]
    return alone, np.stack([np.add.reduceat(p, begin, axis=1) for p in terms], axis=2)


def set_tests(setup, sets: Sets, carriers: Carriers, designs: Designs, threads: int, relatives=None) -> SetTests:
    """`relatives`: the listed pairs among the people analysed (summit.core.relatives)."""
    value, df, acat, burden = (np.empty((len(sets), setup.P)) for _ in range(4))
    scaled = np.ascontiguousarray(setup.Ytilde / np.sqrt(designs.residual))
    entered = np.empty(len(sets), np.int64)
    label, first = strata(setup)
    gwascore.gene_variance(carriers.ptr, carriers.people, carriers.copies, (carriers.minor <= FEW).astype(np.uint8),
                           sets.row_ptr, sets.variants(), scaled, designs.observed, designs.design.astype(np.int32),
                           setup.Z, designs.inverse, *cumulants(scaled, label, first, relatives), label, first, value, df, acat, burden,
                           entered, threads)
    return SetTests(burden, np.where(df > 0, special.chdtrc(np.where(df > 0, df, 1.0), np.nan_to_num(value)), value), acat, entered)
