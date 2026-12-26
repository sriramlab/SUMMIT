"""The distribution of the score of a rare variant without an effect: the sum of the residuals of a random draw of people, its
carriers. The saddlepoint approximation needs the cumulant generating function of what one minor allele adds, which is tabulated
here for each trait and turned into P values by the compiled code (src/native/gene_variance.inc)."""
from __future__ import annotations

import numpy as np
from scipy import sparse

from .. import gwascore

POINTS, BEND, REACH, CELLS = 160, 5.0, 40.0, 2048   # the table of the cumulants; the compiled code has the same BEND
ALIKE, FEWEST, WIDEST = 1.25, 200, 8  # ratio of the variances in a stratum, its least people, and steps of that ratio from the mean
NONE = 255                           # the stratum of a person without the trait, here and in the compiled code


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


def normal_scores(tables, trait: np.ndarray, z: np.ndarray, count: np.ndarray, threads: int = 1) -> np.ndarray:
    """The normal score with the P value of a score of size z for the sum over `count` minor alleles, item by item. `tables` is what
    `cumulants` gives for one stratum per trait."""
    out = np.empty(len(z))
    gwascore.normal_scores(*tables, np.arange(len(tables[0]) + 1, dtype=np.int32), np.ascontiguousarray(trait, np.int32),
                           np.ascontiguousarray(z, np.float64), np.ascontiguousarray(count, np.float64), out, threads)
    return out
