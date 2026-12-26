"""The distribution of the score of a rare variant without an effect: the sum of the residuals of a random draw of people, its
carriers. The saddlepoint approximation needs the cumulant generating function of what one minor allele adds, which is tabulated
here for each trait and turned into P values by the compiled code (src/native/gene_variance.inc)."""
from __future__ import annotations

import numpy as np

from .. import gwascore

POINTS, BEND, REACH, CELLS = 160, 5.0, 40.0, 2048   # the table of the cumulants; the compiled code has the same BEND
ALIKE, FEWEST, WIDEST = 1.25, 200, 40  # ratio of the variances in a stratum, its least people, and steps of that ratio from the mean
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


def centred(residuals: np.ndarray, label: np.ndarray, first: np.ndarray) -> np.ndarray:
    """The residuals less their mean in each stratum of a trait. The mean is not 0 where the trait depends on the covariates otherwise
    than linearly, and an allele that is frequent there would take the score with it."""
    out = np.array(residuals, order="C")
    for t in range(out.shape[1]):
        seen, G = label[:, t] != NONE, int(first[t + 1] - first[t])
        g = label[seen, t].astype(np.int64)
        out[seen, t] -= (np.bincount(g, out[seen, t], G) / np.bincount(g, minlength=G))[g]
    return out


def cumulants(residuals: np.ndarray, label: np.ndarray, first: np.ndarray, relatives=None, threads: int = 1) -> tuple[np.ndarray, ...]:
    """The cumulant generating function K(s) of what one minor allele adds to the score of a trait in each stratum, with K' and K'',
    at POINTS values of s on either side of 0. They reach the s at which the most extreme residual, r_max, has all the
    weight: s r_max = REACH, against the logarithm of the number of people. Returns the reach of each trait on either side, the table
    (strata x points x 3) and the variance of the residuals (columns) of each trait.

    A carrier is a random one of the n people of the stratum, and K = log mean exp(s r) for their residuals r less the mean there.
    `relatives` (summit.core.relatives) carry copies of the same alleles, which the compiled code allows for (family_cumulants in
    src/native/gene_variance.inc). What they add to K is smooth in the variable u that spaces the points, s = reach sinh(u) / sinh(BEND),
    and has its derivatives from the differences between points."""
    T, h = residuals.shape[1], BEND / POINTS
    step = np.sinh(h * np.arange(1, POINTS + 1)) / np.sinh(BEND)
    scale, table, spread = np.empty((T, 2)), np.zeros((first[-1], 2 * POINTS + 1, 3)), np.empty(T)
    for t in range(T):
        seen, G = np.flatnonzero(label[:, t] != NONE), int(first[t + 1] - first[t])
        r, g = residuals[seen, t], label[seen, t].astype(np.int64)
        spread[t], people = r.var(), np.bincount(g, minlength=G)
        r = r - (np.bincount(g, r, G) / people)[g]
        reach = scale[t] = REACH / -r.min(), REACH / r.max()
        s = np.r_[-reach[0] * step[::-1], 0.0, reach[1] * step]
        held = _cells(r, g, G)
        value, slope, bend = ((_sums(s, held, k, G) / people).T for k in range(3))
        slope = slope / value
        table[first[t]: first[t + 1]] = np.stack([np.log(value), slope, bend / value - slope ** 2], axis=2)
        if relatives is not None and relatives.pairs:
            of = np.zeros((relatives.people.size, 2))
            of[:, 1] = NONE
            at = np.searchsorted(relatives.people, seen)
            both = np.flatnonzero(relatives.people[np.minimum(at, relatives.people.size - 1)] == seen)
            of[at[both]] = np.c_[r[both], g[both]]
            single = np.ones(seen.size, bool)
            single[both] = False
            table[first[t]: first[t + 1]] += _shared(relatives, of[:, 0], of[:, 1].astype(np.uint8), _cells(r[single], g[single], G),
                                                     np.bincount(g[single], minlength=G), people, held, reach, h, threads)
        table[first[t]: first[t + 1], POINTS, :2] = 0.0
    return scale, table, spread


def _cells(r: np.ndarray, g: np.ndarray, G: int) -> tuple[np.ndarray, ...]:
    """People with nearly the same residual: the mean of each cell, its people, its stratum."""
    if not r.size:
        return np.zeros(0), np.zeros(0), np.zeros(0, np.int64)
    low, high, cells = r.min(), r.max(), max(CELLS // G, CELLS // 8)
    cell = g * cells + np.minimum((r - low) * (cells / max(high - low, 1e-300)), cells - 1).astype(np.int64)
    held, cell, count = np.unique(cell, return_inverse=True, return_counts=True)
    return np.bincount(cell, r) / count, count.astype(float), held // cells


def _sums(s: np.ndarray, cells: tuple[np.ndarray, ...], power: int, G: int) -> np.ndarray:
    """The sums of r^power exp(s r) over the people of each stratum, points x strata."""
    mean, count, of = cells
    e = np.exp(np.outer(s, mean)) * (count * mean ** power)
    return np.stack([e[:, of == g].sum(axis=1) for g in range(G)], axis=1)


def _shared(relatives, r, stratum, single, solitary, people, everyone, reach, h: float, threads: int) -> np.ndarray:
    """What relatives add to K, K' and K'', strata x points x 3."""
    G, sides = people.size, []
    for side in (-1, 1):
        u = h * np.arange(-3, POINTS + 4)                      # on the side, with three points more at either end
        size = reach[0 if side < 0 else 1] / np.sinh(BEND)
        s, out = side * size * np.sinh(u), np.empty((u.size, G))
        gwascore.family_cumulants(*relatives.sharing, r, stratum, s, _sums(s, single, 0, G), solitary.astype(float), people.astype(float),
                                  out, threads)
        more = out - np.log(_sums(s, everyone, 0, G) / people)
        one, two = (sum(w * more[k: len(u) - 6 + k] for k, w in enumerate(weights)) for weights in (
            np.array([-1.0, 9.0, -45.0, 0.0, 45.0, -9.0, 1.0]) / (60.0 * h),
            np.array([2.0, -27.0, 270.0, -490.0, 270.0, -27.0, 2.0]) / (180.0 * h * h)))
        ds, dds = side * size * np.cosh(u[3:-3]), side * size * np.sinh(u[3:-3])
        slope = one / ds[:, None]
        sides.append(np.stack([more[3:-3], slope, (two - slope * dds[:, None]) / np.square(ds)[:, None]], axis=2))
    low, high = sides
    return np.concatenate([low[:0:-1], 0.5 * (low[:1] + high[:1]), high[1:]]).transpose(1, 0, 2)


def normal_scores(tables, trait: np.ndarray, z: np.ndarray, count: np.ndarray, threads: int = 1) -> np.ndarray:
    """The normal score with the P value of a score of size z for the sum over `count` minor alleles, item by item. `tables` is what
    `cumulants` gives for one stratum per trait."""
    out = np.empty(len(z))
    gwascore.normal_scores(*tables, np.arange(len(tables[0]) + 1, dtype=np.int32), np.ascontiguousarray(trait, np.int32),
                           np.ascontiguousarray(z, np.float64), np.ascontiguousarray(count, np.float64), out, threads)
    return out
