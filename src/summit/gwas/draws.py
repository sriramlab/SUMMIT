"""The distribution of the score of a rare variant without an effect: the sum of the residuals of a random draw of people, its
carriers. The saddlepoint approximation needs the cumulant generating function of what one minor allele adds, which is tabulated
here for each trait and turned into P values by the compiled code (src/native/gene_variance.inc)."""
from __future__ import annotations

import numpy as np

from .. import gwascore

POINTS, BEND, REACH, CELLS = 160, 5.0, 40.0, 2048   # the table of the cumulants; the compiled code has the same BEND
ALIKE, FEWEST, WIDEST = 1.25, 200, 40  # ratio of the variances in a stratum, its least people, and steps of that ratio from the mean
NONE = 255                           # the stratum of a person without the trait, here and in the compiled code


def strata(setup, relatives=None) -> tuple[np.ndarray, np.ndarray]:
    """People x traits, the stratum of each person among those of the trait, and the number of the first stratum of each trait when
    those of all traits are counted one after another. People are together when the covariates predict nearly the same variance of
    the trait for them, by the least squares of the squared residual. The strata are for alleles that are more frequent where the
    variance is larger, as with ancestry. A family is alike in that, and enters one stratum as a whole, with its mean variance."""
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
        if relatives is not None and relatives.pairs:
            every, family = np.zeros(s.size), relatives.families
            every[s], seen = variance, s[relatives.people]
            mean = np.bincount(family, every[relatives.people] * seen) / np.maximum(np.bincount(family, seen), 1)
            every[relatives.people] = mean[family]
            variance = every[s]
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
    at POINTS values of s on either side of 0. They reach the s at which the most extreme residual of the side, r_max, has all the
    weight: s r_max = REACH, against the logarithm of the number of people. They are s = w sinh(u) for equal steps of u, with w such
    that the largest residual of either side is resolved near 0. Returns the reach of each trait on either side, the table
    (strata x points x 3) and the variance of the residuals (columns) of each trait.

    A carrier is a random one of the n people of the stratum, and K = log mean exp(s r) for their residuals r less the mean there.
    `relatives` (summit.core.relatives) carry copies of the same alleles, which the compiled code allows for (family_cumulants in
    src/native/gene_variance.inc). That K is for clusters within a stratum and for a given number of alleles. Its curvature at 0 is below
    the variance r'(I + S)r / n that relatives give the score where relatives are in different strata, and where people with many
    relatives have other residuals than the rest. The difference enters as a normal part, s^2 / 2 times it."""
    T = residuals.shape[1]
    scale, table, spread = np.empty((T, 2)), np.empty((first[-1], 2 * POINTS + 1, 3)), np.empty(T)
    for t in range(T):
        seen, G = np.flatnonzero(label[:, t] != NONE), int(first[t + 1] - first[t])
        r, g = residuals[seen, t], label[seen, t].astype(np.int64)
        spread[t], people = r.var(), np.bincount(g, minlength=G)
        r = r - (np.bincount(g, r, G) / people)[g]
        scale[t] = REACH / -r.min(), REACH / r.max()
        s = grid(scale[t])
        if relatives is not None and relatives.pairs:
            of = _with_relatives(relatives, seen, r, g, people, s, threads)
        else:
            value, slope, bend = np.moveaxis(_sums(s, _cells(r, g, G), G), 2, 0) / people
            of = np.stack([np.log(value), slope / value, bend / value - np.square(slope / value)], axis=2)
        table[first[t]: first[t + 1]] = of.transpose(1, 0, 2)
        table[first[t]: first[t + 1], POINTS, :2] = 0.0
    return scale, table, spread


def grid(reach: np.ndarray) -> np.ndarray:
    """The points s of the table of a trait, from its reach on either side."""
    width, share = reach.min() / np.sinh(BEND), np.arange(1, POINTS + 1) / POINTS
    down, up = (width * np.sinh(np.arcsinh(end / width) * share) for end in reach)
    return np.r_[-down[::-1], 0.0, up]


def _cells(r: np.ndarray, g: np.ndarray, G: int) -> tuple[np.ndarray, ...]:
    """People with nearly the same residual: the mean of each cell, its people, its stratum."""
    if not r.size:
        return np.zeros(0), np.zeros(0), np.zeros(0, np.int64)
    low, high, cells = r.min(), r.max(), max(CELLS // G, CELLS // 8)
    cell = g * cells + np.minimum((r - low) * (cells / max(high - low, 1e-300)), cells - 1).astype(np.int64)
    held, cell, count = np.unique(cell, return_inverse=True, return_counts=True)
    return np.bincount(cell, r) / count, count.astype(float), held // cells


def _sums(s: np.ndarray, cells: tuple[np.ndarray, ...], G: int) -> np.ndarray:
    """The sums of exp(s r), r exp(s r) and r^2 exp(s r) over the people of each stratum, points x strata x 3."""
    mean, count, of = cells
    e = np.exp(np.outer(s, mean)) * count
    return np.stack([e[:, of == g] @ np.power.outer(mean[of == g], np.arange(3)) for g in range(G)], axis=1)


def _with_relatives(relatives, seen, r, g, people, s, threads: int) -> np.ndarray:
    """K, K' and K'' at the points s, points x strata x 3, for the residuals r of the people `seen` in the strata g."""
    G, every, of = people.size, np.zeros(relatives.n), np.full(relatives.n, NONE, np.uint8)
    every[seen], of[seen] = r, g
    held, single = relatives.people, np.ones(relatives.n, bool)
    single[held] = False
    single = single[seen]
    out = np.empty((s.size, G, 3))
    gwascore.family_cumulants(*relatives.sharing, every[held], of[held], s, _sums(s, _cells(r[single], g[single], G), G),
                              np.bincount(g[single], minlength=G).astype(float), people.astype(float), out, threads)
    # K' is 0 at 0 for the clusters of a pedigree, and nearly so for the relatives of a table with errors
    drift = out[s.size // 2, :, 1].copy()
    out[..., 0] -= np.outer(s, drift)
    out[..., 1] -= drift
    kin = np.zeros(relatives.n)
    kin[held] = relatives.matrix @ every[held] + relatives.inbreeding * every[held]
    more = np.maximum(np.bincount(g, r * (r + kin[seen]), G) / people - out[s.size // 2, :, 2], 0.0)
    out[..., 0] += np.outer(0.5 * np.square(s), more)
    out[..., 1] += np.outer(s, more)
    out[..., 2] += more
    return out


def normal_scores(tables, trait: np.ndarray, z: np.ndarray, count: np.ndarray, threads: int = 1) -> np.ndarray:
    """The normal score with the P value of a score of size z for the sum over `count` minor alleles, item by item. `tables` is what
    `cumulants` gives for one stratum per trait."""
    out = np.empty(len(z))
    gwascore.normal_scores(*tables, np.arange(len(tables[0]) + 1, dtype=np.int32), np.ascontiguousarray(trait, np.int32),
                           np.ascontiguousarray(z, np.float64), np.ascontiguousarray(count, np.float64), out, threads)
    return out
