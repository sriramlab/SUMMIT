"""The association statistics of factors, from those of their traits.

For a variant let b be its effects on the traits, on the scale of standardized traits, with noise covariance N = D C D (D the standard
errors, C the overlapping covariance of the GWAS). Under the factor model b = L f + d, where f are the effects on the factors and d
those on single traits, with covariance k S over the variants. The estimate of f is W'b with

    W = O^-1 L (L' O^-1 L)^-1,     O = N + k S,

for the standard errors of a typical variant, and one W serves the whole genome. Since W'L = 1, the statistic of a factor does not
respond to effects through the other factors. Its variance is W'N W, with the standard errors of the variant itself, and what an
error of the loadings on the other factors lets through of the variant's effects on those.

Two more numbers say what an association means.

- Without one trait: the statistic is formed again without each trait in turn, and the largest P value is kept. A variant that acts on
  at most one trait, and on the traits together only through the other factors, leaves noise when that trait is left out. A small value
  therefore means that at least two traits are associated with the variant. It does not say that one causal variant is behind both.
- Heterogeneity: the distance of b from the nearest L f, in units of the noise and of the errors of the loadings.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

SMALL = 1e-3                                         # of the noise of a trait: a smaller part from the errors of the loadings is left out
LOST = 1e-6                                          # of the information on a factor that has to remain beside the others, and without a trait


@dataclass
class Weights:
    """W for all traits, and without each group of traits (NaN where the others do not determine the factor)."""
    all: np.ndarray                                  # traits x factors
    without: np.ndarray                              # groups x traits x factors, 0 for the traits left out


def weights(L: np.ndarray, S: np.ndarray, noise: np.ndarray, k: float, groups: list) -> Weights:
    """L: loadings on the scale of the traits' effects. noise: N for a typical variant. k: genetic variance per variant over that of G.
    groups: the positions of the traits that are left out together."""
    O = noise + k * S
    full, information = _joint(L, O)
    without = np.zeros((len(groups), *L.shape))
    for g, left in enumerate(groups):
        keep = np.setdiff1d(np.arange(len(L)), left)
        if not keep.size:                            # nothing else was measured, and one trait never shows a factor
            without[g] = np.nan
            continue
        found, remains = _joint(L[keep], O[np.ix_(keep, keep)])
        without[g, keep] = np.where(remains > LOST * information, found, np.nan)
    return Weights(full, without)


def _joint(L: np.ndarray, O: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(W, information on each factor beyond the others). A factor that the traits do not determine, or do not tell apart from the
    others, has no weights (NaN)."""
    solved = np.linalg.solve(O, L)
    inner = L.T @ solved
    size = np.sqrt(np.maximum(np.diag(inner), 0.0))
    if not np.all(size > 0):
        some = size > 0
        W, information = np.full(L.shape, np.nan), np.zeros(L.shape[1])
        if some.any():
            W[:, some], information[some] = _joint(L[:, some], O)
        return W, information
    values, vectors = np.linalg.eigh(inner / np.outer(size, size))
    values = np.maximum(values, 1e-14)
    inverse = (vectors / values) @ vectors.T / np.outer(size, size)
    information = 1.0 / np.diag(inverse)
    return np.where(information > LOST * size ** 2, solved @ inverse, np.nan), information


@dataclass
class Found:
    effect: np.ndarray                               # variants x factors
    se: np.ndarray
    without: np.ndarray                              # smallest statistic without a group of traits, variants x factors
    left_out: np.ndarray                             # the group that gives it
    heterogeneity: np.ndarray                        # P value, variants


def combine(b: np.ndarray, se: np.ndarray, C: np.ndarray, w: Weights, L: np.ndarray, L_variance: np.ndarray | None) -> Found:
    """Statistics of the factors for variants with effects b and standard errors se (variants x traits). L_variance: covariance of the
    loadings (traits x factors, traits x factors)."""
    effect, error = b @ w.all, noise_variance(se, C, w.all)
    # The effects through the other factors, with squares less their own noise.
    several = L_variance is not None and L.shape[1] > 1
    f = np.nan_to_num(_beyond_noise(effect, error)) if several else None
    error = np.sqrt(error + _through_others(f, w.all, L_variance))
    z = effect / error
    without, left_out = np.full(z.shape, np.inf), np.zeros(z.shape, dtype=np.int16)
    for g, W in enumerate(w.without):
        used = np.nan_to_num(W)
        value, spread = b @ used, noise_variance(se, C, used)
        # A trait that is left out must not enter the effects on the other factors either, unless they cannot be formed without it.
        mine = np.where(np.isnan(W).any(axis=0), f, _beyond_noise(value, spread)) if several else None
        spread = np.sqrt(spread + _through_others(mine, used, L_variance))
        with np.errstate(invalid="ignore", divide="ignore"):
            other = np.where(np.isnan(W).any(axis=0), 0.0, value / spread)
        nearer = np.abs(other) < np.abs(without)
        without, left_out = np.where(nearer, other, without), np.where(nearer, g, left_out)
    known = np.isfinite(z)                           # a factor that the traits of a variant do not determine has no statistic at all
    return Found(effect, error, np.where(known, without, np.nan), np.where(known, left_out, -1).astype(np.int16), heterogeneity(b, se, C, L, L_variance))


def noise_variance(se: np.ndarray, C: np.ndarray, W: np.ndarray) -> np.ndarray:
    """The variance of W'b, variants x factors, for errors with the standard deviations se (variants x traits) and the correlations C."""
    out = np.empty((len(se), W.shape[1]))
    for f in range(W.shape[1]):
        u = se * W[:, f]
        out[:, f] = np.einsum("va,va->v", u @ C, u)
    return out


def _beyond_noise(effect: np.ndarray, variance: np.ndarray) -> np.ndarray:
    """The effects, reduced so that their squares lack their own error variances (0 where nothing is left)."""
    return effect * np.sqrt(np.maximum(1.0 - variance / np.maximum(np.square(effect), 1e-300), 0.0))


def _through_others(f: np.ndarray | None, W: np.ndarray, L_variance: np.ndarray | None) -> np.ndarray | float:
    """The variance of W'(error of L)f that comes from the other factors, variants x factors. The error of a factor's own loadings
    scales its statistic and does not change the test."""
    if f is None:
        return 0.0
    K, F = W.shape
    V = L_variance.reshape(K, F, K, F)
    out = np.empty(f.shape)
    for own in range(F):
        others = np.delete(np.arange(F), own)
        inner = np.einsum("a,b,agbh->gh", W[:, own], W[:, own], V)[np.ix_(others, others)]
        out[:, own] = np.einsum("vg,vg->v", f[:, others] @ inner, f[:, others])
    return out


def heterogeneity(b: np.ndarray, se: np.ndarray, C: np.ndarray, L: np.ndarray, L_variance: np.ndarray | None) -> np.ndarray:
    """P value of Q, the generalized least-squares distance of the effects from L f, with one degree of freedom for each trait less one
    for each factor. The errors of the loadings add f'Var(L)f to the noise, with the squares of f less their own variance. Most variants
    have effects too small for this term to matter, and it is computed where it reaches SMALL of the noise of some trait."""
    K = len(L)
    on = np.any(L != 0, axis=0)                      # factors of which none of these traits is a part are not in b
    if L_variance is not None:
        flat = np.tile(on, K)
        L_variance = L_variance[np.ix_(flat, flat)]
    L = L[:, on]
    F = L.shape[1]
    if not F or K <= F or np.linalg.matrix_rank(L, tol=1e-6 * np.abs(L).max()) < F:
        return np.full(len(b), np.nan)
    z, X = b / se, L[None] / se[:, :, None]
    solve = np.linalg.inv(C)
    XC = np.einsum("vaf,ab->vbf", X, solve, optimize=True)
    inner, cross = np.einsum("vbf,vbg->vfg", XC, X, optimize=True), np.einsum("vbf,vb->vf", XC, z)
    f = np.linalg.solve(inner, cross[:, :, None])[:, :, 0]
    Q = np.einsum("va,va->v", z @ solve, z) - np.einsum("vf,vf->v", cross, f)
    if L_variance is not None:
        V = L_variance.reshape(K, F, K, F)
        size = np.maximum(np.square(f) - np.einsum("vff->vf", np.linalg.inv(inner)), 0.0)
        f = f * np.sqrt(size / np.maximum(np.square(f), 1e-300))
        added = np.einsum("vf,vg,afag->va", f, f, V, optimize=True) / np.square(se)
        some = np.flatnonzero(added.max(axis=1) > SMALL)
        f, z, X, se = f[some], z[some], X[some], se[some]
        noise = C + np.einsum("vf,vg,afbg->vab", f, f, V, optimize=True) / (se[:, :, None] * se[:, None])
        solved = np.linalg.solve(noise, np.concatenate([X, z[:, :, None]], axis=2))
        inner, cross = np.einsum("vaf,vag->vfg", X, solved[:, :, :F]), np.einsum("vaf,va->vf", X, solved[:, :, F])
        Q[some] = np.einsum("va,va->v", z, solved[:, :, F]) - np.einsum("vf,vf->v", cross, np.linalg.solve(inner, cross[:, :, None])[:, :, 0])
    return chi2.sf(Q, K - F)
