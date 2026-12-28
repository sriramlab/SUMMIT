"""The strong effects of a region, for many traits at once.

In the eigenbasis of the region's LD the statistics z of a trait become u = values^-1/2 vectors' z, and an effect b at variant j
gives them the mean b S_j, with S = vectors values^1/2 (variants x directions). Noise and small effects make the directions
independent with variances D. The strong effects are a sum of single effects (SuSiE), each at one variant or nowhere. Their
sizes come from a mixture of normal distributions on SIZES whose weights, one set per trait, are learned from the whole genome
(learn_sizes), so that an effect that noise can explain is taken as noise as often as it should be. No number is fitted to
one region alone.

Every product is one matrix product for all traits, which is what makes the fit fast on CPUs and GPUs alike. The noise of
each trait is taken by itself here; the covariance between traits enters in summit.local.estimates.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIZES = 20.0 * 2.5 ** np.arange(9)                   # variances of an effect; the noise of a statistic is about 1. Smaller ones
                                                     # cannot be told from the many small effects, which have their own variance
EFFECTS = 8                                          # of a trait at first; doubled while the last one is likely to be real
MOST_EFFECTS = 64
SETTLED = 1e-3                                       # change of the fitted mean in a sweep, squared standard errors
SWEEPS = 100
TRAITS_AT_ONCE = 64
SPARSE = 1e-7                                        # probabilities below this are not kept between rounds


@dataclass
class Signals:
    """The posterior of the effects (first axis) of the traits (last axis) of a region."""
    probability: np.ndarray                          # effects x variants x traits: that the effect is at the variant
    mean: np.ndarray                                 # the same shape: E(size, at the variant)
    second: np.ndarray                               # the same shape: E(size^2, at the variant)
    fitted: np.ndarray                               # effects x directions x traits: S' mean
    evidence: np.ndarray                             # effects x SIZES x traits: log Bayes factor of each size against none
    spread: np.ndarray                               # directions x traits: posterior variance of the fitted total
    sweeps: int = 0

    def on_host(self) -> "Signals":
        if isinstance(self.mean, np.ndarray):
            return self
        return Signals(*(getattr(self, name).get() for name in ("probability", "mean", "second", "fitted", "evidence", "spread")),
                       self.sweeps)

    def together(self, S: np.ndarray) -> np.ndarray:
        """traits x traits: tr(P_i R P_j R), P the posterior covariance of a trait's effects and R = SS' the LD: the degrees of
        freedom that the fits of two traits spend on the same directions."""
        L, K, T = self.fitted.shape
        second = self.second.sum(axis=0, dtype=np.float64)
        rows = np.flatnonzero(second.max(axis=1) > 1e-4)
        fitted = self.fitted.transpose(2, 0, 1).reshape(T * L, K)
        used = np.flatnonzero((fitted ** 2).sum(axis=1) > 1e-6)
        fitted, trait = fitted[used].astype(np.float64), used // L
        X, second = S[rows].astype(np.float64), second[rows]
        by_trait = np.zeros((used.size, T))
        by_trait[np.arange(used.size), trait] = 1.0
        cross = second.T @ (np.square(X @ fitted.T) @ by_trait)
        return (second.T @ (np.square(X @ X.T) @ second) - cross - cross.T
                + by_trait.T @ (np.square(fitted @ fitted.T) @ by_trait))

    @property
    def total(self):
        """directions x traits: the posterior mean of the strong effects."""
        return self.fitted.sum(axis=0)

    @property
    def effects(self):
        """variants x traits: posterior mean of the strong effects."""
        return self.mean.sum(axis=0)

    @property
    def real(self):
        """effects x traits: probability that the effect exists."""
        return self.probability.sum(axis=1)


def start_sizes(traits: int) -> np.ndarray:
    """Weights of no effect and of each size (1 + SIZES x traits) before anything is learned."""
    out = np.full((1 + SIZES.size, traits), 0.1 / SIZES.size)
    out[0] = 0.9
    return out


def learn_sizes(evidence: np.ndarray, weights: np.ndarray, rounds: int = 300) -> np.ndarray:
    """The weights that maximize the likelihood of all effects of one trait. evidence: effects x SIZES (log Bayes factors)."""
    top = np.maximum(evidence.max(axis=1, keepdims=True), 0.0)
    factor = np.concatenate([np.exp(-top), np.exp(evidence - top)], axis=1)
    w = weights.copy()
    for _ in range(rounds):
        part = factor * w
        new = (part / part.sum(axis=1, keepdims=True)).mean(axis=0)
        settled = np.abs(new - w).max() < 1e-6
        w = new
        if settled:
            break
    w = np.maximum(w, 1e-6)
    return w / w.sum()


def fit(S, u, D, weights, *, start: Signals | None = None, xp=np) -> Signals:
    """The effects of the traits (columns of u) of one region. S: variants x directions; u, D: directions x traits;
    weights: 1 + SIZES x traits. `start` goes on from an earlier fit."""
    parts = [_fit(S, u[:, a: a + TRAITS_AT_ONCE], D[:, a: a + TRAITS_AT_ONCE], weights[:, a: a + TRAITS_AT_ONCE],
                  None if start is None else _of(start, slice(a, a + TRAITS_AT_ONCE)), xp)
             for a in range(0, u.shape[1], TRAITS_AT_ONCE)]
    return parts[0] if len(parts) == 1 else _join(parts, xp)


def _of(s: Signals, traits) -> Signals:
    return Signals(*(getattr(s, name)[..., traits] for name in ("probability", "mean", "second", "fitted", "evidence", "spread")),
                   s.sweeps)


def _more(s: Signals, effects: int, xp) -> Signals:
    """The same with room for `effects` effects."""
    extra = effects - s.mean.shape[0]
    if extra <= 0:
        return s
    grow = lambda a: xp.concatenate([a, xp.zeros((extra, *a.shape[1:]), dtype=a.dtype)])
    return Signals(grow(s.probability), grow(s.mean), grow(s.second), grow(s.fitted), grow(s.evidence), s.spread, s.sweeps)


def _join(parts: list[Signals], xp) -> Signals:
    effects = max(p.mean.shape[0] for p in parts)
    parts = [_more(p, effects, xp) for p in parts]
    return Signals(*(xp.concatenate([getattr(p, name) for p in parts], axis=-1)
                     for name in ("probability", "mean", "second", "fitted", "evidence", "spread")), max(p.sweeps for p in parts))


def _fit(S, u, D, weights, start, xp) -> Signals:
    M, K, T = S.shape[0], S.shape[1], u.shape[1]
    real = S.dtype
    d = xp.asarray(1.0 / D, dtype=real)
    diagonal = (S * S) @ d
    size = xp.asarray(SIZES, dtype=real)[:, None, None]
    shrink = size / (1.0 + size * diagonal)          # SIZES x variants x traits: posterior variance of an effect
    log_w = xp.log(xp.asarray(weights, dtype=xp.float64))
    base = (log_w[1:, None, :] - np.log(M)).astype(real) - 0.5 * xp.log1p(size * diagonal)
    if start is None:
        empty = lambda *shape: xp.zeros(shape, dtype=real)
        s = Signals(empty(EFFECTS, M, T), empty(EFFECTS, M, T), empty(EFFECTS, M, T), empty(EFFECTS, K, T),
                    empty(EFFECTS, SIZES.size, T), empty(K, T))
    else:
        s = Signals(*(xp.array(getattr(start, name), dtype=real) for name in ("probability", "mean", "second", "fitted", "evidence")),
                    xp.zeros((K, T), dtype=real))
    while True:
        s.sweeps += _sweeps(S, u, d, s, shrink, base, log_w, xp)
        effects = s.mean.shape[0]
        if effects >= min(MOST_EFFECTS, M) or float(s.real.min(axis=0).max()) < 0.5:
            break
        s = _more(s, min(2 * effects, MOST_EFFECTS), xp)
    s.spread = xp.maximum((S * S).T @ s.second.sum(axis=0) - (s.fitted ** 2).sum(axis=0), 0.0)
    return s


def _sweeps(S, u, d, s: Signals, shrink, base, log_w, xp) -> int:
    """Update every effect given the others until the fitted means settle."""
    total = s.fitted.sum(axis=0, dtype=xp.float64)
    u = xp.asarray(u, dtype=xp.float64)
    open_ = np.arange(u.shape[1])                    # traits whose fit still moves
    for sweep in range(1, SWEEPS + 1):
        whole = open_.size == u.shape[1]
        at = slice(None) if whole else xp.asarray(open_)
        v, b, none, w, here = shrink[..., at], base[..., at], log_w[0, at].astype(S.dtype), d[:, at], total[:, at].copy()
        before = here.copy()
        for l in range(s.mean.shape[0]):
            old = s.fitted[l][:, at].copy()
            score = S @ (w * (u[:, at] - here + old)).astype(S.dtype)
            square = score * score
            value = 0.5 * square * v + b
            top = xp.maximum(value.max(axis=(0, 1)), none)
            p = xp.exp(value - top)
            by_size = p.sum(axis=1)
            all_ = by_size.sum(axis=0) + xp.exp(none - top)
            p /= all_
            pv = p * v
            first = pv.sum(axis=0)
            mean = first * score
            s.probability[l][:, at] = p.sum(axis=0)
            s.mean[l][:, at] = mean
            s.second[l][:, at] = (pv * v).sum(axis=0) * square + first
            s.evidence[l][:, at] = xp.log(xp.maximum(by_size, 1e-30)) + top - log_w[1:, at]
            new = S.T @ mean
            s.fitted[l][:, at] = new
            here += new - old
        total[:, at] = here
        moved = (w * (here - before) ** 2).sum(axis=0)
        moved = moved if isinstance(moved, np.ndarray) else moved.get()
        open_ = open_[moved > SETTLED]
        if not open_.size:
            break
    return sweep
