"""The strong effects of a region, for many traits at once.

In the eigenbasis of the region's LD the statistics z of a trait become u = values^-1/2 vectors' z, and an effect b at variant j
gives them the mean b S_j, with S = vectors values^1/2 (variants x directions). Noise and small effects make the directions
independent with variances D. The strong effects are a sum of single effects (SuSiE), each at one variant or nowhere. How often
a region has a first effect, a second one and so on, and the distribution of their sizes, a mixture of normal distributions on
SIZES, are learned for each trait from the whole genome (Prior.learn), so that an effect that noise can explain is taken as noise
as often as it should be. No number is fitted to one region alone.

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
LITTLE = 0.01                                        # degrees of freedom of a fit below which `together` counts nothing for the trait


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
    unsure: np.ndarray | None = None                 # traits: posterior variance of what the effects explain, for the effects that
                                                     # may not exist (see _unsure)

    def on_host(self) -> "Signals":
        if isinstance(self.mean, np.ndarray):
            return self
        return Signals(*(getattr(self, name).get() for name in ("probability", "mean", "second", "fitted", "evidence", "spread")),
                       self.sweeps, None if self.unsure is None else self.unsure.get())

    def together(self, S: np.ndarray, D: np.ndarray, level: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """What the fits of two traits spend on the same directions, traits x traits: tr(J_i J_j), tr(J_i J_j') and tr(J_i diag(level) J_j').
        J_i = S' P_i S diag(1 / D_i) is the derivative of the fitted statistics of trait i in the statistics, P_i the posterior covariance of its
        effects and D_i the variances around them (directions x traits). It is not symmetric where D_i differs between directions, so the three
        have different uses (summit.local.estimates)."""
        K, T = S.shape[1], self.fitted.shape[2]
        out, D = np.zeros((3, T, T)), np.broadcast_to(D, (K, T))
        some = np.flatnonzero((self.spread / D).sum(axis=0) > LITTLE)
        if not some.size:
            return tuple(out)
        second, parts = self.second[..., some].sum(axis=0, dtype=np.float32), []
        for t, one in enumerate(some):                   # S' P_i S = right' left, from the variants and the effects of the trait
            rows, m = np.flatnonzero(second[:, t] > 1e-5), self.fitted[..., one].astype(np.float32)
            m, X = m[(m * m).sum(axis=1) > 1e-7], S[rows].astype(np.float32)
            parts.append((np.concatenate([X * second[rows, t, None], -m]), np.concatenate([X, m])))
        inverse, level = (1.0 / D[:, some]).T.astype(np.float32), level.astype(np.float32)
        step = max(1, (1 << 26) // (some.size * K))      # directions at a time
        held = np.zeros((3, some.size, some.size))
        for a in range(0, K, step):
            M = np.stack([left[:, a: a + step].T @ right for left, right in parts])                  # traits x directions here x directions
            J = M * inverse[:, None]
            flat, turned = J.reshape(some.size, -1), (M * inverse[:, a: a + step, None]).reshape(some.size, -1)
            held += flat @ turned.T, flat @ flat.T, (J * level).reshape(some.size, -1) @ flat.T
        out[np.ix_(range(3), some, some)] = held
        return tuple(out)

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


@dataclass
class Prior:
    """What a region's strong effects are like before its data are seen."""
    exists: np.ndarray                               # EFFECTS x traits: probability of a first effect, a second one, ...
    sizes: np.ndarray                                # SIZES x traits: distribution of the size of an effect

    @classmethod
    def start(cls, traits: int) -> "Prior":
        return cls(np.repeat(0.5 ** np.arange(1.0, EFFECTS + 1)[:, None], traits, axis=1), np.full((SIZES.size, traits), 1.0 / SIZES.size))

    def of(self, traits) -> "Prior":
        return Prior(self.exists[:, traits], self.sizes[:, traits])

    @classmethod
    def join(cls, parts) -> "Prior":
        """The prior of all traits from those of some traits each."""
        return cls(*(np.concatenate([getattr(p, name) for p in parts], axis=1) for name in ("exists", "sizes")))

    def learn(self, evidence: list[np.ndarray], rounds: int = 100) -> "Prior":
        """The prior that maximizes the likelihood of the effects of all regions (EM; it goes on from this prior, and 100 rounds bring
        it much closer to the maximum than its standard error). evidence: per region, effects x SIZES x traits. Effects beyond the first
        EFFECTS exist as often as the last of these."""
        found = [self._learn(evidence, t, rounds) for t in range(self.sizes.shape[1])]
        return Prior(*(np.stack(part, axis=1) for part in zip(*found)))

    def _learn(self, evidence, t, rounds):
        place = np.concatenate([np.minimum(np.arange(len(e)), EFFECTS - 1) for e in evidence])
        first = np.concatenate([np.arange(len(e)) < EFFECTS for e in evidence])
        table = np.concatenate([e[..., t] for e in evidence]).astype(np.float64)
        top = np.maximum(table.max(axis=1), 0.0)
        none, factor = np.exp(-top), np.exp(table - top[:, None])
        regions, place1 = np.bincount(place[first], minlength=EFFECTS), place[first]
        q, w = self.exists[:, t].copy(), self.sizes[:, t].copy()
        for _ in range(rounds):
            yes, some = q[place], factor @ w         # `some`: likelihood of an effect of whatever size
            share = yes / (yes * some + none * (1.0 - yes))
            real = share * some                      # probability that the effect exists
            q1 = np.clip(np.bincount(place1, real[first], EFFECTS) / regions, 1e-6, 1.0 - 1e-6)
            w1 = np.maximum(w * (share @ factor) / max(real.sum(), 1e-300), 1e-6)
            q1, w1 = _decreasing(q1), w1 / w1.sum()
            settled = max(np.abs(q1 - q).max(), (np.abs(w1 - w) * q1.sum()).max()) < 1e-6
            q, w = q1, w1
            if settled:
                break
        return q, w


def _decreasing(q: np.ndarray) -> np.ndarray:
    """The values that do not increase and are closest to q; for shares of the same number of regions also the most likely ones."""
    if (np.diff(q) <= 0.0).all():
        return q
    at, sums = np.arange(q.size), np.concatenate([[0.0], np.cumsum(q)])
    length = at[None] - at[:, None] + 1              # of the stretch from the row to the column
    mean = np.where(length > 0, sums[1:][None] - sums[:-1][:, None], -np.inf) / np.maximum(length, 1)
    highest = np.maximum.accumulate(mean[:, ::-1], axis=1)[:, ::-1]
    return np.minimum.accumulate(highest, axis=0)[at, at]


def fit(S, u, D, prior: Prior, *, start: Signals | None = None, unsure: bool = False, xp=np) -> Signals:
    """The effects of the traits (columns of u) of one region. S: variants x directions; u, D: directions x traits.
    `start` goes on from an earlier fit; `unsure` also fills in Signals.unsure."""
    parts = [_fit(S, u[:, a: a + TRAITS_AT_ONCE], D[:, a: a + TRAITS_AT_ONCE], prior.of(slice(a, a + TRAITS_AT_ONCE)),
                  None if start is None else _of(start, slice(a, a + TRAITS_AT_ONCE)), unsure, xp)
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
                     for name in ("probability", "mean", "second", "fitted", "evidence", "spread")), max(p.sweeps for p in parts),
                   None if parts[0].unsure is None else xp.concatenate([p.unsure for p in parts]))


def _fit(S, u, D, prior, start, unsure, xp) -> Signals:
    M, K, T = S.shape[0], S.shape[1], u.shape[1]
    real = S.dtype
    d = xp.asarray(1.0 / D, dtype=real)
    diagonal = (S * S) @ d
    size = xp.asarray(SIZES, dtype=real)[:, None, None]
    shrink = size / (1.0 + size * diagonal)          # SIZES x variants x traits: posterior variance of an effect
    base = xp.asarray(np.log(prior.sizes)[:, None, :] - np.log(M), dtype=real) - 0.5 * xp.log1p(size * diagonal)
    odds = [xp.asarray(np.log(q), dtype=real) for q in (prior.exists, 1.0 - prior.exists, prior.sizes)]
    if start is None:
        empty = lambda *shape: xp.zeros(shape, dtype=real)
        s = Signals(empty(EFFECTS, M, T), empty(EFFECTS, M, T), empty(EFFECTS, M, T), empty(EFFECTS, K, T),
                    empty(EFFECTS, SIZES.size, T), empty(K, T))
    else:
        s = Signals(*(xp.array(getattr(start, name), dtype=real) for name in ("probability", "mean", "second", "fitted", "evidence")),
                    xp.zeros((K, T), dtype=real))
    while True:
        s.sweeps += _sweeps(S, u, d, s, shrink, base, odds, xp)
        effects = s.mean.shape[0]
        if effects >= min(MOST_EFFECTS, M) or float(s.real.min(axis=0).max()) < 0.5:
            break
        s = _more(s, min(2 * effects, MOST_EFFECTS), xp)
    s.spread = xp.maximum((S * S).T @ s.second.sum(axis=0) - (s.fitted ** 2).sum(axis=0), 0.0)
    if unsure:
        s.unsure = _unsure(S, u, d, s, shrink, base, odds, xp)
    return s


def _unsure(S, u, d, s: Signals, shrink, base, odds, xp):
    """How much what the effects explain, |S'b|^2, varies in their posterior, beyond the 4 |fitted|^2 D of effects that are known to
    exist. It matters for an effect that the data neither show nor exclude."""
    length = (S * S).sum(axis=1)[:, None]
    rest = xp.asarray(u, dtype=xp.float64) - s.fitted.sum(axis=0, dtype=xp.float64)
    out = xp.zeros(u.shape[1], dtype=xp.float64)
    for l in range(s.mean.shape[0]):
        score = S @ (d * (rest + s.fitted[l])).astype(S.dtype)
        square = score * score
        yes, no = (part[min(l, EFFECTS - 1)] for part in odds[:2])
        value = 0.5 * square * shrink + base + yes
        top = xp.maximum(value.max(axis=(0, 1)), no)
        p = xp.exp(value - top)
        p /= p.sum(axis=(0, 1)) + xp.exp(no - top)
        b2 = shrink * shrink * square                # squared mean of the effect, given its size class and place
        fourth = (p * (b2 * b2 + 6.0 * b2 * shrink + 3.0 * shrink * shrink)).sum(axis=0)
        fourth = (length * length * fourth).sum(axis=0, dtype=xp.float64)
        second = (length * s.second[l]).sum(axis=0, dtype=xp.float64)
        known = 4.0 * (s.fitted[l] ** 2 / d).sum(axis=0, dtype=xp.float64)
        out += xp.maximum(fourth - second * second - known, 0.0)
    return out


def _sweeps(S, u, d, s: Signals, shrink, base, odds, xp) -> int:
    """Update every effect given the others until the fitted means settle."""
    total = s.fitted.sum(axis=0, dtype=xp.float64)
    u = xp.asarray(u, dtype=xp.float64)
    open_ = np.arange(u.shape[1])                    # traits whose fit still moves
    for sweep in range(1, SWEEPS + 1):
        whole = open_.size == u.shape[1]
        at = slice(None) if whole else xp.asarray(open_)
        v, b, w, here = shrink[..., at], base[..., at], d[:, at], total[:, at].copy()
        exists, absent, sizes = (part[:, at] for part in odds)
        before = here.copy()
        for l in range(s.mean.shape[0]):
            old = s.fitted[l][:, at].copy()
            score = S @ (w * (u[:, at] - here + old)).astype(S.dtype)
            square = score * score
            yes, none = exists[min(l, EFFECTS - 1)], absent[min(l, EFFECTS - 1)]
            value = 0.5 * square * v + b
            value += yes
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
            s.evidence[l][:, at] = xp.log(xp.maximum(by_size, 1e-30)) + top - sizes - yes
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
