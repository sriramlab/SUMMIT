"""Local genetic variances and covariances from the strong effects of a region and its many small ones.

In the eigenbasis of the LD of a region (summit.local.signals), the statistics of traits i and j have the direction-wise model
    u_i = s_i + b_i + e_i,    Cov(e_i, e_j) = C_ij + outside * S_ij,    Cov(b_i, b_j) = values * S_ij(region),
with s the strong effects, b the small effects of the region's variants, S their covariance per variant, C the noise that the
traits share through the people in both, and `outside` what small effects beyond the borders of the region add.

C and S are learned from the whole genome (Moments): the mean product of two traits' statistics, less the strong effects, is a
line in the eigenvalue with intercept C and slope S. The small effects of a region have their own covariance around S, as far as
the data tell it from S (regional). The covariance of a region is

    m_i'u_j + m_j'u_i - m_i'm_j - (noise that the fits m_i and m_j hold) + S_ij(region) * (sum of the eigenvalues, less what
    the fits hold),

m the posterior mean of the strong effects. Its first part is the one-step estimator around the fits, whose errors enter only as
their product, so it does not inherit the shrinkage of the fits. Its variance is that of an estimator that knows where the
signals are, 2 values of chi-square with one degree of freedom for each, while the plain sum of u_i u_j over the directions pays
for the noise in all of them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .signals import Signals

BOUNDS = np.exp(np.linspace(np.log(0.1), np.log(1000.0), 46))    # of the eigenvalue classes
LARGEST, GROUPS = 16, 24                             # directions that enter `score` one by one, and groups of the others
TRIM = 30.0                                          # squared statistics of a direction left out before any fit


@dataclass
class Spent:
    """What the fits of the strong effects of a region took from its noise."""
    spread: np.ndarray                               # directions x traits: posterior variance of the fitted statistics
    df: np.ndarray                                   # directions x traits: their derivative in the statistics themselves
    both: np.ndarray                                 # traits x traits: trace of the product of two traits' derivatives

    @classmethod
    def of(cls, signals: Signals, basis: np.ndarray, D: np.ndarray) -> "Spent":
        df = signals.spread / D
        scale = df.sum(0) / np.maximum(signals.spread.sum(0), 1e-300)
        return cls(signals.spread, df, np.maximum(signals.together(basis), 0.0) * np.outer(scale, scale))

    @property
    def part(self) -> np.ndarray:
        """traits x traits: the shared noise that x_i x_j lacks, x the statistics less the fits, per unit of df_i + df_j."""
        held = self.df.sum(axis=0)
        return 1.0 - np.minimum(self.both / np.maximum(held[:, None] + held[None], 1e-300), 1.0)


class Moments:
    """Sums of products of the traits' statistics by eigenvalue class; adds over regions."""

    def __init__(self, traits: int) -> None:
        n = BOUNDS.size + 1
        self.product, self.count, self.weighted = (np.zeros((n, traits, traits)) for _ in range(3))

    def add(self, x: np.ndarray, spent: Spent | None, values: np.ndarray, outside: np.ndarray, C=None, S=None, extra=0.0) -> None:
        """x: directions x traits, the statistics less the strong effects, or before any fit (spent is None, and the largest are
        left out); C, S: the noise and the small effects that the fits were made with; extra: noise that this region has beyond the
        genome's."""
        level = values + outside
        order = np.argsort(level, kind="stable")
        place = np.digitize(level[order], BOUNDS)
        x, level = x[order], level[order]
        edges = np.flatnonzero(np.r_[True, place[1:] != place[:-1], True])
        keep = (x * x < TRIM).astype(float) if spent is None else np.ones_like(x)
        off = 1.0 - np.eye(x.shape[1])
        sum_ = lambda a: a[:, None] + a[None]
        for a, b in zip(edges[:-1], edges[1:]):
            k, y, n = place[a], x[a:b] * keep[a:b], keep[a:b]
            self.product[k] += y.T @ y - extra * (b - a)
            if spent is not None:
                at = order[a:b]
                self.product[k][np.diag_indices(x.shape[1])] += spent.spread[at].sum(axis=0)
                lost = C * sum_(spent.df[at].sum(axis=0)) + S * sum_((spent.df[at] * outside[at, None]).sum(axis=0))
                self.product[k] += off * spent.part * lost
            self.count[k] += n.T @ n
            self.weighted[k] += (n * level[a:b, None]).T @ n

    def merge(self, other: "Moments") -> None:
        self.product += other.product
        self.count += other.count
        self.weighted += other.weighted

    def line(self, rounds: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(C, S, variance of S): intercept and slope of the mean products in the eigenvalue, weighted by their variance."""
        used = self.count.min(axis=(1, 2)) > 0
        n, Y = self.count[used], self.product[used] / self.count[used]
        x = self.weighted[used] / n
        traits = Y.shape[1]
        C, S = np.eye(traits), np.zeros((traits, traits))
        for _ in range(rounds):
            c, s = np.diag(C), np.maximum(np.diag(S), 0.0)
            own = c + np.einsum("kii->ki", x) * s
            w = n / (own[:, :, None] * own[:, None, :] + (C + x * S) ** 2)
            a, b, d = w.sum(0), (w * x).sum(0), (w * x * x).sum(0)
            y0, y1 = (w * Y).sum(0), (w * x * Y).sum(0)
            D = a * d - b * b
            C, S = (d * y0 - b * y1) / D, (a * y1 - b * y0) / D
        sd = np.sqrt(np.maximum(np.diag(S), 1e-9))
        S = np.clip(S / np.outer(sd, sd), -1.0, 1.0) * np.outer(sd, sd)
        return C, S, a / D


def regional(x, spent: Spent, values, outside, C, S):
    """The covariance of the small effects of one region as its own data give it, and the variance of that estimate if S held here
    (for `pool`: a variance that grew with the estimate would pull large values down)."""
    c, s = np.diag(C), np.diag(S)
    P, part = len(C), spent.part * (1.0 - np.eye(len(C)))
    top, information = np.zeros((2, P, P))
    step = max(1, (1 << 22) // (P * P))              # directions at a time, for many traits
    for a in range(0, values.size, step):
        w, o, y = values[a: a + step], outside[a: a + step], x[a: a + step]
        own = c + (w + o)[:, None] * s
        noise = C + o[:, None, None] * S
        both = noise + w[:, None, None] * S
        weight = w[:, None, None] / (own[:, :, None] * own[:, None, :] + both ** 2)
        df = spent.df[a: a + step]
        Y = y[:, :, None] * y[:, None, :] - noise * (1.0 - part * (df[:, :, None] + df[:, None, :]))
        Y[:, np.arange(P), np.arange(P)] += spent.spread[a: a + step]
        top += (weight * Y).sum(axis=0)
        information += (weight * w[:, None, None]).sum(axis=0)
    return top / information, 1.0 / information


def pool(B: np.ndarray, V: np.ndarray, S: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(how much the small effects' covariance varies between regions; the weight of each region's own value; the covariance to
    use for each region). B, V: regions x traits x traits from `regional`."""
    far = (B - S) ** 2
    far = np.minimum(far, np.maximum(np.quantile(far, 0.99, axis=0), 25.0 * V))    # one region must not set the variation of all
    between = np.maximum((far - V).mean(axis=0), 0.0)
    weight = between / (between + V)
    out = S + weight * (B - S)
    traits = np.arange(len(S))
    out[:, traits, traits] = np.maximum(out[:, traits, traits], 0.05 * np.diag(S))
    return between, weight, out


def score(value, normal, share, values, outside, C, S, small) -> np.ndarray:
    """The standard normal score of `value` when the small effects of the two traits are unrelated in the region.

    The value is then a normal part (variance `normal`) and `share` times the estimate of `regional`, a weighted sum of products of
    two normal variables over the directions. Its tails are heavier than those of a normal law, which matters where the region has
    few directions that count, so the score is the saddlepoint approximation (r*) of the exact law. The directions with the largest
    eigenvalues enter one by one and the others in groups of similar ones."""
    order = np.argsort(-values, kind="stable")
    alone = min(LARGEST, values.size)
    groups = [order[k: k + 1] for k in range(alone)]
    groups += [g for g in np.array_split(order[alone:], GROUPS) if g.size]
    n = np.array([g.size for g in groups], dtype=float)[:, None]
    w, o = (np.array([a[g].mean() for g in groups])[:, None] for a in (values, outside))
    i, j = np.triu_indices(len(C), 1)
    c, s, r = np.diag(C), np.diag(S), np.diag(small)
    assumed, here = c + (w + o) * s, c + o * s + w * r
    noise = C[i, j] + o * S[i, j]
    weight = w / (assumed[:, i] * assumed[:, j] + (noise + w * S[i, j]) ** 2)
    a = share[i, j] * weight / (n * w * weight).sum(axis=0) * np.sqrt(here[:, i] * here[:, j])
    rho = np.clip(noise / np.sqrt(here[:, i] * here[:, j]), -0.999, 0.999)
    out = np.zeros_like(C)
    out[i, j] = out[j, i] = _saddlepoint(value[i, j], normal[i, j], a, rho, n)
    return out


def _saddlepoint(x, normal, a, rho, n) -> np.ndarray:
    """r* of a normal variable with variance `normal` plus the sum over the first axis of a (y1 y2 - rho), n times each, with y1, y2
    standard normal with correlation rho. Arrays over the last axis."""
    sd = np.sqrt(np.maximum(normal + (n * a * a * (1.0 + rho * rho)).sum(axis=0), 1e-300))
    x, a, normal = x / sd, a / sd, normal / sd ** 2
    p, q = a * (1.0 + rho), a * (1.0 - rho)
    mean = (n * a * rho).sum(axis=0)
    high, low = 1.0 / np.maximum(p.max(axis=0), 1e-9), -1.0 / np.maximum(q.max(axis=0), 1e-9)
    t = np.clip(x, 0.5 * low, 0.5 * high)
    for _ in range(60):
        up, down = p / (1.0 - t * p), q / (1.0 + t * q)
        slope = normal * t + 0.5 * (n * (up - down)).sum(axis=0) - mean - x
        curve = normal + 0.5 * (n * (up * up + down * down)).sum(axis=0)
        high, low = np.where(slope > 0, t, high), np.where(slope > 0, low, t)
        if (np.abs(slope) < 1e-8 * np.sqrt(curve)).all():
            break
        new = t - slope / curve
        t = np.where((new > low) & (new < high), new, 0.5 * (low + high))
    K = 0.5 * normal * t * t - 0.5 * (n * (np.log1p(-t * p) + np.log1p(t * q))).sum(axis=0) - t * mean
    r = np.sign(t) * np.sqrt(np.maximum(2.0 * (t * x - K), 0.0))
    skew = (n * (p ** 3 - q ** 3)).sum(axis=0)
    near = np.abs(r) < 1e-2
    r0 = np.where(near, 1.0, r)
    return np.where(near, r + skew / 6.0, r + np.log(np.where(near, 1.0, t * np.sqrt(curve) / r0)) / r0)


def noise_of(values, outside, C, S, small) -> np.ndarray:
    """directions x traits: the variance of the statistics around the strong effects."""
    return np.diag(C) + values[:, None] * np.diag(small) + outside[:, None] * np.diag(S)


@dataclass
class Estimates:
    """traits x traits arrays of one region, on the scale of the statistics. The diagonals are the local variances."""
    value: np.ndarray                                # covariance of all the region's effects
    variance: np.ndarray                             # its sampling variance
    score: np.ndarray                                # standard normal when the region has no covariance; no share of the genome's S
    strong: np.ndarray                               # the part of the strong effects
    everywhere: np.ndarray                           # from the products in all directions, without a model of the effects
    everywhere_variance: np.ndarray
    with_first: np.ndarray                           # [i, j]: covariance of the errors of value[i, i] and value[i, j]
    variances_together: np.ndarray                   # [i, j]: of value[i, i] and value[j, j]


def estimate(u, signals: Signals, spent: Spent, values, outside, C, S, small, own, between, weight, slope_variance=0.0) -> Estimates:
    """All pairs of traits of one region. small: S of this region (pool); own: what `regional` gives; slope_variance: sampling
    variance of S (Moments.line)."""
    m, spread, both = signals.total, spent.spread, spent.both
    own, own_variance = own
    c, s, r = np.diag(C), np.diag(S), np.diag(small)
    traits = np.arange(len(C))
    total = values.sum()
    held, beyond, seen = spent.df.sum(0), (spent.df * outside[:, None]).sum(0), (spent.df * values[:, None]).sum(0)
    add = lambda a: a[:, None] + a[None]
    product = m.T @ u
    strong = product + product.T - m.T @ m - spent.part * (C * add(held) + S * add(beyond))
    left = total - np.minimum(add(seen), 0.9 * total)
    strong[traits, traits] = 2.0 * np.diag(product) - (m * m).sum(0) - spread.sum(0)
    left[traits, traits] = total
    value = strong + small * left
    M, Mo, Mb = m.T @ m, (m * outside[:, None]).T @ m, (m * values[:, None]).T @ m
    A, Ao, Ab = np.diag(M), np.diag(Mo), np.diag(Mb)
    cross = lambda a, one, product, share: a[:, None] * one[None] + a[None] * one[:, None] + 2.0 * share * product
    # m_i'e_j - (what it holds) has the variance m_i'm_i C_jj + C_ij^2 trace(J_i^2), J the derivative of the fit in the statistics
    # (Stein), its covariance with m_j'e_i is C_ij m_i'm_j + C_ii C_jj trace(J_i J_j), and the product of the errors of
    # the two fits adds the last trace once more. Without a clear signal in the region J is near 0 all over it, trace(J^2) says too
    # little about what a slightly larger statistic would have done, and trace(J), the degrees of freedom, takes its place
    noise = cross(A, c, M, C) + cross(Ao, s, Mo, S) + C ** 2 * add(np.diag(both) + held) + 3.0 * np.outer(c, c) * both
    A, Ao = A + spread.sum(0), Ao + (spread * outside[:, None]).sum(0)
    noise[traits, traits] = 4.0 * c * A + 4.0 * s * Ao
    background = Ab[:, None] * r[None] + Ab[None] * r[:, None]          # with unrelated small effects
    squares = float((values * values).sum())
    variance = noise + (np.outer(r, r) + small ** 2) * squares + left ** 2 * (1.0 - weight) * (between + slope_variance)
    use = (between + S ** 2) / (between + S ** 2 + own_variance)
    standard = score(strong + left * use * own, noise + background, left * use, values, outside, C, S, small)
    wide = values >= 0.5
    v = u[wide]
    n, o = int(wide.sum()), float(outside[wide].sum())
    everywhere = v.T @ v - C * n - S * o
    h = np.maximum(np.diag(everywhere), 0.0)
    flat = C + S * o / max(n, 1)
    f = np.diag(flat)
    everywhere_variance = n * (np.outer(f, f) + flat ** 2) + h[:, None] * f[None] + h[None] * f[:, None] + 2.0 * flat * everywhere
    with_first = 2.0 * (A[:, None] * C + M * c[:, None] + Ao[:, None] * S + Mo * s[:, None] + small * r[:, None] * squares)
    variances_together = 4.0 * (M * C + Mo * S) + 2.0 * small ** 2 * squares
    return Estimates(value, variance, standard, strong, everywhere,
                     np.maximum(everywhere_variance, n * (np.outer(f, f) + flat ** 2) * 0.5), with_first, variances_together)


GRID = np.linspace(-1.0, 1.0, 101)
WITHIN = 3.841                                       # 95% point of chi-square with one degree of freedom


def correlation(first, second, both, V) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(estimate, lower, upper) of both / sqrt(first * second) with a 95% interval, for arrays of pairs.

    V (pairs x 3 x 3) is the covariance of the errors of the three. A correlation is in the interval when some pair of variances
    makes the three estimates likely together. Where the data allow one of the variances to be 0 every correlation is, and
    nothing is reported (NaN)."""
    x = np.stack([first, second, both], axis=-1)
    d = np.sqrt(np.maximum(np.einsum("...ii->...i", V), 1e-12))
    W = np.clip(np.nan_to_num(V / (d[..., None] * d[..., None, :])), -1.0, 1.0)
    W[..., range(3), range(3)] = 1.0
    size, axes = np.linalg.eigh(W)                   # the errors can be nearly collinear
    W = (axes * np.maximum(size, 0.02)[..., None, :]) @ np.swapaxes(axes, -1, -2)
    L = np.linalg.inv(np.linalg.cholesky(W)) / d[..., None, :]

    def distance(a, b, rho):
        away = x - np.stack([a * a, b * b, rho * a * b], axis=-1)
        r = np.einsum("...ij,...j->...i", L, away)
        return r, (r * r).sum(axis=-1)

    def fitted(rho, a, b, only=None):
        """Smallest distance over the two standard deviations a and b (Levenberg-Marquardt)."""
        damp = np.full(a.shape, 1e-2)
        r, q = distance(a, b, rho)
        for _ in range(25):
            zero = np.zeros_like(a)
            J = -np.einsum("...ij,...jk->...ik", L, np.stack([np.stack([2 * a, zero, rho * b], -1),
                                                              np.stack([zero, 2 * b, rho * a], -1)], -1))
            if only is not None:
                J[..., 1 - only] = 0.0
            H, g = np.einsum("...ji,...jk->...ik", J, J), np.einsum("...ji,...j->...i", J, r)
            H = H + (damp[..., None] * np.maximum(np.einsum("...ii->...i", H), 1e-9))[..., None] * np.eye(2)
            if only is not None:
                H[..., 1 - only, 1 - only] = 1.0
            step = np.linalg.solve(H, g[..., None])[..., 0]
            a1, b1 = np.maximum(a - step[..., 0], 0.0), np.maximum(b - step[..., 1], 0.0)
            r1, q1 = distance(a1, b1, rho)
            better = q1 < q
            a, b, q = np.where(better, a1, a), np.where(better, b1, b), np.where(better, q1, q)
            r = np.where(better[..., None], r1, r)
            damp = np.where(better, damp * 0.2, damp * 8.0)
        return q

    a, b = np.sqrt(np.maximum(first, 0.05 * d[..., 0])), np.sqrt(np.maximum(second, 0.05 * d[..., 1]))
    none = np.zeros_like(a)
    known = np.minimum(fitted(none, a, none, 0), fitted(none, none, b, 1)) > WITHIN
    out = np.full((3, a.size), np.nan)
    at = np.flatnonzero(known)
    if at.size:
        x, L, a, b = x[at], L[at], a[at], b[at]
        q = np.stack([fitted(np.full(at.size, rho), a, b) for rho in GRID])
        out[0, at] = np.clip(x[:, 2] / np.sqrt(np.maximum(x[:, 0] * x[:, 1], 1e-300)), -1.0, 1.0)
        within = q <= np.maximum(WITHIN, q.min(axis=0) + 1e-9)
        out[1, at], out[2, at] = _edges(q, within)
    return out[0], out[1], out[2]


def _edges(q, within):
    """The first and last grid values within, moved to where the distance crosses the limit."""
    n, k = GRID.size, np.arange(q.shape[1])
    low, high = within.argmax(axis=0), n - 1 - within[::-1].argmax(axis=0)

    def cross(inside, outside):
        ok = (outside >= 0) & (outside < n)
        o = np.clip(outside, 0, n - 1)
        share = np.clip((WITHIN - q[inside, k]) / np.maximum(q[o, k] - q[inside, k], 1e-12), 0.0, 1.0)
        return GRID[inside] + np.where(ok, share * (GRID[o] - GRID[inside]), 0.0)

    return cross(low, low - 1), cross(high, high + 1)
