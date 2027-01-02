"""Local genetic variances and covariances of the traits of one region.

In the eigenbasis of the LD of a region (summit.local.signals), the statistics of traits i and j have the direction-wise model
    u_i = s_i + b_i + e_i,    Cov(e_i, e_j) = C_ij + outside * S_ij,    Cov(b_i, b_j) = values * S_ij(region),
with s the strong effects, b the small effects of the region's variants, S their covariance per variant, C the noise that the
traits share through the people in both, and `outside` what small effects beyond the borders of the region add. C and S are learned
from the whole genome (Moments): the mean product of two traits' statistics, less the strong effects, is a line in the eigenvalue
with intercept C and slope S.

The covariance of a region is the sum of u_i u_j over the directions less what the noise adds to it on average (`unbiased`). It needs no
model of the effects in the region. Its test uses the distribution of a sum of products (`product_score`).

`estimate` also gives the covariance under the model. The small effects of a region have their own covariance around S, as far as
the data tell it from S (regional), and
    m_i'u_j + m_j'u_i - m_i'm_j - (noise that the fits m_i and m_j hold) + S_ij(region) * (number of variants, less what the
    fits hold),
m the posterior mean of the strong effects. Its first part is the one-step estimator around the fits, whose errors enter only as
their product. Its errors are smaller where few variants explain the heritability, but values of regions without clear signals are
drawn to those of the genome.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import chdtrc

from .signals import Signals

BOUNDS = np.exp(np.linspace(np.log(0.1), np.log(1000.0), 46))    # of the eigenvalue classes
SPREADS = 4.0 ** np.arange(-2, 5)                    # variances of the regions around the genome that `pool` mixes, in sampling variances
TRIM = 30.0                                          # squared statistics of a direction left out before any fit


@dataclass
class Spent:
    """What the fits of the strong effects of a region took from its noise and small effects.

    With J_i the derivative of the fit m_i in the statistics and g the covariance of what two traits share around the strong effects, which
    is C for the noise and S (values + outside) for the small effects, x_i'x_j lacks the sum of g (J_i + J_j - J_i'J_j) over the diagonal.
    The last term is the trace of J_i diag(g) J_j', another one for the noise than for the small effects."""
    spread: np.ndarray                               # directions x traits: posterior variance of the fitted statistics
    df: np.ndarray                                   # directions x traits: their derivative in the statistics themselves
    both: np.ndarray                                 # traits x traits: tr(J_i J_j), for the variance of the errors (Stein)
    part: np.ndarray                                 # traits x traits: the shared noise that x_i x_j lacks, per unit of df_i + df_j
    part_small: np.ndarray                           # the same of the small effects

    @classmethod
    def of(cls, signals: Signals, basis: np.ndarray, D: np.ndarray, level: np.ndarray) -> "Spent":
        """D: directions x traits, the variances around the effects in the fit; level: values + outside."""
        df, traces = signals.spread / D, signals.together(basis, D, level)
        held = [w.sum(axis=0) for w in (df, df * level[:, None])]
        part = [1.0 - np.clip(t / np.maximum(h[:, None] + h[None], 1e-300), 0.0, 1.0) for t, h in zip(traces[1:], held)]
        return cls(signals.spread, df, np.maximum(traces[0], 0.0), *part)


@dataclass
class Shares:
    """What two traits have in common in a direction after statistics that were missing were filled in (summit.local.genome.Work): the
    share of their noise covariance C and that of the covariance of small effects, for each class (BOUNDS) of values + outside. When the
    variants that one misses are those that the other has, the two shares of the noise can have opposite signs."""
    noise: np.ndarray                                # classes x traits x traits
    small: np.ndarray

    @classmethod
    def of(cls, noise: np.ndarray, small: np.ndarray, level: np.ndarray) -> "Shares":
        """Means over the directions of each class. noise, small: directions x traits x traits; level: values + outside."""
        place, out = np.digitize(level, BOUNDS), np.ones((2, BOUNDS.size + 1, *noise.shape[1:]), dtype=np.float32)
        for k in np.unique(place):
            out[:, k] = noise[place == k].mean(axis=0), small[place == k].mean(axis=0)
        return cls(np.clip(out[0], -1.0, 1.0), np.clip(out[1], 0.01, 1.0))

    def among(self, which: np.ndarray) -> "Shares":
        """For traits of which trait t is like the one at which[t]."""
        return Shares(*(a[:, which][:, :, which].astype(np.float64) for a in (self.noise, self.small)))


class Moments:
    """Sums over the directions of each class of values + outside: of the products of two traits' statistics, of the directions, and of what
    multiplies C and S in the expected product (`noise` and `small`). They add over regions."""

    def __init__(self, traits: int) -> None:
        n = BOUNDS.size + 1
        self.product, self.count, self.noise, self.small = (np.zeros((n, traits, traits)) for _ in range(4))

    def add(self, x: np.ndarray, spent: Spent | None, values: np.ndarray, outside: np.ndarray, C=None, S=None, extra=0.0,
            shares: Shares | None = None, known=None) -> None:
        """x: directions x traits, the statistics less the strong effects, or before any fit (spent is None, and the largest are
        left out); C, S: the noise and the small effects that the fits were made with; extra: noise that this region has beyond the
        genome's; known: traits that count here."""
        level = values + outside
        order = np.argsort(level, kind="stable")
        place = np.digitize(level[order], BOUNDS)
        x, level = x[order], level[order]
        edges = np.flatnonzero(np.r_[True, place[1:] != place[:-1], True])
        keep = (x * x < TRIM).astype(float) if spent is None else np.ones_like(x)
        off = 1.0 - np.eye(x.shape[1])
        count = 1.0 if known is None else np.outer(known, known).astype(float)
        sum_ = lambda a: a[:, None] + a[None]
        for a, b in zip(edges[:-1], edges[1:]):
            k, y, n = place[a], x[a:b] * keep[a:b], keep[a:b]
            noise, small = (1.0, 1.0) if shares is None else (shares.noise[k], shares.small[k])
            product = y.T @ y - extra * noise * (b - a)
            if spent is not None:
                at = order[a:b]
                # the fits take their part of everything around the strong effects, the small effects of the region included
                lost = (spent.part * C * noise * sum_(spent.df[at].sum(axis=0))
                        + spent.part_small * S * small * sum_((spent.df[at] * level[a:b, None]).sum(axis=0)))
                product += np.diag(spent.spread[at].sum(axis=0)) + off * lost
            self.product[k] += count * product
            self.count[k] += count * (n.T @ n)
            self.noise[k] += count * noise * (n.T @ n)
            self.small[k] += count * small * ((n * level[a:b, None]).T @ n)

    def merge(self, other: "Moments") -> None:
        for name in ("product", "count", "noise", "small"):
            getattr(self, name)[:] += getattr(other, name)

    def line(self, rounds: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(C, S, variance of S, variance of C): the mean products as noise C + small S over the classes, weighted by their variance. Where all shares are
        1 this is a line in the eigenvalue."""
        used = self.count.min(axis=(1, 2)) > 0
        n = self.count[used]
        Y, noise, small = self.product[used] / n, self.noise[used] / n, self.small[used] / n
        traits = Y.shape[1]
        C, S = np.eye(traits), np.zeros((traits, traits))
        for _ in range(rounds):
            c, s = np.diag(C), np.maximum(np.diag(S), 0.0)
            own = np.einsum("kii->ki", noise) * c + np.einsum("kii->ki", small) * s
            w = n / (own[:, :, None] * own[:, None, :] + (noise * C + small * S) ** 2)
            a, b, d = (w * noise * noise).sum(0), (w * noise * small).sum(0), (w * small * small).sum(0)
            y0, y1 = (w * noise * Y).sum(0), (w * small * Y).sum(0)
            D = a * d - b * b
            C, S = (d * y0 - b * y1) / D, (a * y1 - b * y0) / D
        sd = np.sqrt(np.maximum(np.diag(S), 1e-9))
        S = np.clip(S / np.outer(sd, sd), -1.0, 1.0) * np.outer(sd, sd)
        S[np.diag_indices(traits)] = np.maximum(np.diag(S), 0.0)
        return C, S, a / D, d / D


def regional(x, spent: Spent, values, outside, C, S, shares: Shares | None = None):
    """The covariance of the small effects of one region as its own data give it, and the variance of that estimate if S held here
    (for `pool`: a variance that grew with the estimate would pull large values down). The products of two traits hold these effects
    less what the two fits took of them, and the sum is divided by what is left."""
    c, s = np.diag(C), np.diag(S)
    P, off = len(C), 1.0 - np.eye(len(C))
    top, information, left = np.zeros((3, P, P))
    step = max(1, (1 << 22) // (P * P))              # directions at a time, for many traits
    place = None if shares is None else np.digitize(values + outside, BOUNDS)
    for a in range(0, values.size, step):
        w, o, y = values[a: a + step], outside[a: a + step], x[a: a + step]
        kept, seen = (1.0, 1.0) if shares is None else (shares.noise[place[a: a + step]], shares.small[place[a: a + step]])
        there, beyond = w[:, None, None] * seen, o[:, None, None] * seen
        own = c + np.einsum("kii->ki", there + beyond) * s
        both = C * kept + (there + beyond) * S
        weight = there / (own[:, :, None] * own[:, None, :] + both ** 2)
        df = off * (spent.df[a: a + step, :, None] + spent.df[a: a + step, None, :])
        stays = 1.0 - spent.part_small * df
        Y = y[:, :, None] * y[:, None, :] - C * kept * (1.0 - spent.part * df) - beyond * S * stays
        Y[:, np.arange(P), np.arange(P)] += spent.spread[a: a + step]
        top += (weight * Y).sum(axis=0)
        information += (weight * there).sum(axis=0)
        left += (weight * there * stays).sum(axis=0)
    left = np.maximum(left, 0.1 * information)
    return top / left, information / left ** 2


@dataclass
class Law:
    """How the regions' values of one pair of traits (or of several, along the first axes) are spread: a mixture of normal
    distributions with one centre, whose variances are along the last axis."""
    centre: np.ndarray
    scales: np.ndarray
    share: np.ndarray

    @classmethod
    def join(cls, laws: list["Law"]) -> "Law":
        return cls(*(np.stack([getattr(law, name) for law in laws]) for name in ("centre", "scales", "share")))

    @property
    def spread(self) -> np.ndarray:
        """The mean square of the distances from the centre."""
        return (self.share * self.scales).sum(axis=-1)

    def given(self, B, V) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(value, its variance, the weight of B in it) of regions whose own data give B with the sampling variance V."""
        far, V = np.asarray(B - self.centre)[..., None], np.asarray(V)[..., None]
        total = self.scales + V
        part = -0.5 * (np.log(total) + far ** 2 / total)
        part = self.share * np.exp(part - part.max(axis=-1, keepdims=True))
        part /= part.sum(axis=-1, keepdims=True)
        weight = self.scales / total
        moved = weight * far
        mean = (part * moved).sum(axis=-1)
        return self.centre + mean, (part * (weight * V + moved ** 2)).sum(axis=-1) - mean ** 2, (part * weight).sum(axis=-1)


def pool(B: np.ndarray, V: np.ndarray, S: float) -> Law:
    """What the regions' own values B (sampling variances V, from `regional`) say about them together, for one pair of traits.

    One normal law would give a few regions that are far from the others the same distrust as noise, so the shares of a mixture are
    learned from all regions (EM). The learning starts at the normal law around the genome's S, so it is left only as far as the regions
    say. The centre is learned as well: with a few high regions S is above most others, and values drawn towards it would add
    up to too much. With the centre of largest likelihood the sum of value / V over the regions is that of B / V."""
    centre, square = float(S), np.square(B - S)
    clipped = np.minimum(square, np.maximum(np.quantile(square, 0.99), 25.0 * V))    # one region must not set the start
    scales = np.r_[0.0, np.median(V) * SPREADS]
    total = scales[:, None] + V
    share = np.full(scales.size, 0.1 / scales.size)
    share[np.argmin(np.abs(scales - (clipped - V).mean()))] += 0.9
    for _ in range(20):
        fits = -0.5 * (np.log(total) + np.square(B - centre) / total)
        fits = np.exp(fits - fits.max(axis=0))
        for _ in range(5):
            part = share[:, None] * fits
            part /= part.sum(axis=0)
            share = part.mean(axis=1)
        pull = (part / total).sum(axis=0)
        centre = float((pull * B).sum() / pull.sum())
    return Law(np.float64(centre), scales, share)


def noise_of(values, outside, C, S, small) -> np.ndarray:
    """directions x traits: the variance of the statistics around the strong effects. small: per trait, of this region."""
    return np.diag(C) + values[:, None] * small + outside[:, None] * np.diag(S)


@dataclass
class Estimates:
    """traits x traits arrays of one region, on the scale of the statistics. The diagonals are the local variances."""
    value: np.ndarray                                # covariance of all the region's effects, without a model of them
    variance: np.ndarray                             # its sampling variance
    score: np.ndarray                                # standard normal when the region has no covariance
    with_first: np.ndarray                           # [i, j]: covariance of the errors of value[i, i] and value[i, j]
    variances_together: np.ndarray                   # [i, j]: of value[i, i] and value[j, j]
    chance: np.ndarray                               # per trait: P value of its variance
    model: np.ndarray                                # the covariance under the model
    model_variance: np.ndarray
    strong: np.ndarray                               # the part of the strong effects in it


def estimate(u, signals: Signals, spent: Spent, values, outside, C, S, small, doubt, ld_error=None, whole: float | None = None,
             shares: Shares | None = None, noise=None) -> Estimates:
    """All pairs of traits of one region. small, doubt: the covariance of the region's small effects and its variance; ld_error:
    summit.local.fit.ld_error (C has the part of it that is noise in all directions); whole: the variants of the region, which its
    eigenvalues add up to with those that have no direction here; noise: variances in place of the diagonal of C in `unbiased`."""
    add = lambda a: a[:, None] + a[None]
    sums = float(values.size), float(outside.sum())
    held = [add((spent.df * w[:, None]).sum(0)) for w in (np.ones_like(values), outside, values)]
    if shares is not None:                           # the same sums, each direction with what the two traits share there
        place = np.digitize(values + outside, BOUNDS)
        each = shares.noise[place], shares.small[place] * outside[:, None, None], shares.small[place] * values[:, None, None]
        held = [np.einsum("ki,kij->ij", spent.df, a) for a in each]
        sums, held = tuple(a.sum(axis=0) for a in each[:2]), [a + a.T for a in held]
    M, n = signals.total.T @ signals.total, values.size
    plain = C.copy()
    if noise is not None:
        plain[np.diag_indices(len(C))] = noise
    return Estimates(*unbiased(u.T @ u, n, (plain * sums[0] + S * sums[1]) / n),
                     *modelled(u, signals, spent, values, outside, C, S, small, doubt, held, M, ld_error, whole))


def unbiased(products, n: int, F) -> tuple:
    """(value, variance, score, with_first, variances_together, chance) as in Estimates, from the products u_i'u_j over the n directions
    and the noise F per direction, small effects beyond the borders included. Where `value` gives the variance of a trait below 0, its
    sampling variance is that of 0.

    The error D of the LD moves u_i'u_j away from the covariance in the people of the GWAS, b_i'(R + D)b_j with b the effects and R the LD
    here, by b_i'Db_j. Its variance is e (A_i A_j + M^2), e the ld_error, A and M the sums of squares and products of the strong effects.
    What C has of this error gives 2 e (A_i A_j + M^2) when both traits are known in the same people, so it needs no term of its own."""
    value = products - n * F
    f, h = np.diag(F), np.maximum(np.diag(value), 0.0)
    most = np.sqrt(np.outer(h, h))
    g = np.clip(value, -most, most)
    first = np.outer(f, f)
    variance = n * (first + F ** 2) + np.outer(h, f) + np.outer(f, h) + 2.0 * g * F
    with_first = 2.0 * (n * f[:, None] * F + h[:, None] * F + f[:, None] * g)
    together = 2.0 * n * F ** 2 + 4.0 * g * F
    i, j = np.triu_indices(len(f), 1)
    score = np.zeros_like(F)
    score[i, j] = score[j, i] = product_score(products[i, j], n, f[i], f[j], F[i, j], np.diag(value)[i], np.diag(value)[j])
    return value, variance, score, with_first, together, chdtrc(n, np.diag(products) / f)


def unrelated(n: int, f1, f2, f12, h1, h2, value):
    """The variances of two traits when the region has no covariance between them: the part of their estimates h1, h2 that does not move with
    the estimate of the covariance, or 0. With shared noise the errors of the three are correlated, and a large estimate of the
    covariance would come with variances that make it look less likely than it is, or more. How far they move together depends on
    the variances themselves, so this takes turns."""
    one, two = np.maximum(h1, 0.0), np.maximum(h2, 0.0)
    for _ in range(60):
        moves = 2.0 * f12 * value / (n * (f1 * f2 + f12 ** 2) + one * f2 + two * f1)
        one, two = (0.5 * (a + np.maximum(h - (n * f + a) * moves, 0.0)) for a, h, f in ((one, h1, f1), (two, h2, f2)))
    return one, two


def product_score(x, n: int, f1, f2, f12, h1, h2) -> np.ndarray:
    """The standard normal score of x = u_i'u_j when the region has no covariance of the two traits, for arrays of pairs.

    u_i and u_j are normal in each of the n directions, with variances f1, f2 and covariance f12 around the effects. The effects of a trait
    have the sum of squares h1 or h2 (estimates; see `unrelated`) and those of the two a sum of products of 0. With
    d(t) = (1 - t f12)^2 - t^2 f1 f2 and b = h1 f2 + h2 f1, the cumulant function of x is -n/2 log d + t^2 b / (2 d). The tail
    probability is a saddlepoint approximation (r*)."""
    both, root = f1 * f2, np.sqrt(f1 * f2)
    most = np.clip(f12, -0.9999 * root, 0.9999 * root)     # f12 is learned apart from f1 and f2 and can be above what these allow
    x, f12 = x - n * (f12 - most), most              # the mean of the noise stays that of f12
    h1, h2 = unrelated(n, f1, f2, f12, h1, h2, x - n * f12)
    b = h1 * f2 + h2 * f1

    def cumulants(t):
        d, d1, d2 = (1.0 - t * f12) ** 2 - t * t * both, -2.0 * f12 * (1.0 - t * f12) - 2.0 * t * both, 2.0 * f12 ** 2 - 2.0 * both
        a, a1 = d1 / d, t / d
        return (-0.5 * n * np.log(d) + 0.5 * b * t * a1,
                -0.5 * n * a + b * a1 * (1.0 - 0.5 * t * a),
                -0.5 * n * (d2 / d - a * a) + b * (1.0 / d - 2.0 * a1 * a - 0.5 * t * a1 * d2 / d + t * a1 * a * a))

    low, high = -(1.0 - 1e-10) / (root - f12), (1.0 - 1e-10) / (root + f12)      # d > 0 between these
    wide, t = high - low, np.zeros_like(x)
    for _ in range(80):                              # Newton's method, and the middle when a step would leave the interval
        _, slope, curve = cumulants(t)
        above = slope > x
        low, high = np.where(above, low, t), np.where(above, t, high)
        new = t - (slope - x) / curve
        new = np.where((new > low) & (new < high), new, 0.5 * (low + high))
        t, moved = new, np.abs(new - t) / wide
        if not (moved > 1e-13).any():
            break
    value, _, curve = cumulants(t)
    r = np.sign(t) * np.sqrt(np.maximum(2.0 * (t * x - value), 0.0))
    near = np.abs(r) < 1e-3
    safe, q = np.where(near, 1.0, r), np.where(near, 1.0, t * np.sqrt(curve))
    spread = n * (both + f12 ** 2) + b               # at the mean the limit of r* is a sixth of the skewness
    skew = (2.0 * n * f12 ** 3 + 6.0 * f12 * (n * both + b)) / spread ** 1.5
    return np.where(near, r + skew / 6.0, safe + np.log(q / safe) / safe)


def modelled(u, signals: Signals, spent: Spent, values, outside, C, S, small, doubt, held, M, ld_error, whole) -> tuple:
    """(covariance, its variance, the part of the strong effects) under the model. held: what the fits hold of the noise, of the small
    effects beyond the borders and of those of the region, in units of C and S (traits x traits); the others as in `estimate`."""
    m, spread, both = signals.total, spent.spread, spent.both
    c, s, r = np.diag(C), np.diag(S), np.maximum(np.diag(small), 0.0)
    traits = np.arange(len(C))
    total = values.sum() if whole is None else float(whole)
    product = m.T @ u
    strong = product + product.T - M - spent.part * C * held[0] - spent.part_small * S * held[1]
    left = total - np.minimum(spent.part_small * held[2], 0.9 * total)
    strong[traits, traits] = 2.0 * np.diag(product) - (m * m).sum(0) - spread.sum(0)
    left[traits, traits] = total
    Mo = (m * outside[:, None]).T @ m
    A, Ao, df = np.diag(M), np.diag(Mo), spent.df.sum(0)
    cross = lambda a, one: a[:, None] * one[None] + a[None] * one[:, None]
    # m_i'e_j - (what it holds) has the variance m_i'm_i C_jj + C_ij^2 trace(J_i^2), J the derivative of the fit in the statistics
    # (Stein), its covariance with m_j'e_i is C_ij m_i'm_j + C_ii C_jj trace(J_i J_j), and the product of the errors of
    # the two fits adds the last trace once more. Without a clear signal in the region J is near 0 all over it, trace(J^2) says too
    # little about what a slightly larger statistic would have done, and trace(J), the degrees of freedom, takes its place.
    # The error of the LD, common to both traits, adds what it does along the effects themselves
    noise = (cross(A, c) + cross(Ao, s) + C ** 2 * (np.diag(both)[:, None] + np.diag(both)[None] + df[:, None] + df[None])
             + 3.0 * np.outer(c, c) * both + 2.0 * (C * M + S * Mo))
    alone = 0.0
    if ld_error is not None:
        e = np.diag(ld_error)
        noise, alone = noise + 2.0 * ld_error * np.outer(A, A) + (e[:, None] + e[None]) * M ** 2, 4.0 * e * A ** 2
    A, Ao = A + spread.sum(0), Ao + (spread * outside[:, None]).sum(0)
    noise[traits, traits] = 4.0 * c * A + 4.0 * s * Ao + alone + (0.0 if signals.unsure is None else signals.unsure)
    variance = noise + (np.outer(r, r) + small ** 2) * float((values * values).sum()) + left ** 2 * doubt
    return strong + small * left, variance, strong


WITHIN = 3.841                                       # 95% point of chi-square with one degree of freedom
RATIOS = np.linspace(0.0, 1.0, 33)                   # of the possible range of the ratio of two variances (log scale)


def correlation(first, second, both, V) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(estimate, lower, upper) of both / sqrt(first * second) with a 95% interval, for arrays of pairs.

    V (pairs x 3 x 3) is the covariance of the errors of the three. A correlation is in the interval when some pair of variances
    makes the three estimates likely together. Where the data allow one of the variances to be 0 every correlation is, and
    nothing is reported (NaN). The estimate can lie beyond -1 or 1, the interval cannot.

    With x the estimates and P the inverse of V, the variances and the covariance are v = scale (1/t, t, rho), t the square root of
    their ratio. Over the scale the distance is least at x'Px - (x'Pv)^2 / v'Pv (x'Pv > 0), so that for one t the interval lies
    between the roots of a quadratic equation in rho. The interval is the union over t."""
    x = np.stack([first, second, both], axis=-1)
    d = np.sqrt(np.maximum(np.einsum("...ii->...i", V), 1e-12))
    W = np.clip(np.nan_to_num(V / (d[..., None] * d[..., None, :])), -1.0, 1.0)
    W[..., range(3), range(3)] = 1.0
    size, axes = np.linalg.eigh(W)                   # the errors can be nearly collinear
    P = (axes / np.maximum(size, 0.02)[..., None, :]) @ np.swapaxes(axes, -1, -2)
    y = x / d
    Py = np.einsum("...ij,...j->...i", P, y)
    needed = (y * Py).sum(axis=-1) - WITHIN          # of (x'Pv)^2 / v'Pv
    reach = lambda k: (Py[..., k] > 0) & (Py[..., k] ** 2 >= needed * P[..., k, k])
    known = (needed > 0) & ~reach(0) & ~reach(1) & (y[..., 0] > 0) & (y[..., 1] > 0)
    out = np.full((3, len(x)), np.nan)
    at = np.flatnonzero(known)
    if at.size:
        P, Py, needed, d = P[at], Py[at], needed[at], d[at]
        unit = d[:, 2] / np.sqrt(d[:, 0] * d[:, 1])  # of a correlation, when each estimate counts in its standard errors
        out[0, at] = both[at] / np.sqrt(first[at] * second[at])
        # neither variance can lie further from its estimate than 1.96 standard errors
        most, least = y[at, :2] + np.sqrt(WITHIN), np.maximum(y[at, :2] - np.sqrt(WITHIN), 0.01)
        ends = 0.5 * np.log(least[:, 1] / most[:, 0]), 0.5 * np.log(most[:, 1] / least[:, 0])
        middle = np.clip(0.5 * np.log(np.maximum(y[at, 1], 0.01) / np.maximum(y[at, 0], 0.01)), *ends)
        out[1, at] = -_farthest(P, Py, needed, unit, ends, middle, -1.0)
        out[2, at] = _farthest(P, Py, needed, unit, ends, middle, 1.0)
        empty = np.isinf(out[2, at]) | np.isinf(out[1, at])                  # the estimates themselves are far beyond 1 or -1
        out[1:, at[empty]] = np.sign(both[at[empty]])
    return out[0], out[1], out[2]


def _farthest(P, Py, needed, unit, ends, middle, side: float) -> np.ndarray:
    """The largest correlation (side 1), or minus the smallest one (side -1), that belongs to the interval at any ratio."""
    P13, P23, Py3 = side * P[:, 0, 2], side * P[:, 1, 2], side * Py[:, 2]

    def highest(log_t):
        t = np.exp(log_t)
        a0, b0 = Py[:, 0] / t + Py[:, 1] * t, P[:, 0, 0] / t ** 2 + 2.0 * P[:, 0, 1] + P[:, 1, 1] * t ** 2
        q2, q1, q0 = Py3 ** 2 - needed * P[:, 2, 2], a0 * Py3 - needed * (P13 / t + P23 * t), a0 ** 2 - needed * b0
        root = np.sqrt(np.maximum(q1 * q1 - q2 * q0, 0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            one, two = (-q1 - root) / q2, (-q1 + root) / q2
            every = (q2 >= 0) & (q1 * q1 < q2 * q0)  # the distance holds for all: the cone ends where a0 + rho Py3 is 0
            one, two = np.where(every, -a0 / Py3, one), np.where(every, -a0 / Py3, two)
        low, high = np.minimum(one, two), np.maximum(one, two)
        ray = q2 >= 0                                # one side of the cone without an end
        up = Py3 > 0
        low, high = np.where(ray, np.where(up, high, -np.inf), low), np.where(ray, np.where(up, np.inf, low), high)
        inside = np.where(ray, True, (q1 * q1 >= q2 * q0) & (a0 + 0.5 * (one + two) * Py3 > 0))
        top = np.minimum(high, 1.0 / unit)
        return np.where(inside & (top >= np.maximum(low, -1.0 / unit)), top, -np.inf)

    best, at = highest(middle), middle
    for share in RATIOS:
        log_t = ends[0] + share * (ends[1] - ends[0])
        value = highest(log_t)
        better = value > best
        best, at = np.where(better, value, best), np.where(better, log_t, at)
    step = RATIOS[1] * (ends[1] - ends[0])
    for _ in range(4):
        centre, step = at, step / 4.0
        for k in (-3, -2, -1, 1, 2, 3):
            value = highest(centre + k * step)
            better = value > best
            best, at = np.where(better, value, best), np.where(better, centre + k * step, at)
    return best * unit
