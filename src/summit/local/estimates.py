"""Local genetic variances and covariances from the strong effects of a region and its many small ones.

In the eigenbasis of the LD of a region (summit.local.signals), the statistics of traits i and j have the direction-wise model
    u_i = s_i + b_i + e_i,    Cov(e_i, e_j) = C_ij + outside * S_ij,    Cov(b_i, b_j) = values * S_ij(region),
with s the strong effects, b the small effects of the region's variants, S their covariance per variant, C the noise that the
traits share through the people in both, and `outside` what small effects beyond the borders of the region add.

C and S are learned from the whole genome (Moments): the mean product of two traits' statistics, less the strong effects, is a
line in the eigenvalue with intercept C and slope S. The small effects of a region have their own covariance around S, as far as
the data tell it from S (regional). The covariance of a region is

    m_i'u_j + m_j'u_i - m_i'm_j - (noise that the fits m_i and m_j hold) + S_ij(region) * (number of variants, less what the
    fits hold),

m the posterior mean of the strong effects. Its first part is the one-step estimator around the fits, whose errors enter only as
their product, so it does not inherit the shrinkage of the fits. Its variance is that of an estimator that knows where the
signals are, 2 values of chi-square with one degree of freedom for each, while the plain sum of u_i u_j over the directions pays
for the noise in all of them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import log_ndtr, logsumexp, ndtri_exp

from .signals import Signals

BOUNDS = np.exp(np.linspace(np.log(0.1), np.log(1000.0), 46))    # of the eigenvalue classes
LARGEST, GROUPS = 16, 24                             # directions that enter `score` one by one, and groups of the others
FEW = 6                                              # directions' worth of products from which `score` uses the sums of squares
SPREADS = 4.0 ** np.arange(-2, 5)                    # variances of the regions around the genome that `pool` mixes, in sampling variances
REFINED = (1.5, 2.5)                                 # `score` allows for the error of the variances from the first on, fully from the second
TURNS = 4                                            # of `Pairs.unrelated`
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

    def line(self, rounds: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(C, S, variance of S): the mean products as noise C + small S over the classes, weighted by their variance. Where all shares are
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
        return C, S, a / D


def regional(x, spent: Spent, values, outside, C, S, fits=None, shares: Shares | None = None):
    """The covariance of the small effects of one region as its own data give it, and the variance of that estimate if S held here
    (for `pool`: a variance that grew with the estimate would pull large values down). The products of two traits hold these effects
    less what the two fits took of them, and the sum is divided by what is left.

    With the fits m, instead, what `estimate` needs for its test, where the small effects are unrelated and nothing is missing: the sum
    of the products over that of W times the eigenvalues, W the weights that the products of i and j have here, its variance, and on the
    same scale [i, j] the sum of squares of trait i, and [k, l, i, j], for k = 0 the sum of W m_j x_j and for k = 1 that of W m_i x_j,
    over the directions as they are (l = 0), times `outside` (1) and times the eigenvalues (2)."""
    c, s = np.diag(C), np.diag(S)
    P, off = len(C), 1.0 - np.eye(len(C))
    top, information, left, squares = np.zeros((4, P, P))
    along = np.zeros((2, 3, P, P))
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
        if fits is not None:
            m = fits[a: a + step]
            squares += np.einsum("kij,ki->ij", weight, y * y + spent.spread[a: a + step])
            for l, times in enumerate((np.ones_like(w), o, w)):
                part_of = weight * times[:, None, None]
                along[0, l] += np.einsum("kij,kj->ij", part_of, m * y)
                along[1, l] += np.einsum("kij,ki,kj->ij", part_of, m, y)
    if fits is None:
        left = np.maximum(left, 0.1 * information)
        return top / left, information / left ** 2
    return top / information, 1.0 / information, squares / information, along / information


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


@dataclass
class Pairs:
    """The pairs i < j of the traits of a region, over the directions (first axis): those with the largest eigenvalues one by one and the
    others in groups of similar ones."""
    i: np.ndarray
    j: np.ndarray
    n: np.ndarray                                    # directions of a group
    w: np.ndarray                                    # eigenvalues
    still: np.ndarray                                # directions x traits: variance without the small effects of the region
    noise: np.ndarray                                # directions x pairs: covariance when these are unrelated
    alone: np.ndarray                                # directions x traits: weights of the squares in `regional`
    weight: np.ndarray                               # directions x pairs: weights of the products there

    @classmethod
    def of(cls, values, outside, C, S, shares: Shares | None = None) -> "Pairs":
        order = np.argsort(-values, kind="stable")
        few = min(LARGEST, values.size)
        groups = [order[k: k + 1] for k in range(few)] + [g for g in np.array_split(order[few:], GROUPS) if g.size]
        n = np.array([g.size for g in groups], dtype=float)[:, None]
        w, o = (np.array([a[g].mean() for g in groups])[:, None] for a in (values, outside))
        i, j = np.triu_indices(len(C), 1)
        kept, own, both = 1.0, 1.0, 1.0              # of the noise that the two share, of the small effects of one, and of those of both
        if shares is not None:
            place, t = np.digitize(values + outside, BOUNDS), np.arange(len(C))
            kept, own, both = (np.stack([a[place[g]].mean(axis=0) for g in groups]) for a in (
                shares.noise[:, i, j], shares.small[:, t, t], shares.small[:, i, j]))
        still, noise = np.diag(C) + o * own * np.diag(S), C[i, j] * kept + o * both * S[i, j]
        own, both = w * own, w * both                # the eigenvalues as the small effects see them
        assumed = still + own * np.diag(S)
        alone, weight = 0.5 * own / assumed ** 2, both / (assumed[:, i] * assumed[:, j] + (noise + both * S[i, j]) ** 2)
        return cls(i, j, n, w, still, noise, alone / (n * own * alone).sum(axis=0), weight / (n * both * weight).sum(axis=0))

    def variances(self, first, second, use=slice(None)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Of the statistics of i and of j, and their covariance, for the pairs `use` when the small effects of i and j have the variances
        `first` and `second`."""
        one, two = self.still[:, self.i[use]] + self.w * first, self.still[:, self.j[use]] + self.w * second
        most = 0.999 * np.sqrt(one * two)
        return one, two, np.clip(self.noise[:, use], -most, most)

    def unrelated(self, own, laws: Law) -> tuple[np.ndarray, np.ndarray]:
        """[i, j]: the variance of the small effects of trait i for the test with j, given that the two have unrelated effects, and its
        standard error.

        Shared noise moves a trait's own estimate along with the products, and a variance raised by the very products under test would
        make them look less likely than they are. It comes from the part of the estimate that does not move with them. How far it moves
        depends on the variances themselves, so this takes turns."""
        P = len(own)
        out, error = np.tile(np.maximum(laws.centre, 0.0)[:, None], (1, P)), np.zeros((P, P))
        for _ in range(TURNS):
            one, two, noise = self.variances(out[self.i, self.j], out[self.j, self.i])
            products = (self.n * self.weight ** 2 * (one * two + noise ** 2)).sum(axis=0)
            for a, b, own_part in ((self.i, self.j, one), (self.j, self.i, two)):
                moves = 2.0 * (self.n * self.weight * self.alone[:, a] * own_part * noise).sum(axis=0)
                squares = 2.0 * (self.n * self.alone[:, a] ** 2 * own_part ** 2).sum(axis=0)
                rest = np.maximum(1.0 - moves ** 2 / (products * squares), 1e-3)
                law = Law(laws.centre[a], laws.scales[a], laws.share[a])
                found, doubt, _ = law.given(own[a, a] - moves / products * own[a, b], rest * squares)
                out[a, b], error[a, b] = np.maximum(found, 0.0), np.sqrt(np.maximum(doubt, 0.0))
        return out, error


def score(value, null, slope, share, squares, pairs: Pairs, small, error) -> np.ndarray:
    """The standard normal score of `value` when the small effects of the two traits are unrelated in the region.

    The value is then a normal part and `share` times the estimate of `regional`, a weighted sum of products of two normal variables
    over the directions. The normal part has the variance `null` + slope_ij small_ij + slope_ji small_ji. How far the sum strays depends
    on the size of the two factors, which the region itself shows, so the law is the one given the sums of squares of both traits
    (`squares`, from `regional`), each less its regression on the sum of products: with shared noise a sum of squares moves with the
    products, and that part says nothing about the scale. Tail probabilities are saddlepoint approximations (r*).

    small, error: as Pairs.unrelated gives them. A P value that is small at these variances is averaged over their distribution,
    for which five points stand (exact for polynomials of the third degree)."""
    i, j, n = pairs.i, pairs.j, pairs.n

    def at(first, second, use):
        one, two, noise = pairs.variances(first, second, use)
        k, l = i[use], j[use]
        normal, a = null[k, l] + slope[k, l] * first + slope[l, k] * second, share[k, l] * pairs.weight[:, use]
        each = n * a * a * (one * two + noise ** 2)  # variance of the products of a group
        products = each.sum(axis=0)
        sd = np.sqrt(np.maximum(normal + products, 1e-300))
        a, x = a / sd, value[k, l] / sd + (n * a / sd * noise).sum(axis=0)
        given = share[k, l] * np.stack([squares[k, l], squares[l, k]]) / sd
        # the sums of squares say something when there are products to speak of, in more than a few directions
        enough = (products > 1e-3 * sd ** 2) & (products ** 2 > FEW * (each * each / n).sum(axis=0))
        found = np.empty(use.size)
        for part, known in ((np.flatnonzero(enough), True), (np.flatnonzero(~enough), False)):
            if part.size:
                found[part] = _saddlepoint(x[part], normal[part] / sd[part] ** 2, a[:, part], noise[:, part], one[:, part], two[:, part],
                                           n, given[:, part] if known else None)
        return found

    found = at(small[i, j], small[j, i], np.arange(i.size))
    far = np.flatnonzero(np.abs(found) > REFINED[0])
    if far.size:
        side, k, l, step = np.sign(found[far]), i[far], j[far], 3.0 ** 0.5 * np.array([[1.0], [-1.0], [0.0], [0.0]])
        first, second = small[k, l] + step * error[k, l], small[l, k] + step[::-1] * error[l, k]
        points = at(np.maximum(first, 0.0).ravel(), np.maximum(second, 0.0).ravel(), np.tile(far, 4)).reshape(4, -1)
        logs = np.log([[1 / 3]] + 4 * [[1 / 6]]) + log_ndtr(-side * np.vstack([found[far], points]))
        averaged = -side * ndtri_exp(np.minimum(logsumexp(logs, axis=0), -1e-12))
        fully = np.clip((np.abs(found[far]) - REFINED[0]) / (REFINED[1] - REFINED[0]), 0.0, 1.0)
        found[far] += fully * (averaged - found[far])
    out = np.zeros_like(value)
    out[i, j] = out[j, i] = found
    return out


def _saddlepoint(x, normal, a, noise, one, two, n, given=None) -> np.ndarray:
    """r* of X = a normal variable (mean 0, variance `normal`) + the sum over the first axis of a y1 y2, n times each, with (y1, y2)
    normal with variances `one`, `two` and covariance `noise`. given: the sums of a y1^2 and a y2^2, on whose values (less their
    regression on X) the law is conditional. Arrays over the last axis.

    The cumulant function of (X, sums of squares) at the tilts (t, s1, s2) is that of a normal law in each direction, with
    precision matrix [[one' - 2 a s1, -(noise' + a t)], [., two' - 2 a s2]]. The conditional law needs its saddlepoint and the one with
    t = 0 (Skovgaard's double saddlepoint approximation)."""
    size, free = x.size, [0] if given is None else [0, 1, 2]
    whole = one * two - noise ** 2
    p1, p2, q = two / whole, one / whole, noise / whole
    turn, seen = np.tile(np.eye(3), (size, 1, 1)), np.zeros((size, 3))
    seen[:, 0] = x
    if given is not None:
        spread = normal + (n * a * a * (one * two + noise ** 2)).sum(axis=0)
        for k, variance in enumerate((one, two)):
            slope = 2.0 * (n * a * a * variance * noise).sum(axis=0) / spread
            turn[:, 0, k + 1], seen[:, k + 1] = -slope, given[k] - slope * x

    def tilted(at):
        t, s1, s2 = np.einsum("pij,pj->pi", turn, at).T
        return t, p1 - 2.0 * a * s1, p2 - 2.0 * a * s2, q + a * t

    def distance(at):
        t, b1, b2, g = tilted(at)
        det = (b1 * b2 - g * g) * whole
        inside = ((b1 > 0) & (det > 0)).all(axis=0)
        K = 0.5 * normal * t * t - 0.5 * (n * np.log(np.where(det > 0, det, 1.0))).sum(axis=0)
        return np.where(inside, K - (at * seen).sum(axis=1), np.inf)

    def slopes(at):
        t, b1, b2, g = tilted(at)
        det = b1 * b2 - g * g
        v1, v2, both, m = b2 / det, b1 / det, g / det, n * a * a
        first = np.stack([normal * t + (n * a * both).sum(axis=0), (n * a * v1).sum(axis=0), (n * a * v2).sum(axis=0)], axis=-1)
        second = np.empty((size, 3, 3))
        for k, l, value in ((0, 0, normal + (m * (v1 * v2 + both ** 2)).sum(axis=0)), (0, 1, 2.0 * (m * v1 * both).sum(axis=0)),
                            (0, 2, 2.0 * (m * v2 * both).sum(axis=0)), (1, 1, 2.0 * (m * v1 ** 2).sum(axis=0)),
                            (1, 2, 2.0 * (m * both ** 2).sum(axis=0)), (2, 2, 2.0 * (m * v2 ** 2).sum(axis=0))):
            second[:, k, l] = second[:, l, k] = value
        return np.einsum("pji,pj->pi", turn, first) - seen, np.einsum("pji,pjk,pkl->pil", turn, second, turn)

    def lowest(at, free):
        """Newton's method for the convex function `distance` in the tilts `free`."""
        here, pick = distance(at), np.ix_(range(size), free, free)
        for _ in range(50):
            first, second = slopes(at)
            first, second = first[:, free], second[pick]
            unit = np.sqrt(np.einsum("pkk->pk", second))
            step = np.zeros_like(at)
            step[:, free] = np.linalg.solve(second / (unit[:, :, None] * unit[:, None]) + 1e-10 * np.eye(len(free)),
                                            (first / unit)[..., None])[..., 0] / unit
            gain = (step[:, free] * first).sum(axis=1)
            moving = gain > 1e-10
            if not moving.any():
                break
            length = moving.astype(float)
            for _ in range(40):
                new = at - length[:, None] * step
                there = distance(new)
                short = moving & ~(there <= here - 1e-4 * length * gain + 1e-12)
                if not short.any():
                    break
                length[short] *= 0.5
            at, here = new, there
        return at, here, slopes(at)[1]

    start, before, ratio = np.zeros((size, 3)), 0.0, 1.0
    if given is not None:
        start, before, second = lowest(start, [1, 2])
        ratio = 1.0 / np.linalg.det(second[:, 1:, 1:])
    end, after, second = lowest(start, free)
    t = end[:, 0]
    r = np.sign(t) * np.sqrt(np.maximum(2.0 * (before - after), 0.0))
    u = t * np.sqrt(np.linalg.det(second[np.ix_(range(size), free, free)]) * ratio)
    near = np.abs(r) < 1e-3
    safe = np.where(near, 1.0, r)
    return np.where(near, r, safe + np.log(np.where(near, 1.0, u / safe)) / safe)


def noise_of(values, outside, C, S, small) -> np.ndarray:
    """directions x traits: the variance of the statistics around the strong effects. small: per trait, of this region."""
    return np.diag(C) + values[:, None] * small + outside[:, None] * np.diag(S)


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


def estimate(u, signals: Signals, spent: Spent, values, outside, C, S, small, doubt, own, between, laws: Law,
             ld_error=None, whole: float | None = None, shares: Shares | None = None) -> Estimates:
    """All pairs of traits of one region. small, doubt: the covariance of the region's small effects and its variance; own: what
    `regional` gives for a test; between: the mean square of the regions' distances from the centre of all (`Law.spread`); laws: those
    of the variances of the traits; ld_error: summit.local.fit.ld_error (C has the part of it that is noise in all directions); whole:
    the variants of the region, which its eigenvalues add up to with those that have no direction here."""
    m, spread, both = signals.total, spent.spread, spent.both
    own, own_variance, squares, along = own
    c, s, r = np.diag(C), np.diag(S), np.maximum(np.diag(small), 0.0)
    traits = np.arange(len(C))
    total = values.sum() if whole is None else float(whole)
    held, n, o = spent.df.sum(0), values.size, float(outside.sum())
    add = lambda a: a[:, None] + a[None]
    product = m.T @ u
    # C and S times these: the noise that the fits hold, and all of it; then the small effects of the region that they hold
    fits_hold, all_ = (add(held), add((spent.df * outside[:, None]).sum(0)), add((spent.df * values[:, None]).sum(0))), (n, o)
    if shares is not None:                           # the same sums, each direction with what the two traits share there
        place = np.digitize(values + outside, BOUNDS)
        each = shares.noise[place], shares.small[place] * outside[:, None, None], shares.small[place] * values[:, None, None]
        fits_hold, all_ = [np.einsum("ki,kij->ij", spent.df, a) for a in each], [a.sum(axis=0) for a in each]
        fits_hold = [a + a.T for a in fits_hold]
    strong = product + product.T - m.T @ m - spent.part * C * fits_hold[0] - spent.part_small * S * fits_hold[1]
    left = total - np.minimum(spent.part_small * fits_hold[2], 0.9 * total)
    strong[traits, traits] = 2.0 * np.diag(product) - (m * m).sum(0) - spread.sum(0)
    left[traits, traits] = total
    value = strong + small * left
    M, Mo, Mb = m.T @ m, (m * outside[:, None]).T @ m, (m * values[:, None]).T @ m
    A, Ao, Ab = np.diag(M), np.diag(Mo), np.diag(Mb)
    cross = lambda a, one: a[:, None] * one[None] + a[None] * one[:, None]
    # m_i'e_j - (what it holds) has the variance m_i'm_i C_jj + C_ij^2 trace(J_i^2), J the derivative of the fit in the statistics
    # (Stein), its covariance with m_j'e_i is C_ij m_i'm_j + C_ii C_jj trace(J_i J_j), and the product of the errors of
    # the two fits adds the last trace once more. Without a clear signal in the region J is near 0 all over it, trace(J^2) says too
    # little about what a slightly larger statistic would have done, and trace(J), the degrees of freedom, takes its place.
    # The error of the LD, common to both traits, adds what it does along the effects themselves
    null = cross(A, c) + cross(Ao, s) + C ** 2 * add(np.diag(both) + held) + 3.0 * np.outer(c, c) * both
    noise = null + 2.0 * (C * M + S * Mo)            # `null` is the variance when the strong effects have no covariance (M = 0)
    if ld_error is not None:
        null = null + 2.0 * ld_error * np.outer(A, A)
        noise = noise + 2.0 * ld_error * np.outer(A, A) + add(np.diag(ld_error)) * M ** 2
    alone = 0.0 if ld_error is None else 4.0 * np.diag(ld_error) * A ** 2
    A, Ao = A + spread.sum(0), Ao + (spread * outside[:, None]).sum(0)
    noise[traits, traits] = 4.0 * c * A + 4.0 * s * Ao + alone + (0.0 if signals.unsure is None else signals.unsure)
    pairs = Pairs.of(values, outside, C, S, shares)
    size = float((values * values).sum())
    variance = noise + (np.outer(r, r) + small ** 2) * size + left ** 2 * doubt
    use = (between + S ** 2) / (between + S ** 2 + own_variance)
    # Where a fit took only a part of a direction, the rest still points along it, and the products x_i x_j move with the first part of
    # the estimate: given trait j, the sum over the directions of u_i (m_j + share W x_j) has twice the product of the two in its variance.
    # Below 0 it is noise in the fit of a clear signal, and the variance stays as it is.
    own_part, mixed = along
    moves = own_part[0] * c[:, None] + own_part[1] * s[:, None]
    moves = moves + moves.T + C * (mixed[0] + mixed[0].T) + S * (mixed[1] + mixed[1].T)
    share = left * use
    standard = score(strong + share * own, null + np.maximum(2.0 * share * moves, 0.0),
                     Ab + np.maximum(2.0 * share * own_part[2], 0.0), share, squares, pairs, *pairs.unrelated(own, laws))
    everywhere = u.T @ u - C * all_[0] - S * all_[1]
    h = np.maximum(np.diag(everywhere), 0.0)
    flat = C + S * o / max(n, 1)
    f = np.diag(flat)
    everywhere_variance = n * (np.outer(f, f) + flat ** 2) + h[:, None] * f[None] + h[None] * f[:, None] + 2.0 * flat * everywhere
    with_first = 2.0 * (A[:, None] * C + M * c[:, None] + Ao[:, None] * S + Mo * s[:, None] + small * r[:, None] * size)
    variances_together = 4.0 * (M * C + Mo * S) + 2.0 * small ** 2 * size
    return Estimates(value, variance, standard, strong, everywhere,
                     np.maximum(everywhere_variance, n * (np.outer(f, f) + flat ** 2) * 0.5), with_first, variances_together)


WITHIN = 3.841                                       # 95% point of chi-square with one degree of freedom
RATIOS = np.linspace(0.0, 1.0, 33)                   # of the possible range of the ratio of two variances (log scale)


def correlation(first, second, both, V) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(estimate, lower, upper) of both / sqrt(first * second) with a 95% interval, for arrays of pairs.

    V (pairs x 3 x 3) is the covariance of the errors of the three. A correlation is in the interval when some pair of variances
    makes the three estimates likely together. Where the data allow one of the variances to be 0 every correlation is, and
    nothing is reported (NaN).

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
        out[0, at] = np.clip(both[at] / np.sqrt(np.maximum(first[at] * second[at], 1e-300)), -1.0, 1.0)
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
