"""The regional model for a whole genome: rounds over the regions of a reference.

Every round fits the strong effects of every region (summit.local.signals), given the noise, the small effects and the sizes of
effects learned in the round before, and learns these again from all regions (summit.local.estimates). LD crosses the borders of
the regions, so the strong effects of the two neighbours are taken out of a region's statistics first. In a round the regions at
even places of each chromosome go first and those at odd places follow with the new results of their neighbours, so the order of
the work does not depend on the number of threads.

The first round has no neighbours to go by, and one signal near a border can show in both regions. Of two such effects whose
fitted statistics are correlated across the border the one with less evidence is dropped, and the next round, with the other one
taken out, finds it again only if there is evidence for a second effect.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from . import estimates, signals
from .reference import Reference, Region

FEWEST_ROUNDS, MOST_ROUNDS = 3, 8
SAME_SIGNAL = 0.1                                    # squared correlation across a border from which two effects are one signal
KEEP = 0.02                                          # effects less likely than this start anew in the next round
RIDGE = 1e-3                                         # on the LD, when statistics that are missing are filled in
FEW_DIRECTIONS = 20_000
MOST_MISSING = 0.5                                   # share of a region's variants without statistics that leaves a trait out


@dataclass
class Kept:
    """The effects of a region between rounds: the entries (effect, variant, trait) that matter."""
    effects: int
    at: tuple                                        # effect, variant, trait of each entry
    entries: np.ndarray                              # probability, mean, second (3 x entries)
    evidence: np.ndarray                             # effects x traits: largest log Bayes factor over the sizes

    @classmethod
    def of(cls, s: signals.Signals) -> "Kept":
        real = s.real
        at = np.nonzero((s.probability > signals.SPARSE) & (real[:, None, :] > KEEP))
        return cls(s.mean.shape[0], at, np.stack([s.probability[at], s.mean[at], s.second[at]]), s.evidence.max(axis=1))

    def drop(self, effect: int, trait: int) -> None:
        stay = ~((self.at[0] == effect) & (self.at[2] == trait))
        self.at, self.entries = tuple(a[stay] for a in self.at), self.entries[:, stay]

    def start(self, S: np.ndarray, traits: int) -> signals.Signals:
        full = np.zeros((3, self.effects, S.shape[0], traits), dtype=S.dtype)
        full[(slice(None), *self.at)] = self.entries
        fitted = np.zeros((self.effects, S.shape[1], traits), dtype=S.dtype)
        for l in np.unique(self.at[0]):
            fitted[l] = S.T @ full[1, l]
        return signals.Signals(*full, fitted, np.zeros((self.effects, signals.SIZES.size, traits), dtype=S.dtype),
                               np.zeros((S.shape[1], traits), dtype=S.dtype))

    def total(self, variants: int, traits: int) -> tuple[np.ndarray, np.ndarray]:
        """(variants with an effect, their posterior mean effects on every trait)."""
        rows, place = np.unique(self.at[1], return_inverse=True)
        out = np.zeros((rows.size, traits), dtype=np.float32)
        np.add.at(out, (place, self.at[2]), self.entries[1].astype(np.float32))
        return rows, out


@dataclass
class Parameters:
    """What the whole genome teaches, on the scale of the statistics."""
    noise: np.ndarray                                # C, traits x traits
    small: np.ndarray                                # S, per variant
    small_variance: np.ndarray
    sizes: np.ndarray                                # 1 + SIZES x traits
    between: np.ndarray                              # variance of the small effects' covariance between regions


class Genome:
    """The statistics `z` (variants of the reference in order x traits, NaN where there is none) of a reference's regions.
    `other_people`: 1 / people of the reference + 1 / people of the statistics when the reference is of other people."""

    def __init__(self, reference: Reference, z: np.ndarray, first: np.ndarray, *, other_people: np.ndarray | None = None,
                 threads: int = 1, xp=np, log=None) -> None:
        self.reference, self.z, self.first, self.xp, self.log = reference, z, first, xp, log
        self.threads = 1 if xp is not np else max(1, threads)
        self.regions, self.traits = len(reference), z.shape[1]
        self.after = [reference.neighbour(r) for r in range(self.regions)]
        self.before = [None] * self.regions
        place = np.zeros(self.regions, dtype=int)
        for r, n in enumerate(self.after):
            if n is not None:
                self.before[n], place[n] = r, place[r] + 1
        self.turns = [np.flatnonzero(place % 2 == k) for k in (0, 1)]
        self.missing = np.zeros((self.regions, self.traits))
        self.kept: list[Kept | None] = [None] * self.regions
        self.other_people = other_people
        self.held = np.zeros((self.regions, self.traits, self.traits))        # m'm of the strong effects, for other_people
        self.parameters: Parameters | None = None

    # ------------------------------------------------------------ one region

    def _statistics(self, r: int) -> np.ndarray:
        return self.z[self.first[r]: self.first[r + 1]]

    def _directions(self, region: Region, z: np.ndarray) -> np.ndarray:
        return (region.vectors.T @ z).astype(np.float64) / np.sqrt(region.values)[:, None]

    def _fill(self, r: int, region: Region) -> None:
        """Statistics that are missing get their expectation given the others (the noise has the LD of the reference)."""
        z = self._statistics(r)
        absent = np.isnan(z)
        self.missing[r] = absent.mean(axis=0)
        if not absent.any():
            return
        from scipy.linalg import cho_factor, cho_solve
        R = region.matrix().astype(np.float64)
        patterns, which = np.unique(absent, axis=1, return_inverse=True)
        for k, gone in enumerate(patterns.T):
            traits = np.flatnonzero(which.ravel() == k)
            if gone.mean() > MOST_MISSING:
                z[:, traits] = 0.0
            elif gone.any():
                known = R[np.ix_(~gone, ~gone)] + RIDGE * np.eye(int((~gone).sum()))
                z[np.ix_(gone, traits)] = R[np.ix_(gone, ~gone)] @ cho_solve(cho_factor(known), z[np.ix_(~gone, traits)])

    def _without_neighbours(self, r: int) -> np.ndarray:
        z = self._statistics(r)
        for other, turned in ((self.before[r], True), (self.after[r], False)):
            if other is None or self.kept[other] is None or not self.kept[other].at[0].size:
                continue
            size = int(self.first[other + 1] - self.first[other])
            rows, effects = self.kept[other].total(size, self.traits)
            across = self.reference.across(other if turned else r)
            z = z - (across[rows].T if turned else across[:, rows]) @ effects
        return z

    def _noise(self, r: int) -> np.ndarray:
        C = self.parameters.noise
        return C if self.other_people is None else C + self.held[r] * self.other_people

    def _first(self, r: int) -> estimates.Moments:
        region = self.reference.region(r)
        self._fill(r, region)
        out = estimates.Moments(self.traits)
        out.add(self._directions(region, self._statistics(r)), None, region.values + region.outside, estimates.TRIM)
        return out

    def _fit(self, r: int, small: np.ndarray, neighbours: bool):
        region, p, xp = self.reference.region(r), self.parameters, self.xp
        S = region.vectors * np.sqrt(region.values).astype(np.float32)
        u = self._directions(region, self._without_neighbours(r) if neighbours else self._statistics(r))
        C = self._noise(r)
        D = estimates.noise_of(region.values, region.outside, C, p.small, small)
        start = None if self.kept[r] is None else self.kept[r].start(S, self.traits)
        found = signals.fit(S if xp is np else xp.asarray(S), xp.asarray(u), xp.asarray(D), p.sizes, start=start, xp=xp).on_host()
        self.kept[r] = Kept.of(found)
        if self.other_people is not None:
            self.held[r] = found.total.T @ found.total
        return region, u, C, D, found

    def _learn(self, r: int, small: np.ndarray, neighbours: bool):
        region, u, C, _, found = self._fit(r, small, neighbours)
        x, moments = u - found.total, estimates.Moments(self.traits)
        moments.add(x, found.spread, region.values + region.outside, extra=C - self.parameters.noise)
        own = estimates.regional(x, found.spread, region.values, region.outside, C, self.parameters.small, small)
        return moments, own, found.evidence

    def _estimate(self, r: int, small: np.ndarray, weight: np.ndarray):
        region, u, C, D, found = self._fit(r, small, True)
        p = self.parameters
        own, own_variance = estimates.regional(u - found.total, found.spread, region.values, region.outside, C, p.small, small)
        return estimates.estimate(u, D, found, region.values, region.outside, C, p.small, small, own, own_variance, p.between,
                                  weight, p.small_variance), found.real.sum(axis=0), region.values.size

    # ------------------------------------------------------------ all regions

    def _map(self, pool, job, order):
        return zip(order, pool.map(job, order))

    def fit(self):
        """Learn the parameters, and yield (region, Estimates, signals per trait, directions) of each region."""
        from threadpoolctl import threadpool_limits
        P, say = self.traits, self.log.info if self.log else (lambda text: None)
        with threadpool_limits(1 if self.threads > 1 else None, user_api="blas"), ThreadPoolExecutor(self.threads) as pool:
            moments = estimates.Moments(P)
            for _, part in self._map(pool, self._first, range(self.regions)):
                moments.merge(part)
            directions = int(moments.count[:, 0, 0].sum())
            if directions < FEW_DIRECTIONS and self.log:
                self.log.warn(f"the regions have {directions} directions in all; the noise and the small effects are learned from "
                              "them, and that takes the whole genome")
            C, S, S_variance = moments.line()
            self.parameters = Parameters(C, S, S_variance, signals.start_sizes(P), np.zeros((P, P)))
            small, weight = np.broadcast_to(S, (self.regions, P, P)), np.zeros((self.regions, P, P))
            for number in range(1, MOST_ROUNDS + 1):
                before = self.parameters
                moments, own, own_variance = estimates.Moments(P), *np.zeros((2, self.regions, P, P))
                evidence = []
                for turn in self.turns if number > 1 else [np.arange(self.regions)]:
                    for r, (part, (B, V), found) in self._map(pool, lambda r: self._learn(r, small[r], number > 1), turn):
                        moments.merge(part)
                        own[r], own_variance[r] = B, V
                        evidence.append(found)
                C, S, S_variance = moments.line()
                between, weight, small = estimates.pool(own, own_variance, S)
                sizes = np.stack(list(pool.map(lambda t: _sizes(evidence, before.sizes[:, t], t), range(P))), axis=1)
                self.parameters = Parameters(C, S, S_variance, sizes, between)
                dropped = self._resolve(pool) if number == 1 else 0
                change = np.abs(C - before.noise).max(), _relative(S, before.small)
                say(f"round {number}: noise {_range(np.diag(C))}, {(signals.EFFECTS * (1 - sizes[0])).mean():.2f} strong effects per "
                    f"region and trait" + (f", {dropped} seen from two sides of a border" if dropped else ""))
                if number >= FEWEST_ROUNDS and change[0] < 0.003 and change[1] < 0.02:
                    break
            for turn in self.turns:
                for r, found in self._map(pool, lambda r: self._estimate(r, small[r], weight[r]), turn):
                    yield (int(r), *found)

    def _resolve(self, pool) -> int:
        """Drop the weaker of two effects that are one signal seen from the two sides of a border."""
        borders = [r for r in range(self.regions) if self.after[r] is not None]
        pairs = [pair for _, found in self._map(pool, self._doubles, borders) for pair in found]
        gone = set()
        for stronger, weaker in sorted(pairs, key=lambda p: -p[0][0]):
            (_, r1, l1, t), (_, r2, l2, _) = stronger, weaker
            if (r1, l1, t) not in gone and (r2, l2, t) not in gone:
                gone.add((r2, l2, t))
                self.kept[r2].drop(l2, t)
        return len(gone)

    def _doubles(self, r: int) -> list:
        """((evidence, region, effect, trait) of the stronger one, the same of the weaker one) for the border after region r."""
        sides, after = [], self.after[r]
        for number in (r, after):
            k = self.kept[number]
            names, column = np.unique(np.stack([k.at[0], k.at[2]]), axis=1, return_inverse=True)
            effects = np.zeros((int(self.first[number + 1] - self.first[number]), names.shape[1]), dtype=np.float32)
            effects[k.at[1], column.ravel()] = k.entries[1]
            region = self.reference.region(number)
            fitted = (region.vectors * np.sqrt(region.values).astype(np.float32)).T @ effects
            sides.append((names, effects, np.square(fitted).sum(axis=0), k))
        (n1, b1, q1, k1), (n2, b2, q2, k2) = sides
        if not (n1.size and n2.size):
            return []
        together = b1.T @ (self.reference.across(r) @ b2)
        out = []
        for i, j in zip(*np.nonzero((together ** 2 > SAME_SIGNAL * np.outer(q1, q2)) & (n1[1][:, None] == n2[1][None]))):
            one = (float(k1.evidence[n1[0, i], n1[1, i]]), r, int(n1[0, i]), int(n1[1, i]))
            two = (float(k2.evidence[n2[0, j], n2[1, j]]), after, int(n2[0, j]), int(n2[1, j]))
            out.append((one, two) if one[0] >= two[0] else (two, one))
        return out


def _sizes(evidence: list, weights: np.ndarray, t: int) -> np.ndarray:
    """Learn the sizes of one trait's effects. Regions with more effects than the others count as that many."""
    most = max(e.shape[0] for e in evidence)
    table = np.zeros((len(evidence), most, signals.SIZES.size))
    for k, e in enumerate(evidence):
        table[k, : e.shape[0]] = e[..., t]
    return signals.learn_sizes(table.reshape(-1, signals.SIZES.size), weights)


def _relative(S: np.ndarray, before: np.ndarray) -> float:
    sd = np.sqrt(np.maximum(np.diag(S), 1e-9))
    return float((np.abs(S - before) / np.maximum(np.outer(sd, sd), 1e-6)).max())


def _range(values) -> str:
    low, high = float(np.min(values)), float(np.max(values))
    return f"{low:.3f}" if high - low < 5e-4 else f"{low:.3f} to {high:.3f}"
