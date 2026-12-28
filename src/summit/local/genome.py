"""The regional model for a whole genome: rounds over the regions of a reference.

Every round fits the strong effects of every region (summit.local.signals), given the noise, the small effects and the sizes of
effects learned in the round before, and learns these again from all regions (summit.local.estimates). LD crosses the borders of
the regions, so the strong effects of the regions in LD with it, which are nearly always the two next to it, are taken out of a
region's statistics first. A round takes turns so that no two regions in LD are fitted at the same time: the regions at even places
of a chromosome go first and those at odd places follow with the new results of the others. The order of the work does not depend
on the number of threads.

The first round has no other regions to go by, and one signal near a border can show on both sides. Effects whose fitted
statistics are correlated across borders are then weighed against each other: the one that explains most stays, and another one stays
if it explains enough beyond those that do (summit.local.borders). When the parameters have settled, the regions whose effects still
move with those of the regions next to them are fitted until they do not.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing import get_context
import os
import tempfile

import numpy as np

from . import borders, estimates, signals
from .reference import Reference, Region

FEWEST_ROUNDS, MOST_ROUNDS = 3, 8
CHUNK = 8                                            # regions that go to a worker at once
MOVED, MOST_PASSES = 0.05, 30                        # squared standard errors by which the effects of a region still move; passes over them
GROWN = 2.0                                          # times the largest statistics around: more than taking out the effects of others gives
KEEP = 0.02                                          # effects less likely than this start anew in the next round
RIDGE = 3e-3                                         # on the LD, when statistics that are missing are filled in (LD is stored in steps)
MADE_UP = 100                                        # sets of statistics that show what filling in does
FEW_DIRECTIONS = 20_000
MOST_MISSING = 0.5                                   # share of a region's variants without statistics that leaves a trait out


@dataclass
class Kept:
    """The effects of a region between rounds: the entries (effect, variant, trait) that matter."""
    effects: int
    variants: int
    at: tuple                                        # effect, variant, trait of each entry
    entries: np.ndarray                              # probability, mean, second (3 x entries)
    strong: tuple                                    # the traits with effects, and the products of what these explain together

    @classmethod
    def of(cls, s: signals.Signals) -> "Kept":
        real = s.real
        at = np.nonzero((s.probability > signals.SPARSE) & (real[:, None, :] > KEEP))
        traits = np.unique(at[2])
        return cls(*s.mean.shape[:2], at, np.stack([s.probability[at], s.mean[at], s.second[at]]),
                   (traits, s.total[:, traits].T @ s.total[:, traits]))

    def scale(self, factors: dict) -> None:
        """factors: {(effect, trait): what its size is multiplied by; 0 drops it}."""
        times = np.ones(self.at[0].size)
        for (effect, trait), factor in factors.items():
            times[(self.at[0] == effect) & (self.at[2] == trait)] = factor
        stay = times != 0.0
        self.at, self.entries = tuple(a[stay] for a in self.at), (self.entries * np.stack([times != 0.0, times, times ** 2]))[:, stay]

    def start(self, S: np.ndarray, traits: int) -> signals.Signals:
        """The effects of each trait, the most likely first: the prior expects them in this order."""
        likely = np.zeros((self.effects, traits))
        np.add.at(likely, (self.at[0], self.at[2]), self.entries[0])
        place = np.argsort(np.argsort(-likely, axis=0, kind="stable"), axis=0, kind="stable")[self.at[0], self.at[2]]
        full = np.zeros((3, self.effects, S.shape[0], traits), dtype=S.dtype)
        full[(slice(None), place, *self.at[1:])] = self.entries
        fitted = np.zeros((self.effects, S.shape[1], traits), dtype=S.dtype)
        for l in np.unique(place):
            fitted[l] = S.T @ full[1, l]
        return signals.Signals(*full, fitted, np.zeros((self.effects, signals.SIZES.size, traits), dtype=S.dtype),
                               np.zeros((S.shape[1], traits), dtype=S.dtype))

    def total(self, traits: int) -> tuple[np.ndarray, np.ndarray]:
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
    effects: signals.Prior                           # of the strong effects
    between: np.ndarray                              # mean square distance of the regions' covariances of small effects from their centre
    laws: estimates.Law | None = None                # of the regions' variances of small effects, one for each trait


class Work:
    """The work on single regions, in this process or in a worker. z: variants of the reference in order x traits (an array, or the
    file that holds it), NaN where there is no statistic; first: the row at which each region starts; ld_error:
    summit.local.fit.ld_error."""

    def __init__(self, reference: Reference, z, first: np.ndarray, ld_error: np.ndarray | None, xp=np) -> None:
        self.reference = reference
        self.z = np.load(z, mmap_mode="r+") if isinstance(z, str) else z
        self.first, self.ld_error, self.xp, self.traits = first, ld_error, xp, self.z.shape[1]

    def _statistics(self, r: int) -> np.ndarray:
        return self.z[self.first[r]: self.first[r + 1]]

    def _directions(self, region: Region, z: np.ndarray) -> np.ndarray:
        return (region.vectors.T @ z).astype(np.float64) / np.sqrt(region.values)[:, None]

    def _filled(self, r: int, region: Region, noise: np.ndarray | None = None) -> tuple:
        """(statistics, traits that miss the same variants, Shares among these groups, share of the statistics that each trait misses).

        Statistics that are missing get their expectation given the others, and with `noise`, the noise covariance C of the traits, a draw
        of the noise that they would have beyond it. The noise of a trait then is what it would be with nothing missing, and the statistics
        that are there do not change. Two traits that miss different variants share less noise than C in directions with small eigenvalues,
        and small effects show less there. Made-up noise and small effects, filled in the same way, give both shares. A trait that misses
        more than MOST_MISSING gets zeros. The second and third result are None when nothing is missing."""
        z = self._statistics(r).copy()
        absent = np.isnan(z)
        if not absent.any():
            return z, None, None, np.zeros(self.traits)
        from scipy.linalg import cholesky, solve_triangular
        rng, R = np.random.default_rng([31, r]), region.matrix().astype(np.float64)
        if noise is not None:
            size, axes = np.linalg.eigh(noise)
            draw = rng.standard_normal(z.shape) @ (axes * np.sqrt(np.maximum(size, 0.0))).T
        groups, which = np.unique(absent, axis=1, return_inverse=True)
        V, root_of = region.vectors.astype(np.float64), np.sqrt(region.values)[:, None]
        made = rng.standard_normal((len(z), MADE_UP))
        along = V.T @ made
        beyond, more = made - V @ along, rng.standard_normal(made.shape)
        plain = np.hstack([V @ (root_of * along) + np.sqrt(region.low) * beyond, V @ (root_of ** 2 * along) + region.low * beyond])
        lost = np.zeros((2, groups.shape[1], region.values.size, MADE_UP))      # of the made-up noise and small effects, by group
        for k, gone in enumerate(groups.T):
            traits = np.flatnonzero(which.ravel() == k)
            if gone.mean() > MOST_MISSING:
                z[:, traits], lost[:, k] = 0.0, np.nan
            elif gone.any():
                root = cholesky(R[np.ix_(~gone, ~gone)] + RIDGE * np.eye(int((~gone).sum())), lower=True)
                half = lambda b: solve_triangular(root, b, lower=True)
                known = half(R[np.ix_(~gone, gone)])
                given = known.T @ half(np.hstack([z[np.ix_(~gone, traits)].astype(np.float64), plain[~gone]]))
                if noise is not None:
                    own = cholesky(R[np.ix_(gone, gone)] - known.T @ known + RIDGE * np.eye(int(gone.sum())), lower=True)
                    given[:, :traits.size] += own @ draw[np.ix_(gone, traits)]
                    given[:, traits.size: traits.size + MADE_UP] += own @ more[gone]
                z[np.ix_(gone, traits)] = given[:, :traits.size]
                less = V[gone].T @ (plain[gone] - given[:, traits.size:])
                lost[:, k] = less[:, :MADE_UP] / root_of, less[:, MADE_UP:] / root_of ** 2
        # with a the made-up part of a direction and l_i what it loses in group i, the mean of (a - l_i)(a - l_j) where that of a a is 1
        shares = [1.0 - np.einsum("kt,ikt->ki", along, l)[:, :, None] / MADE_UP - np.einsum("kt,ikt->ki", along, l)[:, None] / MADE_UP
                  + np.einsum("ikt,jkt->kij", l, l) / MADE_UP for l in lost]
        if noise is not None:                        # each group has the variance 1, so only the distance of two matters
            squares = np.einsum("ikt,jkt->kij", lost[0], lost[0]) / MADE_UP
            own = np.einsum("kii->ki", squares)
            shares[0] = 1.0 - 0.5 * (own[:, :, None] + own[:, None] - 2.0 * squares)
        return z, which.ravel(), estimates.Shares.of(*np.nan_to_num(shares), region.values + region.outside), absent.mean(axis=0)

    def _without_others(self, r: int, others: list) -> tuple[np.ndarray, bool]:
        """others: (region, Kept) of the regions in LD with r whose strong effects are taken out. Statistics can only grow much from this
        when the LD between the regions is not that of one set of people. A trait for which they do keeps its own, and the second
        value is then True."""
        z = own = self._statistics(r)
        for other, kept in others:
            if kept.at[0].size:
                rows, effects = kept.total(self.traits)
                z = z - (self.reference.across(other, r)[rows].T if other < r else self.reference.across(r, other)[:, rows]) @ effects
        if z is own:
            return z, False
        largest = np.max([np.abs(self._statistics(k)).max(axis=0) for k in (r, *(other for other, _ in others))], axis=0)
        grown = np.abs(z).max(axis=0) > GROWN * largest
        return np.where(grown, own, z), bool(grown.any())

    def first_look(self, regions) -> tuple:
        """What the statistics say before any fit, and the share of them that is missing (regions x traits)."""
        moments, missing = estimates.Moments(self.traits), []
        for r in regions:
            region = self.reference.region(r)
            z, which, shares, absent = self._filled(r, region)
            moments.add(self._directions(region, z), None, region.values, region.outside,
                        shares=None if shares is None else shares.among(which), known=absent <= MOST_MISSING)
            missing.append(absent)
        return moments, missing

    def fill_in(self, noise: np.ndarray, regions) -> list:
        """Give the statistics that are missing in these regions a value from here on: (region, groups of traits, Shares), see _filled."""
        out = []
        for r in regions:
            self._statistics(r)[:], *found, _ = self._filled(r, self.reference.region(r), noise)
            out.append((r, *found))
        return out

    def _fit(self, r: int, p: Parameters, small, known, filled, kept, others, unsure: bool = False):
        region, xp = self.reference.region(r), self.xp
        S = region.vectors * np.sqrt(region.values).astype(np.float32)
        z, grown = self._without_others(r, others)
        u = self._directions(region, z)
        start = None if kept is None else kept.start(S, self.traits)
        before = np.zeros_like(u) if kept is None else start.total.astype(np.float64)
        C = p.noise * np.outer(known, known)
        if self.ld_error is not None:                # of the LD within the region, and of that with those whose effects were taken out
            strong = before.T @ before
            for _, other in others:
                strong[np.ix_(other.strong[0], other.strong[0])] += other.strong[1]
            C = C + strong * self.ld_error
        C[~known, ~known] = 1.0
        D = estimates.noise_of(region.values, region.outside, C, p.small, small)
        found = signals.fit(S if xp is np else xp.asarray(S), xp.asarray(u), xp.asarray(D), p.effects, start=start, unsure=unsure,
                            xp=xp).on_host()
        moved = np.inf if grown else float(((found.total - before) ** 2 / D).sum(axis=0).max())
        shares = None if filled is None else filled[1].among(filled[0])
        return region, u, C, found, estimates.Spent.of(found, S, D), moved, shares

    def learn(self, p: Parameters, jobs) -> tuple:
        """One round for the regions of `jobs`, each (region, the variances of its small effects, which traits are known there, what
        `fill_in` gives, Kept, regions in LD with it)."""
        moments, out = estimates.Moments(self.traits), []
        for r, small, known, *more in jobs:
            region, u, C, found, spent, moved, shares = self._fit(r, p, small, known, *more)
            x = u - found.total
            moments.add(x, spent, region.values, region.outside, C, p.small, extra=C - p.noise, shares=shares, known=known)
            own = estimates.regional(x, spent, region.values, region.outside, C, p.small, shares=shares)
            out.append((r, Kept.of(found), moved, own, found.evidence))
        return moments, out

    def settle(self, p: Parameters, jobs) -> list:
        """The effects of the regions of `jobs` (as in `learn`) given those of the others: (region, Kept, how far they moved)."""
        out = []
        for r, *job in jobs:
            _, _, _, found, _, moved, _ = self._fit(r, p, *job)
            out.append((r, Kept.of(found), moved))
        return out

    def estimate(self, p: Parameters, jobs) -> list:
        """The estimates of the regions of `jobs`, each (region, covariance of its small effects, the variance of that, and as in
        `learn`)."""
        out = []
        for r, small, doubt, *job in jobs:
            region, u, C, found, spent, _, shares = self._fit(r, p, *job, unsure=True)
            own = estimates.regional(u - found.total, spent, region.values, region.outside, C, p.small, found.total, shares)
            e = estimates.estimate(u, found, spent, region.values, region.outside, C, p.small, small, doubt, own, p.between, p.laws,
                                   self.ld_error, len(region), shares)
            out.append((r, Kept.of(found), e, found.real.sum(axis=0), region.values.size))
        return out

    def effects(self, _, traits) -> list:
        """The prior of strong effects of each trait: (prior of the last round, evidence of all regions)."""
        return [prior.learn(evidence) for prior, evidence in traits]

    def pool(self, _, pairs) -> list:
        """pairs: (B, V, S) of each pair of traits. (Law, *what it gives for B and V)."""
        laws = [estimates.pool(*pair) for pair in pairs]
        return [(law, *law.given(B, V)) for law, (B, V, _) in zip(laws, pairs)]

    def across_borders(self, p: Parameters, jobs) -> list:
        """What summit.local.borders.weigh needs. jobs: (region, Kept, region after it in LD with it, Kept)."""
        return [found for r, one, after, two in jobs
                for found in borders.compare(self._side(r, one, p), self._side(after, two, p), self.reference.across(r, after))]

    def _side(self, r: int, kept: Kept, p: Parameters) -> borders.Side:
        names, column = np.unique(np.stack([kept.at[0], kept.at[2]]), axis=1, return_inverse=True)
        region = self.reference.region(r)
        parts = np.zeros((3, len(region.vectors), names.shape[1]), dtype=np.float32)
        parts[:, kept.at[1], column.ravel()] = kept.entries
        return borders.Side.of(r, names, *parts, region.vectors * np.sqrt(region.values).astype(np.float32),
                               self._directions(region, self._statistics(r)),
                               estimates.noise_of(region.values, region.outside, p.noise, p.small, np.diag(p.small)))


_WORK: Work | None = None                            # of a worker process


def _open(*arguments) -> None:
    global _WORK
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    _WORK = Work(*arguments)


def _do(name: str, *arguments):
    return getattr(_WORK, name)(*arguments)


class Genome:
    """The model of all regions of a reference for the statistics z (see Work). With more than one thread the regions are shared among
    worker processes; `folder` is where the statistics lie for them while they work."""

    def __init__(self, reference: Reference, z: np.ndarray, *, ld_error: np.ndarray | None = None, threads: int = 1, xp=np,
                 folder: str | None = None, log=None) -> None:
        self.reference, self.z, self.log, self.folder = reference, z, log, folder
        self.first, self.ld_error, self.xp = reference.first_variants(), ld_error, xp
        self.regions, self.traits = len(reference), z.shape[1]
        self.threads = 1 if xp is not np else max(1, min(threads, self.regions // CHUNK + 1))
        self.pairs = [(r, n) for r in range(self.regions) for n in reference.after(r)]
        self.others = [[] for _ in range(self.regions)]
        turn = np.zeros(self.regions, dtype=int)
        for r, n in self.pairs:
            self.others[r].append(n)
            self.others[n].append(r)
        for r in range(self.regions):
            taken = {turn[n] for n in self.others[r] if n < r}
            turn[r] = next(k for k in range(len(taken) + 1) if k not in taken)
        self.turns = [np.flatnonzero(turn == k).tolist() for k in range(turn.max() + 1)]
        self.known = np.ones((self.regions, self.traits), dtype=bool)          # enough of the region has statistics of the trait
        self.filled: list[tuple | None] = [None] * self.regions                # what Work.fill_in gives
        self.kept: list[Kept | None] = [None] * self.regions
        self.parted: list[int] = []                  # regions that are fitted without those around them (see _part)
        self.parameters: Parameters | None = None
        if reference.of_others:
            reference.around()                       # once, and not in every worker

    @contextmanager
    def _workers(self):
        """run(name of a method of Work, first argument or None, jobs, how many at once) -> results of the chunks of jobs, in order."""
        chunks = lambda jobs, size: [jobs[a: a + size] for a in range(0, len(jobs), size)]
        if self.threads == 1:
            from threadpoolctl import threadpool_limits
            work = Work(self.reference, self.z, self.first, self.ld_error, self.xp)
            with threadpool_limits(1 if self.xp is np else None):
                yield lambda name, given, jobs, size=CHUNK: (getattr(work, name)(*given, part) for part in chunks(jobs, size))
            return
        with tempfile.TemporaryDirectory(dir=self.folder, prefix=".summit-local-") as folder:
            file = os.path.join(folder, "statistics.npy")
            np.save(file, self.z)
            with ProcessPoolExecutor(self.threads, mp_context=get_context("spawn"), initializer=_open,
                                     initargs=(self.reference, file, self.first, self.ld_error)) as pool:
                def run(name, given, jobs, size=CHUNK):
                    waiting = [pool.submit(_do, name, *given, part) for part in chunks(jobs, size)]
                    return (one.result() for one in waiting)
                yield run

    def _job(self, r: int, *own, alone: bool = False) -> tuple:
        return (r, *own, self.known[r], self.filled[r], self.kept[r], [] if alone else [(n, self.kept[n]) for n in self.others[r]])

    def fit(self):
        """Learn the parameters, and yield (region, Estimates, signals per trait, directions) of each region."""
        P, R, say = self.traits, self.regions, self.log.info if self.log else (lambda text: None)
        with self._workers() as run:
            moments, missing = estimates.Moments(P), []
            for part, shares in run("first_look", (), list(range(R))):
                moments.merge(part)
                missing += shares
            self.known[:] = np.array(missing) <= MOST_MISSING
            directions = int(moments.count.max(axis=(1, 2)).sum())
            if directions < FEW_DIRECTIONS and self.log:
                self.log.warn(f"the regions have {directions} directions in all; the noise and the small effects are learned from "
                              "them, and that takes the whole genome")
            C, S, S_variance = moments.line()
            for done in run("fill_in", (C,), [r for r in range(R) if missing[r].any()]):
                for r, *self.filled[r] in done:
                    pass
            self.parameters = Parameters(C, S, S_variance, signals.Prior.start(P), np.zeros((P, P)))
            small, moved = np.repeat(np.diag(S)[None], R, axis=0), np.zeros(R)
            for number in range(1, MOST_ROUNDS + 1):
                before = self.parameters
                moments, own, own_variance, evidence = estimates.Moments(P), *np.zeros((2, R, P, P)), [None] * R
                for turn in self.turns if number > 1 else [list(range(R))]:
                    jobs = [self._job(r, small[r], alone=number == 1) for r in turn]
                    for part, done in run("learn", (before,), jobs):
                        moments.merge(part)
                        for r, self.kept[r], moved[r], (own[r], own_variance[r]), evidence[r] in done:
                            pass
                    self._part(turn, moved)
                C, S, S_variance = moments.line()
                pooled = self._pool(run, own, own_variance, S, [(t, t) for t in range(P)])
                small = np.stack([np.maximum(pooled[t, t][1], 0.05 * S[t, t]) for t in range(P)], axis=1)
                each = [(before.effects.of([t]), [evidence[r][..., [t]] for r in np.flatnonzero(self.known[:, t])]) for t in range(P)]
                effects = signals.Prior.join([one for part in run("effects", (None,), each, 1) for one in part])
                self.parameters = Parameters(C, S, S_variance, effects, before.between)
                seen_twice = self._weigh_borders(run) if number == 1 else 0
                change = np.abs(C - before.noise).max(), (np.abs(S - before.small) / np.sqrt(np.maximum(S_variance, 1e-300))).max()
                say(f"round {number}: noise {_range(np.diag(C))}, {effects.exists.sum(axis=0).mean():.2f} strong effects per "
                    f"region and trait" + (f", {seen_twice} seen from two sides of a border" if seen_twice else ""))
                if number >= FEWEST_ROUNDS and change[0] < 0.003 and change[1] < 0.5:
                    break
            self._settle(run, small, moved)
            together, doubt, between = np.empty((R, P, P)), np.empty((R, P, P)), np.empty((P, P))
            pooled = self._pool(run, own, own_variance, S, list(zip(*np.triu_indices(P))))
            for (i, j), (law, value, variance, weight) in pooled.items():
                together[:, i, j] = together[:, j, i] = value
                doubt[:, i, j] = doubt[:, j, i] = variance + (1.0 - weight) ** 2 * S_variance[i, j]
                between[i, j] = between[j, i] = law.spread
            self.parameters.between, self.parameters.laws = between, estimates.Law.join([pooled[t, t][0] for t in range(P)])
            for turn in self.turns:
                jobs = [self._job(r, together[r], doubt[r], small[r]) for r in turn]
                for done in run("estimate", (self.parameters,), jobs):
                    for r, self.kept[r], *found in done:
                        yield (r, *found)

    def _pool(self, run, own, own_variance, S, pairs) -> dict:
        """{pair of traits: (Law, value, variance and weight of each region)}. A region where one of the two is not known has the
        centre of the others."""
        known = [self.known[:, i] & self.known[:, j] for i, j in pairs]
        jobs = [(own[at, i, j], own_variance[at, i, j], S[i, j]) for at, (i, j) in zip(known, pairs)]
        out = {}
        for at, (i, j), (law, *found) in zip(known, pairs, (one for part in run("pool", (None,), jobs) for one in part)):
            whole = [np.full(self.regions, law.centre), np.full(self.regions, law.spread), np.zeros(self.regions)]
            for a, b in zip(whole, found):
                a[at] = b
            out[i, j] = law, *whole
        return out

    def _weigh_borders(self, run) -> int:
        """Effects that show on both sides of a border: keep what the data of both sides together support. Returns how many go."""
        jobs = [(r, self.kept[r], n, self.kept[n]) for r, n in self.pairs]
        found = [one for part in run("across_borders", (self.parameters,), jobs) for one in part]
        changes = borders.weigh(found, self.parameters.effects)
        for r, factors in changes.items():
            self.kept[r].scale(factors)
        return sum(factor == 0.0 for factors in changes.values() for factor in factors.values())

    def _part(self, regions, moved) -> None:
        """Those of the `regions` whose statistics grew as the effects of the others were taken out start anew without the others, and
        the others without them: the effects of such regions can build each other up without end."""
        for r in regions:
            if np.isinf(moved[r]):
                for n in self.others[r]:
                    self.others[n].remove(r)
                    moved[n] = max(moved[n], 1.0)
                self.others[r], self.kept[r], moved[r] = [], None, 1.0
                self.parted.append(r)

    def _settle(self, run, small, moved) -> None:
        """Go on with the regions in LD with others whose effects still move."""
        for _ in range(MOST_PASSES):
            active = {n for r in np.flatnonzero(moved > MOVED) for n in (r, *self.others[r]) if self.others[n]}
            if not active:
                break
            moved[:] = 0.0
            for turn in self.turns:
                for done in run("settle", (self.parameters,), [self._job(r, small[r]) for r in turn if r in active]):
                    for r, self.kept[r], moved[r] in done:
                        pass
                self._part(turn, moved)
        else:
            self._warn(np.flatnonzero(moved > MOVED), f"the strong effects still changed after {MOST_PASSES} passes over the regions")
        self._warn(self.parted, "the LD with the regions around does not fit the LD within them, so the strong effects were fitted without "
                                "those of the others, and one near a border can count in two regions:")

    def _warn(self, regions, text: str) -> None:
        if len(regions) and self.log:
            names = self.reference.regions.REGION.iloc[sorted(regions)]
            self.log.warn(f"{text} {', '.join(names[:10])}{f' and {len(names) - 10} more' if len(names) > 10 else ''}")


def _range(values) -> str:
    low, high = float(np.min(values)), float(np.max(values))
    return f"{low:.3f}" if high - low < 5e-4 else f"{low:.3f} to {high:.3f}"
