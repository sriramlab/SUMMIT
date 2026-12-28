"""The regional model for a whole genome: rounds over the regions of a reference.

Every round fits the strong effects of every region (summit.local.signals), given the noise, the small effects and the sizes of
effects learned in the round before, and learns these again from all regions (summit.local.estimates). LD crosses the borders of
the regions, so the strong effects of the regions in LD with it, which are nearly always the two next to it, are taken out of a
region's statistics first. A round takes turns so that no two regions in LD are fitted at the same time: the regions at even places
of a chromosome go first and those at odd places follow with the new results of the others. The order of the work does not depend
on the number of threads.

The first round has no other regions to go by, and one signal near a border can show on both sides. Of two such effects whose
fitted statistics are correlated across the border the one that explains less is dropped, and the next round, with the other one
taken out, finds it again only if there is evidence for a second effect.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing import get_context
import os
import tempfile

import numpy as np

from . import estimates, signals
from .reference import Reference, Region

FEWEST_ROUNDS, MOST_ROUNDS = 3, 8
CHUNK = 8                                            # regions that go to a worker at once
SAME_SIGNAL = 0.1                                    # squared correlation across a border from which two effects are one signal
KEEP = 0.02                                          # effects less likely than this start anew in the next round
RIDGE = 1e-3                                         # on the LD, when statistics that are missing are filled in
FEW_DIRECTIONS = 20_000
MOST_MISSING = 0.5                                   # share of a region's variants without statistics that leaves a trait out


@dataclass
class Kept:
    """The effects of a region between rounds: the entries (effect, variant, trait) that matter."""
    effects: int
    variants: int
    at: tuple                                        # effect, variant, trait of each entry
    entries: np.ndarray                              # probability, mean, second (3 x entries)
    held: np.ndarray                                 # traits x traits: products of the fitted means

    @classmethod
    def of(cls, s: signals.Signals) -> "Kept":
        real = s.real
        at = np.nonzero((s.probability > signals.SPARSE) & (real[:, None, :] > KEEP))
        total = s.total
        return cls(*s.mean.shape[:2], at, np.stack([s.probability[at], s.mean[at], s.second[at]]), total.T @ total)

    def drop(self, effect: int, trait: int) -> None:
        stay = ~((self.at[0] == effect) & (self.at[2] == trait))
        self.at, self.entries = tuple(a[stay] for a in self.at), self.entries[:, stay]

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
    between: np.ndarray                              # variance of the small effects' covariance between regions


class Work:
    """The work on single regions, in this process or in a worker. z: variants of the reference in order x traits (an array, or the
    file that holds it), NaN where there is no statistic; first: the row at which each region starts; ld_error:
    summit.local.fit.ld_error."""

    def __init__(self, reference: Reference | str, z, first: np.ndarray, ld_error: np.ndarray | None, xp=np) -> None:
        self.reference = reference if isinstance(reference, Reference) else Reference(reference)
        self.z = np.load(z, mmap_mode="r+") if isinstance(z, str) else z
        self.first, self.ld_error, self.xp, self.traits = first, ld_error, xp, self.z.shape[1]

    def _statistics(self, r: int) -> np.ndarray:
        return self.z[self.first[r]: self.first[r + 1]]

    def _directions(self, region: Region, z: np.ndarray) -> np.ndarray:
        return (region.vectors.T @ z).astype(np.float64) / np.sqrt(region.values)[:, None]

    def _fill(self, r: int, region: Region) -> np.ndarray:
        """Statistics that are missing get their expectation given the others (the noise has the LD of the reference). Returns the
        share of each trait's statistics that was missing."""
        z = self._statistics(r)
        absent = np.isnan(z)
        if not absent.any():
            return np.zeros(self.traits)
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
        return absent.mean(axis=0)

    def _without_others(self, r: int, others: list) -> np.ndarray:
        """others: (region, Kept) of the regions in LD with r whose strong effects are taken out."""
        z = self._statistics(r)
        for other, kept in others:
            if kept.at[0].size:
                rows, effects = kept.total(self.traits)
                z = z - (self.reference.across(other, r)[rows].T if other < r else self.reference.across(r, other)[:, rows]) @ effects
        return z

    def first_look(self, regions) -> tuple:
        moments, missing = estimates.Moments(self.traits), []
        for r in regions:
            region = self.reference.region(r)
            missing.append(self._fill(r, region))
            moments.add(self._directions(region, self._statistics(r)), None, region.values, region.outside)
        return moments, missing

    def _fit(self, r: int, p: Parameters, small, kept, others, unsure: bool = False):
        region, xp = self.reference.region(r), self.xp
        S = region.vectors * np.sqrt(region.values).astype(np.float32)
        u = self._directions(region, self._without_others(r, others))
        C = p.noise if self.ld_error is None or kept is None else p.noise + kept.held * self.ld_error
        D = estimates.noise_of(region.values, region.outside, C, p.small, small)
        found = signals.fit(S if xp is np else xp.asarray(S), xp.asarray(u), xp.asarray(D), p.effects,
                            start=None if kept is None else kept.start(S, self.traits), unsure=unsure, xp=xp).on_host()
        return region, u, C, found, estimates.Spent.of(found, S, D)

    def learn(self, p: Parameters, jobs) -> tuple:
        """One round for the regions of `jobs`, each (region, its small effects, Kept, regions in LD with it)."""
        moments, out = estimates.Moments(self.traits), []
        for r, small, *kept in jobs:
            region, u, C, found, spent = self._fit(r, p, small, *kept)
            x = u - found.total
            moments.add(x, spent, region.values, region.outside, C, p.small, extra=C - p.noise)
            own = estimates.regional(x, spent, region.values, region.outside, C, p.small)
            out.append((r, Kept.of(found), own[:2], found.evidence))
        return moments, out

    def estimate(self, p: Parameters, jobs) -> list:
        """The estimates of the regions of `jobs`, each (region, weight of its own small effects, and as in `learn`)."""
        out = []
        for r, weight, small, *kept in jobs:
            region, u, C, found, spent = self._fit(r, p, small, *kept, unsure=True)
            own = estimates.regional(u - found.total, spent, region.values, region.outside, C, p.small)
            e = estimates.estimate(u, found, spent, region.values, region.outside, C, p.small, small, own, p.between, weight,
                                   p.small_variance, self.ld_error)
            out.append((r, Kept.of(found), e, found.real.sum(axis=0), region.values.size))
        return out

    def effects(self, _, traits) -> list:
        """The prior of strong effects of each trait: (prior of the last round, evidence of all regions)."""
        return [prior.learn(evidence) for prior, evidence in traits]

    def doubles(self, _, borders) -> list:
        """The pairs of effects that may be one signal seen from the two sides of a border. borders: (region, Kept, region after it
        in LD with it, Kept). Returns ((what it explains, region, effect, trait) of the stronger one, the same of the weaker one)."""
        out = []
        for r, one, after, two in borders:
            sides = [self._fitted(r, one), self._fitted(after, two)]
            (n1, b1, q1), (n2, b2, q2) = sides
            if not (n1.size and n2.size):
                continue
            together = b1.T @ (self.reference.across(r, after) @ b2)
            same = (together ** 2 > SAME_SIGNAL * np.outer(q1, q2)) & (n1[1][:, None] == n2[1][None])
            for i, j in zip(*np.nonzero(same)):
                a = float(q1[i]), r, int(n1[0, i]), int(n1[1, i])
                b = float(q2[j]), after, int(n2[0, j]), int(n2[1, j])
                out.append((a, b) if a[0] >= b[0] else (b, a))
        return out

    def _fitted(self, r: int, kept: Kept):
        """(effect and trait, mean effects of the variants, variance of the fitted statistics) of every effect of a region."""
        names, column = np.unique(np.stack([kept.at[0], kept.at[2]]), axis=1, return_inverse=True)
        effects = np.zeros((int(self.first[r + 1] - self.first[r]), names.shape[1]), dtype=np.float32)
        effects[kept.at[1], column.ravel()] = kept.entries[1]
        region = self.reference.region(r)
        return names, effects, np.square((region.vectors * np.sqrt(region.values).astype(np.float32)).T @ effects).sum(axis=0)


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
        self.missing = np.zeros((self.regions, self.traits))
        self.kept: list[Kept | None] = [None] * self.regions
        self.parameters: Parameters | None = None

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
                                     initargs=(os.fspath(self.reference.path), file, self.first, self.ld_error)) as pool:
                def run(name, given, jobs, size=CHUNK):
                    waiting = [pool.submit(_do, name, *given, part) for part in chunks(jobs, size)]
                    return (one.result() for one in waiting)
                yield run

    def _job(self, r: int, *own, alone: bool = False) -> tuple:
        return (r, *own, self.kept[r], [] if alone else [(n, self.kept[n]) for n in self.others[r]])

    def fit(self):
        """Learn the parameters, and yield (region, Estimates, signals per trait, directions) of each region."""
        P, say = self.traits, self.log.info if self.log else (lambda text: None)
        with self._workers() as run:
            moments, missing = estimates.Moments(P), []
            for part, absent in run("first_look", (), list(range(self.regions))):
                moments.merge(part)
                missing += absent
            self.missing[:] = missing
            directions = int(moments.count[:, 0, 0].sum())
            if directions < FEW_DIRECTIONS and self.log:
                self.log.warn(f"the regions have {directions} directions in all; the noise and the small effects are learned from "
                              "them, and that takes the whole genome")
            C, S, S_variance = moments.line()
            self.parameters = Parameters(C, S, S_variance, signals.Prior.start(P), np.zeros((P, P)))
            small, weight = np.repeat(S[None], self.regions, axis=0), np.zeros((self.regions, P, P))
            for number in range(1, MOST_ROUNDS + 1):
                before = self.parameters
                moments, own, own_variance = estimates.Moments(P), *np.zeros((2, self.regions, P, P))
                evidence = []
                for turn in self.turns if number > 1 else [list(range(self.regions))]:
                    jobs = [self._job(r, small[r], alone=number == 1) for r in turn]
                    for part, done in run("learn", (before,), jobs):
                        moments.merge(part)
                        for r, self.kept[r], (own[r], own_variance[r]), found in done:
                            evidence.append(found)
                C, S, S_variance = moments.line()
                between, weight, small = estimates.pool(own, own_variance, S)
                each = [(before.effects.of([t]), [e[..., [t]] for e in evidence]) for t in range(P)]
                effects = signals.Prior.join([one for part in run("effects", (None,), each, 1) for one in part])
                self.parameters = Parameters(C, S, S_variance, effects, between)
                dropped = self._resolve(run) if number == 1 else 0
                change = np.abs(C - before.noise).max(), (np.abs(S - before.small) / np.sqrt(np.maximum(S_variance, 1e-300))).max()
                say(f"round {number}: noise {_range(np.diag(C))}, {effects.exists.sum(axis=0).mean():.2f} strong effects per "
                    f"region and trait" + (f", {dropped} seen from two sides of a border" if dropped else ""))
                if number >= FEWEST_ROUNDS and change[0] < 0.003 and change[1] < 0.5:
                    break
            for turn in self.turns:
                jobs = [self._job(r, weight[r], small[r]) for r in turn]
                for done in run("estimate", (self.parameters,), jobs):
                    for r, self.kept[r], *found in done:
                        yield (r, *found)

    def _resolve(self, run) -> int:
        """Drop the weaker of two effects that are one signal seen from the two sides of a border."""
        borders = [(r, self.kept[r], n, self.kept[n]) for r, n in self.pairs]
        pairs = [pair for found in run("doubles", (None,), borders) for pair in found]
        gone = set()
        for stronger, weaker in sorted(pairs, key=lambda p: -p[0][0]):
            (_, r1, l1, t), (_, r2, l2, _) = stronger, weaker
            if (r1, l1, t) not in gone and (r2, l2, t) not in gone:
                gone.add((r2, l2, t))
                self.kept[r2].drop(l2, t)
        return len(gone)


def _range(values) -> str:
    low, high = float(np.min(values)), float(np.max(values))
    return f"{low:.3f}" if high - low < 5e-4 else f"{low:.3f} to {high:.3f}"
