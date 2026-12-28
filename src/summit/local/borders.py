"""Strong effects that show on both sides of a border between regions.

Before the regions know of each other, a signal near a border has an effect in its own region and, through the LD across the border,
one in the other region as well. Two real signals in LD, one on each side, look much the same. The data of both sides
together tell the two cases apart: with the fitted statistics of the effects as directions in one space, the statistics of each side
give the projection on its own directions, and what an effect explains beyond the others is a chi-square statistic with one
degree of freedom. The effects in LD across a border are taken in one by one, the one that explains most first, and one in LD with
those taken already stays if its odds, from the prior of a further effect and the sizes learned for the trait, are above 1. The sizes
of all that stay are then those of the joint fit. The other effects of the regions stay as they are.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import signals

SAME_SIGNAL = 0.1                                    # squared correlation across a border from which two effects may be one signal
RIDGE = 1e-6


@dataclass
class Side:
    """The effects of one region."""
    region: int
    names: np.ndarray                                # (effect, trait) x effects
    effects: np.ndarray                              # variants x effects: posterior means
    fitted: np.ndarray                               # directions x effects
    noise: np.ndarray                                # variance of the statistic along each fitted direction
    place: np.ndarray                                # log share of the region's variants that the effect may be at
    likely: np.ndarray                               # whether the effect is more likely to exist than not

    @classmethod
    def of(cls, region: int, names, chance, effects, fitted, D) -> "Side":
        """chance, effects: variants x effects; fitted: directions x effects; D: directions x traits."""
        square = np.square(fitted, dtype=np.float64)
        noise = (square * D[:, names[1]]).sum(axis=0) / np.maximum(square.sum(axis=0), 1e-300)
        places = np.square(chance.sum(axis=0, dtype=np.float64)) / np.maximum(np.square(chance, dtype=np.float64).sum(axis=0), 1e-300)
        return cls(region, names, effects, fitted, noise, np.log(places / len(chance)), chance.sum(axis=0) > 0.5)


@dataclass
class Contact:
    """The effects of one trait in two regions of which some may be the same signal."""
    trait: int
    regions: tuple[int, int]
    numbers: tuple[np.ndarray, np.ndarray]           # of the effects within their regions
    products: np.ndarray                             # of the fitted statistics, both regions' effects x both regions' effects
    noise: np.ndarray
    place: np.ndarray
    likely: np.ndarray
    doubtful: np.ndarray                             # which effects are in LD with one of the other region


def compare(one: Side, two: Side, across: np.ndarray) -> list[Contact]:
    """across: LD between the variants of the two regions."""
    out = []
    if not (one.names.size and two.names.size):
        return out
    size = [np.square(side.fitted, dtype=np.float64).sum(axis=0) for side in (one, two)]
    cross = (one.effects.T @ (across @ two.effects)).astype(np.float64)
    same = (cross ** 2 > SAME_SIGNAL * np.outer(*size)) & (one.names[1][:, None] == two.names[1][None])
    for trait in np.unique(one.names[1][same.any(axis=1)]):
        a, b = (np.flatnonzero(side.names[1] == trait) for side in (one, two))
        within = [side.fitted[:, at].astype(np.float64).T @ side.fitted[:, at] for side, at in ((one, a), (two, b))]
        mixed = cross[np.ix_(a, b)]
        out.append(Contact(int(trait), (one.region, two.region), (one.names[0, a], two.names[0, b]),
                           np.block([[within[0], mixed], [mixed.T, within[1]]]), np.r_[one.noise[a], two.noise[b]],
                           np.r_[one.place[a], two.place[b]], np.r_[one.likely[a], two.likely[b]],
                           np.r_[same[np.ix_(a, b)].any(axis=1), same[np.ix_(a, b)].any(axis=0)]))
    return out


def weigh(contacts: list[Contact], prior: signals.Prior) -> dict:
    """{region: {(effect, trait): factor for its size, 0 if it goes}} for the effects of regions that are in contact."""
    out: dict = {}
    for trait in {c.trait for c in contacts}:
        waiting = [c for c in contacts if c.trait == trait]
        while waiting:
            group, regions = [waiting.pop()], None
            while regions != (regions := {r for c in group for r in c.regions}):
                group += [c for c in waiting if set(c.regions) & regions]
                waiting = [c for c in waiting if not set(c.regions) & regions]
            for (region, effect), factor in _group(group, prior.exists[:, trait], prior.sizes[:, trait]).items():
                out.setdefault(region, {})[effect, trait] = factor
    return out


def _group(contacts: list[Contact], exists: np.ndarray, sizes: np.ndarray) -> dict:
    names = sorted({(r, int(l)) for c in contacts for r, numbers in zip(c.regions, c.numbers) for l in numbers})
    place = {name: k for k, name in enumerate(names)}
    G = np.zeros((len(names),) * 2)
    noise, prior = np.ones(len(names)), np.zeros(len(names))
    doubtful, likely = np.zeros((2, len(names)), dtype=bool)
    for c in contacts:
        at = np.array([place[r, int(l)] for r, numbers in zip(c.regions, c.numbers) for l in numbers])
        G[np.ix_(at, at)], noise[at], prior[at], likely[at] = c.products, c.noise, c.place, c.likely
        doubtful[at] |= c.doubtful
    region = np.array([r for r, _ in names])
    out = {names[i]: 0.0 for i in np.flatnonzero(doubtful)}      # one that is not likely starts anew without its neighbours
    open_, stay = list(np.flatnonzero(doubtful & likely)), []
    length = np.sqrt(np.maximum(np.diag(G), 1e-300))
    same = (region[:, None] == region[None]) & (doubtful & likely)[None]
    y = np.where(same, G, 0.0).sum(axis=1) / length  # the region's statistic along each effect, less the effects that are not in doubt
    U = G / np.outer(length, length)
    U[np.diag_indices(len(U))] = 1.0 + RIDGE
    certain = region[~doubtful & likely]
    while open_:
        known = np.linalg.solve(U[np.ix_(stay, stay)], np.c_[y[stay], U[np.ix_(stay, open_)]]) if stay else np.zeros((0, len(open_) + 1))
        left = 1.0 - (U[np.ix_(stay, open_)] * known[:, 1:]).sum(axis=0)                # share of its direction that is its own
        gain = np.square(y[open_] - U[np.ix_(open_, stay)] @ known[:, 0]) / np.maximum(left, RIDGE) / noise[open_]
        k = int(np.argmax(gain))
        i = open_.pop(k)
        if left[k] < 1.0 - SAME_SIGNAL:
            number = min(int(np.sum(certain == region[i]) + np.sum(region[stay] == region[i])), signals.EFFECTS - 1)
            size = signals.SIZES * max(left[k], 0.0) / noise[i]
            value = np.log(sizes) - 0.5 * np.log1p(size) + 0.5 * gain[k] * size / (1.0 + size)
            odds = np.log(exists[number]) - np.log1p(-exists[number]) + prior[i] + np.logaddexp.reduce(value)
            if odds < 0.0:
                continue
        stay.append(i)
    if stay:
        joint = np.linalg.solve(U[np.ix_(stay, stay)], y[stay]) / length[stay]
        out.update({names[i]: float(b) for i, b in zip(stay, joint)})
    return out
