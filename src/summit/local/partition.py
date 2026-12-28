"""Regions that cut a chromosome where the LD across the cut is small.

The LD across a cut is the sum of r^2 over the pairs of variants on its two sides, less what unlinked variants have by chance.
Pairs more than MAX_SPAN base pairs apart count where they have LD that chance cannot explain, as around the centromeres. The sum
comes from every variant and at most PEOPLE people: a sum over that many pairs needs no more. The length of a region leaves out
most of any long stretch without variants, so that a region can go across it. The cuts minimize, by dynamic programming,

    sum over cuts of (LD across the cut) / (its median over all places) + SPREAD * sum over regions of (length / target)^2,

with every region between SMALLEST and LARGEST times the target length and no region of more than MOST_VARIANTS variants. Without the second term the longest regions always win.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

PEOPLE = 10_000
MAX_SPAN = 2_000_000
SMALLEST, LARGEST, SPREAD = 0.4, 10.0, 0.5           # SPREAD alone keeps regions short where the LD allows it
EMPTY = 0.05                                         # most that a gap between two variants adds to the length, per target
FAR, CHANCE = 0.01, 20.0                             # r^2 of a pair of distant variants that counts as LD (see `linked`)
FEWEST_VARIANTS, MOST_VARIANTS = 20, 20_000          # of a region; its eigenvectors take time with the cube of their number
PLACES = 400                                         # candidate cuts per target length
TARGET = 1_000_000


def subset(cohort, people: int = PEOPLE):
    """The cohort with evenly spaced people."""
    if cohort.rows.size <= people:
        return cohort
    return replace(cohort, rows=cohort.rows[np.linspace(0, cohort.rows.size - 1, people).astype(np.int64)])


def linked(R: np.ndarray, first, second, people: int) -> np.ndarray:
    """The pairs of distant variants that are in LD, from their correlations R in some `people` (first, second: LoadedVariants of the
    rows and columns): r^2 is above FAR, and chance gives such a correlation less than once in e^CHANCE pairs.

    For common variants the latter means r^2 > 2 CHANCE / people. Rare ones correlate as soon as two people happen to carry both.
    By Bennett's inequality for the sum over people of the products of the two counts, which has the variance V and mostly steps
    of 1, a deviation t has a probability of at most exp(-V h(t / V)), h(u) = (1 + u) log(1 + u) - u. Very rare variants with carriers of
    two copies have larger steps, and a few more pairs of them pass than should; to keep LD that is due to chance does no harm."""
    out = np.square(R) > FAR
    i, j = np.nonzero(out)
    spread = [(v.MAC * (1.0 - v.MAC / (2.0 * v.CALLED))).to_numpy(np.float64) for v in (first.variants, second.variants)]
    product = spread[0][i] * spread[1][j]
    u = np.abs(R[i, j]) * people / np.sqrt(product)
    out[i, j] = product / people * ((1.0 + u) * np.log1p(u) - u) > CHANCE
    return out


def across(reader, positions: np.ndarray, bp: np.ndarray, *, width: int | None = None, span: int = MAX_SPAN) -> np.ndarray:
    """LD across the cut before each of the variants (0 for the first). width: variants of a tile, by default as many as a span has."""
    if width is None:
        width = int(np.clip(np.median(np.searchsorted(bp, bp + span) - np.arange(bp.size)), 256, 2048))
    step = np.zeros(positions.size + 1)              # what entering a variant adds to the sum
    free = 1.0 / (reader.n - reader.c - 1)
    held = {}
    tiles = [np.arange(a, min(positions.size, a + width)) for a in range(0, positions.size, width)]
    lookup = {row: k for k, row in enumerate(positions)}

    def load(k):
        if k not in held:
            found = reader.load(positions[tiles[k]])
            held[k] = found, np.array([lookup[row] for row in found.positions], dtype=np.int64)
        return held[k]

    for i in range(len(tiles)):
        for k in [k for k in held if k < i]:
            del held[k]
        first, here = load(i)
        going = True                                 # LD between the first tile and the one before still reaches beyond the span
        for k in range(i, len(tiles)):
            if bp[tiles[k][0]] - bp[tiles[i][-1]] > span and not going:
                break
            second, there = load(k)
            if not len(first) or not len(second):
                continue
            R = reader.correlation(first) if k == i else reader.correlation(first, second)
            square = np.square(R, dtype=np.float64)
            distant = (bp[there][None] - bp[here][:, None]) > span
            true = linked(R, first, second, reader.n) if distant.any() else distant
            going = bool((distant & true).any()) if distant.any() else True
            square -= (1.0 - square) * free
            square[distant & ~true] = 0.0
            if k == i:
                square = np.triu(square, 1)
            np.add.at(step, here + 1, square.sum(axis=1))        # the pair counts from just after the first ...
            np.add.at(step, there + 1, -square.sum(axis=0))      # ... up to and with the cut before the second
    return np.maximum(np.cumsum(step)[:-1], 0.0)


def cut(bp: np.ndarray, crossing: np.ndarray, target: int = TARGET) -> np.ndarray:
    """Indices of the first variant of each region."""
    bp = np.cumsum(np.r_[0, np.minimum(np.diff(bp), int(EMPTY * target))])
    length = float(bp[-1]) + 1.0
    if length <= target * SMALLEST * 2 or bp.size < 2 * FEWEST_VARIANTS:
        return np.array([0])
    # the best place in every small stretch of the chromosome is a candidate; two variants at one position stay together
    stretch = ((bp - bp[0]) / (target / PLACES)).astype(np.int64)
    allowed = np.flatnonzero(np.r_[False, np.diff(bp) > 0])
    order = allowed[np.lexsort((crossing[allowed], stretch[allowed]))]
    places = np.sort(order[np.r_[True, np.diff(stretch[order]) > 0]])
    places = np.r_[0, places, bp.size]
    where = np.r_[bp[0], bp[places[1:-1]], bp[-1] + 1].astype(np.float64)
    price = np.r_[0.0, crossing[places[1:-1]] / max(float(np.median(crossing[allowed])), 1e-12), 0.0]
    best, back = np.full(places.size, np.inf), np.zeros(places.size, dtype=np.int64)
    best[0] = 0.0
    for limit, most in ((LARGEST, MOST_VARIANTS), (np.inf, np.inf)):                   # few variants can make LARGEST impossible
        for j in range(1, places.size):
            size = where[j] - where[:j]
            number = places[j] - places[:j]
            ok = (size >= SMALLEST * target) & (size <= limit * target) & (number >= FEWEST_VARIANTS) & (number <= most)
            value = np.where(ok, best[:j] + SPREAD * (size / target) ** 2, np.inf)
            back[j] = int(np.argmin(value))
            best[j] = value[back[j]] + price[j]
        if np.isfinite(best[-1]):
            break
    if not np.isfinite(best[-1]):
        return np.array([0])
    cuts, j = [], places.size - 1
    while j > 0:
        j = back[j]
        cuts.append(places[j])
    return np.array(cuts[::-1])


def regions(reader, bim: pd.DataFrame, *, target: int = TARGET, chromosomes=None, log=None) -> pd.DataFrame:
    """CHR START END REGION and ACROSS, the LD across the start of each region (its share of the chromosome's median)."""
    rows, names = [], bim.CHR.astype(str).to_numpy()
    for name in dict.fromkeys(names) if chromosomes is None else chromosomes:
        here = np.flatnonzero(names == name)
        bp = bim.POS.to_numpy(np.int64)[here]
        crossing = across(reader, here, bp)
        first = cut(bp, crossing, target)
        middle = max(float(np.median(crossing[1:])), 1e-12) if bp.size > 1 else 1.0
        last = np.r_[first[1:], bp.size] - 1
        for a, b in zip(first, last):
            rows.append([name, int(bp[a]), int(bp[b]), str(len(rows) + 1), float(crossing[a] / middle)])
        if log:
            log.info(f"chromosome {name}: {first.size} regions of {bp.size} variants, at most {(last - first).max() + 1} in one; the LD "
                     "across the borders is "
                     f"{np.mean(crossing[first[1:]]) / middle if first.size > 1 else 0:.2f} of its median over all places")
    return pd.DataFrame(rows, columns=["CHR", "START", "END", "REGION", "ACROSS"])
