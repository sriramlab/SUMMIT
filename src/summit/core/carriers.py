"""The carriers of rare variants: for each variant, the people who have its minor allele. A few people per variant take the
place of a genotype for everyone, in the file (a .pgen stores rare variants this way) as in memory."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from .. import gwascore


@dataclass
class Carriers:
    """Carriers of `variants` among the people analysed. A variant that is too frequent, or that nobody carries, has none."""
    variants: np.ndarray            # their positions in the list of variants
    ptr: np.ndarray                 # variant j has the entries ptr[j] to ptr[j + 1] of the next two
    people: np.ndarray              # positions of the people analysed, increasing
    copies: np.ndarray              # of the minor allele
    called: np.ndarray              # people with a call
    minor: np.ndarray               # copies of the minor allele in all
    a2: np.ndarray                  # True where the minor allele is A2

    @property
    def frequency(self) -> np.ndarray:
        return self.minor / np.maximum(2.0 * self.called, 1.0)


def read_carriers(genotypes, people: np.ndarray, variants: np.ndarray, max_frequency: float, threads: int = 1) -> Carriers:
    """`genotypes` is a reader of summit.core.genotype, `people` the rows of its people that are analysed, in the order of
    the analysis, and `max_frequency` the largest frequency of the minor allele, among them, with which carriers are kept. No
    call counts as no copy, and the frequency is that among the calls."""
    position = np.full(genotypes.n_samples, -1, np.int32)
    position[people] = np.arange(len(people), dtype=np.int32)
    out = _Lists(len(variants), len(people), max_frequency)
    size = 2048

    def piece(part: int, first: int) -> None:
        stop, dense, stored, who, copies, allele = min(first + size, len(variants)), [], [], [], [], []
        for j in range(first, stop):
            found = genotypes.carriers(int(variants[j]), part)
            if found is None:
                dense.append(j)
            else:
                stored.append(j)
                who.append(found[0])
                copies.append(found[1])
                allele.append(found[2])
        if stored:
            out.add(np.array(stored), position, who, copies, np.array(allele))
        # the others are decoded for everyone
        for run in np.split(np.array(dense, np.int64), np.flatnonzero(np.diff(variants[dense]) > 8) + 1 if dense else []):
            for a in range(0, len(run), 64):
                _decode(genotypes, people, variants, run[a:a + 64], out, part)

    starts = range(0, len(variants), size)
    if threads <= 1 or len(starts) < 2:
        for first in starts:
            piece(0, first)
    else:
        free = list(range(threads))
        with ThreadPoolExecutor(threads) as pool:
            def one(first):
                part = free.pop()
                try:
                    piece(part, first)
                finally:
                    free.append(part)
            list(pool.map(one, starts))
    return out.joined(np.asarray(variants))


def _decode(genotypes, people, variants, rows, out, part) -> None:
    """Carriers of the variants `rows`, close to each other in the file, from their packed genotypes."""
    lo, hi = int(variants[rows[0]]), int(variants[rows[-1]]) + 1
    packed = np.empty((hi - lo, genotypes.bytes_per_variant), np.uint8)
    genotypes.read_into(packed, lo, part)
    packed = np.ascontiguousarray(packed[variants[rows] - lo])
    byte, shift = (people >> 2).astype(np.uint32), ((people & 3) << 1).astype(np.uint8)
    counts, flip = np.empty((len(rows), 1, 4), np.int32), np.empty(len(rows), np.uint8)
    gwascore.count_block(packed, byte, shift, np.array([0, len(people)], np.int32), counts, flip, 1)
    called, het, two, missing = counts[:, 0].T.astype(np.int64)
    two = np.where(flip, called - het - two, two)
    rare = het + 2 * two <= out.most * 2 * called
    ptr = np.r_[0, np.cumsum(np.where(rare, het + two, 0))].astype(np.int64)
    who, copies = np.empty(ptr[-1], np.int32), np.empty(ptr[-1], np.uint8)
    no_call = np.r_[0, np.cumsum(missing)].astype(np.int64)
    gwascore.fill_block(packed, byte, shift, flip, np.full(len(rows), -1, np.int32), np.empty((0, len(people)), np.float32),
                        ptr, who, copies, no_call, np.empty(no_call[-1], np.int32), 1)
    out.keep(rows, called, het + 2 * two, flip, np.diff(ptr), who, copies)


class _Lists:
    """What the threads found, a piece for each range of variants."""

    def __init__(self, count: int, n: int, most: float) -> None:
        self.n, self.most, self.pieces = n, most, []
        self.called, self.minor, self.a2 = np.zeros(count, np.int64), np.zeros(count, np.int64), np.zeros(count, bool)

    def keep(self, rows, called, minor, a2, lengths, people, copies) -> None:
        self.called[rows], self.minor[rows], self.a2[rows] = called, minor, a2
        self.pieces.append((rows, lengths, people, copies))

    def add(self, rows, position, people, copies, allele) -> None:
        """Variants of which the file gives the people with a copy of `allele` (0 for A1) and their copies, negative for no
        call. `position` gives the place of these people in the analysis, or -1."""
        m = len(rows)
        k = np.repeat(np.arange(m), [len(p) for p in people])
        who, copies = position[np.concatenate(people)], np.concatenate(copies)
        known = who >= 0
        k, who, copies = k[known], who[known], copies[known]
        called = self.n - np.bincount(k[copies < 0], minlength=m)
        total = np.bincount(k[copies > 0], copies[copies > 0], m).astype(np.int64)
        swapped = total > called                                             # the other allele is the minor one
        minor = np.where(swapped, 2 * called - total, total)
        rare = minor <= self.most * 2 * called
        have = (copies > 0) & (rare & ~swapped)[k]
        found = [(k[have], who[have], copies[have].astype(np.uint8))]
        for v in np.flatnonzero(swapped & rare):
            count, mine = np.full(self.n, 2, np.int8), k == v
            count[who[mine]] = np.where(copies[mine] < 0, 0, 2 - copies[mine])
            other = np.flatnonzero(count)
            found.append((np.full(other.size, v), other, count[other].astype(np.uint8)))
        k, who, copies = (np.concatenate(x) for x in zip(*found))
        order = np.lexsort((who, k))
        self.keep(rows, called, minor, (allele == 1) != swapped, np.bincount(k, minlength=m), who[order].astype(np.int32),
                  copies[order])

    def joined(self, variants) -> Carriers:
        lengths = np.zeros(len(variants), np.int64)
        for rows, size, _, _ in self.pieces:
            lengths[rows] = size
        ptr = np.r_[0, np.cumsum(lengths)].astype(np.int64)
        people, copies = np.empty(ptr[-1], np.int32), np.empty(ptr[-1], np.uint8)
        for rows, size, who, count in self.pieces:
            to = np.repeat(ptr[rows] - np.r_[0, np.cumsum(size)[:-1]], size) + np.arange(len(who))
            people[to], copies[to] = who, count
        return Carriers(variants, ptr, people, copies, self.called, self.minor, self.a2)
