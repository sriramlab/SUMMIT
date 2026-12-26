"""The related people of a sample, found from its genotypes: `summit relatives find`, `--pairs auto`, and the look at some of the people
that a command takes when no table of relatives is given.

The kinship of two people is that of PC-Relate (Conomos et al. 2016): the correlation of what is left of their genotypes after those
expected from their ancestry, which is a linear function of principal components (`_ancestry`). In a sample of one ancestry this is the
usual genomic relationship. For two unrelated people its variance is 1 / (4 M) with M independent variants. Hence

- with n people the smallest kinship that chance does not reach among the n (n - 1) / 2 pairs is known (`Common.least`), and
- a pair can be left as soon as the variants seen so far put it three standard deviations below the kinship asked for.

A few people of an ancestry that the components do not describe look related to each other. KING-robust (Manichaikul et al. 2010), which
compares two people with each other only, does not mistake them, but overstates the kinship of people whose parents differ in ancestry.
A pair is therefore listed only when its KING-robust kinship is not far below (`Common.pairs`).

The variants, one common autosomal variant from each of many equal stretches of the genome, only serve to find the pairs. No analysis
leaves out a variant because of them. See src/native/kinship.inc.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import gcd
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import linalg
from scipy.stats import norm

from . import genotype
from .io import atomic_path
from .log import RunLog
from .runtime import allowed_cpus
from .tables import keep_mask, read_keep

CHUNK = 2048                            # variants that the search takes at a time (64 kKinWords of kinship.inc)
CHUNKS = 16                             # of the search, 32,768 variants
FEWEST = 256                            # variants without which nothing is said
LEAST_MAF, MOST_MISSING = 0.1, 0.05     # of a variant used. Such a variant is never stored as a list of carriers in a .pgen
THIRD = 2.0 ** -4.5                     # the kinship between the third and the fourth degree
SECOND = 2.0 ** -3.5                    # and between the second and the third
BATCH = 1024                            # variants read at a time
NEAR = 20                               # variants on either side whose linkage disequilibrium is counted
SAMPLE = 2000                           # people whose principal components are taken
MOST_COMPONENTS = 16
SOME, SOME_CHUNKS = 1000, 2             # people and chunks of a look,
LOOK = 4 * SOME_CHUNKS * CHUNK          # and the variants read for it at most
SHARED = 0.001                          # the sum of a person's squared relatednesses with the others, on average, above which it warns:
                                        # at most the share by which squared statistics are too large, and then h2 is too large by about
                                        # sqrt(M / 2) h2 times this in standard errors, 0.16 h2 for M = 50,000 independent variants


@dataclass(frozen=True)
class Common:
    """Common variants of the people at `rows`, as the planes of bits of kinship.inc."""
    planes: np.ndarray                  # chunks x people x 2 x words
    missing: np.ndarray                 # chunks x people x words
    square: np.ndarray                  # chunks x people: the sum of the squares of the genotypes, -1, 0 or 1
    chosen: np.ndarray                  # the variants, by their place in the files
    read: int                           # variants read to find them
    chromosomes: int
    independent: float                  # as many independent variants of one frequency would give the same precision

    @property
    def people(self) -> int:
        return self.planes.shape[1]

    def deviation(self, chunks: int) -> float:
        """The standard deviation of the kinship of two unrelated people from the first chunks."""
        return float(0.5 / np.sqrt(self.independent * min(1.0, chunks * CHUNK / self.chosen.size)))

    def least(self, wanted: float, pairs: float) -> float:
        """The smallest kinship to list: `wanted`, or what one in ten samples of unrelated people would reach in one of its pairs."""
        return max(wanted, float(norm.isf(0.1 / max(pairs, 1.0))) * self.deviation(len(self.planes)))

    def values(self, chunk: int, rows: np.ndarray, threads: int) -> np.ndarray:
        """The genotypes of the people at `rows`, less one, with 0 for a missing call: people x CHUNK."""
        from .. import gwascore
        out = np.empty((len(rows), CHUNK), np.float32)
        gwascore.kinship_values(self.planes[chunk], np.asarray(rows, np.int64), out, threads)
        return out

    def blocks(self, threads: int, people: int = 8192):
        """(chunk, first person, genotypes) of everyone, chunk by chunk."""
        for c in range(len(self.planes)):
            for start in range(0, self.people, people):
                yield c, start, self.values(c, np.arange(start, min(self.people, start + people)), threads)


class Search:
    """The common variants with the genotypes expected of each person, ready to compare pairs of people."""

    def __init__(self, common: Common, threads: int) -> None:
        self.common, self.threads = common, threads
        q = _ancestry(common, threads)
        self.components, chunks, n = q.shape[1] - 1, len(common.planes), common.people
        width = -(-q.shape[1] // 8) * 8
        self.ancestry = np.zeros((n, width), np.float32)
        self.ancestry[:, : q.shape[1]] = q
        q = self.ancestry.astype(np.float64)[:, : q.shape[1]]
        inverse, k = np.linalg.inv(q.T @ q), q.shape[1]
        self.inverse = inverse
        self.effect = np.zeros((chunks * CHUNK, width), np.float32)
        product = np.zeros((k, chunks * CHUNK))
        for c, start, x in common.blocks(threads):
            product[:, c * CHUNK: (c + 1) * CHUNK] += self.ancestry[start: start + len(x), :k].T @ x
        self.effect[:, :k] = (inverse @ product).T
        # after 1, 2, 4, ... chunks: u = B'x - B'B q / 2, S and w of kinship.inc
        self.end = np.unique(np.r_[2 ** np.arange(int(np.log2(chunks)) + 1), chunks]).astype(np.int64)
        self.toward = np.zeros((self.end.size, n, width), np.float32)
        self.norm = np.zeros((self.end.size, n), np.float32)
        self.square = np.cumsum(common.square, axis=0, dtype=np.int32)[self.end - 1]
        total, gram, done = np.zeros((n, k), np.float32), np.zeros((k, k)), 0
        for t, end in enumerate(self.end):
            for c in range(done, end):
                b = self.effect[c * CHUNK: (c + 1) * CHUNK, :k]
                gram += b.T.astype(np.float64) @ b
                for start in range(0, n, 8192):
                    stop = min(n, start + 8192)
                    total[start:stop] += common.values(c, np.arange(start, stop), threads) @ b
            half = q @ gram
            self.toward[t, :, :k] = total - 0.5 * half
            self.norm[t] = np.sqrt(np.maximum(min(end * CHUNK, common.chosen.size) - np.einsum("ij,ij->i", half, q), 1.0))
            done = end

    def pairs(self, least: float, first: int, stop: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(a, b, kinship) of the related pairs a < b with a in first..stop-1. KING-robust, whose standard deviation is sqrt(3) times as
        large, has to give at least half of `least`, or less where chance alone could take a kinship of `least` below that.

        The genotypes expected of a person come from a regression with the projection P, in which the two people take part. For
        relatedness S this gives (1 - P)(1 + S)(1 - P), which has -P_ab + S_ab ((1 - P_aa)(1 - P_bb) + P_ab^2) for the pair, and the
        squares of the expectations in w_a^2 are too large by P_aa / 2 of the variance. It matters in small groups of ancestry, of which
        each person is a large part."""
        from .. import gwascore
        common, sd = self.common, self.common.deviation(len(self.common.planes))
        cut = np.array([least - 3.0 * common.deviation(int(end)) for end in self.end])
        king = min(0.5 * least, least - 4.0 * np.sqrt(3.0) * sd)
        a, b, kinship = gwascore.kinship_pairs(
            common.planes, common.missing, self.ancestry, self.effect, self.end, self.square, self.toward, self.norm, cut, float(least),
            float(king), int(first), int(stop), int(self.threads))[:3]
        q = self.ancestry[:, : len(self.inverse)]
        between, one, two = (np.einsum("ij,ij->i", q[i] @ self.inverse, q[j]) for i, j in ((a, b), (a, a), (b, b)))
        kinship = kinship * np.sqrt((1.0 - 0.5 * one) * (1.0 - 0.5 * two))
        kinship = (kinship + 0.5 * between) / ((1.0 - one) * (1.0 - two) + between ** 2)
        kept = kinship >= least
        return a[kept], b[kept], kinship[kept]


def count_threads(threads: int | None) -> int:
    """The threads asked for, or as many as OMP_NUM_THREADS or the CPUs of the process allow."""
    return max(1, int(threads or os.environ.get("OMP_NUM_THREADS") or len(allowed_cpus())))


def lines(write) -> SimpleNamespace:
    """The log of an older command, which has one function for every line."""
    return SimpleNamespace(info=write, warn=lambda text: write(f"warning: {text}"))


def _coordinate(variants: pd.DataFrame, autosomal: np.ndarray) -> np.ndarray:
    """The place of each autosomal variant along the stretches of the genome that the files cover, end to end, from 0 to 1."""
    chromosome = variants["CHR"].to_numpy()[autosomal]
    position = variants["POS"].to_numpy(float)[autosomal]
    out, start = np.empty(autosomal.size), 0.0
    for name in np.unique(chromosome):
        here = np.flatnonzero(chromosome == name)
        at = position[here] - position[here].min()
        if not at.max() > 0:                                                   # no positions in the files
            at = np.arange(here.size, dtype=float)
        out[here] = start + at
        start += at.max() + at.max() / max(here.size, 1) + 1.0
    return out / start


def _rounds(coordinate: np.ndarray, stretches: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The variants of each of `stretches` equal parts of the genome in an order without a pattern: all of them, sorted by part, with
    the first and the number of each part's. The parts themselves are numbered so that the first ones are spread evenly."""
    step = max(1, round(stretches * 0.6180339887498949))
    while gcd(step, stretches) != 1:
        step += 1
    number = np.empty(stretches, np.int64)
    number[np.arange(stretches) * step % stretches] = np.arange(stretches)
    part = number[np.minimum((coordinate * stretches).astype(np.int64), stretches - 1)]
    mixed = np.arange(coordinate.size, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    order = np.lexsort((mixed ^ (mixed >> np.uint64(29)), part))
    count = np.bincount(part, minlength=stretches)
    return order, np.r_[0, np.cumsum(count)[:-1]], count


def read_common(files, rows: np.ndarray, chunks: int, threads: int, most: int | None = None) -> Common | None:
    """Up to `chunks` x CHUNK common autosomal variants of the people at `rows` of the files, one from each of as many stretches of the
    genome, found among at most `most` variants read. None when there are too few of them to say anything."""
    from .. import gwascore
    n_all, variants = len(genotype.read_samples(files)[0]), genotype.read_variants(files)
    number = pd.to_numeric(pd.Series(variants["CHR"].to_numpy()), errors="coerce").to_numpy()
    autosomal = np.flatnonzero((number >= 1) & (number <= 22))
    n, total = len(rows), autosomal.size
    if total < FEWEST or n < 2:
        return None
    byte, shift = (rows // 4).astype(np.uint32), (2 * (rows % 4)).astype(np.uint8)
    stretches = min(chunks * CHUNK, total)
    coordinate = _coordinate(variants, autosomal)
    if stretches == total:                                                     # every variant is used: a part for each
        coordinate = (np.argsort(np.argsort(coordinate, kind="stable")) + 0.5) / total
    order, first, count = _rounds(coordinate, stretches)
    limit = total if most is None else min(total, most)
    holds, taken = np.full(stretches, -1, np.int64), np.zeros(stretches, np.int64)       # the variant of each part, and how many were read
    packed_of = {}
    read = 0
    source = genotype.open_genotypes(files, n_all, len(variants))
    try:
        with ThreadPoolExecutor(threads) as pool:
            while read < limit:
                open_parts = np.flatnonzero((holds < 0) & (taken < count))[: min(BATCH, limit - read)]
                if not open_parts.size:
                    break
                at = autosomal[order[first[open_parts] + taken[open_parts]]]
                taken[open_parts] += 1
                read += at.size
                by_place = np.argsort(at)                                      # in the order of the files
                at, open_parts = at[by_place], open_parts[by_place]
                packed, rare = np.empty((at.size, source.bytes_per_variant), np.uint8), np.zeros(at.size, bool)

                def take(part):
                    for k in range(part, at.size, threads):
                        if source.carriers(int(at[k]), part) is None:
                            source.read_into(packed[k: k + 1], int(at[k]), part)
                        else:
                            rare[k] = True

                list(pool.map(take, range(threads)))
                counts = np.empty((at.size, 1, 4), np.int32)
                packed[rare] = 0x55                                            # no calls
                gwascore.count_block(packed, byte, shift, np.array([0, n], np.int32), counts, np.empty(at.size, np.uint8), threads)
                called, one, two = (counts[:, 0, k].astype(float) for k in range(3))
                p = (one + 2.0 * two) / np.maximum(2.0 * called, 1.0)
                for k in np.flatnonzero((np.minimum(p, 1.0 - p) >= LEAST_MAF) & (called >= (1.0 - MOST_MISSING) * n)):
                    holds[open_parts[k]] = at[k]
                    packed_of[int(open_parts[k])] = (packed[k].copy(), p[k])
        source.require_unchanged()
    finally:
        source.close()
    found = np.flatnonzero(holds >= 0)
    if found.size < FEWEST:
        return None
    filled = -(-found.size // CHUNK)
    planes = np.zeros((filled, n, 2, CHUNK // 64), np.uint64)
    missing, square = np.zeros((filled, n, CHUNK // 64), np.uint64), np.zeros((filled, n), np.int32)
    p = np.array([packed_of[int(part)][1] for part in found])
    for c in range(filled):
        block = np.stack([packed_of.pop(int(part))[0] for part in found[c * CHUNK: (c + 1) * CHUNK]])
        gwascore.kinship_planes(block, byte, shift, planes[c], missing[c], square[c], threads)
    chosen, h = holds[found], 2.0 * p * (1.0 - p)
    common = Common(planes, missing, square, chosen, read, np.unique(number[chosen]).size, 1.0)
    return Common(planes, missing, square, chosen, read, common.chromosomes,
                  h.sum() ** 2 / (h ** 2).sum() / _linkage(common, threads))


def _linkage(common: Common, threads: int) -> float:
    """The mean LD score of the variants used among themselves: their squared correlations with the NEAR variants on either side of each,
    from some of the people."""
    some, used = np.linspace(0, common.people - 1, min(common.people, SOME)).astype(int), common.chosen.size
    g = np.concatenate([common.values(c, some, threads) for c in range(len(common.planes))], axis=1)[:, :used].T
    g = g[np.argsort(common.chosen)]
    g -= g.mean(1, keepdims=True)
    g /= np.maximum(np.sqrt((g * g).sum(1, keepdims=True)), 1e-6)
    total = 1.0
    for lag in range(1, min(NEAR, used - 1) + 1):
        r = np.einsum("ij,ij->i", g[lag:], g[:-lag])
        total += 2.0 * (float(np.mean(r * r)) - 1.0 / max(some.size - 1, 1))
    return max(1.0, total)


def _ancestry(common: Common, threads: int) -> np.ndarray:
    """The intercept and the principal components of ancestry of everyone. The components are those of up to SAMPLE people without close
    relatives among them, whose variance stands out from that of genotypes without structure, extended to the others."""
    n, used = common.people, common.chosen.size
    some = np.sort(np.random.default_rng(20261225).choice(n, min(n, SAMPLE), replace=False))
    x = common.values(0, some, threads)
    if len(common.planes) > 1:
        x = np.concatenate([x, common.values(1, some, threads)], axis=1)
    products = x @ x.T                                                         # KING-robust kinship, to leave out close relatives
    square = np.diag(products)
    het = min(used, x.shape[1]) - square
    king = 0.5 - (square[:, None] + square - 2.0 * products) / (4.0 * np.maximum(np.minimum(het[:, None], het), 1.0))
    left = np.ones(some.size, bool)
    for a, b in np.argwhere(np.triu(king, 1) > SECOND):
        left[b] &= not left[a]
    some = some[left]
    if some.size < 50:
        return np.ones((n, 1))
    del x, products, king
    m = some.size
    gram, scale = np.zeros((m, m)), []
    for c in range(len(common.planes)):
        z = common.values(c, some, threads)[:, : used - c * CHUNK]
        mean = z.mean(0)
        sd = np.maximum(np.sqrt((z * z).mean(0) - mean ** 2), 1e-3)
        z = (z - mean) / sd
        gram += z @ z.T
        scale.append((mean, sd))
    values, vectors = linalg.eigh(gram / used, subset_by_index=[max(0, m - MOST_COMPONENTS), m - 1])
    real = values > 1.2 * (1.0 + np.sqrt(m / common.independent)) ** 2
    if not real.any():
        return np.ones((n, 1))
    vectors, out = vectors[:, real][:, ::-1].astype(np.float32), np.zeros((n, int(real.sum())))
    for c, (mean, sd) in enumerate(scale):
        z = (common.values(c, some, threads)[:, : used - c * CHUNK] - mean) / sd
        loading = (z.T @ vectors) / sd[:, None]
        for start in range(0, n, 8192):
            stop = min(n, start + 8192)
            out[start:stop] += common.values(c, np.arange(start, stop), threads)[:, : used - c * CHUNK] @ loading
        out -= mean @ loading
    out -= out.mean(0)
    return np.column_stack([np.ones(n), out / out.std(0)])


def _degrees(kinship: np.ndarray) -> str:
    edges = [(2.0 ** -1.5, "twins or the same person"), (2.0 ** -2.5, "of the first degree"), (SECOND, "of the second degree"),
             (0.0, "of the third degree or beyond")]
    above, parts = np.inf, []
    for edge, name in edges:
        parts.append(f"{int(((kinship >= edge) & (kinship < above)).sum())} {name}")
        above = edge
    return ", ".join(parts)


def find(files, rows: np.ndarray, threads: int, log, least: float = THIRD) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pairs of related people among those at `rows` of the genotype files, as positions in `rows` and their kinship."""
    n, start = len(rows), time.perf_counter()
    common = read_common(files, rows, CHUNKS, threads)
    if common is None:
        raise genotype.GenotypeError(f"the genotype files have too few common autosomal variants (fewer than {FEWEST} with a minor allele "
                                     f"frequency of {LEAST_MAF:g} or more) to find related people; list them with --pairs FILE")
    reach, between = common.least(least, 0.5 * n * (n - 1.0)), time.perf_counter()
    search = Search(common, threads)
    log.info(f"related people: {common.chosen.size} common variants of {common.chromosomes} chromosome(s), as informative as "
             f"{common.independent:.0f} independent ones, are compared between {n} people, given {search.components} component(s) of "
             f"ancestry ({between - start:.0f} s to read {common.read} variants, {time.perf_counter() - between:.0f} s for the ancestry)")
    if reach > 1.1 * least:
        log.warn(f"with these variants chance alone reaches a kinship of {reach:.3f}, so only pairs above that are listed, and not down "
                 f"to {least:.3f}. For more distant relatives use genotypes of more variants, or a table made elsewhere (--pairs FILE)")
    if common.chromosomes < 5:
        log.warn(f"the genotype files hold {common.chromosomes} autosome(s) with common variants. Kinship needs the whole genome: give the "
                 "files of all chromosomes, or find the pairs once from them (summit relatives find) and pass the table with --pairs")
    # slabs of people with about the same number of pairs each
    slabs = min(20, max(1, n // 5000))
    edges = np.unique(np.r_[(n * (1.0 - np.sqrt(1.0 - np.arange(slabs) / slabs))).astype(int) // 128 * 128, n])
    found, told = [], time.perf_counter()
    for first, stop in zip(edges[:-1], edges[1:]):
        found.append(search.pairs(reach, first, stop))
        if time.perf_counter() - told > 60.0 and stop < n:
            told = time.perf_counter()
            log.info(f"  {100.0 * (1.0 - (1.0 - stop / n) ** 2):.0f}% of the pairs of people compared")
    a, b, kinship = (np.concatenate(part) for part in zip(*found))
    people = np.unique(np.r_[a, b]).size
    log.info(f"{a.size} pair(s) of related people, {people} people ({100.0 * people / n:.1f}%)" + (f": {_degrees(kinship)}" if a.size else ""))
    return a, b, kinship


def table_path(out) -> Path:
    return Path(f"{out}.relatives.tsv")


def run_find(geno: str, out: str, *, keep: str | None = None, least: float = THIRD, threads: int | None = None, overwrite: bool = False,
             quiet: bool = False, argv=()) -> int:
    """Write OUT.relatives.tsv, the table of the related people of the genotype files (or of the people of `keep`), and
    OUT.relatives.log. The number of pairs."""
    path = table_path(out)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; use it with --pairs {path}, or pass --overwrite to replace it")
    with RunLog(f"{out}.relatives", command="relatives find", argv=argv, quiet=quiet) as log:
        files = genotype.resolve_genotypes(geno, "summit relatives find")
        fid, iid = genotype.read_samples(files)
        rows = np.arange(len(iid)) if keep is None else np.flatnonzero(keep_mask(read_keep(keep), fid, iid))
        a, b, kinship = find(files, rows, count_threads(threads), log, least)
        first, second = rows[a], rows[b]
        table = pd.DataFrame({"FID1": fid[first], "IID1": iid[first], "FID2": fid[second], "IID2": iid[second], "KINSHIP": kinship})
        with atomic_path(path) as temporary:
            table.to_csv(temporary, sep="\t", index=False, float_format="%.5f")
        log.info(f"wrote {path} (participant-level: it names people)")
    return int(a.size)


def given(pairs: str | None, geno: str, out: str, **options) -> str | None:
    """The table of relatives for an option --pairs: the file named, or for `auto` the one that is made here (OUT.relatives.tsv). None
    when it lists nobody."""
    if pairs is None:
        return None
    if str(pairs) == "auto":
        run_find(geno, out, **options)
        pairs = str(table_path(out))
    with open(pairs, "rb") as handle:
        anyone = bool(handle.readline().strip()) and bool(handle.readline().strip())
    return pairs if anyone else None


def look(files, rows: np.ndarray, threads: int | None, log) -> int | None:
    """Without a table of relatives: compare up to SOME of the people analysed with everyone, and warn when their relatives of the third
    degree or closer are near and many enough to change the results (SHARED). The number of these people with a relative, None when there
    are too few common variants to tell."""
    n, threads = len(rows), count_threads(threads)
    some = np.sort(np.random.default_rng(n).choice(n, min(n, SOME), replace=False))
    order = np.r_[some, np.setdiff1d(np.arange(n), some)]
    common = read_common(files, np.asarray(rows)[order], SOME_CHUNKS, threads, most=LOOK)
    reach = np.inf if common is None else common.least(THIRD, some.size * (n - 0.5 * some.size))
    if reach > 2.0 ** -2.5:                                                    # not even the first degree can be told
        log.info("whether some of the people are related was not looked at: too few common variants were read to tell")
        return None
    a, b, kinship = Search(common, threads).pairs(reach, 0, some.size)
    both = b < some.size
    related = np.unique(np.r_[a, b[both]]).size
    shared = (np.square(2.0 * kinship) * (1.0 + both)).sum() / some.size
    text = f"{related} of {some.size} people compared with everyone analysed have a relative among them (a kinship above {reach:.3f})"
    if shared > SHARED:
        log.warn(f"{text}, and no table of relatives was given. Standard errors and P values then take them for unrelated, and "
                 "heritability takes in what relatives share. Give --pairs auto to find the related people and allow for them, or "
                 "--pairs FILE with a table of them")
    elif related:
        log.info(f"{text}, too few or too distant to change the results")
    else:
        log.info(f"no sign of relatives: none of {some.size} people compared with everyone analysed has one among them")
    return related
