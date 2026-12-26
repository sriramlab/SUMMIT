"""The related people of a sample, found from its genotypes: `summit relatives find`, `--pairs auto`, and the look at some of the people
that a command takes when no table of relatives is given.

The kinship of two people is that of KING-robust (Manichaikul et al. 2010),

    1/2 - sum_v (g_a - g_b)^2 / (4 min(H_a, H_b)),       H = the number of variants at which a person is heterozygous,

over autosomal variants with a minor allele frequency of at least LEAST_MAF, spread evenly over the genome. It uses no allele
frequencies, so that it holds in samples of several ancestries. For two unrelated people of one population its variance is 3 / (4 M)
with M independent variants, whatever their frequencies, when the mean of H_a and H_b takes the place of the smaller one, which only
lowers the kinship, by about 0.4 / sqrt(M). Hence

- with n people the smallest kinship that chance does not reach among the n (n - 1) / 2 pairs is known (`Common.least`), and
- a pair can be left as soon as the variants seen so far put it three standard deviations below the kinship asked for.

The variants only serve to find the pairs. No analysis leaves out a variant because of them. See src/native/kinship.inc.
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
from scipy.stats import norm

from . import genotype
from .io import atomic_path
from .log import RunLog
from .runtime import allowed_cpus
from .tables import keep_mask, read_keep

CHUNK = 4096                            # variants that the search takes at a time (64 kKinWords of kinship.inc)
CHUNKS = 8                              # of the search, 32,768 variants
FEWEST = 256                            # variants without which nothing is said
LEAST_MAF, MOST_MISSING = 0.1, 0.05     # of a variant used. Such a variant is never stored as a list of carriers in a .pgen
THIRD = 2.0 ** -4.5                     # the kinship between the third and the fourth degree
SECOND = 2.0 ** -3.5                    # and between the second and the third
BATCH = 1024                            # variants read at a time
NEAR = 20                               # variants on either side whose linkage disequilibrium is counted
SOME, SOME_CHUNKS = 1000, 2             # people and chunks of a look,
LOOK = 8 * SOME_CHUNKS * CHUNK          # and the variants read for it at most


@dataclass(frozen=True)
class Common:
    """Common variants of the people at `rows`, as the planes of bits of kinship.inc."""
    planes: np.ndarray                  # chunks x people x 2 x words
    missing: np.ndarray                 # chunks x people x words
    het: np.ndarray                     # chunks x people
    variants: int
    read: int
    chromosomes: int
    independent: float                  # as many independent variants of one frequency would give the same precision

    def deviation(self, chunks: int) -> float:
        """The standard deviation of the kinship of two unrelated people from the first chunks."""
        return float(np.sqrt(0.75 / (self.independent * min(1.0, chunks * CHUNK / self.variants))))

    def least(self, wanted: float, pairs: float) -> float:
        """The smallest kinship to list: `wanted`, or what one in ten samples of unrelated people would reach in one of its pairs."""
        return max(wanted, float(norm.isf(0.1 / max(pairs, 1.0))) * self.deviation(len(self.planes)))

    def pairs(self, least: float, first: int, stop: int, threads: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(a, b, kinship) of the pairs a < b with a in first..stop-1 and a kinship of `least` or more."""
        from .. import gwascore
        cut = np.array([least - 3.0 * self.deviation(c + 1) for c in range(len(self.planes))])
        return gwascore.kinship_pairs(self.planes, self.missing, self.het, cut, float(least), int(first), int(stop), int(threads))


def count_threads(threads: int | None) -> int:
    """The threads asked for, or as many as OMP_NUM_THREADS or the CPUs of the process allow."""
    return max(1, int(threads or os.environ.get("OMP_NUM_THREADS") or len(allowed_cpus())))


def lines(write) -> SimpleNamespace:
    """The log of an older command, which has one function for every line."""
    return SimpleNamespace(info=write, warn=lambda text: write(f"warning: {text}"))


def _spread(count: int) -> int:
    """A step with which 0, step, 2 step, ... modulo count visits every variant once and stays spread evenly from the start."""
    step = max(1, round(count * 0.6180339887498949))
    while gcd(step, count) != 1:
        step += 1
    return step


def read_common(files, rows: np.ndarray, chunks: int, threads: int, most: int | None = None) -> Common | None:
    """Up to `chunks` x CHUNK common autosomal variants of the people at `rows` of the files, found among at most `most` variants read.
    None when there are too few of them to say anything."""
    from .. import gwascore
    n_all = len(genotype.read_samples(files)[0])
    label = genotype.read_variants(files)["CHR"].to_numpy()
    number = pd.to_numeric(pd.Series(label), errors="coerce").to_numpy()
    autosomal = np.flatnonzero((number >= 1) & (number <= 22))
    n, total = len(rows), autosomal.size
    if total < FEWEST or n < 2:
        return None
    byte, shift = (rows // 4).astype(np.uint32), (2 * (rows % 4)).astype(np.uint8)
    step, wanted = _spread(total), min(chunks * CHUNK, total)
    limit = total if most is None else min(total, most)
    held, chosen, frequency = [], [], []
    planes = np.zeros((chunks, n, 2, CHUNK // 64), np.uint64)
    missing, het = np.zeros((chunks, n, CHUNK // 64), np.uint64), np.zeros((chunks, n), np.int32)
    place = done = read = 0

    def fill(rows_of_bytes, at):
        gwascore.kinship_planes(rows_of_bytes, byte, shift, planes[at], missing[at], het[at], threads)

    source = genotype.open_genotypes(files, n_all, label.size)
    try:
        with ThreadPoolExecutor(max(1, threads)) as pool:
            while read < limit and done + place < wanted:
                at = np.sort(autosomal[np.arange(read, min(limit, read + BATCH)) * step % total])
                read += at.size
                packed, rare = np.empty((at.size, source.bytes_per_variant), np.uint8), np.zeros(at.size, bool)

                def take(part):
                    for k in range(part, at.size, threads):
                        if source.carriers(int(at[k]), part) is None:
                            source.read_into(packed[k: k + 1], int(at[k]), part)
                        else:
                            rare[k] = True

                list(pool.map(take, range(max(1, threads))))
                at, packed = at[~rare], np.ascontiguousarray(packed[~rare])
                if not at.size:
                    continue
                counts = np.empty((at.size, 1, 4), np.int32)
                gwascore.count_block(packed, byte, shift, np.array([0, n], np.int32), counts, np.empty(at.size, np.uint8), threads)
                called, one, two = (counts[:, 0, k].astype(float) for k in range(3))
                p = (one + 2.0 * two) / np.maximum(2.0 * called, 1.0)
                good = np.flatnonzero((np.minimum(p, 1.0 - p) >= LEAST_MAF) & (called >= (1.0 - MOST_MISSING) * n))
                good = good[: wanted - done - place]
                held.append(packed[good])
                chosen.append(at[good])
                frequency.append(p[good])
                place += good.size
                while place >= CHUNK:
                    ready = np.concatenate(held)
                    fill(ready[:CHUNK], done // CHUNK)
                    held, place, done = [ready[CHUNK:]], place - CHUNK, done + CHUNK
        source.require_unchanged()
    finally:
        source.close()
    if place:
        fill(np.concatenate(held), done // CHUNK)
    used = done + place
    if used < FEWEST:
        return None
    filled = -(-used // CHUNK)
    chosen, p = np.concatenate(chosen), np.concatenate(frequency)
    h = 2.0 * p * (1.0 - p)
    independent = h.sum() ** 2 / (h ** 2).sum() / _linkage(planes[:filled], chosen, used)
    return Common(planes[:filled], missing[:filled], het[:filled], used, read, np.unique(label[chosen]).size, independent)


def _linkage(planes: np.ndarray, chosen: np.ndarray, used: int) -> float:
    """The mean LD score of the variants used among themselves: their squared correlations with the NEAR variants on either side of each,
    from some of the people."""
    n = planes.shape[1]
    some = np.linspace(0, n - 1, min(n, SOME)).astype(int)
    bits = np.unpackbits(planes[:, some].astype("<u8").view(np.uint8), axis=-1, bitorder="little")     # chunks x people x 2 x CHUNK
    g = (bits[:, :, 0].astype(np.int8) - bits[:, :, 1].astype(np.int8)).transpose(0, 2, 1).reshape(-1, some.size)[:used]
    g = g[np.argsort(chosen, kind="stable")].astype(np.float32)
    g -= g.mean(1, keepdims=True)
    g /= np.maximum(np.sqrt((g * g).sum(1, keepdims=True)), 1e-6)
    total = 1.0
    for lag in range(1, min(NEAR, used - 1) + 1):
        r = np.einsum("ij,ij->i", g[lag:], g[:-lag])
        total += 2.0 * max(0.0, float(np.mean(r * r)) - 1.0 / max(some.size - 1, 1))
    return total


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
    reach = common.least(least, 0.5 * n * (n - 1.0))
    log.info(f"related people: {common.variants} common variants of {common.chromosomes} chromosome(s) are compared between {n} people "
             f"({time.perf_counter() - start:.0f} s to read)")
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
        found.append(common.pairs(reach, first, stop, threads))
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
    """Without a table of relatives: compare up to SOME of the people analysed with everyone, and warn when relatives of the second degree
    or closer are found. The number of these people with such a relative, None when there are too few common variants to tell."""
    n, threads = len(rows), count_threads(threads)
    some = np.sort(np.random.default_rng(n).choice(n, min(n, SOME), replace=False))
    order = np.r_[some, np.setdiff1d(np.arange(n), some)]
    common = read_common(files, np.asarray(rows)[order], SOME_CHUNKS, threads, most=LOOK)
    reach = np.inf if common is None else common.least(SECOND, some.size * (n - 0.5 * some.size))
    if reach > 2.0 ** -2.5:                                                    # not even the first degree can be told
        log.info("whether some of the people are related was not looked at: too few common variants were read to tell")
        return None
    a, b, _ = common.pairs(reach, 0, some.size, threads)
    related = np.unique(np.r_[a, b[b < some.size]]).size
    if related:
        log.warn(f"{related} of {some.size} people compared with everyone analysed have a close relative among them (a kinship above "
                 f"{reach:.2f}), and no table of relatives was given. Standard errors and P values then take them for unrelated, and "
                 "heritability takes in what relatives share. Give --pairs auto to find the related people and allow for them, or "
                 "--pairs FILE with a table of them")
    else:
        log.info(f"no close relatives: {some.size} people compared with everyone analysed")
    return related
