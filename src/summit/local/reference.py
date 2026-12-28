"""The LD of every region of a genome, in one directory that summit fit local reads (summit ldmatrix local).

PREFIX.ldregions/ holds
- manifest.json: the file header, the people and covariates, the regions, and the smallest eigenvalue of the projections;
- region-NNNNN.npz, one per region:
    snp, chr, bp, counted, other, freq, mac, called, left    its variants, as in summit ldmatrix;
    upper          the correlations above the diagonal, row by row, in units of 1 / 32767;
    values, vectors    the eigenvalues of at least MIN_VALUE and their eigenvectors (variants x directions);
    outside        for each of these directions v with eigenvalue w, |R_out v|^2 / w: the variance that small effects of
                   the variants of the regions before and after give its whitened statistic, for a variance of 1 each;
    row            their rows in the .bim file;
    after-1, after-2, ...    the correlations with the variants of the next region of the chromosome (absent for the last one),
                   and with those of the second, third, ... region after it when there is LD with it (see Links). After the next region
                   only the variants with such LD are there: rows-K are those of this region and columns-K those of the other, as in `row`.

LD does not stop at the border of a region. `after` lets the fit take the signals of a region out of the others, so that
each is counted once, and `outside` holds what the small effects beyond the borders add.

Every file is written whole, so a run that stopped goes on where it was, and several jobs can fill one directory.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from ..core import io as core_io
from ..core.genotype import GenotypeError
from ..finemap.matrix import LoadedVariants, RegionReader
from . import partition

KIND, SCHEMA, SUFFIX = "ldregions", 1, ".ldregions"
MIN_VALUE = 0.1                                      # every variant keeps 90% of its variance or more
STEP = 1.0 / 32767.0
FEWEST = 2                                           # variants of a region
REACH = 5_000_000                                    # base pairs between two regions up to which LD between them is always looked for


class ReferenceError(ValueError):
    """The reference is incomplete, or does not fit the data."""


def directory(prefix: str | os.PathLike) -> Path:
    text = os.fspath(prefix)
    return Path(text if text.endswith(SUFFIX) else text + SUFFIX)


def region_file(path: Path, number: int) -> Path:
    return path / f"region-{number:05d}.npz"


# ---------------------------------------------------------------- regions

def read_regions(path: str) -> pd.DataFrame:
    """REGION CHR START END from a table with a header (CHR, START and END or STOP, in any order and case; a column LOC or
    REGION names the regions) or from three columns without a header."""
    table = pd.read_csv(path, sep=r"\s+", comment="#", header=None, dtype=str)
    names = [str(value).upper() for value in table.iloc[0]]
    known = {"CHR": "CHR", "CHROM": "CHR", "CHROMOSOME": "CHR", "START": "START", "END": "END", "STOP": "END", "LOC": "REGION",
             "REGION": "REGION"}
    if any(name in known for name in names):
        table = table.iloc[1:].set_axis([known.get(name, name) for name in names], axis=1)
    else:
        table = table.iloc[:, :3].set_axis(["CHR", "START", "END"], axis=1)
    if not {"CHR", "START", "END"} <= set(table.columns):
        raise ReferenceError(f"{path}: the regions need the columns CHR, START and END")
    from ..core.genotype import canonical_chromosome
    try:
        table = pd.DataFrame({"CHR": canonical_chromosome(table.CHR.str.removeprefix("chr")), "START": table.START.astype(np.int64),
                              "END": table.END.astype(np.int64),
                              "REGION": table.REGION.astype(str) if "REGION" in table else [str(k + 1) for k in range(len(table))]})
    except ValueError as error:
        raise ReferenceError(f"{path}: START and END must be base pairs ({error})") from None
    table = table.sort_values(["CHR", "START"], kind="stable").reset_index(drop=True)
    same = table.CHR.to_numpy()[1:] == table.CHR.to_numpy()[:-1]
    if (table.END < table.START).any() or (same & (table.START.to_numpy()[1:] < table.END.to_numpy()[:-1])).any():
        raise ReferenceError(f"{path}: a region ends before it starts, or two regions overlap")
    if table.REGION.duplicated().any():
        raise ReferenceError(f"{path}: two regions have the same name")
    return table


def assign(bim: pd.DataFrame, regions: pd.DataFrame) -> np.ndarray:
    """The region (row of `regions`) of every variant, -1 on a chromosome without regions. A variant in a gap between two
    regions goes to the nearer one."""
    out = np.full(len(bim), -1, dtype=np.int64)
    chromosome, position = bim.CHR.astype(str).to_numpy(), bim.POS.to_numpy(np.int64)
    for name, part in regions.groupby("CHR", sort=False):
        here = np.flatnonzero(chromosome == str(name))
        start, end = part.START.to_numpy(), part.END.to_numpy()
        k = np.maximum(np.searchsorted(start, position[here], side="right") - 1, 0)
        after = np.minimum(k + 1, len(part) - 1)
        beyond = (position[here] - end[k] > start[after] - position[here]) & (after > k)
        out[here] = part.index.to_numpy()[np.where(beyond, after, k)]
    return out


# ---------------------------------------------------------------- writing

def pack(R: np.ndarray) -> np.ndarray:
    """The entries above the diagonal, row by row, as 16-bit integers."""
    return np.concatenate([np.rint(R[j, j + 1:] / STEP).astype(np.int16) for j in range(len(R))])


def unpack(upper: np.ndarray, p: int) -> np.ndarray:
    R, a = np.zeros((p, p), dtype=np.float32), 0
    for j in range(p):
        R[j, j + 1:] = upper[a: a + p - 1 - j]
        a += p - 1 - j
    R *= np.float32(STEP)
    R += R.T
    np.fill_diagonal(R, 1.0)
    return R


def decompose(R: np.ndarray, smallest: float = MIN_VALUE, xp=np) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues of at least `smallest`, largest first, and their eigenvectors."""
    if xp is np:
        from scipy.linalg import eigh
        values, vectors = eigh(R.astype(np.float64), driver="evr", subset_by_value=(smallest, np.inf), overwrite_a=True,
                               check_finite=False)
    else:
        values, vectors = xp.linalg.eigh(xp.asarray(R, dtype=xp.float64))
        keep = values >= smallest
        values, vectors = values[keep].get(), vectors[:, keep].get()
    return values[::-1].copy(), vectors[:, ::-1].astype(np.float32)


def _text(values) -> np.ndarray:
    return np.asarray(values, dtype=str).astype(bytes)


def _write(path: Path, found: LoadedVariants, R, values, vectors, outside, following: dict) -> None:
    v = found.variants
    arrays = dict(snp=_text(v.SNP), chr=_text(v.CHR), bp=v.BP.to_numpy(np.int64), counted=_text(v.COUNTED), other=_text(v.OTHER),
                  freq=v.FREQ.to_numpy(np.float64), mac=v.MAC.to_numpy(np.int64), called=v.CALLED.to_numpy(np.int64),
                  row=found.positions, left=v.LEFT.to_numpy(np.float64), upper=pack(R), values=values, vectors=vectors, outside=outside)
    for distance, (rows, columns, correlations) in following.items():
        arrays[f"after-{distance}"] = np.rint(correlations / STEP).astype(np.int16)
        if distance > 1:
            arrays[f"rows-{distance}"], arrays[f"columns-{distance}"] = rows, columns
    with core_io.atomic_path(path) as temporary:
        with open(temporary, "wb") as handle:
            np.savez(handle, **arrays)


def complete(path: Path) -> bool:
    """Whether a region's file is there and whole (files are renamed into place when they are finished)."""
    return path.is_file() and zipfile.is_zipfile(path)


def _take(found: LoadedVariants, positions: np.ndarray) -> LoadedVariants:
    """Those of the loaded variants that are at `positions`."""
    k = np.flatnonzero(np.isin(found.positions, positions))
    return LoadedVariants(found.positions[k], found.variants.iloc[k].reset_index(drop=True), found.packed[k], found.covariates[:, k],
                          found.traits[:, k], found.inverse_sd[k], found.norm[k], {})


class Links:
    """Which regions have LD with each other: neighbours, and regions further apart when any two of their variants do (`screen` is a reader
    of some of the people, which is enough to tell; see partition.linked). LD is looked for up to REACH, and beyond it between two
    regions as long as each has LD with all others between them that are beyond REACH from it, as around the centromeres."""

    def __init__(self, screen: RegionReader, members: list[np.ndarray], chromosome, bp) -> None:
        self.screen, self.members, self.chromosome = screen, members, np.asarray(chromosome).astype(str)
        self.first, self.last = (np.array([bp[rows[k]] for rows in members], dtype=np.int64) for k in (0, -1))
        self.held, self.known, self.found = {}, {}, {}

    def variants(self, one: int, two: int) -> tuple[np.ndarray, np.ndarray]:
        """The variants (.bim rows) of the regions `one` < `two` whose LD with the other region counts: all of neighbours, and
        else those that are in LD with one there."""
        if two == one + 1:
            return self.members[one], self.members[two]
        if (one, two) not in self.known:
            for k in [k for k in self.held if k < one]:
                del self.held[k]
            for k in (one, two):
                if k not in self.held:
                    self.held[k] = self.screen.load(self.members[k])
            a, b = self.held[one], self.held[two]
            true = partition.linked(self.screen.correlation(a, b), a, b, self.screen.n) if len(a) and len(b) else np.zeros((len(a), len(b)), bool)
            self.known[one, two] = a.positions[true.any(axis=1)], b.positions[true.any(axis=0)]
        return self.known[one, two]

    def _close(self, one: int, two: int) -> bool:
        return self.first[two] - self.last[one] <= REACH

    def between(self, one: int, two: int) -> bool:
        """Whether the regions `one` < `two` have LD with each other."""
        if (one, two) not in self.found:
            sought = two == one + 1 or self._close(one, two) or (self.between(one, two - 1) and self.between(one + 1, two))
            self.found[one, two] = sought and self.variants(one, two)[0].size > 0
        return self.found[one, two]

    def after(self, number: int) -> list[int]:
        """The regions after `number` that have LD with it, in order."""
        return self._along(range(number + 1, len(self.members)), number)

    def before(self, number: int) -> list[int]:
        """Those before it, the nearest first."""
        return self._along(range(number - 1, -1, -1), number)

    def _along(self, others, number: int) -> list[int]:
        out = []
        for k in others:
            pair = min(k, number), max(k, number)
            if self.chromosome[k] != self.chromosome[number]:
                break
            if self.between(*pair):
                out.append(k)
            elif not self._close(*pair):
                break
        return out


def write_regions(path: Path, reader: RegionReader, members: list[np.ndarray], numbers, links: Links, *, xp=np, log=None) -> int:
    """Write the regions `numbers` (ascending; positions in `members`, the .bim rows of each region). Returns the number written;
    those already there are left alone."""
    held: dict[int, LoadedVariants] = {}
    crossed: dict[tuple, tuple] = {}                 # of two regions: the variants of either, and their correlations
    written = 0

    def some(k, positions):
        return _take(held[k], positions) if k in held else reader.load(positions)

    for count, number in enumerate(numbers, start=1):
        if complete(region_file(path, number)):
            continue
        before, after = links.before(number), links.after(number)
        near = [k for k in (number - 1, number, number + 1) if k == number or k in before or k in after]
        for old in [k for k in held if k not in near]:
            del held[old]
        for old in [pair for pair in crossed if pair[1] < number]:
            del crossed[old]
        for k in near:
            if k not in held:
                held[k] = reader.load(members[k])
        here = held[number]
        if len(here) < FEWEST:
            raise GenotypeError(f"region {number + 1} has {len(here)} variant(s) with variation; join it to a neighbour")
        R = reader.correlation(here)
        for pair in [(k, number) for k in before] + [(number, k) for k in after]:
            if pair not in crossed:
                a, b = map(some, pair, links.variants(*pair))
                crossed[pair] = a.positions, b.positions, reader.correlation(a, b)
        values, vectors = decompose(R, xp=xp)
        outside = np.zeros(values.size)
        for k in before:
            _, own, across = crossed[k, number]
            outside += np.square(across @ vectors[np.searchsorted(here.positions, own)], dtype=np.float64).sum(axis=0)
        for k in after:
            own, _, across = crossed[number, k]
            outside += np.square(across.T @ vectors[np.searchsorted(here.positions, own)], dtype=np.float64).sum(axis=0)
        _write(region_file(path, number), here, R, values, vectors, outside / values,
               {k - number: crossed[number, k] for k in after})
        written += 1
        if log:
            log.info(f"region {number + 1}: {len(here)} variants, {values.size} directions ({count} of {len(numbers)})"
                     + (f"; LD with {len(after)} regions after it" if len(after) > 1 else ""))
    return written


# ---------------------------------------------------------------- LD of other people

def _tail(top: float, count: int, total: float) -> np.ndarray:
    """`count` eigenvalues that go on below `top` in equal ratios and add up to `total`."""
    if count < 1 or total <= 0.0 or top * count <= total:
        return np.full(max(count, 0), max(total, 0.0) / max(count, 1))
    steps, low, high = np.arange(1, count + 1), -60.0, 0.0
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if top * np.exp(middle * steps).sum() < total else (low, middle)
    return top * np.exp(low * steps)


def population(values: np.ndarray, outside: np.ndarray, variants: int, around: int, people: int) -> tuple[np.ndarray, np.ndarray]:
    """(values, outside) that the LD R of the population has in the directions v in which the LD of `people` people has these.

    A panel's eigenvalues are those of its own sample: v'Rv is smaller than the largest ones and larger than the smallest. With h(w) the sum
    of l / (l - w - i w / sqrt(people)) over all eigenvalues l of the panel and q = 1 / (1 - h / people), v'Rv is w |q|^2 (Ledoit and Peche 2011),
    and in the same way |Rv|^2 / v'Rv = variants / people + w (2 Re q - 1). What this has beyond v'Rv, small effects of the region add to the
    noise of a direction as those beyond its borders do. Sampling adds 1 / people to |R_out v|^2 / w for each of the `around` variants there."""
    every = np.r_[values, _tail(values.min(), variants - values.size, variants - values.sum())]
    h = (every / (every - (values * (1.0 + 1j / np.sqrt(people)))[:, None])).sum(axis=1)
    q = 1.0 / (1.0 - h / people)
    size = np.abs(q) ** 2
    return values * size, (outside - around / people) * size + variants / people - values * np.abs(1.0 - q) ** 2


# ---------------------------------------------------------------- reading

@dataclass
class Region:
    """One region of a reference."""
    number: int
    values: np.ndarray
    vectors: np.ndarray
    outside: np.ndarray
    file: Path
    of_others: bool = False                          # values and outside are those of `population`

    def __len__(self) -> int:
        return len(self.vectors)

    def matrix(self) -> np.ndarray:
        if self.of_others:                           # a panel's own matrix fits its sample, not that of the statistics
            M, K = self.vectors.shape
            low = max(M - self.values.sum(), 0.0) / max(M - K, 1)          # the same in all directions that are not kept
            R = (self.vectors * (self.values - low).astype(np.float32)) @ self.vectors.T
            R[np.diag_indices(M)] += np.float32(low)
            return R
        with np.load(self.file) as stored:
            return unpack(stored["upper"], len(self))


def _extent(path: Path) -> tuple[int, dict]:
    """(variants of a region, {how far after it a region is whose LD with it is stored: (variants of either that this LD is of), None
    for all})."""
    with np.load(path) as z:
        after = sorted(int(name.removeprefix("after-")) for name in z.files if name.startswith("after-"))
        return z["bp"].size, {k: None if k == 1 else (z[f"rows-{k}"].size, z[f"columns-{k}"].size) for k in after}


class Reference:
    """of_others: the statistics are those of other people, so the regions have the LD that the population has in the directions of
    this panel (`population`)."""

    def __init__(self, prefix: str | os.PathLike, of_others: bool = False) -> None:
        self.path, self.of_others = directory(prefix), of_others
        file = self.path / "manifest.json"
        if not file.is_file():
            raise ReferenceError(f"{file} is missing; --ld takes the --out of summit ldmatrix local")
        self.manifest = core_io.read_json(file)
        if self.manifest.get("summit_file") != KIND or int(self.manifest.get("schema", -1)) != SCHEMA:
            raise ReferenceError(f"{self.path} is not a reference of summit ldmatrix local that this version reads")
        self.regions = pd.DataFrame(self.manifest["regions"])
        self._extents = self._around = None
        absent = [k + 1 for k in range(len(self.regions)) if not region_file(self.path, k).is_file()]
        if absent:
            raise ReferenceError(f"{self.path}: {len(absent)} of {len(self.regions)} regions are missing (the first is "
                                 f"{absent[0]}); run summit ldmatrix local again with the same options to add them")

    @property
    def people(self) -> int:
        return int(self.manifest["people"])

    def __len__(self) -> int:
        return len(self.regions)

    def _extent(self) -> list:
        if self._extents is None:
            self._extents = [_extent(region_file(self.path, k)) for k in range(len(self))]
        return self._extents

    def after(self, number: int) -> list[int]:
        """The regions after `number` that have LD with it."""
        return [number + distance for distance in self._extent()[number][1]]

    def around(self) -> np.ndarray:
        """Of each region, the variants of other regions whose LD with it is stored."""
        if self._around is None:
            extents, out = self._extent(), np.zeros(len(self), dtype=np.int64)
            for one, (size, after) in enumerate(extents):
                for distance, found in after.items():
                    here, there = found or (size, extents[one + distance][0])
                    out[one] += there
                    out[one + distance] += here
            self._around = out
        return self._around

    def all_variants(self) -> pd.DataFrame:
        """The variants of all regions, in order."""
        return pd.concat([self.variants(k) for k in range(len(self))], ignore_index=True)

    def first_variants(self) -> np.ndarray:
        """Row of all_variants() at which each region starts, and the end."""
        return np.cumsum([0] + [size for size, _ in self._extent()])

    def across(self, one: int, two: int) -> np.ndarray:
        """Correlations of the variants of region `one` with those of `two`, one of after(one)."""
        distance = two - one
        with np.load(region_file(self.path, one)) as stored:
            found = stored[f"after-{distance}"].astype(np.float32) * np.float32(STEP)
            if distance == 1:
                return found
            own, rows, columns = stored["row"], stored[f"rows-{distance}"], stored[f"columns-{distance}"]
        with np.load(region_file(self.path, two)) as stored:
            other = stored["row"]
        out = np.zeros((own.size, other.size), dtype=np.float32)
        out[np.ix_(np.searchsorted(own, rows), np.searchsorted(other, columns))] = found
        return out

    def variants(self, number: int) -> pd.DataFrame:
        with np.load(region_file(self.path, number)) as z:
            return pd.DataFrame({"SNP": z["snp"].astype(str), "CHR": z["chr"].astype(str), "BP": z["bp"],
                                 "COUNTED": z["counted"].astype(str), "OTHER": z["other"].astype(str), "FREQ": z["freq"],
                                 "MAC": z["mac"], "CALLED": z["called"], "LEFT": z["left"]})

    def region(self, number: int) -> Region:
        file = region_file(self.path, number)
        with np.load(file) as z:
            values, vectors, outside = z["values"], z["vectors"], z["outside"]
        if self.of_others:
            values, outside = population(values, outside, len(vectors), int(self.around()[number]), self.people)
        return Region(number, values, vectors, outside, file, self.of_others)
