"""The LD of every region of a genome, in one directory that summit fit local reads (summit ldmatrix local).

PREFIX.ldregions/ holds
- manifest.json: the file header, the people and covariates, the regions, and the smallest eigenvalue of the projections;
- region-NNNNN.npz, one per region:
    snp, chr, bp, counted, other, freq, mac, called, left    its variants, as in summit ldmatrix;
    upper          the correlations above the diagonal, row by row, in units of 1 / 32767;
    values, vectors    the eigenvalues of at least MIN_VALUE and their eigenvectors (variants x directions);
    outside        for each of these directions v with eigenvalue w, |R_out v|^2 / w: the variance that small effects of
                   the variants of the two neighbouring regions give its whitened statistic, for a variance of 1 each;
    next           the correlations with the variants of the next region of the chromosome (absent for the last one).

LD does not stop at the border of a region. `next` lets the fit take the signals of a region out of its neighbours, so
that each is counted once, and `outside` holds what the small effects beyond the border add.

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

KIND, SCHEMA, SUFFIX = "ldregions", 1, ".ldregions"
MIN_VALUE = 0.1                                      # every variant keeps 90% of its variance or more
STEP = 1.0 / 32767.0
FEWEST = 2                                           # variants of a region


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


def _write(path: Path, found: LoadedVariants, R, values, vectors, outside, following) -> None:
    v = found.variants
    arrays = dict(snp=_text(v.SNP), chr=_text(v.CHR), bp=v.BP.to_numpy(np.int64), counted=_text(v.COUNTED), other=_text(v.OTHER),
                  freq=v.FREQ.to_numpy(np.float64), mac=v.MAC.to_numpy(np.int64), called=v.CALLED.to_numpy(np.int64),
                  left=v.LEFT.to_numpy(np.float64), upper=pack(R), values=values, vectors=vectors, outside=outside)
    if following is not None:
        arrays["next"] = np.rint(following / STEP).astype(np.int16)
    with core_io.atomic_path(path) as temporary:
        with open(temporary, "wb") as handle:
            np.savez(handle, **arrays)


def complete(path: Path) -> bool:
    """Whether a region's file is there and whole (files are renamed into place when they are finished)."""
    return path.is_file() and zipfile.is_zipfile(path)


def write_regions(path: Path, reader: RegionReader, members: list[np.ndarray], numbers, neighbours, *, xp=np, log=None) -> int:
    """Write the regions `numbers` (ascending; positions in `members`, the .bim rows of each region). `neighbours` gives the
    region after each one on its chromosome, or None. Returns the number written; those already there are left alone."""
    before = {after: number for number, after in enumerate(neighbours) if after is not None}
    held: dict[int, LoadedVariants] = {}
    crossed: dict[int, np.ndarray] = {}              # by the first of the two regions
    written = 0
    for count, number in enumerate(numbers, start=1):
        if complete(region_file(path, number)):
            continue
        previous, after = before.get(number), neighbours[number]
        for old in [k for k in held if k not in (previous, number, after)]:
            del held[old]
        for old in [k for k in crossed if k not in (previous, number)]:
            del crossed[old]
        for k in (previous, number, after):
            if k is not None and k not in held:
                held[k] = reader.load(members[k])
        here = held[number]
        if len(here) < FEWEST:
            raise GenotypeError(f"region {number + 1} has {len(here)} variant(s) with variation; join it to a neighbour")
        R = reader.correlation(here)
        for one, two in ((previous, number), (number, after)):
            if one is not None and two is not None and one not in crossed:
                crossed[one] = reader.correlation(held[one], held[two])
        values, vectors = decompose(R, xp=xp)
        outside = np.zeros(values.size)
        if previous is not None:
            outside += np.square(crossed[previous] @ vectors, dtype=np.float64).sum(axis=0)
        if after is not None:
            outside += np.square(crossed[number].T @ vectors, dtype=np.float64).sum(axis=0)
        _write(region_file(path, number), here, R, values, vectors, outside / values, crossed.get(number) if after is not None else None)
        written += 1
        if log:
            log.info(f"region {number + 1}: {len(here)} variants, {values.size} directions ({count} of {len(numbers)})")
    return written


# ---------------------------------------------------------------- reading

@dataclass
class Region:
    """One region of a reference."""
    number: int
    values: np.ndarray
    vectors: np.ndarray
    outside: np.ndarray
    file: Path

    def __len__(self) -> int:
        return len(self.vectors)

    def matrix(self) -> np.ndarray:
        with np.load(self.file) as stored:
            return unpack(stored["upper"], len(self))


def _length(path: Path) -> int:
    with np.load(path) as z:
        return z["bp"].size


class Reference:
    def __init__(self, prefix: str | os.PathLike) -> None:
        self.path = directory(prefix)
        file = self.path / "manifest.json"
        if not file.is_file():
            raise ReferenceError(f"{file} is missing; --ld takes the --out of summit ldmatrix local")
        self.manifest = core_io.read_json(file)
        if self.manifest.get("summit_file") != KIND or int(self.manifest.get("schema", -1)) != SCHEMA:
            raise ReferenceError(f"{self.path} is not a reference of summit ldmatrix local that this version reads")
        self.regions = pd.DataFrame(self.manifest["regions"])
        self._first = None
        absent = [k + 1 for k in range(len(self.regions)) if not region_file(self.path, k).is_file()]
        if absent:
            raise ReferenceError(f"{self.path}: {len(absent)} of {len(self.regions)} regions are missing (the first is "
                                 f"{absent[0]}); run summit ldmatrix local again with the same options to add them")

    @property
    def people(self) -> int:
        return int(self.manifest["people"])

    def __len__(self) -> int:
        return len(self.regions)

    def neighbour(self, number: int) -> int | None:
        """The region after `number` on its chromosome."""
        after = number + 1
        return after if after < len(self) and self.regions.CHR.iloc[after] == self.regions.CHR.iloc[number] else None

    def all_variants(self) -> pd.DataFrame:
        """The variants of all regions, in order."""
        return pd.concat([self.variants(k) for k in range(len(self))], ignore_index=True)

    def first_variants(self) -> np.ndarray:
        """Row of all_variants() at which each region starts, and the end."""
        if self._first is None:
            self._first = np.cumsum([0] + [_length(region_file(self.path, k)) for k in range(len(self))])
        return self._first

    def across(self, number: int) -> np.ndarray:
        """Correlations of the variants of a region with those of the next one."""
        with np.load(region_file(self.path, number)) as stored:
            return stored["next"].astype(np.float32) * np.float32(STEP)

    def variants(self, number: int) -> pd.DataFrame:
        with np.load(region_file(self.path, number)) as z:
            return pd.DataFrame({"SNP": z["snp"].astype(str), "CHR": z["chr"].astype(str), "BP": z["bp"],
                                 "COUNTED": z["counted"].astype(str), "OTHER": z["other"].astype(str), "FREQ": z["freq"],
                                 "MAC": z["mac"], "CALLED": z["called"], "LEFT": z["left"]})

    def region(self, number: int) -> Region:
        file = region_file(self.path, number)
        with np.load(file) as z:
            return Region(number, z["values"], z["vectors"], z["outside"], file)
