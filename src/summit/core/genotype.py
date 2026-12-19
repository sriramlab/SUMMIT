"""PLINK genotype files: resolving a prefix, reading .bim and .fam, and opening a .bed for reading.

A .bed stores each variant as ceil(N / 4) bytes after a 3-byte header (variant-major). Two bits per person: 00 is
homozygous for the .bim column-5 allele (A1), 01 missing, 10 heterozygous, 11 homozygous for the column-6 allele (A2).
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np
import pandas as pd

BED_MAGIC = bytes((0x6C, 0x1B, 0x01))


class GenotypeError(ValueError):
    pass


@dataclass(frozen=True)
class BedFiles:
    prefix: str
    bed: str
    bim: str
    fam: str


PGEN_SUFFIXES = (".pgen", ".pvar", ".psam")


def pgen_prefix(path: str | os.PathLike) -> str | None:
    """The prefix when `path` names PLINK 2 files: a .pgen, .pvar or .psam path, or a prefix that has a .pgen and no
    .bed. None otherwise."""
    raw = os.fspath(path)
    for suffix in PGEN_SUFFIXES:
        if raw.endswith(suffix):
            return raw[: -len(suffix)]
    if Path(raw + ".pgen").is_file() and not Path(raw + ".bed").is_file():
        return raw
    return None


def require_plink1(path: str | os.PathLike, what: str = "This step") -> None:
    """Refuse PLINK 2 input, with the conversion command, for readers of PLINK 1 files only."""
    prefix = pgen_prefix(path)
    if prefix is not None:
        raise GenotypeError(f"{what} reads PLINK 1 genotype files (.bed, .bim, .fam), and {os.fspath(path)} is in "
                            f"PLINK 2 format. Convert it once with: plink2 --pfile {prefix} --make-bed --out "
                            f"{prefix}_bed (dosages become hard calls), then give --geno {prefix}_bed")


def resolve_bed(path: str | os.PathLike, what: str = "This step") -> BedFiles:
    """The .bed/.bim/.fam trio of a prefix (a path ending in one of the three suffixes is accepted)."""
    require_plink1(path, what)
    raw = os.fspath(path)
    for suffix in (".bed", ".bim", ".fam"):
        if raw.endswith(suffix):
            raw = raw[: -len(suffix)]
            break
    files = BedFiles(os.path.abspath(raw), *(os.path.abspath(raw + s) for s in (".bed", ".bim", ".fam")))
    missing = [p for p in (files.bed, files.bim, files.fam) if not Path(p).is_file()]
    if missing:
        raise GenotypeError(f"genotype prefix {raw}: missing {', '.join(missing)}")
    return files


def canonical_chromosome(values) -> np.ndarray:
    """Chromosome labels without a 'chr' prefix, upper case, integers without leading zeros."""
    labels = pd.Series(values, dtype="string").str.strip().str.replace(r"^(?i:chr)", "", regex=True).str.upper()
    if labels.isna().any() or (labels == "").any():
        raise GenotypeError("chromosome labels must not be empty")
    numeric = pd.to_numeric(labels.astype(object), errors="coerce")     # float64 with NaN for X, Y, MT, ...
    out = labels.astype(str).to_numpy(dtype=object)
    integer = numeric.notna().to_numpy() & (numeric.fillna(0.5) % 1 == 0).to_numpy()
    out[integer] = numeric[integer].astype(np.int64).astype(str).to_numpy()
    return out.astype(str)


def read_bim(path: str | os.PathLike) -> pd.DataFrame:
    """Columns CHR, SNP, CM, POS, A1 (column 5) and A2 (column 6), in file order."""
    table = pd.read_csv(path, sep=r"\s+", header=None, dtype=str, keep_default_na=False, na_filter=False)
    if table.shape[1] != 6:
        raise GenotypeError(f"{path}: a .bim has 6 columns; this one has {table.shape[1]}")
    if table.empty:
        raise GenotypeError(f"{path} lists no variants")
    pos = pd.to_numeric(table[3], errors="coerce")
    if pos.isna().any() or (pos < 0).any():
        raise GenotypeError(f"{path}: {int((pos.isna() | (pos < 0)).sum())} position(s) are not non-negative integers")
    return pd.DataFrame({
        "CHR": canonical_chromosome(table[0]),
        "SNP": table[1].astype(str).to_numpy(),
        "CM": pd.to_numeric(table[2], errors="coerce").fillna(0.0).to_numpy(np.float64),
        "POS": pos.to_numpy(np.int64),
        "A1": table[4].astype(str).to_numpy(),
        "A2": table[5].astype(str).to_numpy(),
    })


def read_fam(path: str | os.PathLike) -> tuple[np.ndarray, np.ndarray]:
    """FID and IID of each sample, as strings, in file order."""
    table = pd.read_csv(path, sep=r"\s+", header=None, usecols=[0, 1], dtype=str, keep_default_na=False,
                        na_filter=False)
    if table.empty:
        raise GenotypeError(f"{path} lists no samples")
    fid, iid = table[0].to_numpy(dtype=object), table[1].to_numpy(dtype=object)
    keys = pd.Index([f"{f} {i}" for f, i in zip(fid, iid)], dtype=object)
    if keys.has_duplicates:
        raise GenotypeError(f"{path}: {int(keys.duplicated().sum())} sample(s) repeat an FID and IID")
    return fid, iid


class BedFile:
    """A read-only memory map of a .bed with its dimensions checked against the .bim and .fam."""

    def __init__(self, path: str | os.PathLike, n_samples: int, n_variants: int) -> None:
        self.path = os.fspath(path)
        self.n_samples = int(n_samples)
        self.n_variants = int(n_variants)
        self.bytes_per_variant = (self.n_samples + 3) // 4
        expected = 3 + self.n_variants * self.bytes_per_variant
        actual = os.path.getsize(self.path)
        if actual != expected:
            raise GenotypeError(
                f"{self.path} has {actual} bytes, but its .fam ({self.n_samples} samples) and .bim "
                f"({self.n_variants} variants) give {expected}; the three files do not belong together")
        with open(self.path, "rb") as handle:
            if handle.read(3) != BED_MAGIC:
                raise GenotypeError(f"{self.path} is not a variant-major PLINK 1 .bed (wrong first bytes)")
        self.data = np.memmap(self.path, dtype=np.uint8, mode="r")

    def variant_bytes(self, start: int, stop: int) -> np.ndarray:
        """The packed bytes of variants start..stop-1 as a (stop - start) x bytes_per_variant view."""
        offset = 3 + start * self.bytes_per_variant
        return self.data[offset: 3 + stop * self.bytes_per_variant].reshape(stop - start, self.bytes_per_variant)
