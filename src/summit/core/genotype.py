"""PLINK genotype files: resolving a prefix, reading .bim and .fam, and opening a .bed for reading.

A .bed stores each variant as ceil(N / 4) bytes after a 3-byte header (variant-major). Two bits per person: 00 is
homozygous for the .bim column-5 allele (A1), 01 missing, 10 heterozygous, 11 homozygous for the column-6 allele (A2).

PLINK 2 files (.pgen, .pvar, .psam) can be read as a source of the same bytes: `PgenFile` repacks the hard calls that
pgenlib decodes, with ALT as A1 and REF as A2 (what plink2 --make-bed writes from the same files), so a reader of .bed
blocks reads either. Dosages become hard calls, as in plink2 --make-bed. The list of variants may be compressed (.pvar.zst).

A prefix with "@" for the chromosome (1 to 22, as in SUMMIT's other files) names one set of files per chromosome, of the
same people in the same order.
`JoinedFile` serves their variants as those of one file, chromosome after chromosome.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
import io
import os
from pathlib import Path
import struct
import warnings

import numpy as np
import pandas as pd

BED_MAGIC = bytes((0x6C, 0x1B, 0x01))
ZSTD_MAGIC = bytes((0x28, 0xB5, 0x2F, 0xFD))


class GenotypeError(ValueError):
    pass


@dataclass(frozen=True)
class BedFiles:
    prefix: str
    bed: str
    bim: str
    fam: str

    @property
    def variants(self) -> str:
        return self.bim

    @property
    def samples(self) -> str:
        return self.fam


@dataclass(frozen=True)
class PgenFiles:
    prefix: str
    pgen: str
    pvar: str
    psam: str

    @property
    def variants(self) -> str:
        return self.pvar

    @property
    def samples(self) -> str:
        return self.psam


@dataclass(frozen=True)
class JoinedFiles:
    """The files of a prefix with "@" for the chromosome, in the order of the chromosomes."""
    prefix: str
    parts: tuple[BedFiles | PgenFiles, ...]


PGEN_SUFFIXES = (".pgen", ".pvar", ".psam")


def open_bytes(path: str | os.PathLike):
    """A text file, opened for reading as bytes. A file compressed with zstd is known by its first bytes, whatever its name."""
    handle = open(path, "rb")
    if handle.peek(4)[:4] != ZSTD_MAGIC:
        return handle
    try:
        import zstandard
    except ImportError:
        handle.close()
        raise GenotypeError(f"{os.fspath(path)}: reading a .zst file needs the Python package zstandard (pip install "
                            "zstandard); plink2 --zst-decompress writes the plain file") from None
    return io.BufferedReader(zstandard.ZstdDecompressor().stream_reader(handle, read_across_frames=True))


def open_text(path: str | os.PathLike):
    return io.TextIOWrapper(open_bytes(path), encoding="utf-8")


def pvar_file(prefix: str) -> str:
    """The list of variants of a PLINK 2 prefix: PREFIX.pvar, or PREFIX.pvar.zst where only that exists."""
    plain = prefix + ".pvar"
    return plain + ".zst" if not Path(plain).is_file() and Path(plain + ".zst").is_file() else plain


def pgen_prefix(path: str | os.PathLike) -> str | None:
    """The prefix when `path` names PLINK 2 files: a .pgen, .pvar or .psam path, or a prefix that has a .pgen and no
    .bed. None otherwise."""
    raw = os.fspath(path)
    for suffix in (*PGEN_SUFFIXES, ".pvar.zst"):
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


def _resolve_joined(path: str, what: str) -> JoinedFiles:
    """The files of every chromosome that "@" finds, with a warning when some have none."""
    found, absent = {}, []
    for chromosome in range(1, 23):
        one = path.replace("@", str(chromosome))
        if any(Path(one + end).is_file() for end in ("", ".bed", ".pgen")):
            found[chromosome] = resolve_genotypes(one, what)
        else:
            absent.append(str(chromosome))
    if not found:
        raise GenotypeError(f"no genotype files at {path} with a chromosome (1 to 22) in place of @")
    if absent:
        warnings.warn(f"{path}: no files for chromosome {', '.join(absent)}; the run uses the other {len(found)}",
                      stacklevel=4)
    return JoinedFiles(os.path.abspath(path), tuple(found.values()))


def resolve_genotypes(path: str | os.PathLike, what: str = "This step") -> BedFiles | PgenFiles | JoinedFiles:
    """The PLINK 1 trio of a prefix, the PLINK 2 trio when `path` names PLINK 2 files (see pgen_prefix), or the files of
    every chromosome when it holds "@"."""
    if "@" in os.fspath(path):
        return _resolve_joined(os.fspath(path), what)
    prefix = pgen_prefix(path)
    if prefix is None:
        return resolve_bed(path, what)
    files = PgenFiles(*(os.path.abspath(p) for p in (prefix, prefix + ".pgen", pvar_file(prefix), prefix + ".psam")))
    missing = [p for p in (files.pgen, files.pvar, files.psam) if not Path(p).is_file()]
    if missing:
        raise GenotypeError(f"genotype prefix {prefix}: missing {', '.join(missing)}")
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


SEX = {"23": "X", "25": "X", "XY": "X", "PAR1": "X", "PAR2": "X", "24": "Y", "26": "MT", "M": "MT"}      # PLINK's other names


def chromosome_group(label: str) -> str:
    """One name for the names that PLINK gives a chromosome. The regions that X shares with Y count as X."""
    return SEX.get(str(label), str(label))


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


def _header_line(path: str | os.PathLike, starts: tuple[str, ...]) -> int | None:
    """Line number of the header of a PLINK 2 text file (after any ## lines), or None when it has no header."""
    with open_text(path) as handle:
        for number, line in enumerate(handle):
            if line.startswith("##"):
                continue
            return number if line.startswith(starts) else None
    return None


def read_pvar(path: str | os.PathLike) -> pd.DataFrame:
    """The variants of a .pvar as read_bim gives those of a .bim: columns CHR, SNP, CM, POS, A1 (the ALT allele) and A2
    (REF), in file order."""
    header = _header_line(path, ("#CHROM",))
    if header is None:
        raise GenotypeError(f"{path}: a .pvar starts with a #CHROM header line (after any ## lines)")
    with open_text(path) as handle:
        table = pd.read_csv(handle, sep=r"\s+", skiprows=header, header=0, dtype=str, keep_default_na=False,
                            na_filter=False)
    missing = [c for c in ("#CHROM", "POS", "ID", "REF", "ALT") if c not in table.columns]
    if missing:
        raise GenotypeError(f"{path}: the header has no column {', '.join(missing)}")
    if table.empty:
        raise GenotypeError(f"{path} lists no variants")
    multi = table["ALT"].str.contains(",", regex=False)
    if multi.any():
        raise GenotypeError(f"{path}: {int(multi.sum())} variant(s) have more than one ALT allele; keep biallelic "
                            "variants with plink2 --pfile PREFIX --max-alleles 2 --make-pgen --out NEW")
    pos = pd.to_numeric(table["POS"], errors="coerce")
    if pos.isna().any() or (pos < 0).any():
        raise GenotypeError(f"{path}: {int((pos.isna() | (pos < 0)).sum())} position(s) are not non-negative integers")
    cm = pd.to_numeric(table["CM"], errors="coerce").fillna(0.0) if "CM" in table.columns else np.zeros(len(table))
    return pd.DataFrame({
        "CHR": canonical_chromosome(table["#CHROM"]),
        "SNP": table["ID"].astype(str).to_numpy(),
        "CM": np.asarray(cm, dtype=np.float64),
        "POS": pos.to_numpy(np.int64),
        "A1": table["ALT"].astype(str).to_numpy(),
        "A2": table["REF"].astype(str).to_numpy(),
    })


def read_psam(path: str | os.PathLike) -> tuple[np.ndarray, np.ndarray]:
    """FID and IID of each sample of a .psam, as strings, in file order. FID is "0" when the file has no FID column
    (as SUMMIT's other PLINK 2 readers); a .psam without a header line is read as a .fam."""
    header = _header_line(path, ("#FID", "#IID"))
    if header is None:
        return read_fam(path)
    table = pd.read_csv(path, sep=r"\s+", skiprows=header, header=0, dtype=str, keep_default_na=False,
                        na_filter=False)
    table.columns = [c.lstrip("#") for c in table.columns]
    if table.empty:
        raise GenotypeError(f"{path} lists no samples")
    iid = table["IID"].to_numpy(dtype=object)
    fid = table["FID"].to_numpy(dtype=object) if "FID" in table.columns else np.full(iid.size, "0", dtype=object)
    keys = pd.Index([f"{f} {i}" for f, i in zip(fid, iid)], dtype=object)
    if keys.has_duplicates:
        raise GenotypeError(f"{path}: {int(keys.duplicated().sum())} sample(s) repeat an FID and IID")
    return fid, iid


def read_variants(files: BedFiles | PgenFiles | JoinedFiles) -> pd.DataFrame:
    if isinstance(files, JoinedFiles):
        return pd.concat([read_variants(part) for part in files.parts], ignore_index=True)
    return read_pvar(files.pvar) if isinstance(files, PgenFiles) else read_bim(files.bim)


def read_samples(files: BedFiles | PgenFiles | JoinedFiles) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(files, JoinedFiles):
        first, *others = files.parts
        fid, iid = read_samples(first)
        for part in others:
            other = read_samples(part)
            if not (np.array_equal(other[0], fid) and np.array_equal(other[1], iid)):
                raise GenotypeError(f"{part.samples} does not list the people of {first.samples} in the same order")
        return fid, iid
    return read_psam(files.psam) if isinstance(files, PgenFiles) else read_fam(files.fam)


def count_records(path: str | os.PathLike) -> int:
    """Lines of a .fam, .bim, .psam or .pvar, less the lines that start with # and empty ones."""
    with open_bytes(path) as handle:
        return sum(bool(line.strip()) and not line.startswith(b"#") for line in handle)


def dimensions(files: BedFiles | PgenFiles | JoinedFiles) -> tuple[int, int]:
    """Samples and variants, counted from the text files without parsing them (for plans and memory estimates)."""
    if isinstance(files, JoinedFiles):
        counts = [dimensions(part) for part in files.parts]
        return counts[0][0], sum(variants for _, variants in counts)
    return count_records(files.samples), count_records(files.variants)


def data_files(files: BedFiles | PgenFiles | JoinedFiles) -> tuple[str, ...]:
    """The .bed or .pgen file or files."""
    if isinstance(files, JoinedFiles):
        return tuple(path for part in files.parts for path in data_files(part))
    return (files.pgen if isinstance(files, PgenFiles) else files.bed,)


def open_genotypes(files: BedFiles | PgenFiles | JoinedFiles, n_samples: int, n_variants: int):
    """A reader of PLINK 1 bytes (``variant_bytes(start, stop)``) for any kind of files."""
    if isinstance(files, JoinedFiles):
        return JoinedFile(files, n_samples, n_variants)
    if isinstance(files, PgenFiles):
        return PgenFile(files.pgen, n_samples, n_variants)
    return BedFile(files.bed, n_samples, n_variants)


def _file_state(status: os.stat_result) -> tuple[int, int, int, int]:
    return status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns


class BedFile:
    """A .bed open for reading, its size checked against its people and variants."""

    def __init__(self, path: str | os.PathLike, n_samples: int, n_variants: int | None = None, *,
                 descriptor: int | None = None) -> None:
        """`descriptor` is the file already open, which stays the caller's; without `n_variants` the size gives it."""
        self.path = os.fspath(path)
        self.n_samples = int(n_samples)
        self.bytes_per_variant = (self.n_samples + 3) // 4
        self._opened = os.open(self.path, os.O_RDONLY) if descriptor is None else None
        self.descriptor = self._opened if descriptor is None else descriptor
        try:
            actual = os.fstat(self.descriptor).st_size
            self.n_variants = (actual - 3) // self.bytes_per_variant if n_variants is None else int(n_variants)
            expected = 3 + self.n_variants * self.bytes_per_variant
            if actual != expected:
                raise GenotypeError(
                    f"{self.path} has {actual} bytes, but its .fam ({self.n_samples} samples) and .bim "
                    f"({self.n_variants} variants) give {expected}; the three files do not belong together")
            if os.pread(self.descriptor, 3, 0) != BED_MAGIC:
                raise GenotypeError(f"{self.path} is not a variant-major PLINK 1 .bed (wrong first bytes)")
            self._state = _file_state(os.fstat(self.descriptor))
        except BaseException:
            self.close()
            raise

    @cached_property
    def data(self) -> np.ndarray:
        with open(os.dup(self.descriptor), "rb") as handle:
            return np.memmap(handle, dtype=np.uint8, mode="r")

    def variant_bytes(self, start: int, stop: int) -> np.ndarray:
        """The packed bytes of variants start..stop-1 as a (stop - start) x bytes_per_variant view."""
        offset = 3 + start * self.bytes_per_variant
        return self.data[offset: 3 + stop * self.bytes_per_variant].reshape(stop - start, self.bytes_per_variant)

    def read_into(self, out: np.ndarray, start: int, part: int = 0) -> None:
        """Copy the bytes of variants start, start + 1, ... into the rows of `out`. Threads may read at the same time,
        each with its own `part`."""
        view, done = memoryview(out).cast("B"), 0
        while done < len(view):
            count = os.preadv(self.descriptor, [view[done:]], 3 + start * self.bytes_per_variant + done)
            if count == 0:
                raise GenotypeError(f"{self.path} ends before its last variant")
            done += count

    def carriers(self, variant: int, part: int = 0):
        """None: a .bed holds every genotype."""
        return None

    def release(self, part: int) -> None:
        """Nothing is held for a thread."""

    def require_unchanged(self) -> None:
        """Raise when the file was modified since it was opened."""
        if _file_state(os.fstat(self.descriptor)) != self._state:
            raise GenotypeError(f"{self.path} changed while it was being read")

    def close(self) -> None:
        if self._opened is not None:
            os.close(self._opened)
            self._opened = None


class PgenFile:
    """The hard calls of a .pgen, served as PLINK 1 .bed bytes with ALT as A1, its dimensions checked against the
    .pvar and .psam."""

    def __init__(self, path: str | os.PathLike, n_samples: int, n_variants: int | None = None, chunk: int = 256) -> None:
        self.path = os.fspath(path)
        self.n_samples = int(n_samples)
        self.bytes_per_variant = (self.n_samples + 3) // 4
        self.chunk = max(1, int(chunk))
        self._parts: dict = {}
        found = int(self._part(0)[0].get_variant_ct())
        self._state = _file_state(os.stat(self.path))
        self.n_variants = found if n_variants is None else int(n_variants)
        if found != self.n_variants:
            raise GenotypeError(
                f"{self.path} holds {found} variants, but its .pvar lists "
                f"{self.n_variants}; the three files do not belong together")
        if pgen_has_dosages(self.path):
            warnings.warn(f"{self.path} holds dosages, and this step reads each as its nearest genotype", stacklevel=2)

    def _part(self, part: int):
        """A reader and its buffer. A pgenlib reader serves one thread at a time."""
        if part not in self._parts:
            try:
                import pgenlib
            except ImportError:  # pragma: no cover - pgenlib is a dependency
                raise GenotypeError("reading .pgen files needs pgenlib (python -m pip install pgenlib)") from None
            try:
                reader = pgenlib.PgenReader(os.fsencode(self.path), raw_sample_ct=self.n_samples)
            except Exception as error:
                raise GenotypeError(f"{self.path} cannot be read as a .pgen of {self.n_samples} samples "
                                    f"({error})") from None
            self._parts[part] = reader, np.empty((self.chunk, self.n_samples), dtype=np.int8)
        return self._parts[part]

    def carriers(self, variant: int, part: int = 0):
        """(people, counts, allele) of a variant that the file stores as the few people who differ from the rest, None for
        another: the samples that have a copy of `allele` (0 for A1, 1 for A2) or no call, in increasing order, and their
        copies, negative for no call."""
        reader = self._part(part)[0]
        for allele in (1, 0):                                                          # of the .pvar: ALT, REF
            if reader.has_sparse(variant, allele):
                return (*reader.read_sparse8(variant, allele), 1 - allele)
        return None

    def variant_bytes(self, start: int, stop: int) -> np.ndarray:
        """The PLINK 1 bytes of variants start..stop-1 as a (stop - start) x bytes_per_variant array."""
        out = np.empty((stop - start, self.bytes_per_variant), dtype=np.uint8)
        self.read_into(out, start)
        return out

    def read_into(self, out: np.ndarray, start: int, part: int = 0) -> None:
        """As `BedFile.read_into`."""
        from .. import gwldcore
        reader, buffer = self._part(part)
        for a in range(0, len(out), self.chunk):
            calls = buffer[: min(self.chunk, len(out) - a)]
            reader.read_range(start + a, start + a + len(calls), calls)       # ALT allele counts, -9 for a missing call
            gwldcore.pack_calls(calls, out[a: a + len(calls)])

    def release(self, part: int) -> None:
        """Free the reader and the buffer of one thread."""
        reader, _ = self._parts.pop(part, (None, None))
        if reader is not None:
            reader.close()

    def require_unchanged(self) -> None:
        """As `BedFile.require_unchanged`."""
        if _file_state(os.stat(self.path)) != self._state:
            raise GenotypeError(f"{self.path} changed while it was being read")

    def close(self) -> None:
        for reader, _ in self._parts.values():
            reader.close()
        self._parts = {}


class JoinedFile:
    """The variants of several files of the same people, served as those of one file."""

    def __init__(self, files: JoinedFiles, n_samples: int, n_variants: int | None = None) -> None:
        self.path, self.n_samples = files.prefix, int(n_samples)
        self.bytes_per_variant = (self.n_samples + 3) // 4
        self._files, self._current = [], {}
        try:
            for part in files.parts:
                self._files.append(open_genotypes(part, self.n_samples, dimensions(part)[1]))
        except BaseException:
            self.close()
            raise
        self._first = np.cumsum([0, *(file.n_variants for file in self._files)])
        self.n_variants = int(self._first[-1])
        if n_variants is not None and self.n_variants != int(n_variants):
            raise GenotypeError(f"{self.path}: the files hold {self.n_variants} variants, and {n_variants} are expected")

    def _pieces(self, start: int, stop: int):
        """The files that hold variants start..stop-1, each with its first and last such variant and their place."""
        k = int(np.searchsorted(self._first, start, side="right")) - 1
        while start < stop:
            first, end = int(self._first[k]), min(stop, int(self._first[k + 1]))
            if end > start:
                yield k, start - first, end - first, start
            start, k = end, k + 1

    def variant_bytes(self, start: int, stop: int) -> np.ndarray:
        """As `BedFile.variant_bytes`; a copy unless the variants lie in one .bed."""
        pieces = list(self._pieces(start, stop))
        if len(pieces) == 1 and isinstance(self._files[pieces[0][0]], BedFile):
            k, lo, hi, _ = pieces[0]
            return self._files[k].variant_bytes(lo, hi)
        out = np.empty((stop - start, self.bytes_per_variant), dtype=np.uint8)
        self.read_into(out, start)
        return out

    def read_into(self, out: np.ndarray, start: int, part: int = 0) -> None:
        """As `BedFile.read_into`. A thread holds the reader and buffer of one file at a time."""
        for k, lo, hi, place in self._pieces(start, start + len(out)):
            self._hold(k, part).read_into(out[place - start: place - start + hi - lo], lo, part)

    def _hold(self, k: int, part: int):
        held = self._current.get(part)
        if held is not None and held != k:
            self._files[held].release(part)
        self._current[part] = k
        return self._files[k]

    def carriers(self, variant: int, part: int = 0):
        (k, first, _, _), = self._pieces(variant, variant + 1)
        return self._hold(k, part).carriers(first, part)

    def require_unchanged(self) -> None:
        for file in self._files:
            file.require_unchanged()

    def close(self) -> None:
        for file in self._files:
            file.close()


class ParallelReader:
    """A BedFile, PgenFile or JoinedFile whose `read_into` splits a block of variants over threads."""

    def __init__(self, genotypes, threads: int = 4) -> None:
        self.genotypes, self.threads = genotypes, max(1, int(threads))
        self.n_samples, self.n_variants = genotypes.n_samples, genotypes.n_variants
        self.bytes_per_variant = genotypes.bytes_per_variant
        self._pool = ThreadPoolExecutor(self.threads, thread_name_prefix="summit-read")

    def read_into(self, out: np.ndarray, start: int) -> None:
        edges = np.linspace(0, len(out), min(len(out), self.threads) + 1).astype(int)
        list(self._pool.map(lambda part, lo, hi: self.genotypes.read_into(out[lo:hi], start + int(lo), part),
                            range(len(edges) - 1), edges[:-1], edges[1:]))

    def require_unchanged(self) -> None:
        self.genotypes.require_unchanged()

    def close(self) -> None:
        """Stop the threads; the file stays open."""
        self._pool.shutdown(wait=True, cancel_futures=True)


def pgen_has_dosages(path: str | os.PathLike) -> bool:
    """Whether any variant of a .pgen has dosages, from its header (PGEN specification, section 2.2)."""
    with open(path, "rb") as handle:
        magic, mode = handle.read(2), handle.read(1)
        if magic != BED_MAGIC[:2] or not mode:
            raise GenotypeError(f"{path} is not a .pgen file")
        if mode[0] in (1, 2):                                             # .bed, and fixed-width hard calls
            return False
        if mode[0] in (3, 4):                                             # fixed-width dosages
            return True
        if mode[0] not in (0x10, 0x11):
            raise GenotypeError(f"{path}: this kind of .pgen file (0x{mode[0]:02x}) is not supported")
        variants, _, control = struct.unpack("<IIB", handle.read(9))
        if control & 15 not in (4, 5, 6, 7):                              # record types without phase or dosage bits
            return False
        blocks = (variants + 65535) // 65536
        handle.seek(8 * blocks, 1)
        length_bytes, allele_bytes, flags = (control & 3) + 1, control >> 4 & 3, control >> 6 == 3
        for block in range(blocks):
            count = min(65536, variants - 65536 * block)
            if (np.frombuffer(handle.read(count), dtype=np.uint8) & 0x60).any():
                return True
            handle.seek(count * (length_bytes + allele_bytes) + (count + 7) // 8 * flags, 1)
    return False
