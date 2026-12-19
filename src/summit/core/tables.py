"""Participant tables (phenotypes, covariates, contexts) read with one rule for every command.

A table is whitespace-delimited with a header. The first columns identify people: ``FID IID`` (``#FID`` is accepted, as
PLINK 2 writes it) or ``IID`` alone (``#IID`` accepted). Every other column must hold numbers. The entries ``NA``, ``N/A``,
``na``, ``nan``, ``NaN``, an empty field and the number -9 are missing values (PLINK's convention); the list can be changed.
A column that holds text is refused unless it is named as categorical, in which case it is coded as indicator columns.

Error messages give column names and counts only. They never print an identifier or a value from the table.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

DEFAULT_MISSING: tuple[str, ...] = ("", "NA", "N/A", "na", "nan", "NaN", "-9")
MAX_CATEGORICAL_LEVELS = 200


class TableError(ValueError):
    """A participant table cannot be used as given. The message names columns and counts, never values."""


@dataclass(frozen=True)
class ParticipantTable:
    """Numeric columns of a participant table, one row per person, NaN where a value is missing."""

    source: str
    fid: np.ndarray
    iid: np.ndarray
    columns: tuple[str, ...]
    values: np.ndarray
    has_fid: bool = True
    categorical: dict = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        return int(self.iid.size)

    def column(self, name: str) -> np.ndarray:
        try:
            return self.values[:, self.columns.index(name)]
        except ValueError:
            raise TableError(f"{self.source}: no column named {name!r}") from None

    def select(self, names: Sequence[str]) -> "ParticipantTable":
        missing = [name for name in names if name not in self.columns]
        if missing:
            raise TableError(f"{self.source}: no column named {', '.join(map(repr, missing))}")
        index = [self.columns.index(name) for name in names]
        return ParticipantTable(self.source, self.fid, self.iid, tuple(names), self.values[:, index],
                                self.has_fid, {k: v for k, v in self.categorical.items() if k in names})

    def align(self, fid: Sequence[str], iid: Sequence[str]) -> tuple[np.ndarray, dict]:
        """Rows of this table in the order of the given people (for example a .fam), NaN for people not in the table.

        Returns the aligned values and counts: people matched, people of the table not among the given people.
        """
        if self.has_fid:
            target = person_keys(fid, iid)
            own = person_keys(self.fid, self.iid)
        else:
            target = pd.Index(np.asarray(iid, dtype=object))
            if target.has_duplicates:
                raise TableError(
                    f"{self.source} has no FID column, and the genotype samples repeat an IID; add an FID column so "
                    "that people can be matched")
            own = pd.Index(self.iid)
        position = own.get_indexer(target)
        out = np.full((target.size, len(self.columns)), np.nan)
        found = position >= 0
        out[found] = self.values[position[found]]
        counts = {"matched": int(found.sum()), "table_only": int(self.n_rows - found.sum()),
                  "given_only": int((~found).sum())}
        return out, counts


def person_keys(fid: Sequence[str], iid: Sequence[str]) -> pd.Index:
    """One key per person, "FID IID": identifiers come from whitespace-delimited files, so the space is unambiguous."""
    return pd.Index([f"{f} {i}" for f, i in zip(fid, iid)], dtype=object)


def _id_columns(header: list[str], source: str) -> tuple[list[str], bool]:
    first = [name.lstrip("#") for name in header[:2]]
    if first[:2] == ["FID", "IID"]:
        return header[:2], True
    if first[:1] == ["IID"]:
        return header[:1], False
    raise TableError(
        f"{source}: the header must start with FID IID (or #FID IID), or with IID alone; "
        f"it starts with {len(header)} column(s) whose first two are not FID and IID")


def _parse_numeric(series: pd.Series, missing: frozenset[str]) -> tuple[np.ndarray, int]:
    """Numbers of a text column with missing entries as NaN, and the count of entries that are neither."""
    # fields of a whitespace-delimited file carry no surrounding whitespace, so no stripping is needed
    is_missing = series.isin(missing).to_numpy()
    # copy=True: pandas 3 (copy-on-write) returns a read-only view, and callers write into this array
    numbers = pd.to_numeric(series.where(~is_missing), errors="coerce").to_numpy(dtype=np.float64, copy=True)
    bad = np.isnan(numbers) & ~is_missing
    # Spellings of NaN that pandas parses are only missing when listed; anything else unparsed is text.
    return numbers, int(bad.sum())


def read_table(path: str | os.PathLike, *, columns: Iterable[str] | None = None,
               categorical: Iterable[str] = (), missing: Iterable[str] = DEFAULT_MISSING,
               label: str = "table") -> ParticipantTable:
    """Read a participant table; ``columns`` limits it to the named value columns (in that order)."""
    source = f"{label} {os.fspath(path)}"
    try:
        raw = pd.read_csv(path, sep=r"\s+", dtype=str, keep_default_na=False, na_filter=False, comment=None)
    except pd.errors.EmptyDataError:
        raise TableError(f"{source} is empty") from None
    except pd.errors.ParserError as error:
        # The pandas message can quote a line of the file, so only the line count is kept.
        raise TableError(f"{source}: rows have different numbers of fields ({str(error).split(':', 1)[0]})") from None
    header = [str(name) for name in raw.columns]
    if len(set(header)) != len(header):
        dup = sorted({name for name in header if header.count(name) > 1})
        raise TableError(f"{source}: repeated column name(s) {', '.join(map(repr, dup))}")
    ids, has_fid = _id_columns(header, source)
    value_names = [name for name in header if name not in ids]
    if columns is not None:
        wanted = list(columns)
        absent = [name for name in wanted if name not in value_names]
        if absent:
            raise TableError(f"{source}: no column named {', '.join(map(repr, absent))}")
        value_names = wanted
    categorical = list(categorical)
    unknown = [name for name in categorical if name not in value_names]
    if unknown:
        raise TableError(f"{source}: --categorical names column(s) not in the table: {', '.join(map(repr, unknown))}")
    if raw.empty:
        raise TableError(f"{source} has a header but no rows")

    iid = raw[ids[-1]].to_numpy(dtype=object)
    fid = raw[ids[0]].to_numpy(dtype=object) if has_fid else iid.copy()
    keys = person_keys(fid, iid) if has_fid else pd.Index(iid)
    if keys.has_duplicates:
        raise TableError(f"{source}: {int(keys.duplicated().sum())} row(s) repeat a person already in the table")
    empty_ids = int(((fid == "") | (iid == "")).sum())
    if empty_ids:
        raise TableError(f"{source}: {empty_ids} row(s) have an empty identifier")

    missing_set = frozenset(str(token) for token in missing)
    minus_nine_missing = "-9" in missing_set
    out_names: list[str] = []
    out_columns: list[np.ndarray] = []
    text_columns: list[tuple[str, int]] = []
    infinite_columns: list[tuple[str, int]] = []
    levels_kept: dict[str, list[str]] = {}
    for name in value_names:
        if name in categorical:
            text = raw[name]
            observed = text[~text.isin(missing_set)]
            levels = sorted(observed.unique().tolist())
            if len(levels) > MAX_CATEGORICAL_LEVELS:
                raise TableError(
                    f"{source}: categorical column {name!r} has {len(levels)} levels, more than "
                    f"{MAX_CATEGORICAL_LEVELS}; a column with a level per person cannot be a covariate")
            counts = observed.value_counts()
            # The most common level is the reference; ties go to the first level in sorted order.
            reference = sorted(counts[counts == counts.max()].index.tolist())[0] if len(levels) else None
            levels_kept[name] = levels
            is_missing = text.isin(missing_set).to_numpy()
            for k, level in enumerate(levels):
                if level == reference:
                    continue
                indicator = (text.to_numpy() == level).astype(np.float64)
                indicator[is_missing] = np.nan
                out_names.append(f"{name}[{k}]")
                out_columns.append(indicator)
            continue
        numbers, n_text = _parse_numeric(raw[name], missing_set)
        if n_text:
            text_columns.append((name, n_text))
            continue
        n_inf = int(np.isinf(numbers).sum())
        if n_inf:
            infinite_columns.append((name, n_inf))
            continue
        if minus_nine_missing:
            numbers[numbers == -9.0] = np.nan
        out_names.append(name)
        out_columns.append(numbers)
    if text_columns:
        parts = "; ".join(f"{name!r} ({n} of {len(raw)} entries)" for name, n in text_columns)
        first = text_columns[0][0]
        raise TableError(
            f"{source}: column(s) holding text: {parts}. SUMMIT reads numbers only, with "
            f"{', '.join(repr(t) for t in sorted(missing_set) if t)} or an empty field as missing values. "
            f"Recode the column as numbers, or pass --categorical {first} to code it as indicator columns.")
    if infinite_columns:
        parts = "; ".join(f"{name!r} ({n} entries)" for name, n in infinite_columns)
        raise TableError(f"{source}: column(s) with infinite values: {parts}")
    values = np.column_stack(out_columns) if out_columns else np.empty((len(raw), 0))
    return ParticipantTable(source, fid, iid, tuple(out_names), np.ascontiguousarray(values, dtype=np.float64),
                            has_fid, levels_kept)


def read_keep(path: str | os.PathLike, *, label: str = "--keep") -> pd.Index:
    """People listed in a keep file: FID IID per line (PLINK), or one IID per line; a #FID/#IID header line is allowed.
    Returns person_keys (index named "FID IID") or IIDs."""
    source = f"{label} {os.fspath(path)}"
    rows = []
    with open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            fields = line.split()
            if not fields:
                continue
            if fields[0].lstrip("#") in ("FID", "IID") and not rows:
                continue
            rows.append(fields)
    if not rows:
        raise TableError(f"{source} lists nobody")
    widths = {len(fields) for fields in rows}
    if widths == {1}:
        index = pd.Index([fields[0] for fields in rows])
    elif min(widths) >= 2:
        index = person_keys([f[0] for f in rows], [f[1] for f in rows])
        index.name = "FID IID"
    else:
        raise TableError(f"{source}: lines have one and several fields mixed")
    return index.drop_duplicates()


def keep_mask(keep: pd.Index, fid: Sequence[str], iid: Sequence[str]) -> np.ndarray:
    """Boolean mask of the given people that are in a keep list."""
    if keep.name == "FID IID":
        target = person_keys(fid, iid)
    else:
        target = pd.Index(np.asarray(iid, dtype=object))
    return np.asarray(target.isin(keep))


def is_binary(values: np.ndarray) -> bool:
    """True when every observed value is 0 or 1 and both occur."""
    observed = values[np.isfinite(values)]
    return observed.size > 0 and bool(np.all((observed == 0) | (observed == 1))) and 0 < observed.sum() < observed.size


def binary_coding(values: np.ndarray) -> np.ndarray:
    """0/1 coding of a case-control column: 0/1 kept; PLINK's 1 = control, 2 = case recoded; anything else refused."""
    observed = values[np.isfinite(values)]
    codes = set(np.unique(observed).tolist())
    if codes <= {0.0, 1.0}:
        return values.copy()
    if codes <= {1.0, 2.0}:
        return values - 1.0
    raise TableError("a binary trait must be coded 0/1 (control/case) or 1/2 (PLINK); this column has other values")
