"""Participant tables (phenotypes, covariates, contexts) read with one rule for every command.

A table is delimited by tabs or by other whitespace and has a header. The first columns identify people: ``FID IID``
(``#FID`` is accepted, as PLINK 2 writes it) or ``IID`` alone (``#IID`` accepted). Every other column must hold numbers. The
entries ``NA``, ``N/A``, ``na``, ``nan``, ``NaN``, an empty field (between tabs) and the number -9 are missing values
(PLINK's convention); the list can be changed, and a number in it is missing however it is written. A column that holds text
is refused unless it is named as categorical, in which case it is coded as indicator columns. A table of repeated
measurements (``read_repeated``) has one row per reading, so a person's identifiers appear on several rows.

Error messages give column names and counts only. They never print an identifier or a value from the table.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import io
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
        return replace(self, columns=tuple(names), values=self.values[:, index],
                       categorical={k: v for k, v in self.categorical.items() if k in names})

    def find(self, fid: Sequence[str], iid: Sequence[str]) -> np.ndarray:
        """The position of each given person (for example of a .fam) among the people of this table, -1 when absent."""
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
        return own.get_indexer(target)

    def align(self, fid: Sequence[str], iid: Sequence[str]) -> tuple[np.ndarray, dict]:
        """Rows of this table in the order of the given people (for example a .fam), NaN for people not in the table.

        Returns the aligned values and counts: people matched, people of the table not among the given people.
        """
        position = self.find(fid, iid)
        out = np.full((position.size, len(self.columns)), np.nan)
        found = position >= 0
        out[found] = self.values[position[found]]
        counts = {"matched": int(found.sum()), "table_only": int(self.n_rows - found.sum()),
                  "given_only": int((~found).sum())}
        return out, counts


@dataclass(frozen=True)
class RepeatedTable(ParticipantTable):
    """A table with one row per reading: ``fid`` and ``iid`` list each person once, ``person`` is the position in them of
    each row's person, and ``values`` has one row per reading."""

    person: np.ndarray | None = None

    @property
    def n_readings(self) -> int:
        return int(self.person.size)

    def align(self, fid: Sequence[str], iid: Sequence[str]) -> tuple[np.ndarray, dict]:
        """For each reading, the position of its person among the given people (-1 when absent), and counts of people."""
        position = self.find(fid, iid)
        found = position >= 0
        given = np.full(self.n_rows, -1, dtype=np.int64)
        given[position[found]] = np.flatnonzero(found)
        counts = {"matched": int(found.sum()), "table_only": int(self.n_rows - found.sum()),
                  "given_only": int((~found).sum())}
        return given[self.person], counts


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


def _numbers(series: pd.Series, missing: Iterable[str]) -> tuple[np.ndarray, int]:
    """Numbers of a column with missing entries as NaN, and the count of entries that are text. A number listed as missing
    is missing however it is written (-9 and -9.0). pandas keeps a column as it was written when an entry is text (or an
    integer beyond 64 bits), and reads True and False as logical values, which are text here."""
    if series.dtype.kind in "iuf":
        # copy=True: pandas 3 (copy-on-write) returns a read-only view, and callers write into this array
        return series.to_numpy(dtype=np.float64, copy=True), 0
    if pd.api.types.infer_dtype(series, skipna=True) == "boolean":
        return np.full(len(series), np.nan), int(series.notna().sum())
    series = series.mask(series.isin(list(missing)))
    numbers = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=True)
    # Spellings of NaN that are not listed as missing are text, like anything else that is not a number.
    text = int((np.isnan(numbers) & series.notna().to_numpy()).sum())
    codes = pd.to_numeric(pd.Series(list(missing), dtype=object), errors="coerce").dropna()
    numbers[np.isin(numbers, codes.to_numpy(dtype=np.float64))] = np.nan
    return numbers, text


def _header(path: str | os.PathLike | io.BytesIO, source: str) -> tuple[list[str], str]:
    """The column names and the delimiter: a tab when the header is delimited by tabs alone, else any whitespace. A first
    row with more fields than the header is refused here, because pandas would take its first field for a row name."""
    names = []
    for delimiter in ("\t", r"\s+"):
        if isinstance(path, io.BytesIO):
            path.seek(0)
        try:
            row = pd.read_csv(path, sep=delimiter, header=None, nrows=1, dtype=str, keep_default_na=False)
        except pd.errors.EmptyDataError:
            raise TableError(f"{source} is empty") from None
        names.append([str(name) for name in row.iloc[0]])
    header = names[1]
    if len(set(header)) != len(header):
        dup = sorted({name for name in header if header.count(name) > 1})
        raise TableError(f"{source}: repeated column name(s) {', '.join(map(repr, dup))}")
    delimiter = "\t" if names[0] == header else r"\s+"
    if isinstance(path, io.BytesIO):
        path.seek(0)
    try:
        pd.read_csv(path, sep=delimiter, header=None, nrows=2, dtype=str, keep_default_na=False)
    except pd.errors.ParserError:
        raise TableError(f"{source}: rows have more fields than the header") from None
    if isinstance(path, io.BytesIO):
        path.seek(0)
    return header, delimiter


def _read(path: str | os.PathLike, columns: Iterable[str] | None, categorical: Iterable[str], missing: Iterable[str],
          source: str) -> tuple[pd.DataFrame, list[str], bool, list[str], list[str]]:
    """The table with its identifier and categorical columns as text and the missing entries of the numeric ones as NaN.
    Returns the frame, the identifier columns, whether there is an FID, and the value and categorical columns."""
    if not os.path.isfile(path) and os.path.exists(path):        # a pipe can be read once
        with open(path, "rb") as handle:
            path = io.BytesIO(handle.read())
    header, delimiter = _header(path, source)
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
    # Every column is read, also those not asked for: with usecols pandas would not notice a row with too many fields.
    # The last column stays text when the delimiter is whitespace, so that a row with too few fields shows as "" there.
    text = {*ids, *categorical, *(header[-1:] if delimiter != "\t" else ())}
    try:
        raw = pd.read_csv(path, sep=delimiter, dtype={name: str for name in text}, keep_default_na=False,
                          na_values={name: list(missing) for name in header if name not in text}, low_memory=False)
    except pd.errors.ParserError as error:
        # The pandas message can quote a line of the file, so only the line count is kept.
        raise TableError(f"{source}: rows have different numbers of fields ({str(error).split(':', 1)[0]})") from None
    if raw.empty:
        raise TableError(f"{source} has a header but no rows")
    short = int((raw[header[-1]] == "").sum()) if delimiter != "\t" else 0
    if short:
        raise TableError(f"{source}: {short} row(s) have fewer fields than the header; write NA for a missing value, or "
                         "delimit the table by tabs")
    return raw, ids, has_fid, value_names, categorical


def _people(raw: pd.DataFrame, ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    iid = raw[ids[-1]].to_numpy(dtype=object)
    return (raw[ids[0]].to_numpy(dtype=object) if len(ids) > 1 else iid.copy()), iid


def _check_people(fid: np.ndarray, iid: np.ndarray, source: str) -> None:
    spaced = sum(" " in f or " " in i for f, i in zip(fid, iid))
    if spaced:
        raise TableError(f"{source}: the header is delimited by tabs, but {spaced} row(s) are delimited by spaces")
    empty_ids = int(((fid == "") | (iid == "")).sum())
    if empty_ids:
        raise TableError(f"{source}: {empty_ids} row(s) have an empty identifier")


def read_table(path: str | os.PathLike, *, columns: Iterable[str] | None = None,
               categorical: Iterable[str] = (), missing: Iterable[str] = DEFAULT_MISSING,
               label: str = "table") -> ParticipantTable:
    """Read a participant table; ``columns`` limits it to the named value columns (in that order)."""
    source = f"{label} {os.fspath(path)}"
    raw, ids, has_fid, value_names, categorical = _read(path, columns, categorical, missing, source)
    fid, iid = _people(raw, ids)
    _check_people(fid, iid, source)
    keys = person_keys(fid, iid) if has_fid else pd.Index(iid)
    if keys.has_duplicates:
        raise TableError(f"{source}: {int(keys.duplicated().sum())} row(s) repeat a person already in the table")
    names, values, levels = _values(raw, value_names, categorical, missing, source)
    return ParticipantTable(source, fid, iid, names, values, has_fid, levels)


def read_repeated(path: str | os.PathLike, *, columns: Iterable[str] | None = None, categorical: Iterable[str] = (),
                  missing: Iterable[str] = DEFAULT_MISSING, label: str = "table") -> RepeatedTable:
    """Read a table of repeated measurements, one row per reading, with the rules of ``read_table``."""
    source = f"{label} {os.fspath(path)}"
    raw, ids, has_fid, value_names, categorical = _read(path, columns, categorical, missing, source)
    fid, iid = _people(raw, ids)
    person, first = pd.factorize(iid)
    if has_fid:
        family, _ = pd.factorize(fid)
        person, first = pd.factorize(person.astype(np.int64) * (int(family.max()) + 1) + family)
    row = np.empty(len(first), dtype=np.int64)
    row[person[::-1]] = np.arange(person.size)[::-1]              # the first row of each person
    _check_people(fid[row], iid[row], source)
    names, values, levels = _values(raw, value_names, categorical, missing, source)
    return RepeatedTable(source, fid[row], iid[row], names, values, has_fid, levels, person)


def _values(raw: pd.DataFrame, value_names: list[str], categorical: list[str], missing: Iterable[str],
            source: str) -> tuple[tuple[str, ...], np.ndarray, dict]:
    """Names and numbers of the value columns, categorical ones as indicators, and the levels of the categorical ones."""
    missing_set = frozenset(str(token) for token in missing)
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
        numbers, n_text = _numbers(raw[name], missing_set)
        if n_text:
            text_columns.append((name, n_text))
            continue
        n_inf = int(np.isinf(numbers).sum())
        if n_inf:
            infinite_columns.append((name, n_inf))
            continue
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
    return tuple(out_names), np.ascontiguousarray(values, dtype=np.float64), levels_kept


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
