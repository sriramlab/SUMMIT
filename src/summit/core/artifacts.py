"""Kinds of SUMMIT files: how to recognize each, describe it, print the description, and which of its fields are counts
of people or alleles (for ``summit report FILE --release-check``).

``summit report FILE`` asks each registered kind in turn whether it recognizes FILE and uses the first that does.
Kinds of feature packages are registered by ``summit.commands.kinds`` (``summit report`` imports it); core registers
nothing itself, since it imports no feature package.

A kind declares:
- name and label: a short name, and what to call the file in messages;
- detect(path): whether the path is a file of this kind (cheap: headers and names, never the data of people);
- describe(path): a dict that ``--json`` prints;
- show(description, stream): print the description; returns the exit status (1 when a check fails);
- content(description): ``aggregate`` or ``participant-level``; a release check refuses the second;
- counts(description): the count fields (people per trait, cases, controls, overlaps) as ``Count`` rows;
- rare(path, minimum): further rows of a release check that need the arrays, such as the variants of each trait whose
  minor-allele count is below the minimum;
- model(path): the file read as a model (``core.model.Model``) for ``report --function`` and ``--model``;
- resolve(path): the file meant by a prefix (PREFIX -> PREFIX.sumstats), or None;
- engine(path): for files another command describes, that command line (``summit report`` runs it instead of show).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TextIO

from .io import PARTICIPANT_LEVEL, SHAREABLE

DEFAULT_MIN_COUNT = 20


@dataclass(frozen=True)
class Count:
    """One count field of a file: ``label`` names it (trait and quantity), ``value`` is the count. ``flag`` marks
    rows that are flagged whatever their value (a number of variants below the minimum minor-allele count)."""

    label: str
    value: int
    flag: bool = False


def _no_counts(description: dict) -> list[Count]:
    return []


def _aggregate(description: dict) -> str:
    return SHAREABLE


@dataclass(frozen=True)
class Kind:
    name: str
    label: str
    detect: Callable[[Path], bool]
    describe: Callable[[Path], dict]
    show: Callable[[dict, TextIO], int]
    content: Callable[[dict], str] = _aggregate
    counts: Callable[[dict], list] = _no_counts
    rare: Callable[[Path, int], list] | None = None
    model: Callable[[Path], Any] | None = None
    resolve: Callable[[Path], Path | None] | None = None
    engine: Callable[[Path], list] | None = None


KINDS: list[Kind] = []


def register(kind: Kind, *, before: str | None = None) -> Kind:
    """Add a kind; ``before`` puts it ahead of the named kind (detection takes the first match). Registering a name
    again replaces the earlier kind in place."""
    for i, existing in enumerate(KINDS):
        if existing.name == kind.name:
            KINDS[i] = kind
            return kind
    if before is not None:
        for i, existing in enumerate(KINDS):
            if existing.name == before:
                KINDS.insert(i, kind)
                return kind
        raise KeyError(f"no file kind {before!r} to register before")
    KINDS.append(kind)
    return kind


def get(name: str) -> Kind:
    for kind in KINDS:
        if kind.name == name:
            return kind
    raise KeyError(f"no file kind {name!r}")


def find(path: str | Path) -> tuple[Kind | None, Path]:
    """The kind of a file and the path it resolved to (a prefix given for PREFIX.sumstats, for example)."""
    path = Path(path)
    for kind in KINDS:
        try:
            if kind.detect(path):
                return kind, path
        except OSError:
            continue
    if not path.exists():
        for kind in KINDS:
            if kind.resolve is None:
                continue
            resolved = kind.resolve(path)
            if resolved is not None and kind.detect(resolved):
                return kind, resolved
    return None, path


def labels() -> list[str]:
    return [kind.label for kind in KINDS]


def release_check(kind: Kind, path: Path, minimum: int = DEFAULT_MIN_COUNT) -> tuple[list[str], bool]:
    """Lines of a release check of one file, and whether anything is flagged. Prints counts only: a participant-level
    file is refused without reading its values, and the count fields of an aggregate file below ``minimum`` (from 1;
    a count of zero discloses no one) are listed with their values."""
    description = kind.describe(path)
    content = kind.content(description)
    if content == PARTICIPANT_LEVEL:
        return ([f"{path}: participant-level ({kind.label}); it cannot be released (share aggregate outputs only)"],
                True)
    if content != SHAREABLE:
        return [f"{path}: {kind.label} not declared aggregate; it cannot be released as it is"], True
    rows = list(kind.counts(description))
    if kind.rare is not None:
        rows += list(kind.rare(path, minimum))
    flagged = [r for r in rows if r.flag or 0 < int(r.value) < minimum]
    lines = [f"{path}: {kind.label}, aggregate statistics only; {len(rows)} count field(s) checked against the "
             f"minimum {minimum}"]
    for r in flagged:
        lines.append(f"flagged: {r.label}: {int(r.value)}")
    lines.append("release check: " + (f"{len(flagged)} field(s) flagged; do not release this file as it is"
                                      if flagged else "nothing flagged"))
    return lines, bool(flagged)
