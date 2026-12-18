"""Pieces shared by the commands of SUMMIT: model keywords, the status of each combination, the specification file
(--spec, --dump-spec) and the --dry-run listing.

A command line reads ``summit COMMAND [KEYWORD ...] --option value ...``. Keywords name model components and come
before the first option; options name data and settings, with the same names in every command.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
from typing import Any, Iterable, Sequence

KEYWORDS = ("gxe", "nxe", "quantile", "binary", "relatives", "direct", "ancestry", "admixed")

VALIDATED = "validated"
EXPERIMENTAL = "experimental"
REFUSED = "refused"

# (command, keywords) -> (status, note). Keyword sets are sorted tuples. Combinations missing from the table are
# refused with the note "not available".
_SIM = "checked in simulations only"
STATUS: dict[tuple[str, tuple[str, ...]], tuple[str, str]] = {
    ("ldscore", ()): (VALIDATED, "randomized LD scores, genome-wide or by SNP class"),
    ("ldscore", ("relatives",)): (VALIDATED, "LD scores with the related pairs' share"),
    ("ldscore", ("gxe",)): (VALIDATED, "one context per model, one model per context column; models with several "
                                       "contexts at once run through the Python API"),
    ("ldscore", ("binary",)): (EXPERIMENTAL, "reference moments for a pair of traits, binary or "
                                               "quantitative; " + _SIM),
    ("ldscore", ("ancestry",)): (EXPERIMENTAL, "local-ancestry markers; " + _SIM),
    ("ldscore", ("admixed",)): (EXPERIMENTAL, "LD scores of an admixed sample composed from source panels; " + _SIM),
    ("ldmatrix", ("admixed",)): (EXPERIMENTAL, "regional LD of an admixed sample composed from source panels; " + _SIM),
    ("sumstats", ()): (VALIDATED, "least squares per trait, the same estimates as plink2 --glm"),
    ("sumstats", ("binary",)): (EXPERIMENTAL, "logistic score test with saddlepoint P values and Firth estimates; "
                                              "P values match regenie's on simulated data, not checked on real "
                                              "data"),
    ("sumstats", ("gxe",)): (VALIDATED, "additive and interaction statistics for one context per model"),
    ("sumstats", ("quantile",)): (VALIDATED, "the 11 rank functions of a trait and their summary statistics"),
    ("sumstats", ("relatives",)): (VALIDATED, "the related pairs' part of the statistics"),
    ("sumstats", ("ancestry",)): (EXPERIMENTAL, "statistics per local-ancestry track; " + _SIM),
    ("sumstats", ("binary", "quantile")): (REFUSED, "ranks of a 0/1 trait are not defined; use binary alone"),
    ("fit", ()): (VALIDATED, "heritability and genetic correlation"),
    ("fit", ("relatives",)): (VALIDATED, "heritability and genetic correlation keeping related people"),
    ("fit", ("gxe",)): (VALIDATED, "G×E and context-dependent noise for one context"),
    ("fit", ("binary",)): (VALIDATED, "liability-scale heritability by PCGC; the cross-trait step is experimental"),
    ("fit", ("binary", "gxe")): (EXPERIMENTAL, "liability-scale G×E by PCGC; " + _SIM),
    ("fit", ("quantile",)): (VALIDATED, "genetic correlations among the rank functions of a trait"),
    ("fit", ("direct",)): (EXPERIMENTAL, "direct genetic effects from sibships; " + _SIM),
    ("fit", ("ancestry",)): (EXPERIMENTAL, "genetic correlation across local-ancestry tracks; " + _SIM),
    ("fit", ("binary", "quantile")): (REFUSED, "ranks of a 0/1 trait are not defined; use binary alone"),
    ("fit", ("gxe", "relatives")): (REFUSED, "the G×E model does not include related pairs; drop related people, or "
                                             "fit relatives without gxe"),
    ("fit", ("ancestry", "gxe")): (REFUSED, "the G×E model does not include local-ancestry tracks"),
    ("propagate", ()): (EXPERIMENTAL, "checked in simulations; on real data the level and aligned spread are "
                                      "predicted, the heritability of the spread is not"),
    ("report", ()): (VALIDATED, "describes and checks SUMMIT files"),
    ("report", ("quantile",)): (VALIDATED, "tests on a cross-quantile genetic matrix"),
    ("report", ("gxe",)): (VALIDATED, "describes and checks a G×E reference"),
    ("pgs", ()): (VALIDATED, "polygenic-score weights and scores"),
    ("epistasis", ()): (EXPERIMENTAL, "genotype-by-genotype interaction tests; " + _SIM),
}


class CommandError(Exception):
    """A command cannot run as asked. The message says what to change."""


def split_keywords(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    """Leading tokens that are keywords, and the rest of the command line."""
    tokens = list(argv)
    keywords = []
    while tokens and not tokens[0].startswith("-"):
        word = tokens[0]
        if word not in KEYWORDS:
            if os.path.exists(word) or "/" in word or "." in word:
                break  # a file argument (summit report gxe FILE)
            raise CommandError(f"unknown keyword {word!r}; keywords are {', '.join(KEYWORDS)}")
        if word in keywords:
            raise CommandError(f"keyword {word!r} is given twice")
        keywords.append(tokens.pop(0))
    return keywords, tokens


def status(command: str, keywords: Iterable[str]) -> tuple[str, str]:
    key = (command, tuple(sorted(keywords)))
    return STATUS.get(key, (REFUSED, "not available"))


def check_status(command: str, keywords: Sequence[str], log=None) -> str:
    """Refuse combinations that are not defined; note experimental ones in the log. Returns the status."""
    state, note = status(command, keywords)
    words = " ".join(keywords) if keywords else "(no keyword)"
    if state == REFUSED:
        raise CommandError(f"summit {command} {words}: {note}")
    if state == EXPERIMENTAL and log is not None:
        log.warn(f"summit {command} {words} is experimental: {note}")
    return state


# ------------------------------------------------------------------------------------------- specification files
def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("a specification cannot hold NaN or infinite values")
        return repr(value)
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    raise TypeError(f"cannot write {type(value).__name__} to a specification")


def write_spec(path: str | os.PathLike, command: str, keywords: Sequence[str], options: dict) -> None:
    """The full specification of a run as TOML: what --spec reads back. Options left unset are not written."""
    from . import io as core_io

    lines = [f"# summit {command}: replay with  summit {command} --spec {os.fspath(path)}",
             f"command = {_toml_value(command)}", f"keywords = {_toml_value(list(keywords))}", "", "[options]"]
    for key in sorted(options):
        value = options[key]
        if value is None:
            continue
        lines.append(f"{key} = {_toml_value(value)}")
    core_io.atomic_write_text(path, "\n".join(lines) + "\n")


def read_spec(path: str | os.PathLike, command: str) -> tuple[list[str], dict]:
    import tomllib

    with open(path, "rb") as handle:
        data = tomllib.load(handle)
    if data.get("command") != command:
        raise CommandError(f"{path} is a specification for summit {data.get('command')!r}, not summit {command}")
    keywords = list(data.get("keywords", []))
    for word in keywords:
        if word not in KEYWORDS:
            raise CommandError(f"{path}: unknown keyword {word!r}")
    return keywords, dict(data.get("options", {}))


def parse(parser: argparse.ArgumentParser, command: str, argv: Sequence[str]) -> tuple[list[str], argparse.Namespace]:
    """Keywords and options of a command line; values from --spec fill what the command line leaves out."""
    keywords, rest = split_keywords(argv)
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--spec")
    known, _ = probe.parse_known_args(rest)
    if known.spec:
        spec_keywords, options = read_spec(known.spec, command)
        dests = {action.dest for action in parser._actions}
        unknown = sorted(set(options) - dests)
        if unknown:
            raise CommandError(f"{known.spec}: unknown option(s) {', '.join(unknown)} for summit {command}")
        parser.set_defaults(**options)
        keywords = keywords or spec_keywords
    args = parser.parse_args(rest)
    return keywords, args


def spec_options(args: argparse.Namespace, skip: Iterable[str] = ("spec", "dump_spec", "dry_run")) -> dict:
    skip = set(skip)
    return {key: value for key, value in vars(args).items() if key not in skip}


# ---------------------------------------------------------------------------------------------- shared options
def add_run_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("running")
    group.add_argument("--out", required=False, help="output prefix")
    group.add_argument("--threads", type=int, default=None, help="threads (default: every CPU this process may use)")
    group.add_argument("--memory-gib", type=float, default=None, help="memory to use, in GiB (default: what is free)")
    group.add_argument("--overwrite", action="store_true", help="replace an existing output")
    group.add_argument("--quiet", action="store_true", help="write the log to the file only")
    group.add_argument("--dry-run", action="store_true",
                       help="list the steps, inputs and resources, and the status of the analysis; run nothing")
    group.add_argument("--spec", help="read the options from a specification file (the command line wins)")
    group.add_argument("--dump-spec", metavar="FILE", help="write the full specification of this run to FILE")


def split_list(values: Sequence[str] | None) -> list[str] | None:
    """Names given as repeated options and/or comma-separated lists."""
    if values is None:
        return None
    out = []
    for value in values:
        out.extend(part for part in str(value).split(",") if part)
    return out


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} TB"


def print_plan(lines: Sequence[str], stream=None) -> None:
    stream = stream or sys.stdout
    for line in lines:
        print(line, file=stream)
    print("nothing was run (--dry-run)", file=stream)


def count_lines(path: str | os.PathLike) -> int:
    """Lines of a text file (for the sizes in --dry-run; reads no content into memory)."""
    n = 0
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            n += block.count(b"\n")
    return n


def table_columns(path: str | os.PathLike) -> list[str]:
    """Header of a participant table (column names only)."""
    with open(path, "rt", encoding="utf-8") as handle:
        return handle.readline().split()


def output_parent_ok(out: str) -> None:
    parent = Path(out).parent
    if str(parent) and not parent.exists():
        parent.mkdir(parents=True, exist_ok=True)
