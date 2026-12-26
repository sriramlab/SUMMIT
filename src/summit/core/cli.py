"""Pieces shared by the commands of SUMMIT: the status levels, the specification file (--spec, --dump-spec), the
running options and the --dry-run listing.

A command line reads ``summit COMMAND [KEYWORD ...] --option value ...``. Keywords name model components and come
before the first option; options name data and settings, with the same names in every command.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable, Iterable, Sequence

VALIDATED = "validated"
EXPERIMENTAL = "experimental"
REFUSED = "refused"

# The keywords, the routes and the status of each combination are declared by the commands
# (summit.commands.registry); this module holds the pieces that do not depend on them.


class CommandError(Exception):
    """A command cannot run as asked. The message says what to change."""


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


def read_spec(path: str | os.PathLike, command: str, vocabulary: Sequence[str]) -> tuple[list[str], dict]:
    import tomllib

    with open(path, "rb") as handle:
        data = tomllib.load(handle)
    if data.get("command") != command:
        raise CommandError(f"{path} is a specification for summit {data.get('command')!r}, not summit {command}")
    keywords = list(data.get("keywords", []))
    for word in keywords:
        if word not in vocabulary:
            raise CommandError(f"{path}: unknown keyword {word!r}")
    return keywords, dict(data.get("options", {}))


def parse(parser: argparse.ArgumentParser, command: str, argv: Sequence[str], split: Callable,
          vocabulary: Sequence[str]) -> tuple[list[str], argparse.Namespace]:
    """Keywords (``split`` separates them from the options) and options of a command line; values from --spec fill
    what the command line leaves out."""
    keywords, rest = split(argv)
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--spec")
    known, _ = probe.parse_known_args(rest)
    if known.spec:
        spec_keywords, options = read_spec(known.spec, command, vocabulary)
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


def add_cohort_options(parser: argparse.ArgumentParser, hidden: Callable = lambda text: text) -> None:
    """The options of a command that reads genotypes, traits and covariates (summit.core.cohort.read_cohort)."""
    data = parser.add_argument_group("data")
    data.add_argument("--geno", help="PLINK 1 genotype files: PREFIX for PREFIX.bed, .bim and .fam (or PREFIX.pgen "
                                     "for PLINK 2 files, read as hard calls with ALT as A1)")
    data.add_argument("--pheno", help="phenotype table: FID IID (or IID) then one column per trait")
    data.add_argument("--trait", action="append", metavar="NAME",
                      help="trait column(s) to analyze; repeat or separate with commas (default: every column)")
    data.add_argument("--covar", help="covariate table: FID IID (or IID) then one column per covariate")
    data.add_argument("--covariates", action="append", metavar="NAME",
                      help="covariate column(s) to use (default: every column)")
    data.add_argument("--categorical", action="append", metavar="NAME",
                      help="covariate column(s) holding categories, coded as indicator columns")
    data.add_argument("--keep", help="file of people to analyze: FID IID per line, or IID")
    data.add_argument("--missing-values", default=None, metavar="LIST",
                      help=hidden("entries read as missing, comma-separated (default: empty, NA, N/A, na, nan, NaN, -9)"))


def parse_part(text: str) -> tuple[int, int]:
    """K and N of ``--part K/N`` (1 <= K <= N): one of N parts of a run, as in a cluster array."""
    import re

    match = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", str(text))
    if not match:
        raise CommandError(f"--part {text}: give K/N, as in --part 3/10 for the third of ten parts")
    k, n = int(match.group(1)), int(match.group(2))
    if n < 1 or not 1 <= k <= n:
        raise CommandError(f"--part {text}: K must be between 1 and N")
    return k, n


def part_label(k: int, n: int) -> str:
    """part-K-of-N with K zero-padded to the width of N (part-03-of-10), so that the parts sort in order."""
    return f"part-{k:0{len(str(n))}d}-of-{n}"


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


def safe_environment_suffix(name: str) -> str:
    """Return a stable filename component for an environment column name."""
    suffix = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._-")
    if not suffix:
        raise ValueError(f"Environment name {name!r} has no safe filename characters.")
    return suffix


def output_parent_ok(out: str) -> None:
    parent = Path(out).parent
    if str(parent) and not parent.exists():
        parent.mkdir(parents=True, exist_ok=True)
