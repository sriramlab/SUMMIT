"""summit report: describe and check a SUMMIT output. Reads SUMMIT files only, never genotypes or participant tables."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Sequence

from .kinds import _print_sumstats, describe_sumstats  # noqa: F401  (kept importable from here)

DESCRIPTION = """\
Describe a SUMMIT output and check that it is complete: what made it, from which inputs, with which options, and
per trait the number of people and of variants with statistics. It reads the PREFIX.sumstats directories written by
summit sumstats, run records OUT.run.json, model files OUT.model.npz, and the fits that read as models (h2 and rg
replicate dumps OUT.TRAIT.jack and OUT.rg.jack, G×E fits OUT.gxe.fit.json, cross-quantile matrices OUT.gmat.npz and
SUMMIT-GxE fit.npz files), and the direction.json files of summit epistasis train-direction; polygenic-score weights
and G×E references go to their own inspect commands. Given the PREFIX of a GWAS run in parts (summit sumstats --part
K/N --out PREFIX), it lists which parts are done, failed and missing; given the directory of a run with --each TABLE,
which units are done, failed and missing.

--function NAME=EXPR estimates a function of a model's parameters with its standard error, like lincom and nlcom:
numbers, parameter names, group elements such as omega['age', 'age'] or omega[1, 1], + - * / ** and parentheses,
unary minus, and sqrt, log, exp, abs. With --model LABEL=PATH, LABEL.NAME is a parameter of that model; models
fitted on the same jackknife blocks pair their replicates, and otherwise the SE assumes independent fits.

--release-check lists the counts of people in an aggregate file that are below --min-count (and, for summary
statistics, the number of variants of each trait with a minor-allele count below it); it refuses files with data on
people. It exits 0 when nothing is flagged and 1 otherwise.

examples:
  summit report out/gwas.sumstats
  summit report out/gwas.sumstats --json
  summit report out/gwas.sumstats --release-check --min-count 20
  summit report out/gwas
  summit report fits/gxe
  summit report fits/ldl.model.npz
  summit report fits/ldl.model.npz --function ratio="omega['age', 'age'] / omega[0, 0]" --out fits/ldl
  summit report --model men=fits/men.ldl.jack --model women=fits/women.ldl.jack \\
      --function "diff=men.total_h2 - women.total_h2"
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="summit report", description=DESCRIPTION,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="?", default=None, help="a SUMMIT output, such as PREFIX.sumstats")
    parser.add_argument("--json", action="store_true", help="print the description (or the functions) as JSON")
    parser.add_argument("--function", action="append", default=[], metavar="NAME=EXPR",
                        help="a function of the model's parameters to estimate with its SE (repeat for several)")
    parser.add_argument("--model", action="append", default=[], metavar="LABEL=PATH",
                        help="a further model whose parameters --function uses as LABEL.NAME (repeat for several)")
    parser.add_argument("--out", default=None, metavar="PREFIX",
                        help="with --function, also write the table to PREFIX.functions.tsv")
    parser.add_argument("--release-check", action="store_true",
                        help="list the count fields below --min-count; exit 1 when any is flagged")
    parser.add_argument("--min-count", type=int, default=None, metavar="N",
                        help="smallest count of people (or minor-allele count) a release may show (default 20)")
    return parser


def _error(message: str) -> int:
    print(f"summit report: error: {message}", file=sys.stderr)
    return 2


def _unknown(path: str) -> int:
    from ..core import artifacts

    readable = ", ".join(k.label for k in artifacts.KINDS if k.name != "participant")
    return _error(f"{path} is not a file this version of summit report reads (it reads {readable}; summit report "
                  "quantile and summit report gxe take their own inputs)")


# ------------------------------------------------------------------------------------------------ functions
_COLUMNS = ("name", "expression", "estimate", "se", "se_jackknife", "se_between_block", "n_eff", "df", "t", "p",
            "ci_low", "ci_high", "replicates_used", "replicates", "blocks", "note")


def _load_models(args) -> tuple[list, list, list]:
    """The models of FILE (no label) and of each --model LABEL=PATH, their labels and the names used in notes."""
    from ..core import artifacts
    from ..core.functions import parse_model_option

    entries = [(None, args.path)] if args.path else []
    seen = set()
    for text in args.model:
        label, path = parse_model_option(text)
        if label in seen:
            raise ValueError(f"--model {label} is given twice; give each model its own label")
        seen.add(label)
        entries.append((label, path))
    models, labels, names = [], [], []
    for label, path in entries:
        kind, resolved = artifacts.find(path)
        if kind is None:
            raise ValueError(f"{path} is not a file summit report reads; give a model file (OUT.model.npz)")
        if kind.model is None:
            raise ValueError(f"{path} is a {kind.label}, not a model; --function reads model files and the fits that "
                             "read as models")
        model = kind.model(resolved)
        if not model.path:
            model.path = str(resolved)
        models.append(model)
        labels.append(label)
        names.append(label or str(path))
    return models, labels, names


def _fmt(x) -> str:
    if isinstance(x, float):
        return "nan" if not math.isfinite(x) else f"{x:.6g}"
    return str(x)


def _print_functions(rows: list[dict], names: list[str], out) -> None:
    print("functions of " + ", ".join(names) + " (95% intervals from Student t with the degrees of freedom shown)",
          file=out)
    print(f"  {'name':<20} {'estimate':>12} {'se':>12} {'n_eff':>7} {'df':>7} {'P':>10}  95% interval", file=out)
    for r in rows:
        print(f"  {r['name']:<20} {_fmt(r['estimate']):>12} {_fmt(r['se']):>12} {r['n_eff']:>7.1f} {r['df']:>7.1f} "
              f"{_fmt(r['p']):>10}  {_fmt(r['ci_low'])} to {_fmt(r['ci_high'])}", file=out)
    for r in rows:
        print(f"{r['name']} = {r['expression']}; jackknife blocks: {r['blocks']}", file=out)
        if r["note"]:
            print(f"note ({r['name']}): {r['note']}", file=out)


def _write_functions(prefix: str, rows: list[dict]) -> Path:
    from ..core.io import atomic_path

    path = Path(prefix + ".functions.tsv")
    if path.exists():
        raise FileExistsError(f"{path} already exists; choose another --out or remove it")
    if not path.parent.is_dir():
        raise FileNotFoundError(f"--out {prefix}: the directory {path.parent} does not exist")
    with atomic_path(path, exclusive=True) as tmp:
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write("\t".join(_COLUMNS) + "\n")
            for r in rows:
                handle.write("\t".join(repr(r[c]) if isinstance(r[c], float) and math.isfinite(r[c])
                                       else _fmt(r[c]).replace("\t", " ") for c in _COLUMNS) + "\n")
    return path


def _functions(args) -> int:
    from ..core.functions import compile_function, evaluate, parse_assignment

    models, labels, names = _load_models(args)
    rows, seen = [], set()
    for text in args.function:
        name, expr = parse_assignment(text)
        if name in seen:
            raise ValueError(f"--function {name} is given twice; give each function its own name")
        seen.add(name)
        rows.append(evaluate(compile_function(name, expr, models, labels), models, names))
    if args.json:
        json.dump([{k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in r.items()}
                   for r in rows], sys.stdout, indent=2)
        print()
    else:
        _print_functions(rows, names, sys.stdout)
    if args.out:
        path = _write_functions(args.out, rows)
        if not args.json:
            print(f"wrote {path}")
    return 0


# ------------------------------------------------------------------------------------------------ main
def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    from . import registry

    if argv and argv[0] in registry.keywords():
        from .translate import main as translate_main
        return translate_main("report", argv)
    args = build_parser().parse_args(argv)
    from ..core import artifacts

    if args.release_check and (args.function or args.model or args.out):
        return _error("--release-check checks one file; give it without --function, --model and --out")
    if args.min_count is not None and not args.release_check:
        return _error("--min-count goes with --release-check")
    if args.min_count is not None and args.min_count < 1:
        return _error("--min-count must be 1 or more")
    if args.model and not args.function:
        return _error("--model gives models to --function; add --function NAME=EXPR")
    if args.out and not args.function:
        return _error("--out writes the table of --function; add --function NAME=EXPR")
    if args.function and args.path is None and not args.model:
        return _error("give a SUMMIT output (a model file) for --function, or models as --model LABEL=PATH")
    if args.function:
        try:
            return _functions(args)
        except (ValueError, OSError) as error:
            return _error(str(error))
    if args.path is None:
        return _error("give a SUMMIT output to describe, or --function with --model")
    kind, path = artifacts.find(args.path)
    if kind is None:
        if args.release_check:
            return _error(f"{args.path} is not a SUMMIT file that summit report knows, so it cannot be checked; do not "
                          "release it on the strength of this check")
        return _unknown(args.path)
    if args.release_check:
        minimum = artifacts.DEFAULT_MIN_COUNT if args.min_count is None else args.min_count
        try:
            lines, flagged = artifacts.release_check(kind, path, minimum)
        except (ValueError, OSError, KeyError) as error:
            return _error(f"{path} cannot be checked ({error})")
        for line in lines:
            print(line)
        return 1 if flagged else 0
    if kind.engine is not None:
        from .translate import run_engine
        return run_engine(kind.engine(path))
    try:
        d = kind.describe(path)
    except (ValueError, OSError) as error:
        return _error(str(error))
    if args.json and kind.name not in ("run", "participant"):     # run records print as before, with or without --json
        json.dump(d, sys.stdout, indent=2, default=_json_default)
        print()
        return 1 if d.get("problems") else 0
    return kind.show(d, sys.stdout)


def _json_default(value):
    import numpy as np

    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    raise TypeError(f"{type(value).__name__} is not JSON serializable")
