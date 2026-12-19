"""summit report: describe and check a SUMMIT output. Reads SUMMIT files only, never genotypes or participant tables."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

DESCRIPTION = """\
Describe a SUMMIT output and check that it is complete: what made it, from which inputs, with which options, and
per trait the number of people and of variants with statistics. This version reads the PREFIX.sumstats directories
written by summit sumstats. Given the PREFIX of a GWAS run in parts (summit sumstats --part K/N --out PREFIX), it lists
which parts are done, failed and missing.

examples:
  summit report out/gwas.sumstats
  summit report out/gwas.sumstats --json
  summit report out/gwas
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="summit report", description=DESCRIPTION,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", help="a SUMMIT output, such as PREFIX.sumstats")
    parser.add_argument("--json", action="store_true", help="print the description as JSON")
    return parser


def describe_sumstats(path: Path) -> dict:
    from ..gwas.bundle import Bundle

    bundle = Bundle(path)
    manifest = bundle.manifest
    n_variants = bundle.n_variants
    P = len(bundle.traits)
    checks, problems = [], []
    expected = {name: (P, n_variants) for name in ("beta", "se", "af", "n")}
    for family, members in bundle.families.items():
        expected.update({f"{family}_{role}": (len(members), n_variants) for role in ("z", "p", "u", "info")})
    if manifest.get("overlap"):
        expected.update({name: (P, P) for name in manifest["overlap"]["arrays"]})
    for name, shape in expected.items():
        file = path / f"{name}.npy"
        if not file.exists():
            problems.append(f"{name}.npy is missing")
            continue
        found = tuple(np.load(file, mmap_mode="r").shape)
        if found != shape:
            problems.append(f"{name}.npy has shape {found}, expected {shape}")
    rows = sum(1 for _ in open(path / "variants.tsv")) - 1 if (path / "variants.tsv").exists() else -1
    if rows != n_variants:
        problems.append(f"variants.tsv has {rows} rows, expected {n_variants}")
    if not problems:
        checks.append(f"{len(expected)} arrays and variants.tsv present with the expected shapes")
    traits = []
    beta = bundle.array("beta") if not problems else None
    for t, info in enumerate(manifest["traits"]):
        entry = dict(info)
        if beta is not None:
            entry["variants_with_statistics"] = int(np.isfinite(np.asarray(beta[t])).sum())
        traits.append(entry)
    firth = bundle.firth()
    names = [t["name"] for t in manifest["traits"]]
    overlaps = []
    if not problems and len(names) > 1 and bundle.overlap(names[0], names[1]) is not None:
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                c, n = bundle.overlap(names[i], names[j])
                overlaps.append({"a": names[i], "b": names[j], "c": c, "n": n})
    text_dir = path / "text"
    return {
        "path": str(path),
        "kind": "summary statistics",
        "header": {k: manifest.get(k) for k in ("summit_file", "schema", "content", "summit_version", "command",
                                                 "keywords", "status", "created")},
        "genotypes": manifest.get("genotypes"),
        "part": {k: v for k, v in bundle.part.items() if k in ("k", "n", "first_variant", "last_variant",
                                                               "variants_total")} if bundle.part else None,
        "merged_from": (manifest.get("merged_from") or {}).get("n"),
        "people_analysed": manifest.get("people_analysed"),
        "covariates": manifest.get("covariates"),
        "traits": traits,
        "linear": manifest.get("linear"),
        "logistic": manifest.get("logistic"),
        "families": {family: len(members) for family, members in bundle.families.items() if family != "logistic"},
        "firth_rows": int(len(firth)),
        "overlaps": overlaps,
        "text_tables": sorted(p.name for p in text_dir.iterdir()) if text_dir.is_dir() else [],
        "checks": checks,
        "problems": problems,
    }


_OVERLAPS_SHOWN = 20


def _print_sumstats(d: dict, out) -> None:
    h = d["header"]
    content = "aggregate statistics only" if h["content"] == "aggregate" else h["content"]
    words = " ".join(h.get("keywords") or [])
    print(f"{d['path']}: summary statistics (schema {h['schema']}), {content}", file=out)
    print(f"made by summit {h['summit_version']}: summit {h['command']}{' ' + words if words else ''}, {h['created']}",
          file=out)
    if h.get("status"):
        print(f"status: {h['status']}", file=out)
    g = d["genotypes"] or {}
    kind = f" ({g['format']})" if g.get("format") else ""
    print(f"genotypes{kind}: {g.get('variants')} variants; {g.get('samples_in_files')} samples in the files, "
          f"{d['people_analysed']} analyzed", file=out)
    if d.get("part"):
        p = d["part"]
        print(f"part {p['k']} of {p['n']}: variants {p['first_variant'] + 1} to {p['last_variant'] + 1} of "
              f"{p['variants_total']}; join the parts with summit sumstats --merge", file=out)
    if d.get("merged_from"):
        print(f"merged from {d['merged_from']} parts", file=out)
    covs = d["covariates"] or []
    print(f"covariates: {', '.join(covs) if covs else 'none (intercept only)'}", file=out)
    print("traits:", file=out)
    header = f"  {'name':<20} {'model':<9} {'N':>9} {'cases':>8} {'controls':>9} {'variants':>9}  covariates left out"
    print(header, file=out)
    for t in d["traits"]:
        cases = "" if t.get("n_cases") is None else str(t["n_cases"])
        controls = "" if t.get("n_controls") is None else str(t["n_controls"])
        left = ", ".join(t.get("dropped") or []) or "-"
        print(f"  {t['name']:<20} {t['model']:<9} {t['n']:>9} {cases:>8} {controls:>9} "
              f"{t.get('variants_with_statistics', ''):>9}  {left}", file=out)
    if d["logistic"]:
        lg = d["logistic"]
        print(f"binary traits: score test; {lg['spa']}; Firth below P {lg['firth_threshold']:g} ({lg['firth']}); "
              f"{d['firth_rows']} Firth fit(s)", file=out)
    for family, count in (d.get("families") or {}).items():
        print(f"{family} model: score test for {count} trait(s)", file=out)
    if d.get("overlaps"):
        shown = d["overlaps"][:_OVERLAPS_SHOWN]
        print(f"overlapping covariance of each trait pair, which summit fit uses for genetic correlation "
              f"({len(d['overlaps'])} pair(s)):", file=out)
        print(f"  {'trait 1':<20} {'trait 2':<20} {'c':>9} {'N both':>9}", file=out)
        for r in shown:
            print(f"  {r['a']:<20} {r['b']:<20} {r['c']:>9.4f} {r['n']:>9}", file=out)
        if len(d["overlaps"]) > len(shown):
            print(f"  ... {len(d['overlaps']) - len(shown)} more; --json lists every pair", file=out)
    if d["text_tables"]:
        print(f"text tables: {len(d['text_tables'])} in {d['path']}/text", file=out)
    for line in d["checks"]:
        print(f"check: {line}", file=out)
    for line in d["problems"]:
        print(f"problem: {line}", file=out)


def _other_engine(path: Path) -> list[str] | None:
    """The engine command that describes a SUMMIT file other than a summary-statistics directory."""
    if path.is_dir() and (path / "COMPLETE.json").is_file():
        try:
            kind = json.loads((path / "COMPLETE.json").read_text()).get("kind")
        except (OSError, ValueError):
            kind = None
        if kind == "summit.prediction.models":
            return ["pgs", "inspect", str(path)]
    if "generalized-gxe-variant-ldscore" in path.name:
        return ["reference", "inspect", str(path)]
    return None


def _print_parts(prefix: str) -> int | None:
    """Which parts of a split GWAS (summit sumstats --part K/N --out PREFIX) are done; None when PREFIX has none."""
    from ..gwas import parts as parts_mod

    states = parts_mod.completeness(prefix)
    if not states:
        return None
    complete = True
    for n, state in states.items():
        print(f"{prefix}: parts of summit sumstats --part K/{n}")
        for word in ["done"] + sorted(w for w in state if w not in ("done", "missing")) + ["missing"]:
            ks = state.get(word, [])
            shown = ", ".join(str(k) for k in ks[:20]) + (" ..." if len(ks) > 20 else "")
            print(f"  {word:<14} {len(ks):>5}{'  K = ' + shown if ks else ''}")
        complete = complete and len(state.get("done", [])) == n
    if complete and len(states) == 1:
        print(f"every part is done; join them with summit sumstats --merge --out {prefix}")
    return 0 if complete and len(states) == 1 else 1


def _print_run_record(path: Path) -> int:
    record = json.loads(path.read_text())
    keys = ("command", "keywords", "step", "status", "status_note", "summit_version", "created", "seconds",
            "output_content")
    for key in keys:
        if record.get(key) not in (None, [], ""):
            print(f"{key:<15} {record[key]}")
    for i, line in enumerate(record.get("engine", []), 1):
        print(f"engine {i:<8} {line}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    from ..core import cli as core_cli

    if argv and argv[0] in core_cli.KEYWORDS:
        from .translate import main as translate_main
        return translate_main("report", argv)
    args = build_parser().parse_args(argv)
    path = Path(args.path)
    from ..gwas.bundle import is_bundle

    if not path.exists() and is_bundle(Path(str(path) + ".sumstats")):
        path = Path(str(path) + ".sumstats")
    if not is_bundle(path):
        if path.name.endswith(".run.json") and path.is_file():
            return _print_run_record(path)
        if not path.exists():
            parts = _print_parts(args.path)
            if parts is not None:
                return parts
        engine = _other_engine(path)
        if engine is not None:
            from .translate import run_engine
            return run_engine(engine)
        print(f"summit report: error: {args.path} is not a file this version of summit report reads (it reads "
              "summit sumstats outputs, run records OUT.run.json, polygenic-score weights and G×E references; "
              "summit report quantile and summit report gxe take their own inputs)", file=sys.stderr)
        return 2
    try:
        d = describe_sumstats(path)
    except ValueError as error:
        print(f"summit report: error: {error}", file=sys.stderr)
        return 2
    if args.json:
        json.dump(d, sys.stdout, indent=2)
        print()
    else:
        _print_sumstats(d, sys.stdout)
    return 1 if d["problems"] else 0
