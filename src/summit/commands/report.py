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
written by summit sumstats.

examples:
  summit report out/gwas.sumstats
  summit report out/gwas.sumstats --json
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
    n_variants = int(manifest["genotypes"]["variants"])
    P, T = len(bundle.traits), len(bundle.logistic)
    checks, problems = [], []
    expected = {name: (P, n_variants) for name in ("beta", "se", "af", "n")}
    expected.update({name: (T, n_variants) for name in ("logistic_z", "logistic_p", "logistic_u", "logistic_info")} if T else {})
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
    text_dir = path / "text"
    return {
        "path": str(path),
        "kind": "summary statistics",
        "header": {k: manifest.get(k) for k in ("summit_file", "schema", "content", "summit_version", "command",
                                                 "keywords", "status", "created")},
        "genotypes": manifest.get("genotypes"),
        "people_analysed": manifest.get("people_analysed"),
        "covariates": manifest.get("covariates"),
        "traits": traits,
        "linear": manifest.get("linear"),
        "logistic": manifest.get("logistic"),
        "firth_rows": int(len(firth)),
        "text_tables": sorted(p.name for p in text_dir.iterdir()) if text_dir.is_dir() else [],
        "checks": checks,
        "problems": problems,
    }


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
    print(f"genotypes: {g.get('variants')} variants; {g.get('samples_in_files')} samples in the files, "
          f"{d['people_analysed']} analysed", file=out)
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
    if d["text_tables"]:
        print(f"text tables: {len(d['text_tables'])} in {d['path']}/text", file=out)
    for line in d["checks"]:
        print(f"check: {line}", file=out)
    for line in d["problems"]:
        print(f"problem: {line}", file=out)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    path = Path(args.path)
    from ..gwas.bundle import is_bundle

    if not path.exists() and is_bundle(Path(str(path) + ".sumstats")):
        path = Path(str(path) + ".sumstats")
    if not is_bundle(path):
        print(f"summit report: error: {args.path} is not an output this version of summit report reads "
              "(it reads PREFIX.sumstats directories)", file=sys.stderr)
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
