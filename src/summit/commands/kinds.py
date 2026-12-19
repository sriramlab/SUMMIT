"""The kinds of SUMMIT files that ``summit report`` reads, registered in ``summit.core.artifacts`` in the order they are
tried: summary statistics, run records, model files, the hand-offs to other commands (polygenic-score weights, G×E
references), the fits that read as models (fit.npz, cross-quantile matrices, h2 and rg replicate dumps, G×E fits), and
files that hold data on people, which are named only to refuse them.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np

from ..core.artifacts import Count, Kind, register
from ..core.io import PARTICIPANT_LEVEL, SHAREABLE


# ------------------------------------------------------------------------------------------------ summary statistics
def describe_sumstats(path: Path) -> dict:
    from ..gwas.bundle import Bundle

    bundle = Bundle(path)
    manifest = bundle.manifest
    n_variants = int(manifest["genotypes"]["variants"])
    P, T = len(bundle.traits), len(bundle.logistic)
    checks, problems = [], []
    expected = {name: (P, n_variants) for name in ("beta", "se", "af", "n")}
    expected.update({name: (T, n_variants) for name in ("logistic_z", "logistic_p", "logistic_u", "logistic_info")} if T else {})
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
        "people_analysed": manifest.get("people_analysed"),
        "covariates": manifest.get("covariates"),
        "traits": traits,
        "linear": manifest.get("linear"),
        "logistic": manifest.get("logistic"),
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
    print(f"genotypes: {g.get('variants')} variants; {g.get('samples_in_files')} samples in the files, "
          f"{d['people_analysed']} analyzed", file=out)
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


def _show_sumstats(d: dict, out) -> int:
    _print_sumstats(d, out)
    return 1 if d["problems"] else 0


def _sumstats_counts(d: dict) -> list[Count]:
    rows = []
    if isinstance(d.get("people_analysed"), int):
        rows.append(Count("people analyzed", d["people_analysed"]))
    for t in d["traits"]:
        for key, label in (("n", "people"), ("n_cases", "cases"), ("n_controls", "controls")):
            if isinstance(t.get(key), int):
                rows.append(Count(f"{t['name']}: {label}", t[key]))
    for r in d.get("overlaps") or []:
        if r.get("n") is not None:
            rows.append(Count(f"{r['a']} and {r['b']}: people in both", int(r["n"])))
    return rows


def _sumstats_rare(path: Path, minimum: int) -> list[Count]:
    """Per trait, the number of variants whose minor-allele count 2 N min(af, 1 - af) is from 1 to below minimum."""
    from ..gwas.bundle import Bundle

    bundle = Bundle(path)
    af = np.load(path / "af.npy", mmap_mode="r")
    n = np.load(path / "n.npy", mmap_mode="r")
    rows = []
    for t, name in enumerate(bundle.traits):
        count = 0
        for start in range(0, af.shape[1], 1 << 20):
            a = np.asarray(af[t, start:start + (1 << 20)], dtype=np.float64)
            m = np.asarray(n[t, start:start + (1 << 20)], dtype=np.float64)
            with np.errstate(invalid="ignore"):
                mac = np.rint(2.0 * m * np.minimum(a, 1.0 - a))
                count += int(np.sum((mac >= 1) & (mac < minimum)))
        rows.append(Count(f"{name}: variants with a minor-allele count from 1 to below {minimum}", count,
                          flag=count > 0))
    return rows


def _sumstats_content(d: dict) -> str:
    return d["header"].get("content") or "undeclared"


def _is_bundle(path: Path) -> bool:
    from ..gwas.bundle import is_bundle

    return is_bundle(path)


# ------------------------------------------------------------------------------------------------ run records
def _describe_run_record(path: Path) -> dict:
    record = json.loads(path.read_text())
    return {"path": str(path), "kind": "run record", "record": record}


def _show_run_record(d: dict, out) -> int:
    record = d["record"]
    keys = ("command", "keywords", "step", "status", "status_note", "summit_version", "created", "seconds",
            "output_content")
    for key in keys:
        if record.get(key) not in (None, [], ""):
            print(f"{key:<15} {record[key]}", file=out)
    for i, line in enumerate(record.get("engine", []), 1):
        print(f"engine {i:<8} {line}", file=out)
    return 0


# ------------------------------------------------------------------------------------------------ models
def _model_kind(name: str, label: str, detect, load, *, resolve=None, read_as: str | None = None) -> Kind:
    from ..core import model as core_model

    def describe(path: Path) -> dict:
        return core_model.describe(load(path), path=str(path), read_as=read_as)

    def counts(d: dict) -> list[Count]:
        return [Count(k, int(v)) for k, v in (d.get("counts") or {}).items()]

    return Kind(name=name, label=label, detect=detect, describe=describe, show=core_model.show, counts=counts,
                model=load, resolve=resolve)


def _resolve_model(path: Path) -> Path | None:
    from ..core.model import SUFFIX

    candidate = Path(str(path) + SUFFIX)
    return candidate if candidate.is_file() else None


def _first_line(path: Path) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.readline(4096)
    except (OSError, UnicodeDecodeError):
        return ""


def _npz_keys(path: Path) -> set:
    if not (path.is_file() and path.suffix == ".npz"):
        return set()
    try:
        with np.load(path, allow_pickle=False) as archive:
            return set(archive.files)
    except Exception:
        return set()


def _is_h2_dump(path: Path) -> bool:
    return path.is_file() and path.name.endswith(".jack") and _first_line(path).startswith("# replicate\tsigma_g_")


def _is_rg_dump(path: Path) -> bool:
    return path.is_file() and path.name.endswith(".jack") and _first_line(path).startswith("# replicate\tintercept_c")


def _is_matrix_file(path: Path) -> bool:
    keys = _npz_keys(path)
    return {"names", "comps", "G", "Gr", "cov", "se_summit", "n_snps"} <= keys and "header" not in keys


def _is_gxe_fit_json(path: Path) -> bool:
    if not (path.is_file() and path.name.endswith(".gxe.fit.json")):
        return False
    try:
        return json.loads(path.read_text()).get("kind") == "summit.gxe.fit"
    except (OSError, ValueError, AttributeError):
        return False


def _load_fit_file(path: Path):
    from ..context.model import model_from_fit_file

    return model_from_fit_file(path)


def _load_matrix(path: Path):
    from ..quantile.matrix import model_from_matrix_file

    return model_from_matrix_file(path)


def _load_h2(path: Path):
    from ..inference.model_file import h2_model

    return h2_model(path)


def _load_rg(path: Path):
    from ..inference.model_file import rg_model

    return rg_model(path)


def _load_gxe_fit(path: Path):
    from ..inference.model_file import model_from_gxe_fit_json

    return model_from_gxe_fit_json(path)


def _is_fit_file(path: Path) -> bool:
    from ..context.model import is_fit_file

    return is_fit_file(path)


def _load_model(path: Path):
    from ..core.model import read_model

    return read_model(path)


def _is_model(path: Path) -> bool:
    from ..core.model import is_model

    return is_model(path)


# ------------------------------------------------------------------------------------------------ hand-offs
def _pgs_manifest(path: Path) -> dict:
    try:
        complete = json.loads((path / "COMPLETE.json").read_text())
    except (OSError, ValueError):
        return {}
    return complete if isinstance(complete, dict) else {}


def _is_pgs(path: Path) -> bool:
    return path.is_dir() and (path / "COMPLETE.json").is_file() and \
        _pgs_manifest(path).get("kind") == "summit.prediction.models"


def _describe_pgs(path: Path) -> dict:
    """The number of people and traits of polygenic-score weights, from their manifest (for a release check)."""
    try:
        manifest = json.loads((path / "manifest.json").read_text())
    except (OSError, ValueError):
        manifest = None
    if not isinstance(manifest, dict):
        manifest = {}
    plan = (manifest.get("run_report") or {}).get("plan") or {}
    return {"path": str(path), "kind": "polygenic-score weights", "union_samples": plan.get("union_samples"),
            "traits": len(manifest.get("traits") or []), "engine": ["pgs", "inspect", str(path)]}


def _pgs_counts(d: dict) -> list[Count]:
    n = d.get("union_samples")
    return [Count("people in the fit (all traits)", int(n))] if isinstance(n, int) else []


def _is_gxe_reference(path: Path) -> bool:
    return "generalized-gxe-variant-ldscore" in path.name and (path.is_file() or not path.exists())


def _describe_gxe_reference(path: Path) -> dict:
    """The manifest of a G×E reference: its publication mode and number of people (never its arrays)."""
    with np.load(path, allow_pickle=False) as archive:
        manifest = json.loads(str(archive["manifest_json"].item()))
    return {"path": str(path), "kind": "G×E reference", "publication_mode": manifest.get("publication_mode"),
            "samples": ((manifest.get("axes") or {}).get("samples") or {}).get("count"),
            "engine": ["reference", "inspect", str(path)]}


def _gxe_reference_content(d: dict) -> str:
    return PARTICIPANT_LEVEL if d.get("publication_mode") == "composable" else SHAREABLE


def _gxe_reference_counts(d: dict) -> list[Count]:
    n = d.get("samples")
    return [Count("people in the reference", int(n))] if isinstance(n, int) else []


def _show_by_engine(d: dict, out) -> int:
    from .translate import run_engine

    return run_engine(d["engine"])


# ------------------------------------------------------------------------------------------------ people
# Files with one row per person: named only so that a release check refuses them; never opened.
PARTICIPANT_SUFFIXES = (".fam", ".psam", ".sample", ".bed", ".pgen", ".bgen", ".sscore", ".profile", ".eigenvec",
                        ".king.cutoff.in.id", ".king.cutoff.out.id")


def _is_participant_file(path: Path) -> bool:
    name = path.name
    for suffix in (".gz", ".zst"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    if not (path.is_file() and name.endswith(PARTICIPANT_SUFFIXES)):
        return False
    if name.endswith(".bed"):                       # PLINK genotypes, not a BED file of genomic regions
        with open(path, "rb") as handle:
            return handle.read(3) == b"\x6c\x1b\x01"
    return True


def _describe_participant_file(path: Path) -> dict:
    return {"path": str(path), "kind": "participant-level file"}


def _show_participant_file(d: dict, out) -> int:
    print(f"summit report: error: {d['path']} holds data on people (by its name); summit report reads SUMMIT outputs "
          "and does not open it", file=sys.stderr)
    return 2


def _participant(d: dict) -> str:
    return PARTICIPANT_LEVEL


# ------------------------------------------------------------------------------------------------ registry
def _register() -> None:
    register(Kind("sumstats", "summit sumstats output (PREFIX.sumstats)", _is_bundle, describe_sumstats,
                  _show_sumstats, content=_sumstats_content, counts=_sumstats_counts, rare=_sumstats_rare,
                  resolve=lambda p: Path(str(p) + ".sumstats")))
    register(Kind("run", "run record (OUT.run.json)", lambda p: p.name.endswith(".run.json") and p.is_file(),
                  _describe_run_record, _show_run_record))
    register(_model_kind("model", "model file (OUT.model.npz)", _is_model, _load_model, resolve=_resolve_model))
    # The kind "units" (a directory with units.json whose header kind is "units") goes here, after the model files.
    register(Kind("pgs", "polygenic-score weights", _is_pgs, _describe_pgs, _show_by_engine, counts=_pgs_counts,
                  engine=lambda p: ["pgs", "inspect", str(p)]))
    register(Kind("gxe-reference", "G×E reference", _is_gxe_reference, _describe_gxe_reference, _show_by_engine,
                  content=_gxe_reference_content, counts=_gxe_reference_counts,
                  engine=lambda p: ["reference", "inspect", str(p)]))
    register(_model_kind("gxe-fit-npz", "SUMMIT-GxE fit.npz", _is_fit_file, _load_fit_file,
                         read_as="a SUMMIT-GxE fit.npz"))
    register(_model_kind("quantile-matrix", "cross-quantile matrix (OUT.gmat.npz)", _is_matrix_file, _load_matrix,
                         read_as="a cross-quantile matrix"))
    register(_model_kind("h2-dump", "h2 replicate dump (OUT.TRAIT.jack)", _is_h2_dump, _load_h2,
                         read_as="an h2 replicate dump"))
    register(_model_kind("rg-dump", "rg replicate dump (OUT.rg.jack)", _is_rg_dump, _load_rg,
                         read_as="an rg replicate dump"))
    register(_model_kind("gxe-fit", "G×E fit (OUT.gxe.fit.json)", _is_gxe_fit_json, _load_gxe_fit,
                         read_as="a G×E fit"))
    register(Kind("participant", "a file with one row per person, by its name", _is_participant_file,
                  _describe_participant_file, _show_participant_file, content=_participant))


_register()
