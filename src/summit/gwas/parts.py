"""Splitting the variants of `summit sumstats` into parts, and merging the parts into one output.

`--part K/N` computes the K-th of N contiguous ranges of the variants in .bim order and writes OUT.part-K-of-N.sumstats
(K zero-padded to the width of N, as in OUT.part-03-of-10.sumstats). Its manifest records the part: K and N, the first
and last variant (0-based .bim rows), the number of variants in the .bim, the fingerprint of the whole variant table,
a digest of the analysis inputs, and the null models of the score tests. `--merge` checks that all N parts are present
and were made from the same inputs with the same options, and joins them into OUT.sumstats, which then holds the same
arrays as a run over every variant (bit for bit when the parts used the same block size and thread count; see
`engine.run`).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from typing import Sequence

import numpy as np

from ..core import io as core_io
from ..core import variants as core_variants
from ..core import cli as core_cli
from ..core.log import RunLog
from . import bundle as bundle_mod

# options that change how the work is spread, not the arithmetic of a variant given its block
TUNING = ("block", "threads", "device")
NULL_RTOL = 1e-9          # null-model coefficients and overlaps of parts run on different machines differ in last bits


class PartError(ValueError):
    """A part cannot be computed, or parts cannot be merged. The message says what to change."""


def parse_part(text: str) -> tuple[int, int]:
    """K and N of ``K/N`` (1 <= K <= N)."""
    try:
        return core_cli.parse_part(text)
    except core_cli.CommandError as error:
        raise PartError(str(error)) from None


def part_range(n_variants: int, k: int, n: int) -> tuple[int, int]:
    """The .bim rows first..stop-1 of part k of n: contiguous ranges whose sizes differ by at most one."""
    if n > n_variants:
        raise PartError(f"--part {k}/{n}: the genotype files have {n_variants} variants; use at most {n_variants} parts")
    return (k - 1) * n_variants // n, k * n_variants // n


def _strip(out: str | os.PathLike) -> str:
    out = os.fspath(out)
    return out[: -len(".sumstats")] if out.endswith(".sumstats") else out


def part_prefix(out: str | os.PathLike, k: int, n: int) -> str:
    """OUT.part-K-of-N, with K zero-padded to the width of N."""
    return f"{_strip(out)}.{core_cli.part_label(k, n)}"


def find_parts(out: str | os.PathLike) -> dict[int, dict[int, Path]]:
    """The part directories of OUT, as {N: {K: path}}."""
    prefix = Path(_strip(out))
    parent = prefix.parent if str(prefix.parent) else Path(".")
    pattern = re.compile(re.escape(prefix.name) + r"\.part-(\d+)-of-(\d+)\.sumstats")
    found: dict[int, dict[int, Path]] = {}
    if not parent.is_dir():
        return found
    for path in parent.iterdir():
        match = pattern.fullmatch(path.name)
        if match and path.is_dir():
            k, n = int(match.group(1)), int(match.group(2))
            if path.name == Path(part_prefix(prefix, k, n)).name + ".sumstats":
                found.setdefault(n, {})[k] = path
    return found


def outputs(out: str | os.PathLike) -> list[str]:
    """The prefixes that --merge joins the parts of: OUT, and OUT.loco when the parts were run with --loco."""
    extra = bundle_mod.loco_prefix(_strip(out))
    return [_strip(out)] + ([extra] if find_parts(extra) else [])


def inputs_digest(setup) -> str:
    """SHA-256 of what an analysis reads besides the genotypes: the people analysed (their .fam rows, in analysis order),
    the trait values as analysed, the covariate columns and which of them each trait keeps. A digest only; it holds no
    value of any person."""
    digest = hashlib.sha256()
    head = {"traits": list(setup.traits), "covariates": list(setup.cov_names), "n": int(setup.n),
            "models": [d.model for d in setup.designs]}
    digest.update(json.dumps(head, sort_keys=True).encode("utf-8"))
    digest.update(np.ascontiguousarray(setup.rows, dtype="<i8").tobytes())
    values = np.where(np.isfinite(setup.Y), setup.Y, np.nan)
    if setup.derived:
        # a trait that its family made (the residual of a null model) is identified by what it was made from, since its
        # own last digits depend on the machine
        names = {d if suffix is None else f"{d}_{suffix}" for d, of in setup.derived.items() for suffix in (None, *of.names)}
        made = [t for t, name in enumerate(setup.traits) if name in names]
        values[:, made] = np.where(np.isfinite(values[:, made]), 0.0, np.nan)
        for array in setup.digest_inputs:
            digest.update(np.ascontiguousarray(np.where(np.isfinite(array), array, np.nan), dtype="<f8").tobytes())
    digest.update(np.ascontiguousarray(values, dtype="<f8").tobytes())
    digest.update(np.ascontiguousarray(setup.Z, dtype="<f8").tobytes())
    digest.update(np.ascontiguousarray(setup.colmask, dtype=np.uint8).tobytes())
    return digest.hexdigest()


def null_models(setup) -> list[dict]:
    """The null-model coefficients of each trait with a score test (on the intercept and standardized covariates; 0 on
    columns the trait leaves out)."""
    return [{"trait": setup.traits[t], "model": models.family.name,
             "coefficients": [float(v) for v in models.null_coef[j]]}
            for models in setup.score for j, t in enumerate(models.index)]


def part_entry(setup, k: int, n: int, first: int, stop: int) -> dict:
    """The manifest entry of a part."""
    return {"k": k, "n": n, "first_variant": first, "last_variant": stop - 1, "variants_total": len(setup.bim),
            "all_variants_sha256": core_variants.fingerprint(setup.bim),
            "inputs_sha256": inputs_digest(setup), "null_models": null_models(setup)}


# ------------------------------------------------------------------------------------------------------------- merge
def _run_status(path: Path) -> str | None:
    record = Path(str(path)[: -len(".sumstats")] + ".run.json")
    if not record.is_file():
        return None
    try:
        record = core_io.read_json(record)
        return record.get("engine_record", record).get("status")       # a part run as a step of another command
    except (OSError, ValueError):
        return "unreadable"


def completeness(out: str | os.PathLike) -> dict[int, dict[str, list[int]]]:
    """For each split of OUT into N parts (with at least one part written), the K of each state: done, failed (the run
    record says so), missing (no output; a part still running is missing until it ends), or "no run record"."""
    states: dict[int, dict[str, list[int]]] = {}
    for n, by_k in sorted(find_parts(out).items()):
        state = states.setdefault(n, {})
        for k in range(1, n + 1):
            if k in by_k:
                word = _run_status(by_k[k]) or "no run record"
            else:
                word = "failed" if _run_status(Path(part_prefix(out, k, n) + ".sumstats")) == "failed" else "missing"
            state.setdefault(word, []).append(k)
    return states


def _first_difference(a, b, where: str = "") -> str | None:
    """Where two JSON values first differ (a dotted path), or None."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in list(a) + [k for k in b if k not in a]:
            if key not in a or key not in b:
                return f"{where}{key}"
            found = _first_difference(a[key], b[key], f"{where}{key}.")
            if found:
                return found
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return where.rstrip(".") or "value"
        for i, (x, y) in enumerate(zip(a, b)):
            found = _first_difference(x, y, f"{where}{i}.")
            if found:
                return found
        return None
    if isinstance(a, float) and isinstance(b, float) and math.isclose(a, b, rel_tol=NULL_RTOL):
        return None
    return None if a == b else (where.rstrip(".") or "value")


def _same_null(a: list, b: list) -> bool:
    if [(m["trait"], m.get("model")) for m in a] != [(m["trait"], m.get("model")) for m in b]:
        return False
    return all(np.allclose(m["coefficients"], o["coefficients"], rtol=NULL_RTOL, atol=1e-12) for m, o in zip(a, b))


def _comparable(manifest: dict) -> dict:
    """The fields of a part's manifest that every part must share."""
    skip = {"created", "part", "summary", "options", "variants_sha256"}
    out = {k: v for k, v in manifest.items() if k not in skip}
    out["options"] = {k: v for k, v in manifest.get("options", {}).items() if k not in TUNING}
    if "relatives" in out:                                     # these two depend on the variants
        out["relatives"] = {k: v for k, v in out["relatives"].items() if k not in ("weight", "genotype_relatedness")}
    return out


def check_parts(out: str | os.PathLike) -> tuple[int, list[Path], list[dict]]:
    """N, the part directories in order and their manifests, after checking that every part is present and that the
    parts belong together. Raises PartError naming what is missing or inconsistent."""
    found = find_parts(out)
    name = Path(_strip(out)).name
    if not found:
        raise PartError(f"no parts {name}.part-K-of-N.sumstats found next to {_strip(out)}; run summit sumstats "
                        f"--part K/N --out {_strip(out)} for every K first")
    if len(found) > 1:
        splits = " and ".join(str(n) for n in sorted(found))
        raise PartError(f"parts of {name} come from splits into {splits} parts; remove the parts of all but one split")
    n, by_k = next(iter(found.items()))
    missing = [k for k in range(1, n + 1) if k not in by_k]
    if missing:
        shown = ", ".join(str(k) for k in missing[:10]) + (" ..." if len(missing) > 10 else "")
        raise PartError(f"{len(missing)} of {n} parts of {name} are missing (K = {shown}); run summit sumstats "
                        f"--part K/{n} --out {_strip(out)} for them")
    paths = [by_k[k] for k in range(1, n + 1)]
    manifests = []
    for k, path in enumerate(paths, start=1):
        status = _run_status(path)
        if status not in (None, "done"):
            raise PartError(f"{path.name}: its run record says {status}; run that part again with --overwrite")
        try:
            manifest = bundle_mod.Bundle(path).manifest
        except (OSError, ValueError) as error:
            raise PartError(f"{path.name} cannot be read ({error}); run that part again with --overwrite") from None
        part = manifest.get("part")
        if not part or part.get("k") != k or part.get("n") != n:
            raise PartError(f"{path.name} is not part {k} of {n} by its manifest; run that part again with --overwrite")
        manifests.append(manifest)
    ref, ref_part = manifests[0], manifests[0]["part"]
    expected_first = 0
    for path, manifest in zip(paths, manifests):
        part = manifest["part"]
        for key in ("variants_total", "all_variants_sha256"):
            if part.get(key) != ref_part.get(key):
                raise PartError(f"{path.name} and {paths[0].name} were made from different genotype files "
                                f"(part.{key} differs); run every part on the same files")
        if part.get("inputs_sha256") != ref_part.get("inputs_sha256"):
            raise PartError(f"{path.name} and {paths[0].name} analysed different people, trait values or covariates; "
                            "run every part with the same tables and options")
        if not _same_null(part.get("null_models", []), ref_part.get("null_models", [])):
            raise PartError(f"{path.name} and {paths[0].name} have different null models; run every part with the "
                            "same tables and options")
        where = _first_difference(_comparable(manifest), _comparable(ref))
        if where:
            raise PartError(f"{path.name} and {paths[0].name} differ in {where}; run every part with the same "
                            "inputs, options and SUMMIT version")
        if part["first_variant"] != expected_first or part["last_variant"] < part["first_variant"]:
            raise PartError(f"{path.name} covers variants {part['first_variant']}-{part['last_variant']}, but the "
                            f"previous parts end at {expected_first - 1}; run that part again with --overwrite")
        expected_first = part["last_variant"] + 1
    if expected_first != ref_part["variants_total"]:
        raise PartError(f"the parts cover {expected_first} of {ref_part['variants_total']} variants; run the last part "
                        "again with --overwrite")
    _check_files(paths, manifests)
    return n, paths, manifests


def _layout(path: Path) -> dict[str, str]:
    """The kind of each entry of a part directory: arrays by variant, arrays by trait pair, tables, text tables."""
    kinds = {}
    for entry in sorted(path.iterdir()):
        if entry.name == "manifest.json":
            continue
        if entry.is_dir() and entry.name == "text":
            kinds[entry.name] = "text"
        elif entry.suffix == ".npy":
            kinds[entry.name] = ("pairs" if entry.name.startswith("overlap_") else "means" if entry.name.startswith("related_")
                                 else "variants")
        elif entry.name == "variants.tsv":
            kinds[entry.name] = "variant table"
        elif entry.suffix == ".tsv":
            kinds[entry.name] = "rows"
        else:
            kinds[entry.name] = "unknown"
    return kinds


def _check_files(paths: list[Path], manifests: list[dict]) -> None:
    ref_kinds = {k: v for k, v in _layout(paths[0]).items() if v != "text"}
    unknown = [name for name, kind in ref_kinds.items() if kind == "unknown"]
    if unknown:
        raise PartError(f"{paths[0].name} holds {unknown[0]}, which --merge cannot join; remove it or run the part again")
    for path, manifest in zip(paths, manifests):
        kinds = {k: v for k, v in _layout(path).items() if v != "text"}
        tables = {k for k, v in kinds.items() if v == "rows"}
        if {k: v for k, v in kinds.items() if v != "rows"} != {k: v for k, v in ref_kinds.items() if v != "rows"}:
            differ = sorted(set(kinds) ^ set(ref_kinds))
            raise PartError(f"{path.name} and {paths[0].name} hold different files ({', '.join(differ)}); run that "
                            "part again with --overwrite")
        part = manifest["part"]
        m = part["last_variant"] - part["first_variant"] + 1
        for name, kind in kinds.items():
            if kind == "variants":
                a, r = np.load(path / name, mmap_mode="r"), np.load(paths[0] / name, mmap_mode="r")
                if a.ndim != 2 or a.shape[1] != m or a.shape[0] != r.shape[0] or a.dtype != r.dtype:
                    raise PartError(f"{path.name}/{name} has shape {a.shape}, expected ({r.shape[0]}, {m}); run that "
                                    "part again with --overwrite")
            elif kind == "pairs":
                a, r = np.load(path / name), np.load(paths[0] / name)
                same = (a.shape == r.shape and a.dtype == r.dtype
                        and (np.array_equal(a, r, equal_nan=True) if a.dtype.kind in "iub"
                             else np.allclose(a, r, rtol=NULL_RTOL, atol=1e-12, equal_nan=True)))
                if not same:
                    raise PartError(f"{path.name} and {paths[0].name} have different {name[:-4]} arrays; run every "
                                    "part with the same tables and options")
        for name in tables:
            with open(path / name, "rt", encoding="utf-8") as handle:
                if handle.readline().split("\t")[0].strip() != "VARIANT_INDEX":
                    raise PartError(f"{path.name}/{name} has no VARIANT_INDEX column, so --merge cannot join it")
        rows = sum(1 for _ in open(path / "variants.tsv", "rb")) - 1
        if rows != m:
            raise PartError(f"{path.name}/variants.tsv has {rows} rows, expected {m}; run that part again with "
                            "--overwrite")


def merge_parts(out: str | os.PathLike, *, overwrite: bool = False, keywords: Sequence[str] | None = None,
                text: bool = False, argv: Sequence[str] = (), quiet: bool = False) -> Path:
    """Join the N parts of OUT into OUT.sumstats. Returns that path.

    ``keywords``, when given, must be those the parts were run with. Text tables are written when ``text`` is set or
    any part has them."""
    out = _strip(out)
    final = bundle_mod.bundle_path(out)
    if final.exists() and not overwrite:
        raise FileExistsError(f"{final} already exists; pass --overwrite to replace it")
    n, paths, manifests = check_parts(out)
    made = list(manifests[0].get("keywords") or [])
    if keywords is not None and sorted(keywords) != sorted(made):
        words = " ".join(made) if made else "(no keyword)"
        raise PartError(f"the parts were made by summit sumstats {words}; give the same keywords with --merge, or none")
    log = RunLog(out, command="sumstats", argv=argv, quiet=quiet)
    try:
        ref = manifests[0]
        total = ref["part"]["variants_total"]
        log.info(f"merging {n} parts of {total} variants: {paths[0].name} ... {paths[-1].name}")
        kinds = _layout(paths[0])
        tables = sorted(set().union(*({k for k, v in _layout(p).items() if v == "rows"} for p in paths)))
        with core_io.staged_directory(final, overwrite=overwrite) as stage:
            for name, kind in kinds.items():
                if kind == "variants":
                    first = np.load(paths[0] / name, mmap_mode="r")
                    merged = np.lib.format.open_memmap(stage / name, mode="w+", dtype=first.dtype,
                                                       shape=(first.shape[0], total))
                    for path, manifest in zip(paths, manifests):
                        part = manifest["part"]
                        merged[:, part["first_variant"]: part["last_variant"] + 1] = np.load(path / name, mmap_mode="r")
                    merged.flush()
                    del merged
                elif kind == "pairs":
                    shutil.copyfile(paths[0] / name, stage / name)
                elif kind == "means":
                    np.save(stage / name, np.average([np.load(path / name) for path in paths], axis=0, weights=_weights(manifests)))
            with open(stage / "variants.tsv", "wb") as handle:
                for i, path in enumerate(paths):
                    with open(path / "variants.tsv", "rb") as part_file:
                        header = part_file.readline()
                        if i == 0:
                            handle.write(header)
                        shutil.copyfileobj(part_file, handle)
            fingerprint = core_variants.fingerprint(_read_variants(stage / "variants.tsv"))
            if fingerprint != ref["part"]["all_variants_sha256"]:
                raise PartError("the variants of the parts, joined, differ from those of the genotype files; run "
                                "every part again with --overwrite")
            for name in tables:
                _join_rows(name, paths, manifests, stage / name)
            manifest = _merged_manifest(manifests, paths, fingerprint)
            core_io.write_json(stage / "manifest.json", manifest)
        if text or any((p / "text").is_dir() for p in paths):
            bundle = bundle_mod.Bundle(final)
            for trait in bundle.traits:
                bundle_mod.write_text(bundle, trait, final / "text")
            log.info(f"text tables written to {final / 'text'}")
        log.record.update({"output": str(final), "traits": len(ref["traits"]), "variants": total,
                           "people": ref.get("people_analysed"), "variants_sha256": fingerprint,
                           "merged_from": [p.name for p in paths]})
        log.close("done")
    except BaseException as error:
        log.close("failed", error=f"{type(error).__name__}: {error}")
        raise
    return final


def _weights(manifests: list[dict]) -> list[float]:
    """The share of each part in what is averaged over the variants for the related people."""
    weights = [m["relatives"]["weight"] for m in manifests]
    return weights if sum(weights) > 0 else [1.0] * len(weights)


def _read_variants(path: Path):
    import pandas as pd

    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, na_filter=False)


def _join_rows(name: str, paths: list[Path], manifests: list[dict], target: Path) -> None:
    """Concatenate a per-variant table of the parts, shifting VARIANT_INDEX (the first column) to the whole axis."""
    with open(target, "wt", encoding="utf-8", newline="") as handle:
        header_written = False
        for path, manifest in zip(paths, manifests):
            source = path / name
            if not source.exists():
                continue
            offset = manifest["part"]["first_variant"]
            with open(source, "rt", encoding="utf-8", newline="") as part_file:
                header = part_file.readline()
                if not header_written:
                    handle.write(header)
                    header_written = True
                for line in part_file:
                    index, rest = line.split("\t", 1)
                    handle.write(f"{int(index) + offset}\t{rest}")


def _merged_manifest(manifests: list[dict], paths: list[Path], fingerprint: str) -> dict:
    ref = manifests[0]
    fields = {k: v for k, v in ref.items()
              if k not in ("summit_file", "schema", "content", "summit_version", "command", "created", "part",
                           "variants_sha256", "summary")}
    keys = dict.fromkeys(key for m in manifests for key in m["summary"])       # the first part's order, then any other key
    summary = {key: sum(int(m["summary"].get(key, 0)) for m in manifests) for key in keys}
    ordered = {}
    for key, value in fields.items():
        ordered[key] = value
        if key == "genotypes":
            ordered["variants_sha256"] = fingerprint
    ordered["summary"] = summary
    if "relatives" in ordered:
        weights = _weights(manifests)
        found = [m["relatives"]["genotype_relatedness"] for m in manifests]
        ordered["relatives"] = {**ordered["relatives"], "weight": float(sum(m["relatives"]["weight"] for m in manifests)),
                                "genotype_relatedness": None if None in found else float(np.average(found, weights=weights))}
    ordered["merged_from"] = {
        "n": len(paths), "merged_by": core_io._version(),
        "parts": [{"directory": path.name, "k": m["part"]["k"], "first_variant": m["part"]["first_variant"],
                   "last_variant": m["part"]["last_variant"], "created": m.get("created"),
                   **{key: m.get("options", {}).get(key) for key in TUNING}}
                  for path, m in zip(paths, manifests)]}
    header = core_io.make_header(ref["summit_file"], ref["schema"], command=ref["command"], content=ref["content"],
                                 **ordered)
    header["summit_version"] = ref["summit_version"]      # the version that computed the statistics
    return header
