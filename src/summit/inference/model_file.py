"""Model files (``summit.core.model``) from the fits of the summit engine: h2 and rg replicate dumps, and G×E fits.

- ``h2_model(DUMP)``: OUT.PHEN.jack written by ``summit --h2 ... --write-jack`` (with OUT.results.tsv and OUT.log);
- ``rg_model(DUMP)``: OUT.rg.jack written by ``summit --rg ... --write-jack`` (with OUT.log);
- ``GeneticMatrix``: the rg fits of the pairs of several traits in one run, which ``summit fit --matrix --write-model``
  writes as their joint genetic covariance matrix;
- ``gxe_fit_model(fit)``: the fit of ``summit --gxe-fit`` (``summit fit gxe``) in memory, which ``--write-model``
  writes; ``model_from_gxe_fit_json(PATH)`` reads the same from OUT.gxe.fit.json.

The dumps do not record the block sizes, and SUMMIT's h2 and rg jackknife weighs blocks by size. The sizes are rebuilt
from the log when the fit used contiguous blocks of equal SNP counts (``--njack N``, the default), and are otherwise
given with ``block_sizes``. Whatever the weights, they are kept only when the replicates reproduce the SE the fit
reported (in OUT.results.tsv or OUT.log), so that the model's standard errors are the fit's.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np

from ..core.jackknife import Blocks, delete_one
from ..core.model import GENETIC_COVARIANCE, Group, Model, ModelError, block_definition, genetic_matrix, \
    matrix_group, unique_identifiers

_NUM = r"([-+]?(?:[0-9.]+(?:[eE][-+]?[0-9]+)?|nan|inf))"
_RESULTS_TOLERANCE = 1e-6    # results.tsv carries 12 significant digits
_LOG_TOLERANCE = 1e-4        # the log carries 6


# ------------------------------------------------------------------------------------------------------- dumps
def read_dump(path: str | os.PathLike) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Column names, full-data row and replicate rows (B, columns) of a jackknife dump (# replicate ... header,
    rows 0..B-1, then full)."""
    with open(path, encoding="utf-8") as handle:
        lines = [line.rstrip("\n") for line in handle if line.strip()]
    if not lines or not lines[0].startswith("#"):
        raise ModelError(f"{path}: not a SUMMIT jackknife dump (no '# replicate' header)")
    columns = lines[0].lstrip("#").strip().split("\t")
    if columns[:1] != ["replicate"] or len(columns) < 2:
        raise ModelError(f"{path}: not a SUMMIT jackknife dump (the first column must be replicate)")
    labels, rows = [], []
    for k, line in enumerate(lines[1:], start=2):
        fields = line.split("\t")
        if len(fields) != len(columns):
            raise ModelError(f"{path}: line {k} has {len(fields)} fields, the header {len(columns)}")
        labels.append(fields[0])
        try:
            rows.append([float(x) for x in fields[1:]])
        except ValueError:
            raise ModelError(f"{path}: line {k} holds a value that is not a number") from None
    B = len(labels) - 1
    if B < 2 or labels != [str(i) for i in range(B)] + ["full"]:
        raise ModelError(f"{path}: rows must be replicates 0, 1, ... (at least two) and then full")
    values = np.asarray(rows, dtype=np.float64)
    return columns[1:], values[-1], values[:-1]


def _route_status(command: str, keywords=()):
    from ..commands.registry import route_status    # the registry imports no engine

    return route_status(command, keywords)


def _dump_prefix(path: Path, suffix_re: str) -> list[tuple[str, str]]:
    """(prefix, middle) splits of a dump name PREFIX.MIDDLE.jack, longest prefix first."""
    name = path.name
    if not name.endswith(".jack"):
        return []
    stem = name[: -len(".jack")]
    out = []
    for i in range(len(stem) - 1, 0, -1):
        if stem[i] == "." and re.fullmatch(suffix_re, stem[i + 1:]):
            out.append((str(path.with_name(stem[:i])), stem[i + 1:]))
    return out


def _read_text(path: str | None) -> str | None:
    if path is None or not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8", errors="replace") as handle:
        return handle.read()


def _even_sizes(text: str | None, start: int, n_snps: int | None, n_blocks: int, path: Any) -> tuple[list[int] | None,
                                                                                                    str]:
    """Block sizes of the first [jackknife] line after ``start`` when it is contiguous blocks of equal SNP counts.
    A delete-d jackknife (d > 1) is refused: a model holds delete-one replicates."""
    if text is None:
        return None, ""
    m = re.compile(r"\[jackknife\] (.*)").search(text, start)
    if m is None:
        return None, ""
    line = m.group(1)
    d = re.match(r"chr delete-(\d+)", line)
    if d is not None and int(d.group(1)) != 1:
        raise ModelError(f"{path}: the fit used a delete-{d.group(1)} chromosome jackknife; a model holds delete-one "
                         "replicates, so refit with --njack N or --njack chr")
    block = re.match(r"block mode with (\d+) contiguous blocks; balance=(\w+)", line)
    if block is None or n_snps is None:
        return None, line
    if int(block.group(1)) != n_blocks or block.group(2) != "snp" or n_snps < n_blocks:
        return None, line
    return [int(x) for x in np.diff(Blocks.even(n_snps, n_blocks).bounds)], line


def _choose_weights(path: Any, full: float, reps: np.ndarray, *, reported: float | None, reported_in: str,
                    tolerance: float, block_sizes: Sequence[float] | None, log_sizes: list[int] | None,
                    log_line: str, equal_weights: bool, n_snps: int | None) -> tuple[dict, np.ndarray, list[str]]:
    """The block definition whose weights reproduce the reported SE (sizes given, then sizes from the log, then
    equal), or the one asked for when there is no SE to compare with."""
    B = reps.shape[0]
    if equal_weights and block_sizes is not None:
        raise ModelError("give block_sizes or equal_weights, not both")
    candidates = []
    if block_sizes is not None:
        candidates.append(("sizes", list(block_sizes), "unknown", "the block sizes given"))
    elif equal_weights:
        candidates.append(("equal", None, "unknown", "equal weights, as asked"))
    else:
        if log_sizes is not None:
            candidates.append(("sizes", log_sizes, "contiguous, equal SNP counts",
                               "sizes from the fit's log (contiguous blocks of equal SNP counts)"))
        candidates.append(("equal", None, "unknown", "equal weights"))
    notes = []
    checkable = reported is not None and np.isfinite(reported) and reported > 0 and np.isfinite(full)
    if not checkable:
        if block_sizes is None and log_sizes is None and not equal_weights:
            raise ModelError(f"{path}: the block sizes are not in the dump or its log and no SE was found to check "
                             "weights against; give block_sizes, or equal_weights=True to weigh blocks equally")
        notes.append("the standard errors were not checked against the fit's (no reported SE was found)")
        kind, sizes, rule, where = candidates[0]
        definition, weights = block_definition(B, weights=kind, sizes=sizes, rule=rule, n_snps=n_snps,
                                               weights_source=where + ", not checked against the fit's SE")
        return definition, weights, notes
    tried = []
    for kind, sizes, rule, where in candidates:
        definition, weights = block_definition(B, weights=kind, sizes=sizes, rule=rule, n_snps=n_snps,
                                               weights_source=f"{where}, which reproduce the SE in {reported_in}")
        se = float(delete_one(np.array([full]), reps[:, None], weights).se[0])
        if abs(se / reported - 1.0) <= tolerance:
            return definition, weights, notes
        tried.append(f"{where} give {se:.6g}")
    detail = f" ({log_line})" if log_line and log_sizes is None else ""
    raise ModelError(f"{path}: the replicates do not reproduce the SE in {reported_in} ({reported:.6g}): "
                     f"{'; '.join(tried)}; the fit used blocks of unknown sizes{detail} or corrected its SE; "
                     "give block_sizes")


def _identifiers(columns: Sequence[str]) -> list[str]:
    return unique_identifiers([c.replace(".", "_") for c in columns])


def _count(value: str | None) -> int | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return int(round(x)) if np.isfinite(x) and x >= 0 else None


# ------------------------------------------------------------------------------------------------------- h2
def _h2_results(prefix: str, trait: str) -> tuple[float | None, float | None]:
    """h2 and its SE for one trait from PREFIX.results.tsv."""
    text = _read_text(prefix + ".results.tsv")
    if text is None:
        return None, None
    lines = [line.split("\t") for line in text.splitlines() if line.strip()]
    if not lines or "phen" not in lines[0] or "h2_se" not in lines[0]:
        return None, None
    head = lines[0]
    rows = [r for r in lines[1:] if len(r) == len(head) and r[head.index("phen")] == trait]
    if len(rows) != 1:
        return None, None
    try:
        return float(rows[0][head.index("h2")]), float(rows[0][head.index("h2_se")])
    except ValueError:
        return None, None


def _h2_fit_of(path: Path, trait: str | None) -> tuple[str | None, str | None, str | None]:
    """(OUT, trait, text of OUT.log) of a replicate dump OUT.TRAIT.jack; None for what is not found."""
    if trait is None:
        splits = _dump_prefix(path, r".+")
    else:
        splits = [(str(path)[: -len(f".{trait}.jack")], trait)] if path.name.endswith(f".{trait}.jack") else []
    for candidate, name in splits:
        if os.path.isfile(candidate + ".results.tsv") or os.path.isfile(candidate + ".log"):
            return candidate, name, _read_text(candidate + ".log")
    return None, splits[-1][1] if splits and trait is None else trait, None


def h2_block_starts(path: str | os.PathLike) -> list[str] | None:
    """The first SNP of each jackknife block of an h2 fit, from the log beside its dump; None when it does not say."""
    _, trait, log = _h2_fit_of(Path(path), None)
    found = re.search(r"\[jackknife\] blocks of " + re.escape(trait) + r" start at SNPs (.+)$", log, re.M) if log else None
    return found.group(1).split() if found else None


def h2_model(path: str | os.PathLike, *, trait: str | None = None, block_sizes: Sequence[float] | None = None,
             equal_weights: bool = False, snp_axis: str | None = None) -> Model:
    """The model of an h2 fit from its replicate dump OUT.PHEN.jack (``summit --h2 ... --write-jack``).

    Parameters are the dump's columns: sigma_g_k, sigma_e, sum_g, h2_cat_k (the h2 of SNP class k) and total_h2.
    OUT.results.tsv (or OUT.log) gives the reported SE that the block weights must reproduce, and OUT.log the
    number of SNPs of the fit. ``block_sizes`` gives the sizes when the fit's blocks were not of equal SNP counts
    (``--njack chr``, or blocks balanced on LD scores); ``equal_weights`` weighs blocks equally instead.
    """
    p = Path(path)
    columns, full, reps = read_dump(p)
    if columns[-1:] != ["total_h2"] or not any(c.startswith("sigma_g_") for c in columns):
        raise ModelError(f"{path}: not an h2 replicate dump (columns sigma_g_..., total_h2)")
    prefix, trait, log = _h2_fit_of(p, trait)
    n_snps = start = None
    if log is not None and trait is not None:
        m = re.search(r"Matched (\d+) SNPs in phenotype " + re.escape(trait) + r" out of", log)
        if m:
            n_snps, start = int(m.group(1)), m.end()
    log_sizes, log_line = _even_sizes(log, start, n_snps, reps.shape[0], path) if start is not None else (None, "")
    total = columns.index("total_h2")
    h2, reported = (None, None) if prefix is None or trait is None else _h2_results(prefix, trait)
    reported_in, tolerance = f"{prefix}.results.tsv", _RESULTS_TOLERANCE
    if reported is None and log is not None and trait is not None:
        m = re.search(r"\[h2\] completed phenotype \d+/\d+ " + re.escape(trait) + r": h2=" + _NUM + r" SE=" + _NUM, log)
        if m:
            h2, reported = float(m.group(1)), float(m.group(2))
            reported_in, tolerance = f"{prefix}.log", _LOG_TOLERANCE
    if h2 is not None and np.isfinite(h2) and abs(h2 - full[total]) > max(tolerance, 1e-8) * max(1.0, abs(h2)):
        raise ModelError(f"{path}: the dump's total_h2 ({full[total]:.6g}) is not the h2 in {reported_in} "
                         f"({h2:.6g}); the dump and the results come from different fits")
    blocks, weights, notes = _choose_weights(
        path, full[total], reps[:, total], reported=reported, reported_in=reported_in, tolerance=tolerance,
        block_sizes=block_sizes, log_sizes=log_sizes, log_line=log_line, equal_weights=equal_weights, n_snps=n_snps)
    blocks = _with_axis(blocks, snp_axis)
    names = _identifiers(columns)
    bins = [c[len("h2_cat_"):] for c in columns if c.startswith("h2_cat_")]
    groups = {}
    if trait:
        groups["h2"] = matrix_group([trait], np.array([[total]]), axis_name="trait", role=GENETIC_COVARIANCE,
                                    component="total")
    if len(bins) > 1:
        groups["h2_by_class"] = Group(axes=(tuple(bins),), index=np.array([columns.index(f"h2_cat_{b}") for b in bins]),
                                      axis_names=("SNP class",))
    counts, sample = {}, {}
    if log is not None and trait is not None:
        m = re.search(r"\[sumstats\] \[" + re.escape(trait) + r"\] using cov_rank=\S+ \(source=[^)]*\), n_scale=(\S+?)\.?$",
                      log, re.M)
        n = _count(m.group(1)) if m else None
        if n is not None:
            counts[f"GWAS N of {trait} less its covariate rank"] = n
            sample["n_scale"] = n
    if n_snps is not None:
        sample["n_snps"] = n_snps
    model = Model(
        parameters=names, estimate=full, replicates=reps, block_weights=weights, blocks=blocks, groups=groups,
        command="fit", keywords=[], status=_route_status("fit", ()), traits=[trait] if trait else [],
        sample=sample, counts=counts, source={"made_from": f"h2 replicate dump {os.fspath(path)}"},
        notes=notes + ["total_h2 is the heritability; h2_cat_k is the heritability of SNP class k"])
    return model.validate()


# ------------------------------------------------------------------------------------------------------- rg
def _rg_results(prefix: str) -> tuple[float, float] | None:
    """gamma_g_total and its SE from the one-row PREFIX.results.tsv of a single rg fit, or None."""
    text = _read_text(prefix + ".results.tsv")
    if not text:
        return None
    lines = [line.split("\t") for line in text.splitlines() if line.strip()]
    if len(lines) != 2 or "gamma_g_total" not in lines[0] or "gamma_g_total_se" not in lines[0]:
        return None
    row = dict(zip(lines[0], lines[1]))
    try:
        return float(row["gamma_g_total"]), float(row["gamma_g_total_se"])
    except ValueError:
        return None


def rg_model(path: str | os.PathLike, *, traits: Sequence[str] | None = None,
             block_sizes: Sequence[float] | None = None, equal_weights: bool = False,
             snp_axis: str | None = None) -> Model:
    """The model of an rg fit from its replicate dump OUT.rg.jack (``summit --rg ... --write-jack``).

    Parameters are the dump's columns: intercept_c (the sample-overlap covariance), gamma_g_k and gamma_g_total (the
    genetic covariance of SNP class k and in all) and rg_k and rg_total. The dump holds no replicates of each trait's
    h2, so the model has the covariance and rg of the pair but not its 2 x 2 genetic covariance matrix. OUT.log gives
    the traits, the number of SNPs and the reported SE of the covariance that the block weights must reproduce.
    """
    p = Path(path)
    columns, full, reps = read_dump(p)
    if columns[:1] != ["intercept_c"] or "gamma_g_total" not in columns or columns[-1:] != ["rg_total"]:
        raise ModelError(f"{path}: not an rg replicate dump (columns intercept_c, gamma_g_..., rg_total)")
    prefix = str(p)[: -len(".rg.jack")] if p.name.endswith(".rg.jack") else None
    log = _read_text(None if prefix is None else prefix + ".log")
    pair = None
    if log is not None:
        m = re.search(r"Phenotype \[(.+?)\] & \[(.+?)\] Total genetic covariance \(gamma_g\): " + _NUM
                      + r" \(SE: " + _NUM + r"\)", log)
        if m:
            pair = (m.group(1), m.group(2), float(m.group(3)), float(m.group(4)))
    names = list(traits) if traits is not None else ([pair[0], pair[1]] if pair else [])
    if names and len(names) != 2:
        raise ModelError("traits must name the two traits of the pair")
    n_snps = start = None
    if log is not None:
        m = re.search(r"Final SNP set for SUMCORE: keeping (\d+) SNPs", log)
        if m:
            n_snps, start = int(m.group(1)), m.end()
    log_sizes, log_line = _even_sizes(log, start, n_snps, reps.shape[0], path) if start is not None else (None, "")
    total = columns.index("gamma_g_total")
    gcov, reported = (pair[2], pair[3]) if pair else (None, None)
    reported_in, tolerance = f"{prefix}.log", _LOG_TOLERANCE
    table = _rg_results(prefix) if prefix is not None else None
    if table is not None:                # OUT.results.tsv (written since 19 Dec) carries the values in full
        gcov, reported = table
        reported_in, tolerance = f"{prefix}.results.tsv", 1e-6
        if names == [] and pair:
            names = [pair[0], pair[1]]
    if gcov is not None and np.isfinite(gcov) and abs(gcov - full[total]) > tolerance * max(1e-12, abs(gcov)):
        raise ModelError(f"{path}: the dump's gamma_g_total ({full[total]:.6g}) is not the covariance in {reported_in} "
                         f"({gcov:.6g}); the dump and the table come from different fits")
    blocks, weights, notes = _choose_weights(
        path, full[total], reps[:, total], reported=reported, reported_in=reported_in, tolerance=tolerance,
        block_sizes=block_sizes, log_sizes=log_sizes, log_line=log_line, equal_weights=equal_weights, n_snps=n_snps)
    blocks = _with_axis(blocks, snp_axis)
    counts, sample = {}, {}
    if log is not None:
        m = re.search(r"from (\d+) overlapping samples", log)
        if m:
            counts["people in both GWAS"] = int(m.group(1))
            sample["n_overlap"] = int(m.group(1))
        for name in names:
            m = re.search(r"\[sumstats\] \[" + re.escape(name) + r"\] using cov_rank=\S+ \(source=[^)]*\), n_scale=(\S+?)\.?$",
                          log, re.M)
            n = _count(m.group(1)) if m else None
            if n is not None:
                counts[f"GWAS N of {name} less its covariate rank"] = n
    if n_snps is not None:
        sample["n_snps"] = n_snps
    bins = [c[len("gamma_g_"):] for c in columns if c.startswith("gamma_g_") and c != "gamma_g_total"]
    groups = {}
    if len(bins) > 1:
        groups["gamma_g_by_class"] = Group(axes=(tuple(bins),), axis_names=("SNP class",),
                                           index=np.array([columns.index(f"gamma_g_{b}") for b in bins]))
        groups["rg_by_class"] = Group(axes=(tuple(bins),), axis_names=("SNP class",),
                                      index=np.array([columns.index(f"rg_{b}") for b in bins]))
    model = Model(
        parameters=_identifiers(columns), estimate=full, replicates=reps, block_weights=weights, blocks=blocks,
        groups=groups, command="fit", keywords=[], status=_route_status("fit", ()), traits=names, sample=sample,
        counts=counts, source={"made_from": f"rg replicate dump {os.fspath(path)}"},
        notes=notes + ["gamma_g_total is the genetic covariance and rg_total the genetic correlation of the pair; the "
                       "dump has no replicates of each trait's h2"])
    return model.validate()


def _with_axis(blocks: dict, snp_axis: str | None) -> dict:
    if snp_axis is None:
        return blocks
    definition, _ = block_definition(blocks["n_blocks"], weights=blocks["weights"], sizes=blocks["sizes"],
                                     labels=blocks["labels"], rule=blocks["rule"], n_snps=blocks["n_snps"],
                                     snp_axis=snp_axis, weights_source=blocks["weights_source"])
    return definition


# ------------------------------------------------------------------------------------- the matrix of several traits
class GeneticMatrix:
    """The genetic covariance matrix of several traits from the rg fits of their pairs, each trait with itself included.

    Every entry, diagonal ones too, comes from the covariance equation, so that proportional genetic effects give a
    difference such as G_ii - G_ij^2 / G_jj of exactly 0. The fits must use one SNP set and one block design, so that their
    replicates pair; ``add`` keeps the replicates of a fit and lets its other arrays go."""

    def __init__(self) -> None:
        self.entries: dict[tuple[str, str], np.ndarray] = {}
        self.overlap: dict[tuple[str, str], tuple[float, float]] = {}          # overlapping covariance and its standard error
        self.people: dict[str, int] = {}
        self.sizes = self.view = None

    def add(self, name1: str, name2: str, fit: Any) -> None:
        p = fit.prepared
        sizes = np.asarray(p.unit_sizes, dtype=np.float64)
        view = p.trace_view
        if self.sizes is None:
            left_out = np.asarray(p.jackknife.D) > 0.5
            if left_out.shape[0] != left_out.shape[1] or not np.all(left_out.sum(axis=0) == 1):
                raise ModelError("a model holds delete-one replicates; fit with --njack N or --njack chr")
            self.sizes, self.chromosomes = sizes, p.jackknife.mode == "chr"
            self.classes = [str(x) for x in np.asarray(view.annot_header).ravel()]
            self.n_snps, self.snp_axis = view.nsnps, _snp_axis(view.snps)
        elif view.nsnps != self.n_snps or not np.array_equal(sizes, self.sizes):
            raise ModelError(f"{name1} and {name2} kept other SNPs than the pairs before them, so their replicates do not "
                             "pair; give the traits one set of SNPs and alleles")
        reps = np.asarray(fit.gamma_reps, dtype=np.float64)
        total = np.where(np.isnan(reps).all(axis=1), np.nan, np.nansum(reps, axis=1))
        reps = np.column_stack([reps, total]) if reps.shape[1] > 1 else total[:, None]
        with np.errstate(invalid="ignore"):
            se = float(delete_one(reps[-1, -1:], reps[:-1, -1:], sizes).se[0])
        if fit.rg_se_method == "jackknife" and np.isfinite(se) and abs(se / float(fit.gamma_total[1]) - 1.0) > 1e-6:
            raise ModelError(f"the replicates of {name1} and {name2} do not reproduce the SE of their fit ({se:.6g} and "
                             f"{float(fit.gamma_total[1]):.6g})")
        self.entries[name1, name2] = reps
        c = np.asarray(fit.intercept.c, dtype=np.float64).ravel()
        self.overlap[name1, name2] = float(c[0]), float(np.nan_to_num(c[1])) if c.size > 1 else 0.0
        self.people.update({name1: int(round(float(p.n1_scale))), name2: int(round(float(p.n2_scale)))})

    def model(self, traits: Sequence[str], *, made_from: str) -> Model:
        n, B = len(traits), self.sizes.size
        components = [*self.classes, "total"] if len(self.classes) > 1 else ["total"]
        values = np.full((len(components), B + 1, n, n), np.nan)
        for (a, b), reps in self.entries.items():
            i, j = traits.index(a), traits.index(b)
            values[:, :, i, j] = values[:, :, j, i] = reps.T
        names, estimate, replicates, groups = genetic_matrix(traits, components, values[:, -1], values[:, :-1])
        overlap = np.full((2, n, n), np.nan)
        for (a, b), c in self.overlap.items():
            i, j = traits.index(a), traits.index(b)
            overlap[:, i, j] = overlap[:, j, i] = c
        blocks, weights = block_definition(
            B, sizes=self.sizes, rule="chromosomes" if self.chromosomes else "contiguous, equal SNP counts",
            n_snps=self.n_snps, snp_axis=self.snp_axis, weights_source="the SNPs of each block of the fits")
        return Model(
            parameters=names, estimate=estimate, replicates=replicates, block_weights=weights, blocks=blocks,
            groups=groups, command="fit", status=_route_status("fit", ()), traits=list(traits),
            classes=self.classes if len(self.classes) > 1 else [], sample={"n_snps": self.n_snps},
            counts={f"GWAS N of {name} less its covariate rank": self.people[name] for name in traits},
            source={"made_from": made_from}, extra={"overlap_covariance": overlap[0], "overlap_covariance_se": overlap[1]},
            notes=["G is the genetic covariance of the standardized traits; its diagonal is the covariance of each trait "
                   "with itself (close to its h2)"]).validate()


def _snp_axis(snps: Any) -> str:
    digest = hashlib.sha256()
    for start in range(0, len(snps), 1 << 20):
        digest.update(("\n".join(map(str, snps[start:start + (1 << 20)])) + "\n").encode("utf-8"))
    return digest.hexdigest()


# ------------------------------------------------------------------------------------------------------- G×E fits
def _gxe_names(components: Sequence[str]) -> list[str]:
    plain = [str(c).replace(":", "_") for c in components]
    return unique_identifiers(plain + ["prop_" + c for c in plain])


def gxe_fit_model(fit: Any, *, trait: str | None = None, n: int | None = None, reference_n: int | None = None,
                  made_from: str = "summit --gxe-fit") -> Model:
    """The model of a ``summit --gxe-fit`` fit (a GxEFitResult): its coefficients (G:..., GxE:..., NxE, residual) and
    their proportions of the variance, with the jackknife replicates the fit computed.

    The fit's jackknife weighs each block by its SNP count (``jackknife_block_sizes``), chromosomes included, and the
    model takes the same weights, so its standard errors are the fit's (checked when the fit carries them). A fit
    written before 19 December 2026 has no block sizes and weighed blocks equally; its model weighs them equally too.
    ``n`` is the number of people of the trait and ``reference_n`` of the reference.
    """
    components = [str(c) for c in fit.component_names]
    coefficients = np.asarray(fit.coefficients, dtype=np.float64)
    proportions = np.asarray(fit.proportions, dtype=np.float64)
    if fit.jackknife_coefficients is None or fit.jackknife_proportions is None:
        raise ModelError("the G×E fit has no jackknife replicates; fit it with --njack")
    reps = np.concatenate([np.asarray(fit.jackknife_coefficients, dtype=np.float64),
                           np.asarray(fit.jackknife_proportions, dtype=np.float64)], axis=1)
    k = len(components)
    if coefficients.shape != (k,) or proportions.shape != (k,) or reps.ndim != 2 or reps.shape[1] != 2 * k:
        raise ModelError("the G×E fit's coefficients, proportions and replicates do not match its components")
    labels = [str(x) for x in fit.jackknife_block_labels] or None
    if labels is not None and (len(labels) != reps.shape[0] or len(set(labels)) != len(labels)):
        labels = None
    sizes = [int(x) for x in (getattr(fit, "jackknife_block_sizes", None) or ())]
    if sizes and len(sizes) != reps.shape[0]:
        raise ModelError(f"the G×E fit has {len(sizes)} block sizes for {reps.shape[0]} jackknife replicates")
    if sizes:
        blocks, weights = block_definition(
            reps.shape[0], weights="sizes", sizes=sizes, labels=labels, rule="chromosomes or contiguous blocks",
            n_snps=int(sum(sizes)), weights_source="the fit's own jackknife, which weighs each block by its SNP count")
        weighting = "weighs each block by its SNP count"
    else:
        blocks, weights = block_definition(
            reps.shape[0], weights="equal", labels=labels, rule="chromosomes or contiguous blocks",
            weights_source="the fit's own jackknife, written before block sizes were recorded, which weighed blocks "
                           "equally whatever their size")
        weighting = "weighed blocks equally (a fit written before block sizes were recorded)"
    estimate = np.concatenate([coefficients, proportions])
    person = getattr(fit, "person_level_covariance", None)
    if person is not None:
        person = np.asarray(person, dtype=np.float64)
        if person.shape != (2 * k, 2 * k):
            raise ModelError("the G×E fit's person-level covariance does not match its coefficients and proportions")
    between = getattr(fit, "crossblock_covariance", None)
    if between is not None:
        between = np.asarray(between, dtype=np.float64)
        if between.shape != (2 * k, 2 * k):
            raise ModelError("the G×E fit's between-block covariance does not match its coefficients and proportions")
    reported = [getattr(fit, "coefficient_standard_errors", None), getattr(fit, "proportion_standard_errors", None)]
    if all(r is not None for r in reported):
        reported = np.concatenate([np.asarray(r, dtype=np.float64) for r in reported])
        variance = np.diag(delete_one(estimate, reps, weights).covariance)
        if person is not None:
            variance = variance + np.diag(person)
        if between is not None:
            variance = variance + np.diag(between)
        se = np.sqrt(np.clip(variance, 0.0, None))
        given = np.isfinite(reported)              # N×E SEs are blank (NaN) when the person-level term is missing
        if reported.shape != se.shape or not np.allclose(se[given], reported[given], rtol=1e-9, atol=0.0):
            raise ModelError("the G×E fit's replicates and block weights do not reproduce its standard errors")
    counts, sample = {}, {}
    if n is not None:
        counts[f"people in the fit{' of ' + trait if trait else ''}"] = int(n)
        sample["n"] = int(n)
    if reference_n is not None:
        counts["people in the reference"] = int(reference_n)
        sample["reference_n"] = int(reference_n)
    fraction = getattr(fit, "phenotype_residual_variance_fraction", None)
    if fraction is not None and np.isfinite(fraction):
        sample["phenotype_residual_variance_fraction"] = float(fraction)
    groups = {
        "coefficient": Group(axes=(tuple(components),), index=np.arange(k), axis_names=("component",)),
        "proportion": Group(axes=(tuple(components),), index=np.arange(k, 2 * k), axis_names=("component",)),
    }
    extra = {"normal_matrix": np.asarray(fit.normal_matrix, dtype=np.float64),
             "normal_rhs": np.asarray(fit.rhs, dtype=np.float64)}
    notes = ["parameters are the coefficients of the components and, prefixed prop_, their proportions of the "
             f"variance; the fit's jackknife {weighting}, and the model's standard errors are the fit's"]
    if between is not None:
        notes.append("the between-block signal covariance (products of genetic values across blocks) is added to the "
                     "jackknife")
    if person is not None:
        notes.append("the person-level covariance of the moments (the N×E standard errors) is added to the jackknife")
    else:
        notes.append("the fit has no person-level term, so the N×E standard errors here are the jackknife alone, "
                     "which understates them; the fit itself leaves them blank. Score the trait with this SUMMIT "
                     "and refit for valid ones")
    model = Model(
        parameters=_gxe_names(components), estimate=estimate, replicates=reps,
        block_weights=weights, blocks=blocks, groups=groups, extra=extra, command="fit", keywords=["gxe"],
        status=_route_status("fit", ("gxe",)), traits=[trait] if trait else [], sample=sample, counts=counts,
        source={"made_from": made_from, "solve_method": str(getattr(fit, "solve_method", ""))},
        notes=notes, added={name: value for name, value in (("crossblock", between), ("person_level", person))
                            if value is not None})
    return model.validate()


def model_from_gxe_fit_json(path: str | os.PathLike) -> Model:
    """The model of OUT.gxe.fit.json written by ``summit --gxe-fit`` (``summit fit gxe``)."""
    from types import SimpleNamespace

    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError) as error:
        raise ModelError(f"{path}: cannot read the G×E fit ({error})") from None
    if not isinstance(payload, dict) or payload.get("kind") != "summit.gxe.fit":
        raise ModelError(f"{path}: not a summit --gxe-fit file (kind summit.gxe.fit)")
    missing = [k for k in ("component_names", "coefficients", "proportions", "jackknife_coefficients",
                           "jackknife_proportions", "normal_matrix", "rhs") if k not in payload]
    if missing:
        raise ModelError(f"{path}: the G×E fit lacks {', '.join(missing)}")

    def array(key):
        value = payload[key]
        try:
            return np.array([[np.nan if x is None else x for x in row] for row in value] if value and
                            isinstance(value[0], list) else [np.nan if x is None else x for x in value],
                            dtype=np.float64)
        except (TypeError, ValueError):
            raise ModelError(f"{path}: {key} must hold numbers") from None

    fit = SimpleNamespace(
        component_names=payload["component_names"], coefficients=array("coefficients"),
        proportions=array("proportions"), jackknife_coefficients=array("jackknife_coefficients"),
        jackknife_proportions=array("jackknife_proportions"),
        jackknife_block_labels=payload.get("jackknife_block_labels") or (),
        jackknife_block_sizes=payload.get("jackknife_block_sizes") or (),
        coefficient_standard_errors=(array("coefficient_standard_errors")
                                     if "coefficient_standard_errors" in payload else None),
        proportion_standard_errors=(array("proportion_standard_errors")
                                    if "proportion_standard_errors" in payload else None),
        normal_matrix=array("normal_matrix"),
        rhs=array("rhs"), solve_method=payload.get("solve_method", ""),
        phenotype_residual_variance_fraction=payload.get("phenotype_residual_variance_fraction"),
        person_level_covariance=(array("person_level_covariance")
                                 if payload.get("person_level_covariance") is not None else None),
        crossblock_covariance=(array("crossblock_covariance")
                               if payload.get("crossblock_covariance") is not None else None))
    try:
        model = gxe_fit_model(fit, made_from=f"G×E fit {os.fspath(path)}")
    except ModelError as error:
        raise ModelError(f"{path}: {error}") from None
    model.path = os.fspath(path)
    return model


def gxe_moments_summary(path: str | os.PathLike | None) -> tuple[str | None, int | None]:
    """The phenotype name and number of people of a G×E moments file (OUT.TRAIT.gxe.moments.json), else None."""
    if path is None:
        return None, None
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return None, None
    if not isinstance(payload, dict):
        return None, None
    name, n = payload.get("phenotype"), payload.get("n_samples")
    name = str(name) if isinstance(name, str) and name else None
    n = int(n) if isinstance(n, int) and not isinstance(n, bool) and n >= 0 else None
    return name, n
