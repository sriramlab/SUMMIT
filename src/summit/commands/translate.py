"""Commands of the current layout that run an existing engine.

Each command, keyword set and step maps to the command line of the engine that does the work (the older commands,
which keep working), so results are the same whichever form is used. The table ROUTES holds the mapping; options
the table does not name are passed to the engine unchanged, so every engine option stays reachable.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
from pathlib import Path
import shlex
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

from ..core import cli as core_cli

POSITIONAL = "<positional>"


@dataclass(frozen=True)
class Step:
    """One step of a command: the engine command it runs and how the shared options map onto it."""
    engine: tuple[str, ...]                 # engine command words; () is the flag-based command (summit --h2 ...)
    makes: str                              # what the step writes, for --help and --dry-run
    options: dict = field(default_factory=dict)   # option (argparse dest) -> engine flag, or POSITIONAL
    required: tuple[str, ...] = ()
    content: str = "aggregate"              # "aggregate" or "participant-level"
    build: Callable | None = None           # custom translation: (ctx) -> list of Call
    older: str = ""                         # the older command this step replaces, when it is the flag form
    replaces: bool = True                   # False: the step never replaces existing outputs, so --overwrite is refused


@dataclass
class Call:
    """One engine run: the engine's command line, or a Python function (used for summit sumstats)."""
    tokens: list[str]
    function: Callable | None = None
    label: str = ""
    shown: str = ""

    def show(self) -> str:
        return self.shown or "summit " + " ".join(shlex.quote(t) for t in self.tokens)


@dataclass
class Context:
    command: str
    keywords: tuple[str, ...]
    step_name: str
    step: Step
    args: argparse.Namespace
    extra: list[str]


def _njack(value: str) -> str:
    text = str(value).strip().lower()
    if text == "chr" or (text.isdigit() and int(text) > 1):
        return text
    raise argparse.ArgumentTypeError("--njack takes a number of blocks (2 or more) or chr")


# Options shared by the commands: name -> (argparse keywords, help). The engines' own spellings are in ROUTES.
OPTION_HELP = {
    "geno": dict(help="genotypes: PREFIX of PLINK files PREFIX.bed, .bim and .fam"),
    "pheno": dict(help="phenotype table: FID IID (or IID) then one column per trait"),
    "trait": dict(action="append", metavar="NAME", help="trait column(s); repeat or separate with commas"),
    "covar": dict(help="covariate table: FID IID (or IID) then one column per covariate"),
    "contexts": dict(help="context table: FID IID then one column per context, such as age, sex or a treatment"),
    "context": dict(action="append", metavar="NAME",
                    help="context column(s) of --contexts, each its own model (summit ldscore gxe: default every "
                         "column; later steps: the context whose reference to use)"),
    "keep": dict(help="people to analyze: FID IID per line, or IID"),
    "annot": dict(help="SNP annotation file (one column per SNP class); '@' stands for the chromosome number"),
    "ldscores": dict(help="LD scores made by summit ldscore (a file, or the --out prefix of summit ldscore)"),
    "sumstats": dict(nargs="+", metavar="FILE",
                     help="summary statistics: text tables, or a summit sumstats output as PREFIX.sumstats:TRAIT"),
    "pairs": dict(help="related pairs: IID1 IID2 [FID1 FID2] [kinship]"),
    "config": dict(help="JSON file listing the inputs of this step (its format is on the wiki page of the step)"),
    "weights": dict(help="polygenic-score weights made by summit pgs"),
    "method": dict(help="estimator for binary traits: pcgc (default), liability, pcgc-inverse, pcgc-basis or pcgc-ld"),
    "matrix": dict(action="store_true",
                   help="genetic correlation of every pair of traits: several --sumstats inputs, or one summit "
                        "sumstats output with several traits (--trait picks some); OUT is then a directory"),
    "njack": dict(type=_njack, metavar="N|chr", help="jackknife blocks (default 200; chr for summit fit gxe), or "
                                                     "chr for one block per chromosome"),
    "seed": dict(type=int, help="random seed"),
    "block_size": dict(type=int, metavar="N", help="variants per genotype block"),
}

FLAG = dict(out="--out", threads="--num-threads", memory_gib="--memory-gib", seed="--seed", block_size="--block-size",
            quiet="--suppress")
ADMIXED = dict(out="--out", threads="--threads", block_size="--step")


# ------------------------------------------------------------------------------------------------ path helpers
def _ldscore_file(path: str) -> str:
    """An LD-score file, given as itself or as the --out prefix of summit ldscore."""
    if "@" in path or os.path.exists(path):
        return path
    for suffix in (".gw.ldscore.gz", ".l2.ldscore.gz"):
        if os.path.exists(path + suffix):
            return path + suffix
    raise core_cli.CommandError(f"no LD scores at {path} (looked for {path} and {path}.gw.ldscore.gz); make them with "
                                f"summit ldscore --geno ... --out {path}")


def _gxe_reference(path: str, context: str | None = None) -> str:
    """The G×E reference at the --out prefix of summit ldscore gxe (or its .gxe.ref.json). With several contexts in
    one run the prefix holds one reference per context, and --context picks one."""
    if path.endswith(".gxe.ref.json") and context is None:
        return path
    multi = _gxe_multi_references(path)
    if context is not None:
        if context in multi:
            return multi[context]
        if not multi and os.path.exists(path + ".gxe.ref.json"):
            env = _reference_context(path + ".gxe.ref.json")
            if env == context:
                return path + ".gxe.ref.json"
            raise core_cli.CommandError(f"the G×E reference {path} is for context {env!r}, not {context!r}")
        if multi:
            raise core_cli.CommandError(f"{path} has references for the contexts {', '.join(multi)}, not {context!r}")
    elif os.path.exists(path + ".gxe.ref.json"):
        return path + ".gxe.ref.json"
    elif multi:
        raise core_cli.CommandError(f"{path} has one reference per context ({', '.join(multi)}); choose one with "
                                    "--context")
    raise core_cli.CommandError(f"no G×E reference at {path} (looked for {path}.gxe.ref.json); make it with "
                                f"summit ldscore gxe --geno ... --contexts ... --out {path}")


def _gxe_multi_references(path: str) -> dict:
    """Context -> reference file of a summit ldscore gxe run with several contexts (OUT.gxe.multi.json)."""
    manifest = path + ".gxe.multi.json"
    if not os.path.exists(manifest):
        return {}
    with open(manifest) as handle:
        entries = json.load(handle).get("references", [])
    base = os.path.dirname(manifest)
    return {e["environment"]: os.path.join(base, os.path.basename(e["reference"])) for e in entries}


def _reference_context(ref: str) -> str | None:
    try:
        with open(ref) as handle:
            return json.load(handle).get("environment")
    except (OSError, ValueError):
        return None


def _context_columns(path: str) -> list[str]:
    """Column names of a context table (its header line only)."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as handle:
        header = handle.readline().split()
    return [c for c in header if c.lstrip("#") not in ("FID", "IID")]


def _ld_header(path: str) -> list[str]:
    files = sorted(glob.glob(path.replace("@", "*"))) if "@" in path else [path]
    opener = gzip.open if files[0].endswith(".gz") else open
    with opener(files[0], "rt") as handle:
        return handle.readline().split()


def _is_rg_manifest(path: str) -> bool:
    if not path.endswith((".tsv", ".txt", ".csv")) or not os.path.isfile(path):
        return False
    with open(path, "rt") as handle:
        cols = set(handle.readline().replace(",", "\t").split())
    return {"phen1", "phen2", "sumstats1", "sumstats2"} <= cols


def _one(ctx: Context, name: str) -> str:
    value = getattr(ctx.args, name)
    if isinstance(value, list):
        if len(value) != 1:
            raise core_cli.CommandError(f"--{name.replace('_', '-')} takes one value in this step")
        value = value[0]
    return value


def _tokens_for(ctx: Context, names: Sequence[str], mapping: dict) -> list[str]:
    """Engine flags for the options in ``names`` that are set, using ``mapping``."""
    out = []
    for name in names:
        value = getattr(ctx.args, name, None)
        if value in (None, False, []):
            continue
        flag = mapping[name]
        if value is True:
            out.append(flag)
        elif isinstance(value, list) and name == "sumstats":
            out += list(value) if flag == POSITIONAL else [flag, *value]
        elif isinstance(value, list):
            joined = ",".join(core_cli.split_list(value))
            out += [joined] if flag == POSITIONAL else [flag, joined]
        else:
            out += [str(value)] if flag == POSITIONAL else [flag, str(value)]
    return out


def _order(name: str) -> int:
    """Data options first, in the order of OPTION_HELP, then --out and the running options."""
    names = list(OPTION_HELP)
    return names.index(name) if name in names else len(names) + ("out", "threads", "memory_gib").index(name) \
        if name in ("out", "threads", "memory_gib") else len(names) + 5


def _generic(ctx: Context) -> list[Call]:
    step = ctx.step
    used = sorted((name for name in step.options if getattr(ctx.args, name, None) not in (None, False, [])),
                  key=_order)
    tokens = list(step.engine)
    positional = [t for n in used if step.options[n] == POSITIONAL for t in _tokens_for(ctx, [n], step.options)]
    flags = _tokens_for(ctx, [n for n in used if step.options[n] != POSITIONAL], step.options)
    return [Call(tokens + positional + flags + ctx.extra)]


# ------------------------------------------------------------------------------------- custom translations
def _fit_sumstats(ctx: Context) -> list[Call]:
    """summit fit [relatives]: heritability from one input, genetic correlation from two (or an rg manifest)."""
    a = ctx.args
    if (a.geno or a.pheno) and "relatives" in ctx.keywords:
        raise core_cli.CommandError("summit fit relatives starts from statistics that carry the related pairs' part "
                                    "(summit sumstats relatives) and LD scores with LD_REL columns (summit ldscore "
                                    "relatives); it does not run from --geno and --pheno")
    if a.geno or a.pheno:
        return _fit_from_genotypes(ctx)
    if not a.sumstats or not a.ldscores:
        raise core_cli.CommandError("summit fit needs --sumstats and --ldscores (or --geno and --pheno to make them)")
    stray = [f"--{n}" for n in ("covar", "keep") + (() if a.matrix else ("trait",)) if getattr(a, n)]
    if stray:
        raise core_cli.CommandError(f"{', '.join(stray)} are used only when summit fit starts from --geno and --pheno")
    if a.matrix:
        return _fit_matrix(ctx)
    ld = _ldscore_file(a.ldscores)
    if "relatives" in ctx.keywords and not any(c.startswith("LD_REL") for c in _ld_header(ld)):
        raise core_cli.CommandError(f"{ld} has no related-pair columns (LD_REL_*); make the LD scores with "
                                    "summit ldscore relatives --pairs ...")
    s = a.sumstats
    if len(s) == 1:
        head = ["--rg", s[0]] if _is_rg_manifest(s[0]) else ["--h2", s[0]]
    elif len(s) == 2:
        head = ["--rg", f"{s[0]},{s[1]}"]
    else:
        raise core_cli.CommandError("summit fit takes one --sumstats input for heritability, two for a genetic "
                                    "correlation, or an rg manifest (columns phen1 phen2 sumstats1 sumstats2) for many "
                                    "pairs")
    tokens = head + ["--ldscores", ld] + _tokens_for(ctx, ["annot", "njack", "seed", "threads", "out", "quiet"],
                                                        dict(FLAG, annot="--annot", njack="--njack"))
    return [Call(tokens + ctx.extra)]


def _matrix_inputs(ctx: Context) -> list[tuple[str, str]]:
    """(name, input) of each trait for the genetic-correlation matrix."""
    from ..gwas.bundle import Bundle, parse_trait_spec
    from .. import utils

    a = ctx.args
    chosen = core_cli.split_list(a.trait)
    items = []
    for spec in a.sumstats:
        parsed = parse_trait_spec(spec)
        if parsed is not None and parsed[1] is None:
            path = parsed[0]
            traits = Bundle(path).traits
            if chosen:
                absent = [t for t in chosen if t not in traits]
                if absent:
                    raise core_cli.CommandError(f"{path} has no trait {', '.join(absent)}")
                traits = [t for t in traits if t in chosen]
            items += [(t, f"{path}:{t}") for t in traits]
        else:
            items.append((utils._phen_name_from_path(spec), spec))
    names = [n for n, _ in items]
    if len(items) < 2:
        raise core_cli.CommandError("--matrix needs at least two traits")
    if len(set(names)) != len(names):
        raise core_cli.CommandError("--matrix: two inputs have the same trait name; rename the files")
    return items


def _fit_matrix(ctx: Context, items=None, ldscores=None) -> list[Call]:
    a = ctx.args
    if not a.out:
        raise core_cli.CommandError("summit fit --matrix needs --out (a directory)")
    items = items or _matrix_inputs(ctx)
    pairs_file = a.out + ".pairs.tsv"

    def write_pairs() -> int:
        from ..core import io as core_io
        rows = ["phen1\tphen2\tsumstats1\tsumstats2"]
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                rows.append("\t".join((items[i][0], items[j][0], items[i][1], items[j][1])))
        core_io.atomic_write_text(pairs_file, "\n".join(rows) + "\n")
        return 0

    n = len(items)
    write = Call([], function=write_pairs, label=f"{n * (n - 1) // 2} pair{'s' if n > 2 else ''} of {n} traits",
                 shown=f"write {pairs_file}")
    tokens = ["--rg", pairs_file, "--ldscores", ldscores or _ldscore_file(a.ldscores), "--out", a.out]
    tokens += _tokens_for(ctx, ["annot", "njack", "seed", "threads", "quiet"],
                          dict(FLAG, annot="--annot", njack="--njack"))
    return [write, Call(tokens + ctx.extra, label="heritability of each trait and genetic correlation of each pair")]


def _fit_from_genotypes(ctx: Context) -> list[Call]:
    """summit fit --geno --pheno: LD scores, then summary statistics, then heritability of each trait."""
    a = ctx.args
    missing = [n for n, v in (("--geno", a.geno), ("--pheno", a.pheno), ("--out", a.out)) if not v]
    if missing:
        raise core_cli.CommandError(f"summit fit from genotypes needs {', '.join(missing)}")
    if a.sumstats or a.ldscores:
        raise core_cli.CommandError("give either --geno and --pheno, or --sumstats and --ldscores")
    if ctx.extra:
        raise core_cli.CommandError("engine options cannot be passed when summit fit runs several steps "
                                    f"({' '.join(ctx.extra)}); run summit ldscore, summit sumstats and summit fit "
                                    "one by one instead")
    out = a.out
    ld = ["--geno", a.geno, "--out", out + ".ld"] + _tokens_for(
        ctx, ["covar", "annot", "seed", "threads", "memory_gib", "quiet"], dict(FLAG, covar="--covar", annot="--annot"))
    gw = ["sumstats", "--geno", a.geno, "--pheno", a.pheno, "--out", out + ".gwas", "--quiet"]
    gw += _tokens_for(ctx, ["covar", "keep", "threads", "memory_gib"],
                      dict(covar="--covar", keep="--keep", threads="--threads", memory_gib="--memory-gib"))
    if a.trait:
        gw += ["--trait", ",".join(core_cli.split_list(a.trait))]
    if a.overwrite:
        gw.append("--overwrite")
    if a.keep:
        raise core_cli.CommandError("--keep is not available when summit fit makes the LD scores; the LD scores "
                                    "would use everyone in --geno")
    first = [Call(ld, label="LD scores"), Call(gw, label="summary statistics")]
    if a.matrix:
        columns = core_cli.table_columns(a.pheno)
        traits = core_cli.split_list(a.trait) or columns[2 if columns[:1] == ["FID"] else 1:]
        items = [(t, f"{out}.gwas.sumstats:{t}") for t in traits]
        if len(items) < 2:
            raise core_cli.CommandError("--matrix needs at least two traits")
        return first + _fit_matrix(ctx, items, out + ".ld.gw.ldscore.gz")
    h2 = ["--h2", out + ".gwas.sumstats", "--ldscores", out + ".ld.gw.ldscore.gz", "--out", out]
    h2 += _tokens_for(ctx, ["annot", "njack", "threads", "quiet"],
                      dict(FLAG, annot="--annot", njack="--njack"))
    return first + [Call(h2, label="heritability")]


def _fit_gxe(ctx: Context) -> list[Call]:
    a = ctx.args
    if not a.ldscores or not a.sumstats:
        raise core_cli.CommandError("summit fit gxe needs --ldscores (the reference made by summit ldscore gxe) and "
                                    "--sumstats (the PREFIX.TRAIT written by summit sumstats gxe)")
    ref = _gxe_reference(a.ldscores, core_cli.split_list(a.context)[0] if a.context else None)
    if a.context and len(core_cli.split_list(a.context)) > 1:
        raise core_cli.CommandError("summit fit gxe fits one context per run; give one --context")
    prefix = _one(ctx, "sumstats")
    files = {flag: prefix + suffix for flag, suffix in (("--gxe-gwas", ".gxe.gwas.tsv.gz"),
                                                         ("--gwis", ".gxe.gwis.tsv.gz"),
                                                         ("--gxe-moments", ".gxe.moments.json"))}
    absent = [path for path in files.values() if not os.path.exists(path)]
    if absent:
        found = sorted(p[: -len(".gxe.gwas.tsv.gz")] for p in glob.glob(prefix + "*.gxe.gwas.tsv.gz"))
        hint = f"; prefixes found: {', '.join(found[:6])}" if found else ""
        raise core_cli.CommandError(f"--sumstats {prefix}: missing {', '.join(absent)}{hint}")
    tokens = ["--gxe-fit", ref] + [t for flag, path in files.items() for t in (flag, path)]
    tokens += _tokens_for(ctx, ["njack", "out", "quiet", "overwrite"],
                          dict(FLAG, njack="--njack", overwrite="--gxe-overwrite"))
    return [Call(tokens + ctx.extra)]


def _pcgc_files(prefix: str) -> tuple[str, str]:
    return prefix + ".binary.sumstats.npz", prefix + ".binary.ldscores.npz"


def _extra_value(extra: list[str], flag: str) -> str | None:
    """The value of an engine option passed through unchanged (--flag VALUE or --flag=VALUE); the last one wins."""
    value = None
    for i, token in enumerate(extra):
        if token == flag and i + 1 < len(extra):
            value = extra[i + 1]
        elif token.startswith(flag + "="):
            value = token.split("=", 1)[1]
    return value


def _fit_binary(ctx: Context) -> list[Call]:
    """summit fit binary: PCGC from saved moments, or from genotypes and a table of people (both steps)."""
    a = ctx.args
    method = ["--binary-method", a.method or "pcgc"]
    common = _tokens_for(ctx, ["threads", "quiet"], FLAG)
    if a.geno or a.pheno:
        if not (a.geno and a.pheno and a.out):
            raise core_cli.CommandError("summit fit binary from genotypes needs --geno, --pheno (the table of people "
                                        "with case status and risks) and --out")
        prep = method + ["--make-binary-sumstats", a.pheno, "--geno", a.geno, "--out", a.out + ".moments"]
        prep += _tokens_for(ctx, ["annot", "seed", "block_size", "memory_gib"], dict(FLAG, annot="--annot")) + common
        prep += ctx.extra
        if _extra_value(ctx.extra, "--binary-output-format") == "combined":
            inputs = ["--h2", a.out + ".moments.binary.npz"]
        else:
            s, l = _pcgc_files(a.out + ".moments")
            inputs = ["--h2", s, "--ldscores", l]
        fit = method + inputs + ["--out", a.out] + _tokens_for(ctx, ["njack"], dict(njack="--njack"))
        return [Call(prep, label="reference and trait moments"), Call(fit + common, label="fit")]
    if not a.sumstats:
        raise core_cli.CommandError("summit fit binary needs --sumstats (moments made by summit fit binary --geno, or "
                                    "their prefix) or --geno and --pheno")
    if a.memory_gib:
        raise core_cli.CommandError("--memory-gib applies when summit fit binary starts from --geno; a fit of saved "
                                    "moments needs little memory")
    s = _one(ctx, "sumstats")
    l = a.ldscores
    if not os.path.exists(s) and os.path.exists(_pcgc_files(s)[0]):
        s, l = _pcgc_files(s)[0], l or _pcgc_files(s)[1]
    elif not os.path.exists(s) and os.path.exists(s + ".binary.npz"):
        s = s + ".binary.npz"
    tokens = method + ["--h2", s] + (["--ldscores", l] if l else [])
    tokens += _tokens_for(ctx, ["njack", "out"], dict(FLAG, njack="--njack")) + common
    return [Call(tokens + ctx.extra)]


def _fit_binary_cross(ctx: Context) -> list[Call]:
    """summit fit binary --step cross: the pair's moments given as their two files, or as the prefix that
    summit ldscore binary --config wrote them under."""
    a = ctx.args
    if not a.sumstats:
        raise core_cli.CommandError("summit fit binary --step cross needs --sumstats: the pair's moments made by "
                                    "summit ldscore binary --config, or their prefix")
    s, l = _one(ctx, "sumstats"), a.ldscores
    prefix_s, prefix_l = s + ".cross.sumstats.npz", s + ".cross.ldscores.npz"
    if not os.path.exists(s) and os.path.exists(prefix_s):
        s, l = prefix_s, l or prefix_l
    if not l:
        raise core_cli.CommandError("summit fit binary --step cross needs --ldscores with the pair's moments, or "
                                    "--sumstats PREFIX alone for PREFIX.cross.sumstats.npz and "
                                    "PREFIX.cross.ldscores.npz")
    tokens = list(ctx.step.engine) + ["--sumstats", s, "--ldscores", l]
    tokens += _tokens_for(ctx, ["njack", "threads", "memory_gib", "out"], dict(FLAG, njack="--njack"))
    return [Call(tokens + ctx.extra)]


def _ldscore_gxe(ctx: Context) -> list[Call]:
    """summit ldscore gxe: one reference for one context column, or one per column when the table has several (all
    of them unless --context names some)."""
    a = ctx.args
    columns = _context_columns(a.contexts) if a.contexts and os.path.exists(a.contexts) else []
    chosen = core_cli.split_list(a.context) if a.context else []
    unknown = [c for c in chosen if columns and c not in columns]
    if unknown:
        raise core_cli.CommandError(f"--context {', '.join(unknown)} is not a column of {a.contexts} "
                                    f"(its columns are {', '.join(columns)})")
    if not chosen and len(columns) > 1:
        chosen = columns
    names = ["geno", "contexts", "covar", "annot", "threads", "memory_gib", "seed", "block_size", "out", "quiet",
             "overwrite"]
    tokens = _tokens_for(ctx, sorted(names, key=_order), dict(FLAG, geno="--geno", contexts="--env", covar="--covar",
                                                               annot="--annot", overwrite="--gxe-overwrite"))
    if chosen and not (len(chosen) == 1 and columns == chosen):
        tokens += ["--gxe-env-cols", ",".join(chosen)]
    return [Call(tokens + ctx.extra)]


def _report_gxe(ctx: Context) -> list[Call]:
    files = [t for t in ctx.extra if not t.startswith("-")]
    if len(files) != 1 or not files[0].endswith("generalized-gxe-variant-ldscore-v1.npz"):
        raise core_cli.CommandError("summit report gxe reads one multi-context variant reference "
                                    "(NAME.generalized-gxe-variant-ldscore-v1.npz); for run records, summit sumstats "
                                    "outputs and polygenic-score weights use summit report FILE. A fit's "
                                    ".gxe.results.tsv is a plain table to open directly")
    return [Call(list(ctx.step.engine) + ctx.extra)]


def _cross_m12(ctx: Context) -> list[Call]:
    traits = core_cli.split_list(ctx.args.trait) or []
    if len(traits) != 2:
        raise core_cli.CommandError("summit sumstats relatives --step cross-m12 needs --trait A,B (two traits)")
    tokens = ["relatives", "cross-m12", "--pheno1", traits[0], "--pheno2", traits[1]]
    tokens += _tokens_for(ctx, ["annot", "out"], dict(annot="--annot", out="--out"))
    return [Call(tokens + ctx.extra)]


_NO_REPLACE = ("{command} never replaces existing files, so that a run that stops part way cannot leave old and new "
               "files mixed; choose a new --out or remove the old files")


def _sumstats_gxe(ctx: Context) -> list[Call]:
    a = ctx.args
    if not a.ldscores:
        raise core_cli.CommandError("summit sumstats gxe needs --ldscores (the reference made by summit ldscore gxe)")
    contexts = core_cli.split_list(a.context) if a.context else [None]
    if contexts == [None] and _gxe_multi_references(a.ldscores) and not os.path.exists(a.ldscores + ".gxe.ref.json"):
        contexts = list(_gxe_multi_references(a.ldscores))
    traits = core_cli.split_list(a.trait) if a.trait else []
    population = "--gxe-population-reference" in ctx.extra
    if population and len(traits) > 1:
        raise core_cli.CommandError("--gxe-population-reference scores one trait per run; give one --trait")
    names = ["geno", "contexts", "covar", "pheno", "trait", "threads", "memory_gib", "quiet"]
    mapping = dict(FLAG, geno="--geno", contexts="--env", covar="--covar", pheno="--gxe-pheno",
                   trait="--gxe-pheno-col" if population else "--gxe-pheno-cols")
    calls = []
    for context in contexts:
        out = a.out if context is None or len(contexts) == 1 else f"{a.out}.{context}"
        tokens = ["--gxe-score-reference", _gxe_reference(a.ldscores, context)]
        tokens += _tokens_for(ctx, names, mapping) + ["--out", out]
        calls.append(Call(tokens + ctx.extra, label="" if context is None else f"context {context}"))
    return calls


def _sumstats_quantile(ctx: Context) -> list[Call]:
    """summit sumstats quantile: the 11 rank functions of a trait, then their summary statistics in one pass."""
    a = ctx.args
    missing = [n for n, v in (("--geno", a.geno), ("--pheno", a.pheno), ("--trait", a.trait), ("--out", a.out))
               if not v]
    if missing:
        raise core_cli.CommandError(f"summit sumstats quantile needs {', '.join(missing)}")
    if a.keep:
        raise core_cli.CommandError("summit sumstats quantile ranks every person in --pheno, so --keep would restrict "
                                    "the GWAS but not the ranks; give a --pheno that holds only the people to analyze")
    trait = _one(ctx, "trait")
    phen = ["quantile", "phenotypes", "--pheno", a.pheno, "--trait", trait, "--out", a.out + ".phenotypes"]
    phen += _tokens_for(ctx, ["covar", "seed"], dict(covar="--covar", seed="--seed")) + ctx.extra
    gw = ["sumstats", "--geno", a.geno, "--pheno", a.out + ".phenotypes.pheno.tsv", "--out", a.out]
    gw += _tokens_for(ctx, ["covar", "keep", "threads", "memory_gib", "quiet", "overwrite"],
                      dict(covar="--covar", keep="--keep", threads="--threads", memory_gib="--memory-gib",
                           quiet="--quiet", overwrite="--overwrite"))

    def gwas() -> int:
        from .sumstats import main as sumstats_main
        return sumstats_main(gw[1:], record_keywords=("quantile",))

    return [Call(phen, label="rank functions (participant-level files, kept with the data)"),
            Call(gw, function=gwas, label="summary statistics of the 11 rank functions")]


def _fit_quantile_plan(ctx: Context) -> list[Call]:
    a = ctx.args
    tokens = ["quantile", "plan"]
    s = _one(ctx, "sumstats") if a.sumstats else None
    trait = _one(ctx, "trait") if a.trait else None
    from ..gwas.bundle import Bundle, parse_trait_spec
    parsed = parse_trait_spec(s) if s else None
    if parsed is not None:
        path, _ = parsed
        if trait is None:
            names = Bundle(path).traits
            stems = {n.rsplit("_", 1)[0] for n in names if n.endswith("_z")}
            if len(stems) != 1:
                raise core_cli.CommandError(f"{path}: give --trait (the trait whose rank functions it holds)")
            trait = stems.pop()
        s = f"{path}:{{phenotype}}"
    pheno = a.pheno
    if pheno and "{phenotype}" not in pheno:
        pheno = pheno + ".{phenotype}.pheno.tsv"     # the --out of summit sumstats quantile, plus .phenotypes
    for name, value in (("--sumstats", s), ("--trait", trait), ("--pheno", pheno), ("--covar", a.covar),
                        ("--ldscores", a.ldscores and _ldscore_file(a.ldscores)), ("--annot", a.annot),
                        ("--njack", a.njack), ("--pairs", a.pairs), ("--out", a.out)):
        if value is not None:
            tokens += [name, str(value)]
    return [Call(tokens + ctx.extra)]


def _pgs(ctx: Context) -> list[Call]:
    step = "score" if ctx.args.weights else "fit"
    inner = Context(ctx.command, ctx.keywords, step, ROUTES[("pgs", ())][step], ctx.args, ctx.extra)
    _check_options(inner)
    return _generic(inner)


def _epistasis_options(step: str) -> dict:
    """The shared options each epistasis step takes (its own --num-threads and --memory-gib where it has them)."""
    options = dict(out="--out")
    if step not in ("fit", "combine", "followup"):
        options["threads"] = "--num-threads"
    if step not in ("fit", "combine", "followup", "make-inputs"):
        options["memory_gib"] = "--memory-gib"
    if step == "prepare":
        options["seed"] = "--seed"
    return options


# --------------------------------------------------------------------------------------------------- the table
def _rel(*names, **extra):
    m = dict(out="--out", geno="--geno", covar="--covar", annot="--annot", keep="--keep", pairs="--pairs",
             seed="--seed", pheno="--pheno", trait="--pheno-cols", sumstats="--sumstats")
    m.update(extra)
    return {n: m[n] for n in names}


_FIT_PLAIN = Step((), "heritability (one input) or genetic correlation (two inputs, or an rg manifest); with --geno "
                      "and --pheno, the LD scores and summary statistics first (kept as OUT.ld.* and OUT.gwas.sumstats)",
                  {n: None for n in ("sumstats", "ldscores", "annot", "njack", "seed", "geno", "pheno", "trait",
                                     "covar", "keep", "matrix", "threads", "memory_gib", "quiet", "overwrite")},
                  build=_fit_sumstats, older="--h2, --rg")

# Epistasis steps whose outputs have a row per person: the ID lists and covariates of make-inputs, the cohort reference
# of prepare (features, fixed effects and targets of each person) and the per-person solver of train-direction.
_EPISTASIS_PARTICIPANT = frozenset({"make-inputs", "prepare", "train-direction"})

ROUTES: dict[tuple[str, tuple[str, ...]], dict[str, Step]] = {
    ("ldscore", ()): {
        "": Step((), "LD scores of every SNP (OUT.gw.ldscore.gz), one column per SNP class of --annot",
                 dict(FLAG, geno="--geno", annot="--annot", covar="--covar"), ("geno", "out"), older="--geno")},
    ("ldscore", ("relatives",)): {
        "": Step((), "LD scores that also carry the related pairs' share of each score (columns LD_REL_*)",
                 dict(FLAG, geno="--geno", annot="--annot", covar="--covar", pairs="--relative-pairs"),
                 ("geno", "pairs", "out"), older="--geno --relative-pairs"),
        "longrange": Step(("relatives", "longrange"), "long-range LD terms of the related pairs, for standard errors",
                          _rel("out", "geno", "covar", "annot", "keep", "pairs", "seed"), ("geno", "out")),
        "traces": Step(("relatives", "traces"), "trace terms of the kinship matrix for the jackknife (with --pairs, "
                                                "the related pairs left out)",
                       _rel("out", "geno", "covar", "annot", "keep", "pairs", "seed"), ("geno", "out"))},
    ("ldscore", ("gxe",)): {
        "": Step((), "LD scores of the genotype-by-context features, one model per context column "
                     "(OUT.gxe.ref.json lists the files)",
                 {n: None for n in ("geno", "contexts", "context", "covar", "annot", "threads", "memory_gib", "seed",
                                    "block_size", "quiet", "overwrite")},
                 ("geno", "contexts", "out"), build=_ldscore_gxe, older="--geno --env")},
    ("ldscore", ("binary",)): {
        "": Step(("pcgc-cross", "prepare"), "reference moments of a pair of binary traits, from the files listed in "
                                            "--config", dict(config=POSITIONAL, out="--out", threads="--num-threads",
                                                             memory_gib="--memory-gib", seed="--seed",
                                                             block_size="--block-size"), ("config", "out"),
                 replaces=False)},
    ("ldscore", ("ancestry",)): {
        "markers": Step(("local-ancestry", "markers"), "genotype-like files of local-ancestry markers (each "
                                                       "person's ancestry dosages and global ancestry)",
                        dict(out="--out"), ("out",), content="participant-level"),
        "merge": Step(("local-ancestry", "merge"), "genotypes and local-ancestry markers in one file set",
                      dict(out="--out", geno="--geno", annot="--annot"), ("geno", "out"), content="participant-level")},
    ("ldscore", ("admixed",)): {
        "panel": Step(("admixed-ld", "reference"), "LD of each source population from its panel", ADMIXED, ("out",)),
        "clean": Step(("admixed-ld", "clean-panels"), "source-population LD with the panels' own admixture removed",
                      dict(out="--out", threads="--threads"), ("out",)),
        "derive": Step(("admixed-ld", "derive"), "LD of a source population without a panel, from anchor members",
                       dict(ADMIXED, geno="--geno", covar="--covar", keep="--keep"), ("geno", "out")),
        "sample-factors": Step(("admixed-ld", "sample-factors"), "the cohort's sample factors (run at the data holder)",
                               dict(out="--out", threads="--threads", geno="--geno", covar="--covar", keep="--keep",
                                    seed="--seed"), ("geno", "out")),
        "curve": Step(("admixed-ld", "curve"), "the cohort's LD decay curve (run at the data holder)",
                      dict(ADMIXED, geno="--geno", covar="--covar", keep="--keep", pairs="--relative-pairs"),
                      ("geno", "out")),
        "release": Step(("admixed-ld", "release"), "the cohort's shareable LD summaries (run at the data holder)",
                        dict(out="--out", threads="--threads", geno="--geno", covar="--covar", keep="--keep",
                             pairs="--relative-pairs"), ("geno", "out")),
        "bins": Step(("admixed-ld", "bins"), "SNP classes by frequency and LD for the composed scores",
                     dict(out="--out", threads="--threads", geno="--geno", keep="--keep", sumstats="--sumstats"),
                     ("out",)),
        "compose": Step(("admixed-ld", "compose"), "LD scores of the admixed sample, from the panels and the cohort's "
                                                   "summaries (no genotypes)", dict(out="--out", annot="--annot"),
                        ("out",))},
    ("ldmatrix", ("admixed",)): {
        "": Step(("admixed-ld", "matrix"), "regional LD matrix of the admixed sample, with its predicted error",
                 dict(out="--out", sumstats="--sumstats"), ("out",)),
        "variance": Step(("admixed-ld", "finemap-variance"), "residual variance for a second fine-mapping fit",
                         dict(out="--out"), ("out",))},
    ("sumstats", ("gxe",)): {
        "": Step((), "additive and interaction statistics of each trait and context, and the moments the fit needs "
                     "(OUT.TRAIT.gxe.gwas.tsv.gz, .gxe.gwis.tsv.gz, .gxe.moments.json)",
                 {n: None for n in ("ldscores", "geno", "contexts", "context", "covar", "pheno", "trait", "threads",
                                    "memory_gib", "quiet")},
                 ("ldscores", "geno", "contexts", "pheno", "out"), build=_sumstats_gxe, older="--gxe-score-reference",
                 replaces=False)},
    ("sumstats", ("quantile",)): {
        "": Step(("quantile", "phenotypes"), "the 11 rank functions of the trait (OUT.phenotypes.*, participant-level) "
                                             "and their summary statistics (OUT.sumstats)",
                 {n: None for n in ("geno", "pheno", "trait", "covar", "keep", "seed", "threads", "memory_gib",
                                    "quiet", "overwrite")},
                 ("geno", "pheno", "trait", "out"), content="participant-level", build=_sumstats_quantile)},
    ("sumstats", ("relatives",)): {
        "": Step(("relatives", "moments"), "the related pairs' part of each trait's statistics (OUT.rel_m.tsv)",
                 _rel("out", "geno", "pheno", "trait", "covar", "annot", "pairs"), ("geno", "pheno", "pairs", "out")),
        "append": Step(("relatives", "append"), "summary statistics with the related pairs' column added",
                       _rel("out", "sumstats", "trait", "annot", trait="--pheno"), ("sumstats", "trait", "out")),
        "cross-m12": Step(("relatives", "cross-m12"), "the related pairs' term for a pair of traits",
                          _rel("out", "trait", "annot"), ("trait", "out"), build=_cross_m12)},
    ("sumstats", ("ancestry",)): {
        "": Step(("admixed-ld", "tractor-gwas"), "per-ancestry-track statistics from genotypes and local ancestry",
                 dict(ADMIXED, geno="--pgen", pheno="--pheno", covar="--covar", keep="--keep"), ("geno", "pheno", "out")),
        "import": Step(("admixed-ld", "tractor-sumstats"), "per-track statistics from Tractor output",
                       dict(out="--out"), ("out",))},
    ("fit", ()): {"": _FIT_PLAIN},
    ("fit", ("relatives",)): {"": _FIT_PLAIN},
    ("fit", ("gxe",)): {
        "": Step((), "the variance of genetic effects across contexts and of the context-dependent noise "
                     "(OUT.gxe.results.tsv, OUT.gxe.fit.json)",
                 {n: None for n in ("ldscores", "context", "sumstats", "njack", "quiet", "overwrite")}, ("out",),
                 build=_fit_gxe, older="--gxe-fit")},
    ("fit", ("binary",)): {
        "": Step((), "liability-scale heritability by PCGC, from saved moments, or from genotypes (both steps)",
                 {n: None for n in ("sumstats", "ldscores", "geno", "pheno", "annot", "method", "njack", "seed",
                                    "block_size", "threads", "memory_gib", "quiet")}, ("out",), build=_fit_binary, older="--binary-method pcgc",
                 replaces=False),
        "cross": Step(("pcgc-cross", "fit"), "liability-scale genetic covariance of two binary traits",
                      dict(out="--out", ldscores="--ldscores", sumstats="--sumstats", njack="--njack",
                           threads="--num-threads", memory_gib="--memory-gib"), ("out",),
                      build=_fit_binary_cross, replaces=False)},
    ("fit", ("binary", "gxe")): {
        "": Step((), "liability-scale G×E by PCGC, from saved moments, or from genotypes (both steps)",
                 {n: None for n in ("sumstats", "ldscores", "geno", "pheno", "annot", "method", "njack", "seed",
                                    "block_size", "threads", "memory_gib", "quiet")}, ("out",), build=_fit_binary, older="--binary-method pcgc",
                 replaces=False)},
    ("fit", ("quantile",)): {
        "": Step(("quantile", "plan"), "the common SNP set and one genetic-correlation command per pair of rank "
                                       "functions (OUT/commands.sh)",
                 {n: None for n in ("sumstats", "trait", "pheno", "covar", "ldscores", "annot", "njack", "pairs")},
                 ("sumstats", "pheno", "covar", "ldscores", "out"), build=_fit_quantile_plan),
        "collect": Step(("quantile", "collect"), "the cross-quantile genetic matrix from the finished pair fits",
                        dict(out="--out", trait="--trait", njack="--njack", pairs="--pairs"), ("trait", "out"))},
    ("fit", ("direct",)): {
        "": Step(("relatives", "direct"), "heritability of direct genetic effects, from sibships",
                 _rel("out", "geno", "pheno", "trait", "covar", "annot"), ("geno", "pheno", "out"))},
    ("fit", ("ancestry",)): {
        "": Step(("admixed-ld", "track-rg"), "genetic correlation between local-ancestry tracks",
                 dict(out="--out", annot="--annot", sumstats="--sumstats", njack="--njack"), ("out",)),
        "test": Step(("local-ancestry", "test"), "test of the local-ancestry heritability component, with its "
                                                 "interval",
                     _rel("out", "geno", "pheno", "trait", "covar", "annot", "pairs"), ("geno", "pheno", "out"))},
    ("propagate", ()): {
        "loadings": Step(("propagate", "loadings"), "loadings of the derived phenotypes on the source trait's features "
                                                    "(reads the target sample's phenotypes, no genotypes)",
                         dict(out="--out", pheno="--pheno", trait="--trait", covar="--covar", seed="--seed",
                              threads="--threads"),
                         ("pheno", "out")),
        "predict": Step(("propagate", "predict"), "the genetic covariance the source model implies for the derived "
                                                  "phenotypes, and its comparison with a fitted one",
                        dict(out="--out", threads="--threads"), ("out",))},
    ("report", ("quantile",)): {
        "": Step(("quantile", "report"), "tests and the liability-scale profile from a cross-quantile matrix",
                 dict(out="--out", seed="--seed"), ("out",))},
    ("report", ("gxe",)): {
        "": Step(("reference", "inspect"), "a description and check of a G×E reference with several contexts", {},
                 build=_report_gxe)},
    ("pgs", ()): {
        "fit": Step(("pgs", "fit"), "polygenic-score weights", dict(config="--spec", out="--out",
                                                                    threads="--num-threads", memory_gib="--memory-gib",
                                                                    block_size="--block-size"), ("config", "out")),
        "score": Step(("pgs", "score"), "scores of the target people (participant-level)",
                      dict(config="--spec", weights="--models", out="--out", threads="--num-threads",
                           memory_gib="--memory-gib", block_size="--block-size"), ("config", "weights", "out"),
                      content="participant-level"),
        "scale": Step(("pgs", "scale"), "the genotype scale of the people the weights are fitted on",
                      dict(geno="--geno", keep="--samples", out="--out", threads="--num-threads",
                           memory_gib="--memory-gib", block_size="--block-size"), ("geno", "keep", "out")),
        "plan": Step(("pgs", "plan"), "the memory and time a fit would need", dict(config="--spec",
                                                                                   threads="--num-threads",
                                                                                   memory_gib="--memory-gib",
                                                                                   block_size="--block-size"),
                     ("config",))},
    ("epistasis", ()): {name: Step(("epistasis", name), text, _epistasis_options(name),
                                   content="participant-level" if name in _EPISTASIS_PARTICIPANT else "aggregate")
                        for name, text in (
        ("make-inputs", "manifests of supplied targets"),
        ("prepare", "reference and trait moments"),
        ("scale-free", "statistics of focal context by background in one genotype pass"),
        ("train-direction", "a target direction trained on independent samples"),
        ("fit", "a fit of saved moments, without participant data"),
        ("prepare-traits", "moments of new phenotypes on a prepared reference"),
        ("combine", "pair-effect summaries harmonized across cohorts"),
        ("followup", "conditional follow-up of given pairs"),
        ("scale-test", "test of the trait's scale on fixed features"),
        ("scale-test-honest", "scale test with an independent pilot sample"))},
}

LEGACY_FIRST_WORDS = {
    "propagate": {"loadings", "predict"},
    "pgs": {"plan", "fit", "score", "scale", "inspect"},
    "epistasis": {name for name in ROUTES[("epistasis", ())]},
}


def is_legacy(command: str, tokens: Sequence[str]) -> bool:
    """True for an older command line (summit propagate loadings ..., summit pgs fit ..., summit epistasis fit ...)."""
    return bool(tokens) and tokens[0] in LEGACY_FIRST_WORDS.get(command, ())


# ------------------------------------------------------------------------------------------------- the parser
def _routes(command: str, keywords: Sequence[str]) -> dict[str, Step]:
    return ROUTES.get((command, tuple(sorted(keywords))), {})


def build_parser(command: str, keywords: Sequence[str], show_all: bool = False) -> argparse.ArgumentParser:
    steps = _routes(command, keywords)
    words = " ".join(keywords)
    lines = []
    for name, step in steps.items():
        label = name or "(default)"
        engine = "summit " + (" ".join(step.engine) if step.engine else step.older)
        lines.append(f"  {label:<16} {step.makes}\n  {'':<16} same as: {engine}")
    state, note = core_cli.status(command, keywords)
    description = f"summit {command} {words}".rstrip() + f": {state} ({note})\n\nsteps:\n" + "\n".join(lines)
    parser = argparse.ArgumentParser(
        prog=f"summit {command} {words}".rstrip(), description=description, allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Options not listed here go unchanged to the program that runs the step; --help-all lists them.")
    named = [n for n in steps if n]
    if named:
        if "" in steps:
            note = " (default: the first one listed)"
        elif command == "pgs":
            note = " (default: fit, or score when --weights is given)"
        else:
            note = " (required)"
        parser.add_argument("--step", choices=named, default=None, help=f"which step to run{note}")
    used = []
    for step in steps.values():
        for name in step.options:
            if name in OPTION_HELP and name not in used:
                used.append(name)
    group = parser.add_argument_group("data")
    for name in OPTION_HELP:
        if name in used:
            kwargs = dict(OPTION_HELP[name])
            group.add_argument("--" + name.replace("_", "-"), dest=name, **kwargs)
    assembled = any(step.build is not None for step in steps.values())
    for name in OPTION_HELP:     # steps SUMMIT assembles itself accept every shared option, to name a misplaced one
        if name not in used and assembled:
            kwargs = {k: v for k, v in OPTION_HELP[name].items() if k != "help"}
            parser.add_argument("--" + name.replace("_", "-"), dest=name, help=argparse.SUPPRESS, **kwargs)
    core_cli.add_run_options(parser)
    parser.add_argument("--help-all", action="store_true", help=argparse.SUPPRESS)
    return parser


def _select_step(command: str, keywords, args) -> tuple[str, Step]:
    steps = _routes(command, keywords)
    name = getattr(args, "step", None)
    if name is None:
        if "" in steps:
            return "", steps[""]
        if command == "pgs":
            return "", Step((), "", ROUTES[("pgs", ())]["fit"].options | {"weights": "--models"},
                            build=_pgs)
        raise core_cli.CommandError(f"summit {command} {' '.join(keywords)}".rstrip()
                                    + f" needs --step ({', '.join(steps)})")
    return name, steps[name]


def _check_options(ctx: Context) -> None:
    """Shared options the step does not map: an error for the steps SUMMIT assembles itself, passed to the engine
    under their own names otherwise. Then the required options."""
    given = [name for name in OPTION_HELP if getattr(ctx.args, name, None) not in (None, False, [])]
    stray = [name for name in given if name not in ctx.step.options]
    if stray and ctx.step.build is None:
        for name in stray:
            value = getattr(ctx.args, name)
            flag = "--" + name.replace("_", "-")
            if isinstance(value, list):
                ctx.extra[:0] = [flag, *value] if name == "sumstats" else [flag, ",".join(core_cli.split_list(value))]
            else:
                ctx.extra[:0] = [flag, str(value)]
    elif stray:
        label = f" --step {ctx.step_name}" if ctx.step_name else ""
        raise core_cli.CommandError(
            f"summit {ctx.command} {' '.join(ctx.keywords)}{label}: "
            f"{', '.join('--' + s.replace('_', '-') for s in stray)} not used by this step")
    if getattr(ctx.args, "overwrite", False) and not ctx.step.replaces:
        label = f" --step {ctx.step_name}" if ctx.step_name else ""
        raise core_cli.CommandError(_NO_REPLACE.format(
            command=f"summit {ctx.command} {' '.join(ctx.keywords)}".rstrip() + label))
    if ctx.args.memory_gib and ctx.step.build is None and "memory_gib" not in ctx.step.options:
        label = f" --step {ctx.step_name}" if ctx.step_name else ""
        raise core_cli.CommandError(f"summit {ctx.command} {' '.join(ctx.keywords)}".rstrip()
                                    + f"{label}: --memory-gib not used by this step")
    absent = [name for name in ctx.step.required if getattr(ctx.args, name, None) in (None, False, [])]
    if absent and ctx.step.build is None:
        raise core_cli.CommandError(f"summit {ctx.command} {' '.join(ctx.keywords)}".rstrip()
                                    + f" needs {', '.join('--' + a.replace('_', '-') for a in absent)}")


def _existing_outputs(out: str | None) -> list[str]:
    if not out:
        return []
    found = glob.glob(glob.escape(out) + ".*")
    if os.path.exists(out):
        found.append(out)
    return sorted(found)


def _data_lines(path: str) -> int:
    """Lines of a .fam/.bim/.psam/.pvar file less its header lines (those starting with #)."""
    header = 0
    with open(path, "rb") as handle:
        for line in handle:
            if not line.startswith(b"#"):
                break
            header += 1
    return core_cli.count_lines(path) - header


def _describe_genotypes(value: str) -> str:
    """Samples and variants of a PLINK 1 or PLINK 2 genotype input, for --dry-run."""
    trios = {"PLINK 1": (".bed", ".fam", ".bim"), "PLINK 2": (".pgen", ".psam", ".pvar")}
    base = value
    for suffixes in trios.values():
        for suffix in suffixes:
            if value.endswith(suffix):
                base = value[: -len(suffix)]
    found = []
    for label, (data, samples, variants) in trios.items():
        if all(os.path.exists(base + s) for s in (data, samples, variants)):
            found.append(f"{label}, {_data_lines(base + samples)} samples, {_data_lines(base + variants)} variants")
    return "; ".join(found) if found else "no PLINK 1 (.bed, .bim, .fam) or PLINK 2 (.pgen, .pvar, .psam) files"


def plan(ctx: Context, calls: list[Call], state: str, note: str) -> list[str]:
    words = " ".join(ctx.keywords) if ctx.keywords else "(no keyword)"
    lines = [f"summit {ctx.command} {words}{' --step ' + ctx.step_name if ctx.step_name else ''}: {state} ({note})",
             f"makes: {ctx.step.makes}",
             f"output: {ctx.step.content}" + (" (keep it with the data)" if ctx.step.content != "aggregate" else ""),
             "inputs"]
    a = ctx.args
    for name in ("geno", "pheno", "covar", "contexts", "keep", "pairs"):
        value = getattr(a, name, None)
        if not value:
            continue
        if name == "geno":
            lines.append(f"  {name:<10} {value}: {_describe_genotypes(value)}")
        elif os.path.isfile(value):
            lines.append(f"  {name:<10} {value}: {core_cli.count_lines(value)} line(s), "
                         f"{len(core_cli.table_columns(value))} column(s)")
        else:
            lines.append(f"  {name:<10} {value}: not found")
    for name in ("ldscores", "annot", "sumstats", "config", "weights"):
        value = getattr(a, name, None)
        if value:
            for item in (value if isinstance(value, list) else [value]):
                lines.append(f"  {name:<10} {item}")
    lines.append("steps")
    for i, call in enumerate(calls, 1):
        label = f" ({call.label})" if call.label else ""
        lines.append(f"  {i}. {call.show()}{label}")
    existing = _existing_outputs(a.out)
    if existing and not a.overwrite:
        lines.append(f"note: {len(existing)} file(s) already start with {a.out}; the run stops unless --overwrite")
    return lines


# Sections of the flag-form help (summit --help-flags) that hold the further options of the steps run through it
_FLAG_SECTIONS = {
    "--h2, --rg": ("Inputs", "Output", "HE/LDSC regression", "Standard errors", "Genetic correlation and overlap",
                   "Batched heritability", "Randomization and computation", "Memory budgets"),
    "--geno": ("Inputs", "Output", "LD reference estimation", "Randomization and computation", "Memory budgets",
               "Advanced runtime controls"),
    "--geno --env": ("Inputs", "Output", "GxE preparation and fitting", "Randomization and computation",
                     "Memory budgets", "Advanced runtime controls"),
    "--gxe-fit": ("Inputs", "Output", "GxE preparation and fitting", "Standard errors"),
    "--binary-method pcgc": ("Inputs", "Output", "Binary liability regression", "Standard errors",
                             "Randomization and computation", "Memory budgets"),
}
_FLAG_SECTIONS["--geno --relative-pairs"] = _FLAG_SECTIONS["--geno"]
_FLAG_SECTIONS["--gxe-score-reference"] = _FLAG_SECTIONS["--geno --env"]


def _flag_help_sections() -> dict[str, str]:
    """The flag-form help split into its titled sections (title -> text)."""
    import contextlib
    import io
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        run_engine(["--help-flags"])
    sections: dict[str, list[str]] = {}
    title = None
    for line in buffer.getvalue().splitlines():
        if line and not line[0].isspace():     # a section title, or the text before the first and after the last
            title = line[:-1] if line.endswith(":") and not line.startswith("usage") else None
            if title is not None:
                sections[title] = []
        elif title is not None:
            sections[title].append(line)
    return {t: "\n".join(lines).rstrip() for t, lines in sections.items()}


def _print_further_options(steps: dict[str, Step]) -> None:
    """For --help-all: the options each step passes unchanged to the program that runs it."""
    shown = set()
    flag_help = None
    for name, step in steps.items():
        key = step.engine or step.older
        if key in shown:
            continue
        shown.add(key)
        label = "--step " + name if name else "the default step"
        engine = " ".join(step.engine) if step.engine else step.older
        print(f"\n--- further options of {label} (those of summit {engine}, the previous form):", flush=True)
        if step.engine:
            run_engine([*step.engine, "--help"])
            continue
        if flag_help is None:
            flag_help = _flag_help_sections()
        titles = _FLAG_SECTIONS.get(step.older)
        if titles is None:
            print("summit --help-flags lists them.")
            continue
        for title in titles:
            if title in flag_help:
                print(f"\n{title}:\n{flag_help[title]}")
        print("\nsummit --help-flags lists every option of the previous form.", flush=True)


def run_engine(tokens: Sequence[str]) -> int:
    """Run an engine command line in this process; returns its exit status."""
    from ..entrypoint import main as entry
    try:
        status = entry(list(tokens))
    except SystemExit as stop:
        status = stop.code if isinstance(stop.code, int) else (0 if stop.code is None else 1)
    return int(status or 0)


def _record(ctx: Context, calls: list[Call], argv: Sequence[str], state: str, note: str, seconds: float) -> None:
    if not ctx.args.out:
        return
    from ..core import io as core_io
    header = core_io.make_header("run", 1, command=ctx.command, content="aggregate", keywords=list(ctx.keywords),
                                 step=ctx.step_name or None, status=state, status_note=note,
                                 argv=[ctx.command, *argv], engine=[c.show() for c in calls],
                                 output_content=ctx.step.content, seconds=round(seconds, 3))
    target = ctx.args.out.rstrip("/") + ".run.json"   # beside an output folder, never inside one that is shared
    if os.path.exists(target):          # the record of an inner summit sumstats step: keep it under "engine_record"
        header["engine_record"] = core_io.read_json(target)
    core_io.write_json(target, header)


def main(command: str, argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        keywords, rest = core_cli.split_keywords(argv)
        if "nxe" in keywords:
            if "gxe" not in keywords:
                raise core_cli.CommandError(f"summit {command} nxe: the context-dependent noise (nxe) is estimated "
                                            f"together with genotype-by-context effects; use summit {command} gxe")
            keywords.remove("nxe")  # gxe always includes nxe
        keywords = tuple(sorted(keywords))
        state, note = core_cli.status(command, keywords)
        if not _routes(command, keywords):
            if state == core_cli.REFUSED and note != "not available":
                raise core_cli.CommandError(f"summit {command} {' '.join(keywords)}".rstrip() + f": {note}")
            offered = [" ".join(k) or "(no keyword)" for (c, k), (st, _) in core_cli.STATUS.items()
                       if c == command and st != core_cli.REFUSED]
            if not keywords and any(t in ("-h", "--help", "--help-all") for t in rest):
                print(f"usage: summit {command} KEYWORD [options]\n\nkeywords of summit {command}:")
                for (c, k), (st, text) in core_cli.STATUS.items():
                    if c == command and st != core_cli.REFUSED:
                        print(f"  {' '.join(k) or '(no keyword)':<18} {st}: {text}")
                print(f"\nsummit {command} KEYWORD --help lists the steps and options of one of them.")
                return 0
            raise core_cli.CommandError(f"summit {command} {' '.join(keywords)}".rstrip()
                                        + f" is not available; keywords of summit {command}: {'; '.join(offered)}")
        parser = build_parser(command, keywords, show_all="--help-all" in rest)
        if "--help-all" in rest:
            parser.print_help()
            _print_further_options(_routes(command, keywords))
            return 0
        args, extra = _parse(parser, command, keywords, rest)
        step_name, step = _select_step(command, keywords, args)
        ctx = Context(command, keywords, step_name, step, args, extra)
        _check_options(ctx)
        calls = (step.build or _generic)(ctx)
        if args.dump_spec:
            options = core_cli.spec_options(args)
            if extra:
                options["engine_options"] = list(extra)
            core_cli.write_spec(args.dump_spec, command, keywords, options)
        if args.dry_run:
            core_cli.print_plan(plan(ctx, calls, state, note))
            return 0
        if state == core_cli.REFUSED:
            raise core_cli.CommandError(f"summit {command} {' '.join(keywords)}: {note}")
        existing = _existing_outputs(args.out)
        if existing and not args.overwrite:
            replaces = ctx.step.replaces
            raise FileExistsError(f"{len(existing)} file(s) already start with {args.out} (such as {existing[0]}); "
                                  + ("choose another --out or add --overwrite" if replaces else
                                     "this step never replaces existing files, so choose another --out or remove "
                                     "the old files"))
        if args.threads:
            from ..core.runtime import configure_threads
            configure_threads(args.threads)
        if args.out:
            core_cli.output_parent_ok(args.out)
        if state == core_cli.EXPERIMENTAL:
            print(" ".join(["summit", command, *keywords]) + f" is experimental: {note}", file=sys.stderr)
        start = time.time()
        for i, call in enumerate(calls, 1):
            if len(calls) > 1 and not args.quiet:
                print(f"[summit {command}] step {i} of {len(calls)}: {call.label or call.show()}", file=sys.stderr)
            try:
                status = call.function() if call.function else run_engine(call.tokens)
            except (ValueError, MemoryError, RuntimeError, KeyError, FileNotFoundError, IsADirectoryError,
                    NotADirectoryError, FileExistsError, PermissionError) as error:
                if os.environ.get("SUMMIT_TRACEBACK"):
                    raise
                where = f" (step {i} of {len(calls)})" if len(calls) > 1 else ""
                print(f"summit {command}: error{where}: {error}\n(set SUMMIT_TRACEBACK=1 to see where it arose)",
                      file=sys.stderr)
                return 2
            if status != 0:
                print(f"summit {command}: step {i} stopped with status {status}: {call.show()}", file=sys.stderr)
                return status
        _record(ctx, calls, argv, state, note, time.time() - start)
        return 0
    except (core_cli.CommandError, FileExistsError, FileNotFoundError) as error:
        print(f"summit {command}: error: {error}", file=sys.stderr)
        return 2


def _parse(parser, command, keywords, rest):
    """Options of the command line, with --spec values filling what it leaves out; returns (args, engine options)."""
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--spec")
    known, _ = probe.parse_known_args(rest)
    spec_extra = []
    if known.spec:
        spec_keywords, options = core_cli.read_spec(known.spec, command)
        if tuple(sorted(spec_keywords)) != tuple(keywords):
            raise core_cli.CommandError(f"{known.spec} is for summit {command} {' '.join(spec_keywords)}")
        spec_extra = list(options.pop("engine_options", []))
        dests = {action.dest for action in parser._actions}
        unknown = sorted(set(options) - dests)
        if unknown:
            raise core_cli.CommandError(f"{known.spec}: unknown option(s) {', '.join(unknown)}")
        parser.set_defaults(**options)
    args, extra = parser.parse_known_args(rest)
    return args, (extra or spec_extra)
