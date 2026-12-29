"""The vocabulary of the commands: steps, engine calls, the shared options and the helpers that translate them.

A step of ``summit COMMAND [KEYWORD ...]`` either maps the shared options onto the command line of an existing engine
(the older commands, which keep working), so results are the same whichever form is used, or builds its engine calls
itself. Options a step does not name are passed to the engine unchanged, so every engine option stays reachable.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import shlex
from dataclasses import dataclass, field
from typing import Callable, Sequence

from ..core.devices import DEVICE_HELP, device_name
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
    resumes: bool = False                   # True: the engine goes on with the files of an earlier run and checks that they fit
    results: tuple[str, ...] = ()           # result tables ("{out}.gxe.results.tsv") that --each concatenates
    split: str = ""                         # the axis --part K/N splits without --each ("" when it cannot); the
                                            # builder reads ctx.args.part, and --out is then OUT.part-K-of-N
    merge: Callable | None = None           # for a step with a split: (ctx) -> exit status, merging the parts
    further: str = ""                       # the flag form that further options go to, where it is not the engine of the step
    parser: str = ""                        # "module:step", the parser of the engine (module.build_parser), for --help to list
                                            # its options beside the shared ones; "" leaves them to --help-all
    helps: dict = field(default_factory=dict)      # option (argparse dest) -> its help in this step, where the shared text is too general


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
    "readings": dict(help="table of repeated readings, one row each: FID IID (or IID), the time, and one column per trait"),
    "time": dict(metavar="NAME", help="column of --readings with the time of each reading, such as age"),
    "source": dict(metavar="NAME", help="column of --readings naming where each reading comes from (each source has its own "
                                        "mean and noise)"),
    "trait": dict(action="append", metavar="NAME", help="trait column(s); repeat or separate with commas"),
    "covar": dict(help="covariate table: FID IID (or IID) then one column per covariate"),
    "annotations": dict(help="variant, gene and class of each rare variant, without header (regenie --anno-file)"),
    "masks": dict(help="masks, one per line: NAME CLASS,CLASS (regenie --mask-def; default: each class by itself)"),
    "max_af": dict(action="append", metavar="LIST", help="largest minor-allele frequencies of the sets of rare variants, "
                                                         "comma-separated (default 0.01,0.001; summit fit genes: 0.001)"),
    "mask": dict(action="append", metavar="NAME", help="mask(s) to use; repeat or separate with commas (default: every mask)"),
    "contexts": dict(help="context table: FID IID then one column per context, such as age, sex or a treatment"),
    "context": dict(action="append", metavar="NAME",
                    help="context column(s) of --contexts, each its own model (summit ldscore gxe: default every "
                         "column; later steps: the context whose reference to use)"),
    "keep": dict(help="people to analyze: FID IID per line, or IID"),
    "annot": dict(help="SNP annotation file (one column per SNP class); '@' stands for the chromosome number"),
    "ldscores": dict(help="LD scores made by summit ldscore (a file, or the --out prefix of summit ldscore)"),
    "sumstats": dict(nargs="+", metavar="FILE",
                     help="summary statistics: text tables, or a summit sumstats output as PREFIX.sumstats:TRAIT"),
    "ld": dict(metavar="PREFIX", help="the LD of the regions: the --out of summit ldmatrix local"),
    "regions": dict(metavar="FILE", help="regions with the columns CHR, START and END"),
    "pairs": dict(help="related people: a table with IID1 IID2 [FID1 FID2] and KINSHIP or RELATEDNESS, as KING writes it, or auto to "
                       "find them in the genotypes"),
    "loco": dict(metavar="PREFIX", help="the predictors written by summit pgs loco: also score each trait less what the other chromosomes "
                                        "predict, for smaller standard errors, and write OUT.loco.TRAIT.* for summit fit"),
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
    "device": dict(type=device_name, metavar="DEVICE", help=DEVICE_HELP),
    "nxe_se": dict(choices=("auto", "on", "off"),
                   help="standard errors of N×E, the context-dependent noise (default auto). summit sumstats gxe: "
                        "auto or on scores two weighted copies of each trait in the same genotype pass for them, off "
                        "skips that (the copies cost little for a few traits and up to about half the run time for "
                        "hundreds of traits at biobank scale); summit fit gxe: auto uses them when the statistics carry them, on requires "
                        "them, off leaves them out. Without them the N×E SE and P are left blank, because the SNP-block "
                        "jackknife misses the N×E variance that comes from people"),
    "crossblock_se": dict(choices=("auto", "on", "off"),
                          help="between-block signal term of the G and G×E standard errors of summit fit gxe "
                               "(default auto: added when the reference carries its per-block LD scalars; off keeps "
                               "the SNP-block jackknife alone)"),
    "write_model": dict(action="store_true",
                        help="also write the model file OUT.model.npz (estimates, jackknife replicates and block "
                             "weights), which summit report --function and summit propagate read; with --matrix it "
                             "holds the genetic covariance matrix of the traits, on the SNPs that every trait keeps"),
    "no_overlap": dict(action="store_true",
                       help="for several traits (--matrix, or the keyword factor): the GWAS of different outputs or files have no people in "
                            "common, so that the overlapping covariance of their traits is 0 and is not estimated. Two files made from "
                            "the same people are not such GWAS"),
}

FLAG = dict(out="--out", threads="--num-threads", memory_gib="--memory-gib", seed="--seed", block_size="--block-size",
            quiet="--suppress", device="--device")
ADMIXED = dict(out="--out", threads="--threads", block_size="--step")


# ------------------------------------------------------------------------------------------------ path helpers
def ldscore_file(path: str) -> str:
    """An LD-score file, given as itself or as the --out prefix of summit ldscore."""
    if "@" in path or os.path.exists(path):
        return path
    for suffix in (".gw.ldscore.gz", ".l2.ldscore.gz"):
        if os.path.exists(path + suffix):
            return path + suffix
    raise core_cli.CommandError(f"no LD scores at {path} (looked for {path} and {path}.gw.ldscore.gz); make them with "
                                f"summit ldscore --geno ... --out {path}")


def gxe_reference(path: str, context: str | None = None) -> str:
    """The G×E reference at the --out prefix of summit ldscore gxe (or its .gxe.ref.json). With several contexts in
    one run the prefix holds one reference per context, and --context picks one."""
    if path.endswith(".gxe.ref.json") and context is None:
        return path
    multi = gxe_multi_references(path)
    if context is not None:
        if context in multi:
            return multi[context]
        if not multi and os.path.exists(path + ".gxe.ref.json"):
            env = reference_context(path + ".gxe.ref.json")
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


def gxe_multi_references(path: str) -> dict:
    """Context -> reference file of a summit ldscore gxe run with several contexts (OUT.gxe.multi.json)."""
    manifest = path + ".gxe.multi.json"
    if not os.path.exists(manifest):
        return {}
    with open(manifest) as handle:
        entries = json.load(handle).get("references", [])
    base = os.path.dirname(manifest)
    return {e["environment"]: os.path.join(base, os.path.basename(e["reference"])) for e in entries}


def reference_context(ref: str) -> str | None:
    try:
        with open(ref) as handle:
            return json.load(handle).get("environment")
    except (OSError, ValueError):
        return None


def context_columns(path: str) -> list[str]:
    """Column names of a context table (its header line only)."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as handle:
        header = handle.readline().split()
    return [c for c in header if c.lstrip("#") not in ("FID", "IID")]


def ld_header(path: str) -> list[str]:
    files = sorted(glob.glob(path.replace("@", "*"))) if "@" in path else [path]
    opener = gzip.open if files[0].endswith(".gz") else open
    with opener(files[0], "rt") as handle:
        return handle.readline().split()


def is_rg_manifest(path: str) -> bool:
    if not path.endswith((".tsv", ".txt", ".csv")) or not os.path.isfile(path):
        return False
    with open(path, "rt") as handle:
        cols = set(handle.readline().replace(",", "\t").split())
    return {"phen1", "phen2", "sumstats1", "sumstats2"} <= cols


def one(ctx: Context, name: str) -> str:
    value = getattr(ctx.args, name)
    if isinstance(value, list):
        if len(value) != 1:
            raise core_cli.CommandError(f"--{name.replace('_', '-')} takes one value in this step")
        value = value[0]
    return value


def find_relatives(ctx: Context) -> list[Call]:
    """For --pairs auto in a route of several commands that need the table: the step that makes it, once for them all."""
    a = ctx.args
    if a.pairs != "auto":
        return []
    tokens = ["relatives", "find", "--geno", a.geno, "--out", a.out]
    tokens += tokens_for(ctx, [n for n in ("threads", "quiet", "overwrite") if hasattr(a, n)],
                         dict(threads="--threads", quiet="--quiet", overwrite="--overwrite"))
    a.pairs = f"{a.out}.relatives.tsv"
    return [Call(tokens, label="related people (participant-level)")]


def tokens_for(ctx: Context, names: Sequence[str], mapping: dict) -> list[str]:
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


def order(name: str) -> int:
    """Data options first, in the order of OPTION_HELP, then --out and the running options."""
    names = list(OPTION_HELP)
    return names.index(name) if name in names else len(names) + ("out", "threads", "memory_gib").index(name) \
        if name in ("out", "threads", "memory_gib") else len(names) + 5


def generic(ctx: Context) -> list[Call]:
    step = ctx.step
    used = sorted((name for name in step.options if getattr(ctx.args, name, None) not in (None, False, [])),
                  key=order)
    tokens = list(step.engine)
    positional = [t for n in used if step.options[n] == POSITIONAL for t in tokens_for(ctx, [n], step.options)]
    flags = tokens_for(ctx, [n for n in used if step.options[n] != POSITIONAL], step.options)
    return [Call(tokens + positional + flags + ctx.extra)]



def extra_value(extra: list[str], flag: str) -> str | None:
    """The value of an engine option passed through unchanged (--flag VALUE or --flag=VALUE); the last one wins."""
    value = None
    for i, token in enumerate(extra):
        if token == flag and i + 1 < len(extra):
            value = extra[i + 1]
        elif token.startswith(flag + "="):
            value = token.split("=", 1)[1]
    return value



NO_REPLACE = ("{command} never replaces existing files, so that a run that stops part way cannot leave old and new "
               "files mixed; choose a new --out or remove the old files")



def rel(*names, **extra):
    m = dict(out="--out", geno="--geno", covar="--covar", annot="--annot", keep="--keep", pairs="--pairs",
             seed="--seed", pheno="--pheno", trait="--pheno-cols", sumstats="--sumstats")
    m.update(extra)
    return {n: m[n] for n in names}



def check_options(ctx: Context) -> None:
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
        raise core_cli.CommandError(NO_REPLACE.format(
            command=f"summit {ctx.command} {' '.join(ctx.keywords)}".rstrip() + label))
    if ctx.args.memory_gib and ctx.step.build is None and "memory_gib" not in ctx.step.options:
        label = f" --step {ctx.step_name}" if ctx.step_name else ""
        raise core_cli.CommandError(f"summit {ctx.command} {' '.join(ctx.keywords)}".rstrip()
                                    + f"{label}: --memory-gib not used by this step")
    absent = [name for name in ctx.step.required if getattr(ctx.args, name, None) in (None, False, [])]
    if absent and ctx.step.build is None:
        raise core_cli.CommandError(f"summit {ctx.command} {' '.join(ctx.keywords)}".rstrip()
                                    + f" needs {', '.join('--' + a.replace('_', '-') for a in absent)}")

