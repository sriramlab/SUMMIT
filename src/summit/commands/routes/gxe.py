"""Routes of the gxe keyword: genotype-by-context LD scores, statistics and fits."""
from __future__ import annotations

import glob
import os

from ...core import cli as core_cli
from ..registry import VALIDATED, keyword, route
from ..steps import Call, Context, FLAG, Step, context_columns, find_relatives, gxe_multi_references, gxe_reference, one, order, tokens_for


def _fit_gxe(ctx: Context) -> list[Call]:
    a = ctx.args
    if not a.ldscores or not a.sumstats:
        raise core_cli.CommandError("summit fit gxe needs --ldscores (the reference made by summit ldscore gxe) and "
                                    "--sumstats (the PREFIX.TRAIT written by summit sumstats gxe)")
    ref = gxe_reference(a.ldscores, core_cli.split_list(a.context)[0] if a.context else None)
    if a.context and len(core_cli.split_list(a.context)) > 1:
        raise core_cli.CommandError("summit fit gxe fits one context per run; give one --context")
    prefix = one(ctx, "sumstats")
    files = {flag: prefix + suffix for flag, suffix in (("--gxe-gwas", ".gxe.gwas.tsv.gz"),
                                                         ("--gwis", ".gxe.gwis.tsv.gz"),
                                                         ("--gxe-moments", ".gxe.moments.json"))}
    absent = [path for path in files.values() if not os.path.exists(path)]
    if absent:
        found = sorted(p[: -len(".gxe.gwas.tsv.gz")] for p in glob.glob(prefix + "*.gxe.gwas.tsv.gz"))
        hint = f"; prefixes found: {', '.join(found[:6])}" if found else ""
        raise core_cli.CommandError(f"--sumstats {prefix}: missing {', '.join(absent)}{hint}")
    tokens = ["--gxe-fit", ref] + [t for flag, path in files.items() for t in (flag, path)]
    tokens += tokens_for(ctx, ["njack", "nxe_se", "crossblock_se", "write_model", "out", "quiet", "overwrite"],
                          dict(FLAG, njack="--njack", nxe_se="--gxe-nxe-se", crossblock_se="--gxe-crossblock-se",
                               write_model="--write-model", overwrite="--gxe-overwrite"))
    return [Call(tokens + ctx.extra)]


def _ldscore_gxe(ctx: Context) -> list[Call]:
    """summit ldscore gxe: one reference for one context column, or one per column when the table has several (all
    of them unless --context names some)."""
    a = ctx.args
    columns = context_columns(a.contexts) if a.contexts and os.path.exists(a.contexts) else []
    chosen = core_cli.split_list(a.context) if a.context else []
    unknown = [c for c in chosen if columns and c not in columns]
    if unknown:
        raise core_cli.CommandError(f"--context {', '.join(unknown)} is not a column of {a.contexts} "
                                    f"(its columns are {', '.join(columns)})")
    if not chosen and len(columns) > 1:
        chosen = columns
    names = ["geno", "contexts", "covar", "annot", "pairs", "device", "threads", "memory_gib", "seed", "block_size", "out",
             "quiet", "overwrite"]
    # contexts that are also covariates give models with different covariates, which cannot share a pass over the genotypes
    covariates = context_columns(a.covar) if a.covar and os.path.exists(a.covar) else []
    apart = len(chosen) > 1 and bool(set(chosen) & set(covariates))
    calls = find_relatives(ctx) if apart else []
    tokens = tokens_for(ctx, sorted(names, key=order), dict(FLAG, geno="--geno", contexts="--env", covar="--covar",
                                                               annot="--annot", pairs="--pairs", overwrite="--gxe-overwrite"))
    if chosen and not (len(chosen) == 1 and columns == chosen):
        tokens += ["--gxe-env-cols", ",".join(chosen)]
    if not apart:
        return [Call(tokens + ctx.extra)]
    at, one_by_one = [tokens.index(flag) + 1 for flag in ("--out", "--gxe-env-cols")], {}
    for context in chosen:
        one_by_one[context] = f"{a.out}.{core_cli.safe_environment_suffix(context)}"
        its = [*tokens]
        its[at[0]], its[at[1]] = one_by_one[context], context
        calls.append(Call(its + ctx.extra, label=f"context {context}"))
    if len(set(one_by_one.values())) < len(chosen):
        raise core_cli.CommandError("the names of two contexts give the same file names; rename one")
    calls.append(Call([], function=lambda: _index(a.out, one_by_one), label="index", shown=f"(write {a.out}.gxe.multi.json, the index)"))
    return calls


def _index(out: str, references: dict[str, str]) -> int:
    """The index of the references of several contexts, as the run with one shared pass writes it."""
    from ...core import io as core_io
    core_io.write_json(out + ".gxe.multi.json", {"schema": "summit.gxe.references", "references": [
        {"environment": context, "reference": os.path.basename(prefix) + ".gxe.ref.json"} for context, prefix in references.items()]})
    return 0


def _report_gxe(ctx: Context) -> list[Call]:
    files = [t for t in ctx.extra if not t.startswith("-")]
    if len(files) != 1 or not files[0].endswith("generalized-gxe-variant-ldscore-v1.npz"):
        raise core_cli.CommandError("summit report gxe reads one multi-context variant reference "
                                    "(NAME.generalized-gxe-variant-ldscore-v1.npz); for run records, summit sumstats "
                                    "outputs and polygenic-score weights use summit report FILE. A fit's "
                                    ".gxe.results.tsv is a plain table to open directly")
    return [Call(list(ctx.step.engine) + ctx.extra)]


def _sumstats_gxe(ctx: Context) -> list[Call]:
    a = ctx.args
    if not a.ldscores:
        raise core_cli.CommandError("summit sumstats gxe needs --ldscores (the reference made by summit ldscore gxe)")
    contexts = core_cli.split_list(a.context) if a.context else [None]
    if contexts == [None] and gxe_multi_references(a.ldscores) and not os.path.exists(a.ldscores + ".gxe.ref.json"):
        contexts = list(gxe_multi_references(a.ldscores))
    traits = core_cli.split_list(a.trait) if a.trait else []
    population = "--gxe-population-reference" in ctx.extra
    if population and len(traits) > 1:
        raise core_cli.CommandError("--gxe-population-reference scores one trait per run; give one --trait")
    names = ["geno", "contexts", "covar", "pheno", "trait", "pairs", "loco", "nxe_se", "device", "threads", "memory_gib", "quiet"]
    mapping = dict(FLAG, geno="--geno", contexts="--env", covar="--covar", pheno="--gxe-pheno", pairs="--pairs", loco="--gxe-loco",
                   trait="--gxe-pheno-col" if population else "--gxe-pheno-cols", nxe_se="--gxe-nxe-se")
    calls = find_relatives(ctx) if len(contexts) > 1 else []
    for context in contexts:
        out = a.out if context is None or len(contexts) == 1 else f"{a.out}.{context}"
        tokens = ["--gxe-score-reference", gxe_reference(a.ldscores, context)]
        tokens += tokens_for(ctx, names, mapping) + ["--out", out]
        calls.append(Call(tokens + ctx.extra, label="" if context is None else f"context {context}"))
    return calls



keyword("gxe", "genotype-by-context effects (G×E), with the context-dependent noise", rank=1)
keyword("nxe", "context-dependent noise; always part of gxe", rank=2, requires="gxe", absorbed=True,
        requires_message="summit {command} nxe: the context-dependent noise (nxe) is estimated together with "
                         "genotype-by-context effects; use summit {command} gxe")

route("ldscore", "gxe", {
    "": Step((), "LD scores of the genotype-by-context features, one model per context column "
                 "(OUT.gxe.ref.json lists the files)",
             {n: None for n in ("geno", "contexts", "context", "covar", "annot", "pairs", "device", "threads", "memory_gib",
                                "seed", "block_size", "quiet", "overwrite")},
             ("geno", "contexts", "out"), build=_ldscore_gxe, older="--geno --env")},
      status=VALIDATED, note="one context per model, one model per context column; models with several contexts at "
                             "once run through the Python API")
route("sumstats", "gxe", {
    "": Step((), "additive and interaction statistics of each trait and context, and the moments the fit needs "
                 "(OUT.TRAIT.gxe.gwas.tsv.gz, .gxe.gwis.tsv.gz, .gxe.moments.json)",
             {n: None for n in ("ldscores", "geno", "contexts", "context", "covar", "pheno", "trait", "pairs", "loco", "nxe_se",
                                "device", "threads", "memory_gib", "quiet")},
             ("ldscores", "geno", "contexts", "pheno", "out"), build=_sumstats_gxe, older="--gxe-score-reference",
             replaces=False)},
      status=VALIDATED, note="additive and interaction statistics for one context per model")
route("fit", "gxe", {
    "": Step((), "the variance of genetic effects across contexts and of the context-dependent noise "
                 "(OUT.gxe.results.tsv, OUT.gxe.fit.json, and OUT.model.npz with --write-model)",
             {n: None for n in ("ldscores", "context", "sumstats", "njack", "nxe_se", "crossblock_se",
                                "write_model", "quiet", "overwrite")},
             ("out",),
             build=_fit_gxe, older="--gxe-fit", results=("{out}.gxe.results.tsv",))},
      status=VALIDATED, note="G×E and context-dependent noise for one context")
route("report", "gxe", {
    "": Step(("reference", "inspect"), "a description and check of a G×E reference with several contexts", {},
             build=_report_gxe)},
      status=VALIDATED, note="describes and checks a G×E reference")
