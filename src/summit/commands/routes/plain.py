"""Routes without a keyword: LD scores, summary statistics, heritability and genetic correlation, and the commands themselves."""
from __future__ import annotations

import os

from ...core import cli as core_cli
from ..registry import VALIDATED, command, route
from ..steps import Call, Context, FLAG, Step, find_relatives, is_rg_manifest, ld_header, ldscore_file, tokens_for


def _fit_sumstats(ctx: Context) -> list[Call]:
    """summit fit [relatives]: heritability from one input, genetic correlation from two (or an rg manifest)."""
    a = ctx.args
    if a.write_model and not a.matrix:
        raise core_cli.CommandError("--write-model goes with --matrix: it writes the genetic covariance matrix of the traits")
    if a.no_overlap and not a.matrix:
        raise core_cli.CommandError("--no-overlap goes with --matrix; for two inputs give --overlap-covariance-rg 0")
    if (a.geno or a.pheno) and "relatives" in ctx.keywords:
        raise core_cli.CommandError("summit fit relatives starts from statistics that carry the related pairs' part "
                                    "(summit sumstats relatives) and LD scores with LD_REL columns (summit ldscore "
                                    "relatives); it does not run from --geno and --pheno")
    if a.geno or a.pheno:
        return _fit_from_genotypes(ctx)
    if not a.sumstats or not a.ldscores:
        raise core_cli.CommandError("summit fit needs --sumstats and --ldscores (or --geno and --pheno to make them)")
    stray = [f"--{n}" for n in ("covar", "keep", "pairs") + (() if a.matrix else ("trait",)) if getattr(a, n)]
    if stray:
        raise core_cli.CommandError(f"{', '.join(stray)} are used only when summit fit starts from --geno and --pheno")
    if a.matrix:
        return _fit_matrix(ctx)
    ld = ldscore_file(a.ldscores)
    if "relatives" in ctx.keywords and not any(c.startswith("LD_REL") for c in ld_header(ld)):
        raise core_cli.CommandError(f"{ld} has no related-pair columns (LD_REL_*); make the LD scores with "
                                    "summit ldscore relatives --pairs ...")
    s = a.sumstats
    if len(s) == 1:
        head = ["--rg", s[0]] if is_rg_manifest(s[0]) else ["--h2", s[0]]
    elif len(s) == 2:
        head = ["--rg", f"{s[0]},{s[1]}"]
    else:
        raise core_cli.CommandError("summit fit takes one --sumstats input for heritability, two for a genetic "
                                    "correlation, or an rg manifest (columns phen1 phen2 sumstats1 sumstats2) for many "
                                    "pairs")
    tokens = head + ["--ldscores", ld] + tokens_for(ctx, ["annot", "njack", "seed", "threads", "out", "quiet"],
                                                        dict(FLAG, annot="--annot", njack="--njack"))
    return [Call(tokens + ctx.extra)]


def _matrix_inputs(ctx: Context) -> list[tuple[str, str]]:
    """(name, input) of each trait for the genetic-correlation matrix."""
    from ...gwas.bundle import Bundle, parse_trait_spec
    from ... import utils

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
            name, named, path = spec.partition("=")                    # TRAIT=FILE
            named = bool(named) and parsed is None and not os.path.exists(spec)
            items.append((name, path) if named else (utils._phen_name_from_path(spec), spec))
    names = [n for n, _ in items]
    if len(items) < 2:
        raise core_cli.CommandError("--matrix needs at least two traits")
    if len(set(names)) != len(names):
        twice = next(n for n in names if names.count(n) > 1)
        raise core_cli.CommandError(f"--sumstats has the trait {twice} twice; name one trait of an output as PREFIX.sumstats:TRAIT, and "
                                    "a text table as TRAIT=FILE")
    return items


def _fit_matrix(ctx: Context, items=None, ldscores=None) -> list[Call]:
    a = ctx.args
    if not a.out:
        raise core_cli.CommandError("summit fit --matrix needs --out (a directory)")
    items = items or _matrix_inputs(ctx)
    pairs = [(items[i], items[j]) for i in range(len(items)) for j in range(i + 1, len(items))]
    return fit_pairs(ctx, pairs, a.out, ldscores or ldscore_file(a.ldscores), write_model=a.write_model)


def fit_pairs(ctx: Context, pairs, out: str, ldscores: str, *, write_model: bool = False, extra=None) -> list[Call]:
    """The genetic correlation of pairs of traits, each trait given as (name, summary statistics): the table of the pairs,
    then the fits (a directory ``out``), and with ``write_model`` their joint matrix OUT.model.npz. With ``out`` other than --out
    the fits are the first step of another analysis, and their log goes to its file only. ``extra``: further options of the
    fits, by default those of the command line."""
    from ...gwas.bundle import parse_trait_spec
    first_step = out != ctx.args.out
    pairs_file = ctx.args.out + ".pairs.tsv"

    def source(item) -> str:
        parsed = parse_trait_spec(item[1])
        return os.path.realpath(item[1] if parsed is None else parsed[0])

    def write_pairs() -> int:
        from ...core import io as core_io
        rows = ["phen1\tphen2\tsumstats1\tsumstats2"] + ["\t".join((a[0], b[0], a[1], b[1])) for a, b in pairs]
        if getattr(ctx.args, "no_overlap", False):                      # an empty cell: the value of the output, or estimated
            rows = [row + end for row, end in zip(rows, ["\toverlap_covariance", *("\t" if source(a) == source(b) else "\t0" for a, b in pairs)])]
        core_io.atomic_write_text(pairs_file, "\n".join(rows) + "\n")
        return 0

    traits = len({item[0] for pair in pairs for item in pair})
    write = Call([], function=write_pairs, label=f"{len(pairs)} pair{'s' if len(pairs) > 1 else ''} of {traits} traits",
                 shown=f"write {pairs_file}")
    tokens = ["--rg", pairs_file, "--ldscores", ldscores, "--out", out]
    tokens += tokens_for(ctx, ["annot", "njack", "seed", "threads", "quiet"],
                          dict(FLAG, annot="--annot", njack="--njack")) + (["--write-model"] if write_model else [])
    if first_step and not ctx.args.quiet:
        tokens.append(FLAG["quiet"])
    label = "heritability of each trait and genetic correlation of each pair" + (f" (log in {out}.log)" if first_step else "")
    return [write, Call(tokens + list(ctx.extra if extra is None else extra), label=label)]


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
    first = find_relatives(ctx)
    ld = ["--geno", a.geno, "--out", out + ".ld"] + tokens_for(
        ctx, ["covar", "annot", "pairs", "seed", "device", "threads", "memory_gib", "quiet"],
        dict(FLAG, covar="--covar", annot="--annot", pairs="--pairs"))
    gw = ["sumstats", "--geno", a.geno, "--pheno", a.pheno, "--out", out + ".gwas", "--quiet"]
    gw += tokens_for(ctx, ["covar", "keep", "pairs", "device", "threads", "memory_gib"],
                      dict(covar="--covar", keep="--keep", pairs="--pairs", device="--device", threads="--threads", memory_gib="--memory-gib"))
    if a.trait:
        gw += ["--trait", ",".join(core_cli.split_list(a.trait))]
    if a.overwrite:
        gw.append("--overwrite")
    if a.keep:
        raise core_cli.CommandError("--keep is not available when summit fit makes the LD scores; the LD scores "
                                    "would use everyone in --geno")
    first += [Call(ld, label="LD scores"), Call(gw, label="summary statistics")]
    if a.matrix:
        columns = core_cli.table_columns(a.pheno)
        traits = core_cli.split_list(a.trait) or columns[2 if columns[:1] == ["FID"] else 1:]
        items = [(t, f"{out}.gwas.sumstats:{t}") for t in traits]
        if len(items) < 2:
            raise core_cli.CommandError("--matrix needs at least two traits")
        return first + _fit_matrix(ctx, items, out + ".ld.gw.ldscore.gz")
    h2 = ["--h2", out + ".gwas.sumstats", "--ldscores", out + ".ld.gw.ldscore.gz", "--out", out]
    h2 += tokens_for(ctx, ["annot", "njack", "threads", "quiet"],
                      dict(FLAG, annot="--annot", njack="--njack"))
    return first + [Call(h2, label="heritability")]



SIM = "evaluated in simulations only"

command("sumstats", "GWAS summary statistics from genotypes and phenotypes", rank=1,
        handler="summit.commands.sumstats:main")
command("ldscore", "LD scores from genotypes (reference or in-sample)", rank=2)
command("ldmatrix", "the LD matrix of a region and the statistics of the same people", rank=3,
        handler="summit.commands.ldmatrix:main")
command("fit", "heritability, genetic correlation and the models named by the keywords", rank=4)
command("report", "a readable description and check of a SUMMIT output", rank=8, handler="summit.commands.report:main")

FIT_PLAIN = Step((), "heritability (one input) or genetic correlation (two inputs, or an rg manifest); with --geno "
                     "and --pheno, the LD scores and summary statistics first (kept as OUT.ld.* and OUT.gwas.sumstats)",
                 {n: None for n in ("sumstats", "ldscores", "annot", "njack", "seed", "geno", "pheno", "trait",
                                    "covar", "keep", "pairs", "matrix", "write_model", "no_overlap", "device", "threads", "memory_gib", "quiet",
                                    "overwrite")},
                 build=_fit_sumstats, older="--h2, --rg", results=("{out}.results.tsv",))

route("ldscore", "", {
    "": Step((), "LD scores of every SNP (OUT.gw.ldscore.gz), one column per SNP class of --annot",
             dict(FLAG, geno="--geno", annot="--annot", covar="--covar", pairs="--pairs"), ("geno", "out"), older="--geno")},
      status=VALIDATED, note="randomized LD scores, genome-wide or by SNP class")
route("sumstats", "", status=VALIDATED, note="least squares per trait, the same estimates as plink2 --glm")
route("ldmatrix", "", status=VALIDATED, note="exact correlations of the genotypes with the covariates taken out")
route("fit", "", {"": FIT_PLAIN}, status=VALIDATED, note="heritability and genetic correlation")
route("report", "", status=VALIDATED, note="describes and checks SUMMIT files")
