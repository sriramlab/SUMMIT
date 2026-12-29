"""Routes of the genes keyword: rare variants, gene by gene."""
from __future__ import annotations

from ...core import cli as core_cli
from ..registry import EXPERIMENTAL, keyword, route
from ..steps import Call, Context, Step, tokens_for

SUMSTATS = dict(geno="--geno", pheno="--pheno", trait="--trait", covar="--covar", keep="--keep", annotations="--annotations",
                masks="--masks", max_af="--max-af", pairs="--pairs", out="--out", threads="--threads",
                memory_gib="--memory-gib", quiet="--quiet", overwrite="--overwrite")
FIT = dict(sumstats="--sumstats", trait="--trait", mask="--mask", max_af="--max-af", matrix="--matrix",
           write_model="--write-model", out="--out", threads="--threads", quiet="--quiet")


def _needs(ctx: Context, *names: str) -> None:
    missing = ["--" + n.replace("_", "-") for n in names if not getattr(ctx.args, n)]
    if missing:
        raise core_cli.CommandError(f"summit {ctx.command} {' '.join(ctx.keywords)} needs {', '.join(missing)}")


def _sumstats(ctx: Context) -> list[Call]:
    _needs(ctx, "geno", "pheno", "annotations", "out")
    return [Call(["genes", "sumstats", *tokens_for(ctx, list(SUMSTATS), SUMSTATS),
                  *(["--binary"] if "binary" in ctx.keywords else []), *ctx.extra])]


def _fit(ctx: Context) -> list[Call]:
    _needs(ctx, "sumstats", "out")
    if ctx.args.njack:
        raise core_cli.CommandError("the jackknife of summit fit genes has blocks of 25 neighbouring genes, which summit sumstats "
                                    "genes sums; leave out --njack")
    return [Call(["genes", "fit", *tokens_for(ctx, list(FIT), FIT), *ctx.extra])]


keyword("genes", "rare variants, gene by gene: burden tests and the variance they explain", rank=10)

NOTE = "evaluated in simulations and against known genes; compare with a second cohort before relying on it"
for words in ("genes", "binary genes"):
    route("sumstats", words, {
        "": Step(("genes", "sumstats"), "burden tests of every gene, mask and frequency limit, and sums over pairs of people "
                                        "with different variants of the gene (OUT.genes)",
                 {n: None for n in SUMSTATS if n != "out"}, ("geno", "pheno", "annotations", "out"), build=_sumstats, parser="genes.cli:sumstats")},
          status=EXPERIMENTAL, note=NOTE)
route("fit", "genes", {
    "": Step(("genes", "fit"), "variance explained by the burdens of rare variants (OUT.results.tsv) and, with "
                                   "--matrix, the correlation of the genes' effects on two traits (OUT.rg.tsv)",
             {n: None for n in FIT if n != "out"}, ("sumstats", "out"), build=_fit, results=("{out}.results.tsv",), parser="genes.cli:fit")},
      status=EXPERIMENTAL, note=NOTE)
