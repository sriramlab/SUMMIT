"""Routes of the quantile keyword: the rank functions of a trait and their genetic matrix."""
from __future__ import annotations

from ...core import cli as core_cli
from ..registry import VALIDATED, keyword, route
from ..steps import Call, Context, Step, ldscore_file, one, tokens_for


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
    trait = one(ctx, "trait")
    phen = ["quantile", "phenotypes", "--pheno", a.pheno, "--trait", trait, "--out", a.out + ".phenotypes"]
    phen += tokens_for(ctx, ["covar", "seed"], dict(covar="--covar", seed="--seed")) + ctx.extra
    gw = ["sumstats", "--geno", a.geno, "--pheno", a.out + ".phenotypes.pheno.tsv", "--out", a.out]
    gw += tokens_for(ctx, ["covar", "keep", "pairs", "threads", "memory_gib", "quiet", "overwrite"],
                      dict(covar="--covar", keep="--keep", pairs="--pairs", threads="--threads", memory_gib="--memory-gib",
                           quiet="--quiet", overwrite="--overwrite"))

    def gwas() -> int:
        from ..sumstats import main as sumstats_main
        return sumstats_main(gw[1:], record_keywords=("quantile",))

    return [Call(phen, label="rank functions (participant-level files, kept with the data)"),
            Call(gw, function=gwas, label="summary statistics of the 11 rank functions")]


def _fit_quantile_plan(ctx: Context) -> list[Call]:
    a = ctx.args
    tokens = ["quantile", "plan"]
    s = one(ctx, "sumstats") if a.sumstats else None
    trait = one(ctx, "trait") if a.trait else None
    from ...gwas.bundle import Bundle, parse_trait_spec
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
                        ("--ldscores", a.ldscores and ldscore_file(a.ldscores)), ("--annot", a.annot),
                        ("--njack", a.njack), ("--pairs", a.pairs), ("--out", a.out)):
        if value is not None:
            tokens += [name, str(value)]
    return [Call(tokens + ctx.extra)]



keyword("quantile", "the rank functions of a trait, for genetics along its distribution", rank=3)

route("sumstats", "quantile", {
    "": Step(("quantile", "phenotypes"), "the 11 rank functions of the trait (OUT.phenotypes.*, participant-level) "
                                         "and their summary statistics (OUT.sumstats)",
             {n: None for n in ("geno", "pheno", "trait", "covar", "keep", "pairs", "seed", "threads",
                                "memory_gib", "quiet", "overwrite")},
             ("geno", "pheno", "trait", "out"), content="participant-level", build=_sumstats_quantile)},
      status=VALIDATED, note="the 11 rank functions of a trait and their summary statistics")
route("fit", "quantile", {
    "": Step(("quantile", "plan"), "the common SNP set and one genetic-correlation command per pair of rank "
                                   "functions (OUT/commands.sh)",
             {n: None for n in ("sumstats", "trait", "pheno", "covar", "ldscores", "annot", "njack", "pairs")},
             ("sumstats", "pheno", "covar", "ldscores", "out"), build=_fit_quantile_plan),
    "collect": Step(("quantile", "collect"), "the cross-quantile genetic matrix from the finished pair fits",
                    dict(out="--out", trait="--trait", njack="--njack", pairs="--pairs"), ("trait", "out"))},
      status=VALIDATED, note="genetic correlations among the rank functions of a trait")
route("report", "quantile", {
    "": Step(("quantile", "report"), "tests and the liability-scale profile from a cross-quantile matrix",
             dict(out="--out", seed="--seed"), ("out",))},
      status=VALIDATED, note="tests on a cross-quantile genetic matrix")
