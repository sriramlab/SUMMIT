"""Routes of the relatives and direct keywords: related pairs kept in the fit, and direct effects from sibships."""
from __future__ import annotations

from ...core import cli as core_cli
from ..registry import EXPERIMENTAL, VALIDATED, keyword, refuse, route
from ..steps import FLAG, Call, Context, Step, rel, tokens_for
from .plain import FIT_PLAIN


def _cross_m12(ctx: Context) -> list[Call]:
    traits = core_cli.split_list(ctx.args.trait) or []
    if len(traits) != 2:
        raise core_cli.CommandError("summit sumstats relatives --step cross-m12 needs --trait A,B (two traits)")
    tokens = ["relatives", "cross-m12", "--pheno1", traits[0], "--pheno2", traits[1]]
    tokens += tokens_for(ctx, ["annot", "out"], dict(annot="--annot", out="--out"))
    return [Call(tokens + ctx.extra)]



SIM = "evaluated in simulations only"

keyword("relatives", "related people kept in the analysis", rank=5)
keyword("direct", "direct genetic effects, from sibships", rank=6)
refuse("gxe relatives", "give --pairs to summit sumstats gxe, and to summit ldscore gxe when the LD scores serve traits measured in "
                        "other people; summit fit gxe then leaves the listed pairs of related people out")

route("ldscore", "relatives", {
    "": Step((), "LD scores that also carry the related pairs' share of each score (columns LD_REL_*)",
             dict(FLAG, geno="--geno", annot="--annot", covar="--covar", pairs="--relative-pairs"),
             ("geno", "pairs", "out"), older="--geno --relative-pairs"),
    "longrange": Step(("relatives", "longrange"), "long-range LD terms of the related pairs, for standard errors",
                      rel("out", "geno", "covar", "annot", "keep", "pairs", "seed"), ("geno", "out")),
    "traces": Step(("relatives", "traces"), "trace terms of the kinship matrix for the jackknife (with --pairs, "
                                            "the related pairs left out)",
                   rel("out", "geno", "covar", "annot", "keep", "pairs", "seed"), ("geno", "out"))},
      status=VALIDATED, note="LD scores with the related pairs' share")
route("sumstats", "relatives", {
    "": Step(("relatives", "moments"), "the related pairs' part of each trait's statistics (OUT.rel_m.tsv)",
             rel("out", "geno", "pheno", "trait", "covar", "annot", "pairs"), ("geno", "pheno", "pairs", "out")),
    "append": Step(("relatives", "append"), "summary statistics with the related pairs' column added",
                   rel("out", "sumstats", "trait", "annot", trait="--pheno"), ("sumstats", "trait", "out")),
    "cross-m12": Step(("relatives", "cross-m12"), "the related pairs' term for a pair of traits",
                      rel("out", "trait", "annot"), ("trait", "out"), build=_cross_m12)},
      status=VALIDATED, note="the related pairs' part of the statistics")
route("fit", "relatives", {"": FIT_PLAIN}, status=VALIDATED,
      note="heritability and genetic correlation keeping related people")
route("fit", "direct", {
    "": Step(("relatives", "direct"), "heritability of direct genetic effects, from sibships",
             rel("out", "geno", "pheno", "trait", "covar", "annot"), ("geno", "pheno", "out"))},
      status=EXPERIMENTAL, note="direct genetic effects from sibships; " + SIM)
