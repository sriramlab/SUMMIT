"""Routes of the longitudinal keyword: the level of a trait and its change within people, from repeated readings."""
from __future__ import annotations

import argparse

from ...core import cli as core_cli
from ..registry import EXPERIMENTAL, keyword, route
from ..steps import Call, Context, Step, ldscore_file, one, tokens_for

GWAS = dict(covar="--covar", keep="--keep", pairs="--pairs", threads="--threads", memory_gib="--memory-gib", quiet="--quiet",
            overwrite="--overwrite")
PHENOTYPE = dict(geno="--geno", readings="--readings", time="--time", source="--source", trait="--trait", covar="--covar",
                 keep="--keep", quiet="--quiet")


def _given(parser: argparse.ArgumentParser, tokens: list[str]) -> tuple[list[str], list[str]]:
    """The options of a small parser among tokens, as tokens, and the other tokens."""
    args, rest = parser.parse_known_args(tokens)
    out = []
    for action in parser._actions:
        value = getattr(args, action.dest)
        if value is True:
            out.append(action.option_strings[0])
        elif value not in (None, False):
            out += [action.option_strings[0], ",".join(value) if isinstance(value, list) else value]
    return out, rest


def _sumstats(ctx: Context) -> list[Call]:
    """summit sumstats longitudinal: the phenotypes of the readings, then their summary statistics in one pass."""
    from ...longitudinal import cli

    a = ctx.args
    missing = [n for n, v in (("--geno", a.geno), ("--readings (or --pheno)", a.readings or a.pheno), ("--out", a.out))
               if not v]
    if missing:
        raise core_cli.CommandError(f"summit sumstats longitudinal needs {', '.join(missing)}")
    if a.readings and a.pheno:
        raise core_cli.CommandError("give --readings, or --pheno with phenotypes made from them earlier, not both")
    if a.readings and not a.time:
        raise core_cli.CommandError("--readings needs --time, the column with the time of each reading")
    if a.pheno and (a.time or a.source or a.trait):
        raise core_cli.CommandError("--time, --source and --trait describe --readings; the phenotypes of --pheno are made")
    out = a.out
    if a.part:
        out = out.removesuffix("." + core_cli.part_label(*core_cli.parse_part(a.part)))
        if a.readings:
            raise core_cli.CommandError(
                "make the phenotypes once and share them among the parts: summit longitudinal phenotypes --geno ... "
                f"--readings ... --time ... --out {out}.phenotypes, then summit sumstats longitudinal --pheno "
                f"{out}.phenotypes{cli.PHENOTYPES} --part {a.part} ...")
    both, only = (argparse.ArgumentParser(add_help=False, allow_abbrev=False) for _ in range(2))
    cli.add_shared_options(both)
    cli.add_phenotype_options(only)
    shared, extra = _given(both, ctx.extra)
    phenotype_only, extra = _given(only, extra)
    calls = []
    pheno = a.pheno
    if a.readings:
        prefix = out + ".phenotypes"
        pheno = prefix + cli.PHENOTYPES
        calls.append(Call(["longitudinal", "phenotypes", *tokens_for(ctx, list(PHENOTYPE), PHENOTYPE), *shared,
                           *phenotype_only, "--out", prefix], label="phenotypes of level and change (participant-level)"))
    elif phenotype_only:
        raise core_cli.CommandError(f"{phenotype_only[0]} belongs to the step that makes the phenotypes")
    elif not pheno.endswith(cli.PHENOTYPES):
        raise core_cli.CommandError(f"--pheno takes the file PREFIX{cli.PHENOTYPES} of summit longitudinal phenotypes")
    tokens = ["sumstats", "--geno", a.geno, "--pheno", pheno, "--out", out, *tokens_for(ctx, list(GWAS), GWAS), *shared,
              *(["--part", a.part] if a.part else []), *extra]

    def gwas() -> int:
        from ...core.io import read_json
        from ..sumstats import main as sumstats_main
        record = read_json(pheno[:-len(cli.PHENOTYPES)] + cli.RECORD)
        return sumstats_main(tokens[1:], record_keywords=("longitudinal",), made_by=record)

    return [*calls, Call(tokens, function=gwas, label="summary statistics of the phenotypes")]


def _merge(ctx: Context) -> int:
    from ..sumstats import main as sumstats_main

    return sumstats_main(["--merge", "--out", ctx.args.out, *tokens_for(ctx, ["quiet", "overwrite"], GWAS)])


def _fit(ctx: Context) -> list[Call]:
    """summit fit longitudinal: every pair of a trait's phenotypes, each with itself too, then the quantities."""
    from ...gwas.bundle import Bundle, parse_trait_spec
    from ...longitudinal.results import chosen
    from .plain import fit_pairs

    a = ctx.args
    missing = [n for n, v in (("--sumstats", a.sumstats), ("--ldscores", a.ldscores), ("--out", a.out)) if not v]
    if missing:
        raise core_cli.CommandError(f"summit fit longitudinal needs {', '.join(missing)}")
    parsed = parse_trait_spec(one(ctx, "sumstats"))
    if parsed is None or parsed[1] is not None:
        raise core_cli.CommandError("--sumstats takes the output of summit sumstats longitudinal (OUT.sumstats); --trait "
                                    "picks traits")
    path = str(parsed[0])
    traits = chosen(Bundle(path), core_cli.split_list(a.trait))
    groups = [[n for names in traits.values() for n in names]] if a.matrix else list(traits.values())
    pairs = [((x, f"{path}:{x}"), (y, f"{path}:{y}")) for names in groups for i, x in enumerate(names) for y in names[i + 1:]]
    fits = a.out + ".pairs"
    tokens = ["longitudinal", "results", "--model", fits + ".model.npz", "--sumstats", path, "--trait", ",".join(traits),
              "--out", a.out, *(["--quiet"] if a.quiet else [])]
    return [*fit_pairs(ctx, pairs, fits, ldscore_file(a.ldscores), write_model=True),
            Call(tokens, label="genetic variances of level and change")]


keyword("longitudinal", "repeated readings: genetics of a trait's level and of its change within people", rank=9)

NOTE = "evaluated in simulations; compare with a second cohort before relying on it"
route("sumstats", "longitudinal", {
    "": Step(("longitudinal", "phenotypes"), "phenotypes of level, change and start from the readings (OUT.phenotypes.*, "
                                             "participant-level) and their summary statistics (OUT.sumstats)",
             {n: None for n in ("geno", "readings", "time", "source", "trait", "pheno", "covar", "keep", "pairs",
                                "threads", "memory_gib", "quiet", "overwrite")},
             ("geno", "out"), content="participant-level", build=_sumstats, split="variants", merge=_merge,
             parser="longitudinal.cli:phenotypes")},
      status=EXPERIMENTAL, note=NOTE)
route("fit", "longitudinal", {
    "": Step(("longitudinal", "results"), "genetic variances of level and change, their correlation and functions of them "
                                          "(OUT.results.tsv, OUT.model.npz; the pairs are kept in OUT.pairs)",
             {n: None for n in ("sumstats", "trait", "ldscores", "annot", "njack", "matrix", "seed", "threads", "quiet")},
             ("sumstats", "ldscores", "out"), build=_fit, results=("{out}.results.tsv",))},
      status=EXPERIMENTAL, note=NOTE)
