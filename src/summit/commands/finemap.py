"""summit finemap: the variants behind the associations of a region."""
from __future__ import annotations

import argparse
import os
import sys
from typing import Sequence

from ..core import cli as core_cli
from ..core.devices import DEVICE_HELP, DeviceError, device_name
from . import registry

DESCRIPTION = """\
The variants likely to be behind the associations of a region: for each one the probability that it carries one of the
large effects (PIP), and for each effect the smallest set of variants that holds its variant with probability 0.95.
The model is the sum of single effects (SuSiE; Wang et al. 2020) on the LD matrix of the region.

--ld takes the --out of summit ldmatrix, whose statistics are used unless --sumstats gives others of the same people.

--prior takes the genome-wide heritability fit of the trait (OUT.TRAIT.jack of summit fit --write-jack) and --annot the
SNP classes of its LD scores. The fit then
  - prefers variants in classes with more heritability. Their enrichments come from the rest of the genome (the jackknife
    blocks of the region are left out) and are shrunk by their uncertainty. The column PIP_FLAT is the result without
    this preference;
  - allows every variant a small effect besides the few large ones, as the heritability predicts, scaled to what the
    region shows. In a large GWAS these effects otherwise show as false signals.

--reference-ld says that the matrix comes from other people than --sumstats. The residual variance is then raised for the
errors of the matrix, and with strong signals the result is that of a single effect. LD of the people of the GWAS is
better in every respect.

outputs:
  OUT.pip.tsv             one row per trait and variant. EFFECT is the posterior mean per standard deviation of the
                          genotype (covariates taken out), in standard deviations of the trait; BETA per counted allele
  OUT.credible_sets.tsv   one row per trait and credible set
  OUT.finemap.json        the model used, the checks and their results

examples:
  summit finemap --ld fm/region1 --out fm/region1
  summit finemap --ld fm/region1 --prior h2/fit.ldl.jack --annot annot/baseline.annot.gz --out fm/region1
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="summit finemap", description=DESCRIPTION, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    data = parser.add_argument_group("data")
    data.add_argument("--ld", metavar="PREFIX", help="the region: the --out of summit ldmatrix")
    data.add_argument("--sumstats", metavar="FILE",
                      help="summary statistics: a text table, or a summit sumstats output as PREFIX.sumstats[:TRAIT] "
                           "(default: those beside the matrix)")
    data.add_argument("--trait", action="append", metavar="NAME", help="trait(s); repeat or separate with commas")
    data.add_argument("--reference-ld", action="store_true", help="the matrix comes from other people than --sumstats")
    model = parser.add_argument_group("model")
    model.add_argument("--prior", action="append", metavar="FILE",
                       help="heritability fit of the trait, OUT.TRAIT.jack of summit fit --write-jack; one per trait")
    model.add_argument("--annot", metavar="FILE", help="the SNP classes of the LD scores of --prior; '@' stands for the "
                                                       "chromosome number")
    model.add_argument("--effects", type=int, default=10, metavar="L",
                       help="largest number of effects to start with (default 10); doubled, up to 40, while each has evidence")
    model.add_argument("--coverage", type=float, default=0.95, help="probability of a credible set (default 0.95)")
    model.add_argument("--purity", type=float, default=0.5,
                       help="smallest |correlation| between two variants of a credible set (default 0.5)")
    model.add_argument("--background", choices=("on", "off"), default="on",
                       help="small effects of every variant, as --prior predicts (default on)")
    model.add_argument("--device", type=device_name, default="cpu", help=DEVICE_HELP)
    core_cli.add_run_options(parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    try:
        _, args = registry.parse(parser, "finemap", argv)
        if not args.ld or not args.out:
            raise core_cli.CommandError("summit finemap needs --ld and --out")
        if args.annot and not args.prior:
            raise core_cli.CommandError("--annot goes with --prior")
        if not (args.effects >= 1 and 0 < args.coverage < 1 and 0 <= args.purity <= 1):
            raise core_cli.CommandError("--effects must be 1 or more, --coverage between 0 and 1 and --purity from 0 to 1")
        if args.dump_spec:
            core_cli.write_spec(args.dump_spec, "finemap", [], core_cli.spec_options(args))
        return _run(args, argv)
    except (core_cli.CommandError, FileExistsError, FileNotFoundError, DeviceError) as error:
        print(f"summit finemap: error: {error}", file=sys.stderr)
        return 2


def _run(args, argv) -> int:
    from ..core import runtime

    runtime.configure_threads(args.threads)

    import pandas as pd

    from ..core import io as core_io
    from ..core.log import RunLog
    from ..core.model import ModelError
    from ..finemap import run
    from ..finemap.effects import FitError
    from ..finemap.prior import PriorError
    from ..finemap.statistics import RegionError, read_region, trait_tables

    names = [args.out + suffix for suffix in (".pip.tsv", ".credible_sets.tsv", ".finemap.json")]
    if args.dry_run:
        core_cli.print_plan([f"summit finemap: the region {args.ld}, on {args.device}", f"  writes {', '.join(names)}"])
        return 0
    if os.path.exists(names[0]) and not args.overwrite:
        raise FileExistsError(f"{names[0]} already exists; pass --overwrite to replace it")
    core_cli.output_parent_ok(args.out)
    options = run.Options(args.effects, args.coverage, args.purity, args.background == "on")
    try:
        with RunLog(args.out + ".finemap", command="finemap", argv=["finemap", *argv], quiet=args.quiet) as log:
            log.warn("summit finemap is experimental: " + registry.status("finemap", [])[1])
            region = read_region(args.ld)
            tables, in_sample = trait_tables(region, args.sumstats, core_cli.split_list(args.trait),
                                             reference=args.reference_ld, log=log)
            priors = _priors(args, region, list(tables), log)
            xp = run.arrays(args.device, len(region.variants), bool(priors) and in_sample, log)
            results = []
            for trait, table in tables.items():
                result = run.finemap_trait(region, table, trait, in_sample=in_sample, prior=priors.get(trait),
                                           options=options, xp=xp, log=log)
                log.info(f"{trait}: {result.record['variants']} variants, {result.record['model']}, "
                         f"{result.record['effects']} effect(s) with evidence, {len(result.sets)} credible set(s)")
                results.append(result)
            for name, kind in zip(names, ("variants", "sets")):
                table = pd.concat([getattr(result, kind) for result in results], ignore_index=True)
                core_io.atomic_write_text(name, table.to_csv(sep="\t", index=False, na_rep="NA", float_format="%.8g"))
            core_io.write_json(names[2], core_io.make_header(
                "finemap", 1, command="finemap", content=core_io.SHAREABLE, ld=args.ld, people=region.people,
                options=dict(effects=options.effects, coverage=options.coverage, purity=options.purity,
                             background=options.background), traits=[result.record for result in results]))
            for name in names:
                log.info(f"wrote {name}")
    except (RegionError, PriorError, FitError, ModelError) as error:
        raise core_cli.CommandError(str(error)) from None
    return 0


def _priors(args, region, traits, log) -> dict:
    """{trait: its prior}. One file with one trait belong together; otherwise the fit's trait name decides."""
    from ..finemap.prior import variant_prior
    if not args.prior:
        return {}
    found = [variant_prior(path, args.annot, region.variants.SNP.to_numpy(), log=log) for path in args.prior]
    if len(found) == 1 and len(traits) == 1:
        priors = {traits[0]: found[0]}
    else:
        priors = {prior.trait: prior for prior in found}
        unused = [prior.trait for prior in found if prior.trait not in traits]
        if unused or len(priors) < len(found):
            raise core_cli.CommandError(f"--prior: the fits are of {', '.join(p.trait for p in found)} and the statistics of "
                                        f"{', '.join(traits)}; give one fit per trait, with the same names")
    for trait in traits:
        if trait not in priors:
            log.warn(f"{trait}: no --prior; every variant is equally likely and there is no background")
            continue
        prior = priors[trait]
        log.info(f"{trait}: genome-wide h2 {prior.h2:.3f} ({prior.trait}); enrichment of the region's variants "
                 f"{prior.enrichment.min():.2f} to {prior.enrichment.max():.2f}, {prior.blocks} jackknife block(s) left out")
        if prior.unknown:
            log.warn(f"{trait}: {prior.unknown} of the region's {len(prior.enrichment)} variants are not in --annot; they take "
                     "the prior of the average variant")
    return priors
