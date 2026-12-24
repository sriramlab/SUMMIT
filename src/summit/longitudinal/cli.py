"""Command line of the longitudinal steps (`summit longitudinal ...`), which summit sumstats longitudinal and summit fit
longitudinal run.

  summit longitudinal phenotypes --geno PREFIX --readings FILE --time COLUMN [--source COLUMN] [--trait NAME[,NAME]]
                                 [--covar FILE] [--keep FILE] --out PREFIX
      PREFIX.pheno.tsv: three phenotypes per person and trait, TRAIT_level, TRAIT_change and TRAIT_start (participant-level,
      for summit sumstats); PREFIX.longitudinal.json: what was estimated from the readings (aggregates)
  summit longitudinal results --model MODEL --sumstats PREFIX.sumstats [--trait NAME[,NAME]] --out PREFIX
      PREFIX.model.npz and PREFIX.results.tsv: the genetic covariance matrix of level, change and start in the trait's
      units, and the quantities computed from it
"""
from __future__ import annotations

import argparse
import sys
from typing import Sequence

from ..core import cli as core_cli

KIND = "longitudinal"
SCHEMA = 1
PHENOTYPES, RECORD = ".pheno.tsv", ".longitudinal.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="summit longitudinal", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    ph = steps.add_parser("phenotypes", help="three phenotypes per person from repeated readings")
    data = ph.add_argument_group("data")
    data.add_argument("--geno", required=True, help="genotype files, for the list of people")
    add_reading_options(data)
    data.add_argument("--covar", help="covariate table: FID IID (or IID) then one column per covariate, one row per person")
    add_shared_options(data)
    data.add_argument("--keep", help="file of people to analyze: FID IID per line, or IID")
    ph.add_argument("--out", required=True, help="output prefix")
    ph.add_argument("--quiet", action="store_true", help="write the log to the file only")
    ph.set_defaults(run=_phenotypes)
    fit = steps.add_parser("results", help="genetic variances of level and change from their genetic covariance matrix")
    fit.add_argument("--model", required=True, help="the model file of the pairs (summit fit --matrix --write-model)")
    fit.add_argument("--sumstats", required=True, help="the output of summit sumstats longitudinal")
    fit.add_argument("--trait", action="append", metavar="NAME", help="trait(s) (default: every trait)")
    fit.add_argument("--out", required=True, help="output prefix")
    fit.add_argument("--quiet", action="store_true")
    fit.set_defaults(run=_results)
    return parser


def add_reading_options(group) -> None:
    group.add_argument("--readings", required=True, help="table with one row per reading: FID IID (or IID), the time, and "
                                                         "one column per trait")
    group.add_argument("--time", required=True, metavar="NAME", help="column of the time of each reading, such as age")
    group.add_argument("--source", metavar="NAME", help="column naming where each reading comes from; each source has its "
                                                        "own mean and noise")
    group.add_argument("--trait", action="append", metavar="NAME", help="trait column(s) (default: every other column)")
    add_phenotype_options(group)


def add_phenotype_options(group) -> None:
    """Options of the phenotype step alone."""
    group.add_argument("--reading-covariates", action="append", metavar="NAME",
                       help="column(s) of --readings to adjust for that change between readings, such as hours of fasting")
    group.add_argument("--no-serial", action="store_true",
                       help="leave out the serial correlation of readings close in time (not advised: it is then read as "
                            "change)")


def add_shared_options(group) -> None:
    """Options that the phenotype step and the GWAS must take alike."""
    group.add_argument("--covariates", action="append", metavar="NAME", help="covariate column(s) to use (default: every "
                                                                            "column)")
    group.add_argument("--categorical", action="append", metavar="NAME", help="covariate column(s) holding categories")
    group.add_argument("--missing-values", metavar="LIST", help="entries read as missing, comma-separated")


def _phenotypes(args) -> int:
    from ..core import runtime

    runtime.configure_threads(1)            # the matrices are small: a trait of a million readings takes some ten seconds
    from ..core.tables import DEFAULT_MISSING
    from .phenotypes import run

    core_cli.output_parent_ok(args.out)
    run(geno=args.geno, readings=args.readings, time=args.time, source=args.source,
        traits=core_cli.split_list(args.trait), reading_covariates=core_cli.split_list(args.reading_covariates) or (),
        covar=args.covar, covariates=core_cli.split_list(args.covariates),
        categorical=core_cli.split_list(args.categorical) or (), keep=args.keep,
        missing=DEFAULT_MISSING if args.missing_values is None else tuple(args.missing_values.split(",")),
        serial=not args.no_serial, out=args.out, argv=args.argv, quiet=args.quiet)
    return 0


def _results(args) -> int:
    from .results import run

    core_cli.output_parent_ok(args.out)
    run(model=args.model, sumstats=args.sumstats, traits=core_cli.split_list(args.trait), out=args.out, argv=args.argv,
        quiet=args.quiet)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    args.argv = ["longitudinal", *argv]
    from ..core.genotype import GenotypeError
    from ..core.model import ModelError
    from ..core.tables import TableError

    try:
        return args.run(args)
    except (core_cli.CommandError, TableError, GenotypeError, ModelError, FileNotFoundError, FileExistsError) as error:
        print(f"summit longitudinal {args.step}: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
