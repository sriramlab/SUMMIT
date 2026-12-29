"""The commands of the factor models: summit factor fit (summit fit factor) and summit factor sumstats (summit sumstats factor)."""
from __future__ import annotations

import argparse
import sys
from typing import Sequence

from ..core import cli as core_cli


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="summit factor", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    f = steps.add_parser("fit", help="factors of the genetic covariance matrix of several traits")
    f.add_argument("--trait", action="append", metavar="NAME", help="trait(s) to use; repeat or separate with commas (default: all)")
    add_model_options(f)
    f.set_defaults(run=_fit)
    s = steps.add_parser("sumstats", help="association statistics of the factors, from those of the traits")
    s.add_argument("--sumstats", nargs="+", default=[], metavar="FILE",
                   help="summary statistics of the traits: summit sumstats outputs, as PREFIX.sumstats[:TRAIT], or text tables, as TRAIT=FILE")
    add_gwas_options(s)
    s.set_defaults(run=_sumstats)
    for step in (f, s):
        core_cli.add_run_options(step)
    return parser


def add_model_options(parser: argparse.ArgumentParser) -> None:
    """The options of the fit."""
    parser.add_argument("--model", metavar="PREFIX", help="the genetic covariance matrix: the --out of summit fit --matrix --write-model, or its "
                                                          "file OUT.model.npz. Without it, --sumstats and --ldscores")
    parser.add_argument("--factors", metavar="N", help="number of factors, all traits on every one (exploratory); a range such as 1-4 compares the numbers")
    parser.add_argument("--factor", action="append", metavar="NAME=TRAIT,...", help="a factor and the traits that load on it; repeat for more factors")
    parser.add_argument("--same", action="append", metavar="TRAIT,TRAIT",
                        help="two traits that share more than the factors, such as two measures of one thing; repeat for more pairs")
    parser.add_argument("--uncorrelated", action="store_true", help="the factors of --factor have no genetic correlation")


def add_gwas_options(parser: argparse.ArgumentParser) -> None:
    """The options of the association statistics besides those of the traits."""
    parser.add_argument("--model", metavar="PREFIX", help="the factor model: the --out of summit fit factor. With --adjust, the genetic covariance "
                                                          "matrix: the --out of summit fit --matrix --write-model")
    parser.add_argument("--adjust", metavar="NAME=TRAIT,OTHER,...", help="the genetic part of TRAIT that the other traits do not explain, in place "
                                                                         "of factors")
    parser.add_argument("--leave-out", action="append", metavar="TRAIT", help="do not use the statistics of this trait; the factor stays the same")
    parser.add_argument("--keep-ambiguous", action="store_true",
                        help="with statistics from several files, use A/T and C/G variants as their alleles are listed (they are left out by default, "
                             "because the alleles do not show the strand)")
    parser.add_argument("--text", action="store_true", help="also write one text table per factor")


def _fit(args) -> int:
    from ..core import runtime
    from .fit import run_fit
    if not (args.model and args.out):
        raise core_cli.CommandError("summit fit factor needs the genetic covariance matrix (--model, or --sumstats and --ldscores) and --out")
    if bool(args.factors) == bool(args.factor):
        raise core_cli.CommandError("give --factors N for factors on which every trait loads, or --factor NAME=TRAIT,... for each factor of your own")
    if args.uncorrelated and not args.factor:
        raise core_cli.CommandError("--uncorrelated goes with --factor")
    runtime.configure_threads(1)                     # the matrices are small, and more threads slow the fits down
    core_cli.output_parent_ok(args.out)
    run_fit(args)
    return 0


def _sumstats(args) -> int:
    from ..core import runtime
    from .gwas import run_gwas
    if not (args.sumstats and args.out and args.model):
        raise core_cli.CommandError("summit sumstats factor needs --sumstats, --out and --model, the --out of summit fit factor")
    if args.adjust and args.leave_out:
        raise core_cli.CommandError("--leave-out goes with the factors of a model, not with --adjust")
    runtime.configure_threads(args.threads)
    core_cli.output_parent_ok(args.out)
    run_gwas(args)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    args.argv = ["factor", *argv]
    from ..commands.sumstats import USER_ERRORS
    from ..core.model import ModelError
    from ..finemap.statistics import RegionError
    from .model import FactorError
    try:
        return args.run(args)
    except (*USER_ERRORS, FactorError, ModelError, RegionError) as error:
        print(f"summit factor {args.step}: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
