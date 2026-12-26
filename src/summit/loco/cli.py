"""Command line of the whole-genome predictor (`summit loco ...`), which summit pgs loco runs.

  summit pgs loco --geno PREFIX --pheno FILE [--covar FILE] --out PREFIX

Fits every trait on all variants at once and writes PREFIX.loco/: for every person, trait and chromosome, what the variants of
that chromosome predict, without the person's own trait value. Then

  summit sumstats --geno ... --pheno ... --covar ... --loco PREFIX --out ...

tests the variants of each chromosome on the traits less what the other chromosomes predict, which gives more power. The
genotypes here can be fewer than those tested, such as the variants of an array for tests of imputed or sequenced ones.
PREFIX.loco/ holds values for individual people.

With --pairs FILE, a table of the related people, no one's prediction uses the trait values of the person's relatives. The tests
need this when relatives are analysed together. summit sumstats --loco PREFIX then takes the pairs from PREFIX.loco/.
"""
from __future__ import annotations

import argparse
import sys
from typing import Sequence

from ..core import cli as core_cli
from ..core.devices import DEVICE_HELP, device_name, resolve_devices


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="summit pgs loco", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    core_cli.add_cohort_options(parser)
    parser.add_argument("--variants", metavar="FILE", help="IDs of the variants to use, one per line (default: every variant)")
    parser.add_argument("--pairs", metavar="FILE|auto", help="related people, as in summit sumstats (a table, or auto to find them in the "
                                                             "genotypes): leave them out of each other's predictions")
    tuning = parser.add_argument_group("tuning")
    tuning.add_argument("--device", type=device_name, default="cpu", help=DEVICE_HELP)
    tuning.add_argument("--passes", type=int, default=12, help="most passes over the genotypes (default 12; fits stop earlier "
                                                               "when the prediction error no longer falls)")
    tuning.add_argument("--block", type=int, default=1000, help="variants updated together (default 1000)")
    tuning.add_argument("--seed", type=int, default=1, help="of the random signs that measure each person's own share")
    core_cli.add_run_options(parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    from ..commands.sumstats import USER_ERRORS

    try:
        return _run(args, ["loco", *argv])
    except USER_ERRORS as error:
        print(f"summit pgs loco: error: {error}", file=sys.stderr)
        return 2


def _run(args, argv) -> int:
    from ..core import runtime
    from ..core.tables import DEFAULT_MISSING

    lost = [flag for flag, value in (("--geno", args.geno), ("--pheno", args.pheno), ("--out", args.out)) if not value]
    if lost:
        raise core_cli.CommandError(f"summit pgs loco needs {', '.join(lost)}")
    if args.passes < 1 or args.block < 2:
        raise core_cli.CommandError("--passes must be at least 1 and --block at least 2")
    devices = resolve_devices(args.device)
    runtime.configure_threads(args.threads)
    from .fit import Options
    from ..core.kinship import given
    from .run import run_loco

    core_cli.output_parent_ok(args.out)
    pairs = given(args.pairs, args.geno, args.out, threads=args.threads, overwrite=args.overwrite, quiet=args.quiet)
    run_loco(geno=args.geno, pheno=args.pheno, out=args.out, traits=core_cli.split_list(args.trait), covar=args.covar,
             covariates=core_cli.split_list(args.covariates), categorical=core_cli.split_list(args.categorical) or (),
             keep=args.keep, variants=args.variants, pairs=pairs, overwrite=args.overwrite,
             options=Options(block=args.block, passes=args.passes, seed=args.seed, device=devices[0] if devices else "cpu"),
             missing=DEFAULT_MISSING if args.missing_values is None else tuple(args.missing_values.split(",")),
             memory_gib=args.memory_gib, argv=argv[1:], quiet=args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
