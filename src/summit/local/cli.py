"""The commands of the regional analysis: summit local matrix (summit ldmatrix local) and summit local fit (summit fit local)."""
from __future__ import annotations

import argparse
import sys
from typing import Sequence

from ..core import cli as core_cli
from ..core.devices import DEVICE_HELP, DeviceError, device_name

REGIONS = dict(metavar="FILE", help="regions with columns CHR, START and END (default: cut every chromosome where the LD across "
                                    "the cut is small)")
SIZE = dict(type=float, default=1.0, metavar="MB", help="typical length of a region when --regions is not given (default 1)")
PART = dict(metavar="K/N", help="write the K-th of N ranges of the regions; the parts share one output")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="summit local", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    m = steps.add_parser("matrix", help="the LD of every region of the genome")
    core_cli.add_cohort_options(m)
    m.add_argument("--regions", **REGIONS)
    m.add_argument("--region-size", **SIZE)
    m.add_argument("--regions-only", action="store_true", help="only cut the chromosomes: write OUT.ldregions/regions.tsv")
    m.add_argument("--part", **PART)
    m.add_argument("--device", type=device_name, default="cpu", help=DEVICE_HELP)
    m.set_defaults(run=_matrix)
    f = steps.add_parser("fit", help="local heritability and genetic correlation of traits")
    f.add_argument("--ld", metavar="PREFIX", help="the regions: the --out of summit ldmatrix local")
    f.add_argument("--sumstats", nargs="+", default=[], metavar="FILE",
                   help="summary statistics: summit sumstats outputs, as PREFIX.sumstats[:TRAIT], or text tables with one trait each")
    f.add_argument("--trait", action="append", metavar="NAME", help="trait(s); repeat or separate with commas (default: all)")
    f.add_argument("--reference-ld", action="store_true", help="the LD comes from other people than --sumstats (by default those of --sumstats are among them)")
    f.add_argument("--keep-ambiguous", action="store_true",
                   help="with --reference-ld, use A/T and C/G variants as their alleles are listed. They are left out by default, because the "
                        "alleles do not show the strand; keep them when both files are on the same strand")
    f.add_argument("--fitted-noise", action="store_true",
                   help="use the noise variance of each trait that the fit learns from the genome, where it is above 1, in the local estimates. By "
                        "default it is 1, which holds for a linear regression in unrelated people; --reference-ld implies this option")
    f.add_argument("--device", type=device_name, default="cpu", help=DEVICE_HELP)
    f.set_defaults(run=_fit)
    for step in (m, f):
        core_cli.add_run_options(step)
    return parser


def _matrix(args) -> int:
    from ..core import runtime
    if not (args.geno and args.out):
        raise core_cli.CommandError("summit ldmatrix local needs --geno and --out")
    if args.pheno or args.trait:
        raise core_cli.CommandError("the LD of the regions does not depend on traits; give summit sumstats --pheno, and the "
                                    "people of that run here with --keep")
    if not 0.05 <= args.region_size <= 20:
        raise core_cli.CommandError("--region-size is in megabases, from 0.05 to 20")
    runtime.configure_threads(args.threads)
    from .build import run_matrix
    core_cli.output_parent_ok(args.out)
    run_matrix(args)
    return 0


def _fit(args) -> int:
    from ..core import runtime
    if not (args.ld and args.sumstats and args.out):
        raise core_cli.CommandError("summit fit local needs --ld, --sumstats and --out")
    runtime.configure_threads(args.threads)
    from ..finemap.statistics import RegionError
    from .fit import run_fit
    core_cli.output_parent_ok(args.out)
    try:
        run_fit(args)
    except RegionError as error:
        raise core_cli.CommandError(str(error)) from None
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    args.argv = ["local", *argv]
    from ..commands.sumstats import USER_ERRORS
    from .reference import ReferenceError
    try:
        return args.run(args)
    except (*USER_ERRORS, DeviceError, ReferenceError) as error:
        print(f"summit local {args.step}: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
