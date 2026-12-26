"""summit ldmatrix: the LD matrix of a region from the genotypes of the GWAS, with the statistics of the same people."""
from __future__ import annotations

import argparse
import os
import sys
from typing import Sequence

from ..core import cli as core_cli
from ..core.artifacts import DEFAULT_MIN_COUNT
from ..core.devices import DEVICE_HELP, DeviceError, device_name
from ..core.genotype import GenotypeError
from ..core.tables import TableError
from . import registry

USER_ERRORS = (core_cli.CommandError, FileExistsError, FileNotFoundError, TableError, GenotypeError, DeviceError)

DESCRIPTION = """\
The correlation matrix of the variants of a region among the people of a GWAS, for fine-mapping. Covariates are taken out
of the genotypes and a missing call counts as the mean of the called ones, as in the regression of a GWAS. With --pheno
the association statistics of the same people are written beside the matrix. summit finemap reads both.

Every trait asked for shares one matrix, so the people are those with all of the traits and covariates. Run traits that
were measured in different people one at a time.

Every variant that varies among these people is kept. The rows of a variant with a few carriers can describe those
people, so run summit report OUT.matrix.json --release-check before sharing the outputs:
  OUT.ld.npz        the matrix (R, single precision) and the variant names (snps)
  OUT.snps.tsv      the variants, with counted allele, frequency and minor-allele count
  OUT.z.tsv         BETA, SE, Z and N of every trait and variant (with --pheno)
  OUT.matrix.json   the region, the number of people and what was left out

The keyword admixed instead composes the matrix of an admixed sample from reference panels, without its genotypes; see
summit ldmatrix admixed --help.

examples:
  summit ldmatrix --geno data/chr6 --region 6:25000000-27000000 --pheno pheno.tsv --trait ldl --covar covar.tsv \\
      --out fm/region1
  summit ldmatrix admixed --ref ref/afr_eur --params ld/cohort.admixed_ld.json --region 6:25000000-27000000 --out fm/r1
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="summit ldmatrix", description=DESCRIPTION, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    core_cli.add_cohort_options(parser)
    region = parser.add_argument_group("region")
    region.add_argument("--region", metavar="CHR:START-END", help="base pairs, both ends included")
    region.add_argument("--min-mac", type=int, default=1, metavar="N",
                        help="leave out variants with a minor-allele count below N (default: keep every variant that varies)")
    region.add_argument("--pairs", metavar="FILE|auto", help="related people, as in summit sumstats: allow for them in the "
                                                        "statistics of --pheno")
    region.add_argument("--device", type=device_name, default="cpu", help=DEVICE_HELP)
    core_cli.add_run_options(parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and not argv[0].startswith("-"):         # a keyword: composed matrices
        from .translate import main as translate_main
        return translate_main("ldmatrix", argv)
    parser = build_parser()
    try:
        _, args = registry.parse(parser, "ldmatrix", argv)
        missing = [f"--{name}" for name in ("geno", "region", "out") if not getattr(args, name)]
        if missing:
            raise core_cli.CommandError(f"summit ldmatrix needs {', '.join(missing)}")
        if args.min_mac < 1:
            raise core_cli.CommandError("--min-mac must be 1 or more")
        if args.dump_spec:
            core_cli.write_spec(args.dump_spec, "ldmatrix", [], core_cli.spec_options(args))
        return _run(args, argv)
    except USER_ERRORS as error:
        print(f"summit ldmatrix: error: {error}", file=sys.stderr)
        return 2


def _run(args, argv) -> int:
    from ..core import runtime

    runtime.configure_threads(args.threads)

    import numpy as np

    from ..core import io as core_io
    from ..core.cohort import read_cohort, use_people_with_every_trait
    from ..core.devices import resolve_devices
    from ..core.genotype import read_samples, read_variants, resolve_genotypes
    from ..core.kinship import given
    from ..core.log import RunLog
    from ..core.relatives import read_relatives
    from ..core.tables import DEFAULT_MISSING
    from ..finemap import matrix

    chromosome, first, last = matrix.parse_region(args.region)
    bim = read_variants(resolve_genotypes(args.geno, "summit ldmatrix"))
    here = np.flatnonzero((bim.CHR == chromosome) & bim.POS.between(first, last))
    if here.size < 2:
        raise core_cli.CommandError(f"--geno has {here.size} variant(s) in {args.region}; give two or more")
    if np.any(np.diff(bim.POS.to_numpy()[here]) < 0):
        raise core_cli.CommandError("the variants of the region are not in order of position")
    memory = runtime.memory_budget(args.memory_gib)
    needed = 4 * here.size ** 2 + 24 * len(bim)
    if needed > memory:
        raise core_cli.CommandError(f"{here.size} variants need {core_cli.human_bytes(needed)} for the matrix and "
                                    f"{core_cli.human_bytes(memory)} are available; give a narrower region")
    if args.dry_run:
        core_cli.print_plan([f"summit ldmatrix: {here.size} variants in {args.region} of {args.geno}",
                             f"  matrix {core_cli.human_bytes(4 * here.size ** 2)}, on {args.device}",
                             f"  writes {args.out}.ld.npz, .snps.tsv, .matrix.json" + (" and .z.tsv" if args.pheno else "")])
        return 0
    if os.path.exists(args.out + ".ld.npz") and not args.overwrite:
        raise FileExistsError(f"{args.out}.ld.npz already exists; pass --overwrite to replace it")
    core_cli.output_parent_ok(args.out)
    if args.pairs and not args.pheno:
        raise core_cli.CommandError("--pairs is for the statistics of --pheno; the matrix does not depend on it")
    devices = resolve_devices(args.device)
    pairs = given(args.pairs, args.geno, args.out, threads=args.threads, overwrite=args.overwrite, quiet=args.quiet)
    with RunLog(args.out, command="ldmatrix", argv=["ldmatrix", *argv], quiet=args.quiet) as log:
        cohort = read_cohort(args.geno, args.pheno, core_cli.split_list(args.trait), args.covar,
                             core_cli.split_list(args.covariates), core_cli.split_list(args.categorical) or (), args.keep,
                             DEFAULT_MISSING if args.missing_values is None else tuple(args.missing_values.split(",")),
                             log, "summit ldmatrix")
        use_people_with_every_trait(cohort, log)
        relatives = read_relatives(pairs, *read_samples(cohort.files), log=log) if pairs else None
        ld = matrix.region_ld(cohort, here, device=devices[0] if devices else "cpu", min_mac=args.min_mac, relatives=relatives,
                              log=log)
        for why, count in ld.left_out.items():
            log.info(f"{count} variant(s) left out: {why}")
        few = int((ld.variants.MAC < DEFAULT_MIN_COUNT).sum())
        if few:
            log.info(f"{few} variant(s) have a minor-allele count below {DEFAULT_MIN_COUNT}. Their rows can describe single "
                     "people, so run summit report --release-check before sharing the files")
        header = core_io.make_header("ldmatrix", 1, command="ldmatrix", content=core_io.SHAREABLE, region=args.region)
        for path in matrix.write_region(args.out, ld, header=header):
            log.info(f"wrote {path}")
        log.info(f"{len(ld.variants)} variants, {ld.people} people, {ld.covariate_columns} covariate columns including the "
                 "intercept")
    return 0
