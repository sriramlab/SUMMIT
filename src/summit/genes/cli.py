"""Command line of the rare-variant steps (`summit genes ...`), which summit sumstats genes and summit fit genes run.

  summit genes sumstats --geno PREFIX --pheno FILE --annotations FILE [--masks FILE] [--max-af 0.01,0.001] --out PREFIX
      PREFIX.genes/: burden tests and sums over pairs of carriers for every gene, mask and limit of the frequency
  summit genes fit --sumstats PREFIX.genes [...] [--trait NAME[,NAME]] [--mask NAME[,NAME]] --out PREFIX
      PREFIX.results.tsv: the share of each trait's variance that the burdens explain; with --matrix PREFIX.rg.tsv: the
      correlation of the genes' effects on every pair of traits
"""
from __future__ import annotations

import argparse
import sys
from typing import Sequence

from ..core import cli as core_cli

ANNOTATIONS = dict(metavar="FILE", help="variant, gene and class of each rare variant, without header, as for regenie "
                                        "--anno-file")
MASKS = dict(metavar="FILE", help="masks, one per line: NAME CLASS,CLASS, as for regenie --mask-def (default: each class by "
                                  "itself)")
MAX_AF = dict(action="append", metavar="LIST", help="largest minor-allele frequencies of the sets, comma-separated (default "
                                                    "0.01,0.001)")
RESULTS, MATRIX = ".results.tsv", ".rg.tsv"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="summit genes", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    s = steps.add_parser("sumstats", help="burden tests and pair sums of genes")
    core_cli.add_cohort_options(s)
    s.add_argument("--annotations", required=True, **ANNOTATIONS)
    s.add_argument("--masks", **MASKS)
    s.add_argument("--max-af", **MAX_AF)
    s.add_argument("--pairs", metavar="FILE|auto", help="related people, as in summit sumstats")
    s.add_argument("--binary", action="store_true", help="also a logistic score test of the traits coded 0/1")
    s.add_argument("--firth", choices=("exact", "approx", "off"), default="exact", help="as in summit sumstats")
    s.add_argument("--firth-threshold", type=float, default=1e-4, metavar="P", help="as in summit sumstats")
    s.add_argument("--no-spa", action="store_true", help="normal P values only, no saddlepoint")
    s.add_argument("--min-mac", type=int, default=5, help="fewest minor alleles of a set tested in a 0/1 trait (default 5)")
    s.add_argument("--text", action="store_true", help="also write one table per trait")
    s.set_defaults(run=_sumstats)
    f = steps.add_parser("fit", help="variance explained by the burdens of rare variants")
    f.add_argument("--sumstats", nargs="+", required=True, metavar="PREFIX",
                   help="output(s) of summit sumstats genes, such as one per chromosome ('@' stands for the chromosome number)")
    f.add_argument("--trait", action="append", metavar="NAME", help="trait(s) (default: every trait)")
    f.add_argument("--mask", action="append", metavar="NAME", help="mask(s) (default: every mask)")
    f.add_argument("--max-af", **dict(MAX_AF, help="limit(s) of the frequency among those of --sumstats (default: 0.001, or the "
                                                   "largest below it)"))
    f.add_argument("--matrix", action="store_true", help="also the genetic correlation of every pair of traits (OUT.rg.tsv)")
    f.add_argument("--write-model", action="store_true", help="also the model file OUT.model.npz")
    f.set_defaults(run=_fit)
    for step in (s, f):
        core_cli.add_run_options(step)
    return parser


def _limits(values) -> list[float] | None:
    if values is None:
        return None
    try:
        out = [float(x) for x in core_cli.split_list(values)]
    except ValueError:
        out = []
    if not out or not all(0 < x <= 0.5 for x in out):
        raise core_cli.CommandError("--max-af takes frequencies above 0 and up to 0.5, separated by commas")
    return sorted(set(out), reverse=True)


def _sumstats(args) -> int:
    from ..core import runtime
    from ..core.tables import DEFAULT_MISSING
    from ..gwas.engine import Options

    missing = [flag for flag, value in (("--geno", args.geno), ("--pheno", args.pheno), ("--out", args.out)) if not value]
    if missing:
        raise core_cli.CommandError(f"summit sumstats genes needs {', '.join(missing)}")
    limits = _limits(args.max_af)
    threads = runtime.configure_threads(args.threads)
    from ..core.kinship import given
    from .run import run_genes

    options = Options(threads=threads, min_mac=args.min_mac, spa=not args.no_spa,
                      firth_threshold=0.0 if args.firth == "off" else args.firth_threshold,
                      firth="approx" if args.firth == "approx" else "exact")
    core_cli.output_parent_ok(args.out)
    pairs = given(args.pairs, args.geno, args.out, threads=threads, overwrite=args.overwrite, quiet=args.quiet)
    run_genes(geno=args.geno, pheno=args.pheno, out=args.out, annotations=args.annotations, masks=args.masks,
              **({"max_af": limits} if limits else {}), traits=core_cli.split_list(args.trait), covar=args.covar,
              covariates=core_cli.split_list(args.covariates), categorical=core_cli.split_list(args.categorical) or (),
              keep=args.keep, binary=args.binary, relatives=pairs, options=options, text=args.text, overwrite=args.overwrite,
              missing=DEFAULT_MISSING if args.missing_values is None else tuple(args.missing_values.split(",")),
              keywords=("binary", "genes") if args.binary else ("genes",), argv=args.argv, quiet=args.quiet)
    return 0


def _fit(args) -> int:
    from ..core import runtime

    if not args.out:
        raise core_cli.CommandError("summit fit genes needs --out")
    limits = _limits(args.max_af)
    runtime.configure_threads(args.threads)
    from .fit import run_fit

    core_cli.output_parent_ok(args.out)
    run_fit(args.sumstats, args.out, masks=core_cli.split_list(args.mask), max_af=limits,
            traits=core_cli.split_list(args.trait), matrix=args.matrix, write_model=args.write_model, argv=args.argv, quiet=args.quiet)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    args.argv = ["genes", *argv]
    from ..commands.sumstats import USER_ERRORS

    try:
        return args.run(args)
    except USER_ERRORS as error:
        print(f"summit genes {args.step}: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
