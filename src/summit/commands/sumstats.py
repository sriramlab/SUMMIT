"""summit sumstats: summary statistics of many traits from genotypes, in one pass over the genotype file."""
from __future__ import annotations

import argparse
import os
import sys
from typing import Sequence

from ..core import cli as core_cli
from . import registry
from ..core.devices import DEVICE_HELP, DeviceError, device_name, resolve_devices
from ..core.genotype import GenotypeError
from ..core.tables import TableError
from ..gwas.null import SeparationError
from ..gwas.parts import PartError

# errors whose messages are written for users (they name files, columns and counts, never values)
USER_ERRORS = (core_cli.CommandError, FileExistsError, FileNotFoundError, TableError, GenotypeError, SeparationError,
               PartError, DeviceError, MemoryError)

NATIVE = ("binary", "survival")          # the keywords that this command computes itself

DESCRIPTION = """\
Association statistics of every trait in a phenotype table, from PLINK 1 genotype files (or the hard calls of PLINK 2
files), in one pass over the genotypes. Each trait keeps its own missing values and its own covariates (a covariate
that is constant among the people who have the trait is left out for that trait).

Linear regression gives the same estimates as plink2 --glm: missing genotype calls are left out variant by variant.
With the keyword binary, traits coded 0/1 (or PLINK's 1 = control, 2 = case) also get a logistic score test, with
saddlepoint P values when the normal P value is below 0.05 and Firth-penalized odds ratios when it is below 1e-4.
The linear estimates of a 0/1 trait are kept as well, since heritability and genetic correlation are estimated from
them.

With the keyword survival, every column NAME of the phenotype table that has a column NAME_time is an event-time trait.
NAME is 1 for an event and 0 for none, NAME_time is the time of the event or the end of follow-up, and the optional
NAME_entry is the time from which the person was followed. Each variant gets the score test of the Cox model, and
`summit fit survival` estimates the heritability of the event times.

With --loco, each variant is also tested on the trait less what the variants of the other chromosomes predict
(summit pgs loco), which leaves less noise and so gives more power. These results go to PREFIX.loco.sumstats/, to report
associations from. PREFIX.sumstats/ keeps the least-squares statistics, from which heritability and genetic correlation
are estimated.

The output PREFIX.sumstats/ holds aggregate statistics only. `summit report PREFIX.sumstats` describes it, and
--text writes one table per trait.

Large genotype files can be split into parts, one cluster task each: --part K/N computes the K-th of N contiguous
ranges of the variants and writes PREFIX.part-K-of-N.sumstats; --merge then checks that all N parts are present and
were made from the same inputs and options, and joins them into PREFIX.sumstats, the same arrays as one run.

examples:
  summit sumstats --geno data/chr1-22 --pheno pheno.tsv --covar covar.tsv --out out/gwas
  summit sumstats binary --geno data/chr1-22 --pheno diseases.tsv --covar covar.tsv --out out/diseases --text
  summit sumstats survival --geno data/chr1-22 --pheno events.tsv --covar covar.tsv --out out/events
  summit sumstats --geno data/chr1-22 --pheno pheno.tsv --covar covar.tsv --out out/gwas --part 3/10
  summit sumstats --merge --out out/gwas
  summit sumstats --geno data/chr1-22 --pheno pheno.tsv --covar covar.tsv --loco out/pred --out out/gwas
"""


def build_parser(show_all: bool = False) -> argparse.ArgumentParser:
    hidden = (lambda text: text) if show_all else (lambda text: argparse.SUPPRESS)
    others = [words[0] for _, words in registry.routes("sumstats") if len(words) == 1 and words[0] not in NATIVE]
    parser = argparse.ArgumentParser(
        prog="summit sumstats [binary] [survival]", description=DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"--help-all lists every option. The keywords {', '.join(others[:-1])} and {others[-1]} make other kinds of "
               "summary statistics; see summit sumstats KEYWORD --help.")
    core_cli.add_cohort_options(parser, hidden)
    parser.add_argument("--loco", metavar="PREFIX",
                        help="the predictors written by summit pgs loco: also test each chromosome on the traits less what the "
                             "other chromosomes predict, for more power, and write PREFIX.loco.sumstats/ with those results "
                             "and the score tests of binary traits")
    parser.add_argument("--pairs", metavar="FILE|auto",
                        help="related people: a table of them (IID1 IID2 and KINSHIP or RELATEDNESS, as KING and plink2 "
                             "--make-king-table write it), or auto to find them in the genotypes and write that table "
                             "(OUT.relatives.tsv). They stay in the analysis, with statistics that allow for them, and summit fit "
                             "then leaves these pairs out of heritability and genetic correlation by itself")
    model = parser.add_argument_group("binary traits (keyword binary)")
    model.add_argument("--firth", choices=("exact", "approx", "off"), default="exact",
                       help="Firth estimates refit all covariates (exact, default) or hold them at the null fit "
                            "(approx, faster)")
    model.add_argument("--firth-threshold", type=float, default=1e-4, metavar="P",
                       help="P value below which Firth estimates are computed (default 1e-4)")
    model.add_argument("--no-spa", action="store_true", help=hidden("normal P values only, no saddlepoint"))
    model.add_argument("--min-mac", type=int, default=5,
                       help=hidden("smallest minor-allele count tested in a binary or event-time trait (default 5)"))
    events = parser.add_argument_group("event times (keyword survival)")
    events.add_argument("--strata", action="append", metavar="NAME",
                        help="covariate(s) whose levels have their own baseline hazard, such as sex (default: one baseline)")
    events.add_argument("--risk-groups", type=int, default=None, metavar="K",
                        help="the null model has its own baseline hazard for each of K groups of people by the fitted "
                             "effect of their covariates, as many as the events allow (default 10; 1: one baseline)")
    events.add_argument("--ties", choices=("efron", "breslow"), default=None,
                        help=hidden("how tied event times enter the null Cox model (default efron, as R's coxph)"))
    output = parser.add_argument_group("output")
    output.add_argument("--text", action="store_true", help="also write one table per trait (zstd- or gzip-compressed)")
    output.add_argument("--part", metavar="K/N",
                        help="compute the K-th of N contiguous ranges of the variants (.bim order) and write "
                             "OUT.part-K-of-N.sumstats; run every K, then --merge")
    output.add_argument("--merge", action="store_true",
                        help="join OUT.part-K-of-N.sumstats into OUT.sumstats once all N parts are present; give "
                             "--out only")
    tuning = parser.add_argument_group("numerics")
    tuning.add_argument("--device", type=device_name, default="cpu", help=DEVICE_HELP)
    tuning.add_argument("--precision", choices=("single", "double"), default="single",
                        help=hidden("precision of the genotype products (default single; sums are always in double)"))
    tuning.add_argument("--vif", type=float, default=50.0,
                        help=hidden("largest variance inflation of a variant by the covariates before it is skipped"))
    tuning.add_argument("--block", type=int, default=None,
                        help=hidden("variants per block (default: from the memory available, at most 2048 on the CPU)"))
    tuning.add_argument("--sparse-maf", type=float, default=0.2,
                        help=hidden("variants below this minor-allele frequency use the carrier lists"))
    tuning.add_argument("--anchor-min", type=int, default=512,
                        help=hidden("people needed for a missingness pattern to share products"))
    core_cli.add_run_options(parser)
    parser.add_argument("--help-all", action="store_true", help=argparse.SUPPRESS)
    return parser


_DATA_OPTIONS = (("--geno", "geno"), ("--pheno", "pheno"), ("--trait", "trait"), ("--covar", "covar"),
                 ("--covariates", "covariates"), ("--categorical", "categorical"), ("--keep", "keep"),
                 ("--missing-values", "missing_values"), ("--part", "part"), ("--loco", "loco"),
                 ("--pairs", "pairs"))


def _merge(keywords, args, argv) -> int:
    """summit sumstats --merge --out OUT: join the parts of OUT."""
    from ..gwas import parts

    given = [flag for flag, dest in _DATA_OPTIONS if getattr(args, dest) is not None]
    if given:
        raise core_cli.CommandError(f"--merge reads the parts of --out only; leave out {', '.join(given)}")
    if not args.out:
        raise core_cli.CommandError("summit sumstats --merge needs --out (the --out given to the parts)")
    if args.dry_run:
        found = parts.find_parts(args.out)
        lines = [f"summit sumstats --merge: join the parts of {args.out}"]
        if not found:
            lines.append(f"  no parts {args.out}.part-K-of-N.sumstats found")
        for n, by_k in sorted(found.items()):
            absent = [k for k in range(1, n + 1) if k not in by_k]
            lines.append(f"  split into {n}: {len(by_k)} part(s) present"
                         + (f", missing K = {', '.join(map(str, absent[:20]))}{' ...' if len(absent) > 20 else ''}"
                            if absent else ""))
        lines += [f"  write {parts.bundle_mod.bundle_path(prefix)}/" for prefix in parts.outputs(args.out)]
        core_cli.print_plan(lines)
        return 0
    if args.dump_spec:
        core_cli.write_spec(args.dump_spec, "sumstats", keywords, core_cli.spec_options(args))
    core_cli.output_parent_ok(args.out)
    for prefix in parts.outputs(args.out):
        parts.merge_parts(prefix, overwrite=args.overwrite, keywords=keywords or None, text=args.text,
                          argv=["sumstats", *argv], quiet=args.quiet)
    return 0


def _plan(keywords, args, state, note) -> list[str]:
    from ..core import genotype as core_genotype

    files = core_genotype.resolve_genotypes(args.geno, "summit sumstats")
    n, m = core_genotype.dimensions(files)
    data = core_genotype.data_files(files)
    pheno_cols = core_cli.table_columns(args.pheno)
    ids = 2 if pheno_cols[:2] and pheno_cols[0].lstrip("#") == "FID" else 1
    traits = core_cli.split_list(args.trait) or pheno_cols[ids:]
    absent = [t for t in traits if t not in pheno_cols]
    if absent:
        raise core_cli.CommandError(f"--pheno {args.pheno}: no column named {', '.join(map(repr, absent))}")
    timed = {}
    if "survival" in keywords:
        from ..gwas.setup import companion_columns

        families = {"survival": True}
        own = companion_columns(args.pheno, core_cli.split_list(args.trait), families)[1]
        timed = {name: [c for c, (of, _) in own.items() if of == name] for name in families["survival"]}
        traits = [t for t in traits if t not in own]
    covs = []
    if args.covar:
        cols = core_cli.table_columns(args.covar)
        cid = 2 if cols and cols[0].lstrip("#") == "FID" else 1
        covs = core_cli.split_list(args.covariates) or cols[cid:]
    from ..core.runtime import allowed_cpus, memory_budget
    from ..gwas.run import choose_block

    memory = memory_budget(args.memory_gib)
    devices = resolve_devices(args.device)
    block = args.block if devices else choose_block(n, memory, args.block)
    P = len(traits) + 3 * len(timed)                               # an event time has linear statistics of its thirds too
    T = len(traits) - len(timed) if "binary" in keywords else 0
    k = len(covs)
    setup_bytes = 8 * n * (3 * P + 2 * (k + 1) + (T + len(timed)) * (k + 6))
    block_bytes = 0 if devices else 4 * n * block * 1.25
    out_bytes = m * (P * 16 + (T + len(timed)) * 20)
    threads = args.threads or len(allowed_cpus())
    words = " ".join(keywords) if keywords else "(no keyword)"
    lines = [
        f"summit sumstats {words}: {state} ({note})",
        "inputs",
        f"  genotypes   {data[0] if len(data) == 1 else args.geno}: {n} samples, {m} variants "
        f"({core_cli.human_bytes(sum(map(os.path.getsize, data)))}{'' if len(data) == 1 else f' in {len(data)} files'})",
        f"  phenotypes  {args.pheno}: {len(traits)} trait(s): {', '.join(traits[:8])}{' ...' if len(traits) > 8 else ''}",
        f"  covariates  {args.covar}: {k} column(s)" if args.covar else "  covariates  none (intercept only)",
    ]
    if timed:
        lines.insert(-1, f"  event times {', '.join(f'{name} ({chr(44).join(columns)})' for name, columns in list(timed.items())[:8])}"
                         f"{' ...' if len(timed) > 8 else ''}")
    if args.keep:
        lines.append(f"  keep        {args.keep}: {core_cli.count_lines(args.keep)} line(s)")
    if args.pairs:
        lines.append(f"  relatives   found in the genotypes first, and written to {args.out}.relatives.tsv" if args.pairs == "auto" else
                     f"  relatives   {args.pairs}: {core_cli.count_lines(args.pairs) - 1} pair(s) listed")
    if args.loco:
        from ..core.loco import LocoStore

        store = LocoStore(args.loco)
        lost = [t for t in traits if t not in store.traits]
        if lost:
            raise core_cli.CommandError(f"--loco {store.path}: no predictor of {', '.join(map(repr, lost[:5]))}")
        lines.append(f"  predictors  {store.path}: {len(store.chromosomes)} chromosome(s), {len(store.traits)} trait(s)")
        out_bytes *= 2
    output = f"{args.out}.sumstats"
    if args.part:
        from ..gwas import parts

        k, n_parts = parts.parse_part(args.part)
        first, stop = parts.part_range(m, k, n_parts)
        output = parts.part_prefix(args.out, k, n_parts) + ".sumstats"
        out_bytes = out_bytes * (stop - first) / max(m, 1)
        lines.append(f"  part        {k} of {n_parts}: variants {first + 1} to {stop} of {m}")
    lines += [
        "steps",
        "  1. read the tables; per trait, the people with the trait and every covariate, and the covariates kept"
        + ("; null logistic fits of the traits coded 0/1" if T else "") + ("; null Cox models of the event times" if timed else ""),
        "  2. one pass over the genotypes in blocks of " + (f"{block} variants" if block else "as many variants as fit")
        + f" on {', '.join(devices) if devices else f'{threads} thread(s)'}: least squares for every trait"
        + ("; score tests, saddlepoint P values and Firth fits for the binary traits" if T else "")
        + ("; score tests of the Cox model with saddlepoint P values for the event times" if timed else "")
        + (f" (the last two on {threads} thread(s))" if T and devices else ""),
        f"  3. write {output}/ " + ("and the same with .loco before .sumstats " if args.loco else "") + f"(about {core_cli.human_bytes(out_bytes)})" + (" and text tables" if args.text else ""),
        "resources",
        f"  memory about {core_cli.human_bytes(setup_bytes + block_bytes)} of {core_cli.human_bytes(memory)} available; "
        f"{threads} thread(s)",
    ]
    return lines


def main(argv: Sequence[str] | None = None, record_keywords: Sequence[str] | None = None,
         made_by: dict | None = None) -> int:
    """``record_keywords``: the keywords written to the output header when another command runs this one as a step
    (summit sumstats quantile runs it on the rank functions); ``made_by``: the aggregate record of the step that made the
    traits, kept in the manifest."""
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        words, _ = registry.split_keywords(argv)
    except core_cli.CommandError:
        words = []
    if any(w not in NATIVE for w in words):
        from .translate import main as translate_main
        return translate_main("sumstats", argv)
    if "--help-all" in argv:
        build_parser(show_all=True).print_help()
        return 0
    parser = build_parser()
    try:
        keywords, args = registry.parse(parser, "sumstats", argv)
        keywords = list(registry.canonical("sumstats", keywords))              # the order of the keywords has no meaning
        unknown = [w for w in keywords if w not in NATIVE]
        state, note = registry.status("sumstats", keywords)
        if state == core_cli.REFUSED or unknown:
            raise core_cli.CommandError(
                f"summit sumstats {' '.join(keywords)}: not available yet from genotypes; this version computes "
                "summary statistics with no keyword or with binary or survival")
        if args.merge:
            return _merge(keywords, args, argv)
        missing = [name for name, value in (("--geno", args.geno), ("--pheno", args.pheno), ("--out", args.out))
                   if not value]
        if missing:
            raise core_cli.CommandError(f"summit sumstats needs {', '.join(missing)}")
        _survival(keywords, args)                                              # its options, before anything is written
        if args.dump_spec:
            core_cli.write_spec(args.dump_spec, "sumstats", keywords, core_cli.spec_options(args))
        if args.dry_run:
            core_cli.print_plan(_plan(keywords, args, state, note))
            return 0
        return _run(keywords, args, state, note, argv, record_keywords, made_by)
    except USER_ERRORS as error:
        print(f"summit sumstats: error: {error}", file=sys.stderr)
        return 2


def _survival(keywords, args) -> dict:
    """The arguments of run_sumstats for the event-time traits: every trait NAME of the table with a column NAME_time."""
    if "survival" not in keywords:
        for option, value in (("--strata", args.strata), ("--risk-groups", args.risk_groups), ("--ties", args.ties)):
            if value is not None:
                raise core_cli.CommandError(f"{option} belongs to the keyword survival")
        return {}
    for option, value in (("--loco", args.loco), ("--pairs", args.pairs)):
        if value:
            raise core_cli.CommandError(f"{option} is not available yet for event-time traits; run them without it")
    if args.risk_groups is not None and args.risk_groups < 1:
        raise core_cli.CommandError("--risk-groups takes a number of groups, 1 or more")
    options = {"strata": core_cli.split_list(args.strata) or [], "ties": args.ties or "efron"}
    if args.risk_groups is not None:
        options["risk_groups"] = args.risk_groups
    return {"families": {"survival": True}, "family_options": {"survival": options}}


def _run(keywords, args, state, note, argv, record_keywords=None, made_by=None) -> int:
    from ..core import runtime
    from ..core.genotype import dimensions, resolve_genotypes
    from ..core.tables import DEFAULT_MISSING
    from ..gwas.engine import Options
    from ..gwas.run import choose_block, run_sumstats

    event_times = _survival(keywords, args)                                # refuses what the keyword cannot do before any work
    threads = runtime.configure_threads(args.threads)
    n = dimensions(resolve_genotypes(args.geno, "summit sumstats"))[0]
    block = (args.block or 0 if resolve_devices(args.device) else
             choose_block(n, runtime.memory_budget(args.memory_gib), args.block))
    options = Options(block=block, device=args.device, threads=threads, precision=args.precision,
                      sparse_maf=args.sparse_maf, vif=args.vif,
                      min_mac=args.min_mac, spa=not args.no_spa,
                      firth_threshold=0.0 if args.firth == "off" else args.firth_threshold,
                      firth="approx" if args.firth == "approx" else "exact")
    missing = DEFAULT_MISSING if args.missing_values is None else tuple(args.missing_values.split(","))
    warnings = [f"summit sumstats {' '.join(keywords)} is experimental: {note}"] if state == core_cli.EXPERIMENTAL else []
    part = None
    if args.part:
        from ..gwas.parts import parse_part
        part = parse_part(args.part)
    if part and args.pairs == "auto":
        raise core_cli.CommandError("find the related people once, for all parts: summit relatives find --geno ... --out OUT, then give "
                                    "--pairs OUT.relatives.tsv to every part")
    core_cli.output_parent_ok(args.out)
    from ..core.kinship import given
    pairs = given(args.pairs, args.geno, args.out, threads=threads, overwrite=args.overwrite, quiet=args.quiet)
    run_sumstats(geno=args.geno, pheno=args.pheno, out=args.out, traits=core_cli.split_list(args.trait),
                 covar=args.covar, covariates=core_cli.split_list(args.covariates),
                 categorical=core_cli.split_list(args.categorical) or (), keep=args.keep,
                 binary="binary" in keywords, options=options, text=args.text, overwrite=args.overwrite,
                 missing=missing, anchor_min=args.anchor_min,
                 keywords=list(record_keywords) if record_keywords else keywords, status=state, warnings=warnings,
                 argv=["sumstats", *argv], quiet=args.quiet, part=part, made_by=made_by, predictors=args.loco,
                 pairs=pairs, **event_times)
    return 0
