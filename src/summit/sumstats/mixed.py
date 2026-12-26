"""Association statistics of other mixed-model programs, scaled for heritability and genetic correlation (summit sumstats mixed).

BOLT-LMM, REGENIE and similar programs test a variant of chromosome c on r_c, the trait y less what the other chromosomes predict of it.
In unrelated people the effect b_j keeps the scale of y and its variance is that of r_c, so for a variant with the genotype variance g_j

    b_j^2 g_j / V = squared correlation of the variant with y, for the effects of chromosome c,     E = v_c / N + l_j h2 / M,
    v_c = N se_j^2 g_j / V,

where V is the variance of y and v_c the share of it that r_c has. A fit that takes the statistics for those of least squares divides by the
variance of r_c in the place of V, which gives h2 / v_c. Here v_c is measured from the standard errors of the common variants of each
chromosome, and the table written has the columns REL_F, REL_M and LOCO with which `summit fit` puts each squared correlation on the scale of V
and subtracts v_c / N (summit.gwas.bundle). V cannot be told from the file.

Relatives in the sample change the noise of such statistics by an amount that the file does not show, so the scaling is for unrelated people.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from ..core import cli as core_cli
from ..core.io import atomic_path
from ..core.log import RunLog
from ..core.tables import TableError

# what the programs call the columns, in lower case, the first one found is used: BOLT-LMM, REGENIE, GCTA-fastGWA, SAIGE, GEMMA and SUMMIT
COLUMNS = {
    "SNP": ("id", "snp", "markerid", "rsid", "rs", "variant_id"),
    "CHR": ("chr", "chrom", "#chrom", "chromosome"),
    "BP": ("bp", "pos", "genpos", "ps", "position"),
    "N": ("n", "obs_ct", "n_eff"),
    "BETA": ("beta",),
    "SE": ("se", "stderr", "standard_error"),
}
ALLELES = (("allele1", "allele0", ("a1freq", "af1", "af", "eaf")),           # tested allele, other allele and frequency of the first
           ("allele2", "allele1", ("af_allele2",)),
           ("a1", "a2", ("af1", "a1freq", "a1_freq", "eaf", "freq", "af")),
           ("effect_allele", "other_allele", ("effect_allele_frequency", "eaf")))
COMMON, WELL_IMPUTED = 0.01, 0.98       # the variants whose standard errors tell v_c,
FEWEST = 50                             # and how many of them a chromosome needs
MOST, LEAST = 1.05, 0.4                 # v_c between which nothing is said


def _columns(path: Path) -> dict[str, str]:
    """What each column that is needed is called in the file. BP and INFO are optional, and so is N."""
    try:
        head = [str(c) for c in pd.read_csv(path, sep=r"\s+", nrows=0).columns]
    except pd.errors.EmptyDataError:
        raise TableError(f"{path} is empty") from None
    low = {name.lower(): name for name in reversed(head)}
    found = {role: next((low[c] for c in names if c in low), None) for role, names in COLUMNS.items()}
    if found["BP"] == found["CHR"] or "bp" in low:                             # GENPOS of BOLT-LMM is in Morgans
        found["BP"] = low.get("bp")
    for one, other, frequencies in ALLELES:
        frequency = next((low[c] for c in frequencies if c in low), None)
        if one in low and other in low and frequency:
            found.update(A1=low[one], A2=low[other], A1FREQ=frequency)
            break
    lost = [role for role in ("SNP", "CHR", "A1", "A2", "A1FREQ", "BETA", "SE") if not found.get(role)]
    if lost:
        raise TableError(f"{path} has no column for {', '.join(lost)}; it needs the columns of BOLT-LMM, REGENIE, fastGWA or SAIGE, among "
                         "them the frequency of the tested allele and BETA and SE")
    found["INFO"], found["TEST"] = low.get("info"), low.get("test")
    return {role: name for role, name in found.items() if name}


def read(path: Path, people: float | None = None) -> pd.DataFrame:
    """The additive tests of the file with the columns SNP, CHR, A1 (the tested allele), A2, A1FREQ, N, BETA, SE and maybe BP and INFO."""
    names = _columns(path)
    if "N" not in names and not people:
        raise TableError(f"{path} has no column of sample sizes; give the number of people of the analysis with --n")
    text = {names[role]: str for role in ("SNP", "CHR", "A1", "A2")}
    table = pd.read_csv(path, sep=r"\s+", usecols=list(names.values()), dtype=text, keep_default_na=True)
    table = table.rename(columns={name: role for role, name in names.items()})
    if "TEST" in table:
        table = table[table.pop("TEST").astype(str).str.upper().isin(["ADD", "ADD-WGR-LR"])]
    if people:
        table["N"] = float(people)
    for role in ("A1FREQ", "N", "BETA", "SE", "INFO"):
        if role in table:
            table[role] = pd.to_numeric(table[role], errors="coerce")
    return table.reset_index(drop=True)


def shares(table: pd.DataFrame, variance: float) -> pd.Series:
    """v_c of each chromosome: the median of N se^2 2 p (1 - p) / V over its common variants, those that are well imputed if the file says so."""
    p = table.A1FREQ
    v = table.N * np.square(table.SE) * 2.0 * p * (1.0 - p) / variance
    use = (np.minimum(p, 1.0 - p) >= COMMON) & np.isfinite(v) & (table.SE > 0)
    if "INFO" in table and (use & (table.INFO >= WELL_IMPUTED)).groupby(table.CHR).sum().min() >= FEWEST:
        use &= table.INFO >= WELL_IMPUTED
    count = use.groupby(table.CHR).sum()
    if count.min() < FEWEST:
        raise TableError(f"chromosome {count.idxmin()} has {count.min()} variant(s) with a minor allele frequency of {COMMON} or more and a "
                         f"standard error; the residual variance of a chromosome is measured from at least {FEWEST}")
    return v[use].groupby(table.CHR[use]).median()


def scaled(table: pd.DataFrame, variance: float) -> tuple[pd.DataFrame, pd.Series]:
    """The table for `summit fit` and v_c. With the t statistic z of n people, r^2 = z^2 / (z^2 + n), and REL_F is the factor of z^2 that makes
    it v_c r^2. REL_M is the part of the moment 1 + n r^2 - n / N that is noise."""
    share = shares(table, variance)
    v, n = table.CHR.map(share), table.N
    out = table[[c for c in ("SNP", "CHR", "BP", "A1", "A2", "N", "A1FREQ", "BETA", "SE") if c in table]].copy()
    out["LOCO"] = "Y"
    out["REL_F"] = v / (1.0 + np.square(table.BETA / table.SE) * (1.0 - v) / (n - 2.0))
    out["REL_M"] = (v - 1.0) * n.max() / n
    return out, share


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="summit sumstats mixed", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sumstats", required=True, metavar="FILE", help="the statistics of one trait by BOLT-LMM, REGENIE, fastGWA or SAIGE, "
                                                                          "for unrelated people")
    parser.add_argument("--variance", type=float, required=True,
                        help="the variance of the trait after the covariates, in the units of BETA (about 1 for a rank-normalised or "
                             "standardised trait whose covariates explain little)")
    parser.add_argument("--n", type=float, help="people of the analysis, for a file without a column N (BOLT-LMM)")
    parser.add_argument("--out", required=True, help="output prefix: OUT.scaled.tsv.gz, for summit fit --sumstats")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output")
    parser.add_argument("--quiet", action="store_true", help="write the log to the file only")
    return parser


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    from ..commands.sumstats import USER_ERRORS
    try:
        return _run(args, argv)
    except USER_ERRORS as error:
        print(f"summit sumstats mixed: error: {error}", file=sys.stderr)
        return 2


def _run(args, argv) -> int:
    path, out = Path(args.sumstats), Path(f"{args.out}.scaled.tsv.gz")
    if not path.is_file():
        raise core_cli.CommandError(f"no file {path}")
    if not args.variance > 0 or (args.n is not None and not args.n > 2):
        raise core_cli.CommandError("--variance and --n must be positive numbers")
    if out.exists() and not args.overwrite:
        raise core_cli.CommandError(f"{out} already exists; pass --overwrite to replace it")
    core_cli.output_parent_ok(args.out)
    with RunLog(f"{args.out}.scaled", command="sumstats mixed", argv=argv, quiet=args.quiet) as log:
        table, share = scaled(read(path, args.n), args.variance)
        log.info(f"{len(table)} variants on {share.size} chromosome(s), {table.N.max():.0f} people")
        log.info(f"the statistics are for {100 * share.min():.1f} to {100 * share.max():.1f}% of the trait's variance of {args.variance:g}, by "
                 "chromosome; the rest was predicted by the other chromosomes")
        if share.max() > MOST:
            raise TableError(f"the standard errors imply a residual variance of {share.max() * args.variance:.4g} on chromosome {share.idxmax()}, "
                             f"more than the trait's variance of {args.variance:g}. Give --variance in the units of BETA, and the number of people "
                             "of the analysis. Effects on the log odds scale of a 0/1 trait cannot be used")
        if share.min() < LEAST:
            log.warn("a predictor seldom explains more than half of a trait's variance. See that --variance is in the units of BETA and after "
                     "the covariates")
        log.info("the sample is taken to be of unrelated people. With relatives the noise of mixed-model statistics is not known from the "
                 "file; use summit sumstats --loco --pairs for them")
        with atomic_path(out) as temporary:
            table.to_csv(temporary, sep="\t", index=False, na_rep="NA", float_format="%.7g", compression={"method": "gzip", "compresslevel": 1})
        log.info(f"wrote {out}")
        log.record.update(chromosomes={str(c): float(v) for c, v in share.items()}, variance=args.variance)
    return 0
