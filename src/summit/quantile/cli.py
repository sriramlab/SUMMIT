"""Command line for the cross-quantile genetic covariance (`summit quantile ...`, or `python -m summit.quantile ...`).

  summit quantile phenotypes --pheno FILE --trait COLUMN [--age COLUMN] [--group COLUMN[,COLUMN]] [--covar FILE]
                             [--definition scale-free|residual] --out PREFIX
      the 11 rank-function phenotypes (participant-level files for the GWAS and for --pheno-rg) and an aggregate summary
  summit quantile plan --trait NAME --sumstats TEMPLATE --pheno TEMPLATE --covar FILE --ldscores FILE --out DIR
      one SNP set for all phenotypes (DIR/sumstats/), the pairs (DIR/pairs.tsv) and one SUMMIT rg command per pair
      (DIR/commands.sh, writing DIR/fits/); TEMPLATE contains {phenotype}
  summit quantile collect --trait NAME --fits DIR --out PREFIX
      the genetic covariance matrix with aligned jackknife replicates (PREFIX.gmat.npz, written only if every check passes)
  summit quantile report --matrix FILE [FILE ...] --out PREFIX [--pool]
      one-factor tests, liability-scale profile by cut-off, sequential tests, partners; pooled over traits with --pool
"""
from __future__ import annotations

import argparse
import os
import sys

from ..cli_options import ArgumentParser

DEFAULT_MISSING = "NA,NaN,nan,.,None,NONE,null,NULL"


def _split(value):
    return [] if value is None else [v.strip() for v in value.split(",") if v.strip()]


def _read_table(path, missing):
    import pandas as pd

    tab = pd.read_csv(path, sep=r"\s+", dtype={"FID": str, "IID": str}, na_values=_split(missing), keep_default_na=False)
    if "FID" not in tab.columns or "IID" not in tab.columns:
        raise ValueError(f"{path}: needs FID and IID columns")
    if tab.duplicated(["FID", "IID"]).any():
        raise ValueError(f"{path}: FID/IID pairs are not unique")
    return tab


def _numeric(tab, col, path):
    import pandas as pd

    if col not in tab.columns:
        raise ValueError(f"{path}: no column {col}")
    try:
        return pd.to_numeric(tab[col], errors="raise").astype(float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}: column {col} is not numeric") from error


def _out_dir(prefix):
    d = os.path.dirname(prefix)
    if d:
        os.makedirs(d, exist_ok=True)


def _phenotypes(args, log):
    import numpy as np
    import pandas as pd

    from .phenotypes import (residual_phenotypes, scale_free_phenotypes, summarize, write_phenotypes, group_codes)

    name = args.name or args.trait
    tab = _read_table(args.pheno, args.missing_values)
    n_input = len(tab)
    tab["_y"] = _numeric(tab, args.trait, args.pheno)
    used = ["_y"]
    if args.age:
        tab["_age"] = _numeric(tab, args.age, args.pheno)
        used.append("_age")
    groups = _split(args.group)
    for g in groups:
        if g not in tab.columns:
            raise ValueError(f"{args.pheno}: no column {g}")
    used += groups
    covcols = []
    if args.covar:
        cov = _read_table(args.covar, args.missing_values)
        covcols = [c for c in cov.columns if c not in ("FID", "IID")]
        if not covcols:
            raise ValueError(f"{args.covar}: no covariate columns")
        for c in covcols:
            cov[c] = _numeric(cov, c, args.covar)
        cov = cov.rename(columns={c: f"_cov_{c}" for c in covcols})
        tab = tab.merge(cov, on=["FID", "IID"], how="inner", validate="one_to_one")
        covcols = [f"_cov_{c}" for c in covcols]
        used += covcols
    elif args.definition == "residual":
        raise ValueError("--definition residual needs --covar")
    ok = tab[used].notna().all(axis=1) & np.isfinite(tab[["_y"] + (["_age"] if args.age else []) + covcols]).all(axis=1)
    tab = tab[ok.values].reset_index(drop=True)
    log._log(f"[quantile] {name}: {n_input} rows read; {len(tab)} with the trait"
             + (", age" if args.age else "") + (", groups" if groups else "") + (" and complete covariates" if covcols else ""))
    y = tab["_y"].to_numpy(float)
    age = tab["_age"].to_numpy(float) if args.age else None
    gcode = group_codes(*[tab[g].to_numpy() for g in groups]) if groups else None
    if args.definition == "scale-free":
        ph, strata, info = scale_free_phenotypes(y, name=name, age=age, groups=gcode, seed=args.seed)
    else:
        edges = [float(x) for x in _split(args.age_edges)]
        ph, strata, info = residual_phenotypes(y, tab[covcols].to_numpy(float), age=age, groups=gcode, age_edges=edges)
    _out_dir(args.out)
    paths = write_phenotypes(args.out, tab["FID"].to_numpy(), tab["IID"].to_numpy(), name, ph)
    row = summarize(name, ph, strata, info, values=y)
    row["n_input"] = n_input
    pd.DataFrame([row]).to_csv(args.out + ".summary.tsv", sep="\t", index=False)
    log._log(f"[quantile] {name}: {info['definition']} definition; {row['n_strata']} strata of {row['min_stratum_n']} to "
             f"{row['max_stratum_n']} people" + (f"; end years {info['lo']} and {info['hi']} pooled" if "lo" in info else "")
             + ("; single years merged into bins" if info.get("merged") else ""))
    log._log(f"[quantile] wrote {paths[0]} (for the GWAS; indicators coded 0.25/1.25), {len(paths) - 1} files "
             f"{args.out}.<phenotype>.pheno.tsv (for --pheno-rg) and {args.out}.summary.tsv")


def _header_columns(path):
    with open(path) as fh:
        return fh.readline().split()


def _plan(args, log):
    import pandas as pd

    from ..gwas.bundle import parse_trait_spec, stored_related
    from .phenotypes import phenotype_names
    from .plan import common_snp_set, write_plan

    own = phenotype_names(args.trait)
    for tpl in (args.sumstats, args.pheno):
        if "{phenotype}" not in tpl:
            raise ValueError("--sumstats and --pheno must contain {phenotype}")
    covn = len([c for c in _header_columns(args.covar) if c not in ("FID", "IID")])
    files = {n: dict(sumstats=args.sumstats.format(phenotype=n), pheno=args.pheno.format(phenotype=n), covar=args.covar)
             for n in own}
    rank = {n: (args.cov_rank if args.cov_rank is not None else covn) for n in own}
    partners = []
    if args.partners:
        P = pd.read_csv(args.partners, sep="\t", dtype=str)
        need = {"phenotype", "sumstats", "pheno", "covar"}
        if not need <= set(P.columns):
            raise ValueError(f"{args.partners}: needs columns {sorted(need)}")
        for r in P.itertuples():
            partners.append(r.phenotype)
            files[r.phenotype] = dict(sumstats=r.sumstats, pheno=r.pheno, covar=r.covar)
            k = len([c for c in _header_columns(r.covar) if c not in ("FID", "IID")])
            rank[r.phenotype] = int(r.cov_rank) if "cov_rank" in P.columns and str(r.cov_rank) not in ("", "nan") else k
    for n, f in files.items():
        for key in ("sumstats", "pheno", "covar"):
            if key == "sumstats" and parse_trait_spec(f[key]) is not None:
                continue
            if not os.path.exists(f[key]):
                raise FileNotFoundError(f"{n}: {key} file {f[key]} not found")
    os.makedirs(args.out, exist_ok=True)
    common = os.path.join(args.out, "sumstats")
    rows = common_snp_set({n: f["sumstats"] for n, f in files.items()}, rank, common, positions_from=f"{args.trait}_z",
                          window_kb=args.window_kb, log=log._log)
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "common_snps.tsv"), sep="\t", index=False)
    source = {n: f["sumstats"] for n, f in files.items()}
    for n in files:
        files[n]["sumstats"] = os.path.join(common, f"{n}.sumstat")

    def related(a, b):
        """The part of the related people left out by --pairs of summit sumstats, which only one output for both phenotypes has."""
        found = stored_related(source[a], source[b])
        if found is None and any(stored_related(source[x], source[x]) is not None for x in (a, b)):
            raise ValueError(f"the statistics of {a} and {b} allow for related people (--pairs), and their pair needs both phenotypes "
                             "in one summit sumstats run: add the columns of the partner to the --pheno table of that run")
        return found

    table = write_plan(args.out, args.trait, files, partners=partners, which=args.pairs, ldscores=args.ldscores,
                       annot=args.annot, ldscores_reg=args.ldscores_reg, njack=args.njack,
                       keep_ambiguous=not args.drop_ambiguous, executable=args.summit, related=related)
    log._log(f"[quantile] {args.trait}: {len(table)} pairs ({args.pairs}); commands in "
             f"{os.path.join(args.out, 'commands.sh')}, fits to {os.path.join(args.out, 'fits')}")
    log._log(f"[quantile] after the fits: summit quantile collect --trait {args.trait}"
             + (f" --partners {','.join(partners)}" if partners else "") + (" --pairs ref" if args.pairs == "ref" else "")
             + (" --drop-ambiguous" if args.drop_ambiguous else "")
             + f" --fits {os.path.join(args.out, 'fits')} --out {os.path.join(args.out, args.trait)}")


def _collect(args, log):
    from .matrix import collect

    _, checks = collect(args.trait, args.fits, args.out, partners=_split(args.partners), which=args.pairs,
                        njack=args.njack, keep_ambiguous=not args.drop_ambiguous, log=lambda m: log._log("[quantile] " + m))
    return 0 if checks["ok"] else 1


def _report(args, log):
    import pandas as pd

    from .matrix import load_matrix
    from .stats import analyze, pool

    results = []
    tables = {k: [] for k in ("per_phenotype", "omnibus", "beyond", "structure", "partners", "cutoffs")}
    for path in args.matrix:
        m = load_matrix(path)
        res = analyze(m)
        results.append(res)
        for k in tables:
            tables[k] += res[k]
        om = [r for r in res["omnibus"] if r["comp"] == "total"][0]
        log._log(f"[quantile] {m.trait}: h2 of z {om['h2_z']:.4f} (SE {om['h2_z_se']:.4f}); one-factor test over the seven "
                 f"indicators z = {om.get('ind7_z', float('nan')):.2f}")
    _out_dir(args.out)
    written = []
    for k, rows in tables.items():
        if rows:
            pd.DataFrame(rows).to_csv(f"{args.out}.{k}.tsv", sep="\t", index=False)
            written.append(f"{args.out}.{k}.tsv")
    if args.pool:
        groups = None
        if args.groups:
            G = pd.read_csv(args.groups, sep=r"\s+", dtype=str)
            if not {"trait", "group"} <= set(G.columns):
                raise ValueError(f"{args.groups}: needs columns trait and group")
            groups = dict(zip(G.trait, G.group))
        import numpy as np
        rows = pool(results, groups=groups, n_boot=args.n_boot, rng=np.random.default_rng(args.seed),
                    spread_alpha=args.spread_alpha)
        pd.DataFrame(rows).to_csv(f"{args.out}.pooled.tsv", sep="\t", index=False)
        written.append(f"{args.out}.pooled.tsv")
    log._log("[quantile] wrote " + ", ".join(written))


def build_parser():
    ap = ArgumentParser(prog="summit quantile", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("phenotypes", help="the 11 rank-function phenotypes of a trait (participant-level output)")
    p.add_argument("--pheno", required=True, help="whitespace-delimited table with FID, IID, the trait and any age or group "
                                                  "columns")
    p.add_argument("--trait", required=True, help="column of the trait (raw values)")
    p.add_argument("--name", default=None, help="name of the trait in phenotype names <name>_<suffix> (default: --trait)")
    p.add_argument("--definition", choices=("scale-free", "residual"), default="scale-free",
                   help="scale-free (default): ranks of the raw trait within strata, ties ordered at random, invariant to "
                        "any monotone transformation; residual: ranks of the OLS residual on --covar")
    p.add_argument("--age", default=None, help="column of age in years. scale-free: strata of single years, end years "
                                               "pooled to 2,000 people of each group; residual: age bands (--age-edges)")
    p.add_argument("--group", default=None, help="comma-separated columns whose combinations are ranked separately "
                                                 "(for example sex)")
    p.add_argument("--covar", default=None, help="FID IID and covariates (the GWAS covariates). People without complete "
                                                 "covariates are left out; residual: the trait is residualized on all "
                                                 "columns")
    p.add_argument("--age-edges", default="45,50,55,60,65", help="residual definition: age band edges (default "
                                                                 "45,50,55,60,65)")
    p.add_argument("--seed", type=int, default=20261214, help="scale-free definition: seed of the order of tied values, "
                                                              "combined with the CRC-32 of --name (default 20261214)")
    p.add_argument("--missing-values", default=DEFAULT_MISSING, help="comma-separated missing-value tokens")
    p.add_argument("--out", required=True, help="output prefix")

    q = sub.add_parser("plan", help="one SNP set for all phenotypes, the pairs, and the SUMMIT rg command of each pair")
    q.add_argument("--trait", required=True, help="trait name used by `phenotypes` (phenotypes <trait>_<suffix>)")
    q.add_argument("--sumstats", required=True, help="sumstats path with {phenotype} (SUMMIT format; one GWAS per "
                                                     "phenotype on the people of `phenotypes`)")
    q.add_argument("--pheno", required=True, help="phenotype path with {phenotype}, e.g. PREFIX.{phenotype}.pheno.tsv")
    q.add_argument("--covar", required=True, help="the GWAS covariates (FID IID ...), for --pheno-rg-cov")
    q.add_argument("--cov-rank", type=int, default=None, help="rank of the GWAS covariates without the intercept, for the "
                                                              "chi-square rule (default: number of --covar columns)")
    q.add_argument("--partners", default=None, help="optional TSV of further phenotypes paired with every phenotype of the "
                                                    "trait: columns phenotype, sumstats, pheno, covar [, cov_rank]")
    q.add_argument("--ldscores", required=True, help="LD scores passed to every `summit --rg` fit")
    q.add_argument("--annot", default=None, help="annotation of the LD scores, passed to every fit")
    q.add_argument("--ldscores-reg", default=None, help="regression LD scores, passed to every fit")
    q.add_argument("--pairs", choices=("all", "ref"), default="all",
                   help="all (default): every pair; ref: only pairs with z or a partner, and the self-pairs")
    q.add_argument("--window-kb", type=int, default=0, help="also remove SNPs within this distance of a SNP that the "
                                                            "chi-square rule drops (default 0)")
    q.add_argument("--njack", type=int, default=200, help="contiguous jackknife blocks (default 200)")
    q.add_argument("--drop-ambiguous", action="store_true", help="drop strand-ambiguous SNPs in the fits (default: keep "
                                                                 "them, as every phenotype comes from one GWAS sample)")
    q.add_argument("--summit", default="summit", help="SUMMIT executable written into the commands")
    q.add_argument("--out", required=True, help="output directory")

    c = sub.add_parser("collect", help="assemble the genetic covariance matrix from the rg fits of all pairs")
    c.add_argument("--trait", required=True, help="trait name, as in `plan`")
    c.add_argument("--partners", default=None, help="comma-separated partner phenotype names, as in `plan`")
    c.add_argument("--fits", required=True, help="directory of the fits, <pheno1>.<pheno2>.log and .rg.jack")
    c.add_argument("--pairs", choices=("all", "ref"), default="all", help="the pairs fitted, as in `plan`")
    c.add_argument("--njack", type=int, default=200, help="jackknife blocks of the fits (default 200)")
    c.add_argument("--drop-ambiguous", action="store_true", help="the fits dropped strand-ambiguous SNPs")
    c.add_argument("--out", required=True, help="output prefix: PREFIX.gmat.npz, PREFIX.pairs.tsv, PREFIX.log")

    r = sub.add_parser("report", help="statistics of one or more matrices as TSV tables")
    r.add_argument("--matrix", required=True, nargs="+", help="matrix files from `collect`")
    r.add_argument("--pool", action="store_true", help="also pool the liability-scale parts over the traits given")
    r.add_argument("--groups", default=None, help="with --pool: table with columns trait and group (groups of similar "
                                                  "traits, resampled for 95%% intervals)")
    r.add_argument("--n-boot", type=int, default=10000, help="with --groups: resamples (default 10000)")
    r.add_argument("--seed", type=int, default=1, help="with --groups: seed of the resampling (default 1)")
    r.add_argument("--spread-alpha", type=float, default=0.05, help="with --pool: one-sided level at which a trait counts "
                                                                    "as having heritable spread (default 0.05)")
    r.add_argument("--out", required=True, help="output prefix")
    from ..core.runtime import add_threads_option
    add_threads_option(sub)
    return ap


def main(argv=None):
    from ..logger import Logger

    args = build_parser().parse_args(argv)
    from ..core.runtime import apply_threads_option
    apply_threads_option(args)
    log = Logger()
    if args.cmd == "plan":
        os.makedirs(args.out, exist_ok=True)
        log.attach_file(os.path.join(args.out, "plan.log"), mode="w")
    else:
        _out_dir(args.out)
        log.attach_file(args.out + ".log", mode="w")
    log._log("summit quantile " + " ".join(sys.argv[1:] if argv is None else argv))
    handler = dict(phenotypes=_phenotypes, plan=_plan, collect=_collect, report=_report)[args.cmd]
    status = handler(args, log)
    log.close()
    return int(status or 0)


if __name__ == "__main__":
    sys.exit(main())
