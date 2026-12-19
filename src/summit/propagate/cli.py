"""Command line for propagating a genetic covariance model to derived phenotypes (`summit propagate ...`).

  summit propagate loadings --pheno FILE --trait COLUMN[,COLUMN] --target SPEC [--features FILE] [--covar FILE]
                            [--age COLUMN] [--group COLUMN[,COLUMN]] [--scale SCALE[,SCALE]] [--source-sd S[,S]] --out PREFIX
      first-order loadings of the target phenotypes on the source model's features (participant-level input; writes only
      averages over people: PREFIX.loadings.npz)
  summit propagate predict --loadings FILE --source gxe:FIT|rg:MATRIX|h2:VALUE|model:MODEL [--measured MATRIX] --out PREFIX
      predicted genetic covariance of the targets with SEs, and the comparison with a measured matrix (aggregate only)

Targets: quantile (the 11 rank functions of summit quantile), threshold:T, transform:SCALE, derived:EXPR.
Scales: raw, log, log1p, boxcox:LAM, irnt.
"""
from __future__ import annotations

import argparse
import os
import sys

from ..cli_options import ArgumentParser
from ..quantile.cli import DEFAULT_MISSING, _numeric, _out_dir, _read_table, _split
from ..core.model import ADDED_TERMS


def _loadings(args, log):
    from .loadings import compute_loadings, save_loadings

    traits = _split(args.trait)
    groups = _split(args.group)
    pheno = _read_table(args.pheno, args.missing_values)
    for c in traits + ([args.age] if args.age else []):
        pheno[c] = _numeric(pheno, c, args.pheno)
    covar = None
    if args.covar:
        covar = _read_table(args.covar, args.missing_values)
        for c in [c for c in covar.columns if c not in ("FID", "IID")]:
            covar[c] = _numeric(covar, c, args.covar)
    features = None
    if args.features:
        features = _read_table(args.features, args.missing_values)
        cols = [c for c in features.columns if c not in ("FID", "IID")]
        if args.feature_columns:
            cols = _split(args.feature_columns)
            features = features[["FID", "IID"] + cols]
        for c in cols:
            features[c] = _numeric(features, c, args.features)
    scales = _split(args.scale) if args.scale else None
    sd = [float(x) for x in _split(args.source_sd)] if args.source_sd else None
    ld = compute_loadings(pheno, traits=traits, target=args.target, name=args.name, value=args.value, covar=covar,
                          features=features, age=args.age, group=groups or None, scales=scales, source_sd=sd,
                          deltas=[float(x) for x in _split(args.deltas)], n_groups=args.jackknife_groups, seed=args.seed,
                          label=args.jackknife_label, tie_seed=args.tie_seed, log=log._log)
    _out_dir(args.out)
    save_loadings(args.out + ".loadings.npz", ld)
    c = ld.counts
    log._log(f"[propagate] {len(ld.targets)} targets x {len(ld.features)} features ({', '.join(ld.features)}); target sample "
             f"{c['n_target']}, evaluation sample {c['n_eval']} ({c['n_eval_dropped_scale']} left out by the source scale); "
             f"source SD {', '.join(f'{x:.6g}' for x in ld.source_sd)} on {', '.join(ld.scales)}")
    log._log(f"[propagate] wrote {args.out}.loadings.npz (averages over people only)")


def _predict(args, log):
    import numpy as np
    import pandas as pd

    from .loadings import load_loadings
    from .predict import parse_source, propagate

    ld = load_loadings(args.loadings)
    src = parse_source(args.source, ld.features, component=args.component,
                       names=_split(args.source_names) if args.source_names else None)
    res = propagate(ld, src, delta=args.delta, measured=args.measured, component=args.component,
                    measured_names=_split(args.measured_names) if args.measured_names else None)
    _out_dir(args.out)
    from ..core.io import atomic_path
    arrays = {k: v for k, v in res.items() if isinstance(v, np.ndarray)}
    with atomic_path(args.out + ".propagate.npz") as tmp:
        np.savez(tmp, names=np.array(res["names"]), **arrays)
    written = [args.out + ".propagate.npz"]
    tables = [("entries", res["entries"])] + ([("statistics", res["statistics"])] if "statistics" in res else [])
    for name, rows in tables:
        with atomic_path(f"{args.out}.{name}.tsv") as tmp:
            pd.DataFrame(rows).to_csv(tmp, sep="\t", index=False)
        written.append(f"{args.out}.{name}.tsv")
    reps = "no replicates" if src.replicates is None else f"{len(src.replicates)} replicates"
    if src.origin == "model":
        if src.weights is not None and not np.all(src.weights == src.weights[0]):
            reps += " weighted by block size"
        others = [ADDED_TERMS.get(n, n) for n in (src.added or {}) if n != "crossblock"]
        if src.crossblock is None and not others:
            reps += "; the model has no between-block covariance, so the SEs use the jackknife alone"
        elif src.crossblock is None:
            reps += "; the model has no between-block covariance; the SEs add its " + ", ".join(others) + " covariance"
        elif not np.any(np.diag(src.crossblock) > 0) and not others:
            reps += "; the model's between-block term is zero, so the SEs use the jackknife alone"
        else:
            reps += ", with the model's between-block term"
            if others:
                reps += " and its " + ", ".join(others) + " covariance"
        reps = f"model {src.label}; {reps}"
    elif src.kind == "rg" and src.weights is not None and not np.all(src.weights == src.weights[0]):
        reps += " weighted by the SNP counts of the rg fits' blocks"
    elif src.kind == "gxe":
        if src.crossblock is None:
            reps += ("; the fit file has no crossblock_covariance, so the SEs leave out the between-block term that "
                     "the fit adds to its jackknife")
        elif not np.any(np.diag(src.crossblock) > 0):
            reps += "; the fit's between-block term is zero (a jackknife-only fit), so the SEs use the jackknife alone"
        else:
            reps += ", with the fit's between-block term"
    log._log(f"[propagate] source {src.kind} ({reps}); {len(res['names'])} targets"
             + (f"; compared with {args.measured}" if args.measured else ""))
    log._log("[propagate] wrote " + ", ".join(written))


def build_parser():
    ap = ArgumentParser(prog="summit propagate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("loadings", help="first-order loadings of target phenotypes (participant-level input)")
    p.add_argument("--pheno", required=True, help="whitespace-delimited table with FID, IID, the traits and any age or group "
                   "columns (the target sample: the people of the target's GWAS)")
    p.add_argument("--trait", required=True, help="comma-separated trait columns (measured values)")
    p.add_argument("--target", required=True, help="quantile | threshold:T | transform:SCALE | derived:EXPR")
    p.add_argument("--value", default=None, help="expression of the traits that quantile, threshold and transform apply to "
                   "(default: the single trait)")
    p.add_argument("--name", default=None, help="name of the target in its phenotype names (default: the trait); with "
                   "quantile it also seeds the order of tied values, as in summit quantile phenotypes")
    p.add_argument("--age", default=None, help="quantile: column of age in years (strata of single years)")
    p.add_argument("--group", default=None, help="quantile: comma-separated columns ranked separately (for example sex)")
    p.add_argument("--covar", default=None, help="FID IID and the covariates of the target's GWAS. People without complete "
                   "covariates are left out; the targets are standardized by their SD after these covariates")
    p.add_argument("--features", default=None, help="FID IID and one column per feature of the source model, in the order of "
                   "its Omega (intercept first, or added). Without it: one feature per trait, value 1 (rg and h2 sources)")
    p.add_argument("--feature-columns", default=None, help="comma-separated feature columns to use, in this order")
    p.add_argument("--scale", default=None, help="comma-separated analysis scale of each trait in the source model: raw "
                   "(default), log, log1p, boxcox:LAM, irnt")
    p.add_argument("--source-sd", default=None, help="comma-separated unit of each trait's genetic shifts on its scale: the "
                   "residual SD of a SUMMIT-GxE fit, or by default the SD after --covar in the evaluation sample")
    p.add_argument("--deltas", default="0.1", help="comma-separated finite-difference steps in units of the source SD "
                   "(default 0.1)")
    p.add_argument("--jackknife-groups", type=int, default=20, help="random groups of people for the SE of the loadings "
                   "(default 20)")
    p.add_argument("--seed", type=int, default=20261215, help="seed of the groups, combined with the CRC-32 of "
                   "--jackknife-label (default 20261215)")
    p.add_argument("--jackknife-label", default=None, help="label in the seed of the groups (default: --name)")
    p.add_argument("--tie-seed", type=int, default=20261214, help="quantile: seed of the order of tied values (default "
                   "20261214, as summit quantile phenotypes)")
    p.add_argument("--missing-values", default=DEFAULT_MISSING, help="comma-separated missing-value tokens")
    p.add_argument("--out", required=True, help="output prefix: PREFIX.loadings.npz, PREFIX.log")
    q = sub.add_parser("predict", help="predicted genetic covariance of the targets (aggregate)")
    q.add_argument("--loadings", required=True, help="PREFIX.loadings.npz from `loadings`")
    q.add_argument("--source", required=True, help="model:MODEL or the path of a model file (OUT.model.npz) | gxe:FIT "
                   "(SUMMIT generalized GxE fit.npz) | rg:MATRIX (npz with names, G and Gr) | h2:VALUE")
    q.add_argument("--source-names", default=None, help="rg: and matrix models: comma-separated matrix entries of the "
                   "features (default: the trait names)")
    q.add_argument("--component", default="total", help="component of matrix files with several (default total)")
    q.add_argument("--delta", type=float, default=None, help="step of the loadings to use (default 0.1, or the only one)")
    q.add_argument("--measured", default=None, help="matrix file (names, G, Gr) measured directly for the targets, e.g. "
                   "from summit quantile collect")
    q.add_argument("--measured-names", default=None, help="comma-separated matrix entries of the targets (default: the "
                   "target names)")
    q.add_argument("--out", required=True, help="output prefix: PREFIX.propagate.npz, PREFIX.entries.tsv, "
                   "PREFIX.statistics.tsv (quantile targets), PREFIX.log")
    from ..core.runtime import add_threads_option
    add_threads_option(sub)
    return ap


def main(argv=None):
    from ..logger import Logger

    args = build_parser().parse_args(argv)
    from ..core.runtime import apply_threads_option
    apply_threads_option(args)
    log = Logger()
    _out_dir(args.out)
    log.attach_file(args.out + ".log", mode="w")
    log._log("summit propagate " + " ".join(sys.argv[1:] if argv is None else argv))
    status = dict(loadings=_loadings, predict=_predict)[args.cmd](args, log)
    log.close()
    return int(status or 0)


if __name__ == "__main__":
    sys.exit(main())
