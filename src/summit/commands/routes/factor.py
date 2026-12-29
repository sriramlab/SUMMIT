"""Routes of the factor keyword: factors behind the genetic covariance of several traits, and their association statistics."""
from __future__ import annotations

import argparse

from ...core import cli as core_cli
from ..registry import EXPERIMENTAL, keyword, route
from ..steps import Call, Context, Step, ldscore_file, tokens_for

keyword("factor", "factors shared by several traits, and their association statistics", rank=14)

NOTE = "evaluated in simulations and with published association statistics"
MATRIX = ("sumstats", "ldscores", "annot", "njack", "seed", "no_overlap")
RUN = dict(threads="--threads", quiet="--quiet")
HELPS = dict(sumstats="summary statistics of the traits: outputs of summit sumstats (PREFIX.sumstats, or PREFIX.sumstats:TRAIT for one trait) "
                      "and text tables (FILE, or TRAIT=FILE to name the trait)")


def _fit(ctx: Context) -> list[Call]:
    """The matrix of a model file, or that of summary statistics fitted first; then the factors."""
    from ...factor.cli import add_model_options
    from .plain import _matrix_inputs, fit_pairs

    a = ctx.args
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    add_model_options(parser)
    own, extra = parser.parse_known_args(ctx.extra)
    shape = [t for flag, value in (("--factors", own.factors),) if value for t in (flag, value)]
    shape += [t for flag, values in (("--factor", own.factor), ("--same", own.same)) for value in values or () for t in (flag, value)]
    shape += ["--uncorrelated"] if own.uncorrelated else []
    if not a.out:
        raise core_cli.CommandError("summit fit factor needs --out")
    calls, model = [], own.model
    if model:
        given = [name for name in MATRIX if getattr(a, name, None) not in (None, False, [])]
        if given or extra:
            raise core_cli.CommandError(f"{', '.join(['--' + n.replace('_', '-') for n in given] + extra)}: --model holds the fitted matrix, and nothing is fitted again")
    elif a.sumstats and a.ldscores:
        items = _matrix_inputs(ctx)
        # Every pair of traits, each with itself too, on the same SNPs and blocks.
        pairs = [(x, y) for i, x in enumerate(items) for y in items[i + 1:]]
        fits = a.out + ".pairs"
        calls, model = fit_pairs(ctx, pairs, fits, ldscore_file(a.ldscores), write_model=True, extra=extra), fits + ".model.npz"
    else:
        raise core_cli.CommandError("summit fit factor needs --model, the matrix of summit fit --matrix --write-model, or --sumstats and --ldscores to fit it")
    tokens = ["factor", "fit", "--model", model, *shape, "--out", a.out, *tokens_for(ctx, ["trait"], dict(trait="--trait")),
              *(["--overwrite"] if a.overwrite else []), *tokens_for(ctx, list(RUN), RUN)]
    return [*calls, Call(tokens, label="factors of the genetic covariance matrix")]


route("fit", "factor", {
    "": Step(("factor", "fit"), "factors of the genetic covariance matrix of several traits: loadings, test of fit and residual correlations "
                                "(OUT.factor*.tsv, OUT.model.npz); --factors N, or --factor NAME=TRAIT,... for each factor",
             {n: None for n in (*MATRIX, "trait", "threads", "quiet", "overwrite")}, ("out",), build=_fit, results=("{out}.factor.tsv",),
             parser="factor.cli:fit", helps=HELPS)},
      status=EXPERIMENTAL, note=NOTE)
route("sumstats", "factor", {
    "": Step(("factor", "sumstats"), "association statistics of the factors of --model, the --out of summit fit factor, from the statistics of the "
                                     "traits (OUT.sumstats, OUT.hits.tsv); or, with --adjust NAME=TRAIT,OTHER,... and a matrix as --model, "
                                     "those of one trait given others; no genotypes are read",
             dict(sumstats="--sumstats", out="--out", overwrite="--overwrite", **RUN), ("sumstats", "out"), parser="factor.cli:sumstats", helps=HELPS)},
      status=EXPERIMENTAL, note=NOTE)
