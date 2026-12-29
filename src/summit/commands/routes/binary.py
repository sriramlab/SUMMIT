"""Routes of the binary keyword: liability-scale fits by PCGC."""
from __future__ import annotations

import os

from ...core import cli as core_cli
from ..registry import EXPERIMENTAL, VALIDATED, keyword, refuse, route
from ..steps import Call, Context, FLAG, POSITIONAL, Step, extra_value, one, tokens_for


def _pcgc_files(prefix: str) -> tuple[str, str]:
    return prefix + ".binary.sumstats.npz", prefix + ".binary.ldscores.npz"



def _ld_blocks(ctx: Context) -> list[str]:
    """The moments of the G×E fit are summed within blocks of SNPs: those of --njack when the fit follows."""
    njack = ctx.args.njack
    if njack is None or not extra_value(ctx.extra, "--binary-context-columns"):
        return []
    stored = extra_value(ctx.extra, "--binary-ld-blocks") or extra_value(ctx.extra, "--binary-crossblock-blocks")
    if stored in (None, "0"):
        return ["--binary-ld-blocks", str(njack)]
    if str(njack).isdigit() and stored.isdigit() and int(njack) > int(stored):
        raise core_cli.CommandError(f"--njack {njack} is more than the {stored} SNP blocks the moments are summed in; "
                                    "raise that number or lower --njack")
    return []


def _fit_binary(ctx: Context) -> list[Call]:
    """summit fit binary: PCGC from saved moments, or from genotypes and a table of people (both steps)."""
    a = ctx.args
    method = ["--binary-method", a.method or "pcgc"]
    common = tokens_for(ctx, ["threads", "quiet"], FLAG)
    if a.geno or a.pheno:
        if not (a.geno and a.pheno and a.out):
            raise core_cli.CommandError("summit fit binary from genotypes needs --geno, --pheno (the table of people "
                                        "with case status and risks) and --out")
        prep = method + ["--make-binary-sumstats", a.pheno, "--geno", a.geno, "--out", a.out + ".moments"]
        prep += tokens_for(ctx, ["annot", "seed", "block_size", "memory_gib"], dict(FLAG, annot="--annot")) + common
        prep += ctx.extra + _ld_blocks(ctx)
        if extra_value(ctx.extra, "--binary-output-format") == "combined":
            inputs = ["--h2", a.out + ".moments.binary.npz"]
        else:
            s, l = _pcgc_files(a.out + ".moments")
            inputs = ["--h2", s, "--ldscores", l]
        fit = method + inputs + ["--out", a.out] + tokens_for(ctx, ["njack"], dict(njack="--njack"))
        return [Call(prep, label="reference and trait moments"), Call(fit + common, label="fit")]
    if not a.sumstats:
        raise core_cli.CommandError("summit fit binary needs --sumstats (moments made by summit fit binary --geno, or "
                                    "their prefix) or --geno and --pheno")
    if a.memory_gib:
        raise core_cli.CommandError("--memory-gib applies when summit fit binary starts from --geno; a fit of saved "
                                    "moments needs little memory")
    s = one(ctx, "sumstats")
    l = a.ldscores
    if not os.path.exists(s) and os.path.exists(_pcgc_files(s)[0]):
        s, l = _pcgc_files(s)[0], l or _pcgc_files(s)[1]
    elif not os.path.exists(s) and os.path.exists(s + ".binary.npz"):
        s = s + ".binary.npz"
    tokens = method + ["--h2", s] + (["--ldscores", l] if l else [])
    tokens += tokens_for(ctx, ["njack", "out"], dict(FLAG, njack="--njack")) + common
    return [Call(tokens + ctx.extra)]


def _fit_binary_cross(ctx: Context) -> list[Call]:
    """summit fit binary --step cross: the pair's moments given as their two files, or as the prefix that
    summit ldscore binary --config wrote them under."""
    a = ctx.args
    if not a.sumstats:
        raise core_cli.CommandError("summit fit binary --step cross needs --sumstats: the pair's moments made by "
                                    "summit ldscore binary --config, or their prefix")
    s, l = one(ctx, "sumstats"), a.ldscores
    prefix_s, prefix_l = s + ".cross.sumstats.npz", s + ".cross.ldscores.npz"
    if not os.path.exists(s) and os.path.exists(prefix_s):
        s, l = prefix_s, l or prefix_l
    if not l:
        raise core_cli.CommandError("summit fit binary --step cross needs --ldscores with the pair's moments, or "
                                    "--sumstats PREFIX alone for PREFIX.cross.sumstats.npz and "
                                    "PREFIX.cross.ldscores.npz")
    tokens = list(ctx.step.engine) + ["--sumstats", s, "--ldscores", l]
    tokens += tokens_for(ctx, ["njack", "threads", "memory_gib", "out"], dict(FLAG, njack="--njack"))
    return [Call(tokens + ctx.extra)]



SIM = "evaluated in simulations only"

keyword("binary", "0/1 traits: logistic statistics and liability-scale fits", rank=4)
refuse("binary quantile", "ranks of a 0/1 trait are not defined; use binary alone")

route("ldscore", "binary", {
    "": Step(("pcgc-cross", "prepare"), "reference moments of a pair of binary traits, from the files listed in "
                                        "--config", dict(config=POSITIONAL, out="--out", threads="--num-threads",
                                                         memory_gib="--memory-gib", seed="--seed",
                                                         block_size="--block-size"), ("config", "out"),
             replaces=False)},
      status=EXPERIMENTAL, note="reference moments for a pair of traits, binary or quantitative; " + SIM)
route("sumstats", "binary", status=EXPERIMENTAL,
      note="logistic score test with saddlepoint P values and Firth estimates; P values match regenie's on simulated "
           "data, not checked on real data")
route("fit", "binary", {
    "": Step((), "liability-scale heritability by PCGC, from saved moments, or from genotypes (both steps)",
             {n: None for n in ("sumstats", "ldscores", "geno", "pheno", "annot", "method", "njack", "seed",
                                "block_size", "threads", "memory_gib", "quiet")}, ("out",), build=_fit_binary,
             older="--binary-method pcgc", replaces=False),
    "cross": Step(("pcgc-cross", "fit"), "liability-scale genetic covariance of two binary traits",
                  dict(out="--out", ldscores="--ldscores", sumstats="--sumstats", njack="--njack",
                       threads="--num-threads", memory_gib="--memory-gib"), ("out",),
                  build=_fit_binary_cross, replaces=False)},
      status=VALIDATED, note="liability-scale heritability by PCGC; the cross-trait step is experimental")
route("fit", "binary gxe", {
    "": Step((), "liability-scale G×E by PCGC, from saved moments, or from genotypes (both steps)",
             {n: None for n in ("sumstats", "ldscores", "geno", "pheno", "annot", "method", "njack", "seed",
                                "block_size", "threads", "memory_gib", "quiet")}, ("out",), build=_fit_binary,
             older="--binary-method pcgc", replaces=False)},
      status=EXPERIMENTAL, note="liability-scale G×E by PCGC; " + SIM)
