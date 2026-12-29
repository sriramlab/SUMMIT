"""Routes of the local keyword: heritability and genetic correlation region by region."""
from __future__ import annotations

from ...core import cli as core_cli
from ..registry import EXPERIMENTAL, keyword, route
from ..steps import Call, Context, Step, tokens_for

keyword("local", "region by region: local heritability and genetic correlation", rank=13)

NOTE = "evaluated in simulations; compare with a second cohort before relying on it"
SHARED = dict(out="--out", threads="--threads", quiet="--quiet", device="--device")
MATRIX = dict(SHARED, geno="--geno", covar="--covar", keep="--keep", regions="--regions", memory_gib="--memory-gib")


def _matrix(ctx: Context) -> list[Call]:
    """The parts of the regions fill one directory, so that --out stays the same for all of them."""
    a = ctx.args
    part = ["--part", a.part] if a.part else []
    if part:
        a.out = a.out.removesuffix("." + core_cli.part_label(*core_cli.parse_part(a.part)))
    given = [name for name in MATRIX if getattr(a, name, None) not in (None, False, [])]
    return [Call(["local", "matrix", *tokens_for(ctx, given, MATRIX), *part, *ctx.extra])]


def _whole(ctx: Context) -> int:
    from ...local.reference import Reference, ReferenceError
    try:
        found = Reference(ctx.args.out)
    except ReferenceError as error:
        raise core_cli.CommandError(str(error)) from None
    print(f"{found.path} is complete: {len(found)} regions, {found.people} people")
    return 0


route("ldmatrix", "local", {
    "": Step(("local", "matrix"), "the LD of every region of the genome and between neighbours (OUT.ldregions); regions from "
                                  "--regions, or cut where the LD across the cut is small",
             MATRIX, ("geno", "out"), build=_matrix, replaces=False, resumes=True, split="regions", merge=_whole, parser="local.cli:matrix")},
      status=EXPERIMENTAL, note=NOTE)
route("fit", "local", {
    "": Step(("local", "fit"), "local heritability of every trait and local genetic covariance and correlation of every pair "
                               "(OUT.local_h2.tsv, OUT.local_rg.tsv, OUT.local.json); --ld takes the --out of summit ldmatrix local",
             dict(SHARED, ld="--ld", sumstats="--sumstats", trait="--trait", overwrite="--overwrite"), ("ld", "sumstats", "out"),
             results=("{out}.local_rg.tsv",), parser="local.cli:fit")},
      status=EXPERIMENTAL, note=NOTE)
