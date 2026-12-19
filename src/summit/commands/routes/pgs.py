"""Routes of summit pgs: polygenic-score weights and scores."""
from __future__ import annotations

from ..registry import VALIDATED, command, route, steps
from ..steps import Call, Context, Step, check_options, generic


def _pgs(ctx: Context) -> list[Call]:
    """summit pgs with no --step: fit, or score when --weights is given."""
    step = "score" if ctx.args.weights else "fit"
    inner = Context(ctx.command, ctx.keywords, step, steps("pgs", ())[step], ctx.args, ctx.extra)
    check_options(inner)
    return generic(inner)



command("pgs", "polygenic-score weights and scores", rank=6, legacy_words=("plan", "fit", "score", "scale", "inspect"))

PGS_STEPS = {
    "fit": Step(("pgs", "fit"), "polygenic-score weights", dict(config="--spec", out="--out",
                                                                threads="--num-threads", memory_gib="--memory-gib",
                                                                block_size="--block-size"), ("config", "out")),
    "score": Step(("pgs", "score"), "scores of the target people (participant-level)",
                  dict(config="--spec", weights="--models", out="--out", threads="--num-threads",
                       memory_gib="--memory-gib", block_size="--block-size"), ("config", "weights", "out"),
                  content="participant-level"),
    "scale": Step(("pgs", "scale"), "the genotype scale of the people the weights are fitted on",
                  dict(geno="--geno", keep="--samples", out="--out", threads="--num-threads",
                       memory_gib="--memory-gib", block_size="--block-size"), ("geno", "keep", "out")),
    "plan": Step(("pgs", "plan"), "the memory and time a fit would need", dict(config="--spec",
                                                                               threads="--num-threads",
                                                                               memory_gib="--memory-gib",
                                                                               block_size="--block-size"),
                 ("config",))}
route("pgs", "", PGS_STEPS, status=VALIDATED, note="polygenic-score weights and scores",
      default=Step((), "", PGS_STEPS["fit"].options | {"weights": "--models"}, build=_pgs),
      default_note="fit, or score when --weights is given")
