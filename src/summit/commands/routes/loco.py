"""Route of the loco keyword: predictors of traits by chromosome, for association tests with more power."""
from __future__ import annotations

from ..registry import EXPERIMENTAL, keyword, route
from ..steps import Step

keyword("loco", "what the variants of each chromosome predict of a trait, without the person's own value", rank=11)

route("pgs", "loco", {
    "": Step(("loco",), "predictors of each trait by chromosome (OUT.loco, participant-level), for summit sumstats --loco",
             dict(geno="--geno", pheno="--pheno", trait="--trait", covar="--covar", keep="--keep", pairs="--pairs", out="--out",
                  threads="--threads", memory_gib="--memory-gib", seed="--seed", block_size="--block", device="--device",
                  quiet="--quiet", overwrite="--overwrite"),
             ("geno", "pheno", "out"), content="participant-level", parser="loco.cli")},
      status=EXPERIMENTAL, note="evaluated in simulations; compare its tests with those of plain summit sumstats")
