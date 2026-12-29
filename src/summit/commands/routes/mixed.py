"""Route of the mixed keyword: statistics that other mixed-model programs wrote, scaled for summit fit."""
from __future__ import annotations

from ..registry import EXPERIMENTAL, keyword, route
from ..steps import Step

keyword("mixed", "association statistics made by BOLT-LMM, REGENIE and similar programs", rank=12)

route("sumstats", "mixed", {
    "": Step(("mixed",), "a trait's statistics by another mixed-model program, on the scale that summit fit takes (OUT.scaled.tsv.gz)",
             dict(sumstats="--sumstats", out="--out", quiet="--quiet", overwrite="--overwrite"), ("sumstats", "out"), parser="sumstats.mixed")},
      status=EXPERIMENTAL, note="for unrelated people; evaluated in simulations and against summit sumstats --loco")
