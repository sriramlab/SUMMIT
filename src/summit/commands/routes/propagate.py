"""Routes of summit propagate: the genetic covariance a model implies for derived phenotypes."""
from __future__ import annotations

from ..registry import EXPERIMENTAL, command, route
from ..steps import Step




command("propagate", "genetic covariance implied for derived phenotypes", rank=5,
        legacy_words=("loadings", "predict"))

route("propagate", "", {
    "loadings": Step(("propagate", "loadings"), "loadings of the derived phenotypes on the source trait's features "
                                                "(reads the target sample's phenotypes, no genotypes)",
                     dict(out="--out", pheno="--pheno", trait="--trait", covar="--covar", seed="--seed",
                          threads="--threads"),
                     ("pheno", "out")),
    "predict": Step(("propagate", "predict"), "the genetic covariance the source model implies for the derived "
                                              "phenotypes, and its comparison with a fitted one",
                    dict(out="--out", threads="--threads"), ("out",))},
      status=EXPERIMENTAL, note="evaluated in simulations")
