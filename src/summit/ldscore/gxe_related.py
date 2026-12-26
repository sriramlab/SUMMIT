"""Related people in the G×E model with one context (summit ldscore gxe and summit sumstats gxe, --pairs).

The listed pairs are left out of the moments of a trait and of the products of the kernels (`summit.context.related`). A trait's
pass forms both for its own people. LD scores that serve traits measured in other people need a pass of their own, because the
products of their related people belong to them.
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from ..context.related import FeaturePairs, RelatedPairs, fourth_moments
from ..core.devices import free_device_memory
from ..core.relatives import Relatives
from ..core.runtime import allowed_cpus
from .gwe_ldscore_device import ContextInputs, feature_pass

KERNELS = (0, 0, 0, 1.0), (1, 0, 0, 1.0)            # of the features X and W, which have scales of their own; N×E and residual follow


class OneContextPairs:
    """The listed pairs among the people analysed. `add` takes their genotypes, and `finish` ends the pass."""

    def __init__(self, relatives: Relatives, rows: np.ndarray, environment: np.ndarray, fixed: np.ndarray, threads: int | None,
                 log: Callable[[str], None]) -> None:
        """`relatives` by position among the people analysed, `rows` those people in the genotype file, and `fixed` an orthonormal
        basis of the fixed effects with the intercept."""
        self.relatives, self.log = relatives, log
        self.environment = np.asarray(environment, dtype=np.float64)
        self.inputs = (relatives, rows, fixed, [np.ones((relatives.n, 1)), self.environment[:, None]],
                       min(threads or 1 << 16, len(allowed_cpus())))
        self.features = FeaturePairs(*self.inputs, residual=np.column_stack([self.environment ** 2, np.ones(relatives.n)]))
        self.add = self.features.add
        self.found: RelatedPairs | None = None
        self.weighted: np.ndarray | None = None                            # the phenotypes weighted for the person-level moments
        self.entry: dict[str, Any] = {}

    def finish(self) -> None:
        self.found = self.features.kernels(KERNELS)
        self.entry = {**self.found.entry(0, self.log), "gram": self.found.gram().tolist()}

    def part(self) -> FeaturePairs:
        """The pairs for some of the variants of the pass, which `absorb` adds to the others."""
        return FeaturePairs(*self.inputs)

    def absorb(self, part: FeaturePairs) -> RelatedPairs:
        self.features.absorb(part)
        return part.kernels(KERNELS)

    def person_left_out(self, phenotype: np.ndarray, annotations: np.ndarray) -> np.ndarray:
        """What the pairs have in the products of the scores of the weighted phenotypes with those of the traits: weights x (features x
        annotations) x traits."""
        return np.stack([np.repeat(self.found.products(one, phenotype)[:2], annotations.shape[1], axis=0)
                         for one in np.split(self.weighted, 2, axis=1)])

    def trait(self, phenotype: np.ndarray, genetic: bool = True) -> dict[str, Any]:
        """What the moments of a trait say about the related people, with the part of the pairs in them (0 in those of G and G×E without
        `genetic`)."""
        e = self.environment
        products = np.column_stack([np.ones_like(e), e * e, 2.0 * e])
        return {**self.entry, "fourth_moments": fourth_moments(self.relatives, products).tolist(),
                "moments": (self.found.products(phenotype[:, None], phenotype[:, None])[:, 0]
                            * np.repeat([float(genetic), 1.0], len(KERNELS))).tolist()}


def reference_entry(relatives: Relatives, inputs: ContextInputs, genotypes, devices: Sequence[str], threads: int | None,
                    log: Callable[[str], None]) -> dict[str, Any]:
    """What a reference says about its related people, from one pass over `genotypes`. `inputs` asks for the pairs."""
    pairs = OneContextPairs(relatives, inputs.rows, inputs.context, inputs.covariates, threads, log)
    if relatives.pairs:
        feature_pass(devices or ("cpu",), genotypes, inputs, lambda start, stop, facts: pairs.add(facts["packed"], *facts["pairs"]),
                     free_bytes=free_device_memory(devices), reader_threads=max(1, min(16, threads or 4)))
    pairs.finish()
    return pairs.entry
