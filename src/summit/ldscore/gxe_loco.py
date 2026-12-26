"""Scores of G and G×E on the traits less what the other chromosomes predict (summit sumstats gxe --loco).

For a trait y after its fixed effects and a variant of chromosome c, the features X and W = E * X are multiplied with r_c = y - L_c g_c,
where L_c has the predictors of the other chromosomes (summit.core.loco) and their products with E, and g_c their least-squares slopes.
With one slope for everyone, effects that grow with E in proportion would keep the part of the correlation between chromosomes that is
in E L_c, and G the smaller part, which makes G×E too large next to G. The products of
different people keep the effects of chromosome c, on the scale of y, and lose the noise of what L_c explains. The products of each person with
themselves belong to the noise. They have the sums of squares of r_c, and a fit needs those of y, on which N×E and the residual variance are
estimated. The fit subtracts from each squared score, both for y'y = the residual rank,

    X: (r_c'r_c - y'y) / rank,        W: sum E^2 (r_c^2 - y^2) / sum E^2,

the column REL_M of the tables. With --pairs it also holds the products of the listed pairs of related people, those of this chromosome's
genotypes and of r_c. The products of the weighted phenotypes of the person-level moments (summit.context.person_level) with r_c are
brought to those with y in the same way.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..context.related import RelatedPairs
from ..core.loco import LocoStore, Predictions, slopes, varied
from ..core.tables import TableError


class OneContextPredictors:
    """The predictors of the traits of a score pass, which `left` takes out for one chromosome after the other."""

    def __init__(self, prefix: str, traits: Sequence[str], phenotype: np.ndarray, environment: np.ndarray, fid, iid,
                 fixed: np.ndarray) -> None:
        """`phenotype` (people x traits) after the fixed effects and with the sum of squares rank, `fixed` an orthonormal basis of these
        effects with the intercept."""
        self.scores = Predictions(LocoStore(prefix), traits, fid, iid)
        lost = [name for t, name in enumerate(traits) if t not in self.scores.whole]
        if lost:
            raise TableError(f"{self.scores.store.path} lacks the predictors of some people with {lost[0]}; make them with the same "
                             "--pheno, --covar and --keep")
        self.y, self.fixed, self.environment = phenotype, fixed, np.asarray(environment, dtype=np.float64)
        self.square = np.square(self.environment)
        self.own = np.searchsorted(self.scores.whole, np.arange(len(traits)))[:, None] + [0, self.scores.whole.size]
        self.people = np.array([varied(values) for values in phenotype.T])
        self.runs: list[tuple[str, int, int]] = []
        self.explained, self.noise = [], []                                # by run: traits; the features x traits
        self.weighted: np.ndarray | None = None                            # the phenotypes of the person-level moments, by weight
        self.person: list[np.ndarray] = []                                 # by run: weights x features x traits, of these moments

    def left(self, chromosome: str) -> np.ndarray:
        raw = self.scores.others(chromosome)[:, self.scores.whole]
        raw = np.concatenate([raw, self.environment[:, None] * raw], axis=1)
        x = raw - self.fixed @ (self.fixed.T @ raw)
        return self.y - x @ slopes(x, self.y, self.own, self.people)

    def finish(self, chromosome: str, first: int, stop: int, left: np.ndarray, pairs: RelatedPairs | None) -> None:
        """End the run of the variants `first` to `stop` - 1, for which `left` was in use. `pairs` has the kernels of G and G×E of these
        variants for the related people."""
        rank = np.einsum("ij,ij->j", self.y, self.y)

        def same(products: np.ndarray) -> np.ndarray:
            return np.stack([products.sum(axis=0), self.square @ products * (rank / self.square.sum())])

        def listed(one: np.ndarray) -> np.ndarray | float:
            return 0.0 if pairs is None else pairs.products(one, left)

        self.explained.append(1.0 - np.einsum("ij,ij->j", left, left) / rank)
        self.noise.append((same(np.square(left) - np.square(self.y)) + listed(left)) / rank)
        if self.weighted is not None:
            self.person.append(np.stack([same(one * (left - self.y)) + listed(one) for one in np.split(self.weighted, 2, axis=1)]))
        self.runs.append((chromosome, first, stop))

    def left_out(self, t: int) -> np.ndarray:
        """What a fit subtracts from the squared scores of trait t: features x variants."""
        return np.repeat(np.stack([noise[:, t] for noise in self.noise], axis=1), [stop - first for _, first, stop in self.runs], axis=1)

    def person_left_out(self, annotations: np.ndarray) -> np.ndarray:
        """What the products of the scores of the weighted phenotypes with those of the traits hold besides what a fit takes them for:
        weights x (features x annotations) x traits."""
        mass = np.stack([annotations[first:stop].sum(axis=0) for _, first, stop in self.runs]) / annotations.sum(axis=0)
        products = np.einsum("ca,cwft->wfat", mass, np.stack(self.person))
        return products.reshape(products.shape[0], -1, products.shape[3])

    def entry(self, t: int) -> dict[str, Any]:
        store = self.scores.store
        made = {key: store.manifest.get(key) for key in ("summit_version", "created", "scores_sha256", "variants", "method")}
        return {"directory": store.path.name, **{k: v for k, v in made.items() if v is not None},
                "predictors": [store.traits[self.scores.used[k]] for k in self.scores.whole], "chromosomes": [c for c, _, _ in self.runs],
                "variance_explained": [float(share[t]) for share in self.explained]}
