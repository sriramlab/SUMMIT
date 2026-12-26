"""Related people in the models of genetic effects across contexts (--pairs).

With functions phi_q of the contexts, the projection P off the fixed effects and the genotype g_j of variant j, a model has the
features f_jq = s_j P (phi_q g_j) and, for each annotation and pair t = (q, r), the kernel

    K_t = kappa_t / 2 sum_j (f_jq f_jr' + f_jr f_jq') / M        (kappa = 1 for q = r and 2 otherwise).

The moments y'K_t y and tr(K_t K_u) of a fit are sums over pairs of people. Whatever relatives share beyond the variants (rare
variants, a household, the environment of a family) enters the products y_a y_b of the pairs listed, also when it acts through a
context that relatives share. These pairs are therefore left out of both sides, and nothing is assumed about them:

    y'K_t y - sum K_t(a, b) y_a y_b,        tr(K_t K_u) - sum K_t(a, b) K_u(a, b),        over the listed pairs, both ways round.

K_t(a, b) is what the genotypes show, formed in the pass over them (`FeaturePairs`). It averages over every variant and stands for
each annotation, because relatives share the same part of the genome in all of them. The moments of a person with themselves, from
which the residual terms are estimated, keep everyone.

Three terms of the standard errors are sums over people that take their contributions to be independent (`person_level`,
`fourth_moments`). With relatives each gains the products of the contributions of the two people of a pair, as in a sandwich
estimator with clusters.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .. import gwascore
from ..core.relatives import Relatives, digest

PAIRS = 1 << 12                         # at a time, for the products of their fixed effects


class FeaturePairs:
    """sum_j f_jq(a) f_jr(b) of each listed pair (a, b) over the variants of a pass. Functions whose features have the same scale s_j
    form a group, and q and r are functions of one group."""

    def __init__(self, relatives: Relatives, rows: np.ndarray, fixed: np.ndarray, groups: Sequence[np.ndarray], threads: int = 1) -> None:
        """`rows` are the people analysed as positions in the genotype file, `fixed` (people x R) an orthonormal basis of the fixed
        effects with the intercept, and `groups` the functions, each people x functions."""
        people = relatives.people
        self.relatives, self.threads = relatives, max(1, int(threads))
        self.first, self.second = (np.searchsorted(people, side) for side in (relatives.first, relatives.second))
        place = np.asarray(rows, dtype=np.int64)[people]
        self.byte, self.shift = (place // 4).astype(np.uint32), (2 * (place % 4)).astype(np.uint8)
        self.fixed, self.groups = np.asarray(fixed, float)[people], [np.asarray(group, float)[people] for group in groups]
        width = [group.shape[1] * self.fixed.shape[1] for group in self.groups]
        self.products = [np.zeros(relatives.pairs) for _ in groups]
        self.toward, self.square = [np.zeros((people.size, w)) for w in width], [np.zeros((w, w)) for w in width]
        self.variants = np.zeros(len(self.groups), np.int64)

    def add(self, packed: np.ndarray, mean: np.ndarray, scale: np.ndarray, cross: Sequence[np.ndarray]) -> None:
        """Add variants. Their genotypes are the counts of .bim column-5 alleles less `mean`, times `scale` (groups x variants, 0 for a
        variant that is not used), with 0 at a missing call; `cross` has U'(phi_q g_j) for each group, functions x R x variants."""
        for k, (own, products) in enumerate(zip(scale, cross)):
            self.variants[k] += np.count_nonzero(own)
            if not self.relatives.pairs:
                continue
            coefficient = np.ascontiguousarray(products.reshape(-1, len(packed)).T, dtype=np.float64)
            self.square[k] += coefficient.T @ coefficient
            gwascore.pair_products(np.ascontiguousarray(packed), self.byte, self.shift, np.ascontiguousarray(mean, dtype=np.float64),
                                   np.ascontiguousarray(own, dtype=np.float64), coefficient, self.first, self.second,
                                   self.products[k], self.toward[k], self.threads)

    def kernels(self, terms: Sequence[tuple[int, int, int, float]]) -> "RelatedPairs":
        """K_t(a, b) for the components `terms`, each a group, two of its functions q and r, and kappa."""
        out = np.zeros((len(terms), self.relatives.pairs))
        for lo in range(0, self.relatives.pairs, PAIRS):
            a, b = self.first[lo: lo + PAIRS], self.second[lo: lo + PAIRS]
            for k, (phi, toward, square) in enumerate(zip(self.groups, self.toward, self.square)):
                q, r = phi.shape[1], self.fixed.shape[1]
                ua, ub = self.fixed[a], self.fixed[b]
                own = np.einsum("pi,pj,p->pij", phi[a], phi[b], self.products[k][lo: lo + PAIRS])
                own -= np.einsum("pi,pjx,px->pij", phi[a], toward[a].reshape(-1, q, r), ub)
                own -= np.einsum("pj,pix,px->pij", phi[b], toward[b].reshape(-1, q, r), ua)
                both = (ua @ square.reshape(q, r, q, r).transpose(1, 0, 2, 3).reshape(r, -1)).reshape(-1, q, q, r)
                own += np.einsum("pijx,px->pij", both, ub)
                own /= max(self.variants[k], 1)
                for t, (group, i, j, factor) in enumerate(terms):
                    if group == k:
                        out[t, lo: lo + PAIRS] = 0.5 * factor * (own[:, i, j] + own[:, j, i])
        return RelatedPairs(self.relatives, out)


class RelatedPairs:
    """The part of the listed pairs in the moments of a model. `kernels` has K_t(a, b), components x pairs."""

    def __init__(self, relatives: Relatives, kernels: np.ndarray) -> None:
        self.relatives, self.kernels = relatives, kernels

    def products(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """sum K_t(a, b) u_a v_b over the pairs, both ways round, for each column of u and v: components x columns."""
        a, b = self.relatives.first, self.relatives.second
        return self.kernels @ (u[a] * v[b] + u[b] * v[a])

    def gram(self) -> np.ndarray:
        """sum K_t(a, b) K_u(a, b) over the pairs, both ways round: components x components."""
        return 2.0 * self.kernels @ self.kernels.T

    def entry(self, additive: int, log=None) -> dict:
        """What an output says about the related people. Component `additive` has the relatedness that the genotypes show."""
        listed, found = self.relatives.relatedness, None
        if listed.size:
            found = float(listed @ self.kernels[additive] / (listed @ listed))
            if log:
                log(f"{self.relatives.pairs} pair(s) of related people among those analysed, {self.relatives.people.size} people; the "
                    f"genotypes show {found:.2f} times the relatedness listed")
                if not 0.8 < found < 1.25:
                    log("WARNING: the genotypes do not show the relatedness that --pairs lists; check that its column holds what its "
                        "name says and that its people are those of the genotype files")
        return {"pairs": self.relatives.pairs, "people": int(self.relatives.people.size), "pairs_sha256": digest(self.relatives),
                "genotype_relatedness": found}


def person_level(relatives: Relatives, phenotypes: np.ndarray, residual_basis: np.ndarray, functions: np.ndarray, eps: np.ndarray,
                 s_ff: np.ndarray, w_fh: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The person-level sums of `summit.context.person_level` with relatives: the contribution f(i) eps_i of person i becomes that of i
    and of the relatives of i in one of its two places. Returns what this adds to the weighted phenotypes f eps y of the people with
    relatives (people x functions x traits), s_ff and w_fh."""
    people = relatives.people
    own = functions[people][:, :, None] * eps[people][:, None, :]
    listed = relatives.matrix.copy()
    listed.data[:] = 1.0
    others = (listed @ own.reshape(people.size, -1)).reshape(own.shape)
    y = phenotypes[people]
    return (others * y[:, None, :], s_ff + np.einsum("iat,ibt->tab", own, others, optimize=True),
            w_fh + np.einsum("iat,ih,it->tah", others, residual_basis[people], y * y, optimize=True))


def fourth_moments(relatives: Relatives, products: np.ndarray) -> np.ndarray:
    """What relatives add to the sums over people of u u' (products of contexts, people x products) in the covariance between SNP
    blocks (`summit.context.crossblock_signal`): sum S(a, b)^2 u_a u_b' both ways round, because the squared genetic values of two
    relatives have the correlation S(a, b)^2."""
    a, b = relatives.first, relatives.second
    one_way = products[a].T @ (products[b] * np.square(relatives.relatedness)[:, None])
    return one_way + one_way.T
