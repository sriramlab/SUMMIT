"""P values of a set of variants: of its burden, of SKAT (Wu et al. 2011) and of ACAT-V (Liu et al. 2019), which let the effects
of the variants differ in size and direction. All rest on the scores of the least-squares model, for 0/1 traits too.

A score sums the residuals of a few carriers, so that it is far from normal when the trait is skewed, has heavy tails or is 0/1.
Without an effect the carriers are a random draw of people who are alike, and the distribution of their sum follows from that of
the residuals by the saddlepoint approximation (cumulants). Each score is replaced by the normal score with the same P value.
A rare allele can be more frequent in one ancestry, and the trait can vary more there, as a 0/1 trait does where it is common. The
draw is therefore from the people in whom the covariates predict nearly the same variance of the trait, given how many of the
carriers are among them (strata). Relatives share alleles, which adds their pairs to the distribution.

With U_j = x_j'r / s the score of variant j, Q = sum_j U_j^2 is distributed as sum_k l_k chi2_1 without any effect, where the
l_k are the eigenvalues of X'PX. ACAT-V combines the P values of the variants, each weighted by its variance. The variants with
few minor alleles enter as one, the sum of their alleles (as in SAIGE-GENE+, Zhou et al. 2022), since the score of each alone is
far from normal. All minor alleles have the same weight: the usual weights of SKAT, the Beta(1, 25) density of the frequency,
differ by less than a fifth below 1%.

P values of SKAT come from the eigenvalues where Q is more than a standard deviation above its mean, which includes all below
about 0.1, and elsewhere from the chi-square with the same mean and variance."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import special

from .. import gwascore
from ..core.carriers import Carriers
from ..gwas.draws import centred, cumulants, strata
from .burden import Sets
from .pairs import Designs

FEW = 10                             # minor alleles up to which variants enter as one


@dataclass
class SetTests:
    burden: np.ndarray               # sets x traits, P values
    skat: np.ndarray                 # sets x traits, P values; NaN where nobody with the trait has a minor allele
    variants: np.ndarray             # ACAT-V
    tested: np.ndarray               # variants of each set that enter, those with few alleles as one


def combine(p, group, groups: int, weights=1.0) -> np.ndarray:
    """One P value for each group of them, whatever their correlation, by the Cauchy combination (Liu and Xie 2020). Missing
    ones are left out, and P values above 0.99 count as 0.99, so that one of them cannot hide a small one."""
    p = np.asarray(p, float)
    held = np.isfinite(p)
    w = np.where(held, weights, 0.0)
    p = np.where(held, np.clip(p, 1e-300, 0.99), 0.5)
    each = np.where(p < 1e-10, 1.0 / (np.pi * p), np.tan(np.pi * (0.5 - p)))  # tan loses its digits near pi / 2
    total = np.bincount(group, w, groups)
    with np.errstate(all="ignore"):
        mean = np.bincount(group, w * each, groups) / total
        out = np.where(mean > 1e10, 1.0 / (np.pi * mean), 0.5 - np.arctan(mean) / np.pi)
    return np.where(total > 0, out, np.nan)


def set_tests(setup, sets: Sets, carriers: Carriers, designs: Designs, threads: int, relatives=None) -> SetTests:
    """`relatives`: the listed pairs among the people analysed (summit.core.relatives)."""
    value, df, acat, burden = (np.empty((len(sets), setup.P)) for _ in range(4))
    scaled = np.ascontiguousarray(setup.Ytilde / np.sqrt(designs.residual))
    entered = np.empty(len(sets), np.int64)
    label, first = strata(setup, relatives)
    tables = cumulants(scaled, label, first, relatives, threads)
    gwascore.gene_variance(carriers.ptr, carriers.people, carriers.copies, (carriers.minor <= FEW).astype(np.uint8),
                           sets.row_ptr, sets.variants(), centred(scaled, label, first), designs.observed, designs.design.astype(np.int32),
                           setup.Z, designs.inverse, *tables, label, first, value, df, acat, burden, entered, threads)
    return SetTests(burden, np.where(df > 0, special.chdtrc(np.where(df > 0, df, 1.0), np.nan_to_num(value)), value), acat, entered)
