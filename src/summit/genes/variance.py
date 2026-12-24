"""P values of a set of variants: of its burden, of SKAT (Wu et al. 2011) and of ACAT-V (Liu et al. 2019), which let the effects
of the variants differ in size and direction. All rest on the scores of the least-squares model, for 0/1 traits too.

A score sums the residuals of a few carriers, so that it is far from normal when the trait is skewed, has heavy tails or is 0/1.
Without an effect the carriers are a random draw of people, and the distribution of their sum follows from that of the
residuals by the saddlepoint approximation (cumulants). Each score is replaced by the normal score with the same P value.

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
from .burden import Sets
from .pairs import Designs

FEW = 10                             # minor alleles up to which variants enter as one
POINTS, BEND, REACH, CELLS = 160, 5.0, 40.0, 2048   # the table of the cumulants; the compiled code has the same BEND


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


def cumulants(residuals: np.ndarray, observed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The cumulant generating function K(s) = log mean exp(s r) of the residuals (columns) of the people of each trait, with K'
    and K'', at POINTS values of s on either side of 0. They reach the s at which the most extreme residual, r_max, has all the
    weight: s r_max = REACH, against the logarithm of the number of people."""
    T, step = residuals.shape[1], np.sinh(np.linspace(0.0, BEND, POINTS + 1)[1:]) / np.sinh(BEND)
    scale, table = np.empty((T, 2)), np.zeros((T, 2 * POINTS + 1, 3))
    for t in range(T):
        r = residuals[observed[:, t], t]
        low, high = r.min(), r.max()
        cell = np.minimum((r - low) * (CELLS / (high - low)), CELLS - 1).astype(np.int64)     # people with nearly the same residual
        people = np.bincount(cell, minlength=CELLS)
        mean = (np.bincount(cell, r, CELLS)[people > 0] / people[people > 0])
        share = people[people > 0] / r.size
        scale[t] = REACH / -low, REACH / high
        s = np.r_[-scale[t, 0] * step[::-1], 0.0, scale[t, 1] * step]
        exponent = np.outer(s, mean)
        top = exponent.max(axis=1)
        weight = np.exp(exponent - top[:, None]) * share
        total = weight.sum(axis=1)
        first = weight @ mean / total
        table[t] = np.column_stack([top + np.log(total), first, weight @ mean ** 2 / total - first ** 2])
        table[t, POINTS] = 0.0, 0.0, r.var()
    return scale, table


def set_tests(setup, sets: Sets, carriers: Carriers, designs: Designs, threads: int) -> SetTests:
    value, df, acat, burden = (np.empty((len(sets), setup.P)) for _ in range(4))
    scaled = np.ascontiguousarray(setup.Ytilde / np.sqrt(designs.residual))
    entered = np.empty(len(sets), np.int64)
    gwascore.gene_variance(carriers.ptr, carriers.people, carriers.copies, (carriers.minor <= FEW).astype(np.uint8),
                           sets.row_ptr, sets.variants(), scaled, designs.observed, designs.design.astype(np.int32),
                           setup.Z, designs.inverse, *cumulants(scaled, setup.obs), value, df, acat, burden, entered, threads)
    return SetTests(burden, np.where(df > 0, special.chdtrc(np.where(df > 0, df, 1.0), np.nan_to_num(value)), value), acat, entered)
