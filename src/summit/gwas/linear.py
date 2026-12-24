"""Least squares of a trait on its covariates and one variant, from sums over people. Written for NumPy and CuPy.

Over the people of a trait with a call at the variant, with y the trait's residual after the covariates Z (over all its
people), x the allele count and H = Z'Z:

    xPx = x'x - w'H^-1 w,   u = x'y - w'H^-1 f,   yPy = y'y - f'H^-1 f,   w = Z'x,  f = Z'y,   beta = u / xPx.

Without missing calls f = 0. A covariate can lose its variation when the missing calls are dropped, as the indicator of a
genotyping batch does at a variant without any call in that batch. It is then left out for this variant and the residual
degrees of freedom count the covariates that remain.
"""
from __future__ import annotations

import numpy as np

KEPT_VARIATION = 1e-9                   # least share of a covariate's variation (after those before it) that must remain


def linear_statistics(xp, u, xpx, ypy, n, s, ss, rank, vif):
    """Effect and standard error per allele, NaN where the variant cannot be tested: no variation left, or an inflation of
    its variance by the covariates above `vif`. `n`, `s` and `ss` are the number of people, the sum and the sum of squares
    of the minor-allele count; `rank` counts the covariates and the intercept. Arrays of one shape."""
    centered = ss - s * s / xp.maximum(n, 1.0)
    ok = (n > rank + 1) & (centered > 1e-8) & (xpx > 1e-9 * xp.maximum(ss, 1.0))
    ok &= xp.where(ok, centered / xp.where(ok, xpx, 1.0), np.inf) <= vif
    ok &= xp.isfinite(u) & xp.isfinite(xpx) & xp.isfinite(ypy)
    safe = xp.where(ok, xpx, 1.0)
    beta = xp.where(ok, u / safe, np.nan)
    df = n - rank - 1.0
    rss = ypy - beta * u
    se = xp.where(ok, xp.sqrt(xp.maximum(rss, 0.0) / xp.where(ok, df, 1.0) / safe), np.nan)
    return beta, se, centered
