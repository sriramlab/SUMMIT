"""Covariate (fixed-effect) designs with one rank rule for every command.

The rule: columns are standardized, an intercept is added, and a column-pivoted QR factorization keeps the columns whose
pivots exceed ``max(n, p) * eps * |R_00|``. Columns beyond the rank are collinear with the kept ones and are dropped by
name. The orthonormal basis of the kept columns gives projections without forming an n x n projector.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import linalg

APART = 1e-4                            # share of a column's length outside the others above which a Cholesky factor will do


@dataclass(frozen=True)
class CovariateDesign:
    """An intercept and the linearly independent covariates of a sample, standardized."""

    design: np.ndarray            # n x r, first column the intercept, F-ordered float64
    basis: np.ndarray             # n x r orthonormal basis of the same span
    names: tuple[str, ...]        # names of the r columns ("intercept" first)
    dropped: tuple[str, ...]      # covariates left out as constant or collinear
    mean: np.ndarray              # means of the kept covariates (r - 1)
    scale: np.ndarray             # standard deviations of the kept covariates (r - 1)

    @property
    def rank(self) -> int:
        return int(self.design.shape[1])

    def residualize(self, values: np.ndarray) -> np.ndarray:
        """Residuals of each column of ``values`` after least squares on the design."""
        values = np.asarray(values, dtype=np.float64)
        return values - self.basis @ (self.basis.T @ values)


def pivoted_rank(design: np.ndarray, *, rtol: float | None = None) -> tuple[int, np.ndarray]:
    """Rank and pivot order of a column-pivoted QR factorization."""
    design = np.asarray(design, dtype=np.float64)
    n, p = design.shape
    if p == 0:
        return 0, np.empty(0, dtype=np.int64)
    upper, pivot = linalg.qr(design, mode="r", pivoting=True, check_finite=False)
    diagonal = np.abs(np.diag(upper))
    scale = float(diagonal[0]) if diagonal.size else 0.0
    tolerance = (max(n, p) * np.finfo(np.float64).eps if rtol is None else float(rtol)) * scale
    return int(np.count_nonzero(diagonal > tolerance)), pivot


def inverse_factors(xp, gram, least=0.0):
    """For symmetric matrices `gram` (... x K x K): lower triangular R with R'R = gram^-1, the pivots of the factorization
    (... x K: each column's sum of squares after the columns before it), and how many columns are left out. Column k is
    left out, with a row of zeros in R, when its pivot is not above `least` (a number, or ... x K). NumPy or CuPy."""
    size = gram.shape[-1]
    least = xp.broadcast_to(xp.asarray(least, dtype=xp.float64), gram.shape[:-1])
    out, pivots = xp.zeros_like(gram), xp.zeros(gram.shape[:-1])
    lost = xp.zeros(gram.shape[:-2], dtype=xp.int32)
    for k in range(size):
        before = out[..., :k, :k]
        row = gram[..., k: k + 1, :k] @ before.swapaxes(-1, -2)
        pivot = gram[..., k, k] - xp.square(row[..., 0, :]).sum(axis=-1)
        keep = pivot > least[..., k]
        scale = keep / xp.sqrt(xp.where(keep, pivot, 1.0))
        out[..., k, :k] = -scale[..., None] * (row @ before)[..., 0, :]
        out[..., k, k] = scale
        pivots[..., k] = pivot
        lost += ~keep
    return out, pivots, lost


def separation(gram: np.ndarray) -> np.ndarray:
    """Of each column of a design with cross-products `gram`: the part of its length outside the span of the others, 1 when
    it is orthogonal to them. Zeros where rounding could hide a dependence."""
    size = np.sqrt(np.diag(gram))
    none = np.zeros(size.size)
    if not (size > 0).all():
        return none
    try:
        inverse = np.linalg.inv(np.linalg.cholesky(gram / np.outer(size, size)))
    except np.linalg.LinAlgError:
        return none
    apart = 1.0 / np.sqrt(np.square(inverse).sum(axis=0))
    return apart if (apart > APART).all() else none


def independent_columns(design: np.ndarray, *, rtol: float | None = None, first: int | None = 0) -> np.ndarray:
    """Indices (ascending) of a maximal set of linearly independent columns.

    ``first`` names a column that is always kept when it is nonzero (the intercept): the other columns are projected
    off it before their rank is found.
    """
    design = np.asarray(design, dtype=np.float64)
    p = design.shape[1]
    if p == 0:
        return np.empty(0, dtype=np.int64)
    eps = max(design.shape) * np.finfo(np.float64).eps if rtol is None else float(rtol)
    # Columns far from the span of the others need no pivoted factorization, which takes seconds for a large sample.
    gram = design.T @ design
    size = np.sqrt(np.diag(gram))
    if (separation(gram) * size > 10.0 * eps * size.max()).all():
        return np.arange(p, dtype=np.int64)
    if first is None or not np.any(design[:, first]):
        rank, pivot = pivoted_rank(design, rtol=rtol)
        return np.sort(pivot[:rank])
    others = np.delete(np.arange(p), first)
    lead = design[:, [first]] / np.linalg.norm(design[:, first])
    rest = design[:, others] - lead @ (lead.T @ design[:, others])
    if rest.shape[1] == 0 or not np.any(rest):
        return np.array([first], dtype=np.int64)
    # The tolerance is relative to the largest column of the design, so that a covariate that only repeats the
    # intercept (a residual of rounding size) counts as collinear.
    rank, pivot = pivoted_rank(rest, rtol=None if rtol is None else rtol)
    column_scale = float(np.max(np.linalg.norm(design, axis=0)))
    residual_scale = np.linalg.norm(rest[:, pivot[:rank]], axis=0)
    good = pivot[:rank][residual_scale > eps * column_scale]
    return np.sort(np.r_[first, others[good]]).astype(np.int64)


def residuals(design: np.ndarray, values: np.ndarray, gram: np.ndarray | None = None) -> np.ndarray:
    """`values` (people x columns) less their least-squares fit on independent columns. `gram` is design'design."""
    gram = design.T @ design if gram is None else gram
    if not separation(gram).all():
        basis, _ = np.linalg.qr(design)
        return values - basis @ (basis.T @ values)
    size = 1.0 / np.sqrt(np.diag(gram))
    factor = linalg.cho_factor(gram * np.outer(size, size), lower=True, check_finite=False)
    out = np.array(values, dtype=np.float64)
    for _ in range(3):                                                    # each step multiplies the error by 1e-6 or less
        out -= design @ (size[:, None] * linalg.cho_solve(factor, size[:, None] * (design.T @ out), check_finite=False))
    return out


def covariate_design(covariates: np.ndarray | None, names: Sequence[str] | None = None, *,
                     rtol: float | None = None) -> CovariateDesign:
    """Intercept plus the independent covariates, standardized, for the rows given (all values must be finite)."""
    if covariates is None:
        covariates = np.empty((0, 0))
    covariates = np.asarray(covariates, dtype=np.float64)
    if covariates.ndim != 2:
        raise ValueError("covariates must be a two-dimensional array")
    n, k = covariates.shape
    names = tuple(f"covariate{j + 1}" for j in range(k)) if names is None else tuple(names)
    if len(names) != k:
        raise ValueError("one name per covariate column is needed")
    if n < 2:
        raise ValueError("at least two people are needed")
    if k and not np.all(np.isfinite(covariates)):
        raise ValueError("covariates must be finite in the rows used")
    mean = covariates.mean(axis=0) if k else np.empty(0)
    scale = covariates.std(axis=0) if k else np.empty(0)
    constant = scale <= 1e-12 * np.maximum(np.abs(mean), 1.0)
    standardized = np.empty((n, k))
    if k:
        safe = np.where(constant, 1.0, scale)
        standardized = (covariates - mean) / safe
        standardized[:, constant] = 0.0
    full = np.column_stack([np.ones(n), standardized])
    keep = independent_columns(full[:, np.r_[0, 1 + np.flatnonzero(~constant)]], rtol=rtol, first=0)
    candidates = np.r_[0, 1 + np.flatnonzero(~constant)]
    kept = candidates[keep]
    kept_cov = kept[1:] - 1
    design = np.asfortranarray(full[:, kept])
    basis, _ = np.linalg.qr(design)
    dropped = tuple(names[j] for j in range(k) if j not in set(kept_cov.tolist()))
    return CovariateDesign(design, np.asfortranarray(basis), ("intercept",) + tuple(names[j] for j in kept_cov),
                           dropped, mean[kept_cov], scale[kept_cov])
