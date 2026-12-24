"""Fine-mapping on top of the many small effects of a region.

Every variant has a small effect besides the few large ones: theta = sparse + small, small_j ~ N(0, scale * shape_j).
`shape` is what the genome-wide partitioned heritability predicts for each variant (n times its per-variant variance), and
`scale` is one number for the region, because regions differ and because the genome-wide variance also holds the large
effects. The scale is estimated from the region's own likelihood with a log-normal prior centred on the genome-wide value.

With D = diag(scale * shape), the statistics have the covariance Omega = noise * R + R D R, and one factorization gives the
canonical statistics of effects.py, for a singular R as well:

    A = noise * I + D^1/2 R D^1/2,   H = D^-1/2 (I - noise * A^-1) D^-1/2,   u = D^-1/2 A^-1 D^1/2 z.

For given scale and noise the log-likelihood of the region is, with n people and up to a constant,

    -n/2 (log noise + 1/noise) + z' D^1/2 A^-1 D^1/2 z / (2 noise) - log det(A / noise) / 2 + (the bound of effects.py),

and its derivative in log(scale), with w = u - H theta, is sum_j D_j (E w_j^2 - H_jj) / 2 with expected information
sum_jk D_j D_k H_jk^2 / 2. The search is Fisher scoring on that derivative, and `region` keeps the best point it visits.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import lapack

from . import effects as single
from .effects import Fit, FitError

LOG_SD = np.log(3.0)                                 # prior spread of a region's scale around the genome-wide value
TILE = 2048
NEGLIGIBLE = 1e-3                                    # largest relative change of a variance that is left out


@dataclass
class Background:
    fit: Fit
    other: Fit | None                                # the same model under the prior `compare`
    scale: float                                     # of the region, 1 = the genome-wide value
    noise: float
    objective: float
    inflation: float                                 # what the small effects add to the mean chi-square
    settled: bool
    trace: list                                      # scale, noise, objective and next step of each round


def matters(R, shape, noise: float) -> bool:
    """Whether the background can change the variance of any direction by more than NEGLIGIBLE."""
    root = np.sqrt(shape)
    size = sum(float(np.square((R[a: a + TILE] * root[a: a + TILE, None]) * root).sum()) for a in range(0, len(R), TILE))
    return np.sqrt(size) > NEGLIGIBLE * noise


def inflation(R, variance) -> float:
    """Mean over variants of sum_k variance_k R_jk^2."""
    return float(np.mean(np.concatenate([np.square(R[rows], dtype=np.float64) @ variance for rows in _tiles(len(R))])))


def _diagonal(A, xp):
    index = xp.arange(len(A))
    return index, index


def _tiles(p: int):
    return [slice(a, min(p, a + TILE)) for a in range(0, p, TILE)]


def invert(A, xp=np):
    """(inverse of a symmetric positive definite matrix, its log determinant). A is overwritten."""
    if xp is not np:
        return _invert_on_gpu(A, xp)
    factor, info = lapack.dpotrf(A.T if A.flags.c_contiguous else A, lower=0, overwrite_a=1, clean=0)
    if info:
        raise FitError("the background covariance is not positive definite; the LD matrix is not positive semidefinite")
    determinant = 2.0 * float(np.log(np.diagonal(factor)).sum())
    inverse, info = lapack.dpotri(factor, lower=0, overwrite_c=1)
    if info:
        raise FitError("the background covariance is singular")
    inverse, tiles = inverse.T, _tiles(len(inverse))
    for i, rows in enumerate(tiles):                 # only the lower triangle was formed
        block = inverse[rows, rows]
        inverse[rows, rows] = np.tril(block) + np.tril(block, -1).T
        for columns in tiles[:i]:
            inverse[columns, rows] = inverse[rows, columns].T
    return inverse, determinant


def _invert_on_gpu(A, xp):
    from cupyx.scipy.linalg import solve_triangular
    factor = xp.linalg.cholesky(A)
    if not bool(xp.isfinite(factor.diagonal()).all()):
        raise FitError("the background covariance is not positive definite; the LD matrix is not positive semidefinite")
    determinant = 2.0 * float(xp.log(factor.diagonal()).sum())
    A[...] = 0
    A[_diagonal(A, xp)] = 1
    root = solve_triangular(factor, A, lower=True, overwrite_b=True, check_finite=False)
    del factor
    return root.T @ root, determinant


class _Point:
    """The canonical statistics at one scale and noise, and what the scale's derivative needs."""

    def __init__(self, R, z, shape, scale: float, noise: float, people: float, xp) -> None:
        p = len(z)
        self.D = scale * shape
        root = xp.sqrt(self.D)
        A = xp.empty((p, p), dtype=xp.float64)
        for rows in _tiles(p):
            A[rows] = xp.asarray(R[rows], dtype=xp.float64) * root[rows, None] * root
        A[_diagonal(A, xp)] += noise
        A, determinant = invert(A, xp)
        pulled = A @ (root * z)
        self.u = pulled / root
        self.constant = (-0.5 * people * (np.log(noise) + 1.0 / noise) + 0.5 * float(pulled @ (root * z)) / noise
                         - 0.5 * (determinant - p * np.log(noise)) - 0.5 * (np.log(scale) / LOG_SD) ** 2)
        A *= -noise
        A[_diagonal(A, xp)] += 1.0
        self.weighted = xp.zeros(p)                  # sum_j D_j H_jk^2
        for rows in _tiles(p):
            A[rows] /= root
            A[rows] /= root[rows, None]
            self.weighted += self.D[rows] @ xp.square(A[rows])
        self.H, self.scale, self.noise, self.people = A, scale, noise, people

    def search(self, z, fit: Fit) -> tuple[float, float]:
        """(Fisher-scoring step of the log scale, the noise that maximizes the likelihood given the effects)."""
        diagonal = self.H.diagonal()
        moments = (fit.probability * fit.second).sum(axis=0)
        mean = fit.effects.sum(axis=0)
        left = self.u - fit.products.sum(axis=0)     # w at the posterior mean
        spread = float(moments @ self.weighted) - float((self.D * fit.products ** 2).sum())
        gradient = 0.5 * (float(self.D @ left ** 2) + spread - float(self.D @ diagonal)) - np.log(self.scale) / LOG_SD ** 2
        information = 0.5 * float(self.D @ self.weighted) + 1.0 / LOG_SD ** 2
        # E|y - X (sparse + small)|^2, with the small effects at their posterior given the sparse ones
        whole = mean + self.D * left
        energy = float(moments @ diagonal) - float((fit.effects * fit.products).sum())
        squares = (self.people - float(whole @ z) - self.noise * float(whole @ left)
                   + self.noise * (energy - spread) + self.noise * float(self.D @ diagonal))
        return gradient / information, squares / self.people


def region(R, z, shape, weights, plain: Fit, *, people: float, compare=None, purity: float = 0.5, coverage: float = 0.95,
           xp=np, rounds: int = 8, say=None) -> Background:
    """Fit the sparse effects and the region's background scale together, starting from the plain fit.

    R (p x p, float32) stays in host memory; one p x p matrix of double precision is held besides it. `compare`: prior
    weights of a second fit at the final scale."""
    scale, noise, effects = 1.0, plain.noise, len(plain.scale)
    z, shape = xp.asarray(z, dtype=xp.float64), xp.asarray(shape, dtype=xp.float64)
    current, trace, best, point = plain, [], (-np.inf, 1.0), None
    for number in range(1, rounds + 1):
        point = None                                 # frees the matrix of the last round
        point = _Point(R, z, shape, scale, noise, people, xp)
        current = single.fit(point.H, point.u, weights, effects=effects, start=current, xp=xp)
        step, next_noise = point.search(z, current)
        value = current.objective + point.constant
        trace.append(dict(scale=scale, noise=noise, objective=value, step=step))
        settled = abs(step) < 0.1 and abs(next_noise / noise - 1.0) < 0.005
        if settled or number == rounds:
            break
        if value < best[0] - 0.01:                   # the last step went too far
            scale = float(np.sqrt(scale * best[1]))
            continue
        best = value, scale
        scale *= float(np.exp(np.clip(step, -1.5, 1.5)))
        noise = next_noise
    sets = [s.members for s in single.credible_sets(current, R, coverage=coverage, purity=purity)]
    fresh = single.fit(point.H, point.u, weights, effects=effects, xp=xp)
    current = max(current, fresh, key=lambda f: f.objective)
    current = single.refine(point.H, point.u, weights, current, sets, effects=effects, xp=xp, say=say)
    other = None if compare is None else single.fit(point.H, point.u, compare, effects=effects, start=current, xp=xp)
    variance = point.D if xp is np else point.D.get()
    return Background(current, other, scale, noise, current.objective + point.constant, inflation(R, variance), settled,
                      trace)
