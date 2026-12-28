"""The factor model of a genetic covariance matrix: G = L F L' + S.

L holds the loadings of the traits on the factors, F the correlations of the factors, whose variances are 1, and S the genetic
variances of single traits, with the covariances of the pairs that are allowed one. The entries of G on and above the diagonal are
fitted by least squares, each weighted by the inverse of its jackknife variance.

The specific variances are not bounded, so that the errors of an estimate near 0 stay regular. A negative one says that the
model puts more of the trait's variance on the factors than the trait has.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import qr
from scipy.optimize import least_squares

UNIDENTIFIED = 1e-4                                  # smallest singular value, relative to the largest, of the scaled derivatives


class FactorError(ValueError):
    """A factor model that cannot be fitted, with the reason."""


@dataclass(frozen=True)
class Design:
    """Which parameters are free. pattern: traits x factors, True where a trait may load; correlated: the factors may be correlated;
    together: pairs of traits (positions) whose specific parts may be correlated."""
    pattern: np.ndarray
    correlated: bool = False
    together: tuple = ()
    exploratory: bool = False

    @classmethod
    def exploring(cls, R: np.ndarray, factors: int, together=()) -> "Design":
        """Every trait may load on every factor, for a matrix R of genetic correlations. The factors are uncorrelated, and one trait
        loads on the first factor only, a second one on the first two, and so on. This fixes the rotation without restricting G. The
        traits that do so are chosen to be as different as possible."""
        pivots = qr(principal(R, factors).T, pivoting=True, mode="r")[1]
        pattern = np.ones((len(R), factors), dtype=bool)
        for factor in range(factors):
            pattern[pivots[factor], factor + 1:] = False
        return cls(pattern, False, tuple(together), True)

    @property
    def traits(self) -> int:
        return self.pattern.shape[0]

    @property
    def factors(self) -> int:
        return self.pattern.shape[1]

    @property
    def loading_at(self) -> tuple:
        return np.nonzero(self.pattern)

    @property
    def correlation_at(self) -> tuple:
        return np.triu_indices(self.factors, 1) if self.correlated else (np.zeros(0, int),) * 2

    @property
    def parameters(self) -> int:
        return self.loading_at[0].size + self.correlation_at[0].size + self.traits + len(self.together)

    @property
    def df(self) -> int:
        return self.traits * (self.traits + 1) // 2 - self.parameters

    def split(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(L, F, S) of a vector of parameters."""
        at, pair = self.loading_at, self.correlation_at
        L, F = np.zeros(self.pattern.shape), np.eye(self.factors)
        a, b = at[0].size, at[0].size + pair[0].size
        L[at] = t[:a]
        F[pair] = F[pair[::-1]] = t[a:b]
        S = np.diag(t[b: b + self.traits])
        for value, (i, j) in zip(t[b + self.traits:], self.together):
            S[i, j] = S[j, i] = value
        return L, F, S

    def join(self, L: np.ndarray, F: np.ndarray, S: np.ndarray) -> np.ndarray:
        return np.concatenate([L[self.loading_at], F[self.correlation_at], np.diag(S), [S[i, j] for i, j in self.together]])

    def implied(self, t: np.ndarray) -> np.ndarray:
        L, F, S = self.split(t)
        return L @ F @ L.T + S

    def derivatives(self, t: np.ndarray, entries: tuple) -> np.ndarray:
        """Of the entries (i, j) of G by the parameters."""
        L, F, _ = self.split(t)
        (i, j), LF = entries, L @ F
        trait, factor = self.loading_at
        parts = [(i[:, None] == trait) * LF[j][:, factor] + (j[:, None] == trait) * LF[i][:, factor]]
        m, n = self.correlation_at
        parts.append(L[i][:, m] * L[j][:, n] + L[i][:, n] * L[j][:, m])
        parts.append(((i == j)[:, None] & (i[:, None] == np.arange(self.traits))).astype(float))
        for a, b in self.together:
            parts.append((((i == a) & (j == b)) | ((i == b) & (j == a)))[:, None].astype(float))
        return np.concatenate(parts, axis=1)


@dataclass
class Fitted:
    design: Design
    t: np.ndarray
    loss: float                                      # weighted residual sum of squares
    scaled: np.ndarray = field(repr=False, default=None)     # weighted derivatives at the solution, entries x parameters
    settled: bool = True                             # whether the solver reached a minimum

    @property
    def matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.design.split(self.t)


def fit(G: np.ndarray, variance: np.ndarray, design: Design, start: np.ndarray | None = None) -> Fitted:
    """Least squares over the entries on and above the diagonal, each divided by its variance. The fit runs on the scale of genetic
    correlations, where the parameters have similar sizes. From a `start` close to the solution, as for a matrix without one jackknife
    block, a few Gauss-Newton steps are enough, and the general solver takes over when they are not."""
    entries = np.triu_indices(design.traits)
    size = np.sqrt(np.diag(G))
    unit = np.outer(size, size)[entries]
    weight, y = unit / np.sqrt(variance[entries]), G[entries] / unit
    into = design.join(np.repeat(size[:, None], design.factors, 1), np.ones((design.factors,) * 2), np.outer(size, size))
    residual = lambda t: weight * (design.implied(t)[entries] - y)
    slope = lambda t: weight[:, None] * design.derivatives(t, entries)
    if start is None:
        guess = first_guess(G / np.outer(size, size), design)
    else:
        guess = start / into
        near = _steps(residual, slope, guess)
        if near is not None:
            t, r, J = near
            return Fitted(design, t * into, float(r @ r), J)
    found = least_squares(residual, guess, jac=slope, method="trf", x_scale="jac", xtol=1e-10, ftol=1e-12, gtol=1e-10, max_nfev=500)
    return Fitted(design, found.x * into, 2.0 * float(found.cost), found.jac, found.status > 0)


def _steps(residual, slope, t: np.ndarray, most: int = 60):
    """(t, residuals, derivatives) after Gauss-Newton steps from t; None when they do not settle, or the first one is large."""
    r = residual(t)
    for k in range(most):
        J = slope(t)
        size = np.linalg.norm(J, axis=0)
        if not np.all(size > 0):
            return None
        scaled = J / size
        try:                                         # the solution is where J'r = 0, so that the products only have to give a good step
            step = np.linalg.solve(scaled.T @ scaled, -(scaled.T @ r)) / size
        except np.linalg.LinAlgError:
            return None
        if not np.abs(step).max() < 0.2:
            return None
        t = t + step
        r = residual(t)
        if np.abs(step).max() < 1e-7:
            return t, r, slope(t)
    return None


def identified(f: Fitted) -> bool:
    """Whether the matrix determines every parameter near the solution."""
    norms = np.linalg.norm(f.scaled, axis=0)
    if not np.all(norms > 0):
        return False
    size = np.linalg.svd(f.scaled / norms, compute_uv=False)
    return size.size >= f.design.parameters and size[-1] > UNIDENTIFIED * size[0]


def principal(R: np.ndarray, factors: int, rounds: int = 25) -> np.ndarray:
    """Loadings from the leading eigenvectors of a correlation matrix whose diagonal is what the factors explain of each trait."""
    R, explained = R.copy(), np.minimum(np.abs(R - np.diag(np.diag(R))).max(axis=0), 0.95)
    for _ in range(rounds):
        np.fill_diagonal(R, explained)
        values, vectors = np.linalg.eigh(R)
        L = vectors[:, ::-1][:, :factors] * np.sqrt(np.maximum(values[::-1][:factors], 1e-4))
        explained = np.minimum(np.square(L).sum(axis=1), 0.98)
    return L


def first_guess(R: np.ndarray, design: Design) -> np.ndarray:
    """Starting values from a matrix of genetic correlations."""
    K, m = design.traits, design.factors
    if design.exploratory:
        L = principal(R, m)
        first = np.argsort(design.pattern.sum(axis=1), kind="stable")[: m - 1]       # the traits that do not load on every factor
        L = L @ np.linalg.qr(np.column_stack([L[first].T, np.eye(m)]))[0]            # turned to the pattern
        F = np.eye(m)
    else:
        L, F = np.zeros((K, m)), np.eye(m)
        for f in range(m):
            on = np.flatnonzero(design.pattern[:, f])
            share = design.pattern[on].sum(axis=1)
            L[on, f] = principal(R[np.ix_(on, on)], 1)[:, 0] / np.sqrt(share) if on.size > 1 else 0.7
            if L[on, f].sum() < 0:
                L[on, f] *= -1.0
        for a, b in zip(*design.correlation_at):
            i, j = design.pattern[:, a] & ~design.pattern[:, b], design.pattern[:, b] & ~design.pattern[:, a]
            products = np.outer(L[i, a], L[j, b])
            if products.size:
                F[a, b] = F[b, a] = np.clip((products * R[np.ix_(i, j)]).sum() / np.square(products).sum(), -0.8, 0.8)
    S = np.diag(np.maximum(1.0 - np.einsum("ia,ab,ib->i", L, F, L), 0.05))
    for i, j in design.together:
        S[i, j] = S[j, i] = R[i, j] - L[i] @ F @ L[j]
    return design.join(L, F, S)


def oblimin(L: np.ndarray, starts: int = 12, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Loadings on correlated factors with few large values for each trait, and the correlations of the factors: the direct quartimin
    rotation, which minimizes the products of the squared loadings of two factors, by the projected gradient (Jennrich 2002). The rows
    are divided by their length during the rotation, so that traits with small loadings count as much as others."""
    K, m = L.shape
    if m == 1:
        return L * (1.0 if L.sum() >= 0 else -1.0), np.eye(1)
    length = np.maximum(np.linalg.norm(L, axis=1, keepdims=True), 1e-12)
    A, rng, best = L / length, np.random.default_rng(seed), None

    def value(T):
        rotated = np.linalg.solve(T, A.T).T
        square = rotated ** 2
        others = square.sum(axis=1, keepdims=True) - square
        return rotated, float((square * others).sum()) / 4.0, rotated * others

    for attempt in range(starts):
        T = np.linalg.qr(rng.standard_normal((m, m)))[0] if attempt else np.eye(m)
        step = 1.0
        rotated, now, slope = value(T)
        for _ in range(1000):
            gradient = -(rotated.T @ slope @ np.linalg.inv(T)).T
            along = gradient - T * (T * gradient).sum(axis=0)
            size = float(np.linalg.norm(along))
            if size < 1e-8:
                break
            step *= 2.0
            for _ in range(40):
                X = T - step * along
                X = X / np.linalg.norm(X, axis=0)
                rotated_x, then, slope_x = value(X)
                if then < now - 0.5 * size ** 2 * step:
                    break
                step /= 2.0
            else:
                break
            T, rotated, now, slope = X, rotated_x, then, slope_x
        if best is None or now < best[0] - 1e-10:
            best = now, T
    T = best[1]
    out, F = np.linalg.solve(T, A.T).T * length, T.T @ T
    order = np.argsort(-np.square(out).sum(axis=0), kind="stable")
    out, F = out[:, order], F[np.ix_(order, order)]
    sign = np.where(out.sum(axis=0) < 0, -1.0, 1.0)
    return out * sign, F * np.outer(sign, sign)
