"""Predictions of a person without the trait values of the person's relatives.

The fitted value of person i, in a smoother with the matrix H, contains the trait values of i's relatives with larger weights than
those of other people, because relatives share genotypes. For a family F with the residuals e_F, the residuals of a fit without the
family are u_F = [(I - H)_FF]^-1 e_F. In a ridge regression with the relationship matrix A, H = A (A + l)^-1, this inverse is

    I + (A_FF - A_FR (A_RR + l)^-1 A_RF) / l

for the rest R of the sample. What the rest predicts of A_FF is close to a multiple of it, as relatives share the same part of what
others show of them, so that the inverse is a combination of I and of the relatedness S listed, here written as

    u = g (e + r S e),     0 <= r < 1.

No equations are solved, and u exists whatever the families are, for no eigenvalue of S is below -1. The two numbers of a fit are
those with which (I - H)_FF = (I + r S)^-1 / g has the mean h of the diagonal of H and tr(S H). The random signs w that measure
h = w'H w / n also measure the latter, for the residuals follow w as they follow a trait: E[w'S H w] = tr(S H), from which h w'S w,
the part of the diagonal of H, is taken out before the mean over probes, as it is known and has the mean 0. They are those of the fit
as it is, before the last pass too.

A prediction without the family is x_i'b - (H u)_i = x_i'b - (u - e)_i, and x_i'b - g r (S e)_i for a person without the trait.
Chromosome c has the share h_c / h of what is taken out. The covariates, with the mean f of the diagonal of their projection, leave
(1 - f) (I - H) of I - H."""
from __future__ import annotations

import numpy as np

from ..core.relatives import Relatives

STEPS = 24                              # of the Lanczos iteration, which has the few eigenvalues of S long before
SIGNS = 100_000                         # random signs over its starts, 16 of them at most


class Families:
    """`relatives` are pairs of the people of the fit, `observed` (people x traits) says who has each trait, and `probes` (people x Q,
    Q = draws x fits) are those of `residuals`, not yet moved. A fit is a trait with one of the `priors`."""

    def __init__(self, relatives: Relatives, observed: np.ndarray, probes: np.ndarray, design: np.ndarray, priors: int, residuals) -> None:
        self.relatives, self.people, self.residuals = relatives, relatives.people, residuals
        self.observed, self.n = np.tile(observed, priors), np.tile(observed.sum(axis=0), priors)
        both = observed[relatives.first] & observed[relatives.second]
        self.square = 2.0 * np.square(relatives.relatedness) @ both               # the sum of squares of S, by trait
        patterns, of = np.unique(observed[self.people], axis=1, return_inverse=True)
        draws = int(np.clip(np.ceil(SIGNS / max(self.people.size, 1)), 1, 16))
        found = [self._spectrum(patterns[:, k].astype(np.float64), draws) for k in range(patterns.shape[1])]
        self.values, self.weights = (np.tile(np.array([found[k][part] for k in of.ravel()]).T, priors) for part in (0, 1))
        w = probes[self.people]
        self.toward = np.where(w != 0, relatives.matrix @ w, 0.0).astype(np.float32)          # S w
        self.diagonal = self._with(w)                                             # w'S w
        self.along = self.toward.T @ design[self.people]                          # w'S Z
        self.start, self.shift = self._with(residuals.probes(self.people)), np.zeros((design.shape[1], w.shape[1]))

    def _with(self, columns: np.ndarray) -> np.ndarray:
        return np.einsum("ij,ij->j", self.toward, columns, dtype=np.float64)

    def _spectrum(self, seen: np.ndarray, draws: int) -> tuple[np.ndarray, np.ndarray]:
        """Eigenvalues of S among those of `people` that are seen, with how many people each stands for (Gauss quadrature by the Lanczos
        iteration from random signs). The numbers are adjusted to the sums of the eigenvalues, 0, and of their squares, which are known."""
        rng, values, weights = np.random.default_rng(1), np.zeros((draws, STEPS)), np.zeros((draws, STEPS))
        for q in range(draws if seen.any() else 0):
            v = rng.choice(np.array([-1.0, 1.0]), seen.size) * seen / np.sqrt(seen.sum())
            basis, main, off = [v], [], []
            for step in range(STEPS):
                w = seen * (self.relatives.matrix @ v)
                main.append(v @ w)
                for _ in range(2):
                    w -= sum(b * (b @ w) for b in basis)
                size = np.sqrt(w @ w)
                if step + 1 == STEPS or size < 1e-8:
                    break
                off.append(size)
                v = w / size
                basis.append(v)
            k, vectors = np.linalg.eigh(np.diag(main) + np.diag(off, 1) + np.diag(off, -1))
            values[q, :k.size], weights[q, :k.size] = np.maximum(k, -1.0), np.square(vectors[0]) * seen.sum() / draws
        values, weights = values.ravel(), weights.ravel()
        powers = np.vander(values, 5, increasing=True).T @ weights
        i, j, s = self.relatives.first, self.relatives.second, self.relatives.relatedness
        at = np.searchsorted(self.people, np.stack([i, j]))
        known = np.array([powers[0], 0.0, 2.0 * np.square(s) @ (seen[at[0]] * seen[at[1]])])
        change = np.linalg.lstsq(powers[np.add.outer(range(3), range(3))], known - powers[:3], rcond=1e-10)[0]
        return values, np.maximum(weights * (1.0 + np.vander(values, 3, increasing=True) @ change), 0.0)

    def shifted(self, shift: np.ndarray) -> None:
        """Z shift has been taken out of the residuals of the probes, besides what the variants predict."""
        self.shift += shift

    def without(self, residuals: np.ndarray, fixed: np.ndarray, own: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For the residuals e of the fits (people x fits), the covariates' part f of the mean of the diagonal and the variants' part
        `own`: u, and what to take out of the predictions, over `own`, so that chromosome c takes h_c times it."""
        moved = self.start - self._with(self.residuals.probes(self.people)) - np.einsum("qk,kq->q", self.along, self.shift)
        relative = (moved.reshape(-1, own.size) - own * self.diagonal.reshape(-1, own.size)).mean(axis=0) / (1.0 - fixed)      # tr(S H)
        left, alone = 1.0 - own / (1.0 - fixed), self.n - self.weights.sum(axis=0)
        low, high = np.zeros(own.size), np.full(own.size, 1.0 - 1e-6)             # of r
        for _ in range(50):
            r = 0.5 * (low + high)
            inverse = self.weights / (1.0 + r * self.values)
            mean = (inverse.sum(axis=0) + alone) / self.n
            more = -(inverse * self.values).sum(axis=0) * left / mean < relative
            low, high = np.where(more, r, low), np.where(more, high, r)
        g, near = mean / left, np.zeros_like(residuals)
        near[self.people] = self.relatives.matrix @ residuals[self.people] * (g * r)
        taken = (g - 1.0) * residuals + near
        return (residuals + np.where(self.observed, taken, 0.0)) / (1.0 - fixed), taken / np.maximum(own, 1e-300)
