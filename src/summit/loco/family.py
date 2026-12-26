"""What a person's relatives add to the person's own prediction, and predictions without them.

The fitted value of person i, in a smoother with the matrix H, contains the trait values of i's relatives j with the weights H_ij.
These are larger than those of other people, because relatives share genotypes. For the pairs of one degree, H_ij is taken as
eta_d S_ij, with S_ij the relatedness listed and one number eta_d for all of them (as the person's own h is one number for
everyone). The fitted value of chromosome c without the family of i is then

    x_ic' b_c - h_c u_i - sum_d eta_cd (S_d u)_i,    where    [(1 - h) I - sum_d eta_d S_d] u = e,

the exact update of a linear smoother when a set of people is left out, with these values of H. u is the residual of each person
from a fit without the family.

The random signs w that measure h_c = w'H_c w / n also measure eta_cd, for the residuals follow w as they follow a trait:

    E[w'S_d H_c w] = tr(S_d H_c) = eta_cd |S_d|^2,

from which h_c w'S_d w, the part of the diagonal of H_c, is taken out before the mean over probes, as it is known and has the mean 0.
"""
from __future__ import annotations

import numpy as np

from ..core.relatives import Combination, Relatives


class Families:
    """`relatives` are pairs of the people of the fit, `observed` (people x traits) says who has each trait, and `probes` (people x Q,
    Q = draws x fits) are those of `residuals`, not yet moved. A fit is a trait with one of the `priors`."""

    def __init__(self, relatives: Relatives, observed: np.ndarray, probes: np.ndarray, design: np.ndarray, priors: int,
                 chromosomes: int, residuals) -> None:
        self.relatives, self.people, self.residuals = relatives, relatives.people, residuals
        self.fits = Combination(relatives, np.tile(observed, priors))
        self.square = self.fits.squares()                                 # |S_d|^2, degrees x fits
        w = probes[self.people]
        self.toward = [np.where(w != 0, s @ w, 0.0).astype(np.float32) for s in relatives.degrees]      # S_d w
        self.diagonal = self._with(w)                                     # w'S_d w, degrees x Q
        self.along = [g.T @ design[self.people] for g in self.toward]     # w'S_d Z
        self.moved = np.zeros((len(self.toward), chromosomes, w.shape[1]))              # w'S_d X_c b_w
        self.last, self.shift = self._with(residuals.probes(self.people)), np.zeros((design.shape[1], w.shape[1]))

    def _with(self, columns: np.ndarray) -> np.ndarray:
        return np.array([np.einsum("ij,ij->j", g, columns, dtype=np.float64) for g in self.toward])

    def shifted(self, shift: np.ndarray) -> None:
        """Z shift has been taken out of the residuals of the probes, besides what the variants predict."""
        self.shift += shift

    def end(self, chromosome: int) -> None:
        """The updates since the last call were those of the variants of `chromosome`."""
        now = self._with(self.residuals.probes(self.people))
        covariates = np.array([np.einsum("qk,kq->q", z, self.shift) for z in self.along])
        self.moved[:, chromosome] += self.last - now - covariates
        self.last, self.shift[...] = now, 0.0

    def shares(self, own: np.ndarray) -> np.ndarray:
        """eta, degrees x chromosomes x fits, for the person's own h_c (chromosomes x fits)."""
        D, chromosomes, F = len(self.toward), *own.shape
        part = self.moved.reshape(D, chromosomes, -1, F) - own[None, :, None] * self.diagonal.reshape(D, 1, -1, F)
        return part.mean(axis=2) / np.where(self.square > 0, self.square, np.inf)[:, None]

    def without(self, residuals: np.ndarray, rest: np.ndarray, eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The residuals u from fits without the family, for 1 - h = `rest`, and eta as it was used: smaller for a fit in which the
        equations would not have a solution."""
        out, kept = self.fits.solve(rest, -eta.sum(axis=1), residuals, 1e-6)
        return out, eta * kept

    def parts(self, left: np.ndarray, eta: np.ndarray):
        """What to take from the predictions of `people`, besides the person's own part, as a function of chromosome and fit."""
        shared = np.array([s @ left[self.people] for s in self.relatives.degrees])
        return lambda chromosome, fit: eta[:, chromosome, fit] @ shared[:, :, fit]
