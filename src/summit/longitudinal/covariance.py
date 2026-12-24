"""The covariance of a person's repeated readings, and products with its inverse in time proportional to the readings.

Person i has readings y_i at times t_i. Around their mean they vary with covariance

    V_i = F_i D F_i' + C_i + N_i

- F_i = [1, s_i], with s the time since the person's first reading, and D (2 x 2) the covariance of the people's own levels
  and rates of change, genetic and not;
- C_i a stationary process with covariance kappa exp(-|lag| / tau): readings close in time resemble each other;
- N_i independent noise, with one variance per source of readings.

For sorted times the inverse of C_i is tridiagonal, so with R = C + N

    R^-1 x = N^-1 x - N^-1 (C^-1 + N^-1)^-1 N^-1 x

takes one tridiagonal solve over the readings of everybody at once (the off-diagonal is 0 between people), and
V^-1 = R^-1 - R^-1 F D (I + G D)^-1 F'R^-1 with G = F'R^-1 F adds a 2 x 2 system per person. The likelihood and its exact gradient
use the diagonal and the first off-diagonal of (C^-1 + N^-1)^-1, a bidiagonal recursion.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg, optimize

BLOCK = 32_768               # readings
SMALLEST_LAG = 1e-4          # of the time scale: readings at the same time are kept this far apart
SMALLEST_VARIANCE = 1e-4     # of the variance of the readings
SOFT = 0.01                  # variances are searched on the scale log(variance + SOFT)
CURVATURE_STEP = 1e-4        # of theta, to difference the gradient
MAX_STEPS = 5                # with one curvature
LOG_2PI = float(np.log(2.0 * np.pi))


@dataclass(frozen=True)
class Schedule:
    """When people were read: readings are sorted by person, then time."""
    start: np.ndarray            # first reading of each person, people + 1
    since: np.ndarray            # time since the person's first reading
    source: np.ndarray           # code of the source of each reading, 0..sources-1
    sources: int

    @property
    def people(self) -> int:
        return self.start.size - 1

    @property
    def readings(self) -> int:
        return self.since.size

    @property
    def person(self) -> np.ndarray:
        return np.repeat(np.arange(self.people), np.diff(self.start))

    def sums(self, values: np.ndarray) -> np.ndarray:
        """Sums over the readings of each person (first axis)."""
        return np.add.reduceat(values, self.start[:-1], axis=0)

    def take(self, people: np.ndarray) -> tuple["Schedule", np.ndarray]:
        """The schedule of some people (ascending positions), and the rows of their readings."""
        size = np.diff(self.start)[people]
        start = np.r_[0, np.cumsum(size)]
        rows = np.repeat(self.start[people] - start[:-1], size) + np.arange(start[-1])
        return Schedule(start, self.since[rows], self.source[rows], self.sources), rows

    def blocks(self) -> list["Block"]:
        """Consecutive people in blocks of about BLOCK readings. Everything computed from readings is a sum over people, so
        it is computed block by block, within the cache of the processor."""
        cuts = np.searchsorted(self.start, np.arange(0, self.readings, BLOCK))
        cuts = np.unique(np.r_[cuts, self.people])
        return [Block(Schedule(self.start[a:b + 1] - self.start[a], self.since[self.start[a]:self.start[b]],
                               self.source[self.start[a]:self.start[b]], self.sources),
                      slice(a, b), slice(self.start[a], self.start[b])) for a, b in zip(cuts[:-1], cuts[1:])]


@dataclass(frozen=True)
class Block:
    schedule: Schedule
    people: slice
    readings: slice


@dataclass(frozen=True)
class Parameters:
    D: np.ndarray                # 2 x 2: covariance of level and change
    noise: np.ndarray            # variance of the noise of each source
    serial: float                # kappa, 0 for no serial correlation
    tau: float                   # time over which the serial correlation falls to 1/e


class Covariance:
    """V at given parameters, factored once. Matrices of readings are in Fortran order (one column per vector)."""

    def __init__(self, schedule: Schedule, parameters: Parameters):
        s, p = schedule, parameters
        self.schedule, self.parameters = s, p
        self.v = p.noise[s.source]
        self.factor = None
        self.logdet_R = float(np.log(self.v).sum())
        if p.serial > 0:
            lag = np.maximum(np.diff(s.since, prepend=0.0), SMALLEST_LAG)
            lag[s.start[:-1]] = np.inf                           # a person's first reading follows nothing
            rho = np.exp(-lag / p.tau)
            w = -1.0 / np.expm1(-2.0 * lag / p.tau)             # 1 / (1 - rho^2)
            self.lag, self.rho, self.w = lag, rho, w
            diagonal, below = self._precision(rho * rho * w, rho * w, w)
            diagonal = diagonal / p.serial + 1.0 / self.v
            d, l, info = linalg.lapack.dpttrf(diagonal, below / p.serial, overwrite_d=1, overwrite_e=1)
            if info:
                raise np.linalg.LinAlgError("the covariance of the readings is not positive definite")
            self.factor = (d, l)
            self.logdet_R += float(np.log(d).sum()) + s.readings * np.log(p.serial) - float(np.log(w).sum())
        self.F = np.asfortranarray(np.column_stack([np.ones(s.readings), s.since]))
        self.U = self.solve_R(self.F)                            # R^-1 F
        self.G = self._pairs(self.F, self.U)                     # F'R^-1 F, people x 2 x 2
        inner = np.eye(2) + self.G @ p.D                         # I + G D
        det = inner[:, 0, 0] * inner[:, 1, 1] - inner[:, 0, 1] * inner[:, 1, 0]
        self.inverse = np.empty_like(inner)                      # (I + G D)^-1
        self.inverse[:, 0, 0], self.inverse[:, 1, 1] = inner[:, 1, 1] / det, inner[:, 0, 0] / det
        self.inverse[:, 0, 1], self.inverse[:, 1, 0] = -inner[:, 0, 1] / det, -inner[:, 1, 0] / det
        self.M = self.inverse @ self.G                           # F'V^-1 F
        self.M = 0.5 * (self.M + self.M.transpose(0, 2, 1))
        self.logdet = self.logdet_R + float(np.log(det).sum())

    @staticmethod
    def _precision(before, between, own):
        """Tridiagonal matrix from its terms per gap: a gap adds `own` to the later reading (1 for a first reading),
        `before` to the earlier one, and -`between` to the entry of the two."""
        diagonal = own.copy()
        diagonal[:-1] += before[1:]
        return diagonal, -between[1:]

    def _pairs(self, left, right):
        s = self.schedule
        out = np.empty((s.people, 2, right.shape[1]))
        for q in range(2):
            out[:, q] = s.sums(left[:, [q]] * right)
        return out

    def solve_R(self, x: np.ndarray) -> np.ndarray:
        """R^-1 x for the columns of x."""
        x = np.asfortranarray(x if x.ndim == 2 else x[:, None])
        scaled = np.asfortranarray(x / self.v[:, None])
        if self.factor is None:
            return scaled
        inner, info = linalg.lapack.dpttrs(*self.factor, scaled)
        if info:
            raise np.linalg.LinAlgError("tridiagonal solve failed")
        return np.asfortranarray(scaled - inner / self.v[:, None])

    def scores(self, x: np.ndarray) -> np.ndarray:
        """F'V^-1 x: people x 2 x columns."""
        x = x if x.ndim == 2 else x[:, None]
        return self.inverse @ self._pairs(self.U, x)

    def products(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """x'V^-1 x summed over people, for a matrix of readings x, and the scores F'V^-1 x."""
        x = np.asfortranarray(x if x.ndim == 2 else x[:, None])
        a = self._pairs(self.U, x)
        t = self.inverse @ a
        out = x.T @ self.solve_R(x) - np.einsum("iqa,qr,irb->ab", a, self.parameters.D, t, optimize=True)
        return 0.5 * (out + out.T), t

    # ------------------------------------------------------------------------------------------------ likelihood
    def deviance(self, r: np.ndarray, gradient: bool = True):
        """-2 log likelihood of the residuals r, and its derivatives with respect to D (2 x 2, both off-diagonal entries),
        the noise variances, kappa and tau."""
        s, p = self.schedule, self.parameters
        Rr = self.solve_R(r)[:, 0]
        a = self._pairs(self.F, Rr[:, None])
        t = (self.inverse @ a)[..., 0]                           # F'V^-1 r
        value = s.readings * LOG_2PI + self.logdet + float(r @ Rr) - float(np.einsum("iq,qr,ir->", a[..., 0], p.D, t))
        if not gradient:
            return value
        person = s.person
        shrunk = t @ p.D                                         # D F'V^-1 r: the people's own level and change
        e = Rr - np.einsum("nq,nq->n", self.U, shrunk[person])   # V^-1 r
        dD = self.M.sum(axis=0) - t.T @ t
        K = p.D @ self.inverse                                   # D (I + G D)^-1
        K = 0.5 * (K + K.transpose(0, 2, 1))
        UK = np.einsum("nq,nqr->nr", self.U, K[person])
        own = 1.0 / self.v
        if self.factor is not None:
            h, off = self._selected_inverse()
            own = own - h * own * own                            # diagonal of R^-1
        own = own - np.einsum("nq,nq->n", UK, self.U)            # diagonal of V^-1
        dnoise = np.bincount(s.source, own - e * e, minlength=s.sources)
        if self.factor is None:
            return value, dD, dnoise, 0.0, 0.0
        Ce = r - self.v * e - np.einsum("nq,nq->n", self.F, shrunk[person])        # C V^-1 r
        trace = s.readings - float(self.v @ own) - float(np.einsum("qr,irq->", p.D, self.M))
        dkappa = (trace - float(e @ Ce)) / p.serial
        # tau: C_tau = -C T_tau C with T = C^-1, whose entries depend on tau through rho
        first = s.start[:-1]
        change = np.where(np.isinf(self.lag), 0.0, self.rho * np.where(np.isinf(self.lag), 0.0, self.lag) / p.tau ** 2)
        square = 2.0 * self.rho * self.w * self.w * change       # derivative of w, and of rho^2 w
        cross = (1.0 + self.rho ** 2) * self.w * self.w * change
        square[first] = cross[first] = 0.0
        Td, To = self._precision(square, cross, square)
        Td, To = Td / p.serial, To / p.serial
        CU = self.F - self.v[:, None] * self.U
        CUK = np.einsum("nq,nqr->nr", CU, K[person])
        spread = h + np.einsum("nq,nq->n", CUK, CU)              # Var(c | r), its diagonal and first off-diagonal
        spread_off = off + np.einsum("nq,nq->n", CUK[:-1], CU[1:])
        dlogdet_C = -float((2.0 * self.rho * self.w * change).sum())               # log det C = -sum log w + ...
        quadratic = float(Td @ (Ce * Ce) + 2.0 * To @ (Ce[:-1] * Ce[1:]))
        dtau = dlogdet_C + float(Td @ spread + 2.0 * To @ spread_off) + quadratic
        return value, dD, dnoise, dkappa, dtau

    def _selected_inverse(self):
        """Diagonal and first off-diagonal of (C^-1 + N^-1)^-1 from its factor L diag(d) L'."""
        d, l = self.factor
        band = np.zeros((2, d.size), order="F")
        band[0, 1:] = -l * l
        band[1] = 1.0
        h = linalg.blas.dtbsv(1, band, 1.0 / d, lower=0, diag=1)
        return h, -l * h[1:]


# ---------------------------------------------------------------------------------------------------- estimation
# The likelihood is searched over theta: the variance of the level d, the coefficient e of the change on the level in units
# of its SD, the variance q of the change that the level does not explain (D = [[d, e sqrt(d)], [e sqrt(d), e^2 + q]]), the
# noise of each source, kappa and tau. Variances enter as log(variance + SOFT), linear near 0: the slope there says
# whether a variance at its bound should leave it, which the slope of a logarithm would not. tau enters as its logarithm.
def _unpack(theta: np.ndarray, sources: int, serial: bool) -> Parameters:
    variance = lambda x: np.maximum(np.exp(x) - SOFT, SMALLEST_VARIANCE)
    d, e, q = variance(theta[0]), theta[1], variance(theta[2])
    off = e * np.sqrt(d)
    kappa, tau = (variance(theta[3 + sources]), np.exp(theta[4 + sources])) if serial else (0.0, 1.0)
    return Parameters(np.array([[d, off], [off, e * e + q]]), variance(theta[3:3 + sources]), float(kappa), float(tau))


def _pack(p: Parameters, serial: bool) -> np.ndarray:
    variance = lambda x: np.log(np.maximum(x, SMALLEST_VARIANCE) + SOFT)
    d = p.D[0, 0]
    head = [variance(d), p.D[0, 1] / np.sqrt(d), variance(p.D[1, 1] - p.D[0, 1] ** 2 / d), *variance(p.noise)]
    return np.array(head + ([variance(p.serial), np.log(p.tau)] if serial else []))


@dataclass
class Fit:
    parameters: Parameters
    deviance: float
    evaluations: int
    converged: bool
    steps: int = 0


class Likelihood:
    """-2 log likelihood per reading of residuals of about unit variance, at times of about unit spread, as a function of
    theta. Every variance is at least SMALLEST_VARIANCE: below it the likelihood no longer depends on it."""

    def __init__(self, blocks: list[Block], residuals: np.ndarray, serial: bool = True):
        self.parts = [(block.schedule, residuals[block.readings]) for block in blocks]
        self.readings, self.sources, self.serial, self.evaluations = residuals.size, blocks[0].schedule.sources, serial, 0
        variance = (np.log(SMALLEST_VARIANCE + SOFT), np.log(1e4))
        bounds = [variance, (-1e2, 1e2), variance] + [variance] * self.sources
        self.bounds = np.array(bounds + [variance, (np.log(1e-3), np.log(1e2))] * serial)

    def __call__(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        """The value and its gradient."""
        self.evaluations += 1
        p = _unpack(theta, self.sources, self.serial)
        try:
            terms = [Covariance(schedule, p).deviance(residuals) for schedule, residuals in self.parts]
        except np.linalg.LinAlgError:
            return 1e10, np.zeros_like(theta)
        value, dD, dnoise, dkappa, dtau = (sum(term) for term in zip(*terms))
        root, e = np.sqrt(p.D[0, 0]), theta[1]
        gradient = [(dD[0, 0] + dD[0, 1] * e / root) * (p.D[0, 0] + SOFT), 2.0 * (dD[0, 1] * root + dD[1, 1] * e),
                    dD[1, 1] * (p.D[1, 1] - e * e + SOFT), *(dnoise * (p.noise + SOFT))]
        if self.serial:
            gradient += [dkappa * (p.serial + SOFT), dtau * p.tau]
        return value / self.readings, np.array(gradient) / self.readings

    def _start(self, parameters: Parameters) -> np.ndarray:
        return np.clip(_pack(parameters, self.serial), *self.bounds.T)

    def _fit(self, theta, value, converged, steps=0) -> Fit:
        return Fit(_unpack(theta, self.sources, self.serial), value * self.readings, self.evaluations, converged, steps)

    def maximize(self, start: Parameters) -> Fit:
        """The maximum likelihood estimate, from any start."""
        n = self.readings
        found = optimize.minimize(self, self._start(start), jac=True, method="L-BFGS-B", bounds=self.bounds,
                                  options={"maxiter": 200, "ftol": 1e-3 / n, "gtol": 1e-2 / np.sqrt(n)})
        return self._fit(found.x, float(found.fun), bool(found.success))

    def curvature(self, parameters: Parameters) -> np.ndarray:
        """The second derivatives, from differences of the gradient."""
        theta = _pack(parameters, self.serial)
        _, g = self(theta)
        H = np.array([(self(theta + CURVATURE_STEP * e)[1] - g) / CURVATURE_STEP for e in np.eye(theta.size)])
        return 0.5 * (H + H.T)

    def refine(self, start: Parameters, H: np.ndarray, tolerance: float) -> Fit:
        """At most MAX_STEPS Newton steps towards the maximum likelihood estimate, with the curvature H of a similar
        likelihood, corrected at each step. Converged when a step would lower -2 log likelihood by less than `tolerance`;
        ``steps`` is 0 when that holds at the start."""
        (low, high), n = self.bounds.T, self.readings
        theta = self._start(start)
        value, g = self(theta)
        for steps in range(MAX_STEPS):
            free = ~(((theta <= low) & (g > 0)) | ((theta >= high) & (g < 0)))
            values, vectors = np.linalg.eigh(H[np.ix_(free, free)])
            values = np.abs(values)                              # downhill wherever the likelihood is not convex
            along = vectors.T @ g[free] / np.maximum(values, 1e-6 * values.max(initial=1e-6))
            step = np.zeros_like(theta)
            step[free] = -vectors @ along
            if -0.5 * float(g @ step) * n < tolerance:
                return self._fit(theta, value, True, steps)
            step /= max(1.0, np.abs(step).max())
            for _ in range(8):
                new = np.clip(theta + step, low, high)
                new_value, new_g = self(new)
                if new_value <= value:
                    break
                step = step / 4.0
            else:
                return self._fit(theta, value, False, steps)
            s, y = new - theta, new_g - g
            if s @ y > 1e-10 * np.sqrt((s @ s) * (y @ y)):            # the BFGS correction of H
                Hs = H @ s
                H = H - np.outer(Hs, Hs) / (s @ Hs) + np.outer(y, y) / (s @ y) if s @ Hs > 0 else H
            theta, value, g = new, new_value, new_g
        return self._fit(theta, value, False, MAX_STEPS)
