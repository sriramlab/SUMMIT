"""The covariance of a person's repeated readings, and products with its inverse in time proportional to the readings.

Person i has readings y_i at times t_i. Around their mean they vary with covariance

    V_i = F_i D F_i' + C_i + N_i

- F_i = [1, s_i, b_i] holds three functions of time, with s the time since the person's first reading and b the time of the
  first reading (centred, constant within a person), and D is the covariance of the people's own level, change and start,
  genetic and not. The variance of the level of people who start at b is D_LL + 2 b D_LS + b^2 D_SS;
- C_i a stationary process with covariance kappa exp(-|lag| / tau): readings close in time resemble each other;
- N_i independent noise, with one variance per source of readings.

For sorted times the inverse of C_i is tridiagonal, so with R = C + N

    R^-1 x = N^-1 x - N^-1 (C^-1 + N^-1)^-1 N^-1 x

takes one tridiagonal solve over the readings of everybody at once (the off-diagonal is 0 between people). F_i D F_i' equals
H_i E_i H_i' with H = [1, s] and E_i the 2 x 2 covariance of level and change at the person's b, so that
V^-1 = R^-1 - R^-1 H E (I + G E)^-1 H'R^-1 with G = H'R^-1 H adds a 2 x 2 system per person. The likelihood and its exact gradient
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
AT_BOUND = 1e-9              # of theta: a parameter this close to its bound is at it, whatever the rounding
LOG_2PI = float(np.log(2.0 * np.pi))


@dataclass(frozen=True)
class Schedule:
    """When people were read: readings are sorted by person, then time."""
    start: np.ndarray            # first reading of each person, people + 1
    since: np.ndarray            # time since the person's first reading
    source: np.ndarray           # code of the source of each reading, 0..sources-1
    sources: int
    entry: np.ndarray | None = None      # b, the time of each person's first reading less its mean; None without `start`

    @property
    def people(self) -> int:
        return self.start.size - 1

    @property
    def readings(self) -> int:
        return self.since.size

    @property
    def functions(self) -> int:
        """Functions of time: level, change and, with ``entry``, start."""
        return 2 if self.entry is None else 3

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
        return Schedule(start, self.since[rows], self.source[rows], self.sources,
                        None if self.entry is None else self.entry[people]), rows

    def blocks(self) -> list["Block"]:
        """Consecutive people in blocks of about BLOCK readings. Everything computed from readings is a sum over people, so
        it is computed block by block, within the cache of the processor."""
        cuts = np.searchsorted(self.start, np.arange(0, self.readings, BLOCK))
        cuts = np.unique(np.r_[cuts, self.people])
        return [Block(Schedule(self.start[a:b + 1] - self.start[a], self.since[self.start[a]:self.start[b]],
                               self.source[self.start[a]:self.start[b]], self.sources,
                               None if self.entry is None else self.entry[a:b]),
                      slice(a, b), slice(self.start[a], self.start[b])) for a, b in zip(cuts[:-1], cuts[1:])]


@dataclass(frozen=True)
class Block:
    schedule: Schedule
    people: slice
    readings: slice


@dataclass(frozen=True)
class Parameters:
    D: np.ndarray                # functions x functions: covariance of level, change and start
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
        self.H = np.asfortranarray(np.column_stack([np.ones(s.readings), s.since]))
        self.U = self.solve_R(self.H)                            # R^-1 H
        self.G = self._pairs(self.H, self.U)                     # H'R^-1 H, people x 2 x 2
        self.E = np.broadcast_to(p.D[:2, :2], (s.people, 2, 2))
        if s.entry is not None:
            b, self.E = s.entry, self.E.copy()
            self.E[:, 0, 0] += 2.0 * b * p.D[0, 2] + b * b * p.D[2, 2]
            self.E[:, 0, 1] += b * p.D[1, 2]
            self.E[:, 1, 0] = self.E[:, 0, 1]
        inner = np.eye(2) + self.G @ self.E                      # I + G E
        det = inner[:, 0, 0] * inner[:, 1, 1] - inner[:, 0, 1] * inner[:, 1, 0]
        self.inverse = np.empty_like(inner)                      # (I + G E)^-1
        self.inverse[:, 0, 0], self.inverse[:, 1, 1] = inner[:, 1, 1] / det, inner[:, 0, 0] / det
        self.inverse[:, 0, 1], self.inverse[:, 1, 0] = -inner[:, 0, 1] / det, -inner[:, 1, 0] / det
        self.J = self.inverse @ self.G                           # H'V^-1 H
        self.J = 0.5 * (self.J + self.J.transpose(0, 2, 1))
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

    def _functions(self, t: np.ndarray) -> np.ndarray:
        """F'x from H'x (people x 2 x columns): the row of `start` is b times that of the level."""
        b = self.schedule.entry
        return t if b is None else np.concatenate([t, b[:, None, None] * t[:, :1]], axis=1)

    def information(self) -> np.ndarray:
        """F'V^-1 F: people x functions x functions."""
        return self._functions(self._functions(self.J).transpose(0, 2, 1))

    def scores(self, x: np.ndarray) -> np.ndarray:
        """F'V^-1 x: people x functions x columns."""
        x = x if x.ndim == 2 else x[:, None]
        return self._functions(self.inverse @ self._pairs(self.U, x))

    def products(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """x'V^-1 x summed over people, for a matrix of readings x, and the scores F'V^-1 x."""
        x = np.asfortranarray(x if x.ndim == 2 else x[:, None])
        a = self._pairs(self.U, x)
        t = self.inverse @ a
        columns = x.shape[1]
        out = x.T @ self.solve_R(x) - a.reshape(-1, columns).T @ (self.E @ t).reshape(-1, columns)
        return 0.5 * (out + out.T), self._functions(t)

    # ------------------------------------------------------------------------------------------------ likelihood
    def deviance(self, r: np.ndarray, gradient: bool = True):
        """-2 log likelihood of the residuals r, and its derivatives with respect to D (a symmetric matrix: that of an
        off-diagonal entry is the sum of two), the noise variances, kappa and tau."""
        s, p = self.schedule, self.parameters
        Rr = self.solve_R(r)[:, 0]
        a = self._pairs(self.H, Rr[:, None])[..., 0]
        t = (self.inverse @ a[..., None])[..., 0]                # H'V^-1 r
        shrunk = (self.E @ t[..., None])[..., 0]                 # E H'V^-1 r: the people's own level and change
        value = s.readings * LOG_2PI + self.logdet + float(r @ Rr) - float(np.einsum("iq,iq->", a, shrunk))
        if not gradient:
            return value
        person = s.person
        e = Rr - np.einsum("nq,nq->n", self.U, shrunk[person])   # V^-1 r
        dE = self._functions(self._functions(self.J - t[:, :, None] * t[:, None, :]).transpose(0, 2, 1))
        dD = dE.sum(axis=0)
        K = self.E @ self.inverse                                # E (I + G E)^-1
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
        Ce = r - self.v * e - np.einsum("nq,nq->n", self.H, shrunk[person])        # C V^-1 r
        trace = s.readings - float(self.v @ own) - float(np.einsum("iqr,irq->", self.E, self.J))
        dkappa = (trace - float(e @ Ce)) / p.serial
        # tau: C_tau = -C T_tau C with T = C^-1, whose entries depend on tau through rho
        first = s.start[:-1]
        change = np.where(np.isinf(self.lag), 0.0, self.rho * np.where(np.isinf(self.lag), 0.0, self.lag) / p.tau ** 2)
        square = 2.0 * self.rho * self.w * self.w * change       # derivative of w, and of rho^2 w
        cross = (1.0 + self.rho ** 2) * self.w * self.w * change
        square[first] = cross[first] = 0.0
        Td, To = self._precision(square, cross, square)
        Td, To = Td / p.serial, To / p.serial
        CU = self.H - self.v[:, None] * self.U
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
# The likelihood is searched over theta: the lower triangle of L by rows (D = L L'), the noise of each source, kappa and
# tau. The squares of the diagonal of L are variances: of the level, of the change that the level does not explain, and of
# the start that neither explains. Variances enter as log(variance + SOFT), linear near 0: the slope there says whether a
# variance at its bound should leave it, which the slope of a logarithm would not. tau enters as its logarithm.
def _variance(x):
    return np.maximum(np.exp(x) - SOFT, SMALLEST_VARIANCE)


def _unpack(theta: np.ndarray, functions: int, sources: int, serial: bool) -> tuple[Parameters, np.ndarray]:
    L = np.zeros((functions, functions))
    L[np.tril_indices(functions)] = theta[:functions * (functions + 1) // 2]
    diagonal = np.diag_indices(functions)
    L[diagonal] = np.sqrt(_variance(L[diagonal]))
    rest = theta[functions * (functions + 1) // 2:]
    kappa, tau = (_variance(rest[sources]), np.exp(rest[sources + 1])) if serial else (0.0, 1.0)
    return Parameters(L @ L.T, _variance(rest[:sources]), float(kappa), float(tau)), L


def _pack(p: Parameters, serial: bool) -> np.ndarray:
    L = np.zeros_like(p.D)
    for k in range(len(L)):
        for j in range(k):
            L[k, j] = (p.D[k, j] - L[k, :j] @ L[j, :j]) / L[j, j]
        L[k, k] = np.sqrt(max(p.D[k, k] - L[k, :k] @ L[k, :k], SMALLEST_VARIANCE))
    diagonal = np.diag_indices(len(L))
    log = lambda x: np.log(np.maximum(x, SMALLEST_VARIANCE) + SOFT)
    L[diagonal] = log(L[diagonal] ** 2)
    return np.array([*L[np.tril_indices(len(L))], *log(p.noise), *((log(p.serial), np.log(p.tau)) if serial else ())])


@dataclass
class Fit:
    parameters: Parameters
    deviance: float
    evaluations: int
    converged: bool
    steps: int = 0
    curvature: np.ndarray | None = None      # as corrected by the steps


class Likelihood:
    """-2 log likelihood per reading of residuals of about unit variance, at times of about unit spread, as a function of
    theta. Every variance is at least SMALLEST_VARIANCE: below it the likelihood no longer depends on it."""

    def __init__(self, blocks: list[Block], residuals: np.ndarray, serial: bool = True):
        self.parts = [(block.schedule, residuals[block.readings]) for block in blocks]
        self.readings, self.evaluations = residuals.size, 0
        self.shape = (blocks[0].schedule.functions, blocks[0].schedule.sources, serial)
        variance = (np.log(SMALLEST_VARIANCE + SOFT), np.log(1e4))
        bounds = [variance if j == k else (-1e2, 1e2) for k in range(self.shape[0]) for j in range(k + 1)]
        self.bounds = np.array(bounds + [variance] * self.shape[1] + [variance, (np.log(1e-3), np.log(1e2))] * serial)

    def __call__(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        """The value and its gradient."""
        self.evaluations += 1
        p, L = _unpack(theta, *self.shape)
        try:
            terms = [Covariance(schedule, p).deviance(residuals) for schedule, residuals in self.parts]
        except np.linalg.LinAlgError:
            return 1e10, np.zeros_like(theta)
        value, dD, dnoise, dkappa, dtau = (sum(term) for term in zip(*terms))
        dL, diagonal = 2.0 * dD @ L, np.diag_indices(len(L))
        dL[diagonal] *= (L[diagonal] ** 2 + SOFT) / (2.0 * L[diagonal])
        gradient = [*dL[np.tril_indices(len(L))], *(dnoise * (p.noise + SOFT))]
        if self.shape[2]:
            gradient += [dkappa * (p.serial + SOFT), dtau * p.tau]
        return value / self.readings, np.array(gradient) / self.readings

    def _start(self, parameters: Parameters) -> np.ndarray:
        return np.clip(_pack(parameters, self.shape[2]), *self.bounds.T)

    def _fit(self, theta, value, converged, steps=0, curvature=None) -> Fit:
        return Fit(_unpack(theta, *self.shape)[0], value * self.readings, self.evaluations, converged, steps, curvature)

    def maximize(self, start: Parameters) -> Fit:
        """The maximum likelihood estimate, from any start."""
        n = self.readings
        found = optimize.minimize(self, self._start(start), jac=True, method="L-BFGS-B", bounds=self.bounds,
                                  options={"maxiter": 200, "ftol": 1e-3 / n, "gtol": 1e-2 / np.sqrt(n)})
        return self._fit(found.x, float(found.fun), bool(found.success))

    def curvature(self, parameters: Parameters) -> np.ndarray:
        """The second derivatives, from differences of the gradient."""
        theta = self._start(parameters)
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
            free = ~(((theta <= low + AT_BOUND) & (g > 0)) | ((theta >= high - AT_BOUND) & (g < 0)))
            values, vectors = np.linalg.eigh(H[np.ix_(free, free)])
            values = np.abs(values)                              # downhill wherever the likelihood is not convex
            along = vectors.T @ g[free] / np.maximum(values, 1e-6 * values.max(initial=1e-6))
            step = np.zeros_like(theta)
            step[free] = -vectors @ along
            if -0.5 * float(g @ step) * n < tolerance:
                return self._fit(theta, value, True, steps, H)
            step /= max(1.0, np.abs(step).max())
            for _ in range(8):
                new = np.clip(theta + step, low, high)
                new_value, new_g = self(new)
                if new_value <= value:
                    break
                step = step / 4.0
            else:
                return self._fit(theta, value, False, steps, H)
            s, y = new - theta, new_g - g
            if s @ y > 1e-10 * np.sqrt((s @ s) * (y @ y)):            # the BFGS correction of H
                Hs = H @ s
                H = H - np.outer(Hs, Hs) / (s @ Hs) + np.outer(y, y) / (s @ y) if s @ Hs > 0 else H
            theta, value, g = new, new_value, new_g
        return self._fit(theta, value, False, MAX_STEPS, H)
