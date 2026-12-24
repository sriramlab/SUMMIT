"""The sum of single effects (SuSiE) on canonical statistics.

The region's statistics z (partial correlations of the variants with the trait times sqrt(n)) are modelled as
z | theta ~ N(R theta, Omega), with R the LD matrix and theta the effects on the z scale. Up to a constant the
log-likelihood is theta'u - theta'H theta / 2 with u = R Omega^+ z and H = R Omega^+ R. The plain model has
Omega = noise * R, so H = R / noise and u = z / noise; the model with a polygenic background changes H and u and nothing
else (background.py). `fit` therefore takes H and u and does not know where they come from.

theta is a sum of L effects, each at one variant, drawn with the prior probabilities pi, of size N(0, V_l). Every effect
is updated given the others, and V_l is set to the maximum of its marginal likelihood, or to 0 when no value beats 0.
That likelihood can have two maxima in V, so the search looks at a grid of log V before it refines. Most sweeps skip the
search and take V_l = E theta_l^2, the EM step; the last one searches. Each update raises the lower bound of the
log-likelihood, `objective`.

Reference: Wang, Sarkar, Carbonetto and Stephens (2020), J R Stat Soc B 82:1273; Zou et al. (2022), PLoS Genet
18:e1010299 for the form on summary statistics.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import time

import numpy as np

LOG_SCALES = np.linspace(-7.0, 14.0, 43)            # grid of log V, for effects with |z| up to about a thousand
BAND = 256                                           # rows of R converted to double precision at a time
TRIAL_SWEEPS = 200                                   # of a fit that may be set aside
SAY_EVERY = 30.0                                     # seconds between reports of progress
DROPPED = 1e-6                                       # total change of the effects a product may leave out, z scale
SINGLE = 1.0                                         # total change whose products may be summed in single precision
SEARCH_EVERY = 10                                    # sweeps between two searches for the size of every effect


class FitError(RuntimeError):
    """The statistics and the LD matrix contradict each other."""


@dataclass
class Fit:
    """Posterior of the L effects: probabilities (L x p), means and second moments given the variant (L x p), prior
    variances V (L; 0 switches an effect off), log Bayes factors against no effect (L)."""
    probability: np.ndarray
    mean: np.ndarray
    second: np.ndarray
    scale: np.ndarray
    log_bf: np.ndarray
    products: np.ndarray                             # H times each effect's posterior mean (L x p)
    noise: float
    objective: float
    sweeps: int
    converged: bool

    @property
    def effects(self):
        """Posterior mean of each effect (L x p)."""
        return self.probability * self.mean

    def inclusion(self):
        """Posterior inclusion probability of each variant."""
        return 1.0 - (1.0 - self.probability[self.scale > 0]).prod(axis=0)

    def variance(self):
        """Posterior variance of the total effect of each variant."""
        return (self.probability * self.second - self.effects ** 2).sum(axis=0)


class _Prior:
    """The parts of the single-effect likelihood that do not change while H and pi stay: for each V of the grid,
    log BF_j(V) = u_j^2 * gain_j - penalty_j."""

    def __init__(self, xp, diagonal, log_prior) -> None:
        self.xp, self.diagonal, self.log_prior = xp, diagonal, log_prior
        self.grid = self._terms(xp.asarray(LOG_SCALES))

    def _terms(self, log_scale):
        xp = self.xp
        scale = xp.exp(log_scale)[:, None]
        grown = scale * self.diagonal
        return 0.5 * scale / (1.0 + grown), 0.5 * xp.log1p(grown)

    def _evidence(self, squares, terms):
        gain, penalty = terms
        value = squares * gain - penalty + self.log_prior
        top = value.max(axis=1, keepdims=True)
        return top[:, 0] + self.xp.log(self.xp.exp(value - top).sum(axis=1))

    def best_scale(self, score, previous: float) -> float:
        """The V that maximizes the evidence of one effect; 0 when none has more evidence than no effect."""
        xp = self.xp
        squares = score * score
        coarse = _numbers(self._evidence(squares, self.grid))
        k = int(np.argmax(coarse))
        step = LOG_SCALES[1] - LOG_SCALES[0]
        fine = LOG_SCALES[k] + step * np.linspace(-1.0, 1.0, 17)
        values = _numbers(self._evidence(squares, self._terms(xp.asarray(fine))))
        i = int(np.argmax(values))
        candidates = [fine[i]]
        if 0 < i < fine.size - 1:                     # the parabola through the best point and its neighbours
            left, middle, right = values[i - 1: i + 2]
            bend = left - 2.0 * middle + right
            if bend < 0:
                candidates.append(fine[i] + 0.5 * (left - right) / bend * (fine[1] - fine[0]))
        if previous > 0:                              # so that an update never lowers the objective
            candidates.append(np.log(previous))
        values = _numbers(self._evidence(squares, self._terms(xp.asarray(np.array(candidates)))))
        i = int(np.argmax(values))
        return float(np.exp(candidates[i])) if values[i] > 1e-10 else 0.0

    def posterior(self, score, scale: float):
        """(probabilities, means, second moments, log Bayes factor) of one effect."""
        xp = self.xp
        value = 0.5 * score * score * scale / (1.0 + scale * self.diagonal) - 0.5 * xp.log1p(scale * self.diagonal)
        value = value + self.log_prior
        top = value.max()
        weight = xp.exp(value - top)
        total = weight.sum()
        variance = scale / (1.0 + scale * self.diagonal)
        mean = variance * score
        return weight / total, mean, mean * mean + variance, float(top + xp.log(total))


def _numbers(values) -> np.ndarray:
    return values if isinstance(values, np.ndarray) else values.get()


def log_probabilities(xp, weights):
    """log of the prior probabilities; a weight of 0 excludes the variant."""
    weights = xp.asarray(weights, dtype=xp.float64)
    with np.errstate(divide="ignore"):
        return xp.log(weights / weights.sum())


def product(H, columns):
    """columns @ H, summed in double precision, a band of rows of H at a time. R is kept in single precision, whose rounding
    in these sums would be as large as the noise at |z| of some hundreds."""
    if H.dtype == np.float64:
        return columns @ H
    total = 0.0
    for a in range(0, len(H), BAND):
        total = total + columns[..., a: a + BAND] @ H[a: a + BAND].astype(np.float64)
    return total


def _change(xp, H, change):
    """H @ change. The smallest entries, DROPPED in total, are left out, and those of at most SINGLE in total are summed in
    the precision of H, where their rounding is far below the noise."""
    size = xp.abs(change)
    order = xp.argsort(size)
    dropped, single = (int(k) for k in xp.searchsorted(xp.cumsum(size[order]), xp.asarray([DROPPED, SINGLE])))
    small, large = order[dropped:single], order[single:]
    out = product(H[large], change[large]) if large.size else xp.zeros(size.size)
    if small.size > size.size // 8:
        rest = xp.zeros(size.size, dtype=H.dtype)
        rest[small] = change[small]
        out = out + rest @ H
    elif small.size:
        out = out + change[small].astype(H.dtype) @ H[small]
    return out


def fit(H, u, weights, *, effects: int = 10, start: Fit | None = None, people: float | None = None, noise: float = 1.0,
        xp=np, tolerance: float = 1e-3, max_sweeps: int = 1000) -> Fit:
    """Fit the model with prior probabilities proportional to `weights`.

    H and u are divided by `noise`. With `people` (the plain model, H = R and u = z) the noise is estimated, as
    1 - (variance the effects explain). `start` continues from an earlier fit, for a changed H, u or prior."""
    p = u.shape[0]
    log_prior = log_probabilities(xp, weights)
    diagonal = xp.asarray(H.diagonal(), dtype=xp.float64)
    constant = people is not None and bool(xp.abs(diagonal - 1.0).max() < 1e-6)
    whole = diagonal[:1] if constant else diagonal                   # one value serves every variant of the plain model
    if start is None:
        state = Fit(xp.tile(xp.exp(log_prior), (effects, 1)), xp.zeros((effects, p)), xp.zeros((effects, p)),
                    np.zeros(effects), np.zeros(effects), xp.zeros((effects, p)), noise, -np.inf, 0, False)
    else:
        state = replace(start, probability=start.probability.copy(), mean=start.mean.copy(), second=start.second.copy(),
                        scale=start.scale.copy(), log_bf=start.log_bf.copy(), products=product(H, start.effects),
                        noise=noise if people is None else start.noise)
    prior = _Prior(xp, whole / state.noise, log_prior)
    total = state.products.sum(axis=0)
    penalty = np.zeros(effects)                                       # KL divergence of each effect from its prior
    objective, inclusion, settled = -np.inf, state.inclusion(), False
    for sweep in range(1, max_sweeps + 1):
        search = settled or sweep <= 2 or sweep % SEARCH_EVERY == 0
        spread = 0.0                                                  # E theta'H theta beyond the squared mean
        for l in range(effects):
            if not search and state.scale[l] == 0.0:
                continue
            old = state.probability[l] * state.mean[l]
            score = (u - total + state.products[l]) / state.noise
            state.scale[l] = (prior.best_scale(score, state.scale[l]) if search else
                              float((state.probability[l] * state.second[l]).sum()))
            if state.scale[l] == 0.0:
                state.probability[l], state.mean[l], state.second[l] = xp.exp(log_prior), 0.0, 0.0
                state.log_bf[l] = penalty[l] = 0.0
                new = xp.zeros(p)
            else:
                (state.probability[l], state.mean[l], state.second[l],
                 state.log_bf[l]) = prior.posterior(score, state.scale[l])
                new = state.probability[l] * state.mean[l]
                size = float((state.probability[l] * state.second[l] * diagonal).sum())
                penalty[l] = float(new @ score) - 0.5 * size / state.noise - state.log_bf[l]
            change = _change(xp, H, new - old)
            state.products[l] += change
            total += change
            if state.scale[l] > 0:
                spread += size - float(new @ state.products[l])
        if sweep % 10 == 0:                                           # what the products left out must not add up
            state.products = product(H, state.effects)
            total = state.products.sum(axis=0)
        mean = state.effects.sum(axis=0)
        fitted, energy = float(mean @ u), float(mean @ total) + spread
        previous, before = objective, inclusion
        if people is not None:
            state.noise = 1.0 - (2.0 * fitted - energy) / people
            if not state.noise > 0:
                raise FitError("the effects explain more than all of the variance: the LD matrix is not that of the "
                               "people behind the statistics")
            prior = _Prior(xp, whole / state.noise, log_prior)
        objective = (fitted - 0.5 * energy) / state.noise - penalty.sum()
        if people is not None:
            objective -= 0.5 * people * (np.log(state.noise) + 1.0 / state.noise)
        inclusion = state.inclusion()
        if objective < previous - 1e-6 * max(1.0, abs(previous)) - tolerance:
            raise FitError("the objective of the fit fell; the LD matrix is not positive semidefinite or does not match "
                           "the statistics")
        settled = objective - previous < tolerance and float(xp.abs(inclusion - before).max()) < tolerance
        if settled and search and sweep > 1:
            state.converged = True
            break
    state.objective, state.sweeps = float(objective), sweep
    return state


def refine(H, u, weights, first: Fit, sets: list, say=None, **options) -> Fit:
    """Leave each credible set out of the prior, fit, and fit again from there with the full prior; keep the result with
    the highest objective. This leaves solutions in which one variant stands for two. `say` reports the progress of a long
    refinement."""
    trial = dict(options, max_sweeps=TRIAL_SWEEPS)
    best, last = first, time.perf_counter()
    for number, members in enumerate(sets):
        if say and time.perf_counter() - last > SAY_EVERY:
            say(f"{number} of {len(sets)} credible sets tried without their variants")
            last = time.perf_counter()
        reduced = np.array(weights, dtype=np.float64)
        reduced[members] = 0.0
        if not reduced.any():
            continue
        try:
            without = fit(H, u, reduced, start=None, **trial)
            again = fit(H, u, weights, start=without, **trial)
        except FitError:
            continue
        if again.objective > best.objective + 1e-3:
            best = again
    return best if best.converged or best is first else fit(H, u, weights, start=best, **options)


@dataclass
class CredibleSet:
    effect: int
    members: np.ndarray                              # positions, most probable first
    coverage: float
    purity: float                                    # smallest |correlation| between two members
    log10_bf: float


def credible_sets(result: Fit, R: np.ndarray, *, coverage: float = 0.95, purity: float = 0.5) -> list[CredibleSet]:
    """The smallest set of variants with total probability `coverage` for each effect, when it is not a repeat and its
    members are all correlated at `purity` or more (R: the LD matrix)."""
    found, seen = [], set()
    for l in np.flatnonzero(result.scale > 0):
        probability = _numbers(result.probability[l])
        order = np.argsort(-probability, kind="stable")
        reached = np.cumsum(probability[order])
        members = order[: int(np.searchsorted(reached, coverage)) + 1]
        key = np.sort(members).tobytes()
        if key in seen or np.abs(R[members[0], members]).min() < purity:
            continue
        lowest = float(np.abs(R[np.ix_(members, members)]).min())
        if lowest < purity:
            continue
        seen.add(key)
        found.append(CredibleSet(int(l), members, float(reached[members.size - 1]), lowest,
                                 float(result.log_bf[l] / np.log(10.0))))
    return sorted(found, key=lambda s: -s.log10_bf)
