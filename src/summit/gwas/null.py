"""Null logistic regression of a binary trait on its covariates (iteratively reweighted least squares)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..core.tables import TableError


class SeparationError(ValueError):
    pass


@dataclass(frozen=True)
class LogisticNull:
    coefficients: np.ndarray   # on the design columns given
    mu: np.ndarray             # fitted probabilities
    iterations: int


def fit_logistic_null(design: np.ndarray, y: np.ndarray, names: Sequence[str], *, trait: str,
                      max_iter: int = 60, tol: float = 1e-9) -> LogisticNull:
    """Maximum-likelihood logistic fit of 0/1 ``y`` on ``design`` (first column the intercept), by Newton steps that are halved
    where a whole one would lower the likelihood (few cases and a strong covariate)."""
    design = np.asarray(design, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, k = design.shape
    cases = float(y.sum())
    if cases < 1 or cases > n - 1:
        raise TableError(f"trait {trait!r} has {int(cases)} cases among {n} people; a binary trait needs both")
    beta = np.zeros(k)
    beta[0] = np.log(cases / (n - cases))
    eta = design @ beta
    likelihood = lambda eta: float(y @ eta - np.logaddexp(0.0, eta).sum())
    reached = likelihood(eta)
    for iteration in range(1, max_iter + 1):
        with np.errstate(over="ignore"):                             # a probability of 0 when a covariate separates the cases
            mu = 1.0 / (1.0 + np.exp(-eta))
        w = mu * (1.0 - mu)
        hessian = (design * w[:, None]).T @ design
        gradient = design.T @ (y - mu)
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            raise SeparationError(_separation_message(trait, names, beta)) from None
        whole = True
        for _ in range(40):
            moved = design @ (beta + step)
            now = likelihood(moved)
            if now >= reached - 1e-10 * (1.0 + abs(reached)):             # False for NaN too
                break
            step, whole = 0.5 * step, False
        beta, eta, reached = beta + step, moved, now
        # Newton steps shrink quadratically near a finite maximum; under separation they stay near 1 while the
        # deviance still falls geometrically, so convergence is judged on the step alone
        if whole and np.max(np.abs(step)) <= tol * (1.0 + np.max(np.abs(beta))):
            break
    else:
        raise SeparationError(_separation_message(trait, names, beta))
    if not np.all(np.isfinite(beta)) or np.max(np.abs(eta)) > 30:
        raise SeparationError(_separation_message(trait, names, beta))
    mu = 1.0 / (1.0 + np.exp(-eta))
    return LogisticNull(beta, mu, iteration)


def _separation_message(trait: str, names: Sequence[str], beta: np.ndarray) -> str:
    large = [name for name, b in zip(names[1:], beta[1:]) if not np.isfinite(b) or abs(b) > 10]
    hint = f" The covariate(s) {', '.join(map(repr, large))} have very large effects." if large else ""
    return (f"the null logistic model of trait {trait!r} does not converge: a covariate may separate cases from "
            f"controls (for example sex for a sex-specific disease).{hint} Restrict the sample or leave that covariate out.")
