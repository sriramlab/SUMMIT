"""P(sum_k weights_k chi2_1 > value), accurate relative to its size however small it is.

With K(s) = -1/2 sum_k log(1 - 2 weights_k s), the integral of exp(K(s) - s value) / s over s, divided by 2 pi i, along a path that
crosses the real axis between 0 and 1 / (2 max weights) is the probability, and along a path that crosses it below 0 the
probability minus one. The first serves values above the mean and the second values below. The path starts at the saddle point of
the integrand, follows the steepest descent to second order and opens to the right, where the integrand decays exponentially and
is singular on the real axis only. The trapezoid rule then converges exponentially, and the number of points is doubled until
the result settles (relative change 1e-10). The compiled code is in src/native/gene_variance.inc."""
from __future__ import annotations

import numpy as np

from .. import gwascore


def log_tail(weights, values) -> np.ndarray:
    """The natural logarithm of P(sum_k weights_k chi2_1 > value) for each value; weights are not negative."""
    weights = np.ascontiguousarray(weights, float).ravel()
    values = np.ascontiguousarray(np.atleast_1d(values), float).ravel()
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("weights of chi-squares must be finite and not negative")
    out = np.empty(values.size)
    gwascore.chi_square_log_tails(weights, values, out)
    return out


def tail(weights, values) -> np.ndarray:
    return np.exp(log_tail(weights, values))
