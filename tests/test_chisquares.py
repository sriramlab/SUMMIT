"""Tail probabilities of weighted sums of chi-squares against exact values."""
import numpy as np
import pytest
from scipy import integrate, stats

from summit.core.chisquares import log_tail, tail


@pytest.mark.parametrize("count", [1, 2, 5, 60, 3000])
def test_equal_weights_give_the_chi_square(count):
    x = count + np.array([-0.5 * count, 0.0, 1.0, 4.0, 20.0]) * np.sqrt(2 * count)
    x = np.r_[x[x > 0], count + 900.0]
    exact = stats.chi2.logsf(x, count)
    use = exact > -650                                                    # scipy's own limit
    assert np.allclose(log_tail(np.full(count, 0.7), 0.7 * x)[use], exact[use], rtol=1e-10, atol=1e-11)


def test_pairs_of_weights_give_a_sum_of_exponentials():
    # each weight twice: sum_k l_k chi2_2 has the tail sum_k c_k exp(-x / (2 l_k)) with c_k = prod_{j != k} l_k / (l_k - l_j)
    l = np.array([1.0, 0.55, 0.2, 0.06])
    c = np.array([np.prod([a / (a - b) for b in l if b != a]) for a in l])
    x = np.array([0.4, 2.0, 5.0, 25.0, 200.0, 900.0])
    assert np.allclose(tail(np.repeat(l, 2), x), np.exp(-x[:, None] / (2 * l)) @ c, rtol=1e-9)


def test_two_unequal_weights():
    # condition on the first: integrate over the angle of the two normal variables
    a, b = 1.0, 0.03
    for x in (0.1, 1.0, 9.0, 60.0):
        exact = integrate.quad(lambda t: np.exp(-0.5 * x / (a * np.cos(t) ** 2 + b * np.sin(t) ** 2)), 0, np.pi / 2,
                               epsabs=0, epsrel=1e-12, limit=400)[0] * 2 / np.pi
        assert np.isclose(tail([a, b], x)[0], exact, rtol=1e-9)


def test_edges():
    assert tail([1.0, 0.0], [0.0, -1.0, np.nan])[:2].tolist() == [1.0, 1.0] and np.isnan(tail([1.0], np.nan))[0]
    assert tail([0.0], [0.0, 1.0]).tolist() == [0.0, 0.0]
    with pytest.raises(ValueError):
        tail([1.0, -0.1], 1.0)
