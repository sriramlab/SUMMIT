"""summit.longitudinal: the covariance of a person's readings, the mean, and the phenotypes, against dense algebra."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from longitudinal_helpers import dense_covariance, functions, noise, schedule
from summit.core.tables import TableError
from summit.longitudinal import covariance as cov
from summit.longitudinal import phenotypes as ph

TRUTH = cov.Parameters(np.array([[0.5, 0.04], [0.04, 0.05]]), np.array([0.1, 0.2]), 0.12, 0.3)
WITH_START = cov.Parameters(np.array([[0.5, 0.04, -0.1], [0.04, 0.05, 0.02], [-0.1, 0.02, 0.06]]), np.array([0.1, 0.2]), 0.12, 0.3)
SETTINGS = [TRUTH, WITH_START, cov.Parameters(TRUTH.D, TRUTH.noise, 0.0, 1.0),
            cov.Parameters(np.array([[2.0, -0.6], [-0.6, 0.3]]), np.array([1e-3, 3.0]), 5.0, 20.0)]


@pytest.mark.parametrize("p", SETTINGS)
def test_covariance_products_and_likelihood_match_dense_matrices(p):
    rng = np.random.default_rng(1)
    s = schedule(rng, 60, entry=len(p.D) == 3)
    V = cov.Covariance(s, p)
    x = rng.normal(size=(s.readings, 4))
    dense = dense_covariance(s, p)
    F, M = functions(s), V.information()
    value, products = s.readings * np.log(2 * np.pi), 0.0
    for i, (a, b) in enumerate(zip(s.start[:-1], s.start[1:])):
        W = np.linalg.inv(dense[i])
        np.testing.assert_allclose(V.scores(x)[i], F[a:b].T @ W @ x[a:b], rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(M[i], F[a:b].T @ W @ F[a:b], rtol=1e-8, atol=1e-10)
        products = products + x[a:b].T @ W @ x[a:b]
        value += np.linalg.slogdet(dense[i])[1] + x[a:b, 0] @ W @ x[a:b, 0]
    np.testing.assert_allclose(V.products(x)[0], products, rtol=1e-9)
    np.testing.assert_allclose(V.products(x)[1], V.scores(x), rtol=1e-12)
    assert V.deviance(x[:, 0], gradient=False) == pytest.approx(value, rel=1e-10)


@pytest.mark.parametrize("p", SETTINGS)
def test_the_gradient_matches_numerical_derivatives(p):
    rng = np.random.default_rng(2)
    s = schedule(rng, 80, entry=len(p.D) == 3)
    r = noise(rng, s, TRUTH)
    serial = p.serial > 0
    theta = cov._pack(p, serial)
    np.testing.assert_allclose(cov._unpack(theta, s.functions, s.sources, serial)[0].D, p.D, rtol=1e-12)
    likelihood = cov.Likelihood(s.blocks(), r, serial)
    exact = likelihood(theta)[1]
    for k in range(theta.size):
        h = np.zeros(theta.size)
        h[k] = 1e-5
        assert exact[k] == pytest.approx((likelihood(theta + h)[0] - likelihood(theta - h)[0]) / 2e-5, rel=1e-4, abs=1e-5)


def test_readings_at_the_same_time_and_people_read_once():
    s = cov.Schedule(np.array([0, 1, 4]), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(4, int), 1)
    p = cov.Parameters(TRUTH.D, np.array([0.2]), 0.1, 0.3)
    V = cov.Covariance(s, p)
    dense = dense_covariance(s, p)
    x = np.array([1.0, -1.0, 2.0, 0.5])
    quadratic = sum(x[a:b] @ np.linalg.inv(d) @ x[a:b] for d, a, b in zip(dense, s.start[:-1], s.start[1:]))
    assert V.products(x)[0][0, 0] == pytest.approx(quadratic, rel=1e-3)       # kept SMALLEST_LAG apart


def test_the_mean_is_generalized_least_squares_with_collinear_columns():
    rng = np.random.default_rng(3)
    s = schedule(rng, 70)
    b = rng.normal(size=s.people)
    C = np.column_stack([np.ones(s.people), rng.normal(size=(s.people, 2)), b])       # the last repeats the start
    Z = np.column_stack([rng.normal(size=s.readings), s.since * b[s.person]])          # collinear with C x change
    y = rng.normal(size=s.readings)
    s = replace(s, entry=b)
    r = ph.Mean(s, C, Z).fit(WITH_START, y)
    phi = np.column_stack([np.ones(s.readings), s.since, b[s.person]])
    W = np.column_stack([C[s.person] * phi[:, [q]] for q in range(3)] + [Z])
    dense = dense_covariance(s, WITH_START)
    root = np.zeros((s.readings, s.readings))
    for V, i, j in zip(dense, s.start[:-1], s.start[1:]):
        root[i:j, i:j] = np.linalg.inv(np.linalg.cholesky(V))
    fitted = W @ np.linalg.lstsq(root @ W, root @ y, rcond=1e-10)[0]
    np.testing.assert_allclose(r, y - fitted, atol=1e-7)


def simulate(rng, people, p=TRUTH, unit=1.0, year=1.0, base=50.0):
    """Readings with covariate effects on level, change and start, in arbitrary units."""
    s = schedule(rng, people)
    C = np.column_stack([rng.normal(size=people), rng.integers(0, 2, people)])
    u = rng.normal(size=(people, len(p.D))) @ np.linalg.cholesky(p.D).T
    first = base + 8 * rng.random(people)
    b = first - first.mean()
    if len(p.D) == 3:                                       # p.D is per SD of the starting time
        u[:, 0] += b / b.std() * u[:, 2]
    i = s.person
    y = (3 + C[i] @ [0.4, -0.2] + s.since * (0.1 + C[i] @ [0.02, 0.05]) + 0.05 * b[i] * (1 + 0.3 * C[i, 0])
         + 0.01 * s.since ** 2 + 0.3 * s.source + u[i, 0] + s.since * u[i, 1] + noise(rng, s, p))
    return dict(y=unit * y, time=year * (first[i] + s.since), person=i, covariates=C, source=s.source,
                sources=("a", "b")), s


def test_phenotypes_match_dense_algebra_at_the_estimated_covariance():
    data, s = simulate(np.random.default_rng(4), 1200, WITH_START)
    out = ph.phenotypes("x", **data)
    q = out.summary
    D = [[q["person_covariance"][k] for k in row] for row in (("level", "level_change", "level_start"), ("level_change", "change",
                                                              "change_start"), ("level_start", "change_start", "start"))]
    p = cov.Parameters(np.array(D), np.array(list(q["noise_variance"].values())), q["serial_variance"], q["serial_time"])
    first = data["time"][s.start[:-1]]
    b = first - first.mean()
    s = replace(s, entry=b)
    phi = functions(s)
    C = np.column_stack([np.ones(s.people), data["covariates"]])
    Z = np.column_stack([ph.curve(data["time"]), s.since ** 2, s.source == 1, b[s.person] ** 2, b[s.person] * s.since])
    W = np.column_stack([C[s.person] * phi[:, [k]] for k in range(3)] + [Z / Z.std(0)])
    inverse = [np.linalg.inv(V) for V in dense_covariance(s, p)]
    ranges = list(zip(inverse, s.start[:-1], s.start[1:]))
    A = sum(W[i:j].T @ V @ W[i:j] for V, i, j in ranges)
    a = np.linalg.lstsq(A, sum(W[i:j].T @ V @ data["y"][i:j] for V, i, j in ranges), rcond=1e-12)[0]
    r = data["y"] - W @ a
    M = np.mean([phi[i:j].T @ V @ phi[i:j] for V, i, j in ranges], axis=0)
    t = np.array([phi[i:j].T @ V @ r[i:j] for V, i, j in ranges])
    np.testing.assert_allclose(out.values, np.linalg.solve(M, t.T).T, rtol=2e-5, atol=2e-5 * np.abs(out.values).max())
    # at the maximum of the likelihood the covariance of the scores is their information, so that of p is its inverse
    np.testing.assert_allclose(np.cov(out.values.T, bias=True), np.linalg.inv(M), atol=2e-3 * np.abs(np.linalg.inv(M)).max())


def test_order_units_and_sources_do_not_change_the_phenotypes():
    data, s = simulate(np.random.default_rng(5), 500)
    out = ph.phenotypes("x", **data)
    rng = np.random.default_rng(6)
    order = rng.permutation(s.readings)
    mixed = {k: (v[order] if k in ("y", "time", "person", "source") else v) for k, v in data.items()}
    mixed["y"] = mixed["y"] * 12.0 + 7.0
    mixed["time"] = mixed["time"] * 365.25
    again = ph.phenotypes("x", **mixed)
    np.testing.assert_array_equal(out.rows, again.rows)
    size = np.abs(out.values).max(axis=0)
    np.testing.assert_allclose(again.values / np.array([12.0, 12.0 / 365.25, 12.0 / 365.25]) / size, out.values / size,
                               atol=2e-4)
    assert again.summary["serial_time"] == pytest.approx(365.25 * out.summary["serial_time"], rel=1e-2)


def test_the_covariance_is_recovered_and_serial_correlation_is_not_read_as_change():
    data, s = simulate(np.random.default_rng(7), 20_000)
    q = ph.phenotypes("x", **data).summary
    assert q["converged"]
    assert q["person_covariance"]["level"] == pytest.approx(0.5, abs=0.02)
    assert q["person_covariance"]["change"] == pytest.approx(0.05, abs=0.006)
    assert list(q["noise_variance"].values()) == pytest.approx([0.1, 0.2], abs=0.01)
    assert q["serial_variance"] == pytest.approx(0.12, abs=0.015)
    assert q["serial_time"] == pytest.approx(0.3, abs=0.06)
    without = ph.phenotypes("x", **data, serial=False).summary
    assert without["person_covariance"]["change"] > 0.06


@pytest.mark.parametrize("seed", [31, 32, 36])
def test_the_covariance_settles_when_a_few_people_hold_extreme_readings(seed, monkeypatch):
    """The curvature among the first people is then far from that of everybody, and a variance can be at its bound."""
    data, s = simulate(np.random.default_rng(seed), 6000)
    size = np.random.default_rng(seed + 1).standard_t(2.2, s.people)
    data["y"] = data["y"] * np.abs(size)[data["person"]]
    found = []
    for first in (300, 6000):
        monkeypatch.setattr(ph, "FIRST_PEOPLE", first)
        found.append(ph.phenotypes("x", **data).summary)
        assert found[-1]["converged"] and found[-1]["evaluations"] < 200
    some, whole = (q["person_covariance"] for q in found)
    assert some["level"] == pytest.approx(whole["level"], rel=5e-3)
    assert some["change"] == pytest.approx(whole["change"], abs=2e-3)


def test_one_starting_time_leaves_out_start():
    data, s = simulate(np.random.default_rng(8), 300)
    data["time"] = s.since
    out = ph.phenotypes("x", **data)
    assert out.functions == ("level", "change") and out.values.shape[1] == 2


def test_too_few_people_with_two_times_is_an_error_without_values():
    data, s = simulate(np.random.default_rng(9), 300)
    once = np.isin(np.arange(s.readings), s.start[:-1])
    data = {k: (v[once] if k in ("y", "time", "person", "source") else v) for k, v in data.items()}
    with pytest.raises(TableError, match="300 people have readings, 0 of them at two or more"):
        ph.phenotypes("x", **data)


def test_blocks_of_readings_do_not_change_the_phenotypes(monkeypatch):
    data = simulate(np.random.default_rng(21), 1500)[0]
    whole = ph.phenotypes("x", **data)
    monkeypatch.setattr(cov, "BLOCK", 700)
    s = cov.Schedule(np.array([0, 3, 900, 901, 2000]), np.zeros(2000), np.zeros(2000, int), 1)
    blocks = s.blocks()
    assert [b.people.start for b in blocks] == [0] + [b.people.stop for b in blocks[:-1]] and blocks[-1].people.stop == 4
    assert sum(b.schedule.readings for b in blocks) == 2000
    np.testing.assert_allclose(ph.phenotypes("x", **data).values, whole.values, rtol=1e-6, atol=1e-8)


def test_a_start_among_some_people_and_one_at_a_boundary_reach_the_same_maximum(monkeypatch):
    data = simulate(np.random.default_rng(22), 4000)[0]
    whole = ph.phenotypes("x", **data).summary
    monkeypatch.setattr(ph, "FIRST_PEOPLE", 400)
    some = ph.phenotypes("x", **data).summary
    assert whole["converged"] and some["converged"]
    for key in ("level", "level_change", "change"):
        assert some["person_covariance"][key] == pytest.approx(whole["person_covariance"][key], abs=2e-3)
    assert some["serial_variance"] == pytest.approx(whole["serial_variance"], abs=2e-3)
    # a change with no variance of its own is a boundary; the search leaves it when the readings say so
    rng = np.random.default_rng(23)
    s = schedule(rng, 3000)
    own = rng.normal(size=(s.people, 2)) @ np.linalg.cholesky(TRUTH.D).T
    r = noise(rng, s, TRUTH) + own[s.person, 0] + s.since * own[s.person, 1]
    likelihood = cov.Likelihood(s.blocks(), r)
    best = likelihood.maximize(TRUTH)
    edge = cov.Parameters(np.array([[0.5, 0.0], [0.0, 0.0]]), np.array([0.1, 0.0]), 0.12, 0.3)
    again = likelihood.maximize(edge)
    assert again.deviance == pytest.approx(best.deviance, abs=0.05)
    assert best.parameters.D[1, 1] > 0.02
