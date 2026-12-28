"""The regional model of summit fit local: strong effects, genome-wide parameters and the estimates of a pair."""
import numpy as np
import pytest

from summit.finemap import effects as single
from summit.local import estimates, signals


def _region(seed, variants=60, people=400, smallest=0.1):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((people, variants))
    for j in range(1, variants):                     # neighbours correlated at about 0.8
        x[:, j] = 0.8 * x[:, j - 1] + 0.6 * x[:, j]
    x = (x - x.mean(0)) / x.std(0)
    values, vectors = np.linalg.eigh(x.T @ x / people)
    keep = values >= smallest
    values, vectors = values[keep][::-1], vectors[:, keep][:, ::-1]
    return values, vectors * np.sqrt(values)


def _posterior_mean(S, d, u, weights, start=None):
    return signals.fit(S, u, 1.0 / d, weights, start=start)


def test_one_effect_matches_the_sum_over_all_variants_and_sizes():
    values, S = _region(1)
    rng = np.random.default_rng(2)
    u = (S[20] * 7.0 + rng.standard_normal(values.size))[:, None]
    D = (1.0 + 0.05 * values)[:, None]
    w = signals.start_sizes(1)
    f = signals.fit(S, u, D, w)
    lead = int(np.argmax(f.probability[:, 20, 0]))
    others = u[:, 0] - f.total[:, 0] + f.fitted[lead, :, 0]
    # density of the statistics for each variant and size, computed from the covariance matrix itself
    logs = np.empty((signals.SIZES.size, len(S)))
    for k, size in enumerate(signals.SIZES):
        for j in range(len(S)):
            V = np.diag(D[:, 0]) + size * np.outer(S[j], S[j])
            logs[k, j] = (-0.5 * np.linalg.slogdet(V)[1] - 0.5 * others @ np.linalg.solve(V, others)
                          + np.log(w[k + 1, 0] / len(S)))
    none = -0.5 * np.log(D[:, 0]).sum() - 0.5 * (others ** 2 / D[:, 0]).sum() + np.log(w[0, 0])
    top = max(logs.max(), none)
    p = np.exp(logs - top)
    p /= p.sum() + np.exp(none - top)
    assert np.allclose(f.probability[lead, :, 0], p.sum(axis=0), atol=2e-3)
    assert np.allclose(f.spread[:, 0], sum((S.T ** 2) @ f.second[l, :, 0] - (S.T @ f.mean[l, :, 0]) ** 2
                                           for l in range(len(f.mean))), atol=1e-8)


def test_strong_effects_agree_with_the_fine_mapping_fit():
    values, S = _region(3)
    rng = np.random.default_rng(4)
    u = S[10] * 12.0 - S[45] * 9.0 + rng.standard_normal(values.size)
    f = signals.fit(S, u[:, None], np.ones((values.size, 1)), signals.start_sizes(1))
    other = single.fit(S @ S.T, S @ u, np.ones(len(S)), effects=5)
    assert np.linalg.norm(f.total[:, 0] - S.T @ other.effects.sum(axis=0)) < 0.5
    assert 1.9 < f.real.sum() < 2.6


def test_traits_together_or_one_at_a_time_and_going_on_from_an_earlier_fit():
    values, S = _region(5)
    rng = np.random.default_rng(6)
    u = rng.standard_normal((values.size, 4)) + np.outer(S[30], [0.0, 6.0, -10.0, 30.0])
    D, w = np.ones_like(u), signals.start_sizes(4)
    whole = signals.fit(S, u, D, w)
    for t in range(4):
        alone = signals.fit(S, u[:, [t]], D[:, [t]], w[:, [t]])
        assert np.allclose(alone.total[:, 0], whole.total[:, t], atol=1e-6)
    again = signals.fit(S, u, D, w, start=whole)
    assert again.sweeps - whole.sweeps <= 2 and np.allclose(again.total, whole.total, atol=0.05)


def test_sizes_are_learned_from_many_regions():
    values, S = _region(7)
    rng = np.random.default_rng(8)
    w = signals.start_sizes(2)
    for _ in range(3):
        kept = []
        rng = np.random.default_rng(9)
        for r in range(150):
            u = rng.standard_normal((values.size, 2))
            if r % 3 == 0:
                u[:, 0] += S[rng.integers(len(S))] * rng.normal(0, 10.0)
            kept.append(signals.fit(S, u, np.ones_like(u), w).evidence)
        w = np.stack([signals.learn_sizes(np.concatenate([k[..., t] for k in kept]), w[:, t]) for t in range(2)], axis=1)
    effects = signals.EFFECTS * (1.0 - w[0])
    assert 0.2 < effects[0] < 0.5 and effects[1] < 0.1
    middle = float(np.exp((w[1:, 0] * np.log(signals.SIZES)).sum() / w[1:, 0].sum()))
    assert 40 < middle < 200


def _draw(rng, values, S, C, small, strong):
    """strong: list of (variant, sizes by trait)."""
    P = len(C)
    b = rng.standard_normal((len(S), P)) @ np.linalg.cholesky(small + 1e-12 * np.eye(P)).T
    for j, size in strong:
        b[j] += size
    mean = S.T @ b
    return mean + rng.standard_normal((values.size, P)) @ np.linalg.cholesky(C).T, mean.T @ mean


def test_the_genome_wide_line_gives_back_noise_and_small_effects():
    C = np.array([[1.05, 0.3], [0.3, 1.0]])
    small = np.array([[0.2, 0.06], [0.06, 0.1]])
    rng, moments = np.random.default_rng(10), estimates.Moments(2)
    for r in range(300):
        values, S = _region(r % 12 + 20)
        u, _ = _draw(rng, values, S, C, small, [])
        half = estimates.Moments(2)
        half.add(u, None, values)
        moments.merge(half)
    got_C, got_S, _ = moments.line()
    assert np.allclose(got_C, C, atol=0.05) and np.allclose(got_S, small, atol=0.02)


@pytest.mark.parametrize("related", [False, True])
def test_estimates_are_unbiased_and_their_errors_are_right(related):
    C = np.array([[1.0, 0.3], [0.3, 1.0]])
    small = np.array([[0.05, 0.02], [0.02, 0.05]]) if related else np.array([[0.05, 0.0], [0.0, 0.05]])
    rng = np.random.default_rng(12)
    values, S = _region(13, variants=400, people=3000)
    outside = np.zeros_like(values)
    w = signals.start_sizes(2)
    between, weight = np.zeros((2, 2)), np.zeros((2, 2))
    error, variance, wide = [], [], []
    for _ in range(150):
        strong = [(20, np.array([12.0, 9.0]))] if related else [(20, np.array([12.0, 0.0])), (60, np.array([0.0, 9.0]))]
        u, truth = _draw(rng, values, S, C, small, strong)
        D = estimates.noise_of(values, outside, C, small, small)
        f = signals.fit(S, u, D, w)
        own, own_variance = estimates.regional(u - f.total, f.spread, values, outside, C, small, small)
        e = estimates.estimate(u, D, f, values, outside, C, small, small, own, own_variance, between, weight)
        error.append(e.value - truth)
        variance.append(e.variance)
        wide.append(e.everywhere - truth)
    error, variance, wide = np.array(error), np.array(variance), np.array(wide)
    spread = error.std(axis=0)
    assert (np.abs(error.mean(axis=0)) < 4 * spread / np.sqrt(150) + 0.5).all()
    assert np.allclose(spread / np.sqrt(variance.mean(axis=0)), 1.0, atol=0.2)
    assert (spread < wide.std(axis=0)).all()
