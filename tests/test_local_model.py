"""The regional model of summit fit local: strong effects, genome-wide parameters and the estimates of a pair."""
import numpy as np
import pytest
from scipy import stats

from summit.finemap import effects as single
from summit.local import borders, estimates, signals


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
    w = signals.Prior.start(1)
    f = signals.fit(S, u, D, w)
    lead = int(np.argmax(f.probability[:, 20, 0]))
    others = u[:, 0] - f.total[:, 0] + f.fitted[lead, :, 0]
    # density of the statistics for each variant and size, computed from the covariance matrix itself
    logs = np.empty((signals.SIZES.size, len(S)))
    for k, size in enumerate(signals.SIZES):
        for j in range(len(S)):
            V = np.diag(D[:, 0]) + size * np.outer(S[j], S[j])
            logs[k, j] = (-0.5 * np.linalg.slogdet(V)[1] - 0.5 * others @ np.linalg.solve(V, others)
                          + np.log(w.exists[lead, 0] * w.sizes[k, 0] / len(S)))
    none = -0.5 * np.log(D[:, 0]).sum() - 0.5 * (others ** 2 / D[:, 0]).sum() + np.log(1.0 - w.exists[lead, 0])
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
    f = signals.fit(S, u[:, None], np.ones((values.size, 1)), signals.Prior.start(1))
    other = single.fit(S @ S.T, S @ u, np.ones(len(S)), effects=5)
    assert np.linalg.norm(f.total[:, 0] - S.T @ other.effects.sum(axis=0)) < 0.5
    assert 1.9 < f.real.sum() < 2.6


def test_traits_together_or_one_at_a_time_and_going_on_from_an_earlier_fit():
    values, S = _region(5)
    rng = np.random.default_rng(6)
    u = rng.standard_normal((values.size, 4)) + np.outer(S[30], [0.0, 6.0, -10.0, 30.0])
    D, w = np.ones_like(u), signals.Prior.start(4)
    whole = signals.fit(S, u, D, w)
    for t in range(4):
        alone = signals.fit(S, u[:, [t]], D[:, [t]], w.of([t]))
        assert np.allclose(alone.total[:, 0], whole.total[:, t], atol=1e-6)
    again = signals.fit(S, u, D, w, start=whole)
    assert again.sweeps - whole.sweeps <= 2 and np.allclose(again.total, whole.total, atol=0.05)


@pytest.mark.parametrize("slope", [0.0, 0.4])
def test_degrees_of_freedom_that_two_fits_share(slope):
    """With the same noise in all directions, and with noise that grows along them by another amount for each trait."""
    values, S = _region(5)
    rng = np.random.default_rng(6)
    u = rng.standard_normal((values.size, 3)) + np.outer(S[30], [6.0, 8.0, 0.0]) + np.outer(S[5], [5.0, 0.0, 6.0])
    D = np.array([1.0, 1.1, 0.9]) + slope * np.outer(values, [1.0, 0.2, 0.0])
    f = signals.fit(S, u, D, signals.Prior.start(3))
    J = []
    for t in range(3):
        P = sum(np.diag(f.second[l, :, t]) - np.outer(f.mean[l, :, t], f.mean[l, :, t]) for l in range(len(f.mean)))
        J.append(S.T @ P @ S / D[:, t])
    direct = [[[np.trace(a @ b), np.trace(a @ b.T), np.trace((a * values) @ b.T)] for b in J] for a in J]
    for found, dense in zip(f.together(S, D, values), np.moveaxis(direct, 2, 0)):
        np.testing.assert_allclose(found, dense, atol=2e-2 * dense.max())
    # what the products of two linear fits lack of the noise that they share, and of the small effects
    spent, one = estimates.Spent.of(f, S, D, values), np.eye(values.size)
    for g, part, held in ((np.ones_like(values), spent.part, spent.df), (values, spent.part_small, spent.df * values[:, None])):
        lack = g.sum() - np.array([[np.trace((one - a) * g @ (one - b).T) for b in J] for a in J])
        held = held.sum(axis=0)
        pairs = np.triu_indices(3, 1)
        np.testing.assert_allclose((part * (held[:, None] + held))[pairs], lack[pairs], atol=2e-2 * lack.max())


def test_shares_of_one_are_no_shares():
    """The sums over directions for traits with missing statistics, when nothing is missing, with small effects outside the region."""
    values, S = _region(5)
    rng, C = np.random.default_rng(4), np.array([[1.0, 0.3], [0.3, 1.0]])
    outside, small = 0.3 * values, np.array([[0.3, 0.15], [0.15, 0.3]])
    u, _ = _draw(rng, values + outside, S, C, small, [(20, np.array([15.0, 12.0])), (50, np.array([0.0, 14.0]))])
    D = estimates.noise_of(values, outside, C, small, np.diag(small))
    f = signals.fit(S, u, D, signals.Prior.start(2))
    spent, none = estimates.Spent.of(f, S, D, values + outside), np.zeros((2, 2))
    found = []
    for shares in (None, estimates.Shares.of(*np.ones((2, values.size, 2, 2)), values + outside)):
        moments = estimates.Moments(2)
        moments.add(u - f.total, spent, values, outside, C, small, shares=shares)
        own = estimates.regional(u - f.total, spent, values, outside, C, small, f.total, shares)
        e = estimates.estimate(u, f, spent, values, outside, C, small, small, none, own, none, _same_everywhere(np.diag(small)), whole=60.0, shares=shares)
        found.append(np.stack([moments.product.sum(axis=0), estimates.regional(u - f.total, spent, values, outside, C, small, shares=shares)[0],
                               e.value, e.variance, e.strong]))
    np.testing.assert_allclose(found[1], found[0], rtol=1e-5)


def test_the_error_of_a_heritability_allows_for_effects_that_were_missed():
    """Effects drawn from the prior of the fit, most of them too small to be found."""
    values, S = _region(7)
    rng = np.random.default_rng(8)
    T = 600
    number = stats.binom.sf(np.arange(signals.EFFECTS), signals.EFFECTS, 0.1)      # of effects in a region: at least 1, 2, ...
    w = signals.Prior(np.repeat(number[:, None], T, axis=1), np.repeat(np.eye(signals.SIZES.size)[:, :1] * (1 - 1e-9) + 1e-10, T, axis=1))
    error, variance, plain = [], [], []
    for _ in range(4):
        b = np.zeros((len(S), T))
        for _ in range(signals.EFFECTS):
            here = np.flatnonzero(rng.random(T) < 0.1)
            np.add.at(b, (rng.integers(0, len(S), here.size), here), rng.normal(0, np.sqrt(signals.SIZES[0]), here.size))
        mean = S.T @ b
        u = mean + rng.standard_normal(mean.shape)
        f = signals.fit(S, u, np.ones_like(u), w, unsure=True)
        m = f.total
        error.append(2 * (m * u).sum(0) - (m * m).sum(0) - f.spread.sum(0) - (mean ** 2).sum(0))
        plain.append(4 * ((m * m).sum(0) + f.spread.sum(0)))
        variance.append(plain[-1] + f.unsure)
    error, variance, plain = map(np.concatenate, (error, variance, plain))
    assert abs(error.mean()) < 4 * error.std() / np.sqrt(error.size)
    assert 0.8 < np.mean(error ** 2) / variance.mean() < 1.05 < np.mean(error ** 2) / plain.mean()


def test_sizes_are_learned_from_many_regions():
    values, S = _region(7)
    rng = np.random.default_rng(8)
    w = signals.Prior.start(2)
    for _ in range(3):
        kept = []
        rng = np.random.default_rng(9)
        for r in range(150):
            u = rng.standard_normal((values.size, 2))
            if r % 3 == 0:
                u[:, 0] += S[rng.integers(len(S))] * rng.normal(0, 10.0)
            kept.append(signals.fit(S, u, np.ones_like(u), w).evidence)
        w = w.learn(kept)
    assert 0.2 < w.exists[0, 0] < 0.45 and w.exists[1:, 0].sum() < 0.1 and w.exists[:, 1].sum() < 0.1
    middle = float(np.exp((w.sizes[:, 0] * np.log(signals.SIZES)).sum()))
    assert 40 < middle < 200


def test_the_learned_prior_has_the_highest_likelihood_among_those_in_order():
    rng = np.random.default_rng(12)
    exists = np.array([0.2, 0.05, 0.3, 0.1, 0.02, 0.02, 0.01, 0.01])      # not in order: the constraint matters
    evidence = [np.where(rng.random(8)[:, None] < exists[:, None], rng.gamma(2.0, 2.0, (8, 9)), -rng.gamma(2.0, 1.0, (8, 9)))[..., None]
                for _ in range(400)]
    start = signals.Prior.start(1)
    found = start.learn(evidence, rounds=5000)
    assert (np.diff(found.exists[:, 0]) <= 0).all()

    def likelihood(q, w):
        table = np.stack(evidence)[..., 0]
        return np.log(q[None] * (np.exp(table) @ w) + 1 - q[None]).sum()
    best, before = likelihood(found.exists[:, 0], found.sizes[:, 0]), -np.inf
    for rounds in (1, 2, 4, 8, 16):
        step = start.learn(evidence, rounds=rounds)
        now = likelihood(step.exists[:, 0], step.sizes[:, 0])
        assert now >= before - 1e-9
        before = now
    for _ in range(300):                                                 # nothing nearby is better
        q = np.clip(np.sort(found.exists[:, 0] + rng.normal(0, 0.02, 8))[::-1], 1e-6, 1 - 1e-6)
        w = np.maximum(found.sizes[:, 0] + rng.normal(0, 0.02, 9), 1e-6)
        assert likelihood(q, w / w.sum()) < best + 1e-3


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
        half.add(u, None, values, np.zeros_like(values))
        moments.merge(half)
    got_C, got_S, _ = moments.line()
    assert np.allclose(got_C, C, atol=0.05) and np.allclose(got_S, small, atol=0.02)


def _same_everywhere(variances) -> estimates.Law:
    """All regions have these variances of small effects."""
    return estimates.Law(np.asarray(variances, dtype=float), np.zeros((len(variances), 1)), np.ones((len(variances), 1)))


@pytest.mark.parametrize("related", [False, True])
def test_estimates_are_unbiased_and_their_errors_are_right(related):
    C = np.array([[1.0, 0.3], [0.3, 1.0]])
    small = np.array([[0.05, 0.02], [0.02, 0.05]]) if related else np.array([[0.05, 0.0], [0.0, 0.05]])
    rng = np.random.default_rng(12)
    values, S = _region(13, variants=400, people=3000)
    outside = np.zeros_like(values)
    w = signals.Prior.start(2)
    none = np.zeros((2, 2))
    error, variance, wide = [], [], []
    for _ in range(150):
        strong = [(20, np.array([12.0, 9.0]))] if related else [(20, np.array([12.0, 0.0])), (60, np.array([0.0, 9.0]))]
        u, truth = _draw(rng, values, S, C, small, strong)
        D = estimates.noise_of(values, outside, C, small, np.diag(small))
        f = signals.fit(S, u, D, w)
        spent = estimates.Spent.of(f, S, D, values)
        own = estimates.regional(u - f.total, spent, values, outside, C, small, f.total)
        e = estimates.estimate(u, f, spent, values, outside, C, small, small, none, own, none, _same_everywhere(np.diag(small)))
        error.append(e.value - truth)
        variance.append(e.variance)
        wide.append(e.everywhere - truth)
    error, variance, wide = np.array(error), np.array(variance), np.array(wide)
    spread = error.std(axis=0)
    assert (np.abs(error.mean(axis=0)) < 4 * spread / np.sqrt(150) + 0.5).all()
    assert np.allclose(spread / np.sqrt(variance.mean(axis=0)), 1.0, atol=0.2)
    assert (spread < wide.std(axis=0)).all()



def test_the_covariance_of_small_effects_is_whole_when_the_fits_took_a_part_of_them():
    """The strong effects of two traits fitted in many regions, each fit holding a part of the small effects too."""
    C, small = np.array([[1.0, 0.3], [0.3, 1.0]]), np.array([[0.3, 0.15], [0.15, 0.3]])
    rng, w, none = np.random.default_rng(3), signals.Prior.start(2), np.zeros((2, 2))
    made = [_region(k, variants=100, people=2000) for k in range(12)]
    value, truth, taken = [], [], []
    for r in range(900):
        values, S = made[r % 12]
        strong = []
        for t in range(2):
            for j in rng.choice(100, rng.integers(1, 4), replace=False):
                size = rng.normal(0, 9)
                strong.append((j, size * (np.eye(2)[t] + (0.7 * np.eye(2)[1 - t] if r % 2 else 0.0))))
        u, real = _draw(rng, values, S, C, small, strong)
        outside, D = np.zeros_like(values), estimates.noise_of(values, np.zeros_like(values), C, small, np.diag(small))
        f = signals.fit(S, u, D, w)
        spent = estimates.Spent.of(f, S, D, values)
        found, _ = estimates.regional(u - f.total, spent, values, outside, C, small)
        own = estimates.regional(u - f.total, spent, values, outside, C, small, f.total)
        e = estimates.estimate(u, f, spent, values, outside, C, small, found, none, own, none, _same_everywhere(np.diag(small)), whole=100)
        value.append(e.value), truth.append(real), taken.append((spent.df * values[:, None]).sum() / values.sum())
    value, truth = np.array(value), np.array(truth)
    error = (value - truth)[:, 0, 1]
    assert np.mean(taken) > 0.15                     # enough for the test to see the difference: left out, the sum is 4% low
    assert abs(error.mean()) < 3 * error.std() / 30
    assert abs(value[:, 0, 0].sum() / truth[:, 0, 0].sum() - 1.0) < 0.02


def test_the_score_has_the_tails_of_a_sum_of_products():
    rng = np.random.default_rng(14)
    a, n, rho, normal = np.array([[3.0], [2.0], [0.5]]), np.array([[1.0], [1.0], [20.0]]), 0.6, 2.0
    draws = np.sqrt(normal) * rng.standard_normal(2_000_000)
    for one, times in zip(a[:, 0], n[:, 0].astype(int)):
        for _ in range(times):
            y = rng.standard_normal(draws.size)
            draws += one * (y * (rho * y + np.sqrt(1 - rho ** 2) * rng.standard_normal(draws.size)) - rho)
    for level in (1e-4, 1e-2, 0.2, 0.45, 0.55, 0.8, 0.99, 0.9999):
        x = np.quantile(draws, 1 - level)
        ones = np.ones((3, 1))
        r = estimates._saddlepoint(np.array([x + (n * a * rho).sum()]), np.array([normal]), a, rho * ones, ones, ones, n)[0]
        assert stats.norm.sf(r) == pytest.approx(level, rel=0.12 if level < 1e-3 else 0.05)


@pytest.mark.parametrize("shared", [0.0, 0.6])
def test_the_score_holds_when_the_variance_of_the_small_effects_is_wrong_and_gains_when_the_region_is_correlated(shared, monkeypatch):
    """Five pairs of traits at a time; the two of a pair share noise, and small effects when `correlation` is not 0."""
    values = _region(16)[0]
    rng, P, small = np.random.default_rng(17), 10, 0.8
    in_pairs = lambda r: np.eye(P) + r * np.kron(np.eye(P // 2), np.array([[0.0, 1.0], [1.0, 0.0]]))
    C, none = in_pairs(shared), np.zeros((values.size, P))
    spent, outside = estimates.Spent(none, none, *np.repeat([[[0.0]], [[1.0]], [[1.0]]], P * P).reshape(3, P, P)), np.zeros(values.size)

    def rates(correlation, assumed):
        S, out = small * assumed * np.eye(P), []
        for _ in range(400):
            y = rng.standard_normal(none.shape) @ np.linalg.cholesky(C).T
            y += np.sqrt(small * values)[:, None] * (rng.standard_normal(none.shape) @ np.linalg.cholesky(in_pairs(correlation)).T)
            own, _, squares, _ = estimates.regional(y, spent, values, outside, C, S, none)
            zero, ones = np.zeros((P, P)), np.ones((P, P))
            found = estimates.score(own, zero, zero, ones, squares, estimates.Pairs.of(values, outside, C, S),
                                    small * assumed * ones, zero)
            out.append(found[np.arange(0, P, 2), np.arange(1, P, 2)])
        p = 2.0 * stats.norm.sf(np.abs(out))
        return (p < 0.05).mean(), (p < 0.001).mean()
    for assumed in (0.5, 2.0):
        often, seldom = rates(0.0, assumed)
        assert 0.7 < often / 0.05 < 1.6 and seldom < 0.006
    found = rates(0.9, 1.0)[1]
    monkeypatch.setattr(estimates, "FEW", np.inf)    # the plain law of the sum of products
    assert found > 1.3 * rates(0.9, 1.0)[1]


@pytest.mark.parametrize("size", [0.0, 3.5])
def test_no_covariance_gives_uniform_p_values_with_shared_noise(size):
    """The hardest case for a fit: a weak signal in one trait at most, and noise that the two traits share."""
    C = np.array([[1.0, 0.6], [0.6, 1.0]])
    rng, values_s = np.random.default_rng(15), _region(16, variants=150, people=2000)
    values, S = values_s
    draws, small, zero = 6000, np.zeros((2, 2)), np.zeros_like(values)
    noise = rng.standard_normal((values.size, 2, draws)).transpose(0, 2, 1) @ np.linalg.cholesky(C).T
    one = noise[..., 0] + np.outer(S[40], np.full(draws, size))
    w = signals.Prior.start(120)
    D = np.ones((values.size, 1))
    scores = []
    for k in range(draws // 60):                     # traits side by side are independent draws of the first or the second trait
        at = slice(60 * k, 60 * (k + 1))
        u = np.concatenate([one[:, at], noise[:, at, 1]], axis=1)
        f = signals.fit(S, u, np.repeat(D, 120, axis=1), w)
        big = np.eye(120) + 0.6 * (np.eye(120, k=60) + np.eye(120, k=-60))
        spent = estimates.Spent.of(f, S, np.repeat(D, 120, axis=1), values)
        none = np.zeros((120, 120))
        e = estimates.estimate(u, f, spent, values, zero, big, none, none, none, (none, none + 1.0, none, np.zeros((2, 3, 120, 120))), none,
                               _same_everywhere(np.zeros(120)))
        scores.append(e.score[np.arange(60), np.arange(60, 120)])
    p = 2.0 * stats.norm.sf(np.abs(np.concatenate(scores)))
    assert np.mean(p < 0.05) < 0.065 and np.mean(p < 1e-3) < 0.003


def test_a_fit_that_took_a_part_of_a_direction_moves_with_the_products():
    """No noise in common: one trait has many small effects, the other the prior of a trait with strong effects in some regions, but none here.
    Its weak fits leave most of what they were made from in the rest, which enters the products; these count little here."""
    values, S = _region(16, variants=300, people=3000)
    rng, half = np.random.default_rng(25), 40
    small, zero = np.diag(np.repeat([0.05, 0.2], half)), np.zeros_like(values)
    prior = signals.Prior(np.repeat(np.c_[0.3 * 0.2 ** np.arange(8.0), np.full(8, 1e-6)], half, axis=1), np.tile(np.where(np.arange(9) == 0, 0.92, 0.01)[:, None], (1, 2 * half)))
    C, none = np.eye(2 * half), np.zeros((2 * half,) * 2)
    D, scores = estimates.noise_of(values, zero, C, small, np.diag(small)), []
    for _ in range(12):
        u = np.sqrt(D) * rng.standard_normal(D.shape)
        f = signals.fit(S, u, D, prior)
        spent = estimates.Spent.of(f, S, D, values)
        own = estimates.regional(u - f.total, spent, values, zero, C, small, f.total)
        e = estimates.estimate(u, f, spent, values, zero, C, small, small, none, own, 0.02 * own[1], _same_everywhere(np.diag(small)))
        scores.append(e.score[:half, half:].ravel())
    p = 2.0 * stats.norm.sf(np.abs(np.concatenate(scores)))
    assert 0.03 < (p < 0.05).mean() < 0.06 and (p < 0.001).mean() < 0.002


def test_regional_values_are_pulled_to_the_genome_as_far_as_the_regions_say():
    rng = np.random.default_rng(21)
    V = 0.0057 * rng.gamma(10.0, 0.1, 2200)
    for truth in (np.zeros(2200), rng.normal(0.0, 0.07, 2200), np.where(rng.random(2200) < 0.03, 0.3, 0.0)):
        B = 0.1 + truth + rng.normal(0.0, np.sqrt(V))
        law = estimates.pool(B, V, 0.1 + truth.mean())
        value, variance, weight = law.given(B, V)
        between, error = law.spread, value - 0.1 - truth
        assert (value / V).sum() == pytest.approx((B / V).sum(), rel=0.01)
        assert np.sqrt((error ** 2).mean()) < 0.75 * np.sqrt(V.mean()) and (np.abs(error) < 1.96 * np.sqrt(variance + 1e-5)).mean() > 0.92
        assert between == pytest.approx((truth ** 2).mean(), abs=0.0025) and (0 <= weight).all() and (weight <= 1).all()
    far = truth > 0.2                                # one normal law would leave these at a third of their distance
    assert error[far].mean() > -0.12 and (np.abs(error[far]) < 1.96 * np.sqrt(variance[far])).mean() > 0.6


def test_a_chance_excursion_of_shared_noise_is_not_held_against_itself():
    """Pairs of traits with noise alone, nearly all of it shared, in a genome where a tenth of the regions seem to have small effects. An
    excursion raises the products and the sums of squares together, and the latter must not pass for effects that are unrelated."""
    values, S = _region(16, variants=400, people=4000)
    rng, P = np.random.default_rng(24), 20
    C = np.eye(P) + 0.9 * np.kron(np.eye(P // 2), np.array([[0.0, 1.0], [1.0, 0.0]]))
    none, zero, still = np.zeros((P, P)), np.zeros(values.size), np.zeros((values.size, P))
    spent = estimates.Spent(still, still, none, none + 1.0, none + 1.0)
    nothing = signals.fit(S, still, np.ones_like(still), signals.Prior.start(P))
    nothing.fitted[:] = 0.0
    p, root = [], np.linalg.cholesky(C).T
    for _ in range(300):
        u = rng.standard_normal(still.shape) @ root
        own = estimates.regional(u, spent, values, zero, C, none, still)
        V = own[1]
        law = estimates.Law(np.zeros(P), np.outer(np.diag(V), [0.0, 4.0]), np.tile([0.9, 0.1], (P, 1)))
        small = np.diag(np.maximum(law.given(np.diag(own[0]), np.diag(V))[0], 0.0))
        e = estimates.estimate(u, nothing, spent, values, zero, C, none, small, none, own, none + V[0, 0], law)
        p.append(2.0 * stats.norm.sf(np.abs(e.score[np.arange(0, P, 2), np.arange(1, P, 2)])))
    p = np.concatenate(p)
    assert 0.035 < (p < 0.05).mean() < 0.065 and (p < 0.001).mean() < 0.0027 and p.min() > 1e-6


@pytest.mark.parametrize("sizes, kept", [((12.0, 0.0), 1), ((15.0, 15.0), 2), ((40.0, -30.0), 2)])
def test_effects_on_the_two_sides_of_a_border_are_one_signal_or_two(sizes, kept):
    rng = np.random.default_rng(23)
    x = rng.standard_normal((4000, 120))
    for j in range(1, 120):
        x[:, j] = 0.9 * x[:, j - 1] + np.sqrt(0.19) * x[:, j]
    x = (x - x.mean(0)) / x.std(0)
    R = x.T @ x / len(x)
    halves, sides = (slice(0, 60), slice(60, 120)), {}
    root, draws = np.linalg.cholesky(R + 1e-9 * np.eye(120)), 40
    b = np.zeros(120)
    b[59], b[61] = sizes                             # the correlation of the two variants is about 0.8
    z = (R @ b)[:, None] + root @ rng.standard_normal((120, draws))
    prior = signals.Prior(np.repeat(0.2 ** np.arange(1.0, 9.0)[:, None], draws, axis=1), np.full((9, draws), 1.0 / 9))
    for r, half in enumerate(halves):
        values, vectors = np.linalg.eigh(R[half, half])
        use = values > 0.01
        S = vectors[:, use] * np.sqrt(values[use])
        u = vectors[:, use].T @ z[half] / np.sqrt(values[use])[:, None]
        D = np.ones_like(u)
        f = signals.fit(S, u, D, prior)
        names = np.stack(np.nonzero(f.real > 0.02))
        chance, effects, second = (part[names[0], :, names[1]].T for part in (f.probability, f.mean, f.second))
        sides[r] = borders.Side.of(r, names, chance, effects, second, S, u, D)
    assert min(side.names.shape[1] for side in sides.values()) >= draws                       # both sides see it
    changes = borders.weigh(borders.compare(sides[0], sides[1], R[halves[0], halves[1]]), prior)
    left = np.zeros((2, draws))                      # what the sides' effects explain, as statistics at the two variants
    count = np.zeros(draws)
    for r, at in ((0, 59), (1, 1)):
        for k, (effect, trait) in enumerate(sides[r].names.T):
            factor = changes.get(r, {}).get((effect, trait), 1.0)
            left[r, trait] += factor * sides[r].effects[:, k].sum()
            count[trait] += factor != 0.0
    assert np.mean(count == kept) > 0.7
    assert np.allclose(np.median(left, axis=1), sizes, atol=2.5)


def test_traits_with_one_variant_in_common_have_it_on_the_same_side_of_a_border():
    rng, draws = np.random.default_rng(26), 60
    x = rng.standard_normal((4000, 80))
    for j in range(35, 45):                          # as good as one variant, on both sides
        x[:, j] = x[:, 35] + 0.12 * x[:, j] * (j != 35)
    x = (x - x.mean(0)) / x.std(0)
    R = x.T @ x / len(x)
    z = np.outer(R[42], np.repeat([17.0, 12.0], draws)) + np.linalg.cholesky(R) @ rng.standard_normal((80, 2 * draws))
    prior = signals.Prior(np.repeat(0.2 ** np.arange(1.0, 9.0)[:, None], 2 * draws, axis=1), np.full((9, 2 * draws), 1.0 / 9))

    fits = []
    for half in (slice(0, 40), slice(40, 80)):
        values, vectors = np.linalg.eigh(R[half, half])
        S, u = vectors * np.sqrt(values), vectors.T @ z[half] / np.sqrt(values)[:, None]
        fits.append((S, u, signals.fit(S, u, np.ones_like(u), prior)))
    stays = np.zeros((2, 2 * draws))
    for first in range(draws):                       # a pair of traits at a time
        sides = []
        for r, (S, u, f) in enumerate(fits):
            effect, trait = np.nonzero(f.real > 0.5)
            two = np.isin(trait, (first, first + draws))
            effect, trait = effect[two], trait[two]
            sides.append(borders.Side.of(r, np.stack([effect, trait]), *(part[effect, :, trait].T for part in (f.probability, f.mean, f.second)),
                                         S, u, np.ones_like(u)))
        changes = borders.weigh(borders.compare(*sides, R[:40, 40:]), prior)
        for side in sides:
            for effect, trait in side.names.T:
                stays[side.region, trait] += changes.get(side.region, {}).get((effect, trait), 1.0) != 0.0
    assert (stays.sum(axis=0) == 1).mean() > 0.95 and (stays[1, :draws] == stays[1, draws:]).mean() > 0.95


def test_a_trait_without_data_does_not_unsettle_the_border_of_the_others():
    """Its effects have the size 0; what supports a place is then what the other traits say."""
    rng = np.random.default_rng(41)
    S, effects = rng.standard_normal((30, 20)), np.zeros((30, 3))
    effects[5, :2] = 9.0, 8.0
    chance = (effects != 0.0).astype(float)
    chance[7, 2] = 1.0
    side = borders.Side.of(0, np.array([[0, 0, 0], [0, 1, 2]]), chance, effects, effects ** 2, S, S.T @ effects, np.ones((20, 3)))
    np.testing.assert_allclose(side.support[:2], (side.seen[:2] ** 2).sum())
    assert side.support[2] == 0.0
