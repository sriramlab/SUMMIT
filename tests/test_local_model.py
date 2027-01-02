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
        e = estimates.estimate(u, f, spent, values, outside, C, small, small, none, whole=60.0, shares=shares)
        found.append(np.stack([moments.product.sum(axis=0), estimates.regional(u - f.total, spent, values, outside, C, small, shares=shares)[0],
                               e.value, e.variance, e.with_first, e.variances_together, e.score, e.model, e.model_variance, e.strong]))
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
    got_C, got_S, *errors = moments.line()
    assert np.allclose(got_C, C, atol=0.05) and np.allclose(got_S, small, atol=0.02)
    for got, true, variance in ((got_S, small, errors[0]), (got_C, C, errors[1])):
        assert (np.abs(got - true) < 4 * np.sqrt(variance)).all() and (variance < 0.02 ** 2).all()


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
        e = estimates.estimate(u, f, spent, values, outside, C, small, small, none)
        error.append([e.value - truth, e.model - truth])
        variance.append([e.variance, e.model_variance])
    error, variance = np.array(error), np.array(variance)
    spread = error.std(axis=0)
    assert (np.abs(error.mean(axis=0)) < 4 * spread / np.sqrt(150) + np.array([0.0, 0.5])[:, None, None]).all()
    assert np.allclose(spread / np.sqrt(variance.mean(axis=0)), 1.0, atol=0.2)
    assert (spread[1] < spread[0]).all()             # the model knows where the heritability is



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
        e = estimates.estimate(u, f, spent, values, outside, C, small, found, none, whole=100)
        value.append(e.model), truth.append(real), taken.append((spent.df * values[:, None]).sum() / values.sum())
    value, truth = np.array(value), np.array(truth)
    error = (value - truth)[:, 0, 1]
    assert np.mean(taken) > 0.15                     # enough for the test to see the difference: left out, the sum is 4% low
    assert abs(error.mean()) < 3 * error.std() / 30
    assert abs(value[:, 0, 0].sum() / truth[:, 0, 0].sum() - 1.0) < 0.02


def _sums(rng, n, F, effects, draws):
    """Products u_i'u_j of `draws` regions with n directions: effects (directions x traits) that stay, and noise F in each direction."""
    u = np.zeros((draws, n, len(F)))
    u[:, :len(effects)] = effects
    u += rng.standard_normal(u.shape) @ np.linalg.cholesky(F).T
    return np.einsum("rki,rkj->rij", u, u)


CANCELLING = np.array([[12.0, 9.0], [8.0, -13.5]])   # two directions that both traits have; their products add up to 0


@pytest.mark.parametrize("effects", [np.zeros((1, 2)), CANCELLING, np.array([[15.0, 11.0]])])
def test_the_sums_are_unbiased_and_their_errors_are_known(effects):
    rng, n, F, draws = np.random.default_rng(31), 80, np.array([[1.1, 0.5], [0.5, 1.0]]), 20_000
    truth, found = effects.T @ effects, []
    U = _sums(rng, n, F, effects, draws)
    found = U - n * F
    at = (0, 1, 0), (0, 1, 1)                        # the two variances and the covariance
    errors = np.stack([(found - truth)[:, a, b] for a, b in zip(*at)], axis=1)
    assert (np.abs(errors.mean(axis=0)) < 4 * errors.std(axis=0) / np.sqrt(draws)).all()
    # the formulas at the truth, which the products n F + truth give
    value, variance, _, with_first, together, _ = estimates.unbiased(n * F + truth, n, F)
    np.testing.assert_allclose(value, truth, atol=1e-9)
    V = np.array([[variance[0, 0], together[0, 1], with_first[0, 1]], [together[0, 1], variance[1, 1], with_first[1, 0]],
                  [with_first[0, 1], with_first[1, 0], variance[0, 1]]])
    sd = np.sqrt(np.diag(V))
    np.testing.assert_allclose(np.cov(errors.T) / np.outer(sd, sd), V / np.outer(sd, sd), atol=0.06)


@pytest.mark.parametrize("n, f12, h1, h2", [(5, 0.3, 0.0, 0.0), (40, -0.7, 60.0, 0.0), (200, 0.9, 30.0, 400.0), (40, 0.5, 90.0, 90.0)])
def test_the_score_has_the_tails_of_a_sum_of_products(n, f12, h1, h2, monkeypatch):
    """Against draws, with the variances of the two traits known."""
    rng, f1, f2 = np.random.default_rng(14), 1.2, 1.0
    effects = np.zeros((2, 2))
    effects[0, 0], effects[1, 1] = np.sqrt([h1, h2])
    draws = np.concatenate([_sums(rng, n, np.array([[f1, f12], [f12, f2]]), effects, 20_000)[:, 0, 1] for _ in range(20)])
    monkeypatch.setattr(estimates, "unrelated", lambda n, f1, f2, f12, h1, h2, value: (h1, h2))
    levels = np.array([1e-3, 1e-2, 0.2, 0.45, 0.55, 0.8, 0.99, 0.999])
    x, ones = np.quantile(draws, 1 - levels), np.ones(levels.size)
    r = estimates.product_score(x, n, f1 * ones, f2 * ones, f12 * ones, h1 * ones, h2 * ones)
    found, true = np.minimum(stats.norm.sf(r), stats.norm.cdf(r)), np.minimum(levels, 1 - levels)
    assert (np.abs(found / true - 1.0) < 0.05 + 4 / np.sqrt(draws.size * true)).all()
    around = n * f12 + np.array([-1e-2, -1e-4, 0.0, 1e-4, 1e-2])
    assert np.ptp(estimates.product_score(around, n, *np.array([f1, f2, f12, h1, h2])[:, None] * np.ones(5))) < 0.02      # no jump at the mean
    assert np.isfinite(estimates.product_score(np.array([-1e6, 0.0, n * f12, 1e6]), n, *np.array([f1, f2, f12, h1, h2])[:, None] * np.ones(4))).all()


@pytest.mark.parametrize("shared", [0.0, 0.6, 0.95])
@pytest.mark.parametrize("effects", [np.zeros((1, 2)), np.array([[9.0, 0.0], [0.0, 6.0]]), CANCELLING])
def test_no_covariance_gives_uniform_p_values_on_both_sides(effects, shared):
    """Without heritability, with unrelated effects, and with shared effects that cancel. Shared noise must not make one side more frequent."""
    rng, n, F, scores = np.random.default_rng(15), 120, np.array([[1.0, shared], [shared, 1.0]]), []
    for _ in range(8):
        U = _sums(rng, n, F, effects, 10_000)
        one = np.ones(len(U))
        value = U - n * F
        scores.append(estimates.product_score(U[:, 0, 1], n, one, one, shared * one, value[:, 0, 0], value[:, 1, 1]))
    scores = np.concatenate(scores)
    for level in (0.025, 5e-4):
        for side in (stats.norm.sf(scores), stats.norm.cdf(scores)):
            assert (side < level).mean() < 1.15 * level + 3 * np.sqrt(level / scores.size)
    assert (2 * stats.norm.sf(np.abs(scores)) < 0.05).mean() > 0.035


def test_traits_with_the_same_noise_have_a_score():
    """One trait twice, or a noise covariance that was learned slightly above what the variances allow."""
    rng = np.random.default_rng(16)
    u = rng.standard_normal((100, 1)) @ np.ones((1, 2))
    for f12 in (1.0, 1.004, -1.0):
        _, _, score, *_ = estimates.unbiased(u.T @ u * np.array([[1, np.sign(f12)], [np.sign(f12), 1]]), 100, np.array([[1.0, f12], [f12, 1.0]]))
        assert np.isfinite(score).all() and abs(score[0, 1]) < 5


@pytest.mark.parametrize("correlation", [1.0, 0.95, 0.8, -0.95])
def test_a_noise_covariance_above_the_variances_moves_no_score(correlation):
    """The variances are taken to be 1 and are 1.1, and the covariance is learned: for two similar traits it is above 1."""
    rng, n = np.random.default_rng(19), 400
    F = 1.1 * np.array([[1.0, correlation], [correlation, 1.0]])
    U = _sums(rng, n, F + 1e-9 * np.eye(2), np.zeros((1, 2)), 10_000)
    one = np.ones(len(U))
    z = estimates.product_score(U[:, 0, 1], n, one, one, F[0, 1] * one, U[:, 0, 0] - n, U[:, 1, 1] - n)
    assert abs(z.mean()) < 0.12 and (2 * stats.norm.sf(np.abs(z)) < 0.05).mean() < 0.09


def test_the_error_of_the_ld_is_in_the_errors_of_the_sums():
    """LD of few other people: the sums of products of two traits with unrelated strong effects, over many draws of both samples."""
    rng, p, n, N, draws = np.random.default_rng(18), 12, 4000, 400, 1500
    R = 0.7 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    root, b = np.linalg.cholesky(R), np.zeros((p, 2))
    b[2, 0] = b[9, 1] = 25.0                         # times the square root of n: the sum of squares of each trait is 625
    b[:, 1] -= b[:, 0] * (b[:, 0] @ R @ b[:, 1]) / (b[:, 0] @ R @ b[:, 0])
    M = b.T @ R @ b
    error = np.full((2, 2), 1.0 / n + 1.0 / N)
    found = []
    for _ in range(draws):
        sample = lambda size: (lambda x: x.T @ x / size)(rng.standard_normal((size, p)) @ root.T)
        own, other = sample(n), sample(N)
        z = own @ b + np.linalg.cholesky(own) @ rng.standard_normal((p, 2))
        values, vectors = np.linalg.eigh(other)
        u = vectors.T @ z / np.sqrt(values)[:, None]
        found.append(u.T @ u)
    found = np.array(found)
    given, without = (estimates.unbiased(p * C + M, p, C)[1] for C in (np.eye(2) + error * M, np.eye(2)))
    for i, j in ((0, 0), (1, 1), (0, 1)):
        seen = found[:, i, j].var()
        assert 1.3 * without[i, j] < seen < 1.1 * given[i, j]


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
