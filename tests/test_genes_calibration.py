"""P values of the tests of rare variants where a random draw of people is not enough: frequencies and variances of the trait that
differ between ancestries, and relatives. Simulated data only."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse, stats

from summit.core.relatives import Relatives
from summit.genes import variance


def _tests(y, Z, carriers, relatives=None):
    """Burden P values (sets x traits) for `carriers`, a matrix sets x people of minor alleles, one variant in each set."""
    n, H = len(y), np.linalg.inv(Z.T @ Z)
    residual = y - Z @ (H @ (Z.T @ y))
    setup = SimpleNamespace(P=y.shape[1], obs=np.ones(y.shape, bool), Y=y, Ytilde=residual, Z=Z,
                            Hinv=np.repeat(H[None], y.shape[1], 0), colmask=np.ones((y.shape[1], Z.shape[1]), np.uint8))
    designs = SimpleNamespace(residual=np.square(residual).sum(0) / (n - Z.shape[1]), observed=np.ones((n, 1), np.uint8),
                              inverse=H[None], design=np.zeros(y.shape[1], int))
    m = carriers.shape[0]
    held = SimpleNamespace(ptr=carriers.indptr.astype(np.int64), people=carriers.indices.astype(np.int32),
                           copies=carriers.data.astype(np.uint8), minor=np.asarray(carriers.sum(1)).ravel())

    class Sets:
        row_ptr = np.arange(m + 1)
        __len__ = lambda self: m
        variants = lambda self: np.arange(m, dtype=np.int32)

    return setup, variance.set_tests(setup, Sets(), held, designs, 2, relatives).burden


def test_ancestries_with_other_frequencies_and_prevalences():
    """Exact probabilities, no random numbers: given the carriers, the cases among them are binomial in each ancestry."""
    n, prevalence, rate = 20_000, (0.02, 0.10), (2.0, 10.0)               # five times the frequency where the trait is more common
    group = np.repeat([0, 1], n)
    y = np.concatenate([np.arange(n) < p * n for p in prevalence]).astype(float)
    rows, chance = [], []
    for a in range(12):
        for b in range(30):
            if a + b < 3:
                continue
            some = stats.poisson.pmf(a, rate[0]) * stats.poisson.pmf(b, rate[1])
            for i in range(min(a, 8) + 1):
                for j in range(min(b, 16) + 1):
                    p = some * stats.binom.pmf(i, a, prevalence[0]) * stats.binom.pmf(j, b, prevalence[1])
                    if p > 1e-13:
                        rows.append(np.r_[np.arange(i), n - 1 - np.arange(a - i), n + np.arange(j), 2 * n - 1 - np.arange(b - j)])
                        chance.append(p)
    ptr = np.r_[0, np.cumsum([len(r) for r in rows])]
    carriers = sparse.csr_matrix((np.ones(ptr[-1], int), np.concatenate(rows).astype(int), ptr), shape=(len(rows), 2 * n))
    carriers.sort_indices()
    chance = np.array(chance) / np.sum(chance)
    setup, p = _tests(y[:, None], np.column_stack([np.ones(2 * n), group]), carriers)
    label, first = variance.strata(setup)
    assert first.tolist() == [0, 2] and np.array_equal(label[:, 0], group)
    for level in (1e-2, 1e-3, 1e-4, 1e-5):
        assert 0.6 < chance[p[:, 0] < level].sum() / level < 1.4, level
    # the variance alone, for scores of any size: the sum over the carriers of the variance in their ancestry
    small = np.flatnonzero(p[:, 0] > 0.3)[:50]
    z = np.asarray(carriers[small] @ setup.Ytilde).ravel()
    count = np.column_stack([np.asarray(carriers[small][:, side].sum(1)).ravel() for side in (slice(None, n), slice(n, None))])
    spread = count @ [q * (1 - q) for q in prevalence]
    np.testing.assert_allclose(stats.norm.isf(p[small, 0] / 2), np.abs(z) / np.sqrt(spread), rtol=2e-3, atol=1e-9)


def test_one_stratum_where_the_variance_is_the_same():
    rng = np.random.default_rng(1)
    Z = np.column_stack([np.ones(30_000), rng.normal(size=(30_000, 5))])
    y = Z @ rng.normal(size=6) + rng.gamma(2.0, size=30_000)
    setup, _ = _tests(y[:, None], Z, sparse.csr_matrix(np.eye(3, 30_000, dtype=int)))
    assert variance.strata(setup)[1].tolist() == [0, 1]


@pytest.fixture(scope="module")
def sibships():
    rng = np.random.default_rng(3)
    families, size = 4000, 3
    n = families * size
    shared = np.repeat(rng.normal(size=families), size)
    y = np.column_stack([np.exp(0.8 * shared + 0.6 * rng.normal(size=n)), shared + 0.7 * rng.normal(size=n) > 1.9]).astype(float)
    pairs = np.concatenate([[(f * size + i, f * size + j) for i in range(size) for j in range(i)] for f in range(families)])
    # an allele of a parent goes to each child with probability a half
    variants, founders = 150_000, rng.integers(4, 9, 150_000)
    at, family = np.repeat(np.arange(variants), founders), rng.integers(0, families, founders.sum())
    got = rng.random((at.size, size)) < 0.5
    row, child = np.repeat(at, size)[got.ravel()], (family[:, None] * size + np.arange(size)).ravel()[got.ravel()]
    carriers = sparse.csr_matrix((np.ones(row.size, int), (row, child)), shape=(variants, n))
    carriers.sum_duplicates()
    return y, carriers[np.diff(carriers.indptr) > 2], Relatives(n, pairs.min(1), pairs.max(1), np.full(len(pairs), 0.5))


def test_relatives(sibships):
    y, carriers, relatives = sibships
    Z = np.ones((len(y), 1))
    (setup, p), (_, without) = (_tests(y, Z, carriers, r) for r in (relatives, None))
    assert variance.strata(setup)[1].tolist() == [0, 1, 2]
    for level, most in ((1e-2, 1.15), (1e-3, 1.35), (1e-4, 2.0)):
        for t in range(2):
            assert 0.6 < (p[:, t] < level).mean() / level < most, (level, t)
            assert (without[:, t] < level).mean() > 1.5 * level           # what the pairs correct
    # at the centre the correction is that of the other tests: the score divided by the root of r'(I + S) r / r'r
    factor = relatives.inflation(setup.Ytilde)
    middle = without[:, 0] > 0.3
    np.testing.assert_allclose(stats.norm.isf(p[middle, 0] / 2), stats.norm.isf(without[middle, 0] / 2) / np.sqrt(factor[0]), rtol=1e-5)


def test_cases_only_and_a_tail_out_of_reach():
    """0/1 trait, no covariates: the residuals have two values. Exact binomial probabilities, half of that of the count itself."""
    n, each = 20_000, 20
    y = (np.arange(n) < 0.1 * n).astype(float)
    cases = np.arange(4, each + 1, 2)
    rows = [np.r_[np.arange(k), n - 1 - np.arange(each - k)] for k in cases]
    carriers = sparse.csr_matrix((np.ones(each * len(rows), int), np.concatenate(rows), np.arange(0, each * len(rows) + 1, each)),
                                 shape=(len(rows), n))
    carriers.sort_indices()
    _, p = _tests(y[:, None], np.ones((n, 1)), carriers)
    exact = stats.binom.sf(cases, each, 0.1) + 0.5 * stats.binom.pmf(cases, each, 0.1)
    exact[0] += stats.binom.pmf(0, each, 0.1)                             # as far from the mean on the other side
    assert (np.diff(p[:, 0]) < 0).all()
    np.testing.assert_allclose(np.log(p[1:-1, 0]), np.log(exact[1:-1]), rtol=0.03, atol=0.1)
    assert p[-1, 0] == pytest.approx(0.1 ** each, rel=0.05)               # every carrier is a case


def test_relatives_with_opposite_extremes():
    """The table ends where the first order in the relatedness would make a mean of exponentials negative."""
    n = 4000
    y = np.random.default_rng(5).normal(size=n)
    y[0], y[1:9] = 60.0, -5.0
    relatives = Relatives(n, np.zeros(8, int), np.arange(1, 9), np.full(8, 0.5))
    residual = (y - y.mean())[:, None]
    scale, table, _ = variance.cumulants(residual, np.zeros((n, 1), np.uint8), np.array([0, 1], np.int32), relatives)
    assert np.isfinite(table).all() and (scale > 0).all()
