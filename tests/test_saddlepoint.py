"""The saddlepoint P values of many pairs at a time (summit.gwas.saddlepoint) against the native ones, and against the exact
distribution. Runs with NumPy here; set SUMMIT_TEST_DEVICE=cuda to run it on a GPU as well."""
import numpy as np
import pytest
from scipy import stats

from summit import gwascore
from summit.core.products import ProductError, open_products
from summit.gwas import saddlepoint

from test_products import DEVICES, plink_bytes


def _cohort(n=5000, m=24, seed=4):
    """Counts of a variant block with missing calls, three traits of 0.5% to 30% cases, one with people missing."""
    rng = np.random.default_rng(seed)
    counts = rng.binomial(2, np.geomspace(0.01, 0.5, m)[:, None], (m, n)).astype(np.uint8)
    counts[1::2][rng.random((m // 2, n)) < 0.03] = 3
    design = np.column_stack([np.ones(n), rng.normal(size=(n, 3)), rng.random(n) < 0.3]).astype(float)
    eta = np.log([0.005, 0.05, 0.3]) - np.log1p([-0.005, -0.05, -0.3]) + design[:, 1:4] * [0.8, 0.3, 0.5]
    observed = np.ones((n, 3), bool)
    observed[:, 1] = rng.random(n) < 0.8
    return counts, design, eta, observed, rng


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batch", [None, 7])
def test_against_the_native_ones(device, batch):
    """Scores from 2 to 40 standard deviations; more people than one part of the sums holds."""
    counts, design, eta, observed, rng = _cohort()
    m, n = counts.shape
    p = open_products(device, n)
    block = p.block(plink_bytes(counts))
    pairs = saddlepoint.Saddlepoint(p, eta, observed, p.xp.asarray(design))
    pairs.batch = batch or pairs.batch
    variants, traits = (v.ravel() for v in np.meshgrid(np.arange(m), np.arange(3), indexing="ij"))
    missing = counts == 3
    x = np.where(missing, block.mean[:, None], counts)
    mean = np.where(observed, 1.0 / (1.0 + np.exp(-eta)), 0.0)
    on_covariates, info = np.empty((variants.size, 5)), np.empty(variants.size)
    raw = np.empty_like(on_covariates)
    for q, (j, t) in enumerate(zip(variants, traits)):
        w = mean[:, t] * (1.0 - mean[:, t])
        gram = (design * w[:, None]).T @ design
        raw[q] = np.linalg.solve(gram, design.T @ (w * x[j]))
        on_covariates[q] = np.linalg.solve(gram, design.T @ (w * (x[j] - block.mean[j])))
        info[q] = w @ np.square(x[j] - design @ raw[q])
    score = np.geomspace(2.0, 40.0, variants.size)[rng.permutation(variants.size)] * np.sqrt(info) * rng.choice([-1, 1], variants.size)
    got = pairs.p_values(block, variants, traits, score, info, p.xp.asarray(on_covariates))

    dense = np.where(missing, 0, counts).astype(np.float32)
    ptr = np.r_[0, np.cumsum(missing.sum(axis=1))].astype(np.int64)
    none = np.zeros(m + 1, np.int64)
    native = np.empty(variants.size)
    gwascore.spa_batch(variants.astype(np.int32), traits.astype(np.int32), np.zeros(variants.size, np.uint8), dense,
                       np.arange(m, dtype=np.int32), none, np.empty(0, np.int32), np.empty(0, np.uint8), ptr,
                       np.nonzero(missing)[1].astype(np.int32), block.mean, design, np.ascontiguousarray(mean),
                       np.ascontiguousarray(eta), pairs.null, np.ascontiguousarray(raw), score, info, mean.T @ design, native, 1)
    assert np.array_equal(np.isnan(got), native < 0) and np.isfinite(got).mean() > 0.8
    ok = native > 0
    assert native[ok].min() < 1e-30 and native[ok].max() > 0.01
    np.testing.assert_allclose(got[ok], native[ok], rtol=2e-7)           # both stop within 1e-7 of the root


def test_tails_of_a_known_distribution():
    """The sum of 60 independent exponential variables, whose tails are those of a gamma distribution."""
    shape = 60.0
    at = shape + np.sqrt(shape) * np.array([-4.0, -1.0, 0.5, 2.0, 6.0, 12.0])

    def sums(which, t, value):                                           # K(t) = -60 log(1 - t); beyond its pole, no number
        with np.errstate(invalid="ignore"):
            return np.stack([-shape * np.log(1 - t), shape / (1 - t), shape / (1 - t) ** 2, 2 * shape / (1 - t) ** 3])
    ones = np.ones(at.size)
    got = saddlepoint.tail_areas(sums, at, shape * ones, shape * ones, 2 * shape * ones, at > shape)
    np.testing.assert_allclose(got, np.where(at > shape, stats.gamma.sf(at, shape), stats.gamma.cdf(at, shape)), rtol=2e-3)


def test_scores_out_of_reach_fail_alone():
    """A score beyond the largest that the cases can give has no saddlepoint; the other pairs of the batch are unaffected."""
    counts, design, eta, observed, _ = _cohort(n=400, m=4)
    p = open_products("cpu", 400)
    block = p.block(plink_bytes(counts))
    pairs = saddlepoint.Saddlepoint(p, eta, observed, design)
    mean = 1.0 / (1.0 + np.exp(-eta[:, 2]))
    x = np.where(counts[3] == 3, block.mean[3], counts[3]) - block.mean[3]
    w = mean * (1.0 - mean)
    coefficients = np.linalg.solve((design * w[:, None]).T @ design, design.T @ (w * x))[None].repeat(2, axis=0)
    info = np.repeat(w @ np.square(x - design @ coefficients[0]), 2)
    got = pairs.p_values(block, np.array([3, 3]), np.array([2, 2]), np.array([3.0, 1e5]) * np.sqrt(info), info, coefficients)
    assert 1e-3 < got[0] < 5e-3 and np.isnan(got[1])
    with pytest.raises(ProductError, match="disagree"):
        pairs.p_values(block, np.array([3]), np.array([2]), np.ones(1), 1.1 * info[:1], coefficients[:1])
