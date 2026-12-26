"""The distribution of the score of a rare variant (summit.gwas.draws) against exact enumeration. Synthetic data only."""
from __future__ import annotations

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import optimize, stats

from summit.core.relatives import Relatives
from summit.gwas import draws


def _families(kids, parents, count, alone):
    """`count` families of `kids` children, with their two parents if `parents`, and people without relatives after them."""
    size = kids + 2 * parents
    pairs = [(a * size + i, a * size + j) for a in range(count) for i in range(size) for j in range(i + 1, size) if j >= 2 * parents]
    first, second = np.array(pairs).T
    return Relatives(count * size + alone, first, second, np.full(len(pairs), 0.5)), size


def _exact(r, s, kids, parents, count, size):
    """K(s) of an allele: every founder allele goes to each child with probability 1/2 or not, and the clusters of its copies are those
    of n alleles in all. The parents of sibships without them are founders whose copies are not counted."""
    def sums(shift, tilt):
        y = np.exp(shift + tilt * r)
        families = y[: count * size].reshape(count, size)
        clusters = copies = y[count * size:].sum()
        for parent in range(2):
            own = families[:, parent] if parents else np.ones(count)
            for passed in product((0, 1), repeat=kids):
                carriers = sum(passed) + parents
                if carriers:
                    weight = 0.5 ** kids * own * np.prod(np.where(passed, families[:, size - kids:], 1.0), axis=1)
                    clusters, copies = clusters + weight.sum(), copies + carriers * weight.sum()
        return clusters, copies
    n = len(r)
    shift = optimize.brentq(lambda a: sums(a, s)[1] - n, -80, 30, xtol=1e-13)
    return (sums(shift, s)[0] - sums(0.0, 0.0)[0]) / n - shift


@pytest.mark.parametrize("kids, parents", [(2, 0), (5, 0), (2, 1), (4, 1)])
def test_copies_of_an_allele_in_families(kids, parents):
    rng, count, alone = np.random.default_rng(1), 60, 100
    relatives, size = _families(kids, parents, count, alone)
    r = (rng.random(relatives.n) < 0.05).astype(float) if kids == 5 else rng.normal(size=relatives.n)
    if kids < 5:
        r[: count * size] += np.repeat(rng.normal(0, 0.5, count), size)
    r -= r.mean()
    zero = np.zeros((relatives.n, 1), np.uint8)
    reach, (table,), _ = draws.cumulants(r[:, None], zero, np.array([0, 1], np.int32), relatives, 2)
    middle = draws.POINTS
    for side in (-1, 1):
        for i in (5, 40, 90, 140, 160):
            s = side * reach[0, int(side > 0)] * np.sinh(draws.BEND * i / draws.POINTS) / np.sinh(draws.BEND)
            exact = lambda x: _exact(r, x, kids, parents, count, size)
            value, slope, bend = table[middle + side * i]
            step = 1e-3 * abs(s)
            assert value == pytest.approx(exact(s), rel=1e-4, abs=1e-9)
            assert slope == pytest.approx((exact(s + step) - exact(s - step)) / (2 * step), rel=1e-4, abs=1e-7)
            assert bend == pytest.approx((exact(s + step) + exact(s - step) - 2 * exact(s)) / step ** 2, rel=0.02, abs=1e-4)
    seen = Relatives(relatives.n, *np.zeros((2, 0), np.int64), np.zeros(0))
    np.testing.assert_array_equal(draws.cumulants(r[:, None], zero, np.array([0, 1], np.int32), seen)[1],
                                  draws.cumulants(r[:, None], zero, np.array([0, 1], np.int32))[1])


def test_the_side_of_a_relative():
    """A child with both parents, a grandparent and a sib; and two sibs whose parents are not among the people."""
    pairs = {(0, 2): 0.5, (1, 2): 0.5, (0, 3): 0.5, (1, 3): 0.5, (2, 3): 0.5, (0, 4): 0.5, (2, 4): 0.25, (3, 4): 0.25, (5, 6): 0.5}
    first, second = np.array(list(pairs)).T
    order = np.lexsort((second, first))
    ptr, index, chance, side = Relatives(7, first[order], second[order], np.array(list(pairs.values()))[order]).sharing
    of = lambda i: dict(zip(index[ptr[i]: ptr[i + 1]].tolist(), side[ptr[i]: ptr[i + 1]].tolist()))
    for child in (2, 3):
        found = of(child)
        assert found[0] == found[4] != 0 and found[1] not in (0, found[0]) and found[5 - child] == 0
    assert set(of(5).values()) == set(of(6).values()) == {0}
    assert chance.max() == 0.5


def _groups(prevalence, sizes):
    """A 0/1 trait whose frequency differs between groups, as `strata` and `centred` take a setup."""
    group = np.repeat(np.arange(len(sizes)), sizes)
    y = np.concatenate([np.arange(n) < round(p * n) for p, n in zip(prevalence, sizes)]).astype(float)
    Z = np.column_stack([np.ones(y.size)] + [(group == g).astype(float) for g in range(1, len(sizes))])
    left = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return group, y, SimpleNamespace(P=1, obs=np.ones((y.size, 1), bool), Y=y[:, None], Ytilde=left[:, None], Z=Z)


def test_strata_part_people_whose_variance_differs_much():
    group, _, setup = _groups((0.0005, 0.005, 0.08, 0.4), (40000, 20000, 2000, 1000))
    label, first = draws.strata(setup)
    assert first.tolist() == [0, 4]
    assert all(np.unique(label[group == g]).size == 1 for g in range(4)) and np.unique(label).size == 4


def test_a_score_of_carriers_from_one_stratum():
    """Alleles found in one sex only, where the trait is common: the P value is that of a draw from that sex. The residuals of the two
    have different means, which the strata take out."""
    rng, n = np.random.default_rng(3), 4000
    sex = np.arange(n) % 2 == 0
    y = np.where(sex, rng.random(n) < 0.3, rng.random(n) < 0.01).astype(float)
    r = (y - y.mean())[:, None]                                           # no covariate has taken the means of the sexes out
    label, first = np.where(sex, 0, 1).astype(np.uint8)[:, None], np.array([0, 2], np.int32)
    left = draws.centred(r, label, first)[:, 0]
    assert abs(left[sex].mean()) < 1e-12 and abs(left[~sex].mean()) < 1e-12
    reach, table, _ = draws.cumulants(r, label, first)
    again = draws.cumulants(left[:, None], label, first)
    for ours, other in zip((reach, table), again):
        np.testing.assert_allclose(ours, other, rtol=1e-9, atol=1e-12)
    # K of an allele of the stratum: that of its residuals less their mean
    for i in (30, 100, 160):
        s = reach[0, 1] * np.sinh(draws.BEND * i / draws.POINTS) / np.sinh(draws.BEND)
        assert table[0, draws.POINTS + i, 0] == pytest.approx(np.log(np.mean(np.exp(s * left[sex]))), rel=1e-4)
    only = (left[sex][:, None], np.zeros((sex.sum(), 1), np.uint8), np.array([0, 1], np.int32))
    tables = draws.cumulants(*only)
    carriers, case = 60, int(y[sex].sum())
    for cases in (27, 32, 38):
        z = left[sex & (y == 1)][0] * cases + left[sex & (y == 0)][0] * (carriers - cases)
        z /= np.sqrt(carriers * tables[2][0])
        found = 2 * stats.norm.sf(draws.normal_scores(tables, np.zeros(1), np.array([z]), np.array([carriers]))[0])
        law = stats.binom(carriers, case / sex.sum())
        above = law.sf(cases) + 0.5 * law.pmf(cases)                      # half of the atom, as a continuous law has none
        assert found == pytest.approx(above + law.cdf(2 * law.mean() - cases), rel=0.3)
