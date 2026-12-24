"""Carriers of rare variants, from either kind of file, against the genotypes (synthetic data only)."""
import numpy as np
import pytest

from summit.core import genotype
from summit.core.carriers import read_carriers

import gwas_helpers as H
from test_gwas_pgen import write_pgen

N = 700


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp, rng = tmp_path_factory.mktemp("carriers"), np.random.default_rng(3)
    p = np.r_[rng.uniform(0.0005, 0.02, 500), 1 - rng.uniform(0.0005, 0.02, 100), rng.uniform(0.05, 0.95, 60), np.zeros(5), np.ones(5)]
    X = rng.binomial(2, rng.permutation(p), (N, p.size)).astype(float)
    X[rng.random(X.shape) < 0.004] = np.nan
    write_pgen(tmp / "x", X, [f"p{i}" for i in range(N)])
    return tmp, X


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("limit", [0.01, 0.5])
def test_carriers_are_those_of_the_genotypes(data, threads, limit):
    tmp, X = data
    rng = np.random.default_rng(5)
    people = rng.permutation(N)[:613]                                # a subset, in the order of an analysis
    variants = np.sort(rng.choice(X.shape[1], 600, replace=False))
    reader = genotype.PgenFile(tmp / "x.pgen", N, X.shape[1])
    assert sum(reader.carriers(int(j)) is None for j in variants) < 100 < len(variants)
    x = X[np.ix_(people, variants)]
    called, a1 = np.isfinite(x).sum(0), np.nansum(x, axis=0)
    for source in (reader, _OnlyBytes(reader)):
        got = read_carriers(source, people, variants, limit, threads)
        assert np.array_equal(got.called, called) and np.array_equal(got.minor, np.minimum(a1, 2 * called - a1))
        assert (got.a2 == (a1 > called)).all()
        for j in range(len(variants)):
            minor = np.nan_to_num(2 - x[:, j] if got.a2[j] else x[:, j])
            who = np.flatnonzero(minor) if got.frequency[j] <= limit else []
            entries = slice(got.ptr[j], got.ptr[j + 1])
            assert np.array_equal(got.people[entries], who) and np.array_equal(got.copies[entries], minor[who])


class _OnlyBytes:
    """The same file without its lists of carriers, as a .bed is."""

    def __init__(self, reader):
        self.n_samples, self.bytes_per_variant, self.read_into = reader.n_samples, reader.bytes_per_variant, reader.read_into

    def carriers(self, variant, part=0):
        return None
