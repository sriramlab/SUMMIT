"""The compiled sums over pairs of carriers against sums over every pair of people (synthetic data only)."""
import numpy as np
import pytest

from summit import gwascore

N, M, T, K = 160, 60, 5, 4


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    X = rng.binomial(2, np.r_[np.full(40, 0.01), np.full(20, 0.06)], (N, M)).astype(np.uint8)
    X[:, 7] = X[:, 6]                                                # two variants on one haplotype
    obs = np.ones((N, 3), np.uint8)
    obs[rng.random(N) < 0.2, 1] = 0
    obs[rng.random(N) < 0.4, 2] = 0
    design = np.array([0, 0, 1, 2, 2])
    Z = np.column_stack([np.ones(N), rng.normal(size=(N, K - 1))])
    inverse = np.array([np.linalg.inv((Z * o[:, None]).T @ Z) for o in obs.T])
    R = rng.normal(size=(N, T)) * obs[:, design]
    genes = [np.arange(0, 25), np.arange(20, 45), np.array([50]), np.arange(45, 60)]      # one variant in two genes
    rows = [[np.arange(25), np.arange(5, 9)], [np.arange(0, 25, 2)], [], [np.arange(15), np.array([3]), np.arange(2, 11)]]
    return X, obs, Z, inverse, R, genes, rows


def _call(data, cross, threads=2):
    X, obs, Z, inverse, R, genes, rows = data
    who, var = np.nonzero(X.T)[::-1]
    ptr = np.r_[0, np.cumsum((X > 0).sum(0))].astype(np.int64)
    flat = [r for of in rows for r in of]
    pointers = lambda sizes: np.r_[0, np.cumsum(sizes)].astype(np.int64)
    D, W = obs.shape[1], T * (T + 1) // 2 if cross else T
    out = [np.empty((len(flat), w)) for w in (W, D, D, 1, D)]
    gwascore.gene_pairs(ptr, who.astype(np.int32), X.T[var, who], pointers([len(g) for g in genes]),
                        np.concatenate(genes).astype(np.int32), pointers([len(of) for of in rows]),
                        pointers([len(r) for r in flat]), np.concatenate(flat).astype(np.int32), R, obs, Z, inverse,
                        np.linalg.qr(Z)[0], *out, cross, threads)
    return out


@pytest.mark.parametrize("cross", [False, True])
def test_pairs_are_those_without_a_common_variant(data, cross):
    X, obs, Z, inverse, R, genes, rows = data
    products, coefficient, hat, shared, variation = _call(data, cross)
    Q = np.linalg.qr(Z)[0]
    at = 0
    for gene, of in zip(genes, rows):
        x = X[:, gene].astype(float)
        apart = (x @ x.T == 0).astype(float)                         # they have no variant of the gene in common
        for row in of:
            b = x[:, row].sum(1)
            f = b[:, None] * R
            full = f.T @ apart @ f
            assert np.allclose(products[at], full[np.triu_indices(T)] if cross else np.diag(full), atol=1e-9)
            for d in range(obs.shape[1]):
                o = obs[:, d].astype(float)
                P = np.diag(o) - (Z * o[:, None]) @ inverse[d] @ (Z * o[:, None]).T
                e = b * (P @ b)
                assert np.isclose(coefficient[at, d], e @ apart @ e) and np.isclose(variation[at, d], b @ P @ b)
                assert np.isclose(hat[at, d], (b * o) @ (b * o) - b @ P @ b)
            assert np.isclose(shared[at, 0], np.einsum("i,ij,j,ik,jk", b, 1 - apart, b, Q, Q))
            at += 1


def test_threads_do_not_change_the_sums(data):
    for a, b in zip(_call(data, True, 1), _call(data, True, 4)):
        assert np.array_equal(a, b)
