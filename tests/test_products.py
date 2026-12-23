"""Exact genotype products (summit.core.products): against dense float64 arithmetic, and between implementations.

Set SUMMIT_TEST_DEVICE=cuda to run every test on a GPU as well and compare it with the CPU bit for bit.
"""
import os

import numpy as np
import pytest

from summit.core.products import FINE, STANDARD, ProductError, open_products, word_bits

DEVICES = ["cpu"] + [d for d in os.environ.get("SUMMIT_TEST_DEVICE", "").replace("+", ",").split(",") if d]
LUT = np.array([3, 2, 0, 1], np.uint8)      # column-5 allele count (3: missing) -> PLINK code


def plink_bytes(counts):
    """variants x people counts (3 = missing) -> PLINK 1 bytes."""
    m, n = counts.shape
    codes = np.zeros((m, (n + 3) // 4 * 4), np.uint8)
    codes[:, :n] = LUT[counts]
    return codes[:, 0::4] | codes[:, 1::4] << 2 | codes[:, 2::4] << 4 | codes[:, 3::4] << 6


def simulate(seed, n_total=403, m=37, missing=0.03, keep=None):
    rng = np.random.default_rng(seed)
    maf = np.concatenate([rng.uniform(0.002, 0.02, m // 3), rng.uniform(0.05, 0.5, m - m // 3)])[:, None]
    counts = ((rng.random((m, n_total)) < maf).astype(int) + (rng.random((m, n_total)) < maf)).astype(np.uint8)
    rate = np.zeros((m, 1)) if not missing else rng.choice([0.0, missing, 0.3], (m, 1))
    counts[rng.random((m, n_total)) < rate] = 3
    counts[1] = 1                                                          # no variation
    rows = None if keep is None else np.sort(rng.permutation(n_total)[:keep])
    x = counts if rows is None else counts[:, rows]
    g = np.zeros(x.shape)
    n = x.shape[1]
    for j, row in enumerate(x):
        seen = row < 3
        mean = row[seen].mean()
        squares = np.square(row[seen] - mean).sum()
        g[j, seen] = (row[seen] - mean) * (np.sqrt((n - 1) / squares) if squares > 0 else 1.0)
    return counts, rows, g.T, rng


CASES = [dict(), dict(missing=0.0), dict(keep=200), dict(n_total=1000, keep=997, missing=0.004), dict(n_total=64, m=9)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", CASES)
def test_products_match_dense_arithmetic(device, case):
    counts, rows, g, rng = simulate(5, **case)
    n = g.shape[0]
    p = open_products(device, counts.shape[1], rows, person_chunk=64)
    order = rng.permutation(counts.shape[0])
    for perm in (None, order):
        h = g if perm is None else g[:, perm]
        b = p.block(plink_bytes(counts), perm)
        right, left = rng.standard_normal((n, 7)) * 3, rng.standard_normal((n, 3))
        fine, coarse = p.columns(left, right), p.columns(left, right, digits=STANDARD)
        truth = np.einsum("ij,is,if->sfj", h, right, left)
        norm = np.sqrt((h ** 2).sum(0))
        size = np.abs(right[:, :, None] * left[:, None, :]).max(0)[:, :, None]
        out = [p.to_host(v) for v in p.transpose(b, (fine, 0, 7), (coarse, 2, 5), (fine, 6, 7))]
        assert np.all(np.abs(out[0] - truth) <= 1e-9 + size * norm * 2.0 ** -word_bits(FINE) * 3)
        assert np.all(np.abs(out[1] - truth[2:5]) <= 1e-9 + size[2:5] * norm * 2.0 ** -word_bits(STANDARD) * 3)
        assert np.array_equal(out[2], out[0][6:7])
        w = rng.standard_normal((4, h.shape[1]))
        w[2] = 0
        np.testing.assert_allclose(p.to_host(p.forward(b, w)), w @ h.T, atol=1e-8)
        np.testing.assert_allclose(p.to_host(p.forward(b, w[:, 3:8], np.arange(3, 8))), w[:, 3:8] @ h[:, 3:8].T, atol=1e-8)
        a = np.abs(w) * (rng.random(w.shape) < 0.5)
        np.testing.assert_allclose(p.to_host(p.squares(b, a)), a @ np.square(h).T, rtol=1e-11, atol=1e-11)
        columns = right[:, :, None] * left[:, None, :]
        np.testing.assert_allclose(p.to_host(p.transpose_squares(b, fine)),
                                   np.einsum("ij,isf->sfj", np.square(h), columns), rtol=0, atol=1e-7)
        called = (counts if rows is None else counts[:, rows]) < 3
        np.testing.assert_allclose(p.to_host(p.called_sums(b, fine)),
                                   np.einsum("ji,isf->sfj", called if perm is None else called[perm], columns), atol=1e-8)
        np.testing.assert_allclose(p.to_host(p.gram(b)), h.T @ h, atol=1e-8)
        np.testing.assert_allclose(p.to_host(p.gram(b, p.block(plink_bytes(counts)[4:20]))), h.T @ g[:, 4:20], atol=1e-8)


@pytest.mark.parametrize("digits", [STANDARD, FINE])
def test_products_do_not_depend_on_the_device_or_the_tiles(digits):
    counts, rows, g, rng = simulate(8, n_total=5000, m=60, keep=4700)
    right, left = rng.standard_normal((4700, 6)), rng.standard_normal((4700, 4))
    w = rng.standard_normal((5, 60))
    seen = None
    for device in DEVICES:
        for chunk in (65536, 1024, 16):
            p = open_products(device, 5000, rows, person_chunk=chunk)
            b, c = p.block(plink_bytes(counts)), p.columns(left, right, digits=digits)
            whole = p.to_host(next(p.transpose(b, (c, 0, 6))))
            parts = [p.to_host(v) for v in p.transpose(b, (c, 0, 2), (c, 2, 6))]
            assert np.array_equal(np.concatenate(parts), whole)
            now = (whole, *(p.to_host(v) for v in (p.forward(b, w), p.gram(b), p.transpose_squares(b, c),
                                                   p.called_sums(b, c))))
            seen = seen or now
            assert all(np.array_equal(x, y) for x, y in zip(seen, now)), (device, chunk)


def test_columns_refuse_values_the_word_cannot_hold():
    p = open_products("cpu", 40)
    with pytest.raises(ValueError, match="finite"):
        p.columns(np.full((40, 1), np.inf))
    with pytest.raises(ValueError, match="too small or too large"):
        p.columns(np.full((40, 1), 1e-37), digits=STANDARD)
    with pytest.raises(ValueError, match="one row per retained person"):
        p.columns(np.ones((39, 1)))


@pytest.mark.parametrize("device", [d for d in DEVICES if d != "cpu"])
@pytest.mark.parametrize("name", ["transpose", "forward", "gram"])
def test_a_wrong_product_is_computed_again_and_two_stop(device, name, monkeypatch):
    """One flipped bit in one entry of a matrix product, once or every time."""
    counts, rows, g, rng = simulate(9, n_total=3000, m=40)
    p = open_products(device, 3000, rows)
    b, c, w = p.block(plink_bytes(counts)), p.columns(rng.standard_normal((3000, 4))), rng.standard_normal((3, 40))
    call = {"transpose": lambda: next(p.transpose(b, c)), "forward": lambda: p.forward(b, w), "gram": lambda: p.gram(b)}[name]
    right, multiply, faults = p.to_host(call()), type(p)._multiply, [1]

    def faulty(self, x, y, out, **options):
        multiply(self, x, y, out, **options)
        if faults[0]:
            faults[0] -= 1
            out[out.shape[0] // 2, 2] ^= 1 << 9

    monkeypatch.setattr(type(p), "_multiply", faulty)
    np.testing.assert_array_equal(p.to_host(call()), right)
    assert p.checks["recomputed_products"] == 1
    faults[0] = 100
    with pytest.raises(ProductError, match="failed its integrity check twice"):
        call()
