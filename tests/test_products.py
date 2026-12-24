"""Exact genotype products (summit.core.products): against dense float64 arithmetic, and between implementations.

Set SUMMIT_TEST_DEVICE=cuda to run every test on a GPU as well and compare it with the CPU bit for bit.
"""
import os

import numpy as np
import pytest

from summit.context.masses import without_variation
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
        absent = (counts if rows is None else counts[:, rows]) == 3
        listed, table = rng.integers(0, h.shape[1], 5), rng.standard_normal((5, 4))
        seen = (counts if rows is None else counts[:, rows])[np.arange(h.shape[1]) if perm is None else perm][listed]
        filled = p.xp.asarray(np.ones((5, n)))
        p.add_genotypes(b, listed, table, filled)
        assert np.array_equal(p.to_host(filled), 1.0 + np.take_along_axis(table, LUT[seen].astype(int), axis=1))
        absent = np.einsum("ji,isf->sfj", absent if perm is None else absent[perm], columns)
        np.testing.assert_allclose(p.to_host(p.missing_sums(b, fine)), absent, atol=1e-8)
        np.testing.assert_allclose(p.to_host(p.missing_sums(b, (p.columns(left, right, parts=2), 2, 5))), absent[2:5], atol=1e-10)
        some = rng.permutation(b.width)[:6]
        here = (counts if rows is None else counts[:, rows])[np.arange(h.shape[1]) if perm is None else perm] == 3
        people, offsets = p.missing_people(b, some)
        np.testing.assert_array_equal(p.to_host(people), np.concatenate([np.flatnonzero(here[j]) for j in some]))
        np.testing.assert_array_equal(np.diff(offsets), here[some].sum(axis=1))
        first, second = np.tril_indices(right.shape[1])
        for kind, tolerance in ((np.float32, 1e-5), (np.float64, 1e-12)):
            x, y = right.astype(kind), left.astype(kind)
            pairs = np.einsum("ji,ip,ib->jpb", here[some], (x[:, first] * x[:, second]).astype(float), y)
            plain = np.einsum("ji,ip,ib->jpb", here[some], x[:, 1:4].astype(float), y)
            x, y = p.xp.asarray(x), p.xp.asarray(y)
            np.testing.assert_allclose(p.to_host(p.missing_products(people, offsets, x, y, first, second)), pairs, atol=tolerance * n)
            np.testing.assert_allclose(p.to_host(p.missing_products(people, offsets, x, y, np.arange(1, 4))), plain, atol=tolerance * n)
            whole = np.einsum("ji,ia,ib->jab", here[some], right.astype(kind).astype(float), right.astype(kind).astype(float))
            np.testing.assert_allclose(p.to_host(p.missing_grams(people, offsets, x)), whole, atol=1e-12 * n)
            np.testing.assert_allclose(p.to_host(p.missing_products(people, offsets, x, y, first, second, wide=True)), pairs,
                                       atol=1e-6 * n if kind is np.float32 else tolerance * n)
        marked = rng.random((n, 3)) < [0.1, 0.0, 0.7]
        lists, begins = p.marked_lists(people, offsets, p.xp.asarray(np.r_[0, np.cumsum(marked.sum(axis=1))]),
                                       p.xp.asarray(np.nonzero(marked)[1]), 3)
        lists = [np.sort(part) for part in np.split(p.to_host(lists), begins[1:-1])]
        assert begins[-1] == sum(map(len, lists)) and len(lists) == 18
        for k, part in enumerate(lists):
            np.testing.assert_array_equal(part, np.flatnonzero(here[some[k // 3]] & marked[:, k % 3]))
        np.testing.assert_allclose(p.to_host(p.gram(b)), h.T @ h, atol=1e-8)
        np.testing.assert_allclose(p.to_host(p.gram(b, p.block(plink_bytes(counts)[4:20]))), h.T @ g[:, 4:20], atol=1e-8)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("size, columns", [(1, 1), (17, 3), (140, 2)])
def test_factors_leave_out_columns_without_a_part_of_their_own(device, size, columns):
    rng = np.random.default_rng(size)
    p = open_products(device, 8)
    x = rng.standard_normal((6, 3 * size, size))
    lost = {0: [], 1: [size - 1], 2: [size // 2, size - 1], 3: [], 4: [0], 5: []}
    for i, left_out in lost.items():
        for k in left_out:                                                 # a sum of the columns before it, or nothing
            x[i, :, k] = x[i, :, :k].sum(axis=1)
    gram, sides = x.swapaxes(1, 2) @ x, rng.standard_normal((6, size, columns))
    least = 1e-9 * np.stack([np.ones(size), np.full(size, 2.0)])
    solved, count = (p.to_host(v) for v in p.factor_solve(p.xp.asarray(gram), p.xp.asarray(sides), least))
    for i, left_out in lost.items():
        left_out = sorted(set(left_out))
        kept = np.setdiff1d(np.arange(size), left_out)
        assert count[i] == len(left_out) and not solved[i, left_out].any()
        if kept.size:
            truth = np.linalg.solve(np.linalg.cholesky(gram[i][np.ix_(kept, kept)]), sides[i, kept])
            np.testing.assert_allclose(solved[i, kept], truth, atol=1e-9 * max(1.0, np.abs(truth).max()))
    with pytest.raises(ValueError, match="multiple of d"):
        p.factor_solve(p.xp.asarray(gram), p.xp.asarray(sides), np.ones((4, size)))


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
                                                   p.missing_sums(b, c))))
            seen = seen or now
            assert all(np.array_equal(x, y) for x, y in zip(seen, now)), (device, chunk)


@pytest.mark.parametrize("kept", ["all", "most", "few", "shuffled", "last"])
def test_the_codes_of_the_people_kept(kept):
    """Rows of a file are packed again for the people kept, whatever runs of neighbours they form."""
    rng = np.random.default_rng(3)
    for n_total in (5, 31, 32, 33, 64, 129, 1000, 4099):
        codes = rng.integers(0, 4, (7, (n_total + 3) // 4 * 4), dtype=np.uint8)
        packed = codes[:, 0::4] | codes[:, 1::4] << 2 | codes[:, 2::4] << 4 | codes[:, 3::4] << 6
        rows = {"all": np.arange(n_total), "most": np.flatnonzero(rng.random(n_total) < 0.97), "last": np.arange(2, n_total),
                "few": np.flatnonzero(rng.random(n_total) < 0.1), "shuffled": rng.permutation(n_total)}[kept]
        rows = rows if rows.size > 1 else np.array([1, 4])
        p, order = open_products("cpu", n_total, rows), rng.permutation(7)[:5]
        found = p.block(packed, order).packed
        unpacked = (found[:, :, None] >> np.array([0, 2, 4, 6], np.uint8) & 3).reshape(5, -1)
        np.testing.assert_array_equal(unpacked[:, : rows.size], codes[order][:, rows])
        assert (unpacked[:, rows.size:] == 3).all() and found.shape[1] == (rows.size + 3) // 4


def test_sums_are_exact_beyond_the_53_bits_of_a_double():
    rng = np.random.default_rng(6)
    n = 150_000
    counts = rng.binomial(2, [[0.45], [0.02], [0.9]], (3, n)).astype(np.uint8)
    counts[1][rng.random(n) < 0.01] = 3
    b = 1.0 + rng.random(n)                                                # its words are up to 2^38 and add up to 2^54
    p = open_products("cpu", n)
    block = p.block(plink_bytes(counts))
    words = [int(q) for q in np.rint(np.ldexp(b, word_bits(FINE) - 1))]
    for j, row in enumerate(counts.tolist()):
        product = sum(q * x for q, x in zip(words, row) if x < 3)
        called = sum(q for q, x in zip(words, row) if x < 3)
        assert product > 1 << 53 or j == 1
        expected = (float(product) - float(called) * block.mean[j]) * block.inverse_sd[j] * 2.0 ** (1 - word_bits(FINE))
        assert next(p.transpose(block, p.columns(b)))[0, 0, j] == expected


@pytest.mark.parametrize("device", DEVICES)
def test_an_outlier_does_not_take_the_word_of_the_others(device):
    """The fourth power of a context with one large value: what the other people add needs the second word."""
    counts, rows, g, rng = simulate(7, n_total=900, m=20, missing=0.01)
    context = rng.standard_normal(900)
    context[3] = 3000.0
    p = open_products(device, 900, person_chunk=64)
    block = p.block(plink_bytes(counts))
    ones, others = np.ones((900, 2)), context ** 4
    outlier, others[3] = others[3], 0.0
    expected = np.array([others @ g + outlier * g[3], others @ g ** 2 + outlier * g[3] ** 2])
    error = {}
    for parts in (1, 2):
        columns = p.columns((context ** 4)[:, None], ones, parts=parts)
        found = np.stack([p.to_host(next(p.transpose(block, columns)))[1, 0], p.to_host(p.transpose_squares(block, columns))[1, 0]])
        error[parts] = np.abs(found - expected)
    varies = block.varies
    assert (error[2] <= 5e-15 * outlier * np.array([block.inverse_sd, block.inverse_sd ** 2])).all()
    assert np.median(error[1][:, varies] / (others @ g[:, varies] ** 2)) > 0.1


@pytest.mark.parametrize("device", DEVICES)
def test_requests_without_columns(device):
    counts, rows, g, rng = simulate(4)
    p = open_products(device, counts.shape[1])
    b = p.block(plink_bytes(counts))
    none, two = p.columns(np.empty((403, 0)), rng.standard_normal((403, 3))), p.columns(rng.standard_normal((403, 2)))
    values = list(p.transpose(b, none, two, (two, 1, 1)))
    assert [value.shape for value in values] == [(3, 0, 37), (1, 2, 37), (0, 2, 37)]
    np.testing.assert_array_equal(p.to_host(values[1]), p.to_host(next(p.transpose(b, two))))


@pytest.mark.parametrize("device", DEVICES)
def test_positions_outside_the_data_are_refused(device):
    """A GPU would read whatever memory lies there."""
    rng = np.random.default_rng(3)
    p, other = (open_products(device, n) for n in (90, 60))
    raw = rng.integers(0, 256, (7, 23), dtype=np.uint8)
    block, columns = p.block(raw), p.columns(rng.normal(size=(90, 5)), rng.normal(size=(90, 3)))
    assert next(p.transpose(block, (columns, 1, 3))).shape == (2, 5, 7)
    for s0, s1 in ((0, 4), (-1, 2), (2, 1)):
        with pytest.raises(ValueError, match="right-hand factor"):
            next(p.transpose(block, (columns, s0, s1)))
    with pytest.raises(ValueError, match="right-hand factor"):
        next(p.transpose(block, other.columns(np.ones((60, 1)))))
    for call in (lambda: next(other.transpose(block, other.columns(np.ones((60, 1))))), lambda: other.gram(block),
                 lambda: other.squares(block, np.ones((1, 7))), lambda: other.forward(block, np.ones((1, 7)))):
        with pytest.raises(ValueError, match="other people"):
            call()
    for call in (lambda: p.forward(block, np.ones((1, 1)), [7]), lambda: p.forward(block, np.ones((1, 1)), [-1]),
                 lambda: p.block(raw, [0, 1, 2, 3, 4, 5, 7]), lambda: open_products(device, 90, [3, 90])):
        with pytest.raises(ValueError, match="positions from 0 to"):
            call()
    with pytest.raises(ValueError, match="sets x variants"):
        p.squares(block, np.ones((1, 8)))
    some = p.block(raw, [5, 1])                                                  # fewer variants, in another order
    np.testing.assert_array_equal(p.to_host(some.packed), p.to_host(block.packed)[[5, 1]])
    np.testing.assert_array_equal(some.mean, block.mean[[5, 1]])


def test_a_varying_variant_never_has_the_scale_of_one_without_variation():
    """Equally many of both homozygotes and one other person: mean 1 and, but for the rule, scale 1."""
    calls = np.array([[0, 0, 2, 2, 1], [0, 0, 2, 2, 3], [1] * 5, [0] * 5, [2] * 5], np.uint8)
    block = open_products("cpu", 5).block(plink_bytes(calls))
    assert (block.mean[:3] == 1.0).all() and list(block.varies) == [True, True, False, False, False]
    assert list(without_variation(block.mean, block.inverse_sd)) == [False, False, True, True, True]
    assert (np.abs(block.inverse_sd - 1.0) < 1e-15).all()


@pytest.mark.parametrize("device", DEVICES)
def test_unusable_weights_and_blocks_are_refused(device):
    counts, _, _, _ = simulate(3, n_total=64, m=9)
    p = open_products(device, 64)
    block = p.block(plink_bytes(counts))
    for value in (np.nan, np.inf):
        weights = np.ones((1, 9))
        weights[0, 2] = value
        with pytest.raises(ValueError, match="finite"):
            p.squares(block, weights)
        with pytest.raises(ValueError, match="finite"):
            p.forward(block, weights)
    with pytest.raises(ValueError, match="at least one variant"):
        p.block(plink_bytes(counts)[:0])


def test_columns_refuse_values_the_word_cannot_hold():
    p = open_products("cpu", 40)
    with pytest.raises(ValueError, match="finite"):
        p.columns(np.full((40, 1), np.inf))
    with pytest.raises(ValueError, match="too small or too large"):
        p.columns(np.full((40, 1), 1e-37), digits=STANDARD)
    with pytest.raises(ValueError, match="one row per retained person"):
        p.columns(np.ones((39, 1)))


@pytest.mark.parametrize("device", [d for d in DEVICES if d != "cpu"])
@pytest.mark.parametrize("name, fault", [(name, fault) for name in ("transpose", "forward", "gram", "cross")
                                         for fault in ("product", "genotypes")] + [("squares", "product")])
def test_a_wrong_product_is_computed_again_and_two_stop(device, name, fault, monkeypatch):
    """One flipped bit in one entry of a matrix product, or one wrong genotype in it, once or every time."""
    counts, rows, g, rng = simulate(9, n_total=3000, m=40)
    p = open_products(device, 3000, rows)
    b, c, w = p.block(plink_bytes(counts)), p.columns(rng.standard_normal((3000, 4))), rng.standard_normal((3, 40))
    other = p.block(plink_bytes(counts)[3:20])
    call = {"transpose": lambda: next(p.transpose(b, c)), "forward": lambda: p.forward(b, w), "gram": lambda: p.gram(b),
            "cross": lambda: p.gram(b, other), "squares": lambda: p.squares(b, np.abs(w))}[name]
    where = {"product": "_run" if name == "squares" else "_multiply", "genotypes": "_codes_as_bytes"}[fault]
    right, whole, faults = p.to_host(call()), getattr(type(p), where), [1]

    def faulty(self, *arguments, **options):
        whole(self, *arguments, **options)
        if where == "_run" and arguments[0] != "person_squares" or not faults[0]:
            return
        faults[0] -= 1
        if fault == "genotypes":
            arguments[-1][5, 7] ^= 1
        elif where == "_run":
            arguments[-1][11] ^= 1
        else:
            arguments[2][arguments[2].shape[0] // 2, 2] ^= 1 << 9

    monkeypatch.setattr(type(p), where, faulty)
    np.testing.assert_array_equal(p.to_host(call()), right)
    assert p.checks["recomputed_products"] == 1
    faults[0] = 100
    with pytest.raises(ProductError, match="failed its integrity check twice"):
        call()


@pytest.mark.parametrize("device", [d for d in DEVICES if d != "cpu"])
@pytest.mark.parametrize("step", ["_load", "_count"])
def test_genotypes_read_wrongly_are_read_again_and_twice_stops(device, step, monkeypatch):
    """A kernel that does nothing for a run of variants, once or every time."""
    counts, rows, _, _ = simulate(9, n_total=3000, m=300, keep=2500)
    p = open_products(device, 3000, rows)
    right, whole, faults = p.block(plink_bytes(counts)), getattr(type(p), step), [1]

    def faulty(self, *arguments):
        out = whole(self, *arguments)
        if faults[0]:
            faults[0] -= 1
            for part in out if step == "_count" else [out]:
                part[100:] = 0
        return out

    monkeypatch.setattr(type(p), step, faulty)
    found = p.block(plink_bytes(counts))
    np.testing.assert_array_equal(p.to_host(found.packed), p.to_host(right.packed))
    np.testing.assert_array_equal(found.mean, right.mean)
    assert p.checks["recomputed_products"] == 1
    faults[0] = 100
    with pytest.raises(ProductError, match="reading a block of genotypes failed its integrity check twice"):
        p.block(plink_bytes(counts))
