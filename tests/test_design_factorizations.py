"""Which covariates are kept, and residuals after them, against pivoted QR and least squares. Synthetic data only."""
from __future__ import annotations

import numpy as np
import pytest

from summit.core import design as D


def _covariates(rng, n=4000):
    batch = rng.integers(0, 12, n)
    return np.column_stack([np.ones(n), rng.normal(size=(n, 5)), batch[:, None] == np.arange(11)])


@pytest.mark.parametrize("extra", ["none", "all batches", "copy", "sum", "constant", "zero", "nearly a copy", "very nearly a copy"])
def test_the_cholesky_factor_keeps_what_the_pivoted_one_keeps(extra, monkeypatch):
    rng = np.random.default_rng(3)
    z = _covariates(rng)
    more = {"none": z[:, :0], "all batches": 1.0 - z[:, 6:].sum(axis=1), "copy": 3.0 * z[:, 2], "sum": z[:, 1] - z[:, 4],
            "constant": np.full(len(z), 2.0), "zero": np.zeros(len(z)), "nearly a copy": z[:, 2] + 1e-3 * rng.normal(size=len(z)),
            "very nearly a copy": z[:, 2] + 1e-7 * rng.normal(size=len(z))}[extra]
    z = np.column_stack([z, more])
    kept = D.independent_columns(z)
    monkeypatch.setattr(D, "separation", lambda gram: np.zeros(len(gram)))
    np.testing.assert_array_equal(kept.size, D.independent_columns(z).size)
    assert kept.size == z.shape[1] - (extra in ("all batches", "copy", "sum", "constant", "zero"))
    assert np.linalg.matrix_rank(z[:, kept]) == kept.size and kept[0] == 0


@pytest.mark.parametrize("scale", [1.0, 1e-3, 1.5e-4, 1e-6])
def test_residuals(scale):
    """The last covariate is another one but for noise of this size; below APART the factorization is a QR."""
    rng = np.random.default_rng(4)
    z = _covariates(rng)
    z = np.column_stack([z, z[:, 2] + scale * rng.normal(size=len(z))])
    y = z @ rng.normal(size=(z.shape[1], 3)) + rng.normal(size=(len(z), 3)) * [1.0, 1e-3, 1e4]
    got = D.residuals(z, y)
    assert (np.abs(z.T @ got) <= 1e-12 * np.linalg.norm(z, axis=0)[:, None] * np.linalg.norm(y, axis=0)).all()
    basis = np.linalg.qr(z)[0]
    np.testing.assert_allclose(got, y - basis @ (basis.T @ y), atol=1e-10 * np.abs(y).max())


def test_separation():
    rng = np.random.default_rng(5)
    z = _covariates(rng) * 10.0 ** np.arange(17)
    others = [np.delete(z / np.linalg.norm(z, axis=0), k, axis=1) for k in range(17)]
    want = [np.linalg.norm(c - o @ np.linalg.lstsq(o, c, rcond=None)[0]) for c, o in zip((z / np.linalg.norm(z, axis=0)).T, others)]
    np.testing.assert_allclose(D.separation(z.T @ z), want, rtol=1e-8)
    assert not D.separation(np.zeros((2, 2))).any() and D.separation(np.zeros((0, 0))).size == 0
