"""Pairs of related people: reading them, the sums over them and the linear systems of their matrix."""
from types import SimpleNamespace

import numpy as np
import pytest

from summit.core.relatives import Combination, Relatives, read_relatives
from summit.core.tables import TableError


def _pairs(n=60, seed=1):
    rng = np.random.default_rng(seed)
    first, second, r = [], [], []
    for family in range(0, 40, 4):                                        # families of four, with one pair left unlisted
        for a, b, value in ((0, 1, 0.5), (0, 2, 0.5), (1, 2, 0.25), (2, 3, 0.125), (1, 3, 1.0 if family == 0 else 0.0625)):
            first.append(family + a); second.append(family + b); r.append(value)
    order = rng.permutation(len(r))
    return Relatives(n, np.array(first)[order], np.array(second)[order], np.array(r)[order])


def _dense(p):
    S = np.zeros((p.n, p.n))
    S[p.first, p.second] = S[p.second, p.first] = p.relatedness
    return S


def test_sums_over_pairs_are_those_of_the_matrix():
    p, rng = _pairs(), np.random.default_rng(2)
    S, a, b = _dense(p), rng.normal(size=(p.n, 3)), rng.normal(size=(p.n, 3))
    np.testing.assert_allclose(p.products(a, b), np.diag(a.T @ S @ b))
    np.testing.assert_allclose(p.cross(a), a.T @ S @ a)
    z = np.column_stack([np.ones(p.n), rng.normal(size=p.n)])
    inverse, P = np.linalg.inv(z.T @ z), np.eye(p.n) - z @ np.linalg.solve(z.T @ z, z.T)
    r = P @ a
    expected = np.einsum("ij,ij->j", r, (np.eye(p.n) + S) @ r) / np.einsum("ij,ij->j", r, r) * (p.n - 2) / np.trace(P @ (np.eye(p.n) + S))
    np.testing.assert_allclose(p.inflation(r, z, inverse), expected)


def test_among_keeps_the_pairs_inside():
    p = _pairs()
    rows = np.random.default_rng(3).permutation(p.n)[:35]
    np.testing.assert_allclose(_dense(p.among(rows)), _dense(p)[np.ix_(rows, rows)])


def test_the_degrees_add_up_and_small_ones_are_joined():
    p = _pairs()
    assert len(p.degrees) == 1                                            # 50 pairs in all
    big = Relatives(2000, np.arange(0, 1200, 2), np.arange(1, 1200, 2), np.tile([1.0, 0.5, 0.5, 0.25, 0.1, 0.12], 100))
    assert [m.nnz // 2 for m in big.degrees] == [100, 200, 100, 200]
    np.testing.assert_allclose(sum(big.degrees).toarray(), big.matrix.toarray())


def test_linear_systems():
    p, rng = _pairs(), np.random.default_rng(4)
    S, seen = _dense(p), rng.random((p.n, 4)) < 0.8
    right = rng.normal(size=(p.n, 4)) * seen
    system = Combination(p, seen)
    diagonal, c = np.array([1.0, 0.7, 2.0, 1.0]), np.array([[0.3, -0.2, 0.9, 0.0]])
    x, kept = system.solve(diagonal, c, right)
    assert (kept == 1).all()
    for t in range(4):
        s = np.flatnonzero(seen[:, t])
        A = diagonal[t] * np.eye(s.size) + c[0, t] * S[np.ix_(s, s)]
        np.testing.assert_allclose(x[s, t], np.linalg.solve(A, right[s, t]), rtol=1e-6)
        np.testing.assert_allclose(x[~seen[:, t], t], 0.0)
    np.testing.assert_allclose(system.quadratic(right, right)[0], np.einsum("ij,ij->j", right, S @ right))
    np.testing.assert_allclose(system.squares()[0], np.einsum("ij,ij->j", seen.astype(float), S ** 2 @ seen))


def test_a_matrix_that_is_not_positive_definite_is_shrunk():
    p = _pairs()
    seen = np.ones((p.n, 2), bool)
    right = np.random.default_rng(5).normal(size=(p.n, 2))
    x, kept = Combination(p, seen).solve(1.0, np.array([[3.0, 0.2]]), right)
    assert kept[1] == 1 and 0 < kept[0] < 1
    np.testing.assert_allclose((np.eye(p.n) + 3.0 * kept[0] * _dense(p)) @ x[:, 0], right[:, 0], rtol=1e-6, atol=1e-6)


def _table(tmp_path, text):
    path = tmp_path / "pairs.txt"
    path.write_text(text)
    return path


IID = np.array([f"i{k}" for k in range(6)], dtype=object)


@pytest.mark.parametrize("header, factor", [("#IID1 IID2 NSNP HETHET IBS0 KINSHIP", 2.0), ("ID1 ID2 N_SNP HetHet IBS0 Kinship", 2.0),
                                            ("IID1 IID2 a b c RELATEDNESS", 1.0), ("IID1 IID2 a b c PI_HAT", 1.0)])
def test_tables_of_other_tools(tmp_path, header, factor):
    rows = [("i1", "i0", 0.25), ("i0", "i1", 0.25), ("i2", "i5", 0.1), ("i3", "zz", 0.25), ("i3", "i4", 0.001), ("i4", "i4", 0.5)]
    p = read_relatives(_table(tmp_path, header + "\n" + "".join(f"{a} {b} 1 1 1 {k}\n" for a, b, k in rows)), IID, IID)
    assert p.first.tolist() == [0, 2] and p.second.tolist() == [1, 5]
    np.testing.assert_allclose(p.relatedness, [0.25 * factor, 0.1 * factor])


def test_families_are_needed_only_for_repeated_names(tmp_path):
    fid, iid = np.array(["a", "b", "c"], dtype=object), np.array(["1", "1", "2"], dtype=object)
    with pytest.raises(TableError, match="FID1 and FID2"):
        read_relatives(_table(tmp_path, "IID1 IID2 KINSHIP\n1 2 0.25\n"), fid, iid)
    p = read_relatives(_table(tmp_path, "FID1 IID1 FID2 IID2 KINSHIP\nb 1 c 2 0.25\n"), fid, iid)
    assert (p.first[0], p.second[0]) == (1, 2)


def test_pairs_without_a_number_are_told(tmp_path):
    said = {"info": [], "warn": []}
    log = SimpleNamespace(**{kind: lines.append for kind, lines in said.items()})
    p = read_relatives(_table(tmp_path, "IID1 IID2 KINSHIP\ni1 i2 0.25\ni1 i3 NA\ni2 i4 nan\ni2 i3 0.001\n"), IID, IID, log=log)
    assert p.pairs == 1 and "1 with a kinship below" in said["info"][0] and "2 pair(s) have no number" in said["warn"][0]


@pytest.mark.parametrize("text, message", [("", "is empty"), ("A B KINSHIP\n1 2 3\n", "IID1 and IID2"), ("IID1 IID2 X\ni1 i2 3\n", "KINSHIP"),
                                           ("IID1 IID2 KINSHIP\ni1 i2 2\n", "not kinship"), ("IID1 IID2 KINSHIP\ni1 zz 0.2\n", "none of the 1")])
def test_messages(tmp_path, text, message):
    with pytest.raises(TableError, match=message) as error:
        read_relatives(_table(tmp_path, text), IID, IID)
    said = str(error.value).replace(str(tmp_path), "")
    assert "i1" not in said and "zz" not in said                          # no person's name in a message
