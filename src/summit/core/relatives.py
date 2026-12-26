"""Listed pairs of related people, and what follows from them for sums over people.

Take the allele counts x of a variant without any effect as random given the pedigree, and the trait as it is. Then
Cov(x) = s2 (I + S), where S holds the relatedness (twice the kinship) of the listed pairs and s2 the variance of x. For
residuals a of a trait after its covariates Z, from which x is independent,

    E[a'x] = 0,   Var(a'x) = s2 a'(I + S) a.

Nothing is assumed about the trait, so this holds whatever makes relatives alike: genes, a shared environment, or a 0/1 or skewed
trait. The least-squares statistic takes the variance to be s2 a'a and is therefore too large by one number per trait (`inflation`),
whose cost is one sum over the pairs. A linear map of a that weights relatives changes the power of the test and not its validity.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import hashlib
import os

import numpy as np
import pandas as pd
from scipy import sparse
import scipy.sparse.csgraph

from .tables import TableError

LEAST_KINSHIP = 2.0 ** -5.5             # between the fourth and the fifth degree: more distant pairs are not used
COLUMNS = {"kinship": 2.0, "kin": 2.0, "relatedness": 1.0, "pi_hat": 1.0}        # and how many times each is in the relatedness
DEGREES = 2.0 ** -0.5, 2.0 ** -1.5, 2.0 ** -2.5     # relatedness that separates twins, the first, the second and other degrees
FEWEST = 100                            # pairs of a degree that get a coefficient of their own
ROWS = 2_000_000                        # of a table of pairs read at a time


@dataclass(frozen=True)
class Relatives:
    """Pairs (first[k], second[k]) of related people among `n`, each pair once, and their relatedness."""
    n: int
    first: np.ndarray
    second: np.ndarray
    relatedness: np.ndarray

    @property
    def pairs(self) -> int:
        return int(self.first.size)

    def among(self, rows: np.ndarray) -> "Relatives":
        """The pairs with both people in `rows`, by position in it."""
        at = np.full(self.n, -1, np.int64)
        at[rows] = np.arange(len(rows))
        first, second = at[self.first], at[self.second]
        held = (first >= 0) & (second >= 0)
        return Relatives(len(rows), first[held], second[held], self.relatedness[held])

    @cached_property
    def people(self) -> np.ndarray:
        """Those with a listed relative, ascending."""
        return np.unique(np.r_[self.first, self.second])

    @cached_property
    def matrix(self) -> sparse.csr_matrix:
        """S on `people`, with zeros on the diagonal."""
        return self._matrix(np.ones(self.pairs, bool))

    def _matrix(self, chosen: np.ndarray) -> sparse.csr_matrix:
        a, b = (np.searchsorted(self.people, side[chosen]) for side in (self.first, self.second))
        r = self.relatedness[chosen]
        return sparse.csr_matrix((np.r_[r, r], (np.r_[a, b], np.r_[b, a])), shape=(self.people.size,) * 2)

    @cached_property
    def degrees(self) -> list[sparse.csr_matrix]:
        """S split by degree of relatedness, from twins on. A degree with few pairs goes with the next one."""
        degree = sum((self.relatedness < edge).astype(np.int64) for edge in DEGREES)
        for d in range(len(DEGREES)):
            if (degree == d).sum() < FEWEST:
                degree[degree == d] = d + 1
        kinds = np.unique(degree)
        if kinds.size > 1 and (degree == kinds[-1]).sum() < FEWEST:
            degree[degree == kinds[-1]] = kinds[-2]
        return [self._matrix(degree == d) for d in np.unique(degree)]

    @cached_property
    def families(self) -> np.ndarray:
        """The number of the family of each of `people`: those joined by a chain of relatives of the second degree or closer."""
        return sparse.csgraph.connected_components(self._matrix(self.relatedness >= DEGREES[-1]), directed=False)[1]

    @cached_property
    def sharing(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Of each of `people`, the relatives (ptr, and their positions in `people`), the chance that a relative has a given allele of
        the person, S_ij, and its side: 0 when that does not depend on the parent the allele came from, else 1 or 2 for that parent.
        The parents are two first-degree relatives who are not related to each other. A relative of one of them alone is on that side."""
        s = self.matrix.sorted_indices()
        side = np.zeros(s.nnz, np.uint8)
        near = s.data >= DEGREES[1]
        close = np.add.reduceat(np.r_[near, False].astype(np.int64), s.indptr[:-1]) if s.nnz else np.zeros(0, np.int64)
        related = lambda i: s.indices[s.indptr[i]: s.indptr[i + 1]]
        for i in np.flatnonzero(close >= 2):
            of = slice(s.indptr[i], s.indptr[i + 1])
            others, first = s.indices[of], s.indices[of][near[of]]
            parents = next(((j, k) for j in first for k in first if j < k and k not in related(j)), None)
            if parents is not None:
                one, two = (np.isin(others, np.r_[j, related(j)]) for j in parents)
                side[of] = np.where(one & ~two, 1, np.where(two & ~one, 2, 0))
        return s.indptr.astype(np.int64), s.indices.astype(np.int32), np.clip(s.data, 0.0, 1.0), side

    def products(self, a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
        """a'S b, column by column. Rows are people, with 0 for those who do not take part."""
        b = a if b is None else b
        i, j, r = self.first, self.second, self.relatedness
        return np.einsum("k,kt,kt->t", r, a[i], b[j]) + np.einsum("k,kt,kt->t", r, a[j], b[i])

    def cross(self, a: np.ndarray) -> np.ndarray:
        """a'S a, columns x columns."""
        held = a[self.people]
        return held.T @ (self.matrix @ held)

    def inflation(self, residuals: np.ndarray, design: np.ndarray | None = None, inverse: np.ndarray | None = None) -> np.ndarray:
        """What the squared statistic of each column of residuals has to be divided by: a'(I + S)a / a'a, times
        (n - k) / tr(P + P S) for the projection P off the k covariates `design` with (Z'Z)^-1 `inverse`."""
        square = np.einsum("ij,ij->j", residuals, residuals)
        ratio = 1.0 + self.products(residuals) / np.where(square > 0, square, 1.0)
        if design is not None:
            seen = np.any(design != 0, axis=1)
            free = seen.sum() - np.einsum("kl,lk->", inverse, design.T @ design)
            ratio *= free / (free - np.einsum("kl,lk->", inverse, self.cross(design)))
        return ratio


class Combination:
    """The matrices D + sum_d c_d S_d of several columns at once, D a multiple of the identity and S_d the relatedness of a degree
    (Relatives.degrees). `observed` (people x columns) says who takes part in each column."""

    def __init__(self, relatives: Relatives, observed: np.ndarray) -> None:
        self.relatives, self.people = relatives, relatives.people
        self.seen = observed[self.people].astype(np.float64)

    def squares(self) -> np.ndarray:
        """The sum of squares of each S_d among the people of each column, degrees x columns."""
        return np.array([np.einsum("ij,ij->j", self.seen, s.multiply(s) @ self.seen) for s in self.relatives.degrees])

    def quadratic(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """a'S_d b, degrees x columns, for people x columns that are 0 where a person does not take part."""
        a, b = a[self.people], b[self.people]
        return np.array([np.einsum("ij,ij->j", a, s @ b) for s in self.relatives.degrees])

    def add(self, coefficient: np.ndarray, x: np.ndarray, out: np.ndarray) -> None:
        """Add sum_d c_d S_d x to `out`, for everyone."""
        held = x[self.people]
        out[self.people] += sum((s @ held) * c for s, c in zip(self.relatives.degrees, coefficient))

    def solve(self, diagonal, coefficient: np.ndarray, right: np.ndarray, tolerance: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
        """x with diagonal x + sum_d c_d S_d x = right, column by column (conjugate gradients). `diagonal` has one value per column and
        `coefficient` is degrees x columns. The coefficients of a column whose matrix is not positive definite are halved until it
        is. Returns x and the share of its coefficients that each column kept."""
        diagonal = np.broadcast_to(np.asarray(diagonal, float), right.shape[1:])
        out, kept = right / diagonal, np.ones(right.shape[1])
        if self.people.size:
            out[self.people], kept = self.solve_related(diagonal, coefficient, right[self.people], tolerance)
        return out, kept

    def solve_related(self, diagonal: np.ndarray, coefficient: np.ndarray, right: np.ndarray,
                      tolerance: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
        """`solve` for the rows of `people` alone, on which those of others do not depend."""
        out, kept, todo = right / diagonal, np.ones(right.shape[1]), np.arange(right.shape[1])
        for _ in range(12):
            x, good = self._gradients(diagonal[todo], coefficient[:, todo] * kept[todo], right[:, todo], self.seen[:, todo], tolerance)
            out[:, todo[good]] = x[:, good]
            todo = todo[~good]
            if not todo.size:
                return out, kept
            kept[todo] *= 0.5
        kept[todo] = 0.0
        return out, kept

    def _gradients(self, diagonal, coefficient, right, seen, tolerance) -> tuple[np.ndarray, np.ndarray]:
        def times(v):
            return v * diagonal + seen * sum((s @ v) * c for s, c in zip(self.relatives.degrees, coefficient))

        right = right * seen
        x = right / diagonal
        r = right - times(x)
        p, rr = r.copy(), np.einsum("ij,ij->j", r, r)
        goal = tolerance ** 2 * np.einsum("ij,ij->j", right, right)
        good = np.ones(right.shape[1], bool)
        for _ in range(500):
            active = good & (rr > goal)
            if not active.any():
                return x, good
            q = times(p)
            curvature = np.einsum("ij,ij->j", p, q)
            good &= ~active | (curvature > 0)
            step = np.where(active & good, rr / np.where(curvature > 0, curvature, 1.0), 0.0)
            x += p * step
            r -= q * step
            after = np.einsum("ij,ij->j", r, r)
            p = r + p * np.where(active, after / np.where(rr > 0, rr, 1.0), 0.0)
            rr = np.where(active, after, rr)
        return x, good & (rr <= goal)


def read_relatives(path: str | os.PathLike, fid, iid, least: float = LEAST_KINSHIP, log=None) -> Relatives:
    """The pairs of a table with a header, such as those of KING and of plink2 --make-king-table: IID1 and IID2 (or ID1 and ID2),
    FID1 and FID2 where the genotype files repeat an IID, and a column of kinship (Kinship, KINSHIP or kin) or relatedness
    (RELATEDNESS or PI_HAT). `fid` and `iid` are the people of the genotype files. Pairs whose kinship is below `least` are left out.
    The messages never show an identifier."""
    source = f"--pairs {os.fspath(path)}"
    try:
        with pd.read_csv(path, sep=r"\s+", dtype=str, chunksize=ROWS, keep_default_na=False) as pieces:
            head = [str(c).lstrip("#").upper() for c in pieces.read(0).columns]
    except (pd.errors.EmptyDataError, StopIteration):
        raise TableError(f"{source} is empty") from None
    place = {name: k for k, name in reversed(list(enumerate(head)))}
    one, two = (next((place[c] for c in (f"IID{k}", f"ID{k}") if c in place), None) for k in (1, 2))
    if one is None or two is None:
        raise TableError(f"{source} needs a header with IID1 and IID2 (or ID1 and ID2)")
    column = next((c for c in COLUMNS if c.upper() in place), None)
    if column is None:
        raise TableError(f"{source} needs a column KINSHIP or RELATEDNESS (twice the kinship) with a value for each pair")
    iid = pd.Index(np.asarray(iid, dtype=object))
    families = iid.has_duplicates
    if families:
        if "FID1" not in place or "FID2" not in place:
            raise TableError(f"{source}: the genotype files repeat an IID; add the columns FID1 and FID2")
        people = pd.Index([f"{f} {i}" for f, i in zip(fid, iid)], dtype=object)
        if people.has_duplicates:
            raise TableError("the genotype files list a person twice (the same FID and IID)")
    else:
        people = iid
    listed = distant = unknown = absent = 0
    found = []
    for piece in pd.read_csv(path, sep=r"\s+", dtype=str, chunksize=ROWS, keep_default_na=False):
        value = pd.to_numeric(piece.iloc[:, place[column.upper()]], errors="coerce").to_numpy(float) * COLUMNS[column]
        listed += len(piece)
        close = value >= 2.0 * least
        distant += int((value < 2.0 * least).sum())
        unknown += int(np.isnan(value).sum())
        piece, value = piece[close], value[close]
        sides = []
        for k, at in ((1, one), (2, two)):
            name = piece.iloc[:, at]
            sides.append(people.get_indexer(piece.iloc[:, place[f"FID{k}"]] + " " + name if families else name))
        a, b = np.minimum(*sides), np.maximum(*sides)
        here = (a >= 0) & (a != b)
        absent += int((a < 0).sum())
        found.append(pd.DataFrame({"a": a[here], "b": b[here], "r": value[here]}))
    table = pd.concat(found).groupby(["a", "b"], as_index=False, sort=True).r.max() if found else pd.DataFrame(dict(a=[], b=[], r=[]))
    if table.r.max() > 1.5:
        raise TableError(f"{source}: column {column} has values above {1.5 / COLUMNS[column]:g}, which are not "
                         f"{'kinship' if COLUMNS[column] == 2.0 else 'relatedness'}")
    if log:
        log.info(f"{source}: {len(table)} pair(s) of related people in the genotype files ({listed} listed; {distant} with a kinship "
                 f"below {least:.4f} and {absent} with a person who is not in the files are left out)")
        if unknown:
            log.warn(f"{source}: {unknown} pair(s) have no number in the column {column} and count as unrelated")
    if not len(table):
        raise TableError(f"{source}: none of the {listed} pairs listed is a pair of related people in the genotype files")
    return Relatives(len(people), table.a.to_numpy(np.int64), table.b.to_numpy(np.int64), np.minimum(table.r.to_numpy(float), 1.0))


def digest(relatives: Relatives) -> str:
    """Identifies a set of pairs and their relatedness among the people analysed, without naming anyone."""
    value = hashlib.sha256()
    for part in (relatives.first.astype("<i8"), relatives.second.astype("<i8"), np.round(relatives.relatedness, 6).astype("<f8")):
        value.update(part.tobytes())
    return value.hexdigest()
