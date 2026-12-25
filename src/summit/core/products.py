"""Exact products of standardized genotypes with real columns, on the CPU or on a GPU.

Every engine that touches genotypes needs two products of the standardized genotype matrix G (people x variants):

    transpose   G'b   one value per variant    (scores, LD scores, projections)
    forward     Gb    one value per person     (random sketches, polygenic scores)

and genotype counts X'X (LD matrices). This module computes them for one block of variants from PLINK two-bit bytes.
G is never formed. The genotype side stays the integer plane x (0, 1, 2 copies of the .bim column-5 allele, 0 at a
missing call), and the real side is rounded once per column to a fixed-point word:

    q = rint(b * 2**(W - e)),   max|b| < 2**e,   |q| <= 2**W,   W = 8 * digits - 2.

Sums of x * q are integers and are computed exactly. The rounding of b is the only approximation, so a result does not
depend on the processor, the number of threads or GPUs, or the way people and columns are tiled. STANDARD (3 digits,
W = 22, relative error about 1e-6) is meant for products with random vectors; FINE (5 digits, W = 38, about 1e-11)
for everything else. Three or five digits are the balanced base-256 digits that GPU matrix units multiply exactly.

The errors are relative to the largest entry of a column. Where one entry dwarfs the others (the fourth power of a
context with an outlier) and the result for a rare variant rests on the others, columns take two `parts`: a second word
holds what the rounding of the first left, W bits finer, and the two products are added.

With N_j observed calls, mean m_j and scale s_j = sqrt((n - ddof) / sum of squares), missing calls count as the mean:

    g_j'b = s_j * (x_j'q - m_j * (sum(q) - sum of q over the missing calls)) * 2**(e - W).

`Products` is the CPU implementation and the reference; `summit.core.products_cuda.CudaProducts` overrides its few
array primitives. Both run the code below, so a test on a machine without a GPU covers the arithmetic of both.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterator, Sequence

import numpy as np

from .design import inverse_factors

STANDARD, FINE = 3, 5
PERSON_CHUNK = 65536                    # people per matrix product (a multiple of 16)
RARE = 0.1                              # share of people below which a row of genotypes counts as rare
_ALLELE = np.array([2.0, 0.0, 1.0, 0.0])    # column-5 alleles of each two-bit code
_ABSENT = np.array([0.0, 1.0, 0.0, 0.0])    # whether it is a missing call


class ProductError(RuntimeError):
    """A product failed its integrity check, or a device cannot run it."""


def word_bits(digits: int) -> int:
    return 8 * digits - 2


def factor_type(digits: int):
    """Columns are formed in single precision when the word is shorter than its 24-bit significand."""
    return np.float32 if word_bits(digits) < 24 else np.float64


@dataclass
class Block:
    """One block of variants: the two-bit codes of the retained people and what standardizes them."""
    packed: object                      # variants x bytes (CPU) or x 32-bit words (GPU); padded with code 3
    observed: np.ndarray                # calls per variant
    mean: np.ndarray                    # mean count of the .bim column-5 allele
    inverse_sd: np.ndarray              # 1 for a variant without variation, whose standardized column is 0
    heterozygous: np.ndarray
    homozygous: np.ndarray              # people with two column-5 alleles
    extra: dict = field(default_factory=dict)

    @property
    def width(self) -> int:
        return int(self.observed.size)

    @property
    def varies(self) -> np.ndarray:
        """Whether the observed calls of each variant differ."""
        copies = self.heterozygous + 2 * self.homozygous
        return (self.heterozygous + 4 * self.homozygous) * self.observed != copies * copies


@dataclass
class Columns:
    """Person columns b[s, f] = left[:, f] * right[:, s], kept as their two factors with one binary scale per column.
    A plain matrix is `left` with one right-hand column of ones."""
    left: object                        # people x F
    right: object                       # people x S
    exponent: object                    # S x F, e of the word
    digits: int
    parts: int = 1                      # words per entry; each is W bits finer than the one before

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.right.shape[1]), int(self.left.shape[1])


def standardization(n: int, ddof: int, observed, heterozygous, homozygous) -> tuple[np.ndarray, np.ndarray]:
    """Mean and inverse standard deviation from genotype counts, with the operations of the native decoder (which
    counts the column-6 allele), so that both give the same bits. The scale 1 marks a variant without variation; one
    that varies takes the next number instead."""
    observed = np.asarray(observed, dtype=np.int64)
    total = np.asarray(heterozygous, dtype=np.int64) + 2 * np.asarray(homozygous, dtype=np.int64)
    other = (2 * observed - total).astype(np.float64)
    other_squares = (np.asarray(heterozygous) + 4 * (observed - heterozygous - homozygous)).astype(np.float64)
    calls = np.maximum(observed, 1).astype(np.float64)
    mean = np.where(observed > 0, total / calls, 0.0)
    squares = np.where(observed > 0, other_squares - other * other / calls, 0.0)
    varies = squares > 0.0
    inverse = np.where(varies, np.sqrt((n - ddof) / np.where(varies, squares, 1.0)), 1.0)
    return mean, np.where(varies & (inverse == 1.0), np.nextafter(1.0, 2.0), inverse)


def _positions(values, count: int, what: str) -> np.ndarray:
    """Positions from 0 to count - 1, checked here because a GPU reads whatever lies at a wrong one."""
    out = np.asarray(values).reshape(-1)
    if out.size and (out.dtype.kind not in "iu" or out.min() < 0 or out.max() >= count):
        raise ValueError(f"{what} must be positions from 0 to {count - 1}")
    return out.astype(np.int64)


class Products:
    """Products for one cohort: `n_total` people in the genotype file, of whom `rows` (file positions) are used. An
    object serves one thread at a time."""

    device = "cpu"
    xp = np

    def __init__(self, n_total: int, rows=None, *, ddof: int = 1, person_chunk: int = PERSON_CHUNK,
                 scratch_bytes: int = 1 << 30) -> None:
        """`scratch_bytes` bounds the memory a GPU uses at once for the digits of the columns."""
        self.n_total = int(n_total)
        rows = np.arange(self.n_total) if rows is None else _positions(rows, self.n_total, "rows (people of the file)")
        self.n = int(rows.size)
        self.whole = self.n == self.n_total and bool(np.array_equal(rows, np.arange(self.n)))
        self.rows = rows
        self.ddof = int(ddof)
        if self.n <= max(self.ddof, 0) or person_chunk < 16:
            raise ValueError("too few people")
        first = np.flatnonzero(np.r_[True, np.diff(rows) != 1])
        self._runs = np.stack([rows[first], np.diff(np.r_[first, self.n])], axis=1)           # neighbours in the file
        self.chunk = int(person_chunk) // 16 * 16
        self.scratch_bytes = int(scratch_bytes)
        self.checks = {"checked_products": 0, "recomputed_products": 0}
        self._setup()

    # -------------------------------------------------------------------------------------- blocks and columns
    def block(self, packed: np.ndarray, order=None) -> Block:
        """A block from its PLINK 1 bytes (variants x ceil(n_total / 4)); `order` picks variants and their order."""
        packed = np.asarray(packed)
        if packed.dtype != np.uint8 or packed.ndim != 2 or packed.shape[1] != (self.n_total + 3) // 4:
            raise ValueError("a block is variants x ceil(people / 4) PLINK bytes")
        order = np.arange(len(packed)) if order is None else _positions(order, len(packed), "order (variants of the block)")
        if not order.size:
            raise ValueError("a block needs at least one variant")
        codes, (missing, heterozygous, homozygous) = self._read(packed, order)
        observed = self.n - missing
        mean, inverse = standardization(self.n, self.ddof, observed, heterozygous, homozygous)
        return Block(codes, observed, mean, inverse, heterozygous, homozygous)

    def codes(self, packed: np.ndarray):
        """The codes of the retained people at every variant of `packed`, as Block.packed holds them."""
        return self._load(np.ascontiguousarray(packed), np.arange(len(packed)))

    def columns(self, left, right=None, *, digits: int = FINE, parts: int = 1) -> Columns:
        """Place person columns: `left` (people x F), or every column of `left` times every column of `right`
        (people x S). See the module for `digits` and `parts`."""
        kind = factor_type(digits)
        left = self._place(left, kind)
        right = self._place(np.ones((self.n, 1)) if right is None else right, kind)
        if right.shape[0] != self.n or left.shape[0] != self.n:
            raise ValueError("person columns need one row per retained person")
        xp = self.xp
        many, few = (left, right) if left.shape[1] >= right.shape[1] else (right, left)
        largest, nonzero = xp.zeros((few.shape[1], many.shape[1]), dtype=kind), xp.zeros(many.shape[1], dtype=bool)
        for lo in range(0, self.n, self.chunk):
            part = many[lo: lo + self.chunk]
            nonzero |= part.any(axis=0)
            for c in range(few.shape[1]):
                largest[c] = xp.maximum(largest[c], xp.abs(part * few[lo: lo + self.chunk, c: c + 1]).max(axis=0))
        if not bool(xp.isfinite(largest).all()):
            raise ValueError("person columns must be finite")
        exponent = xp.where(largest > 0, xp.frexp(largest)[1], word_bits(digits))
        limit = 100 if kind is np.float32 else 900
        vanished = np.argwhere(self.to_host((largest == 0) & few.any(axis=0)[:, None] & nonzero))
        if (bool((xp.abs(word_bits(digits) - exponent) > limit).any())
                or any(bool(((few[:, c] != 0) & (many[:, m] != 0)).any()) for c, m in vanished)):
            raise ValueError("a person column is too small or too large for the fixed-point word")
        exponent = exponent if many is left else exponent.T
        return Columns(left, right, xp.ascontiguousarray(exponent.astype(xp.int32)), int(digits), int(parts))

    # ------------------------------------------------------------------------------------------------ products
    def transpose(self, block: Block, *requests: Columns | tuple[Columns, int, int]) -> Iterator[object]:
        """G'b for columns, or for the range s0..s1-1 of their right-hand factor, given as (columns, s0, s1). Each
        request yields a float64 array (s1 - s0) x F x variants. The genotypes are decoded once for all requests."""
        self._own(block)
        requests = [self._request(request) for request in requests]
        values = self._transpose(block, [(columns, s0, s1, part) for columns, s0, s1 in requests
                                         if (s1 - s0) * columns.shape[1] for part in range(columns.parts)])
        for columns, s0, s1 in requests:
            shape = (s1 - s0, columns.shape[1], block.width)
            if not shape[0] * shape[1]:                                   # no product for a request without columns
                yield self.xp.empty(shape)
                continue
            value = next(values)
            for _ in range(1, columns.parts):
                value += next(values)
            yield value.reshape(shape)

    def missing_sums(self, block: Block, request: Columns | tuple[Columns, int, int]):
        """The sum of every column over the people without a call at each variant, in the shape `transpose` yields."""
        self._own(block)
        columns, s0, s1 = self._request(request)
        shape = (s1 - s0, columns.shape[1], block.width)
        if not shape[0] * shape[1] or not (block.observed < self.n).any():
            return self.xp.zeros(shape)
        return sum(self._missing(block, columns, s0, s1, part).astype(self.xp.float64)
                   * self._units(columns, s0, s1, part)[:, None] for part in range(columns.parts)).reshape(shape)

    def missing_people(self, block: Block, variants):
        """The people without a call at each of `variants` (positions), one variant after another, and where those of each
        begin (NumPy, one more entry than variants)."""
        self._own(block)
        variants = _positions(variants, block.width, "variants")
        xp, kind = self.xp, block.packed.dtype.type
        each, low = 4 * kind().nbytes, kind(np.iinfo(kind).max // 3)     # people per entry, the low bit of every code
        parts, step = [xp.empty(0, dtype=xp.int64)], max(1, (1 << 26) // (self.row_words * kind().nbytes))
        for a in range(0, variants.size, step):
            codes = block.packed[xp.asarray(variants[a: a + step])]
            codes = codes & ~(codes >> kind(1)) & low
            at = xp.flatnonzero(codes)
            inside = xp.flatnonzero(codes.reshape(-1)[at][:, None] >> xp.arange(0, 2 * each, 2, dtype=kind) & kind(1))
            parts.append(at[inside // each] % self.row_words * each + inside % each)
        people, offsets = xp.concatenate(parts), np.r_[0, np.cumsum(self.n - block.observed[variants])].astype(np.int64)
        if people.size != offsets[-1]:
            raise ProductError(f"{self.device}: the missing calls of a block are not as many as were counted")
        return people, offsets

    def missing_products(self, people, offsets, left, right, first, second=None, *, wide: bool = False):
        """For the lists of missing_people: the sums over the people of each variant of left[:, first[p]] times
        left[:, second[p]] (1 without `second`) times every column of `right`: variants x pairs x columns, float64.
        `left` and `right` are arrays of this device and of one type; `wide` forms float32 products in float64."""
        if left.dtype != right.dtype or left.shape[0] != self.n or right.shape[0] != self.n:
            raise ValueError("the two sides of the products need one row per person and one type")
        first = _positions(first, left.shape[1], "first (columns)")
        second = None if second is None else _positions(second, left.shape[1], "second (columns)")
        return self._missing_products(people, offsets, left, first, second, right, wide)

    def missing_grams(self, people, offsets, left):
        """For the lists of missing_people: the sums over the people of each variant of left' left, float64: variants x K x
        K. `left` is an array of this device with K columns."""
        if left.ndim != 2 or left.shape[0] != self.n:
            raise ValueError("the products need one row per person")
        return self._missing_grams(people, offsets, left)

    def marked_lists(self, people, offsets, start, marks, columns: int):
        """The lists of missing_people split by marks: for each list and each of `columns` marks, the people of the list who
        carry the mark, in the same form. Person i carries marks[start[i]: start[i + 1]] (arrays of this device)."""
        xp, lists = self.xp, offsets.size - 1
        carried = start[people + 1] - start[people]
        ends = xp.cumsum(carried)
        total = int(ends[-1]) if people.size else 0
        entry = xp.searchsorted(ends, xp.arange(total), side="right")
        mark = marks[start[people[entry]] + xp.arange(total) - (ends - carried)[entry]]
        key = xp.searchsorted(xp.asarray(offsets[1:]), entry, side="right") * columns + mark
        size = self.to_host(xp.bincount(key, minlength=lists * columns))
        return people[entry[xp.argsort(key)]], np.r_[0, np.cumsum(size)].astype(np.int64)

    def factor_solve(self, gram, sides, least):
        """L^-1 sides, with L the Cholesky factor of each of the symmetric matrices `gram` (m x K x K) and sides m x K x r,
        and how many columns of each were left out, with zeros in their rows: those whose pivot is not above `least`
        (d x K, for the matrices i with i mod d)."""
        m, size = gram.shape[:2]
        least = self.xp.asarray(least, dtype=self.xp.float64)
        if gram.shape != (m, size, size) or sides.shape[:2] != (m, size) or least.shape[1] != size or m % len(least):
            raise ValueError("factor_solve takes gram (m x K x K), sides (m x K x r) and least (d x K), m a multiple of d")
        return self._factor_solve(gram, sides, least)

    def forward(self, block: Block, weights, variants=None):
        """Gb over `variants` of the block (positions; default: all). `weights` is columns x variants (float64);
        returns columns x people. Uses the FINE word with one scale per column."""
        out = self.xp.empty((len(weights), self.n), dtype=self.xp.float64)
        for lo, hi, value in self.forward_runs(block, weights, variants):
            out[:, lo:hi] = value
        return out

    def forward_runs(self, block: Block, weights, variants=None):
        """As forward, one run of people at a time: (lo, hi, columns x (hi - lo)).

        With b_j = w_j s_j, sum_j w_j g_ij = sum_j x_ij b_j + sum_j missing_ij m_j b_j - sum_j m_j b_j. The words of
        b_j and of m_j b_j share one scale per column, so each person's value is one exact integer sum."""
        xp = self.xp
        self._own(block)
        variants = np.arange(block.width) if variants is None else _positions(variants, block.width, "variants")
        b = xp.asarray(weights, dtype=xp.float64)
        if b.ndim != 2 or b.shape[1] != variants.size:
            raise ValueError("forward weights must be columns x variants")
        # A column of G without variation is 0; its weight must not take up the word of the others.
        b = b * xp.asarray(np.where(block.varies, block.inverse_sd, 0.0)[variants])
        words, unit = self._fixed(xp.concatenate([b, b * xp.asarray(block.mean[variants])], axis=1))
        counted, shifted = words[:, : variants.size], words[:, variants.size:]
        base = shifted.sum(axis=1)
        gaps = np.flatnonzero(block.observed[variants] < self.n)
        words = xp.concatenate([counted, shifted[:, xp.asarray(gaps)]], axis=1) if gaps.size else counted
        yield from self._forward(block, variants, gaps, words, base, unit)

    def transpose_squares(self, block: Block, columns: Columns, linear=None):
        """sum_i b_i g_ij^2 for every column: S x F x variants. `linear` is transpose(block, columns), if at hand.

        x^2 = x + 2 [x = 2], so with S2 the sum of b over people with two alleles and C over people with a call it is
        s_j^2 (2 S2 + (m - m^2) C) + s_j (1 - 2m) g_j'b."""
        xp = self.xp
        mean, scale = block.mean, block.inverse_sd
        linear = next(self.transpose(block, columns)) if linear is None else linear
        twos = next(self.transpose(self.two_alleles(block, -0.5 * (mean - mean * mean)), columns))
        return twos * xp.asarray(2.0 * scale * scale) + linear * xp.asarray(scale * (1.0 - 2.0 * mean))

    def two_alleles(self, block: Block, mean: np.ndarray) -> Block:
        """The block that counts 1 for two alleles and 0 for the other people with a call, not rescaled and centred at
        `mean`. Its missing calls are those of the block."""
        kind = block.packed.dtype.type
        bit = kind(np.iinfo(kind).max // 3)                              # the low bit of every two-bit code
        packed = self.xp.empty_like(block.packed)
        for a in range(0, block.width, 256):
            low = block.packed[a: a + 256]
            high = low >> kind(1)
            packed[a: a + 256] = ((high | ~low) & bit) << kind(1) | ((low | high) & bit)
        return replace(block, packed=packed, mean=mean, inverse_sd=np.ones(block.width))

    def squares(self, block: Block, weights):
        """sum_j w_kj g_ij^2 for each person i and row k of `weights` (sets x variants): sets x people."""
        self._own(block)
        weights = np.asarray(weights, dtype=np.float64)
        if weights.ndim != 2 or weights.shape[1] != block.width or not np.isfinite(weights).all():
            raise ValueError("weights must be sets x variants, and finite")
        table = np.zeros((block.width, 4))
        for code, count in ((0, 2.0), (2, 1.0), (3, 0.0)):
            table[:, code] = np.square((count - block.mean) * block.inverse_sd)
        return self._square_sums(block, table, weights)

    def add_genotypes(self, block: Block, variants, values, out) -> None:
        """Add to row r of `out` (float64, rows x people) what the genotype of each person at `variants`[r] counts:
        `values`[r] for the two-bit codes 0 to 3, which are two column-5 alleles, a missing call, one allele and none."""
        self._own(block)
        variants, values = _positions(variants, block.width, "variants"), np.asarray(values, dtype=np.float64)
        if values.shape != (variants.size, 4) or out.shape != (variants.size, self.n) or out.dtype != np.float64:
            raise ValueError("values must be rows x 4 and out rows x people, one row per variant given")
        self._add_genotypes(block, variants, values, out)

    def gram(self, first: Block, second: Block | None = None):
        """g_j'g_k for every variant j of `first` and k of `second` (default: `first`), from exact integer counts.

        With x = 0 at a missing call and m its indicator, the sum over people called at both of (x_j - a_j)(x_k - b_k) is
        x_j'x_k - n a_j b_k + b_k x_j'm_k + a_j m_j'x_k + a_j b_k m_j'm_k."""
        xp = self.xp
        second = first if second is None else second
        self._own(first)
        self._own(second)
        gaps = [np.flatnonzero(block.observed < self.n) for block in (first, second)]
        counts = self._count_products(first, second, *gaps).astype(xp.float64)
        a, b = xp.asarray(first.mean), xp.asarray(second.mean)
        out = counts[: first.width, : second.width] - self.n * xp.outer(a, b)
        rows, cols = (xp.asarray(index) for index in gaps)
        if gaps[1].size:
            out[:, cols] += counts[: first.width, second.width:] * b[cols]
        if gaps[0].size:
            out[rows] += counts[first.width:, : second.width] * a[rows, None]
        if gaps[0].size and gaps[1].size:
            out[rows[:, None], cols] += counts[first.width:, second.width:] * xp.outer(a[rows], b[cols])
        return out * xp.asarray(first.inverse_sd)[:, None] * xp.asarray(second.inverse_sd)

    def _request(self, request: Columns | tuple[Columns, int, int]) -> tuple[Columns, int, int]:
        """Columns, or a range of their right-hand factor, checked: a GPU would read whatever lies beyond."""
        columns, s0, s1 = (request, 0, request.shape[0]) if isinstance(request, Columns) else request
        if columns.left.shape[0] != self.n or not 0 <= s0 <= s1 <= columns.shape[0]:
            raise ValueError(f"columns {s0} to {s1} of a right-hand factor of {columns.left.shape[0]} people x "
                             f"{columns.shape[0]} columns, for {self.n} people")
        return columns, s0, s1

    def _own(self, block: Block) -> None:
        if block.packed.shape[1] != self.row_words:
            raise ValueError("the block holds other people than these products")

    def _units(self, columns: Columns, s0: int, s1: int, part: int):
        """The value of one unit of the words `part` of columns (s, f), s0 <= s < s1."""
        xp = self.xp
        return xp.ldexp(xp.ones((s1 - s0, columns.shape[1])),
                        columns.exponent[s0:s1] - (1 + part) * word_bits(columns.digits)).reshape(-1)

    def _fixed(self, values):
        """Integer words and units (powers of two) of the rows of a float64 matrix (FINE)."""
        xp = self.xp
        bits = word_bits(FINE)
        largest = xp.abs(values).max(axis=1)
        if not bool(xp.isfinite(largest).all()):
            raise ValueError("product weights must be finite")
        exponent = xp.where(largest > 0, xp.frexp(largest)[1], bits)
        words = xp.rint(xp.ldexp(values, (bits - exponent)[:, None])).astype(xp.int64)
        return words, xp.ldexp(xp.ones_like(largest), exponent - bits)

    # ---------------------------------------------------------------------------------------- array primitives (CPU)
    def _setup(self) -> None:
        self.row_words = (self.n + 3) // 4                                # entries of Block.packed per variant
        self._memory: dict = {}

    def finish(self) -> None:
        """Wait for the work queued on the device."""

    def free_memory(self) -> int:
        """Bytes free on the device; 0 on the CPU, where blocks held for later only repeat what the caller has."""
        return 0

    def to_host(self, values, out: np.ndarray | None = None) -> np.ndarray:
        """`values` as a NumPy array, written into `out` when given."""
        if not isinstance(values, (np.ndarray, np.generic)):
            raise TypeError("to_host takes an array, as a GPU does")             # so that tests on a CPU find it
        if out is None:
            return np.asarray(values)
        out[...] = values
        return out

    def host_buffer(self, shape, kind) -> np.ndarray:
        """Host memory from and to which this device copies fastest."""
        return np.empty(shape, dtype=kind)

    def _place(self, values, kind):
        return np.array(np.reshape(values, (len(values), -1)), dtype=kind, order="C", copy=True)

    def _read(self, packed: np.ndarray, order: np.ndarray):
        """The codes of the retained people at the variants `order`, and their _count."""
        codes = self._load(packed, order)
        return codes, self._count(codes)

    def _load(self, packed: np.ndarray, order: np.ndarray):
        from .. import gwldcore
        out = np.empty((order.size, (self.n + 3) // 4), dtype=np.uint8)
        gwldcore.select_codes(np.ascontiguousarray(packed), order, self._runs, out)
        return out

    def _count(self, packed):
        """Missing, heterozygous and two-allele people of each variant."""
        from .. import gwldcore
        out = np.empty((len(packed), 3), np.int64)
        gwldcore.count_codes(np.ascontiguousarray(packed), out)
        return tuple(out.T)

    def _held(self, name: str, *shape: int) -> np.ndarray:
        """Float64 working memory that the next call with this name reuses (fresh pages cost more than the products)."""
        size = int(np.prod(shape))
        if name not in self._memory or self._memory[name].size < size:
            self._memory[name] = np.empty(size)
        return self._memory[name][:size].reshape(shape)

    def _decode(self, block: Block, variants, values, lo: int, hi: int) -> np.ndarray:
        """Rows `variants` (positions) for people lo..hi-1 (lo % 4 == 0), as float64: a person with two-bit code c
        counts `values`[c], or `values`[row, c]. Valid until the next call."""
        from .. import gwldcore
        out = self._held("genotypes", len(variants), hi - lo)
        gwldcore.decode_values(block.packed, np.asarray(variants, dtype=np.int64),
                               np.array(np.broadcast_to(values, (len(variants), 4)), dtype=np.float64), lo, out)
        return out

    def _transpose(self, block: Block, requests: Sequence[tuple[Columns, int, int, int]]) -> Iterator[object]:
        """g_j'b of each request (columns, s0, s1, part), columns (in the order s, f) x variants, from the exact integer
        sums."""
        from .. import gwldcore
        width = block.width
        gaps = bool((block.observed < self.n).any())
        edges = np.cumsum([0] + [(s1 - s0) * c.shape[1] for c, s0, s1, _ in requests])
        scales = [np.ldexp(1.0, word_bits(c.digits) - c.exponent[s0:s1]) for c, s0, s1, _ in requests]
        product, missing = np.zeros((2, width, edges[-1]), np.int64)
        total = np.zeros(edges[-1], np.int64)
        # One float64 product is exact while 2 * 2^W * people < 2^53; the longer word takes shorter runs of people.
        step = min([self.chunk] + [1 << (52 - word_bits(c.digits)) for c, *_ in requests])
        for lo in range(0, self.n, step):
            hi = min(self.n, lo + step)
            q = self._held("words", hi - lo, edges[-1])
            for (c, s0, _, part), scale, offset in zip(requests, scales, edges):
                gwldcore.fixed_words(c.left[lo:hi], c.right[lo:hi], s0, scale, q, int(offset),
                                     finer=2.0 ** word_bits(c.digits) if part else 0.0)
            sums = self._held("sums", width, edges[-1])
            whole = self._held("integers", width, edges[-1]).view(np.int64)
            np.matmul(self._decode(block, range(width), _ALLELE, lo, hi), q, out=sums)
            np.copyto(whole, sums, casting="unsafe")                      # int64 + float64 would add in float64
            product += whole
            total += q.sum(axis=0).astype(np.int64)
            if gaps:
                gwldcore.missing_sums(block.packed, lo, q, sums)
                np.copyto(whole, sums, casting="unsafe")
                missing += whole
        for (columns, s0, s1, part), a, b in zip(requests, edges, edges[1:]):
            value = (total[a:b, None] - missing[:, a:b].T).astype(np.float64) * block.mean
            value = (product[:, a:b].T.astype(np.float64) - value) * block.inverse_sd
            yield np.ascontiguousarray(value) * self._units(columns, s0, s1, part)[:, None]

    def _missing(self, block: Block, columns: Columns, s0: int, s1: int, part: int):
        """The integer sums of the words `part` over the missing calls: columns (in the order s, f) x variants."""
        from .. import gwldcore
        out = np.zeros((block.width, (s1 - s0) * columns.shape[1]), np.int64)
        scale = np.ldexp(1.0, word_bits(columns.digits) - columns.exponent[s0:s1])
        step = min(self.chunk, 1 << (52 - word_bits(columns.digits)))
        for lo in range(0, self.n, step):
            hi = min(self.n, lo + step)
            q, sums = self._held("words", hi - lo, out.shape[1]), self._held("sums", *out.shape)
            gwldcore.fixed_words(columns.left[lo:hi], columns.right[lo:hi], s0, scale, q, 0,
                                 finer=2.0 ** word_bits(columns.digits) if part else 0.0)
            gwldcore.missing_sums(block.packed, lo, q, sums)
            out += sums.astype(np.int64)
        return out.T

    def _missing_products(self, people, offsets, left, first, second, right, wide: bool):
        out = np.zeros((offsets.size - 1, first.size, right.shape[1]))
        for value, a, b in zip(out, offsets, offsets[1:]):
            rows = left[people[a:b]].astype(np.float64)
            value[:] = (rows[:, first] if second is None else rows[:, first] * rows[:, second]).T @ right[people[a:b]]
        return out

    def _missing_grams(self, people, offsets, left):
        rows = (left[people[a:b]].astype(np.float64) for a, b in zip(offsets, offsets[1:]))
        return np.stack([x.T @ x for x in rows])

    def _factor_solve(self, gram, sides, least):
        factors, _, lost = inverse_factors(np, gram, np.tile(least, (len(gram) // len(least), 1)))
        return factors @ sides, lost

    def _forward(self, block: Block, variants: np.ndarray, gaps: np.ndarray, words, base, unit) -> Iterator[tuple]:
        """(sum over `variants` of allele counts times `words`, plus the sum over variants[gaps] of missing calls times
        the words after them, minus `base`) * unit, as (lo, hi, columns x people lo..hi-1) for one run of people after
        the other."""
        step = 1 << (52 - word_bits(FINE))
        for lo in range(0, self.n, self.chunk):
            hi = min(self.n, lo + self.chunk)
            total = -np.repeat(base[:, None], hi - lo, axis=1)
            for listed, table, offset in ((variants, _ALLELE, 0), (variants[gaps], _ABSENT, variants.size)):
                for a in range(0, len(listed), step):
                    part = listed[a: a + step]
                    total += (words[:, offset + a: offset + a + len(part)].astype(np.float64)
                              @ self._decode(block, part, table, lo, hi)).astype(np.int64)
            yield lo, hi, total.astype(np.float64) * unit[:, None]

    def _square_sums(self, block: Block, table: np.ndarray, weights: np.ndarray):
        out = np.empty((weights.shape[0], self.n))
        used = np.flatnonzero(weights.any(axis=0))
        for lo in range(0, self.n, 16384):
            hi = min(self.n, lo + 16384)
            out[:, lo:hi] = weights[:, used] @ self._decode(block, used, table[used], lo, hi)
        return out

    def _add_genotypes(self, block: Block, variants: np.ndarray, values: np.ndarray, out) -> None:
        for lo in range(0, self.n, 16384):
            hi = min(self.n, lo + 16384)
            out[:, lo:hi] += self._decode(block, variants, values, lo, hi)

    def _count_products(self, first: Block, second: Block, gaps_first: np.ndarray, gaps_second: np.ndarray):
        """Integer products over people of the rows [allele counts; missing calls of the variants `gaps`] of each block.

        The kernel walks over the people who differ from a row's usual genotype, so of each pair the row that differs at
        fewer people should come first: rare rows against everything, then the rest."""
        from .. import gwldcore

        def rows(block, gaps):
            usual = np.maximum(self.n - block.heterozygous - block.homozygous, block.homozygous)
            differ = np.concatenate([self.n - usual, (self.n - block.observed)[gaps]])
            return np.concatenate([2 * np.arange(block.width), 2 * gaps + 1]).astype(np.int64), differ < RARE * self.n

        def multiply(a, rows_a, b, rows_b):
            part = np.empty((rows_a.size, rows_b.size), np.int32)
            gwldcore.carrier_products(a.packed, rows_a, b.packed, rows_b, part)
            return part

        rows_a, rare_a = rows(first, gaps_first)
        rows_b, rare_b = (rows_a, rare_a) if second is first else rows(second, gaps_second)
        out = np.empty((rows_a.size, rows_b.size), np.int32)
        out[rare_a] = multiply(first, rows_a[rare_a], second, rows_b)
        out[np.ix_(~rare_a, rare_b)] = (out[np.ix_(rare_a, ~rare_a)] if second is first
                                        else multiply(second, rows_b[rare_b], first, rows_a[~rare_a])).T
        out[np.ix_(~rare_a, ~rare_b)] = multiply(first, rows_a[~rare_a], second, rows_b[~rare_b])
        return out


def open_products(device: str, n_total: int, rows=None, *, ddof: int = 1, **options) -> Products:
    """Products on `device`: "cpu", "cuda" or "cuda:N"."""
    if device == "cpu":
        return Products(n_total, rows, ddof=ddof, **options)
    from .products_cuda import CudaProducts
    return CudaProducts(n_total, rows, ddof=ddof, device=device, **options)
