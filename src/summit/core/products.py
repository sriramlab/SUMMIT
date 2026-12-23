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

With N_j observed calls, mean m_j and scale s_j = sqrt((n - ddof) / sum of squares), missing calls count as the mean:

    g_j'b = s_j * (x_j'q - m_j * (sum(q) - sum of q over the missing calls)) * 2**(e - W).

`Products` is the CPU implementation and the reference; `summit.core.products_cuda.CudaProducts` overrides its few
array primitives. Both run the code below, so a test on a machine without a GPU covers the arithmetic of both.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Sequence

import numpy as np

STANDARD, FINE = 3, 5
PERSON_CHUNK = 65536                    # people per matrix product (a multiple of 16)
_LOW = 0x55                             # the low bit of each two-bit code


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

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.right.shape[1]), int(self.left.shape[1])


def standardization(n: int, ddof: int, observed, heterozygous, homozygous) -> tuple[np.ndarray, np.ndarray]:
    """Mean and inverse standard deviation from genotype counts, with the operations of the native decoder (which
    counts the column-6 allele), so that both give the same bits."""
    observed = np.asarray(observed, dtype=np.int64)
    total = np.asarray(heterozygous, dtype=np.int64) + 2 * np.asarray(homozygous, dtype=np.int64)
    other = (2 * observed - total).astype(np.float64)
    other_squares = (np.asarray(heterozygous) + 4 * (observed - heterozygous - homozygous)).astype(np.float64)
    calls = np.maximum(observed, 1).astype(np.float64)
    mean = np.where(observed > 0, total / calls, 0.0)
    squares = np.where(observed > 0, other_squares - other * other / calls, 0.0)
    varies = squares > 0.0
    inverse = np.where(varies, np.sqrt((n - ddof) / np.where(varies, squares, 1.0)), 1.0)
    return mean, inverse


class Products:
    """Products for one cohort: `n_total` people in the genotype file, of whom `rows` (file positions) are used."""

    device = "cpu"
    xp = np

    def __init__(self, n_total: int, rows=None, *, ddof: int = 1, person_chunk: int = PERSON_CHUNK,
                 scratch_bytes: int = 1 << 30) -> None:
        """`scratch_bytes` bounds the memory a GPU uses at once for the digits of the columns."""
        self.n_total = int(n_total)
        rows = np.arange(self.n_total) if rows is None else np.asarray(rows, dtype=np.int64).reshape(-1)
        if not rows.size or rows.min() < 0 or rows.max() >= self.n_total:
            raise ValueError("rows must be positions of people in the genotype file")
        self.n = int(rows.size)
        self.whole = self.n == self.n_total and bool(np.array_equal(rows, np.arange(self.n)))
        self.rows = rows
        self.ddof = int(ddof)
        if self.n <= self.ddof or person_chunk < 16:
            raise ValueError("too few people")
        self.chunk = int(person_chunk) // 16 * 16
        self.scratch_bytes = int(scratch_bytes)
        self.checks = {"checked_products": 0, "recomputed_products": 0}
        self._setup()

    # -------------------------------------------------------------------------------------- blocks and columns
    def block(self, packed: np.ndarray, order=None) -> Block:
        """A block from its PLINK 1 bytes (variants x ceil(n_total / 4)); `order` permutes the variants."""
        packed = np.asarray(packed)
        if packed.dtype != np.uint8 or packed.ndim != 2 or packed.shape[1] != (self.n_total + 3) // 4:
            raise ValueError("a block is variants x ceil(people / 4) PLINK bytes")
        codes = self._load(packed, None if order is None else np.asarray(order, dtype=np.int64))
        missing, heterozygous, homozygous = self._count(codes)
        observed = self.n - missing
        mean, inverse = standardization(self.n, self.ddof, observed, heterozygous, homozygous)
        return Block(codes, observed, mean, inverse, heterozygous, homozygous)

    def columns(self, left, right=None, *, digits: int = FINE) -> Columns:
        """Place person columns: `left` (people x F), or every column of `left` times every column of `right`
        (people x S)."""
        kind = factor_type(digits)
        left = self._place(left, kind)
        right = self._place(np.ones((self.n, 1)) if right is None else right, kind)
        if right.shape[0] != self.n or left.shape[0] != self.n:
            raise ValueError("person columns need one row per retained person")
        xp = self.xp
        many, few = (left, right) if left.shape[1] >= right.shape[1] else (right, left)
        largest = xp.zeros((few.shape[1], many.shape[1]), dtype=kind)
        for lo in range(0, self.n, self.chunk):
            part = many[lo: lo + self.chunk]
            for c in range(few.shape[1]):
                largest[c] = xp.maximum(largest[c], xp.abs(part * few[lo: lo + self.chunk, c: c + 1]).max(axis=0))
        largest = largest if many is left else largest.T
        if not bool(xp.isfinite(largest).all()):
            raise ValueError("person columns must be finite")
        exponent = xp.where(largest > 0, xp.frexp(largest)[1], word_bits(digits))
        limit = 100 if kind is np.float32 else 900
        if bool((xp.abs(word_bits(digits) - exponent) > limit).any()):
            raise ValueError("a person column is too small or too large for the fixed-point word")
        return Columns(left, right, xp.ascontiguousarray(exponent.astype(xp.int32)), int(digits))

    # ------------------------------------------------------------------------------------------------ products
    def transpose(self, block: Block, *requests: Columns | tuple[Columns, int, int]) -> Iterator[object]:
        """G'b for columns, or for the range s0..s1-1 of their right-hand factor, given as (columns, s0, s1). Each
        request yields a float64 array (s1 - s0) x F x variants. The genotypes are decoded once for all requests."""
        requests = [(c, 0, c.shape[0]) if isinstance(c, Columns) else c for c in requests]
        if not requests:
            return
        for (columns, s0, s1), value in zip(requests, self._transpose(block, requests)):
            yield value.reshape(s1 - s0, columns.shape[1], block.width)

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
        variants = np.arange(block.width) if variants is None else np.asarray(variants, dtype=np.int64)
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
        for lo in range(0, self.n, self.chunk):
            hi = min(self.n, lo + self.chunk)
            yield lo, hi, self._forward(block, variants, variants[gaps], lo, hi, words, base, unit)

    def squares(self, block: Block, weights):
        """sum_j w_kj g_ij^2 for each person i and row k of `weights` (sets x variants): sets x people."""
        table = np.zeros((block.width, 4))
        for code, count in ((0, 2.0), (2, 1.0), (3, 0.0)):
            table[:, code] = np.square((count - block.mean) * block.inverse_sd)
        return self._square_sums(block, table, np.asarray(weights, dtype=np.float64))

    def gram(self, first: Block, second: Block | None = None):
        """g_j'g_k for every variant j of `first` and k of `second` (default: `first`), from exact integer counts."""
        xp = self.xp
        second = first if second is None else second
        a, b = xp.asarray(first.mean), xp.asarray(second.mean)
        both = self._count_products(first, second, False, False).astype(xp.float64)
        # Observed-call sums, written with the missing-call planes, which are empty for most variants.
        alleles_a, alleles_b = a * xp.asarray(first.observed), b * xp.asarray(second.observed)
        out = both - self.n * xp.outer(a, b)
        gap_a = bool((first.observed < self.n).any())
        gap_b = bool((second.observed < self.n).any())
        if gap_a or gap_b:
            lost_a = xp.asarray(self.n - first.observed, dtype=xp.float64)
            lost_b = xp.asarray(self.n - second.observed, dtype=xp.float64)
            x_missing = (self._count_products(first, second, False, True).astype(xp.float64) if gap_b
                         else xp.zeros_like(out))
            missing_x = (self._count_products(first, second, True, False).astype(xp.float64) if gap_a
                         else xp.zeros_like(out))
            joint = (self._count_products(first, second, True, True).astype(xp.float64) if gap_a and gap_b
                     else xp.zeros_like(out))
            # sum over people observed at both of (x_j - a_j)(x_k - b_k); x is 0 at a missing call
            out = (both - (alleles_a[:, None] - x_missing) * b[None, :] - a[:, None] * (alleles_b[None, :] - missing_x)
                   + xp.outer(a, b) * (self.n - lost_a[:, None] - lost_b[None, :] + joint))
        return out * xp.asarray(first.inverse_sd)[:, None] * xp.asarray(second.inverse_sd)[None, :]

    # -------------------------------------------------------------------------------- the word, for both devices
    def _units(self, columns: Columns, s0: int, s1: int):
        """The value of one unit of the words of columns (s, f), s0 <= s < s1."""
        xp = self.xp
        return xp.ldexp(xp.ones((s1 - s0, columns.shape[1])),
                        columns.exponent[s0:s1] - word_bits(columns.digits)).reshape(-1)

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
        code = np.arange(256)[:, None] >> np.array([0, 2, 4, 6]) & 3
        self._allele = np.array([2, 0, 1, 0], np.uint8)[code]            # byte -> column-5 allele counts of 4 people
        self._absent = (code == 1).astype(np.uint8)

    def finish(self) -> None:
        """Wait for the work queued on the device."""

    def to_host(self, values, out: np.ndarray | None = None) -> np.ndarray:
        """`values` as a NumPy array, written into `out` when given."""
        if out is None:
            return np.asarray(values)
        out[...] = values
        return out

    def host_buffer(self, shape, kind) -> np.ndarray:
        """Host memory from and to which this device copies fastest."""
        return np.empty(shape, dtype=kind)

    def _place(self, values, kind):
        return np.array(values, dtype=kind, order="C", ndmin=2, copy=True)

    def _load(self, packed: np.ndarray, order):
        packed = packed if order is None else packed[order]
        if not self.whole:
            shift = (2 * (self.rows & 3)).astype(np.uint8)
            codes = np.full((packed.shape[0], (self.n + 3) // 4 * 4), 3, dtype=np.uint8)
            codes[:, : self.n] = packed[:, self.rows >> 2] >> shift & 3
            return codes[:, 0::4] | codes[:, 1::4] << 2 | codes[:, 2::4] << 4 | codes[:, 3::4] << 6
        packed = np.array(packed, dtype=np.uint8, order="C", copy=True)
        if self.n % 4:                                                    # unused codes of the last byte
            packed[:, -1] |= np.uint8(0xFF << 2 * (self.n % 4) & 0xFF)
        return packed

    def _count(self, packed):
        low, high = packed & _LOW, packed >> 1 & _LOW
        count = lambda bits: np.bitwise_count(bits).sum(axis=1, dtype=np.int64) if hasattr(np, "bitwise_count") \
            else np.unpackbits(bits, axis=1).sum(axis=1, dtype=np.int64)
        return count(low & ~high), count(high & ~low), count(~(low | high) & _LOW)

    def _plane(self, block: Block, start: int, stop: int, lo: int, hi: int, missing: bool, kind):
        """Allele counts, or missing calls as 0/1, of variants start..stop-1 and people lo..hi-1 (lo % 4 == 0)."""
        table = self._absent if missing else self._allele
        return table[block.packed[start:stop, lo // 4: (hi + 3) // 4]].reshape(stop - start, -1)[:, : hi - lo].astype(kind)

    def _words(self, columns: Columns, s0: int, s1: int, lo: int, hi: int):
        """The integers q of people lo..hi-1, columns in the order (s, f), as float64."""
        left, right = columns.left[lo:hi], columns.right[lo:hi, s0:s1]
        scale = np.ldexp(np.ones((), right.dtype), word_bits(columns.digits) - columns.exponent[s0:s1]).astype(right.dtype)
        out = np.empty((s1 - s0, columns.shape[1], hi - lo))
        for f in range(columns.shape[1]):
            out[:, f] = np.rint(left[:, f: f + 1] * right * scale[None, :, f]).T
        return out.reshape(-1, hi - lo)

    def _transpose(self, block: Block, requests: Sequence[tuple[Columns, int, int]]) -> Iterator[object]:
        """g_j'b of each request, columns (in the order s, f) x variants, from the exact integer sums."""
        width = block.width
        gaps = bool((block.observed < self.n).any())
        sums = [(np.zeros(((s1 - s0) * c.shape[1], width), np.int64), np.zeros((s1 - s0) * c.shape[1], np.int64),
                 np.zeros(((s1 - s0) * c.shape[1], width), np.int64)) for c, s0, s1 in requests]
        # One float64 product is exact while 2 * 2^W * people < 2^53; the longer word takes shorter runs of people.
        step = min([self.chunk] + [1 << (52 - word_bits(c.digits)) for c, _, _ in requests])
        for lo in range(0, self.n, step):
            hi = min(self.n, lo + step)
            x = self._plane(block, 0, width, lo, hi, False, np.float64)
            m = self._plane(block, 0, width, lo, hi, True, np.float64) if gaps else None
            for (c, s0, s1), (product, column_sum, missing_sum) in zip(requests, sums):
                q = self._words(c, s0, s1, lo, hi)
                product += (q @ x.T).astype(np.int64)
                column_sum += q.sum(axis=1).astype(np.int64)
                if gaps:
                    missing_sum += (q @ m.T).astype(np.int64)
        for (columns, s0, s1), (product, column_sum, missing_sum) in zip(requests, sums):
            value = (column_sum[:, None] - missing_sum).astype(np.float64) * block.mean
            value = (product.astype(np.float64) - value) * block.inverse_sd
            yield value * self._units(columns, s0, s1)[:, None]

    def _forward(self, block: Block, variants: np.ndarray, gaps: np.ndarray, lo: int, hi: int, words, base, unit):
        """(sum over `variants` of allele counts times `words`, plus the sum over the variants `gaps` of missing calls
        times the words after them, minus `base`) * unit, for people lo..hi-1: columns x people."""
        total = -np.repeat(base[:, None], hi - lo, axis=1)
        for listed, table, offset in ((variants, self._allele, 0), (gaps, self._absent, variants.size)):
            step = 1 << (52 - word_bits(FINE))
            for a in range(0, len(listed), step):
                part = listed[a: a + step]
                plane = table[block.packed[part, lo // 4: (hi + 3) // 4]].reshape(len(part), -1)[:, : hi - lo]
                total += (words[:, offset + a: offset + a + len(part)].astype(np.float64)
                          @ plane.astype(np.float64)).astype(np.int64)
        return total.astype(np.float64) * unit[:, None]

    def _square_sums(self, block: Block, table: np.ndarray, weights: np.ndarray):
        out = np.zeros((weights.shape[0], self.n))
        code = np.arange(256)[:, None] >> np.array([0, 2, 4, 6]) & 3
        for j in range(block.width):
            value = table[j][code][block.packed[j]].reshape(-1)[: self.n]
            for k in np.flatnonzero(weights[:, j]):
                out[k] += weights[k, j] * value
        return out

    def _count_products(self, first: Block, second: Block, missing_first: bool, missing_second: bool):
        out = np.zeros((first.width, second.width), np.int64)
        for lo in range(0, self.n, self.chunk):                          # sums up to 4 * 65,536, exact in float32
            hi = min(self.n, lo + self.chunk)
            a = self._plane(first, 0, first.width, lo, hi, missing_first, np.float32)
            b = (a if second is first and missing_first == missing_second
                 else self._plane(second, 0, second.width, lo, hi, missing_second, np.float32))
            out += (a @ b.T).astype(np.int64)
        return out


def open_products(device: str, n_total: int, rows=None, *, ddof: int = 1, **options) -> Products:
    """Products on `device`: "cpu", "cuda" or "cuda:N"."""
    if device == "cpu":
        return Products(n_total, rows, ddof=ddof, **options)
    from .products_cuda import CudaProducts
    return CudaProducts(n_total, rows, ddof=ddof, device=device, **options)
