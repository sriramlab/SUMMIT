"""The genotype work of a G×E variant reference on one or more devices.

The native context (`GeneralizedGxELDScoreDirectContext`) runs the two passes over the genotypes, the barrier between
them and everything derived from their sums. Without an engine it does the genotype work itself; with one, set by its
`configure_device`, it names each block of variants and the engine reads it and returns the same quantities:

    pass 1   V_k = sum_j sqrt(A_jk) g_j w_j'                                 people x random vectors, annotation k
    pass 2   Y_jb[a, c] = (g_j' D_a D_c V_kb - (U'D_a g_j)'(U'D_c V_kb)) / r contexts a, c, random vector b
             L_j      = the mean over b of the products of Y_jb that build_pair_product_plan lists
             sums of A_jk L_j over inference blocks and over strata of variants, and over all variants for each b
             d_k,ab(i) = sum_j A_jk (residual of D_a g_j)_i (residual of D_b g_j)_i, and s_k(i) = sum_j A_jk g_ij^2

g_j is a standardized genotype column, D_a the diagonal of context a, and U the orthonormal fixed effects.

Products come from `summit.core.products`, which computes them exactly from fixed-point columns, so this file has no
arithmetic of its own to verify beyond small float64 reductions. Everything here is written against the array module
of the products in use: device "cpu" runs the same code with NumPy, which is how it is tested without a GPU.

A sum of L_j over a set of variants is a sum of products of Y over (variant, random vector) pairs. A block's variants
are therefore ordered so that each annotation's part of an inference block and stratum is one run, and each run is one
matrix product per random vector; L_j of single variants is formed only when the per-variant panel is asked for.

Blocks go to the devices in turn (`summit.core.blocks`), each of which keeps its own sums until the end of the pass.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.blocks import BlockPipeline
from ..core.genotype import BedFile
from ..core.products import FINE, PERSON_CHUNK, STANDARD, factor_type, open_products, word_bits

WIDEST_BLOCK = 16384


@dataclass(frozen=True)
class DeviceInputs:
    """What the engine needs. `first`, `second` and `weight` give, for each cell (target pair, source pair), up to four
    products Y[first] * Y[second] with Y indexed a * Q + c; unused places have weight 0."""
    genotypes: object                   # a reader of summit.core.genotype, or the descriptor of an open .bed file
    variant_start: int                  # its first variant in this run
    rows: np.ndarray                    # retained people, as positions in the genotype file
    ddof: int
    basis: np.ndarray                   # people x Q
    fixed: np.ndarray                   # people x R, orthonormal
    annotations: np.ndarray             # variants x K
    family: np.ndarray                  # Q x Q, the column of `products` holding phi_a * phi_c, or -1 where it is 0
    products: np.ndarray                # people x F
    first: np.ndarray                   # cells x 4
    second: np.ndarray
    weight: np.ndarray
    probes: int
    digits: int                         # of the target product: STANDARD or FINE

    @property
    def shape(self) -> tuple[int, int, int, int, int, int]:
        """n, Q, R, K, F, P."""
        q = self.basis.shape[1]
        return self.basis.shape[0], q, self.fixed.shape[1], self.annotations.shape[1], self.products.shape[1], q * (q + 1) // 2


def device_inputs(*, basis, family, product_offsets, product_terms, **values) -> DeviceInputs:
    """DeviceInputs from the context basis, `context_product_families(basis)[0]` and the native term tables."""
    q = basis.shape[1]
    products = np.empty((basis.shape[0], int(family.max()) + 1))
    for a in range(q):
        for c in range(a, q):
            if family[a, c] >= 0:
                products[:, family[a, c]] = basis[:, a] * basis[:, c]
    cells = len(product_offsets) - 1
    first, second = np.zeros((2, cells, 4), dtype=np.int64)
    weight = np.zeros((cells, 4))
    for cell in range(cells):
        terms = product_terms[product_offsets[cell]: product_offsets[cell + 1]]
        first[cell, : len(terms)] = terms[:, 0] * q + terms[:, 1]
        second[cell, : len(terms)] = terms[:, 2] * q + terms[:, 3]
        weight[cell, : len(terms)] = 1.0
    return DeviceInputs(basis=basis, family=family, products=products, first=first, second=second, weight=weight, **values)


def device_plan(free_bytes: int, *, n: int, q: int, r: int, k: int, families: int, probes: int, sets: int = 0,
                panel: bool = False, digits: int = STANDARD) -> dict:
    """The widest block (a multiple of 16 variants; 0 if none fits) for `free_bytes` of device memory, and the memory
    for temporaries, which bounds the column digits, one target tile and one reduction of Y. `sets` counts the
    inference blocks and strata whose sums are kept. A variant has n / 4 bytes of codes and up to as many for the list
    of its missing calls."""
    p, people, real = q * (q + 1) // 2, min(n, PERSON_CHUNK), 4 if digits == STANDARD else 8
    scratch = int(min(2 << 30, max(1 << 20, free_bytes // 20)))
    back = max(probes, r * q)                            # columns of one forward product
    standing = (8 * n * k * probes                       # V in float64: pass 1, and while the barrier hands it back
                + real * n * (k * probes + families) + 8 * n * (r + q)
                + 8 * n * k * (1 + q) + 8 * k * (r * q) ** 2 + 8 * (probes + sets) * (k * p) ** 2
                + (4 * FINE + 16) * back * people + 3 * scratch)
    per_variant = (n // 2 + 2 * people + 4 * digits * k * probes * families + 24 * r * q + (FINE + 48) * back
                   + 24 * p * p * k * panel)
    width = int((0.85 * free_bytes - standing) // per_variant)
    return {"block": max(0, min(WIDEST_BLOCK, width // 16 * 16)), "scratch_bytes": scratch,
            "standing_bytes": int(standing), "bytes_per_variant": int(per_variant)}


@dataclass
class _Runs:
    """How a block's variants add up. Run e holds variants of one annotation, inference block and stratum: positions
    `at[e]` of the block, a slice when they are consecutive. For each kind of sum, `sums` has the rows it adds to
    and a matrix (rows x runs) that adds the runs up."""
    annotation: list
    at: list
    sums: dict


class _Worker:
    """The state and the arithmetic of one device. Its methods run on the worker's own thread."""

    def __init__(self, inputs: DeviceInputs, index: int, device: str, n_total: int, options: dict) -> None:
        self.inputs, self.index = inputs, index
        self.p = open_products(device, n_total, inputs.rows, ddof=inputs.ddof, **options)
        self.xp = self.p.xp
        self.missing_calls = 0
        n, _, _, k, _, _ = inputs.shape
        self.sources = self.xp.zeros((k, inputs.probes, n))

    def _open(self, start: int, packed: np.ndarray, record, *keys):
        """The block with its variants ordered by their first annotation, then by `keys`; that order, the variants'
        weights, and the positions of each annotation's variants, which are consecutive when annotations do not
        overlap."""
        weights = self.inputs.annotations[start: start + packed.shape[0]]
        keys = [key[start: start + packed.shape[0]] for key in keys]
        first = (weights > 0).argmax(axis=1)
        order = np.lexsort([key if key.ndim == 1 else key[np.arange(first.size), first] for key in keys[::-1]] + [first])
        weights = weights[order]
        ordered = bool(np.array_equal(order, np.arange(order.size)))
        block = self.p.block(packed, None if ordered else order)
        mean, inverse_sd, squared_norm = record
        mean[start + order], inverse_sd[start + order] = block.mean, block.inverse_sd
        squared_norm[start + order] = np.where(block.varies, self.p.n - self.p.ddof, 0.0)
        self.missing_calls += int((self.p.n - block.observed).sum())
        return block, order, weights, [np.flatnonzero(column) for column in weights.T]

    # ------------------------------------------------------------------------------------------------------ pass 1
    def source(self, start: int, packed: np.ndarray, signs: np.ndarray, record) -> None:
        block, order, weights, members = self._open(start, packed, record)
        for k, at in enumerate(members):
            if at.size:
                for a, b, value in self.p.forward_runs(block, np.sqrt(weights[at, k]) * signs[order[at]].T, at):
                    self.sources[k, :, a:b] += value

    def take_sources(self) -> np.ndarray:
        """This device's part of V, which starts again from zero."""
        out = self.p.to_host(self.sources)
        self.sources = self.xp.zeros_like(self.sources)
        return out

    # ------------------------------------------------------------------------------------------------- the barrier
    def seal(self, sources: np.ndarray, coefficients: np.ndarray, groups, partitions, strata, out: dict) -> None:
        """Place V (K x B x people) and U'D_c V_kb (K x B x Q x R) for pass 2. `groups` (inference blocks),
        `partitions` and `strata` (variants x K) say which sums each variant belongs to; `out` holds the arrays that
        `finish` and, for single variants, `target` fill."""
        xp, inputs = self.xp, self.inputs
        n, q, r, k, families, p = inputs.shape
        b = inputs.probes
        self.sources = None
        self.columns = self.p.columns(inputs.products, sources.reshape(k * b, n).T, digits=inputs.digits)
        self.coefficients = xp.asarray(coefficients).reshape(k, b * q, r)
        self.fixed = self.p.columns(inputs.basis, inputs.fixed) if r else None
        self.fixed_rows = xp.asarray(inputs.fixed.T.copy())
        self.out = out
        self.keys = {}                                                       # sum -> (variant, annotation) -> its row
        cells = [("directed", (k,), lambda j, a: a)]
        if groups is not None:
            cells.append(("groups", out["groups"].shape[:2], lambda j, a: groups[j] * k + a))
        if strata is not None:
            count = out["strata"].shape[2]
            cells.append(("strata", out["strata"].shape[:3], lambda j, a: (partitions[j] * k + a) * count + strata[j, a]))
        self.set_keys = [key for key in (groups, partitions, strata) if key is not None]      # as `cells` order them
        self.sums = {}
        for name, shape, key in cells:
            self.keys[name] = key
            self.sums[name] = xp.zeros((int(np.prod(shape)), k, p * p))
        if "per_probe" in out:
            self.sums["per_probe"] = xp.zeros((k, k, b, p * p))
        self.sums["annotation_squares"] = xp.zeros((k, n))                   # s_k(i)
        self.sums["back"] = xp.zeros((k, q, n))                              # sum_j A_jk g_ij u_i'(U'D_a g_j)
        self.sums["projection_gram"] = xp.zeros((k, r * q, r * q))           # sum_j A_jk (U'D_a g_j)(U'D_b g_j)'
        self.family = xp.asarray(np.maximum(inputs.family, 0).reshape(-1))
        self.absent = np.flatnonzero(inputs.family.reshape(-1) < 0)
        self.terms = [(xp.asarray(inputs.first[:, e] * q * q + inputs.second[:, e]), xp.asarray(inputs.weight[:, e]))
                      for e in range(inputs.first.shape[1])]

    # ------------------------------------------------------------------------------------------------------ pass 2
    def _positions(self, at: np.ndarray):
        """An index for the block positions `at`: a slice, which copies nothing, when they are consecutive."""
        return slice(int(at[0]), int(at[-1]) + 1) if at[-1] - at[0] == at.size - 1 else self.xp.asarray(at)

    def _runs(self, variants: np.ndarray, weights: np.ndarray, widest: int) -> _Runs:
        """The runs of a block whose variants are `variants` (numbers in the file), at most `widest` variants each."""
        annotation, at, rows = [], [], {name: [] for name in self.keys}
        for k in range(weights.shape[1]):
            inside = np.flatnonzero(weights[:, k])
            if not inside.size:
                continue
            keys = np.stack([key(variants[inside], k) * np.ones(inside.size, np.int64) for key in self.keys.values()])
            order = np.lexsort(keys[::-1])
            inside, keys = inside[order], keys[:, order]
            starts = np.flatnonzero(np.r_[True, (keys[:, 1:] != keys[:, :-1]).any(axis=0)])
            for lo, hi in zip(starts, np.r_[starts[1:], inside.size]):
                for a in range(lo, hi, widest):
                    part = inside[a: min(hi, a + widest)]
                    annotation.append(k)
                    at.append(self._positions(part))
                    for name, key in zip(self.keys, keys):
                        rows[name].append(key[lo])
        sums = {}
        for name, row in rows.items():
            used, place = np.unique(np.asarray(row, dtype=np.int64), return_inverse=True)
            adds = np.zeros((used.size, len(row)))
            adds[place, np.arange(len(row))] = 1.0
            sums[name] = self.xp.asarray(used), self.xp.asarray(adds)
        return _Runs(annotation, at, sums)

    def target(self, start: int, packed: np.ndarray, record) -> None:
        """Add a block to the sums of pass 2, and write what is kept for each variant: L_j, its intercept entries, and
        the sums of squares of the first term of Y with the second and of their difference, which measure
        cancellation."""
        xp, inputs = self.xp, self.inputs
        n, q, r, kinds, families, p = inputs.shape
        b = inputs.probes
        block, order, weights, members = self._open(start, packed, record, *self.set_keys)
        width = block.width
        # One tile holds Y before and after its columns are expanded to ordered pairs, and three arrays of that size.
        tile = max(1, min(b, self.p.scratch_bytes // (8 * width * (families + 3 * q * q))))
        tiles = [(k, lo, min(b, lo + tile)) for k in range(kinds) for lo in range(0, b, tile)]
        requests = [self.fixed] if r else []
        requests += [(self.columns, k * b + lo, k * b + hi) for k, lo, hi in tiles]
        products = self.p.transpose(block, *requests)
        projected = next(products) if r else xp.zeros((0, q, width))         # U'D_a g_j: R x Q x variants
        runs = self._runs(start + order, weights, max(256, width // 4))
        placed = None if set(np.unique(weights)) <= {0.0, 1.0} else xp.asarray(weights, dtype=factor_type(inputs.digits))
        totals = xp.zeros((len(runs.at), kinds, p * p))
        kept = {name: xp.zeros(shape) for name, shape in (
            ("magnitude", width), ("result", width), ("intercept", (width, kinds)), ("panel", (kinds, width, p * p)))
            if name in self.out}
        for (k, lo, hi), value in zip(tiles, products):
            self._reduce(k, lo, hi, value, projected, placed, runs, totals, kept)
        for name, (rows, adds) in runs.sums.items():
            self.sums[name][rows] += (adds @ totals.reshape(len(runs.at), -1)).reshape(-1, kinds, p * p) / b
        self._diagonals(block, weights, members, projected)
        for name in ("magnitude", "result", "intercept"):
            if name in kept:
                self.out[name][start + order] = self.p.to_host(kept[name] / (b if name == "intercept" else 1.0))
        if "panel" in kept:
            rows = kept["panel"].reshape(kinds, width, p, p)[:, xp.asarray(np.argsort(order))].transpose(1, 2, 0, 3)
            self.p.to_host(rows / b, self.out["panel"][start: start + width])

    def _reduce(self, k: int, lo: int, hi: int, value, projected, weights, runs: _Runs, totals, kept) -> None:
        """Add random vectors lo..hi-1 of source annotation k to the block's runs and to what is kept."""
        xp, inputs = self.xp, self.inputs
        _, q, r, _, _, p = inputs.shape
        count, width = hi - lo, value.shape[2]
        y = value[:, self.family]                                            # vectors x (a, c) x variants
        if self.absent.size:
            y[:, self.absent] = 0.0
        if r:
            fixed = self.coefficients[k, lo * q: hi * q] @ projected.reshape(r, -1)
            fixed = fixed.reshape(count, q, q, width).transpose(0, 2, 1, 3).reshape(count, q * q, width)
            kept["magnitude"] += xp.square(y).sum(axis=(0, 1)) + xp.square(fixed).sum(axis=(0, 1))
            y -= fixed
            del fixed
        squares = xp.square(y).sum(axis=(0, 1))
        kept["result"] += squares
        if not r:
            kept["magnitude"] += squares
        y /= self.p.n - r
        if "intercept" in kept:
            kept["intercept"][:, k] += xp.square(y[:, 0]).sum(axis=0)
        # Products of Y have the precision of the word that Y comes from; they add up in float64.
        y = y.astype(factor_type(inputs.digits), copy=False)
        by_run = xp.zeros((len(runs.at), q ** 4))
        by_vector = xp.zeros((self.inputs.annotations.shape[1], count, q ** 4)) if "per_probe" in self.sums else None
        for e, (target, at) in enumerate(zip(runs.annotation, runs.at)):
            part = xp.ascontiguousarray(y[:, :, at])
            weighted = part if weights is None else part * weights[at, target]
            gram = xp.matmul(weighted, part.transpose(0, 2, 1)).reshape(count, -1).astype(xp.float64)
            by_run[e] = gram.sum(axis=0)
            if by_vector is not None:
                by_vector[target] += gram
        totals[:, k] += self._cells(by_run)
        if by_vector is not None:
            self.sums["per_probe"][:, k, lo:hi] += self._cells(by_vector.reshape(-1, q ** 4)).reshape(-1, count, p * p)
        if "panel" in kept:
            step = max(1, self.p.scratch_bytes // (8 * q ** 4))
            for a in range(0, width, step):
                part = xp.ascontiguousarray(y[:, :, a: a + step].transpose(2, 1, 0))
                gram = xp.matmul(part, part.transpose(0, 2, 1)).reshape(len(part), -1).astype(xp.float64)
                kept["panel"][k, a: a + step] += self._cells(gram)

    def _cells(self, gram):
        """Products of Y (batch x Q^4) added up to the cells (target pair, source pair)."""
        return sum(gram[:, index] * weight for index, weight in self.terms)

    def _diagonals(self, block, weights, members, projected) -> None:
        """Add the block to s_k and to the two sums that turn it into the kernels' diagonals (`diagonals`)."""
        r = projected.shape[0]
        self.sums["annotation_squares"] += self.p.squares(block, weights.T)
        if not r:
            return
        q, width = projected.shape[1:]
        flat = projected.reshape(r * q, width)
        for k, at in enumerate(members):
            if at.size:
                part = flat[:, self._positions(at)]
                weighted = part * self.xp.asarray(weights[at, k])
                self.sums["projection_gram"][k] += weighted @ part.T
                for a, b, value in self.p.forward_runs(block, weighted, at):
                    self.sums["back"][k, :, a:b] += (value.reshape(r, q, b - a) * self.fixed_rows[:, None, a:b]).sum(axis=0)

    def take_sums(self) -> dict:
        """This device's sums over the variants of pass 2."""
        return {name: self.p.to_host(self.sums.pop(name)) for name in list(self.sums)}

    def diagonals(self, total: dict, annotations, diagonal: np.ndarray) -> None:
        """Write the diagonals d_k,ab of the kernels of some annotations (rows k * P + pair of `diagonal`, K * P x
        people; twice the value for a != b) from the sums over all variants: phi_a phi_b s_k - phi_a back_b - phi_b back_a + u'H_ab u, with H_ab the projection gram."""
        xp, inputs = self.xp, self.inputs
        n, q, r, _, _, p = inputs.shape
        pairs = [(a, a) for a in range(q)] + [(a, b) for a in range(q) for b in range(a + 1, q)]
        place = np.zeros((q, q), dtype=np.int64)
        for index, (a, b) in enumerate(pairs):
            place[a, b] = index
        for lo in range(0, n, PERSON_CHUNK):
            hi = min(n, lo + PERSON_CHUNK)
            phi, fixed = xp.asarray(inputs.basis[lo:hi].T.copy()), self.fixed_rows[:, lo:hi]
            for k in annotations:
                squares, back = xp.asarray(total["annotation_squares"][k, lo:hi]), xp.asarray(total["back"][k][:, lo:hi])
                gram = xp.asarray(total["projection_gram"][k]).reshape(r, q, r * q)
                for a in range(q):
                    value = phi[a] * phi[a:] * squares - phi[a] * back[a:] - phi[a:] * back[a]
                    if r:
                        right = (gram[:, a].T @ fixed).reshape(r, q, hi - lo)[:, a:]       # H_ab' u
                        value += (right * fixed[:, None]).sum(axis=0)
                    value[1:] *= 2.0
                    diagonal[k * p + place[a, a:], lo:hi] = self.p.to_host(value)


class GeneralizedGxEDeviceEngine:
    """The engine a native context calls: begin, source and take_sources in pass 1, seal between the passes, target
    and finish in pass 2. Arrays passed in belong to the caller and live until `finish` or `close` returns."""

    def __init__(self, devices, inputs: DeviceInputs, *, reader_threads: int = 4, **options) -> None:
        """`options` go to `open_products`."""
        self.devices, self.inputs = tuple(devices), inputs
        self._reader_threads, self._options = reader_threads, options
        self._blocks = None

    def begin(self, n_total: int, mean: np.ndarray, inverse_sd: np.ndarray, squared_norm: np.ndarray) -> None:
        """Start a run; every variant's mean, inverse standard deviation and squared norm go to the arrays given."""
        self._record = mean, inverse_sd, squared_norm
        genotypes = self.inputs.genotypes
        if isinstance(genotypes, int):
            genotypes = BedFile("the genotype file", n_total, descriptor=genotypes)
        self._blocks = BlockPipeline(
            self.devices, lambda index: _Worker(self.inputs, index, self.devices[index], n_total, self._options),
            genotypes, first_variant=self.inputs.variant_start, reader_threads=self._reader_threads)

    def source(self, start: int, stop: int, signs: np.ndarray) -> None:
        signs = np.array(signs)
        self._blocks.submit(start, stop, lambda worker, packed: worker.source(start, packed, signs, self._record))

    def take_sources(self, out: np.ndarray) -> None:
        """Add V over every block since the last call to `out` (K x B x people)."""
        def add(worker) -> None:
            np.add(out, worker.take_sources(), out=out)
        self._blocks.each(add, together=False)                               # one at a time: a part is large

    def seal(self, sources: np.ndarray, coefficients: np.ndarray, groups, partitions, strata, out: dict) -> None:
        self._out = out
        self._blocks.each(lambda worker: worker.seal(sources, coefficients, groups, partitions, strata, out))

    def target(self, start: int, stop: int) -> None:
        self._blocks.submit(start, stop, lambda worker, packed: worker.target(start, packed, self._record))

    def finish(self) -> int:
        """Fill the arrays that hold sums over variants. Returns the missing calls of both passes."""
        total: dict = {}
        for part in self._blocks.each(lambda worker: worker.take_sums()):
            for name, value in part.items():
                total[name] = total[name] + value if name in total else value
        k, p, out = self.inputs.annotations.shape[1], self.inputs.shape[-1], self._out
        for name in ("directed", "groups", "strata"):                        # ... x P x K x P
            if name in out:
                out[name][...] = np.swapaxes(total[name].reshape(*out[name].shape[:-3], k, p, p), -3, -2)
        if "per_probe" in out:
            out["per_probe"][...] = total["per_probe"].reshape(k, k, -1, p, p).transpose(2, 0, 3, 1, 4)
        if "square_mass" in out:
            out["square_mass"][...] = total["annotation_squares"]
        self._blocks.each(lambda worker: worker.diagonals(total, np.arange(k)[worker.index:: len(self.devices)],
                                                          out["diagonal"]))
        return sum(worker.missing_calls for worker in self._blocks.workers)

    @property
    def accumulation(self) -> str:
        """How the reference's record names the target products."""
        return f"fixed_point_{word_bits(self.inputs.digits)}_bit_words_exact_sums_v1"

    def evidence(self) -> dict:
        return {**self._blocks.evidence(), "target_digits": self.inputs.digits}

    def close(self) -> None:
        if self._blocks is not None:
            self._blocks.close()
        self._record = self._out = None                                      # those arrays are the native context's
