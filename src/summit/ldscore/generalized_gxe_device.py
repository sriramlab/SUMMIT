"""The genotype work of a G×E variant reference on one or more devices.

The native context (`GeneralizedGxELDScoreDirectContext`) runs the two passes over the genotypes, the barrier between
them and every sum over variants. Without an engine it forms the genotype products itself; with one, set by its
`configure_device`, it hands each block's PLINK bytes to the engine and receives the same quantities:

    pass 1   V_k = sum_j sqrt(A_jk) g_j w_j'                                 people x random vectors, annotation k
    pass 2   Y[a, c] = (g_j' D_a D_c V_kb - (U'D_a g_j)'(U'D_c V_kb)) / r    contexts a, c, random vector b
             L_j      = the mean over b of the products of Y that build_pair_product_plan lists
             d_k,ab(i) = sum_j A_jk (residual of D_a g_j)_i (residual of D_b g_j)_i, and s_k(i) = sum_j A_jk g_ij^2

g_j is a standardized genotype column, D_a the diagonal of context a, and U the orthonormal fixed effects.

Products come from `summit.core.products`, which computes them exactly from fixed-point columns, so this file has no
arithmetic of its own to verify beyond small float64 reductions. Everything here is written against the array module
of the products in use: device "cpu" runs the same code with NumPy, which is how it is tested without a GPU.

Blocks go to the devices in turn. Each device has one worker thread and at most two blocks in flight, one being
computed while the next is read and copied. Results come back in the order of the blocks.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from ..core.products import FINE, PERSON_CHUNK, STANDARD, open_products

SLOTS = 2                               # blocks in flight per device
WIDEST_BLOCK = 16384


@dataclass(frozen=True)
class DeviceInputs:
    """What the engine needs besides genotypes. Rows of `terms` give, for each cell (target pair, source pair), up to
    four products Y[first] * Y[second] with Y indexed a * Q + c; unused places have weight 0."""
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
    per_probe: bool                     # keep each random vector's numerators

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


def device_plan(free_bytes: int, *, n: int, q: int, r: int, k: int, families: int, probes: int,
                digits: int = STANDARD) -> dict:
    """The widest block (a multiple of 16 variants; 0 if none fits) for `free_bytes` of device memory, and the memory
    for temporaries. `scratch` bounds the column digits, one target tile (5 arrays of a quarter of it) and one
    reduction of Y (6 arrays of a quarter)."""
    p, people, real = q * (q + 1) // 2, min(n, PERSON_CHUNK), 4 if digits == STANDARD else 8
    scratch = int(min(1 << 30, max(1 << 20, free_bytes // 24)))
    back = max(probes, r * q)                            # columns of one forward product
    standing = (8 * n * k * probes                       # V in float64: pass 1, and while the barrier hands it back
                + real * n * (k * probes + families) + 8 * n * (r + q)
                + 8 * n * k * (1 + q) + 8 * k * (r * q) ** 2 + 8 * probes * (k * p) ** 2
                + (4 * FINE + 32) * back * people + 4 * scratch)
    per_variant = (n // 4 + people + 4 * digits * k * probes * families + 24 * p * p * k + 60 * r * q
                   + (FINE + 48) * back)
    width = int((0.85 * free_bytes - standing) // per_variant)
    return {"block": max(0, min(WIDEST_BLOCK, width // 16 * 16)), "scratch_bytes": scratch,
            "standing_bytes": int(standing), "bytes_per_variant": int(per_variant)}


class _Worker:
    """The state and the arithmetic of one device. Its methods run on the worker's own thread."""

    def __init__(self, inputs: DeviceInputs, device: str, n_total: int, options: dict) -> None:
        self.inputs = inputs
        self.p = open_products(device, n_total, inputs.rows, ddof=inputs.ddof, **options)
        self.xp = self.p.xp
        self.missing_calls = 0
        self.values = max(1, self.p.scratch_bytes // 32)                     # float64 values of one tile or reduction
        n, _, _, k, _, _ = inputs.shape
        self.sources = self.xp.zeros((k, inputs.probes, n))

    def _open(self, start: int, packed: np.ndarray, record):
        """The block with its variants grouped by their first annotation, and each annotation's range in it. With one
        annotation per variant the ranges do not overlap, and a product over one annotation uses its variants only."""
        weights = self.inputs.annotations[start: start + packed.shape[0]]
        order = np.argsort((weights > 0).argmax(axis=1), kind="stable")
        weights = weights[order]
        ranges = [(int(at[0]), int(at[-1]) + 1) if at.size else (0, 0) for at in (np.flatnonzero(w) for w in weights.T)]
        ordered = bool(np.array_equal(order, np.arange(order.size)))
        block = self.p.block(packed, None if ordered else order)
        varies = (block.heterozygous + 4 * block.homozygous) * block.observed != np.square(
            block.heterozygous + 2 * block.homozygous)
        mean, inverse_sd, squared_norm = record
        mean[start + order], inverse_sd[start + order] = block.mean, block.inverse_sd
        squared_norm[start + order] = np.where(varies, self.p.n - self.p.ddof, 0.0)
        self.missing_calls += int((self.p.n - block.observed).sum())
        return block, order, weights, ranges

    # ------------------------------------------------------------------------------------------------------ pass 1
    def source(self, start: int, packed: np.ndarray, signs: np.ndarray, record) -> None:
        block, order, weights, ranges = self._open(start, packed, record)
        for k, (lo, hi) in enumerate(ranges):
            if lo < hi:
                columns = np.sqrt(weights[lo:hi, k]) * signs[order[lo:hi]].T
                for a, b, value in self.p.forward_runs(block, columns, lo, hi):
                    self.sources[k, :, a:b] += value

    def take_sources(self) -> np.ndarray:
        """This device's part of V, which starts again from zero."""
        out = self.p.to_host(self.sources)
        self.sources = self.xp.zeros_like(self.sources)
        return out

    # ------------------------------------------------------------------------------------------------- the barrier
    def seal(self, sources: np.ndarray, coefficients: np.ndarray) -> None:
        """Place V (K x B x people) and U'D_c V_kb (K x B x Q x R) for pass 2."""
        xp, inputs = self.xp, self.inputs
        n, q, r, k, families, p = inputs.shape
        b = inputs.probes
        self.sources = None
        self.columns = self.p.columns(sources.reshape(k * b, n).T, inputs.products, digits=inputs.digits)
        self.coefficients = xp.asarray(coefficients).reshape(k, b * q, r)
        self.fixed = self.p.columns(inputs.fixed, inputs.basis) if r else None
        self.fixed_rows = xp.asarray(inputs.fixed.T.copy())
        self.annotation_squares = xp.zeros((k, n))                           # s_k(i)
        self.back = xp.zeros((k, q, n))                                      # sum_j A_jk g_ij u_i'(U'D_a g_j)
        self.projection_gram = xp.zeros((k, r * q, r * q))                   # sum_j A_jk (U'D_a g_j)(U'D_b g_j)'
        self.per_probe = xp.zeros((k, k, b, p * p)) if inputs.per_probe else None
        self.family = xp.asarray(np.maximum(inputs.family, 0).reshape(-1))
        self.absent = np.flatnonzero(inputs.family.reshape(-1) < 0)
        self.terms = [(xp.asarray(inputs.first[:, e] * q * q + inputs.second[:, e]), xp.asarray(inputs.weight[:, e]))
                      for e in range(inputs.first.shape[1])]

    # ------------------------------------------------------------------------------------------------------ pass 2
    def target(self, start: int, packed: np.ndarray, rows: np.ndarray, record) -> tuple[np.ndarray, np.ndarray]:
        """L_j of the block's variants into `rows` (variants x P x K x P), and for each variant the sums of squares of
        the two terms of Y and of their difference, which measure cancellation."""
        xp, inputs = self.xp, self.inputs
        n, q, r, kinds, families, p = inputs.shape
        b = inputs.probes
        block, order, weights, ranges = self._open(start, packed, record)
        width = block.width
        tile = max(1, min(b, self.values // (families * width)))
        tiles = [(k, lo, min(b, lo + tile)) for k in range(kinds) for lo in range(0, b, tile)]
        requests = [(self.fixed, 0, r)] if r else []
        requests += [(self.columns, k * b + lo, k * b + hi) for k, lo, hi in tiles]
        products = self.p.transpose(block, *requests)
        projected = next(products) if r else xp.zeros((0, q, width))         # U'D_a g_j: R x Q x variants
        placed = xp.asarray(weights)
        cells = xp.zeros((kinds, width, p * p))
        magnitude, result = xp.zeros(width), xp.zeros(width)
        for (k, lo, hi), value in zip(tiles, products):
            self._reduce(k, lo, hi, value, projected, placed, ranges, cells, magnitude, result)
        self._diagonals(block, weights, placed, ranges, projected)
        cells = cells.reshape(kinds, width, p, p).transpose(1, 2, 0, 3)
        back = xp.asarray(np.argsort(order))
        self.p.to_host(cells[back] / b, rows)
        return self.p.to_host(magnitude[back]), self.p.to_host(result[back])

    def _reduce(self, k: int, lo: int, hi: int, value, projected, weights, ranges, cells, magnitude, result) -> None:
        """Add random vectors lo..hi-1 of source annotation k to the block's rows and to the per-vector sums."""
        xp, inputs = self.xp, self.inputs
        _, q, r, kinds, _, p = inputs.shape
        count, width = hi - lo, value.shape[2]
        step = max(1, self.values // (count * q * q))
        coefficients = self.coefficients[k, lo * q: hi * q]
        for a in range(0, width, step):
            e = min(width, a + step)
            y = value[:, :, a:e][:, self.family]                             # vectors x (a, c) x variants
            if self.absent.size:
                y[:, self.absent] = 0.0
            if r:
                fixed = coefficients @ projected[:, :, a:e].reshape(r, -1)
                fixed = fixed.reshape(count, q, q, e - a).transpose(0, 2, 1, 3).reshape(count, q * q, e - a)
                magnitude[a:e] += (xp.square(y) + xp.square(fixed)).sum(axis=(0, 1))
                y -= fixed
                part = xp.square(y).sum(axis=(0, 1))
            else:
                part = xp.square(y).sum(axis=(0, 1))
                magnitude[a:e] += part
            result[a:e] += part
            y /= self.p.n - r
            by_variant = xp.ascontiguousarray(y.transpose(2, 1, 0))
            cells[k, a:e] += self._cells(xp.matmul(by_variant, by_variant.transpose(0, 2, 1)))
            if self.per_probe is None:
                continue
            for target, (first, last) in enumerate(ranges):
                first, last = max(first, a), min(last, e)
                if first < last:
                    part = xp.ascontiguousarray(y[:, :, first - a: last - a])
                    self.per_probe[target, k, lo:hi] += self._cells(
                        xp.matmul(part * weights[first:last, target], part.transpose(0, 2, 1)))

    def _cells(self, gram):
        """Products of Y (batch x Q^2 x Q^2) added up to the cells (target pair, source pair)."""
        gram = gram.reshape(gram.shape[0], -1)
        return sum(gram[:, index] * weight for index, weight in self.terms)

    def _diagonals(self, block, weights, placed, ranges, projected) -> None:
        """Add the block to s_k and to the two sums that turn it into the kernels' diagonals (`finish`)."""
        r = projected.shape[0]
        self.annotation_squares += self.p.squares(block, weights.T)
        if not r:
            return
        q, width = projected.shape[1:]
        flat = projected.reshape(r * q, width)
        for k, (lo, hi) in enumerate(ranges):
            if lo < hi:
                part = flat[:, lo:hi]
                weighted = part * placed[lo:hi, k]
                self.projection_gram[k] += weighted @ part.T
                for a, b, value in self.p.forward_runs(block, weighted, lo, hi):
                    self.back[k, :, a:b] += (value.reshape(r, q, b - a) * self.fixed_rows[:, None, a:b]).sum(axis=0)

    def sums(self) -> dict:
        """This device's sums over the variants of pass 2."""
        names = ("annotation_squares", "back", "projection_gram") + (("per_probe",) if self.per_probe is not None else ())
        return {name: self.p.to_host(getattr(self, name)) for name in names}


class GeneralizedGxEDeviceEngine:
    """The engine a native context calls: begin, source and take_sources in pass 1, seal between the passes, and
    target, collect and finish in pass 2. Arrays passed in belong to the caller; packed bytes are copied before
    `source` and `target` return."""

    def __init__(self, devices, inputs: DeviceInputs, *, reader_threads: int = 4, **options) -> None:
        self.devices = tuple(devices)
        if not self.devices:
            raise ValueError("the device engine needs at least one device")
        self.inputs = inputs
        self._options = options
        self._pools = [ThreadPoolExecutor(1, thread_name_prefix=f"summit-{name}") for name in self.devices]
        self._readers = ThreadPoolExecutor(max(1, reader_threads), thread_name_prefix="summit-read")
        self._pending: deque = deque()
        self._free: list = []
        self._blocks = 0

    # ------------------------------------------------------------------------------------- calls of the native context
    def begin(self, n_total: int, mean: np.ndarray, inverse_sd: np.ndarray, squared_norm: np.ndarray) -> None:
        self._record = mean, inverse_sd, squared_norm
        self._workers = self._each(lambda index: _Worker(self.inputs, self.devices[index], n_total, self._options))

    def source(self, start: int, packed: np.ndarray, signs: np.ndarray) -> None:
        if self.full():
            self.collect()
        signs = np.array(signs)
        self._submit(packed, lambda worker, slot: worker.source(start, slot, signs, self._record))

    def take_sources(self, out: np.ndarray) -> None:
        """Add V over every block since the last call to `out` (K x B x people)."""
        while self.pending():
            self.collect()
        for pool, worker in zip(self._pools, self._workers):                 # one at a time: a part is large
            out += pool.submit(worker.take_sources).result()

    def seal(self, sources: np.ndarray, coefficients: np.ndarray) -> None:
        n, q, r, k, _, p = self.inputs.shape
        self._row_shape = (p, k, p)
        self._each(lambda index: self._workers[index].seal(sources, coefficients.reshape(k, self.inputs.probes, q, r)))

    def target(self, start: int, packed: np.ndarray) -> None:
        """Start one block; the caller collects a result first while the engine is `full`."""
        def work(worker, slot, rows):
            return (start, rows, *worker.target(start, slot, rows, self._record))
        self._submit(packed, work, self._row_shape)

    def full(self) -> bool:
        return len(self._pending) >= SLOTS * len(self.devices)

    def pending(self) -> bool:
        return bool(self._pending)

    def collect(self):
        """The oldest block's result, valid until the next block is started: first variant, L_j, and the two sums of
        squares of `_Worker.target`."""
        future, buffers = self._pending.popleft()
        result = future.result()
        self._free.append(buffers)
        return result

    def finish(self, diagonal: np.ndarray, square_mass, per_probe) -> int:
        """Write the kernels' diagonals (K * P x people), s_k (K x people) and the per-vector numerators
        (B x K * P x K * P) into the arrays given (the last two may be None). Returns the missing calls of both passes."""
        parts = self._each(lambda index: self._workers[index].sums())
        total = {name: sum(part[name] for part in parts) for name in parts[0]}
        inputs = self.inputs
        n, q, r, kinds, _, p = inputs.shape
        phi, fixed = inputs.basis, inputs.fixed
        pairs = [(a, a) for a in range(q)] + [(a, b) for a in range(q) for b in range(a + 1, q)]
        gram = total["projection_gram"].reshape(kinds, r, q, r, q)
        for k in range(kinds):
            for index, (a, b) in enumerate(pairs):
                row = diagonal[k * p + index]
                row[:] = phi[:, a] * phi[:, b] * total["annotation_squares"][k]
                if r:
                    row -= phi[:, a] * total["back"][k, b] + phi[:, b] * total["back"][k, a]
                    row += ((fixed @ gram[k, :, a, :, b]) * fixed).sum(axis=1)
                if a != b:
                    row *= 2.0
        if square_mass is not None:
            square_mass[...] = total["annotation_squares"]
        if per_probe is not None:
            per_probe[...] = total["per_probe"].reshape(kinds, kinds, inputs.probes, p, p).transpose(
                2, 0, 3, 1, 4).reshape(inputs.probes, kinds * p, kinds * p)
        return sum(worker.missing_calls for worker in self._workers)

    # --------------------------------------------------------------------------------------------------------- record
    def evidence(self) -> dict:
        checks = [dict(worker.p.checks) for worker in self._workers]
        return {"devices": list(self.devices), "target_digits": self.inputs.digits, "blocks": self._blocks,
                **{name: sum(check[name] for check in checks) for name in checks[0]}}

    def close(self) -> None:
        for pool in (*self._pools, self._readers):
            pool.shutdown(wait=True, cancel_futures=True)
        self._pending.clear()
        self._free.clear()
        self._workers, self._record = [], None                              # the record is the native context's memory

    # -------------------------------------------------------------------------------------------------------- threads
    def _each(self, call) -> list:
        """One call per device, on its own thread, all at the same time."""
        return [future.result() for future in [pool.submit(call, index) for index, pool in enumerate(self._pools)]]

    def _submit(self, packed: np.ndarray, work, row_shape=None) -> None:
        index = self._blocks % len(self.devices)
        self._blocks += 1
        make = self._workers[index].p.host_buffer
        width = packed.shape[0]
        buffers = self._free.pop() if self._free else {}
        for name, shape, kind in (("packed", packed.shape, np.uint8), ("rows", (width, *(row_shape or ())), np.float64)):
            if name not in buffers or buffers[name].shape[1:] != shape[1:] or buffers[name].shape[0] < width:
                if name == "packed" or row_shape:
                    buffers[name] = make(shape, kind)
        slot = buffers["packed"][:width]
        edges = np.linspace(0, width, min(width, self._readers._max_workers) + 1).astype(int)
        list(self._readers.map(lambda ends: np.copyto(slot[ends[0]: ends[1]], packed[ends[0]: ends[1]]),
                               zip(edges[:-1], edges[1:])))
        arguments = (slot,) if row_shape is None else (slot, buffers["rows"][:width])
        future = self._pools[index].submit(work, self._workers[index], *arguments)
        self._pending.append((future, buffers))
