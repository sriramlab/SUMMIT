"""Blocks of a genotype file on their way to one or more devices.

An engine creates one worker object per device (its `Products` and its running sums) and submits work for one block of
variants at a time. The pipeline reads the block as PLINK two-bit bytes into memory the device copies fastest, and runs
the work on the device's own thread, so that one block is computed while the next is read. Work on a device runs in the
order it was submitted, which makes its sums reproducible.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Sequence

import numpy as np

SLOTS = 2                               # blocks in flight per device


class BlockPipeline:
    def __init__(self, devices: Sequence[str], make_worker: Callable[[int], object], genotypes, *,
                 first_variant: int = 0, reader_threads: int = 4) -> None:
        """`make_worker(i)` returns the worker of device i, whose attribute `p` is its Products. `genotypes` is a
        `summit.core.genotype` BedFile or PgenFile, whose variants are numbered here from `first_variant`."""
        self.devices = tuple(devices)
        if not self.devices:
            raise ValueError("a block pipeline needs at least one device")
        self.genotypes, self.first_variant = genotypes, int(first_variant)
        self.reader_threads = max(1, int(reader_threads))
        self.blocks = 0
        self._pools = [ThreadPoolExecutor(1, thread_name_prefix=f"summit-{name}") for name in self.devices]
        self._readers = ThreadPoolExecutor(self.reader_threads, thread_name_prefix="summit-read")
        self._pending: deque = deque()
        self._free: list = []
        self.workers: list = []
        try:
            self.workers = [future.result() for future in
                            [pool.submit(make_worker, index) for index, pool in enumerate(self._pools)]]
        except BaseException:
            self.close()
            raise

    def submit(self, start: int, stop: int, work: Callable, *, every: bool = False, then: Callable | None = None) -> None:
        """Read variants start..stop-1 and queue work(worker, packed) on the next device, or on `every` device. Waits
        for the oldest block when enough are in flight; an error in a worker is raised here or in `wait`. `then` gets
        the work's results, one per device used, on the caller's thread and in the order of submission."""
        turn = range(len(self.devices)) if every else [self.blocks % len(self.devices)]
        if len(self._pending) >= SLOTS * (1 if every else len(self.devices)):
            self._collect()
        self.blocks += 1
        buffer = self._free.pop() if self._free else None
        if buffer is None or len(buffer) < stop - start:
            buffer = self.workers[turn[0]].p.host_buffer((stop - start, self.genotypes.bytes_per_variant), np.uint8)
        packed = buffer[: stop - start]
        edges = np.linspace(0, stop - start, min(stop - start, self.reader_threads) + 1).astype(int)
        list(self._readers.map(
            lambda part, lo, hi: self.genotypes.read_into(packed[lo:hi], self.first_variant + start + int(lo), part),
            range(len(edges) - 1), edges[:-1], edges[1:]))
        self._pending.append(([self._pools[i].submit(work, self.workers[i], packed) for i in turn], buffer, then))

    def wait(self) -> None:
        """Until every submitted block is done."""
        while self._pending:
            self._collect()

    def each(self, call: Callable, *, together: bool = True) -> list:
        """call(worker) on each device's thread, all at the same time or one after the other."""
        self.wait()
        if together:
            return [future.result() for future in [pool.submit(call, w) for pool, w in zip(self._pools, self.workers)]]
        return [pool.submit(call, w).result() for pool, w in zip(self._pools, self.workers)]

    def evidence(self) -> dict:
        """What the devices checked: products verified, and products that had to be computed again."""
        checks = [dict(worker.p.checks) for worker in self.workers]
        return {"devices": list(self.devices), "blocks": self.blocks,
                **{name: sum(check[name] for check in checks) for name in checks[0]}}

    def close(self) -> None:
        """Stop after the blocks being computed; those still waiting are dropped."""
        for pool in (*self._pools, self._readers):
            pool.shutdown(wait=True, cancel_futures=True)
        self._pending.clear()
        self._free.clear()
        self.workers = []

    def _collect(self) -> None:
        futures, buffer, then = self._pending.popleft()
        results = [future.result() for future in futures]
        if then is not None:
            then(*results)
        self._free.append(buffer)
