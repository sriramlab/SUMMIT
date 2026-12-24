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

from .genotype import ParallelReader

SLOTS = 2                               # blocks in flight per device


def block_width(free_bytes: int, *, fixed: int, each: int, widest: int, what: str, less: str) -> int:
    """Variants per block when a GPU with `free_bytes` of memory needs `fixed` bytes and `each` more per variant. `what`
    needs them and `less` is the advice when not even a narrow block fits."""
    width = widest
    while width > 256 and fixed + width * each > 0.85 * free_bytes:
        width //= 2
    if fixed + width * each > 0.85 * free_bytes:
        raise MemoryError(f"{what} needs about {(fixed + width * each) / 0.85 / 2**30:.1f} GiB of free GPU memory; "
                          f"{free_bytes / 2**30:.1f} are free. {less}")
    return width


class BlockPipeline:
    def __init__(self, devices: Sequence[str], make_worker: Callable[[int], object], genotypes, *,
                 first_variant: int = 0, reader_threads: int = 4) -> None:
        """`make_worker(i)` returns the worker of device i, whose attribute `p` is its Products. `genotypes` is a
        `summit.core.genotype` BedFile or PgenFile, whose variants are numbered here from `first_variant`."""
        self.devices = tuple(devices)
        if not self.devices:
            raise ValueError("a block pipeline needs at least one device")
        self.genotypes, self.first_variant = ParallelReader(genotypes, reader_threads), int(first_variant)
        self.blocks = 0
        self._pools = [ThreadPoolExecutor(1, thread_name_prefix=f"summit-{name}") for name in self.devices]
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
        if not self._free:                                                # the first block: memory for every slot
            on = turn[:1] if every else range(len(self.devices))
            self._free = [future.result() for future in [self._buffer(i, stop - start) for i in on for _ in range(SLOTS)]]
        buffer = self._free.pop()
        if len(buffer) < stop - start:
            buffer = self._buffer(turn[0], stop - start).result()
        packed = buffer[: stop - start]
        self.genotypes.read_into(packed, self.first_variant + start)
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
        """At the end of a run: what the devices checked, as products verified and products that had to be computed
        again. Raises when the genotype file was modified during the run."""
        self.genotypes.require_unchanged()
        checks = [dict(worker.p.checks) for worker in self.workers]
        return {"devices": list(self.devices), "blocks": self.blocks,
                **{name: sum(check[name] for check in checks) for name in checks[0]}}

    def close(self) -> None:
        """Stop after the blocks being computed; those still waiting are dropped."""
        for pool in self._pools:
            pool.shutdown(wait=True, cancel_futures=True)
        self.genotypes.close()
        self._pending.clear()
        self._free.clear()
        self.workers = []

    def _buffer(self, device: int, variants: int):
        """Memory for one block, requested on the device's own thread: a GPU is only ever used from there."""
        return self._pools[device].submit(self.workers[device].p.host_buffer,
                                          (variants, self.genotypes.bytes_per_variant), np.uint8)

    def _collect(self) -> None:
        futures, buffer, then = self._pending.popleft()
        results = [future.result() for future in futures]
        if then is not None:
            then(*results)
        self._free.append(buffer)
