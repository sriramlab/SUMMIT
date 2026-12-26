"""The person side of the predictor's fit: residuals of T traits and of Q probe vectors, one column each, and their products
with blocks of standardized genotypes.

`Residuals` runs on any device with the exact products of summit.core.products. `HostResiduals` does the same in single
precision with a kernel made for it, several times faster on a CPU.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .. import gwldcore
from ..core.products import STANDARD, Block, Products


class Residuals:
    """e = [y - X b - Z a, w - X b_w - Z a_w] for traits y (people x T) and probes w (people x Q: a first of each trait, then a
    second of each, ...; 0 for people without the trait). `start` is e at b = b_w = 0."""

    def __init__(self, products: Products, start: np.ndarray, probes: np.ndarray, design: np.ndarray, gram_skip: int) -> None:
        self.products, self.gram_skip, xp = products, int(gram_skip), products.xp
        self.C, self.T = start.shape[1], start.shape[1] - probes.shape[1]
        self.probe = xp.asarray(probes, dtype=xp.float32)
        self.seen = xp.asarray(np.concatenate([probes[:, : self.T], probes], axis=1) != 0)
        self.design = xp.asarray(design, dtype=xp.float32)
        self.e = xp.asarray(np.array(start, dtype=np.float32, order="C"))
        self.predicted = xp.zeros((products.n, self.T), dtype=xp.float32)

    def block(self, codes: np.ndarray, known: Block | None = None) -> Block:
        """A block from its PLINK bytes. `known`: the same block from an earlier pass, whose counts are not made again."""
        if known is None:
            return self.products.block(codes)
        return replace(known, packed=self.products.codes(codes))

    def gram(self, block: Block) -> np.ndarray:
        return self.products.to_host(self.products.gram(block)).astype(np.float32)

    def scores(self, block: Block, columns: np.ndarray | None = None) -> np.ndarray:
        """X'[e, columns], variants x columns of both."""
        p, xp = self.products, self.products.xp
        columns = self.e if columns is None else xp.concatenate([self.e, xp.asarray(columns, dtype=xp.float32)], axis=1)
        return np.ascontiguousarray(p.to_host(next(p.transpose(block, p.columns(columns, digits=STANDARD)))[0]).T)

    def zeros(self, columns: int):
        """People x columns, for add_product."""
        return self.products.xp.zeros((self.products.n, columns), dtype=np.float32)

    def add_product(self, block: Block, coefficients: np.ndarray, out) -> None:
        """Add X coefficients to `out` (from zeros), whatever the residuals are."""
        out += self.products.forward(block, coefficients.T).T.astype(out.dtype)

    def advance(self, block: Block, change: np.ndarray, shift: np.ndarray, own: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Take X change + Z shift out of the residuals. Adds X change to `predicted` and w'X change_w to `own`, and returns
        Z'e and |e|^2 of the traits."""
        p, xp, T = self.products, self.products.xp, self.T
        moved = p.forward(block, change.T).T
        self.predicted += moved[:, :T].astype(xp.float32)
        own += p.to_host((self.probe * moved[:, T:]).sum(axis=0))
        self.e -= ((moved + self.design @ xp.asarray(shift, dtype=xp.float32)) * self.seen).astype(xp.float32)
        return p.to_host((self.design.T @ self.e).astype(xp.float64)), p.to_host(xp.square(self.e[:, :T], dtype=xp.float64).sum(axis=0))

    def take_predicted(self) -> np.ndarray:
        """X times the changes since the last call, people x T."""
        out = np.array(self.products.to_host(self.predicted))
        self.predicted[...] = 0.0
        return out

    def probes(self, people: np.ndarray) -> np.ndarray:
        """The residuals of the probes, for some of the people."""
        return np.array(self.products.to_host(self.e[self.products.xp.asarray(people)][:, self.T:]))

    def host(self) -> np.ndarray:
        """The residuals of the traits."""
        return np.array(self.products.to_host(self.e[:, : self.T]))


class HostResiduals(Residuals):
    def block(self, codes: np.ndarray, known: Block | None = None) -> Block:
        if known is not None and self.products.whole:                     # the bytes of the file are the codes of everyone
            return replace(known, packed=np.ascontiguousarray(codes))
        return super().block(codes, known)

    @staticmethod
    def _of(block: Block) -> tuple:
        """The kernel's view of a block. A variant without variation gets the scale 0."""
        return block.packed, block.mean, np.where(block.varies, block.inverse_sd, 0.0)

    def gram(self, block: Block) -> np.ndarray:
        out = np.empty((block.width, block.width), np.float32)
        gwldcore.wg_gram(*self._of(block), self.products.n, self.gram_skip, out)
        return out

    def scores(self, block: Block, columns: np.ndarray | None = None) -> np.ndarray:
        columns = self.e if columns is None else np.concatenate([self.e, columns], axis=1, dtype=np.float32)
        out = np.empty((block.width, columns.shape[1]))
        gwldcore.wg_scores(*self._of(block), columns, out)
        return out

    def add_product(self, block: Block, coefficients: np.ndarray, out: np.ndarray) -> None:
        gwldcore.wg_forward(*self._of(block), np.ascontiguousarray(coefficients, dtype=np.float32), out)

    def advance(self, block: Block, change: np.ndarray, shift: np.ndarray, own: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cross, squares = np.empty((self.design.shape[1], self.C)), np.empty(self.T)
        gwldcore.wg_advance(*self._of(block), np.ascontiguousarray(change, dtype=np.float32), self.design,
                            np.ascontiguousarray(shift, dtype=np.float32), self.probe, self.e, self.predicted, own, cross, squares)
        return cross, squares


def open_residuals(products: Products, start, probes, design, gram_people: int) -> Residuals:
    kind = HostResiduals if products.device == "cpu" else Residuals
    return kind(products, start, probes, design, max(1, round(products.n / max(1, gram_people))))
