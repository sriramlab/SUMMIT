"""Sets of rare variants (a gene, a mask, a limit of the frequency) and their burdens: the number of minor alleles of the set
that each person has. A burden goes through the genotype pass of `summit sumstats` in the place of a variant."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from .. import gwascore
from ..core.carriers import Carriers
from ..core.tables import TableError
from ..gwas.engine import Decoded
from .sets import Genes


@dataclass
class Sets:
    """The sets with at least one carrier, gene by gene. Variants are positions in the list of a Carriers."""
    table: pd.DataFrame              # GENE CHR POS MASK MAX_AF VARIANTS SINGLETONS CARRIERS ALLELES
    gene: np.ndarray                 # position of the set's gene
    gene_ptr: np.ndarray             # gene g has the variants gene_variant[gene_ptr[g]: gene_ptr[g + 1]] with carriers
    gene_variant: np.ndarray
    gene_label: np.ndarray           # their classes
    gene_row: np.ndarray             # and the sets gene_row[g] to gene_row[g + 1]
    row_ptr: np.ndarray              # set r has the variants row_local[row_ptr[r]: row_ptr[r + 1]] of its gene
    row_local: np.ndarray
    kind: np.ndarray                 # of each set: its mask and limit, a position in `kinds`
    kinds: list

    def __len__(self) -> int:
        return len(self.gene)

    def variants(self) -> np.ndarray:
        """The variants of the sets, those of set r from row_ptr[r] to row_ptr[r + 1]."""
        return self.gene_variant[np.repeat(self.gene_ptr[self.gene], np.diff(self.row_ptr)) + self.row_local]


def make_sets(genes: Genes, masks: dict[str, tuple[str, ...]], limits, carriers: Carriers) -> Sets:
    """`carriers.variants` are the distinct variants of `genes`, in increasing order."""
    where = np.searchsorted(carriers.variants, genes.variant)
    held = np.diff(carriers.ptr)[where] > 0
    gene = np.repeat(np.arange(len(genes.name)), np.diff(genes.ptr))[held]
    where, label = where[held], genes.label[held]
    G = len(genes.name)
    gene_ptr = np.r_[0, np.cumsum(np.bincount(gene, minlength=G))].astype(np.int64)
    local = np.arange(len(where)) - gene_ptr[gene]
    frequency = carriers.frequency[where]
    names, limits = list(masks), [float(x) for x in limits]
    kinds = [(m, limit) for m in range(len(names)) for limit in limits]
    key, member = [], []
    for k, (m, limit) in enumerate(kinds):
        chosen = np.flatnonzero(np.isin(label, [genes.classes.index(c) for c in masks[names[m]]]) & (frequency <= limit))
        key.append(gene[chosen] * len(kinds) + k)
        member.append(chosen)
    key, member = np.concatenate(key), np.concatenate(member)
    if not key.size:
        raise TableError("no variant of the masks has carriers below the largest frequency of --max-af")
    order = np.lexsort((member, key))
    key, member = key[order], member[order]
    present, sizes = np.unique(key, return_counts=True)
    row_gene, kind = present // len(kinds), present % len(kinds)
    row_ptr = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    at = np.repeat(np.arange(len(present)), sizes)
    table = pd.DataFrame({
        "GENE": genes.name[row_gene], "CHR": genes.chromosome[row_gene], "POS": genes.position[row_gene],
        "MASK": np.array([names[m] for m, _ in kinds], dtype=object)[kind], "MAX_AF": np.array([x for _, x in kinds])[kind],
        "VARIANTS": sizes, "SINGLETONS": np.bincount(at, carriers.minor[where[member]] == 1, len(present)).astype(np.int64),
        "ALLELES": np.bincount(at, carriers.minor[where[member]], len(present)).astype(np.int64)})
    return Sets(table, row_gene, gene_ptr, where.astype(np.int32), label,
                np.r_[0, np.cumsum(np.bincount(row_gene, minlength=G))].astype(np.int64), row_ptr,
                local[member].astype(np.int32), kind, [(names[m], limit) for m, limit in kinds])


def burdens(sets: Sets, carriers: Carriers, n: int) -> sparse.csr_matrix:
    """Sets x people: the minor alleles of each set that each person has."""
    variant = sets.variants()
    member = sparse.csr_matrix((np.ones(variant.size, np.int32), variant, sets.row_ptr), shape=(len(sets), len(carriers.variants)))
    copies = sparse.csr_matrix((carriers.copies.astype(np.int32), carriers.people, carriers.ptr),
                               shape=(len(carriers.variants), n))
    out = (member @ copies).tocsr()
    out.sort_indices()
    if out.data.max(initial=0) > 255:
        raise TableError("a person has more than 255 minor alleles of one set; lower --max-af")
    return out


class BurdenBlocks:
    """The burdens as blocks of the genotype pass (summit.gwas.engine.run)."""

    def __init__(self, setup, burden: sparse.csr_matrix, threads: int = 1) -> None:
        self.has = np.ascontiguousarray(setup.obs.astype(np.float64))
        self.burden, self.n, self.threads = burden, setup.n, threads

    def __call__(self, start: int, stop: int, timing: dict) -> Decoded:
        x, rows = self.burden[start:stop], stop - start
        return Decoded(None, np.zeros(rows, bool), np.asarray(x.sum(axis=1)).ravel() / self.n, np.ones(rows, bool),
                       np.empty((0, self.n), np.float32), np.full(rows, -1, np.int32), x.indptr.astype(np.int64),
                       x.indices.astype(np.int32), x.data.astype(np.uint8), np.zeros(rows + 1, np.int64), np.empty(0, np.int32))

    def sums(self, block: Decoded):
        rows, everyone = len(block.flip), np.array([0, self.n], np.int32)
        alleles, squares = (np.zeros((rows, 1, self.has.shape[1])) for _ in range(2))
        for squared, out in ((False, alleles), (True, squares)):
            gwascore.csr_product(block.car_ptr, block.car_idx, block.car_val, squared, self.has, everyone, out, 1024, self.threads)
        called = np.broadcast_to(self.has.sum(axis=0), alleles[:, 0].shape)
        return called, alleles[:, 0], squares[:, 0], alleles[:, 0], np.zeros_like(alleles[:, 0])

    def close(self) -> None:
        """Nothing is open."""
