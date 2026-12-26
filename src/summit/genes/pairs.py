"""Pairs of carriers. Two people who carry different rare variants of one gene resemble each other in a trait as far as the
variants act on it in the same direction. The mean product of their residuals estimates the square of the mean effect of the
set, free of everything that a person contributes alone (the variance of the trait among carriers) and of what the carriers of
one variant share besides it (the haplotype on which it arose, distant relatives).

With residuals r = P y, P the projection off the covariates, b_i the alleles of the set that person i has and an effect m per allele,

    E[sum b_i b_i' r_i r_i'] = m^2 sum b_i (Pb)_i b_i' (Pb)_i' + s2 sum b_i b_i' P_ii',

over the ordered pairs (i, i') of two people without a variant of the gene in common. The compiled code forms the three sums.
Relatives resemble each other for other reasons than this gene, and the pairs that --pairs lists are taken out of the sums."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .. import gwascore
from ..core.carriers import Carriers
from ..gwas.run import overlap_covariance
from ..gwas.setup import missing_patterns
from .burden import Sets

TRAITS = 256                        # per call of the compiled code
MATRIX = 100                        # traits up to which their covariances are formed too
GENES = 25                          # neighbouring genes in a block of the jackknife
CALL = 20                           # blocks per call of the compiled code
LEAST = 0.02                        # of the squared variation of a burden: with less in pairs, one variant has over 99% of it


def apart(coefficient, variation) -> np.ndarray:
    """Whether the pairs of a set say something about its effect: not when (nearly) everyone has the same variant."""
    return np.asarray(coefficient) > LEAST * np.asarray(variation) ** 2


@dataclass
class Designs:
    """The people of a trait with their covariates make a design, which traits can share."""
    observed: np.ndarray            # people x designs
    inverse: np.ndarray             # of the covariates' cross products: designs x covariates x covariates
    design: np.ndarray              # of each trait
    residual: np.ndarray            # variance of each trait after its covariates


def designs_of(setup) -> Designs:
    first, design = missing_patterns(setup.obs)
    kept = setup.colmask[first].astype(float)                                 # covariates left out for a trait take no part
    return Designs(np.ascontiguousarray(setup.obs[:, first].astype(np.uint8)),
                   np.ascontiguousarray(setup.Hinv[first] * kept[:, :, None] * kept[:, None, :]), design,
                   setup.yPy / (setup.n_trait - np.array([d.design_rank for d in setup.designs])))


@dataclass
class Pairs:
    """Sums of the sets (rows), and the share of the variance (or the covariance) of the traits that the burdens explain, summed
    over the genes of a block."""
    products: np.ndarray            # sets x traits, in units of the residual variance, less what the covariates induce
    coefficient: np.ndarray         # sets x designs: of the squared effect
    variation: np.ndarray           # sets x designs: b'Pb
    explained: np.ndarray           # kinds of sets x blocks x pairs of traits (the upper triangle, row by row), or x traits
    genes: np.ndarray               # genes of each block that have sets


def listed_carriers(sets: Sets, burden, carriers: Carriers, relatives) -> tuple[np.ndarray, ...]:
    """The listed pairs that are in the sums of a set: both carry its minor alleles, and no variant of the gene in common. Returns
    the set, the two people and the product of their alleles, by set."""
    people, a, b = burden.shape[1], relatives.first, relatives.second
    entries = np.repeat(np.arange(len(sets.gene_ptr) - 1), np.diff(sets.gene_ptr))
    has = sparse.csr_matrix((np.ones(len(carriers.people), np.int32), carriers.people, carriers.ptr), shape=(len(carriers.ptr) - 1, people))
    in_gene = sparse.csr_matrix((np.ones(entries.size, np.int32), (entries, sets.gene_variant)), shape=(len(sets.gene_ptr) - 1, has.shape[0]))
    both = lambda matrix: (lambda t: t[a].multiply(t[b]).tocsr())(matrix.T.tocsr())      # pairs x rows of the matrix
    shared = both(has) @ in_gene.T.tocsr()                                # pairs x genes: variants that both have
    shared.data[:] = 1
    alleles = both(burden.astype(np.int64)).tocoo()
    pair, row, product = alleles.row, alleles.col, alleles.data
    G = shared.shape[1]
    together = np.isin(pair * np.int64(G) + sets.gene[row], shared.tocoo().row * np.int64(G) + shared.tocoo().col)
    pair, row, product = pair[~together], row[~together], product[~together]
    order = np.argsort(row, kind="stable")
    return row[order], a[pair[order]], b[pair[order]], product[order].astype(float)


def pair_sums(setup, sets: Sets, burden, carriers: Carriers, designs: Designs, threads: int, relatives=None) -> Pairs:
    """`burden` is the matrix of summit.genes.burden.burdens, and `relatives` the listed pairs among the people analysed."""
    observed, inverse, design, residual = designs.observed, designs.inverse, designs.design, designs.residual
    T, D, share = setup.P, observed.shape[1], observed.mean(axis=0)
    basis, scaled = np.linalg.qr(setup.Z)[0], np.ascontiguousarray(setup.Ytilde / np.sqrt(residual))
    leverage = np.column_stack([np.einsum("ij,ij->i", setup.Z @ h, setup.Z) * o for h, o in zip(inverse, observed.T)])
    squares = burden.power(2)
    alone, alone_all = squares @ leverage, squares @ (basis ** 2).sum(axis=1)    # what each person contributes to the hat sums
    cross = T <= MATRIX
    first, second = np.triu_indices(T) if cross else (np.arange(T), np.arange(T))
    itself = np.flatnonzero(first == second)
    # the correlation of the residuals of two traits in one person, which the covariates pass on to two people
    shared = overlap_covariance(setup)[0][first, second]
    df = np.array([d.n - d.design_rank for d in setup.designs], float)
    G = len(sets.gene_ptr) - 1
    blocks = -(-G // GENES)
    listed = None
    if relatives is not None and relatives.pairs:
        listed = listed_carriers(sets, burden, carriers, relatives)
        toward = np.stack([(burden @ (setup.Z * o[:, None])) @ h for h, o in zip(inverse, observed.T)])      # designs x sets x covariates
    out = Pairs(np.empty((len(sets), T)), np.empty((len(sets), D)), np.empty((len(sets), D)),
                np.zeros((len(sets.kinds), blocks, first.size)), np.bincount(np.unique(sets.gene) // GENES, minlength=blocks))
    for start in range(0, G, CALL * GENES):
        stop = min(start + CALL * GENES, G)
        rows, entries = slice(sets.gene_row[start], sets.gene_row[stop]), slice(sets.gene_ptr[start], sets.gene_ptr[stop])
        count = rows.stop - rows.start
        if not count:
            continue
        variants = sets.gene_variant[entries]
        low, high = int(variants.min()), int(variants.max()) + 1
        held = slice(carriers.ptr[low], carriers.ptr[high])
        members = slice(sets.row_ptr[rows.start], sets.row_ptr[rows.stop])
        products = np.empty((count, first.size))
        coefficient, hat, variation = (np.empty((count, D)) for _ in range(3))
        hat_shared = np.empty((count, 1))
        parts = [np.arange(T)] if cross else np.split(np.arange(T), np.arange(TRAITS, T, TRAITS))
        for traits in parts:
            sums = products if cross else np.empty((count, traits.size))
            gwascore.gene_pairs(
                carriers.ptr[low:high + 1] - carriers.ptr[low], carriers.people[held], carriers.copies[held],
                sets.gene_ptr[start:stop + 1] - entries.start, variants - low, sets.gene_row[start:stop + 1] - rows.start,
                sets.row_ptr[rows.start:rows.stop + 1] - members.start, sets.row_local[members],
                scaled if cross else np.ascontiguousarray(scaled[:, traits]), observed, setup.Z, inverse, basis, sums, coefficient,
                hat, hat_shared, variation, cross, threads)
            if not cross:
                products[:, traits] = sums
        if listed is not None:
            held = slice(*np.searchsorted(listed[0], (rows.start, rows.stop)))
            row, i, j, alleles = (part[held] for part in listed)
            into = sparse.csr_matrix((alleles, (row - rows.start, np.arange(row.size))), shape=(count, row.size))
            products -= into @ (scaled[np.ix_(i, first)] * scaled[np.ix_(j, second)] + scaled[np.ix_(i, second)] * scaled[np.ix_(j, first)])
            for d in range(D):
                both = observed[i, d] * observed[j, d] * 2.0
                fitted = [np.einsum("ek,ek->e", setup.Z[side], toward[d, row]) for side in (i, j)]
                own = [np.asarray(burden[row, side]).ravel() - f for side, f in zip((i, j), fitted)]
                coefficient[:, d] -= into @ (both * own[0] * own[1])
                hat[:, d] -= into @ (both * np.einsum("ek,kl,el->e", setup.Z[i], inverse[d], setup.Z[j]))
        # one person, exactly, and two people who share a variant, at the mean of the design, are left out here too
        hat -= alone[rows] + (hat_shared - alone_all[rows, None]) * share
        products += shared * 0.5 * (hat[:, design[first]] + hat[:, design[second]])
        out.products[rows], out.coefficient[rows], out.variation[rows] = products[:, itself], coefficient, variation
        use = apart(coefficient, variation)
        weight = np.sqrt(np.where(use, variation / np.where(use, coefficient, 1.0), 0.0))
        products *= weight[:, design[first]]
        products *= weight[:, design[second]] / np.sqrt(df[first] * df[second])
        np.add.at(out.explained, (sets.kind[rows], sets.gene[rows] // GENES), products)
    return out
