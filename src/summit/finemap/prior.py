"""What the genome-wide heritability of a trait says about each variant of a region.

`summit fit --annot ... --write-jack` estimates the per-variant effect variance tau_k of every SNP class, and keeps the
estimates without each jackknife block. A variant with annotation row A_j has the predicted variance h_j = sum_k A_jk tau_k.

- The estimates used for a region leave out the blocks that hold it, so that the region's own signal does not feed its prior.
- The enrichment h_j / h_mean is shrunk towards 1 by v / (v + se_j^2), with v the variance of the true enrichments over
  the genome (moments: the variance of the estimates minus their mean squared standard error), and is at least FLOOR.
- A variant that the annotation does not list is as likely as the average one to carry a large effect. The heritability of
  the listed variants already accounts for its small effects, so that its own background variance is the smallest.

The prior probability that a variant carries one of the large effects is proportional to its enrichment (the prior of
PolyFun, Weissbrod et al. 2020, Nat Genet 52:1355). The enrichment belongs on the probability and not on the size of the
effect: a larger prior variance barely favours a variant whose association is strong.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import utils
from ..core.jackknife import delete_one

FLOOR = 0.05                                         # smallest enrichment


class PriorError(ValueError):
    """The heritability fit cannot give a prior for this region."""


@dataclass
class VariantPrior:
    enrichment: np.ndarray                           # of each variant of the region: predicted variance / genome mean
    background: np.ndarray                           # the same, for the variance of its small effect
    mean_variance: float                             # genome mean of the predicted variance, in phenotype variances
    spread: float                                    # variance of the true enrichments over the genome
    unknown: int                                     # variants absent from the annotation
    blocks: int                                      # jackknife blocks left out
    trait: str
    h2: float


def variant_prior(dump: str, annotation: str | None, names: np.ndarray, *, log=None) -> VariantPrior:
    """The prior of the variants `names` from OUT.TRAIT.jack and the annotation file of its LD scores (which may be left
    out when the fit has one SNP class)."""
    from ..inference.model_file import h2_model
    model = h2_model(dump)
    classes = [i for i, name in enumerate(model.parameters) if name.startswith("sigma_g_")]
    h2 = float(model.estimate[model.index("total_h2")])
    if not h2 > 0:
        raise PriorError(f"{dump}: the heritability is {h2:.3g}; a prior needs a positive estimate")
    if annotation is None:
        if len(classes) > 1:
            raise PriorError(f"{dump} has {len(classes)} SNP classes; give the --annot file of its LD scores")
        if not model.sample.get("n_snps"):
            raise PriorError(f"{dump}: its log does not give the number of SNPs of the fit; give the --annot file")
        return VariantPrior(np.ones(len(names)), np.ones(len(names)), h2 / model.sample["n_snps"], 0.0, 0, 0, _trait(model), h2)
    A, position, annotation_rows = _annotation(annotation, len(classes), names)
    known = position >= 0
    if not known.any():
        raise PriorError(f"none of the region's variants is in {annotation}")

    # Class totals of the fit's SNPs, over the genome and in each block. The annotation can list SNPs that the fit lacks, so
    # a block's total is its number of SNPs in the fit times the mean of the annotation's SNPs between its ends.
    m, sizes = float(model.sample.get("n_snps", len(A))), np.asarray(model.blocks.get("sizes") or (), dtype=np.float64)
    starts, left_out = _block_starts(dump, annotation_rows, sizes, model, len(A)), np.zeros(0, dtype=np.int64)
    if starts is None:
        mass = A.sum(axis=0) * (m / len(A))
        block_mass = mass * np.asarray(model.block_weights)[:, None]
        if log:
            log.warn(f"prior: {dump} does not say which SNPs its blocks hold, so the region's own signal is part of its prior")
    else:
        block_mass = np.add.reduceat(A, starts, axis=0) * (sizes / np.diff(np.append(starts, len(A))))[:, None]
        mass = block_mass.sum(axis=0)
        left_out = np.arange(*(np.searchsorted(starts, [position[known].min(), position[known].max()], side="right")
                               + [-1, 0]))
    with np.errstate(divide="ignore", invalid="ignore"):
        full = model.estimate[classes] / mass
        without = model.replicates[:, classes] / (mass - block_mass)
    usable = np.isfinite(full) & np.isfinite(without).all(axis=0)
    if not usable.any():
        raise PriorError(f"{dump}: no SNP class has finite estimates in every jackknife block")
    full, without = np.where(usable, full, 0.0), np.where(usable, without, 0.0)
    average = h2 / m
    covariance = np.atleast_2d(delete_one(full, without, model.block_weights).covariance) / average ** 2
    error = np.concatenate([np.einsum("ij,jk,ik->i", part, covariance, part) for part in np.array_split(A, len(A) // 65536 + 1)])
    spread = max(0.0, float(np.var(A @ full / average) - error.mean()))
    local = full + (without[left_out] - full).sum(axis=0)            # the first-order estimate without several blocks
    found = position[known]
    weight = spread / (spread + error[found]) if spread > 0 else np.zeros(found.size)
    enrichment, background = np.ones(len(names)), np.full(len(names), FLOOR)
    enrichment[known] = background[known] = np.maximum(1.0 + weight * (A[found] @ local / average - 1.0), FLOOR)
    return VariantPrior(enrichment, background, average, spread, int((~known).sum()), left_out.size, _trait(model), h2)


def _trait(model) -> str:
    return str(model.traits[0]) if model.traits else ""


def _annotation(path: str, classes: int, names: np.ndarray):
    """(annotation values, SNPs x classes; row of each name, -1 when absent; the function that finds rows)."""
    header = utils._read_csv_maybe_chr_split(path, sep=r"\s+", nrows=0)
    _, columns = utils._split_snp_metadata(header.columns, source=path, required=("SNP",))
    if len(columns) != classes:
        raise PriorError(f"{path} has {len(columns)} SNP classes and the heritability fit {classes}")
    table = utils._read_csv_maybe_chr_split(path, sep=r"\s+", usecols=["SNP", *columns], dtype={"SNP": str})
    rows = np.arange(len(table))
    first = ~table.SNP.duplicated().to_numpy()
    index = pd.Index(table.SNP.to_numpy()[first])

    def find(wanted):
        at = index.get_indexer(np.asarray(wanted, dtype=object))
        return np.where(at >= 0, rows[first][at], -1)
    return table[columns].to_numpy(np.float64), find(names), find


def _block_starts(dump: str, rows_of, sizes: np.ndarray, model, count: int) -> np.ndarray | None:
    """Row of the annotation where each jackknife block starts: from the log of the fit, or, for a log that does not list
    them, as if the SNPs of the fit were spread evenly over the annotation."""
    from ..inference.model_file import h2_block_starts
    if sizes.size != model.n_blocks or "contiguous" not in str(model.blocks.get("rule")):
        return None
    first = h2_block_starts(dump)
    if first is not None and len(first) == sizes.size:
        starts = rows_of(first)
        if starts.min() < 0:
            raise PriorError(f"SNPs of the fit {dump} are missing from the annotation file")
    else:
        starts = np.rint((np.cumsum(sizes) - sizes) / sizes.sum() * count).astype(np.int64)
    starts[0] = 0
    return starts if (np.diff(np.append(starts, count)) > 0).all() else None
