"""Block jackknife on the reference SNP axis (decision b, 18 December 2026).

Blocks are fixed once on the SNP axis of the LD reference, before any trait drops SNPs, so that every fit made with the
same reference shares the same blocks and replicates can be paired across fits. A block that loses SNPs for a trait keeps
its place with a smaller size, and an empty block is skipped.

The covariance is the size-weighted delete-one formula SUMMIT has always used: with M SNPs, block sizes m_b, the full
estimate theta and the estimate theta_(b) without block b, the pseudovalues are
p_b = (M theta - (M - m_b) theta_(b)) / m_b, the weights w_b = m_b / M, the center c is the w-weighted mean of the
pseudovalues, and the covariance is sum_b w_b^2 / (1 - w_b) (p_b - c)(p_b - c)'. The effective number of blocks is
1 / sum_b w_b^2. Intervals use Student t with n_eff - 1 degrees of freedom, which keeps coverage close to nominal when a
fit covers few blocks (section 9.8 of the design notes).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import stats

FEW_BLOCKS_WARNING = 50
FEW_BLOCKS_ADVICE = 20


@dataclass(frozen=True)
class Blocks:
    """Contiguous blocks of a SNP axis of length n_snps, given by their boundaries."""

    bounds: np.ndarray

    @classmethod
    def even(cls, n_snps: int, n_blocks: int) -> "Blocks":
        """floor(linspace(0, M, B + 1)): B blocks of near-equal size."""
        n_snps, n_blocks = int(n_snps), int(n_blocks)
        if n_blocks < 2:
            raise ValueError("at least two jackknife blocks are needed")
        if n_snps < n_blocks:
            raise ValueError(f"{n_snps} SNPs cannot form {n_blocks} blocks")
        return cls(np.floor(np.linspace(0, n_snps, n_blocks + 1)).astype(np.int64))

    @property
    def n_blocks(self) -> int:
        return int(self.bounds.size - 1)

    @property
    def n_snps(self) -> int:
        return int(self.bounds[-1])

    def labels(self) -> np.ndarray:
        """Block index of each SNP."""
        return np.repeat(np.arange(self.n_blocks), np.diff(self.bounds))

    def sizes(self, keep: np.ndarray | None = None) -> np.ndarray:
        """SNPs per block, counting only kept SNPs when a mask is given."""
        if keep is None:
            return np.diff(self.bounds).astype(np.float64)
        keep = np.asarray(keep, dtype=bool)
        if keep.size != self.n_snps:
            raise ValueError("the keep mask must cover the reference SNP axis")
        return np.add.reduceat(keep.astype(np.float64), self.bounds[:-1]) if self.n_snps else np.zeros(self.n_blocks)

    def to_dict(self) -> dict:
        return {"rule": "even", "n_snps": self.n_snps, "n_blocks": self.n_blocks}


@dataclass(frozen=True)
class JackknifeResult:
    estimate: np.ndarray       # full-data estimate (p,)
    covariance: np.ndarray     # (p, p)
    n_blocks_used: int
    n_eff: float

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.clip(np.diag(self.covariance), 0.0, None))

    @property
    def df(self) -> float:
        return max(self.n_eff - 1.0, 1.0)

    def interval(self, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
        half = stats.t.ppf(0.5 + level / 2.0, self.df) * self.se
        return self.estimate - half, self.estimate + half

    def p_value(self, null: np.ndarray | float = 0.0) -> np.ndarray:
        t = (self.estimate - null) / self.se
        return 2.0 * stats.t.sf(np.abs(t), self.df)

    def advice(self) -> str | None:
        """A warning when the fit covers few effective blocks, else None."""
        if self.n_eff < FEW_BLOCKS_ADVICE:
            return (f"the fit covers fewer than {FEW_BLOCKS_ADVICE} effective jackknife blocks ({self.n_eff:.1f}), so "
                    "its standard errors are unstable; fit it again with more blocks (--njack)")
        if self.n_eff < FEW_BLOCKS_WARNING:
            return (f"the fit covers {self.n_eff:.0f} effective jackknife blocks; intervals use t with "
                    f"{self.df:.0f} degrees of freedom")
        return None


def delete_one(full: np.ndarray, replicates: np.ndarray, sizes: np.ndarray) -> JackknifeResult:
    """Size-weighted delete-one jackknife of a vector estimate.

    ``full`` is (p,), ``replicates`` (B, p) are the estimates without each block, ``sizes`` (B,) the SNPs each block
    held in the fit. Blocks of size zero, or whose replicate is not finite, are left out and the weights renormalized.
    """
    full = np.atleast_1d(np.asarray(full, dtype=np.float64))
    replicates = np.asarray(replicates, dtype=np.float64)
    if replicates.ndim == 1:
        replicates = replicates[:, None]
    sizes = np.asarray(sizes, dtype=np.float64)
    if replicates.shape != (sizes.size, full.size):
        raise ValueError(f"replicates must be (blocks, parameters) = ({sizes.size}, {full.size})")
    total = float(sizes.sum())
    valid = (sizes > 0) & np.all(np.isfinite(replicates), axis=1)
    if valid.sum() < 2 or not np.all(np.isfinite(full)):
        nan = np.full((full.size, full.size), np.nan)
        return JackknifeResult(full, nan, int(valid.sum()), float("nan"))
    m = sizes[valid]
    weight = m / total
    pseudo = (total * full[None, :] - (total - m)[:, None] * replicates[valid]) / m[:, None]
    weight = weight / weight.sum()
    center = weight @ pseudo
    deviation = pseudo - center
    alpha = weight * weight / (1.0 - weight)
    covariance = (deviation * alpha[:, None]).T @ deviation
    n_eff = 1.0 / float(np.sum(weight * weight))
    return JackknifeResult(full, covariance, int(valid.sum()), n_eff)


def delete_one_se(full: np.ndarray, replicates: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Standard errors of ``delete_one``, element by element, for replicates of any shape.

    ``replicates`` is (B, ...), ``full`` the full-data estimate of shape (...), ``sizes`` (B,) the SNPs of each block.
    Blocks of size zero are left out; a non-finite replicate makes its element's SE non-finite (``delete_one`` instead
    leaves out the whole block). With equal sizes this is sqrt((B - 1) / B * sum_b (theta_b - mean)^2).
    """
    reps = np.asarray(replicates, dtype=np.float64)
    full = np.asarray(full, dtype=np.float64)
    sizes = np.asarray(sizes, dtype=np.float64).ravel()
    if reps.ndim < 1 or reps.shape[0] != sizes.size or full.shape != reps.shape[1:]:
        raise ValueError(f"replicates must be (blocks, ...) = ({sizes.size}, ...) and the full estimate (...)")
    keep = sizes > 0
    if keep.sum() < 2 or not np.all(np.isfinite(sizes)):
        return np.full(full.shape, np.nan)
    reps, m = reps[keep], sizes[keep]
    w = (m / m.sum()).reshape((-1,) + (1,) * (reps.ndim - 1))
    pseudo = (full[None] - (1.0 - w) * reps) / w
    center = np.sum(w * pseudo, axis=0)
    return np.sqrt(np.sum(w * w / (1.0 - w) * (pseudo - center) ** 2, axis=0))


def block_contributions(full: np.ndarray, replicates: np.ndarray, sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The parts of ``delete_one`` of each block, for replicates of shape (B, ...): the block's own estimate (the pseudovalue), and its
    contribution, whose squares and products over the blocks sum to the variances and covariances. Every block needs a positive size."""
    replicates = np.asarray(replicates, dtype=np.float64)
    w = (np.asarray(sizes, dtype=np.float64) / np.sum(sizes)).reshape((-1,) + (1,) * (replicates.ndim - 1))
    if not np.all(w > 0):
        raise ValueError("every block must have a positive size")
    own = (np.asarray(full, dtype=np.float64)[None] - (1.0 - w) * replicates) / w
    return own, w / np.sqrt(1.0 - w) * (own - np.sum(w * own, axis=0))


def weighted_block_sizes(weights: np.ndarray, block_index: np.ndarray, n_blocks: int) -> np.ndarray:
    """SNPs of each block that have weight in some annotation (SNPs x annotations).

    The other SNPs count in no sum of the fit, so deleting them deletes nothing. A block of size 0 leaves the jackknife.
    """
    sizes = np.bincount(np.asarray(block_index)[np.any(np.asarray(weights) > 0, axis=1)], minlength=n_blocks)
    if np.count_nonzero(sizes) < 2:
        raise ValueError("the jackknife needs at least two blocks that hold a SNP with weight")
    return sizes


def unequal(sizes) -> bool:
    """Whether the size-weighted jackknife differs from the equal-weight one for these block sizes.

    False when no sizes are given or the blocks hold the same number of SNPs up to one (an even split of n SNPs into B
    contiguous blocks), where callers keep the equal-weight formula (B - 1) / B sum_b (theta_b - mean)^2 that the
    weighted formula then equals up to rounding. True when a block is empty: the equal-weight formula would count its
    replicate, and the weighted one leaves it out.
    """
    if sizes is None:
        return False
    sizes = np.asarray(sizes, dtype=np.float64).ravel()
    return bool(sizes.size > 1 and (np.any(sizes == 0) or float(sizes.max() - sizes.min()) > 1.0))


def delete_one_covariance(full: np.ndarray, replicates: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Covariance of ``delete_one`` (symmetrized) over every block of positive size.

    For callers whose equal-weight formula used every replicate: a non-finite replicate makes the covariance non-finite
    instead of being left out with the weights renormalized, as ``delete_one`` does.
    """
    full = np.atleast_1d(np.asarray(full, dtype=np.float64)).ravel()
    replicates = np.asarray(replicates, dtype=np.float64).reshape(len(replicates), -1)
    sizes = np.asarray(sizes, dtype=np.float64).ravel()
    if replicates.shape != (sizes.size, full.size):
        raise ValueError(f"replicates must be (blocks, parameters) = ({sizes.size}, {full.size})")
    keep = sizes > 0
    if keep.sum() < 2 or not np.all(np.isfinite(sizes)):
        return np.full((full.size, full.size), np.nan)
    m = sizes[keep]
    weight = m / m.sum()
    pseudo = (full[None, :] - (1.0 - weight)[:, None] * replicates[keep]) / weight[:, None]
    deviation = pseudo - weight @ pseudo
    covariance = (deviation * (weight * weight / (1.0 - weight))[:, None]).T @ deviation
    return 0.5 * (covariance + covariance.T)


def delete_one_function(function: Callable[[np.ndarray], np.ndarray], full: np.ndarray, replicates: np.ndarray,
                        sizes: np.ndarray) -> JackknifeResult:
    """Jackknife of a function of the parameters, recomputed in every replicate."""
    value = np.atleast_1d(np.asarray(function(np.asarray(full)), dtype=np.float64))
    values = np.stack([np.atleast_1d(np.asarray(function(r), dtype=np.float64)) for r in np.asarray(replicates)])
    return delete_one(value, values, sizes)
