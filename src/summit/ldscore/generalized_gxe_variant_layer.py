"""The variant layer of a SUMMIT-GxE aggregate reference: dropping target SNPs without the per-SNP panel.

An aggregate reference keeps, for each jackknife block b, the sum S_b of the per-SNP rows X_j (P x C: target context
pairs against source components) weighted by the SNPs' annotations. A study that lacks some target SNPs needs the
sums over the SNPs it has. The variant layer stores enough per SNP to subtract the rows of the SNPs it drops:

- per SNP j and source annotation l, the different-person intercept LD score ell_jl: the entry of X_j for the target
  pair (0,0) and the source pair (0,0) of annotation l, minus its same-person share (float32);
- per SNP and annotation k with A_jk > 0, a stratum: the SNPs of one chromosome in annotation k, split by minor allele
  frequency into strata of about equal size (uint8; 255 where A_jk = 0), with the frequency edges;
- per chromosome, annotation and stratum, ratio exposure matrices Xi (K x P x P, float32): the stratum's
  different-person row sum over the source pairs of annotation l, divided by the stratum's summed intercept LD scores
  (Xi[l][0, 0] = 1). Where those LD scores nearly cancel (|sum w ell| < RATIO_CONDITIONING sum w |ell|, as between SNP
  classes with little LD), the sum less the SNPs' own intercept entries is divided by the stratum's annotation weight
  instead and apportioned by weight (flag ``variant_layer_by_weight``);
- each SNP's annotation weights, identifiers (ID, chromosome, position, alleles).

The row of SNP j in annotation k is approximated by F_j = A_jk (ell_j (x) Xi_stratum + D_k) (where a stratum is
apportioned by weight, ell_jl enters only the intercept entry and 1 multiplies the rest), where D_k is the
same-person part per unit of annotation weight. Summed over a stratum, F_j gives the stratum's total exactly (to
float32 rounding). The kept block sums are S_b minus the estimated rows of the dropped SNPs of block b, with F_j as a
control variate around the block's own mean row (:func:`calibrated_removal`): the error is the dropped SNPs'
residuals X_j - F_j less their block mean, and an annotation of a block that loses all its SNPs gets exactly zero
rows. The source SNPs (the LD reference) are unchanged, as in LDSC: heritability is defined
over the reference SNPs, and only the SNPs whose statistics enter the fit change.

A restricted reference keeps its jackknife blocks; a block that loses SNPs has a smaller size and an empty block
leaves the jackknife. Blocks can also be merged, exactly, into runs of whole blocks or into chromosomes.
"""

from __future__ import annotations

import warnings
from typing import Any, Mapping, Sequence

import numpy as np

from summit.context.masses import annotation_masses, group_annotation_masses
from summit.context.oracle import target_source_gram
from summit.context.spec import array_sha256
from summit.logger import SummitWarning

VARIANT_LAYER_SCHEMA = "summit.generalized_gxe.variant_layer.v1"
TARGET_RESTRICTION_SCHEMA = "summit.generalized_gxe.target_restriction.v1"
BLOCK_MERGE_SCHEMA = "summit.generalized_gxe.block_merge.v1"
NO_STRATUM = 255
"""Stratum code of a SNP in an annotation where its weight is zero."""
RATIO_CONDITIONING = 0.5
"""Smallest |sum w ell| / sum w |ell| of a stratum's LD scores for which its rows are apportioned by LD score.

Below it (LD scores that nearly cancel, for example across SNP classes with little LD between them) the ratio would
amplify each SNP's noise, and the stratum's rows are apportioned by annotation weight instead."""

MISSING_LAYER_MESSAGE = (
    "this reference has no variant layer, which dropping target SNPs and merging blocks into chromosomes need; "
    "rebuild it with this version of SUMMIT (run_reference keeps the layer unless variant_layer=False)"
)

LAYER_ARRAY_DTYPES: dict[str, np.dtype | str] = {
    "variant_layer_ldscores": np.dtype("<f4"),
    "variant_layer_stratum": np.dtype("u1"),
    "variant_layer_ratio": np.dtype("<f4"),
    "variant_layer_edges": np.dtype("<f8"),
    "variant_layer_partition": np.dtype("<u2"),
    "variant_layer_position": np.dtype("<i8"),
    "variant_layer_ids": "S",
    "variant_layer_alleles": "S",
    "variant_layer_by_weight": np.dtype("u1"),
}
"""The layer's arrays and their storage types ("S": byte strings of any width)."""

TARGET_MASK_DTYPE = np.dtype("u1")


class TargetRestrictionNote(SummitWarning):
    """A target-SNP restriction emptied jackknife blocks, which leave the jackknife."""


SAME_PERSON_SHARE = "annotation_weighted_unit_share_v1"
"""Layer record label: the per-SNP scores are net of the mass share of the same-person matrix D."""
PROJECTED_SHARE = "annotation_weighted_unit_share_with_projection_v2"
"""Layer record label: net of the mass share of D + kron(1, H), H the reference's projection term."""


def unit_same_person_share(
    same_person: np.ndarray,
    source_masses: np.ndarray,
    residual_rank: int,
    pair_count: int,
    projection_cross: np.ndarray | None = None,
) -> np.ndarray:
    """LD-free part of the rows of one unit of annotation weight, in block-numerator units (K x P x C).

    ``same_person`` is the reference's mass-normalized matrix D, so a SNP of annotation k with weight 1 carries
    ``D[(k, t), (l, t')] M_l / r^2`` with M the full source masses and r the residual rank. ``projection_cross``
    (P x P), the reference's projection term H (summit.context.spec.ContextProjectionMoments), adds the
    different-person part that does not come from LD, ``H[t, t'] M_l / r^2`` for every annotation pair.
    """
    same = np.asarray(same_person, dtype=np.float64)
    masses = np.asarray(source_masses, dtype=np.float64)
    k = masses.size
    c = k * int(pair_count)
    if same.shape != (c, c):
        raise ValueError("same-person matrix and masses disagree")
    if projection_cross is not None:
        cross = np.asarray(projection_cross, dtype=np.float64)
        if cross.shape != (int(pair_count),) * 2:
            raise ValueError("projection term and pair count disagree")
        same = same + np.kron(np.ones((k, k)), cross)
    columns = np.repeat(masses, int(pair_count))
    return (same * columns[None, :] / float(residual_rank) ** 2).reshape(k, int(pair_count), c)


def _weight_shares(annotations: np.ndarray) -> np.ndarray:
    weights = np.asarray(annotations, dtype=np.float64)
    totals = np.sum(weights, axis=1, keepdims=True)
    return np.divide(weights, totals, out=np.zeros_like(weights), where=totals > 0.0)


def _class_ldscores(
    ldscores: np.ndarray, shares: np.ndarray, unit_intercepts: np.ndarray, annotation: int
) -> np.ndarray:
    """Intercept LD scores of SNPs in one annotation, net of that annotation's same-person share.

    ell_jl is net of the SNP's weight-averaged share sum_k w_jk u_kl; for annotation k the row of A_jk L_j carries the
    share u_kl, so ell^(k)_jl = ell_jl + sum_k w_jk u_kl - u_kl (equal to ell_jl for a SNP in one annotation).
    """
    return (
        np.asarray(ldscores, dtype=np.float64)
        + shares @ unit_intercepts
        - unit_intercepts[annotation][None, :]
    )


def _byte_strings(values: Sequence[Any], name: str) -> np.ndarray:
    encoded = [str(value).encode("utf-8") for value in values]
    if any(not value for value in encoded):
        raise ValueError(f"variant {name} must be nonempty")
    return np.array(encoded, dtype=np.bytes_)


def partition_ids_of(chromosomes: Sequence[Any]) -> tuple[np.ndarray, tuple[str, ...]]:
    """Partition (chromosome) of each SNP, numbered in order of first appearance, and the partition labels."""
    labels: dict[str, int] = {}
    ids = np.empty(len(chromosomes), dtype=np.int64)
    for index, value in enumerate(chromosomes):
        ids[index] = labels.setdefault(str(value), len(labels))
    if len(labels) > np.iinfo(np.uint16).max:
        raise ValueError("the variant layer allows at most 65,535 chromosomes")
    return ids, tuple(labels)


def build_variant_layer(
    *,
    intercepts: np.ndarray,
    strata: np.ndarray,
    edges: np.ndarray,
    stratum_sums: np.ndarray,
    partition_ids: np.ndarray,
    annotations: np.ndarray,
    same_person: np.ndarray,
    masses: np.ndarray,
    residual_rank: int,
    pair_count: int,
    identifiers: Mapping[str, Sequence[Any]],
    projection_cross: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    """Layer arrays, manifest record and diagnostics from the native run's layer outputs.

    With the reference's projection term ``projection_cross`` the per-SNP scores and the stratum ratios are net of
    the mass share of D + kron(1, H) instead of D alone (record label :data:`PROJECTED_SHARE`); the difference is of
    relative order r M_e / n^2, which matters only for small references.

    ``intercepts`` (M x K) are the raw entries L_j[(0,0), (l,(0,0))], ``strata`` (M x K, -1 where A_jk = 0) and
    ``edges`` (partitions x K x (S - 1)) the native strata, ``stratum_sums`` (partitions x K x S x P x C) the sums of
    the annotation-weighted rows. ``identifiers`` holds ``ids``, ``chromosomes``, ``positions``,
    ``counted_alleles`` and ``other_alleles`` in variant order.
    """
    weights = np.asarray(annotations, dtype=np.float64)
    m, k = weights.shape
    p = int(pair_count)
    c = k * p
    sums = np.asarray(stratum_sums, dtype=np.float64)
    partitions, _, s_count = sums.shape[:3]
    if sums.shape != (partitions, k, s_count, p, c) or np.asarray(intercepts).shape != (m, k):
        raise ValueError("native variant layer outputs have inconsistent shapes")
    partition = np.asarray(partition_ids, dtype=np.int64)
    native_strata = np.asarray(strata, dtype=np.int64)
    chromosome_ids, labels = partition_ids_of(identifiers["chromosomes"])
    if not np.array_equal(chromosome_ids, partition) or len(labels) != partitions:
        raise ValueError("variant identifiers disagree with the native run's chromosomes")
    if np.any((native_strata < 0) != (weights <= 0.0)):
        raise ValueError("native strata disagree with the annotation weights")
    unit = unit_same_person_share(same_person, masses, residual_rank, p, projection_cross)
    unit_intercepts = unit[:, 0, ::p]
    shares = _weight_shares(weights)
    ldscores = (np.asarray(intercepts, dtype=np.float64) - shares @ unit_intercepts).astype(np.float32)
    ratio = np.zeros((partitions, k, s_count, k, p, p), dtype=np.float32)
    by_weight = np.zeros((partitions, k, s_count, k), dtype=np.uint8)
    cells = partitions * s_count
    conditioning = np.inf
    occupied = 0
    for annotation in range(k):
        rows = weights[:, annotation] > 0.0
        weight = weights[rows, annotation]
        class_scores = _class_ldscores(ldscores[rows], shares[rows], unit_intercepts, annotation)
        cell = partition[rows] * s_count + native_strata[rows, annotation]
        summed = np.stack(
            [np.bincount(cell, weights=weight * class_scores[:, l], minlength=cells) for l in range(k)], axis=1
        )
        absolute = np.stack(
            [np.bincount(cell, weights=weight * np.abs(class_scores[:, l]), minlength=cells) for l in range(k)],
            axis=1,
        )
        mass = np.bincount(cell, weights=weight, minlength=cells)
        different = sums[:, annotation].reshape(cells, p, c) - mass[:, None, None] * unit[annotation][None]
        blocks = different.reshape(cells, p, k, p).transpose(0, 2, 1, 3)
        usable = summed != 0.0
        ratio_cells = usable & (np.abs(summed) >= RATIO_CONDITIONING * absolute)
        weight_cells = (mass[:, None] > 0.0) & ~ratio_cells
        denominator = np.where(ratio_cells, summed, mass[:, None])
        # A cell apportioned by weight keeps each SNP's own intercept entry; the rest goes by weight.
        blocks = blocks.copy()
        blocks[:, :, 0, 0] -= np.where(weight_cells, summed, 0.0)
        values = np.zeros_like(blocks)
        np.divide(blocks, denominator[:, :, None, None], out=values,
                  where=(ratio_cells | weight_cells)[:, :, None, None])
        ratio[:, annotation] = values.reshape(partitions, s_count, k, p, p)
        by_weight[:, annotation] = weight_cells.reshape(partitions, s_count, k)
        occupied += int(np.count_nonzero(mass > 0.0)) * k
        if np.any(ratio_cells):
            conditioning = min(conditioning, float(np.min(np.abs(summed[ratio_cells]) / absolute[ratio_cells])))
    if not np.all(np.isfinite(ratio)):
        raise ValueError("variant layer ratio matrices are not finite in float32")
    positions = np.asarray(identifiers["positions"], dtype=np.int64)
    if positions.shape != (m,):
        raise ValueError("variant positions must give one position per SNP")
    alleles = np.stack(
        [
            _byte_strings(identifiers["counted_alleles"], "alleles"),
            _byte_strings(identifiers["other_alleles"], "alleles"),
        ],
        axis=1,
    )
    arrays = {
        "variant_layer_ldscores": ldscores,
        "variant_layer_stratum": np.where(native_strata >= 0, native_strata, NO_STRATUM).astype(np.uint8),
        "variant_layer_ratio": ratio,
        "variant_layer_edges": np.asarray(edges, dtype=np.float64).reshape(partitions, k, max(s_count - 1, 0)),
        "variant_layer_partition": partition.astype(np.uint16),
        "variant_layer_position": positions,
        "variant_layer_ids": _byte_strings(identifiers["ids"], "IDs"),
        "variant_layer_alleles": alleles,
        "variant_layer_by_weight": by_weight,
    }
    if arrays["variant_layer_ids"].shape != (m,) or alleles.shape != (m, 2):
        raise ValueError("variant identifiers must give one entry per SNP")
    record = {
        "schema": VARIANT_LAYER_SCHEMA,
        "partitions": {"kind": "chromosome", "labels": list(labels)},
        "strata": {
            "per_partition_and_annotation": int(s_count),
            "covariate": "minor_allele_frequency",
            "frequency": "min(p, 1 - p) with p half the pass-1 A1 dosage mean",
            "edges": "linear_interpolation_quantiles_within_partition_and_annotation_v1",
            "assignment": "number_of_edges_at_or_below_v1",
            "missing_code": NO_STRATUM,
        },
        "ldscores": {
            "entry": "target_pair_00_source_pair_00",
            "same_person_share": SAME_PERSON_SHARE if projection_cross is None else PROJECTED_SHARE,
            "units": "block_directed_numerator",
        },
        "ratio_matrices": {
            "layout": "partition_annotation_stratum_source_annotation_pair_pair",
            "normalization": "stratum_different_person_total_over_summed_ldscores_v1",
            "by_weight": "stratum_total_over_annotation_weight_where_ldscores_cancel_v1",
            "conditioning_threshold": RATIO_CONDITIONING,
        },
        "extensions": [],
    }
    diagnostics = {
        "minimum_ratio_conditioning": None if not np.isfinite(conditioning) else conditioning,
        "stratum_blocks_by_weight": int(np.count_nonzero(by_weight)),
        "stratum_blocks": occupied,
    }
    return arrays, record, diagnostics


def require_layer(reference: Any) -> None:
    if not reference.has_variant_layer:
        raise ValueError(MISSING_LAYER_MESSAGE)


def _selection(reference: Any, values: object, name: str) -> tuple[np.ndarray, int]:
    """Mask of the reference SNPs named by ``values`` (IDs, or a boolean mask over the SNPs) and the unmatched count."""
    m = reference.n_variants
    array = np.asarray(values)
    if array.dtype == np.bool_:
        if array.shape != (m,):
            raise ValueError(f"{name} as a mask must have one entry per reference SNP")
        return array.copy(), 0
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} takes SNP IDs (a list) or a boolean mask, not one string")
    requested = np.unique(np.array([str(value).encode("utf-8") for value in np.ravel(array)], dtype=np.bytes_))
    ids = reference.variant_layer_ids
    return np.isin(ids, requested), int(np.count_nonzero(~np.isin(requested, ids)))


def target_variant_mask(
    reference: Any, *, snps: object | None = None, exclude_snps: object | None = None
) -> tuple[np.ndarray, dict[str, int]]:
    """The reference SNPs a fit keeps as targets: those in ``snps`` (all when None) and not in ``exclude_snps``.

    Both take SNP IDs, matched against the reference's IDs, or a boolean mask over its SNPs. IDs that the reference
    lacks are ignored and counted. A restricted reference keeps its earlier restriction.
    """
    require_layer(reference)
    keep = reference.target_mask_bool.copy()
    unmatched = {"snps": 0, "exclude_snps": 0}
    if snps is not None:
        chosen, unmatched["snps"] = _selection(reference, snps, "snps")
        keep &= chosen
    if exclude_snps is not None:
        chosen, unmatched["exclude_snps"] = _selection(reference, exclude_snps, "exclude_snps")
        keep &= ~chosen
    return keep, unmatched


def layer_unit_share(reference: Any) -> np.ndarray:
    """:func:`unit_same_person_share` of a reference, with the convention its layer was built with."""
    p = len(reference.component_index.pair_index)
    label = reference.manifest["variant_layer"]["ldscores"]["same_person_share"]
    if label not in (SAME_PERSON_SHARE, PROJECTED_SHARE):
        raise ValueError(f"unsupported variant layer same-person share {label!r}")
    cross = None
    if label == PROJECTED_SHARE:
        if reference.projection_cross_moments is None:
            raise ValueError("the variant layer is net of the projection term, which the reference lacks")
        cross = reference.projection_cross_moments
    return unit_same_person_share(
        reference.same_person, reference.source_masses, reference.residual_rank, p, cross
    )


def dropped_target_rows(reference: Any, dropped: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sum over the dropped SNPs of each block of the layer's rows F_j (J x C x C) and the dropped mass (J x K)."""
    require_layer(reference)
    weights = np.asarray(reference.annotations, dtype=np.float64)
    m, k = weights.shape
    p = len(reference.component_index.pair_index)
    c = k * p
    blocks = reference.variant_block_ids
    j = len(reference.block_labels)
    ratio = np.asarray(reference.variant_layer_ratio, dtype=np.float64)
    partitions, _, s_count = ratio.shape[:3]
    cells = partitions * s_count
    strata = np.asarray(reference.variant_layer_stratum, dtype=np.int64)
    partition = np.asarray(reference.variant_layer_partition, dtype=np.int64)
    unit = layer_unit_share(reference)
    unit_intercepts = unit[:, 0, ::p]
    shares = _weight_shares(weights)
    removal = np.zeros((j, c, c), dtype=np.float64)
    dropped_mass = np.zeros((j, k), dtype=np.float64)
    for annotation in range(k):
        rows = dropped & (weights[:, annotation] > 0.0)
        if not np.any(rows):
            continue
        weight = weights[rows, annotation]
        class_scores = _class_ldscores(
            reference.variant_layer_ldscores[rows], shares[rows], unit_intercepts, annotation
        )
        cell = partition[rows] * s_count + strata[rows, annotation]
        flat = blocks[rows] * cells + cell
        # Cells apportioned by weight scale their ratio by the summed weight instead of the summed LD scores.
        by_weight = np.asarray(reference.variant_layer_by_weight[:, annotation], dtype=bool).reshape(cells, k)
        factor = np.where(by_weight[cell], 1.0, class_scores)
        summed = np.stack(
            [np.bincount(flat, weights=weight * factor[:, l], minlength=j * cells) for l in range(k)], axis=1
        ).reshape(j, cells, k)
        own = np.stack(
            [np.bincount(flat, weights=weight * class_scores[:, l] * by_weight[cell, l], minlength=j * cells)
             for l in range(k)], axis=1
        ).reshape(j, cells, k)
        mass = np.bincount(blocks[rows], weights=weight, minlength=j)
        part = np.einsum(
            "bcl,cltu->btlu", summed, ratio[:, annotation].reshape(cells, k, p, p), optimize=True
        )
        part[:, 0, :, 0] += own.sum(axis=1)
        part = part.reshape(j, p, c)
        part += mass[:, None, None] * unit[annotation][None]
        removal[:, annotation * p : (annotation + 1) * p, :] = part
        dropped_mass[:, annotation] = mass
    return removal, dropped_mass


def calibrated_removal(reference: Any, dropped: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Estimated block sums of the rows of the ``dropped`` SNPs among the ``current`` ones (J x C x C).

    The layer's rows F_j serve as a control variate around each block's own mean row: for annotation k of block b,
    with d and m the dropped and current weights,

        removed = sum_dropped F_j + (d / m) (S_b - sum_current F_j),

    so a block that loses all its SNPs of k loses exactly its rows, and the error is the dropped SNPs' residuals
    X_j - F_j less their block mean. This is never worse than the layer alone when the residuals are independent,
    and it removes what neighbouring SNPs of a block share (their common LD), which the layer's chromosome-wide
    ratios miss.
    """
    model_dropped, dropped_mass = dropped_target_rows(reference, dropped)
    model_current, current_mass = dropped_target_rows(reference, current)
    p = len(reference.component_index.pair_index)
    fraction = np.divide(dropped_mass, current_mass, out=np.zeros_like(dropped_mass), where=current_mass > 0.0)
    current_sums = np.asarray(reference.block_directed_numerator, dtype=np.float64)
    return model_dropped + np.repeat(fraction, p, axis=1)[:, :, None] * (current_sums - model_current)


def restrict_generalized_gxe_reference_targets_v1(
    reference: Any,
    *,
    snps: object | None = None,
    exclude_snps: object | None = None,
) -> Any:
    """The reference with its target SNPs restricted to ``snps`` and without ``exclude_snps``.

    Its block sums are those of the kept SNPs: the stored sums minus the layer's rows of the dropped SNPs, with exact
    zeros for an annotation of a block that keeps no SNP. Masses, the Gram and the per-probe numerators follow. The
    Gram has the kept SNPs on its rows and every reference SNP on its columns
    (:func:`~summit.context.oracle.target_source_gram`), so it is not symmetric; the same-person matrix and the source side (the LD reference SNPs) are unchanged. A restriction that drops nothing
    returns ``reference`` itself. ``manifest["target_restriction"]`` records the kept fraction of each annotation's
    weight, the share of each block's sum that the layer approximates, the blocks left empty and each variant-layer
    partition's annotation weight over all SNPs (``source_partition_masses``, for the kept three-person moments).
    """
    from summit.ldscore.generalized_gxe_reference_v1 import derive_generalized_gxe_reference_v1

    keep, unmatched = target_variant_mask(reference, snps=snps, exclude_snps=exclude_snps)
    current = reference.target_mask_bool
    dropped = current & ~keep
    if not np.any(dropped):
        return reference
    weights = np.asarray(reference.annotations, dtype=np.float64)
    kept_weights = weights * keep[:, None]
    blocks = reference.variant_block_ids
    j = len(reference.block_labels)
    names = reference.component_index.annotation_names
    masses = annotation_masses(kept_weights)
    if np.any(masses <= 0.0):
        lost = [name for name, mass in zip(names, masses) if mass <= 0.0]
        raise ValueError(f"the restriction keeps no SNP of annotation(s) {', '.join(lost)}")
    block_masses = group_annotation_masses(kept_weights, blocks, j)
    p = len(reference.component_index.pair_index)
    current_sums = np.array(reference.block_directed_numerator, dtype=np.float64)
    removal = calibrated_removal(reference, dropped, current)
    block_sums = current_sums - removal
    block_sums[np.repeat(block_masses == 0.0, p, axis=1)] = 0.0
    dropped_mass = group_annotation_masses(weights * dropped[:, None], blocks, j)
    approximated = np.repeat((block_masses > 0.0) & (dropped_mass > 0.0), p, axis=1)
    original = current_sums
    norms = np.linalg.norm(original.reshape(j, -1), axis=1)
    approximated_norms = np.linalg.norm(np.where(approximated[:, :, None], removal, 0.0).reshape(j, -1), axis=1)
    share = np.divide(approximated_norms, norms, out=np.zeros(j), where=norms > 0.0)
    directed = np.sum(block_sums, axis=0, dtype=np.float64)
    components = np.repeat(np.arange(len(names)), p)
    source = reference.source_masses
    every_row = (
        reference.directed_numerator if reference.target_restriction is None
        else reference.source_directed_numerator
    )
    arrays: dict[str, np.ndarray | None] = {
        "directed_numerator": directed,
        "symmetric_numerator": 0.5 * (directed + directed.T),
        "genetic_gram": target_source_gram(
            directed, masses[components], source[components], every_row, scale=float(reference.residual_rank**2)
        ),
        "source_directed_numerator": every_row,
        "block_directed_numerator": block_sums,
        "block_annotation_mass": block_masses,
        "annotations": kept_weights,
        "target_mask": keep.astype(TARGET_MASK_DTYPE),
        "deleted_genetic_gram": None,
    }
    if reference.probe_directed_numerator is not None:
        # Each probe's numerator loses the same deterministic rows, so their mean stays the kept numerator; the probe
        # noise of the dropped SNPs is kept (conservative).
        shift = np.asarray(reference.directed_numerator, dtype=np.float64) - directed
        arrays["probe_directed_numerator"] = np.asarray(reference.probe_directed_numerator) - shift[None]
    # Each variant-layer partition's annotation weight over all SNPs, kept from the first restriction on: the kept
    # three-person moments share each partition's sum by kept weight over this (third moments, kept middle).
    if reference.target_restriction is not None:
        partition_masses = reference.target_restriction.get("source_partition_masses")
    else:
        totals = np.zeros((len(reference.manifest["variant_layer"]["partitions"]["labels"]), weights.shape[1]))
        np.add.at(totals, np.asarray(reference.variant_layer_partition, dtype=np.int64), weights)
        partition_masses = [[float(value) for value in row] for row in totals]
    live = np.sum(block_masses, axis=1) > 0.0
    emptied = [label for label, alive in zip(reference.block_labels, live) if not alive]
    touched = share > 0.0
    record = {
        "schema": TARGET_RESTRICTION_SCHEMA,
        "source_masses": [float(value) for value in source],
        "kept_variants": int(np.count_nonzero(keep)),
        "dropped_variants": int(np.count_nonzero(~keep)),
        "kept_mask_sha256": array_sha256(keep.astype(TARGET_MASK_DTYPE)),
        "unmatched_ids": unmatched,
        "kept_weight_fraction": {name: float(value) for name, value in zip(names, masses / source)},
        "approximated_share_of_block_sums": [float(value) for value in share],
        "blocks_with_approximated_rows": int(np.count_nonzero(touched)),
        "largest_approximated_share": float(np.max(share)),
        "median_approximated_share": float(np.median(share[touched])) if np.any(touched) else 0.0,
        "emptied_blocks": emptied,
    }
    if partition_masses is not None:
        record["source_partition_masses"] = partition_masses
    return derive_generalized_gxe_reference_v1(
        reference, arrays=arrays, masses=masses, manifest_updates={"target_restriction": record}
    )


def block_merge_plan(reference: Any, jackknife_blocks: object) -> tuple[np.ndarray, tuple[str, ...]]:
    """The merged block of each block and the merged labels.

    ``jackknife_blocks`` is a number of merged blocks (runs of whole consecutive blocks of about equal length),
    ``"chromosome"`` (each block joins the chromosome holding most of its SNPs, so a block that straddles two
    chromosomes goes whole to one of them; this needs the variant layer) or one label per block, each label naming
    one run of consecutive blocks.
    """
    labels = reference.block_labels
    j = len(labels)
    if isinstance(jackknife_blocks, (int, np.integer)) and not isinstance(jackknife_blocks, bool):
        count = int(jackknife_blocks)
        if not 2 <= count <= j:
            raise ValueError(f"jackknife_blocks must be between 2 and the reference's {j} blocks")
        groups = np.arange(j, dtype=np.int64) * count // j
        names = tuple(f"merged_{index:03d}" for index in range(count))
        return groups, names
    if isinstance(jackknife_blocks, str):
        if jackknife_blocks != "chromosome":
            raise ValueError('jackknife_blocks takes a number of blocks, "chromosome" or one label per block')
        require_layer(reference)
        partitions = np.asarray(reference.variant_layer_partition, dtype=np.int64)
        count = int(partitions.max()) + 1
        tally = np.bincount(reference.variant_block_ids * count + partitions, minlength=j * count).reshape(j, count)
        majority = np.argmax(tally, axis=1)
        chromosome_labels = reference.manifest["variant_layer"]["partitions"]["labels"]
        sequence = [f"chr{chromosome_labels[value]}" for value in majority]
    else:
        sequence = [str(value) for value in jackknife_blocks]
        if len(sequence) != j:
            raise ValueError("jackknife_blocks as labels needs one label per reference block")
    starts = [0] + [index for index in range(1, j) if sequence[index] != sequence[index - 1]]
    names = tuple(sequence[index] for index in starts)
    if len(set(names)) != len(names):
        raise ValueError("each merged block must be one run of consecutive blocks")
    if len(names) < 2:
        raise ValueError("merging needs at least two merged blocks")
    groups = np.repeat(np.arange(len(names), dtype=np.int64), np.diff(starts + [j]))
    return groups, names


def _run_starts(groups: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.concatenate(([True], groups[1:] != groups[:-1])))


def merge_generalized_gxe_reference_blocks_v1(reference: Any, jackknife_blocks: object) -> Any:
    """The reference with its jackknife blocks merged as :func:`block_merge_plan` describes.

    Block sums and masses are summed over the merged blocks, which is exact. ``manifest["block_merge"]`` records the
    blocks merged into each new block. Merge a trait summary with :func:`merge_generalized_gxe_trait_blocks_v1`.
    """
    from summit.ldscore.generalized_gxe_reference_v1 import derive_generalized_gxe_reference_v1

    groups, names = block_merge_plan(reference, jackknife_blocks)
    if len(names) == len(reference.block_labels):
        return reference
    starts = _run_starts(groups)
    arrays = {
        "block_directed_numerator": np.add.reduceat(reference.block_directed_numerator, starts, axis=0),
        "block_annotation_mass": np.add.reduceat(reference.block_annotation_mass, starts, axis=0),
        "deleted_genetic_gram": None,
    }
    record = {
        "schema": BLOCK_MERGE_SCHEMA,
        "source_block_labels": list(reference.block_labels),
        "merged_block_of_source_block": [int(value) for value in groups],
    }
    if reference.manifest.get("block_merge") is not None:
        record["earlier_merge"] = dict(reference.manifest["block_merge"])
    return derive_generalized_gxe_reference_v1(
        reference,
        arrays=arrays,
        blocks=(groups[reference.variant_block_ids], names),
        manifest_updates={"block_merge": record},
    )


def merge_generalized_gxe_trait_blocks_v1(trait: Any, reference: Any) -> Any:
    """A trait summary with its blocks merged as ``reference``'s were (``manifest["block_merge"]``).

    The trait must use the reference's blocks before the merge; a trait already on the merged blocks is returned
    unchanged.
    """
    from dataclasses import replace

    if tuple(trait.group_ids) == tuple(reference.block_labels):
        return trait
    record = reference.manifest.get("block_merge")
    if record is None or tuple(trait.group_ids) != tuple(record["source_block_labels"]):
        raise ValueError("the trait summary's blocks are neither the reference's nor those it merged")
    starts = _run_starts(np.asarray(record["merged_block_of_source_block"], dtype=np.int64))
    return replace(
        trait,
        group_ids=tuple(reference.block_labels),
        group_rhs_unnormalized_num=np.add.reduceat(trait.group_rhs_unnormalized_num, starts, axis=0),
        group_trace_unnormalized_num=np.add.reduceat(trait.group_trace_unnormalized_num, starts, axis=0),
        group_genetic_residual_num=np.add.reduceat(trait.group_genetic_residual_num, starts, axis=0),
        group_annotation_masses=np.add.reduceat(trait.group_annotation_masses, starts, axis=0),
        group_variant_counts=np.add.reduceat(trait.group_variant_counts, starts, axis=0),
    )


def align_generalized_gxe_trait_targets_v1(reference: Any, trait: Any) -> Any:
    """A trait summary whose genetic moments cover the target SNPs that ``reference`` keeps.

    A trait formed on the kept SNPs (``run_trait_batch(..., snps=..., exclude_snps=...)``, whose masses then equal the
    reference's) is returned unchanged, as is any trait for an unrestricted reference. A trait formed on all SNPs is
    summed again over the kept SNPs from its per-SNP statistics, which is exact; its person-level aggregates belong to
    all SNPs and are dropped, so the N x E coefficients get no standard errors unless the trait pass is run on the
    kept SNPs.
    """
    from summit.ldscore.generalized_gxe_trait_summary import reaggregate_generalized_gxe_trait_summary

    if reference.target_restriction is None or np.array_equal(trait.annotation_masses, reference.annotation_masses):
        return trait
    if trait.per_variant is None or not np.array_equal(trait.annotation_masses, reference.source_masses):
        raise ValueError(
            "the trait summary covers other target SNPs than the restricted reference: form it on the kept SNPs "
            "(run_trait_batch with the same snps and exclude_snps) or keep its per-SNP statistics"
        )
    return reaggregate_generalized_gxe_trait_summary(
        trait,
        annotations=reference.annotations,
        annotation_names=reference.component_index.annotation_names,
        variant_group_ids=reference.variant_block_ids,
        group_labels=reference.block_labels,
        retain_per_variant=True,
    )


def note_emptied_blocks(labels: Sequence[str]) -> None:
    if labels:
        shown = ", ".join(labels[:8]) + (", ..." if len(labels) > 8 else "")
        warnings.warn(
            f"{len(labels)} jackknife block(s) keep no target SNP after the restriction and leave the jackknife "
            f"({shown})",
            TargetRestrictionNote,
            stacklevel=3,
        )
