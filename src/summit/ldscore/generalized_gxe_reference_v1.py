"""Closed V1 artifact for generalized per-variant GxE LD-score references."""

from __future__ import annotations

import json
import os
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from summit.context.oracle import DifferentPersonTerms
from summit.context.spec import (
    PROJECTION_ARRAY_NAMES,
    ContextProjectionMoments,
    context_projection_moments,
)
from summit.context.oracle import context_fourth_moments as _context_fourth_moments
from summit.context.oracle import validate_context_fourth_moments
from summit.context.oracle import context_second_moments as _context_second_moments
from summit.context.oracle import (
    intercept_ld_scalars,
    raw_same_person_intercept,
    resolve_deleted_gram_normalization,
    retained_target_gram,
    target_source_gram,
    validate_context_second_moments,
)
from summit.context.masses import matches_annotation_masses
from summit.context.masses import group_annotation_masses, without_variation
from summit.context.reference import ReferenceMoments
from summit.context.schema import GenotypeScalePlanV1
from summit.context.spec import (
    ContextComponentIndex,
    ContextPairIndex,
    canonical_json,
    freeze_context_mapping,
)
from summit.ldscore.generalized_gxe_probe_noise import (
    context_fourth_moment_diagnostics,
    reference_build_of,
    reference_build_record,
)
from summit.ldscore.generalized_gxe_third_moments import (
    THIRD_MOMENT_ARRAY_NAMES,
    third_moment_record,
    validate_third_moments,
)
from summit.ldscore.generalized_gxe_variant_layer import (
    LAYER_ARRAY_DTYPES,
    MISSING_LAYER_MESSAGE,
    NO_STRATUM,
    TARGET_MASK_DTYPE,
    TARGET_RESTRICTION_SCHEMA,
    VARIANT_LAYER_SCHEMA,
    build_variant_layer,
)
from summit.ldscore.generalized_gxe_variant import (
    GENERALIZED_GXE_VARIANT_ESTIMATOR_FAMILY,
    GENERALIZED_GXE_VARIANT_FEATURE_CONVENTION,
    GENERALIZED_GXE_VARIANT_NORMAL_ASSEMBLY,
    GENERALIZED_GXE_VARIANT_REFERENCE_KIND,
    GENERALIZED_GXE_VARIANT_SCHEMA_VERSION,
    GENERALIZED_GXE_VARIANT_SCIENTIFIC_CONTRACT,
    GlobalVariantProbeSpec,
)


GENERALIZED_GXE_VARIANT_JACKKNIFE_METHOD = (
    "frozen_full_genome_variant_ldscore_delete_block_v1"
)
GENERALIZED_GXE_VARIANT_SAME_PERSON_JACKKNIFE = "reuse_full_same_person_v1"
GENERALIZED_GXE_VARIANT_SAME_PERSON_METHOD = (
    "exact_component_kernel_diagonal_v1"
)
GENERALIZED_GXE_VARIANT_REFERENCE_MODES = ("summary", "composable")
GENERALIZED_GXE_VARIANT_REFERENCE_V1_SUFFIX = (
    ".generalized-gxe-variant-ldscore-v1.npz"
)
_FAMILY = "Generalized GxE variant-LD-score reference V1"
_REQUIRED_ARRAY_NAMES = (
    "directed_numerator",
    "symmetric_numerator",
    "genetic_gram",
    "block_directed_numerator",
    "block_annotation_mass",
    "same_person",
)
_OPTIONAL_ARRAY_NAMES = (
    "deleted_genetic_gram",
    "directional_ldscores",
    "annotations",
    "component_kernel_diagonal",
    "affine_mean",
    "affine_inverse_scale",
    "context_fourth_moments",
    "context_second_moments",
    *PROJECTION_ARRAY_NAMES,
    "probe_directed_numerator",
    # The variant layer (summit.ldscore.generalized_gxe_variant_layer) and the
    # target mask of a restricted reference; these keep their own dtypes.
    *LAYER_ARRAY_DTYPES,
    "target_mask",
    # The directed numerator of every row, kept by a restricted reference.
    "source_directed_numerator",
    # Per partition of the variant layer, the third-moment traces of the
    # pass-1 sketches (summit.ldscore.generalized_gxe_third_moments).
    *THIRD_MOMENT_ARRAY_NAMES,
)
_TYPED_ARRAY_DTYPES: dict[str, Any] = {**LAYER_ARRAY_DTYPES, "target_mask": TARGET_MASK_DTYPE}
# ``probe_directed_numerator`` (B x C x C) holds each dense probe column's
# directed numerator before the 1/B average; their mean is
# ``directed_numerator``.  The fit uses them for the probe-noise diagnostic
# (summit.ldscore.generalized_gxe_probe_noise).  Like the directed numerator
# they are summed over people and variants.
# ``context_second_moments`` (Q x Q, sum of phi phi') with the fourth moments
# give the reference's distinct-person exposure for the different-person
# composition correction; the per-block LD scalars it also needs are derived
# from the block numerators, block masses and same-person matrix.
# ``context_fourth_moments`` is the P x P aggregate G_R = sum_i u(i) u(i)' of
# the reference contexts (summit.context.oracle.context_fourth_moments).  It is
# person-summed, so both publication modes may carry it.  Older artifacts lack
# it; a fit then falls back to another same-person transport.
# ``projection_cross_moments``, ``projection_same_moments`` (P x P) and
# ``projection_second_moments`` (Q x Q) are the reference's covariate-projection
# aggregates (summit.context.spec.ContextProjectionMoments), summed over people
# and pairs of people; with a trait summary's own they give the
# projection-corrected transport.  References built before 20 December 2026
# lack them.


def _owned_readonly(value: Any, name: str | None = None) -> np.ndarray:
    dtype = _TYPED_ARRAY_DTYPES.get(name, np.float64) if name is not None else np.float64
    result = np.array(value, dtype=np.bytes_ if dtype == "S" else dtype, order="C", copy=True)
    result.setflags(write=False)
    return result


def _strict_json_loads(text: str) -> Any:
    def object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    def invalid_constant(value: str) -> None:
        raise ValueError(f"nonfinite JSON constant {value!r}")

    return json.loads(
        text,
        object_pairs_hook=object_pairs,
        parse_constant=invalid_constant,
    )


def _artifact_arrays(
    artifact: GeneralizedGxEVariantReferenceArtifactV1,
) -> dict[str, np.ndarray]:
    result = {
        name: getattr(artifact, name) for name in _REQUIRED_ARRAY_NAMES
    }
    for name in _OPTIONAL_ARRAY_NAMES:
        value = getattr(artifact, name)
        if value is not None:
            result[name] = value
    return result


def serialize_generalized_gxe_inference_axes(
    *,
    num_variants: int,
    num_samples: int,
    basis_names: Sequence[str],
    fixed_effect_rank: int,
    annotation_names: Sequence[str],
    annotation_masses: Sequence[float] | np.ndarray,
    variant_block_ids: Sequence[int] | np.ndarray,
    block_labels: Sequence[str],
    residual_component_names: Sequence[str],
) -> dict[str, Any]:
    """Serialize concrete model axes and downstream inference blocks."""
    if (
        isinstance(num_variants, bool)
        or not isinstance(num_variants, int)
        or num_variants < 1
        or isinstance(num_samples, bool)
        or not isinstance(num_samples, int)
        or num_samples < 2
    ):
        raise ValueError("sample and variant counts are invalid")
    if (
        isinstance(fixed_effect_rank, bool)
        or not isinstance(fixed_effect_rank, int)
        or fixed_effect_rank < 0
        or fixed_effect_rank >= num_samples
    ):
        raise ValueError("fixed-effect rank is invalid")
    basis_labels = tuple(str(value) for value in basis_names)
    annotation_labels = tuple(str(value) for value in annotation_names)
    residual_labels = tuple(str(value) for value in residual_component_names)
    labels = tuple(str(value) for value in block_labels)
    if any(
        not values or len(set(values)) != len(values)
        for values in (basis_labels, annotation_labels, residual_labels, labels)
    ):
        raise ValueError("axis labels must be nonempty and unique")
    masses = np.asarray(annotation_masses, dtype=np.float64)
    if (
        masses.shape != (len(annotation_labels),)
        or not np.all(np.isfinite(masses))
        or np.any(masses <= 0.0)
    ):
        raise ValueError("annotation masses are invalid")
    blocks = np.asarray(variant_block_ids)
    if blocks.shape != (num_variants,) or blocks.dtype.kind not in "iu":
        raise ValueError("variant block IDs must be an integer vector of length M")
    block_values = blocks.astype(np.int64, copy=False)
    if (
        np.any(block_values < 0)
        or np.any(block_values >= len(labels))
        or not np.array_equal(
            np.unique(block_values), np.arange(len(labels), dtype=np.int64)
        )
    ):
        raise ValueError("variant block IDs do not match the block labels")
    pairs = ContextPairIndex(len(basis_labels))
    components = ContextComponentIndex(annotation_labels, pairs)
    return {
        "variants": {"count": num_variants},
        "samples": {"count": num_samples},
        "basis": {"names": list(basis_labels)},
        "fixed_effects": {
            "rank": fixed_effect_rank,
            "residual_rank": num_samples - fixed_effect_rank,
        },
        "pairs": {"table": [[entry.q, entry.r] for entry in pairs.entries]},
        "annotations": {
            "names": list(annotation_labels),
            "masses": [float(value) for value in masses],
        },
        "components": {
            "table": [
                [entry.annotation_index, entry.pair_index]
                for entry in components.entries
            ]
        },
        "jackknife_blocks": {
            "variant_block_ids": [int(value) for value in block_values],
            "block_labels": list(labels),
        },
        "residual_components": {"names": list(residual_labels)},
    }


def _numeric_metadata(value: np.ndarray) -> dict[str, Any]:
    array = np.asarray(value)
    if array.dtype != np.float64 or not np.all(np.isfinite(array)):
        raise ValueError("generalized reference arrays must be finite FP64")
    return {"shape": list(array.shape), "dtype": "float64", "order": "C"}


def _array_metadata(name: str, value: np.ndarray) -> dict[str, Any]:
    """Storage record of one array: FP64 for the model arrays, its own dtype for the layer and target mask."""
    if name not in _TYPED_ARRAY_DTYPES:
        return _numeric_metadata(value)
    array = np.asarray(value)
    expected = _TYPED_ARRAY_DTYPES[name]
    if (array.dtype.kind != "S") if expected == "S" else (array.dtype != expected):
        raise ValueError(f"generalized reference array {name!r} must be stored as {expected}")
    return {"shape": list(array.shape), "dtype": array.dtype.str, "order": "C"}


def reduce_generalized_gxe_reference_for_inference(
    *,
    directional_ldscores: np.ndarray,
    annotations: np.ndarray,
    variant_block_ids: Sequence[int] | np.ndarray,
    block_labels: Sequence[str],
    expected_directed_numerator: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Reduce fixed per-SNP LD scores into delete-block normal-equation terms.

    This function is deliberately downstream of reference-score estimation:
    it neither reads genotypes nor changes any retained SNP's LD score.
    """
    directional = np.asarray(directional_ldscores, dtype=np.float64)
    weights = np.asarray(annotations, dtype=np.float64)
    blocks = np.asarray(variant_block_ids)
    labels = tuple(str(label) for label in block_labels)
    if directional.ndim != 3 or weights.ndim != 2:
        raise ValueError("directional LD scores and annotations must be arrays")
    m, pair_count, component_count = directional.shape
    if weights.shape[0] != m or component_count != weights.shape[1] * pair_count:
        raise ValueError("per-SNP reference axes are inconsistent")
    if blocks.shape != (m,) or blocks.dtype.kind not in "iu":
        raise ValueError("inference block IDs must be an integer vector of length M")
    block_ids = blocks.astype(np.int64, copy=False)
    if (
        len(labels) < 2
        or len(set(labels)) != len(labels)
        or np.any(block_ids < 0)
        or np.any(block_ids >= len(labels))
        or not np.array_equal(
            np.unique(block_ids), np.arange(len(labels), dtype=np.int64)
        )
    ):
        raise ValueError("inference blocks must be nonempty, contiguous, and labeled")
    if (
        not np.all(np.isfinite(directional))
        or not np.all(np.isfinite(weights))
        or np.any(weights < 0.0)
    ):
        raise ValueError("per-SNP reference values must be finite and nonnegative in weight")

    block_count = len(labels)
    annotation_count = weights.shape[1]
    block_masses = np.empty((block_count, annotation_count), dtype=np.float64)
    block_directed = np.empty(
        (block_count, component_count, component_count), dtype=np.float64
    )
    transitions = np.flatnonzero(block_ids[1:] != block_ids[:-1]) + 1
    contiguous_balanced_blocks = (
        block_ids[0] == 0
        and block_ids[-1] == block_count - 1
        and transitions.size == block_count - 1
        and np.array_equal(
            block_ids[transitions], np.arange(1, block_count, dtype=np.int64)
        )
    )
    boundaries = (
        np.concatenate(([0], transitions, [m]))
        if contiguous_balanced_blocks
        else None
    )
    singleton_rows = np.count_nonzero(weights, axis=1) == 1
    singleton_layout = bool(np.all(singleton_rows))
    if singleton_layout:
        singleton_index = np.argmax(weights, axis=1)
        singleton_weight = weights[np.arange(m), singleton_index]
    for block in range(block_count):
        selected: slice | np.ndarray
        if boundaries is not None:
            selected = slice(
                int(boundaries[block]), int(boundaries[block + 1])
            )
        else:
            selected = block_ids == block
        block_weights = weights[selected]
        block_directional = directional[selected]
        if singleton_layout:
            block_singleton_index = singleton_index[selected]
            block_singleton_weight = singleton_weight[selected]
            reduced = np.zeros(
                (annotation_count, pair_count * component_count),
                dtype=np.float64,
            )
            flattened = block_directional.reshape(
                block_directional.shape[0], pair_count * component_count
            )
            for annotation in range(annotation_count):
                annotation_rows = block_singleton_index == annotation
                if np.any(annotation_rows):
                    reduced[annotation] = (
                        block_singleton_weight[annotation_rows]
                        @ flattened[annotation_rows]
                    )
            block_directed[block] = reduced.reshape(
                component_count, component_count
            )
        else:
            block_directed[block] = np.einsum(
                "mk,mpr->kpr",
                block_weights,
                block_directional,
                dtype=np.float64,
                optimize=True,
            ).reshape(component_count, component_count)
    # Exact per-block sums rounded once, as the trait summary computes them.
    block_masses[:] = group_annotation_masses(weights, block_ids, block_count)
    reconstructed = np.sum(block_directed, axis=0, dtype=np.float64)
    if expected_directed_numerator is None:
        full = np.einsum(
            "mk,mpr->kpr", weights, directional, optimize=True
        ).reshape(component_count, component_count)
    else:
        full = np.asarray(expected_directed_numerator, dtype=np.float64)
        if (
            full.shape != (component_count, component_count)
            or not np.all(np.isfinite(full))
        ):
            raise ValueError("expected directed numerator is invalid")
    reconstruction_error = float(
        np.max(np.abs(reconstructed - full), initial=0.0)
    )
    return block_directed, block_masses, reconstruction_error


def generalized_gxe_block_moments_from_group_sums(
    *,
    group_directed_numerator: np.ndarray,
    group_ids: Sequence[int] | np.ndarray | None,
    annotations: np.ndarray,
    variant_block_ids: Sequence[int] | np.ndarray,
    block_labels: Sequence[str],
    expected_directed_numerator: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Delete-block terms from block sums that the native run accumulated.

    ``group_directed_numerator`` (J x C x C) holds, for every block, the sum
    of the annotation-weighted per-SNP rows that
    :func:`reduce_generalized_gxe_reference_for_inference` forms from the
    stored panel; ``group_ids`` are the blocks the run used, which must be
    the inference blocks. The masses are the same exact per-block sums.
    Returns the block numerators, the block masses and the largest
    difference between the summed blocks and the full directed numerator.
    """
    sums = np.asarray(group_directed_numerator, dtype=np.float64)
    weights = np.asarray(annotations, dtype=np.float64)
    blocks = np.asarray(variant_block_ids)
    labels = tuple(str(label) for label in block_labels)
    full = np.asarray(expected_directed_numerator, dtype=np.float64)
    if weights.ndim != 2 or full.ndim != 2 or full.shape[0] != full.shape[1]:
        raise ValueError("annotations and the directed numerator must be matrices")
    m, annotation_count = weights.shape
    component_count = full.shape[0]
    if blocks.shape != (m,) or blocks.dtype.kind not in "iu":
        raise ValueError("inference block IDs must be an integer vector of length M")
    block_ids = blocks.astype(np.int64, copy=False)
    if (
        len(labels) < 2
        or len(set(labels)) != len(labels)
        or np.any(block_ids < 0)
        or np.any(block_ids >= len(labels))
        or not np.array_equal(
            np.unique(block_ids), np.arange(len(labels), dtype=np.int64)
        )
    ):
        raise ValueError("inference blocks must be nonempty, contiguous, and labeled")
    if group_ids is None or not np.array_equal(
        np.asarray(group_ids, dtype=np.int64), block_ids
    ):
        raise ValueError("the native block sums used other blocks than the reference")
    if (
        component_count % annotation_count != 0
        or sums.shape != (len(labels), component_count, component_count)
    ):
        raise ValueError("native block sums have the wrong shape")
    if (
        not np.all(np.isfinite(sums))
        or not np.all(np.isfinite(full))
        or not np.all(np.isfinite(weights))
        or np.any(weights < 0.0)
    ):
        raise ValueError("block sums and annotations must be finite and nonnegative in weight")
    # Exact per-block sums rounded once, as the trait summary computes them.
    block_masses = group_annotation_masses(weights, block_ids, len(labels))
    block_directed = np.array(sums, dtype=np.float64, order="C", copy=True)
    reconstructed = np.sum(block_directed, axis=0, dtype=np.float64)
    reconstruction_error = float(
        np.max(np.abs(reconstructed - full), initial=0.0)
    )
    return block_directed, block_masses, reconstruction_error


def _projection_share(terms: DifferentPersonTerms | None) -> tuple[float, float | None]:
    """``(H_R[0, 0], X_R[0, 0])`` of projected terms (factorized or projection-corrected), else ``(0, None)``."""
    if terms is None or not terms.projected:
        return 0.0, None
    return float(terms.projection_intercept), float(terms.pair_mass)


def _validate_variant_layer(
    manifest: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    *,
    m: int,
    k: int,
    pair_count: int,
    annotation_masses: np.ndarray,
) -> None:
    """The variant layer comes whole, with the annotations; a target mask comes with a restriction record."""
    present = set(LAYER_ARRAY_DTYPES).intersection(arrays)
    record = manifest.get("variant_layer")
    if present and (present != set(LAYER_ARRAY_DTYPES) or "annotations" not in arrays):
        raise ValueError("generalized reference variant layer is incomplete")
    if bool(present) != (record is not None):
        raise ValueError("generalized reference variant layer and its record disagree")
    if present:
        if not isinstance(record, Mapping) or record.get("schema") != VARIANT_LAYER_SCHEMA:
            raise ValueError("generalized reference variant layer schema is unsupported")
        try:
            labels = list(record["partitions"]["labels"])
            strata = int(record["strata"]["per_partition_and_annotation"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("generalized reference variant layer record is malformed") from exc
        partitions = len(labels)
        expected = {
            "variant_layer_ldscores": (m, k),
            "variant_layer_stratum": (m, k),
            "variant_layer_ratio": (partitions, k, strata, k, pair_count, pair_count),
            "variant_layer_edges": (partitions, k, strata - 1),
            "variant_layer_partition": (m,),
            "variant_layer_position": (m,),
            "variant_layer_ids": (m,),
            "variant_layer_alleles": (m, 2),
            "variant_layer_by_weight": (partitions, k, strata, k),
        }
        for name, shape in expected.items():
            if np.asarray(arrays[name]).shape != shape:
                raise ValueError(f"generalized reference array {name!r} has the wrong shape")
        stratum = np.asarray(arrays["variant_layer_stratum"])
        in_annotation = np.asarray(arrays["annotations"]) > 0.0
        if np.any(stratum[in_annotation] >= strata) or partitions < 1 or not 1 <= strata < NO_STRATUM:
            raise ValueError("generalized reference variant strata are out of range")
        if np.any(np.asarray(arrays["variant_layer_partition"]) >= partitions):
            raise ValueError("generalized reference variant partitions are out of range")
    validate_third_moments(record if present else None, arrays, k=k)
    restriction = manifest.get("target_restriction")
    if any(
        (name in arrays) != (restriction is not None)
        for name in ("target_mask", "source_directed_numerator")
    ):
        raise ValueError("generalized reference target mask and its record disagree")
    if restriction is not None:
        if not present or restriction.get("schema") != TARGET_RESTRICTION_SCHEMA:
            raise ValueError("a target-restricted reference needs its variant layer")
        mask = np.asarray(arrays["target_mask"])
        source = np.asarray(restriction.get("source_masses"), dtype=np.float64)
        if mask.shape != (m,) or np.any(mask > 1):
            raise ValueError("generalized reference target mask is invalid")
        if (
            source.shape != (k,)
            or not np.all(np.isfinite(source))
            or np.any(source < annotation_masses)
        ):
            raise ValueError("generalized reference source masses are invalid")
        if np.any(np.asarray(arrays["annotations"])[mask == 0] != 0.0):
            raise ValueError("dropped target SNPs keep annotation weight")
        if "source_partition_masses" in restriction:
            totals = np.asarray(restriction["source_partition_masses"], dtype=np.float64)
            kept = np.zeros((len(record["partitions"]["labels"]), k))
            np.add.at(kept, np.asarray(arrays["variant_layer_partition"], dtype=np.int64), arrays["annotations"])
            if totals.shape != kept.shape or not np.all(np.isfinite(totals)) or np.any(
                kept > totals * (1.0 + 1e-9) + 1e-12
            ):
                raise ValueError("generalized reference source partition masses are invalid")


def _validate_reference_structure(
    manifest: Mapping[str, Any], arrays: Mapping[str, np.ndarray]
) -> None:
    """Validate the concrete axes and numeric arrays directly."""
    if manifest.get("kind") != GENERALIZED_GXE_VARIANT_REFERENCE_KIND:
        raise ValueError("not a generalized variant-LD-score reference")
    if manifest.get("same_person_method") != (
        GENERALIZED_GXE_VARIANT_SAME_PERSON_METHOD
    ):
        raise ValueError("generalized reference same-person method is obsolete")
    mode = manifest.get("publication_mode")
    if mode not in GENERALIZED_GXE_VARIANT_REFERENCE_MODES:
        raise ValueError("generalized reference publication mode is invalid")
    try:
        axes = manifest["axes"]
        n = int(axes["samples"]["count"])
        m = int(axes["variants"]["count"])
        basis_names = tuple(axes["basis"]["names"])
        annotation_names = tuple(axes["annotations"]["names"])
        annotation_masses = np.asarray(
            axes["annotations"]["masses"], dtype=np.float64
        )
        block_labels = tuple(axes["jackknife_blocks"]["block_labels"])
        block_ids = np.asarray(
            axes["jackknife_blocks"]["variant_block_ids"], dtype=np.int64
        )
        residual_names = tuple(axes["residual_components"]["names"])
        fixed_rank = int(axes["fixed_effects"]["rank"])
        residual_rank = int(axes["fixed_effects"]["residual_rank"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("generalized reference axes are malformed") from exc
    if n < 2 or m < 1 or not basis_names or not annotation_names:
        raise ValueError("generalized reference axes are empty")
    if (
        len(set(basis_names)) != len(basis_names)
        or len(set(annotation_names)) != len(annotation_names)
        or len(set(block_labels)) != len(block_labels)
        or len(set(residual_names)) != len(residual_names)
    ):
        raise ValueError("generalized reference axis names must be unique")
    if fixed_rank < 0 or residual_rank != n - fixed_rank or residual_rank < 1:
        raise ValueError("generalized reference fixed-effect dimensions are invalid")
    if (
        annotation_masses.shape != (len(annotation_names),)
        or not np.all(np.isfinite(annotation_masses))
        or np.any(annotation_masses <= 0.0)
    ):
        raise ValueError("generalized reference annotation masses are invalid")
    if (
        block_ids.shape != (m,)
        or len(block_labels) < 2
        or np.any(block_ids < 0)
        or np.any(block_ids >= len(block_labels))
        or not np.array_equal(
            np.unique(block_ids),
            np.arange(len(block_labels), dtype=np.int64),
        )
    ):
        raise ValueError("generalized reference block axis is invalid")

    pairs = ContextPairIndex(len(basis_names))
    components = ContextComponentIndex(annotation_names, pairs)
    c_count = len(components)
    j_count = len(block_labels)
    k_count = len(annotation_names)
    expected = {
        "directed_numerator": (c_count, c_count),
        "symmetric_numerator": (c_count, c_count),
        "genetic_gram": (c_count, c_count),
        "block_directed_numerator": (j_count, c_count, c_count),
        "block_annotation_mass": (j_count, k_count),
        "same_person": (c_count, c_count),
    }
    optional = {
        "deleted_genetic_gram": (j_count, c_count, c_count),
        "directional_ldscores": (m, len(pairs), c_count),
        "annotations": (m, k_count),
        "component_kernel_diagonal": (c_count, n),
        "affine_mean": (m,),
        "affine_inverse_scale": (m,),
        "context_fourth_moments": (len(pairs), len(pairs)),
        "context_second_moments": (len(basis_names), len(basis_names)),
        "projection_cross_moments": (len(pairs), len(pairs)),
        "projection_same_moments": (len(pairs), len(pairs)),
        "projection_second_moments": (len(basis_names), len(basis_names)),
        "source_directed_numerator": (c_count, c_count),
    }
    if "probe_directed_numerator" in arrays:
        try:
            probe_count = int(manifest["randomization"]["probe_count"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("generalized reference lacks its probe count") from exc
        optional["probe_directed_numerator"] = (probe_count, c_count, c_count)
    for name, shape in expected.items():
        if name not in arrays or np.asarray(arrays[name]).shape != shape:
            raise ValueError(f"generalized reference array {name!r} has the wrong shape")
    for name, shape in optional.items():
        if name in arrays and np.asarray(arrays[name]).shape != shape:
            raise ValueError(f"generalized reference array {name!r} has the wrong shape")
    if any(
        np.asarray(value).dtype.kind == "f" and not np.all(np.isfinite(value))
        for value in arrays.values()
    ):
        raise ValueError("generalized reference contains nonfinite numeric values")
    if ("affine_mean" in arrays) != ("affine_inverse_scale" in arrays):
        raise ValueError("genotype affine vectors must be present together")
    composition_names = {
        "directional_ldscores",
        "annotations",
        "component_kernel_diagonal",
    }
    present_composition = composition_names.intersection(arrays)
    if mode == "composable" and present_composition != composition_names:
        raise ValueError("composable reference payload is incomplete")
    # A summary reference keeps the annotations only as part of its variant
    # layer; the per-person kernel diagonals never.
    if mode == "summary" and (
        "component_kernel_diagonal" in arrays
        or ("annotations" in arrays and "variant_layer_ldscores" not in arrays)
    ):
        raise ValueError("summary reference contains private composition arrays")
    _validate_variant_layer(
        manifest, arrays, m=m, k=k_count, pair_count=len(pairs),
        annotation_masses=annotation_masses,
    )
    if "annotations" in arrays:
        if np.any(arrays["annotations"] < 0.0):
            raise ValueError("generalized reference annotations are negative")
        if not matches_annotation_masses(
            annotation_masses, arrays["annotations"], relative=2.0e-15
        ):
            raise ValueError("stored annotations disagree with annotation masses")
    if "affine_inverse_scale" in arrays and np.any(
        arrays["affine_inverse_scale"] <= 0.0
    ):
        raise ValueError("genotype affine inverse scales must be positive")
    if "context_fourth_moments" in arrays:
        validate_context_fourth_moments(
            arrays["context_fourth_moments"],
            len(pairs),
            name="generalized reference context_fourth_moments",
        )
    if "context_second_moments" in arrays:
        validate_context_second_moments(
            arrays["context_second_moments"],
            len(basis_names),
            name="generalized reference context_second_moments",
        )
    ContextProjectionMoments.from_arrays(arrays)  # complete and valid when present
    if not np.allclose(
        np.sum(arrays["block_annotation_mass"], axis=0),
        annotation_masses,
        rtol=1.0e-12,
        atol=1.0e-12,
    ):
        raise ValueError("block annotation masses do not reconstruct the total")
    if not np.allclose(
        np.sum(arrays["block_directed_numerator"], axis=0),
        arrays["directed_numerator"],
        rtol=1.0e-10,
        atol=1.0e-10,
    ):
        raise ValueError("block directed numerators do not reconstruct the total")
    if "probe_directed_numerator" in arrays:
        directed = arrays["directed_numerator"]
        scale = max(float(np.max(np.abs(directed))), 1.0)
        if (
            float(
                np.max(
                    np.abs(
                        np.mean(arrays["probe_directed_numerator"], axis=0)
                        - directed
                    )
                )
            )
            > 1.0e-9 * scale
        ):
            raise ValueError(
                "per-probe directed numerators do not average to the total"
            )


@dataclass(frozen=True)
class GeneralizedGxEVariantReferenceArtifactV1:
    """Owned immutable aggregate reference plus optional inline SNP panel."""

    manifest: Mapping[str, Any]
    directed_numerator: np.ndarray
    symmetric_numerator: np.ndarray
    genetic_gram: np.ndarray
    block_directed_numerator: np.ndarray
    block_annotation_mass: np.ndarray
    same_person: np.ndarray
    deleted_genetic_gram: np.ndarray | None = None
    directional_ldscores: np.ndarray | None = None
    annotations: np.ndarray | None = None
    component_kernel_diagonal: np.ndarray | None = None
    affine_mean: np.ndarray | None = None
    affine_inverse_scale: np.ndarray | None = None
    context_fourth_moments: np.ndarray | None = None
    context_second_moments: np.ndarray | None = None
    projection_cross_moments: np.ndarray | None = None
    projection_same_moments: np.ndarray | None = None
    projection_second_moments: np.ndarray | None = None
    probe_directed_numerator: np.ndarray | None = None
    variant_layer_ldscores: np.ndarray | None = None
    variant_layer_stratum: np.ndarray | None = None
    variant_layer_ratio: np.ndarray | None = None
    variant_layer_edges: np.ndarray | None = None
    variant_layer_partition: np.ndarray | None = None
    variant_layer_position: np.ndarray | None = None
    variant_layer_ids: np.ndarray | None = None
    variant_layer_alleles: np.ndarray | None = None
    variant_layer_by_weight: np.ndarray | None = None
    target_mask: np.ndarray | None = None
    source_directed_numerator: np.ndarray | None = None
    third_moment_cubic: np.ndarray | None = None
    third_moment_square: np.ndarray | None = None
    third_moment_trace: np.ndarray | None = None
    third_moment_probe_deleted: np.ndarray | None = None
    component_index: ContextComponentIndex = field(init=False)
    scale_plan: None = field(init=False)
    genotype_scale: Mapping[str, str] = field(init=False)
    block_labels: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        for name in _REQUIRED_ARRAY_NAMES:
            object.__setattr__(self, name, _owned_readonly(getattr(self, name)))
        for name in _OPTIONAL_ARRAY_NAMES:
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _owned_readonly(value, name))
        manifest = _strict_json_loads(canonical_json(self.manifest))
        _validate_reference_structure(manifest, _artifact_arrays(self))
        axes = manifest["axes"]
        pair_index = ContextPairIndex(len(axes["basis"]["names"]))
        component_index = ContextComponentIndex(
            tuple(axes["annotations"]["names"]), pair_index
        )
        object.__setattr__(self, "component_index", component_index)
        scale_source = dict(
            manifest.get("genotype_scale", manifest.get("genotype_scale_plan", {}))
        )
        semantic_fields = {
            "genotype_scale_policy": "genotype_scale_policy",
            "policy": "genotype_scale_policy",
            "allele_orientation": "allele_orientation",
            "allele_coding": "allele_coding",
            "centering_source": "centering_source",
            "centering_formula": "centering_formula",
            "scaling_formula": "scaling_formula",
            "missing_imputation": "missing_imputation",
            "ploidy_policy": "ploidy_policy",
        }
        scale = {
            target: str(scale_source[source])
            for source, target in semantic_fields.items()
            if source in scale_source
        }
        if not scale or any(not key or not value for key, value in scale.items()):
            raise ValueError("generalized reference genotype scale is missing")
        object.__setattr__(self, "scale_plan", None)
        object.__setattr__(self, "genotype_scale", freeze_context_mapping(scale))
        object.__setattr__(
            self,
            "block_labels",
            tuple(axes["jackknife_blocks"]["block_labels"]),
        )
        object.__setattr__(self, "manifest", freeze_context_mapping(manifest))

    @property
    def n_samples(self) -> int:
        return int(self.manifest["axes"]["samples"]["count"])

    @property
    def reference_build(self) -> dict[str, Any]:
        """How the Gram was estimated: probe design, B, seed, target precision."""
        return reference_build_of(self.manifest)

    @property
    def reference_n(self) -> int:
        return self.n_samples

    @property
    def n_variants(self) -> int:
        return int(self.manifest["axes"]["variants"]["count"])

    @property
    def publication_mode(self) -> str:
        return str(self.manifest["publication_mode"])

    @property
    def residual_rank(self) -> int:
        return int(self.manifest["axes"]["fixed_effects"]["residual_rank"])

    @property
    def group_ids(self) -> tuple[str, ...]:
        return self.block_labels

    @property
    def annotation_masses(self) -> np.ndarray:
        result = np.asarray(
            self.manifest["axes"]["annotations"]["masses"],
            dtype=np.float64,
        )
        result.setflags(write=False)
        return result

    @property
    def group_variant_counts(self) -> np.ndarray:
        block_ids = np.asarray(
            self.manifest["axes"]["jackknife_blocks"]["variant_block_ids"],
            dtype=np.int64,
        )
        result = np.bincount(block_ids, minlength=len(self.block_labels))
        result.setflags(write=False)
        return result

    @property
    def variant_block_ids(self) -> np.ndarray:
        """Jackknife block of each SNP (M,)."""
        result = np.asarray(
            self.manifest["axes"]["jackknife_blocks"]["variant_block_ids"],
            dtype=np.int64,
        )
        result.setflags(write=False)
        return result

    @property
    def has_variant_layer(self) -> bool:
        """Whether the reference carries the variant layer that target restrictions need."""
        return self.variant_layer_ldscores is not None

    @property
    def target_restriction(self) -> Mapping[str, Any] | None:
        """The record of a target-SNP restriction, or None for a reference over all its SNPs."""
        return self.manifest.get("target_restriction")

    @property
    def block_merge(self) -> Mapping[str, Any] | None:
        """The record of merged jackknife blocks, or None."""
        return self.manifest.get("block_merge")

    @property
    def target_mask_bool(self) -> np.ndarray:
        """The target SNPs the reference keeps (all of them unless restricted)."""
        if self.target_mask is None:
            return np.ones(self.n_variants, dtype=bool)
        return np.asarray(self.target_mask, dtype=bool)

    @property
    def source_masses(self) -> np.ndarray:
        """Masses of the source side (the LD reference SNPs): the full masses, also after a target restriction."""
        if self.target_restriction is None:
            return self.annotation_masses
        result = np.asarray(self.target_restriction["source_masses"], dtype=np.float64)
        result.setflags(write=False)
        return result

    @property
    def block_target_counts(self) -> np.ndarray:
        """Target SNPs that vary and that each jackknife block keeps (the sizes of the size-weighted jackknife)."""
        keep = self.target_mask_bool
        if self.affine_mean is not None:
            keep = keep & ~without_variation(self.affine_mean, self.affine_inverse_scale)
        result = np.bincount(self.variant_block_ids[keep], minlength=len(self.block_labels)).astype(np.int64)
        result.setflags(write=False)
        return result

    @property
    def full_moments(self) -> ReferenceMoments:
        return ReferenceMoments(
            annotation_masses=self.annotation_masses,
            gram=self.genetic_gram,
            same_person=self.same_person,
        )

    @property
    def context_projection(self) -> ContextProjectionMoments | None:
        """The reference's covariate-projection moments, or None for older references."""
        return ContextProjectionMoments.from_arrays(_artifact_arrays(self))

    @property
    def ld_scalars(self) -> np.ndarray:
        """Raw per-block intercept-pair LD scalars (blocks x K x K).

        Derived from the block numerators ``residual_rank**2 *
        block_directed_numerator``, the block masses and the genome-wide
        same-person matrix (summit.context.oracle.intercept_ld_scalars).
        """
        return self.transport_ld_scalars()

    def transport_ld_scalars(self, terms: DifferentPersonTerms | None = None) -> np.ndarray:
        """The LD scalars of :attr:`ld_scalars`, net of the projection share when ``terms`` carry one.

        For projected terms (``factorized`` or ``projection_corrected``,
        summit.context.oracle.DifferentPersonTerms) the intercept numerators also lose the projection share ``H_R[0, 0] m M'``
        and the scalars are normalized by ``X_R[0, 0]`` instead of ``n (n - 1)``.
        """
        pair_count = len(self.component_index.pair_index)
        target = self.annotation_masses
        source = target if self.target_restriction is None else self.source_masses
        if self.target_restriction is None:
            raw_intercept = raw_same_person_intercept(
                self.same_person, self.annotation_masses, pair_count=pair_count
            )
        else:
            # D is normalized by the full masses; the kept rows of annotation
            # a carry its kept share m_a D M_c.
            raw_intercept = self.same_person[::pair_count, ::pair_count] * np.outer(
                target, source
            )
        share, pair_mass = _projection_share(terms)
        if share:
            raw_intercept = raw_intercept + share * np.outer(target, source)
        return intercept_ld_scalars(
            float(self.residual_rank**2) * self.block_directed_numerator,
            self.block_annotation_mass,
            raw_intercept,
            reference_n=self.n_samples,
            pair_count=pair_count,
            pair_mass=pair_mass,
        )

    @property
    def source_ld_scalars(self) -> np.ndarray | None:
        """Summed raw LD scalars (K x K) over every row, for a target-restricted reference; None otherwise."""
        return self.transport_source_ld_scalars()

    def transport_source_ld_scalars(
        self, terms: DifferentPersonTerms | None = None
    ) -> np.ndarray | None:
        """:attr:`source_ld_scalars`, net of the projection share as in :meth:`transport_ld_scalars`."""
        if self.target_restriction is None:
            return None
        pair_count = len(self.component_index.pair_index)
        masses = self.source_masses
        raw_intercept = self.same_person[::pair_count, ::pair_count] * np.outer(masses, masses)
        share, pair_mass = _projection_share(terms)
        if share:
            raw_intercept = raw_intercept + share * np.outer(masses, masses)
        return intercept_ld_scalars(
            float(self.residual_rank**2) * self.source_directed_numerator[None],
            masses[None],
            raw_intercept,
            reference_n=self.n_samples,
            pair_count=pair_count,
            pair_mass=pair_mass,
        )[0]

    def verify(self) -> None:
        _validate_reference_structure(self.manifest, _artifact_arrays(self))


def build_generalized_gxe_variant_reference_v1(
    *,
    axes: Mapping[str, Any],
    probe_spec: GlobalVariantProbeSpec,
    genotype_scale_plan: GenotypeScalePlanV1 | Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    pass_ledger: Mapping[str, Any],
    performance_ledger: Mapping[str, Any],
    provenance: Mapping[str, Any],
    diagnostics: Mapping[str, Any],
    mode: str = "summary",
    reference_build: Mapping[str, Any] | None = None,
    variant_layer: Mapping[str, Any] | None = None,
) -> GeneralizedGxEVariantReferenceArtifactV1:
    """Construct a reference validated from its concrete fields and arrays.

    ``reference_build`` records the probe design, B, seed and target
    precision (:func:`reference_build_record`); without it an FP64 dense
    build is recorded. ``variant_layer`` is the manifest record of the
    variant layer whose arrays ``arrays`` carries.
    """
    if not isinstance(probe_spec, GlobalVariantProbeSpec):
        raise TypeError("probe_spec must be a GlobalVariantProbeSpec")
    if mode not in GENERALIZED_GXE_VARIANT_REFERENCE_MODES:
        raise ValueError("mode must be 'summary' or 'composable'")
    if isinstance(genotype_scale_plan, GenotypeScalePlanV1):
        scale_record = {
            "genotype_scale_policy": genotype_scale_plan.policy.value,
            "allele_orientation": genotype_scale_plan.allele_orientation,
            "allele_coding": genotype_scale_plan.allele_coding,
            "centering_source": genotype_scale_plan.centering_source,
            "centering_formula": genotype_scale_plan.centering_formula,
            "scaling_formula": genotype_scale_plan.scaling_formula,
            "missing_imputation": genotype_scale_plan.missing_imputation,
            "ploidy_policy": genotype_scale_plan.ploidy_policy,
        }
    elif isinstance(genotype_scale_plan, Mapping):
        scale_record = {
            str(key): str(value) for key, value in genotype_scale_plan.items()
        }
    else:
        raise TypeError("genotype scale metadata must be a mapping")
    if not scale_record or any(not key or not value for key, value in scale_record.items()):
        raise ValueError("genotype scale metadata is invalid")
    # The frozen artifact performs the single ownership copy in __post_init__.
    # Copying here as well doubled peak memory for composable directional
    # panels without adding an isolation boundary.
    prepared = {
        name: np.asarray(value) if name in _TYPED_ARRAY_DTYPES
        else np.asarray(value, dtype=np.float64)
        for name, value in arrays.items()
    }
    randomization = {
        "distribution": "rademacher",
        "algorithm": "counter_global_variant_global_probe_v1",
        "root_seed": probe_spec.root_seed,
        "probe_offset": probe_spec.probe_offset,
        "probe_count": probe_spec.probe_count,
        "variant_index_space": "retained_ordered_variant_axis_v1",
        "tile_invariant": True,
        "shared_with_same_person": False,
        "stream_namespace": probe_spec.namespace,
        "stream_namespace_key_uint64": probe_spec.namespace_key,
    }
    panel = {
        "storage": "omitted",
        "logical_layout": "variant_target_pair_source_component_c",
        "logical_compute_dtype": "float64",
    }
    if "directional_ldscores" in prepared:
        panel = {
            **panel,
            "storage": "inline_npz",
            "array": "directional_ldscores",
            **_numeric_metadata(prepared["directional_ldscores"]),
        }
    block_labels = list(axes["jackknife_blocks"]["block_labels"])
    if reference_build is None:
        build_record = reference_build_record(
            probe_count=probe_spec.probe_count,
            root_seed=probe_spec.root_seed,
            probe_offset=probe_spec.probe_offset,
            target_precision="fp64",
            target_person_chunk=None,
            probe_column_diagnostic="probe_directed_numerator" in prepared,
        )
    else:
        build_record = dict(reference_build)
        if (
            build_record.get("probe_count") != probe_spec.probe_count
            or build_record.get("root_seed") != probe_spec.root_seed
            or build_record.get("probe_offset") != probe_spec.probe_offset
        ):
            raise ValueError("reference build record disagrees with the probes")
        if bool(build_record.get("probe_column_diagnostic")) != (
            "probe_directed_numerator" in prepared
        ):
            raise ValueError(
                "reference build record disagrees with the per-probe numerators"
            )
    manifest = {
        "kind": GENERALIZED_GXE_VARIANT_REFERENCE_KIND,
        "schema_version": GENERALIZED_GXE_VARIANT_SCHEMA_VERSION,
        "scientific_contract": GENERALIZED_GXE_VARIANT_SCIENTIFIC_CONTRACT,
        "estimator_family": GENERALIZED_GXE_VARIANT_ESTIMATOR_FAMILY,
        "probe_axis": "variant",
        "feature_convention": GENERALIZED_GXE_VARIANT_FEATURE_CONVENTION,
        "normal_equation_assembly": GENERALIZED_GXE_VARIANT_NORMAL_ASSEMBLY,
        "publication_mode": mode,
        "same_person_method": GENERALIZED_GXE_VARIANT_SAME_PERSON_METHOD,
        "jackknife_method": GENERALIZED_GXE_VARIANT_JACKKNIFE_METHOD,
        "same_person_jackknife": GENERALIZED_GXE_VARIANT_SAME_PERSON_JACKKNIFE,
        "axes": dict(axes),
        "randomization": randomization,
        "reference_build": build_record,
        "genotype_scale": scale_record,
        "jackknife": {
            "method": GENERALIZED_GXE_VARIANT_JACKKNIFE_METHOD,
            "num_blocks": len(block_labels),
            "block_labels": block_labels,
            "block_axis": "ordered_retained_variants",
            "source_scores_recomputed": False,
            "retained_ldscores_frozen": True,
            "local_context_weighted_ld_assumption": True,
            "same_person_deletion": GENERALIZED_GXE_VARIANT_SAME_PERSON_JACKKNIFE,
        },
        "numeric_arrays": {
            name: _array_metadata(name, value) for name, value in prepared.items()
        },
        "pass_ledger": dict(pass_ledger),
        "performance_ledger": dict(performance_ledger),
        "provenance": dict(provenance),
        "diagnostics": dict(diagnostics),
        "per_variant_panel": panel,
        "terminal_status": "complete",
    }
    if variant_layer is not None:
        manifest["variant_layer"] = dict(variant_layer)
    return GeneralizedGxEVariantReferenceArtifactV1(
        manifest=manifest,
        **{
            name: prepared.get(name)
            for name in (*_REQUIRED_ARRAY_NAMES, *_OPTIONAL_ARRAY_NAMES)
        },
    )


def _canonical_native_pass_ledger(
    value: Mapping[str, Any], *, num_variants: int
) -> dict[str, int]:
    ledger = dict(value)
    canonical_names = {
        "planned_reference_genotype_passes",
        "observed_reference_genotype_passes",
        "planned_retained_variant_visits",
        "observed_retained_variant_visits",
        "duplicate_retained_variant_visits",
        "pass1_decoded_blocks",
        "pass2_decoded_blocks",
        "retry_count",
        "repair_count",
        "fallback_count",
        "integrity_failure_count",
    }
    if canonical_names <= set(ledger):
        return {name: int(ledger[name]) for name in canonical_names}
    block_reads = ledger.get("observed_block_reads")
    if (
        isinstance(block_reads, bool)
        or not isinstance(block_reads, int)
        or block_reads < 2
        or block_reads % 2 != 0
    ):
        raise ValueError("native block-read ledger cannot be split across two passes")
    result = {
        "planned_reference_genotype_passes": int(
            ledger.get("planned_reference_genotype_passes", -1)
        ),
        "observed_reference_genotype_passes": int(
            ledger.get("observed_reference_genotype_passes", -1)
        ),
        "planned_retained_variant_visits": int(
            ledger.get("planned_retained_variant_visits", -1)
        ),
        "observed_retained_variant_visits": int(
            ledger.get("observed_retained_variant_visits", -1)
        ),
        "duplicate_retained_variant_visits": int(
            ledger.get("duplicate_variant_visits", -1)
        ),
        "pass1_decoded_blocks": block_reads // 2,
        "pass2_decoded_blocks": block_reads // 2,
        "retry_count": int(ledger.get("retry_count", -1)),
        "repair_count": int(ledger.get("repair_count", -1)),
        "fallback_count": int(ledger.get("fallback_count", -1)),
        "integrity_failure_count": int(ledger.get("integrity_failures", -1)),
    }
    if (
        result["observed_reference_genotype_passes"] != 2
        or result["observed_retained_variant_visits"] != 2 * num_variants
    ):
        raise ValueError("native result is not a complete two-pass execution")
    return result


def build_generalized_gxe_variant_reference_from_native_v1(
    native_result: Any,
    *,
    axes: Mapping[str, Any],
    annotations: np.ndarray,
    probe_spec: GlobalVariantProbeSpec,
    genotype_scale_plan: GenotypeScalePlanV1 | Mapping[str, Any],
    performance_ledger: Mapping[str, Any],
    provenance: Mapping[str, Any],
    diagnostics: Mapping[str, Any],
    include_directional_panel: bool = False,
    mode: str = "summary",
    basis: np.ndarray | None = None,
    variant_identifiers: Mapping[str, Sequence[Any]] | None = None,
    fixed_basis: np.ndarray | None = None,
) -> GeneralizedGxEVariantReferenceArtifactV1:
    """Publishable adapter from the Stage 06 native result, without genotypes.

    When the native run formed the variant layer, the reference stores it
    (summit.ldscore.generalized_gxe_variant_layer) with the annotations and
    ``variant_identifiers``: ``ids``, ``chromosomes``, ``positions``,
    ``counted_alleles`` and ``other_alleles``, one per SNP.

    ``basis`` is the reference's ``N x Q`` context basis on its retained
    samples.  When supplied, its context fourth moments are published so that
    fits can form the study same-person term from aggregates.  With
    ``fixed_basis``, the orthonormal basis of the covariates the build
    residualized on, the covariate-projection moments are published too
    (summit.context.spec.ContextProjectionMoments); a fit then carries the
    reference to a study with the projection-corrected transport.

    The block numerators come from the native result's block sums when the
    run accumulated them over the inference blocks (``variant_group_ids``),
    and otherwise from its per-SNP panel. ``include_directional_panel`` (and
    ``mode="composable"``) also store the panel, which the run must then
    have kept.
    """
    if not isinstance(include_directional_panel, bool):
        raise ValueError("native artifact inclusion policy must be boolean")
    if mode not in GENERALIZED_GXE_VARIANT_REFERENCE_MODES:
        raise ValueError("mode must be 'summary' or 'composable'")
    native_scale = getattr(native_result, "genotype_scale", None)
    if native_scale is not None and not isinstance(native_scale, Mapping):
        raise ValueError("native genotype scale metadata is invalid")
    required = {
        "directed_numerator": "directed_numerator",
        "symmetric_numerator": "symmetric_numerator",
        "genetic_gram": "genetic_gram",
        "same_person": "same_person",
    }
    arrays: dict[str, np.ndarray] = {}
    for output_name, attribute in required.items():
        if not hasattr(native_result, attribute):
            raise ValueError(f"native result lacks {attribute!r}")
        arrays[output_name] = np.asarray(getattr(native_result, attribute))
    directional = getattr(native_result, "directional_ldscores", None)
    store_panel = include_directional_panel or mode == "composable"
    if store_panel and directional is None:
        raise ValueError(
            "the per-SNP panel was requested but the native run did not keep "
            "it; run with a plan that has write_directional_panel=True"
        )
    group_sums = getattr(native_result, "group_directed_numerator", None)
    if group_sums is not None:
        # The native run summed the rows within these blocks as it formed
        # them, so the panel never had to exist.
        block_directed, block_masses, reconstruction_error = (
            generalized_gxe_block_moments_from_group_sums(
                group_directed_numerator=group_sums,
                group_ids=getattr(native_result, "variant_group_ids", None),
                annotations=annotations,
                variant_block_ids=axes["jackknife_blocks"]["variant_block_ids"],
                block_labels=axes["jackknife_blocks"]["block_labels"],
                expected_directed_numerator=np.asarray(
                    native_result.directed_numerator
                ),
            )
        )
    elif directional is not None:
        block_directed, block_masses, reconstruction_error = (
            reduce_generalized_gxe_reference_for_inference(
                directional_ldscores=np.asarray(directional),
                annotations=annotations,
                variant_block_ids=axes["jackknife_blocks"]["variant_block_ids"],
                block_labels=axes["jackknife_blocks"]["block_labels"],
                expected_directed_numerator=np.asarray(
                    native_result.directed_numerator
                ),
            )
        )
    else:
        raise ValueError(
            "native result has neither block sums nor the per-SNP panel; run "
            "it with variant_group_ids set to the jackknife blocks"
        )
    arrays["block_directed_numerator"] = block_directed
    arrays["block_annotation_mass"] = block_masses
    if store_panel:
        arrays["directional_ldscores"] = np.asarray(directional)
    if mode == "composable":
        component_diagonal = getattr(
            native_result, "component_kernel_diagonal", None
        )
        if component_diagonal is None:
            raise ValueError(
                "composable native result lacks component kernel diagonals"
            )
        arrays["annotations"] = np.asarray(annotations)
        arrays["component_kernel_diagonal"] = np.asarray(
            component_diagonal
        )
    arrays["affine_mean"] = np.asarray(getattr(native_result, "affine_mean"))
    arrays["affine_inverse_scale"] = np.asarray(
        getattr(native_result, "affine_inverse_scale")
    )
    if basis is not None:
        values = np.asarray(basis, dtype=np.float64)
        expected_shape = (
            int(axes["samples"]["count"]),
            len(axes["basis"]["names"]),
        )
        if values.shape != expected_shape:
            raise ValueError(
                "reference basis must have one row per retained sample and one "
                "column per basis name"
            )
        arrays["context_fourth_moments"] = _context_fourth_moments(values)
        arrays["context_second_moments"] = _context_second_moments(values)
        if fixed_basis is not None:
            fixed = np.asarray(fixed_basis, dtype=np.float64)
            if fixed.shape != (values.shape[0], int(axes["fixed_effects"]["rank"])):
                raise ValueError(
                    "reference fixed basis must have one row per retained sample and "
                    "one column per fixed effect"
                )
            arrays.update(context_projection_moments(values, fixed).arrays())
    elif fixed_basis is not None:
        raise ValueError("the projection moments need the reference basis too")
    probe_columns = getattr(native_result, "probe_directed_numerator", None)
    if probe_columns is not None:
        arrays["probe_directed_numerator"] = np.asarray(probe_columns)
    layer_record = None
    layer_diagnostics: dict[str, Any] = {}
    if getattr(native_result, "variant_intercept", None) is not None:
        if variant_identifiers is None:
            raise ValueError(
                "the variant layer needs the variant identifiers (IDs, chromosomes, "
                "positions and alleles)"
            )
        layer_arrays, layer_record, layer_diagnostics = build_variant_layer(
            intercepts=native_result.variant_intercept,
            strata=native_result.variant_stratum,
            edges=native_result.variant_stratum_edges,
            stratum_sums=native_result.stratum_directed_numerator,
            partition_ids=native_result.variant_partition_ids,
            annotations=np.asarray(annotations, dtype=np.float64),
            same_person=np.asarray(native_result.same_person),
            masses=np.asarray(axes["annotations"]["masses"], dtype=np.float64),
            residual_rank=int(axes["fixed_effects"]["residual_rank"]),
            pair_count=len(axes["pairs"]["table"]),
            identifiers=variant_identifiers,
            projection_cross=arrays.get("projection_cross_moments"),
        )
        arrays.update(layer_arrays)
        arrays["annotations"] = np.asarray(annotations)
        if getattr(native_result, "third_moment_cubic", None) is not None:
            for name in THIRD_MOMENT_ARRAY_NAMES:
                arrays[name] = np.asarray(getattr(native_result, name))
            layer_record["third_moments"] = third_moment_record(probe_spec.probe_count)
    telemetry = dict(getattr(native_result, "telemetry", {}) or {})
    precision = str(telemetry.get("target_precision", "fp64"))
    chunk = telemetry.get("target_person_chunk")
    build_record = reference_build_record(
        probe_count=probe_spec.probe_count,
        root_seed=probe_spec.root_seed,
        probe_offset=probe_spec.probe_offset,
        target_precision=precision,
        target_person_chunk=int(chunk) if chunk else None,
        probe_column_diagnostic=probe_columns is not None,
        target_accumulation=telemetry.get("target_accumulation"),
        same_person_control_variate=(
            (telemetry.get("same_person_control_variate") or {}).get("method")
        ),
    )
    if telemetry.get("same_person_control_variate"):
        build_record["same_person_control_variate_diagnostics"] = {
            name: value
            for name, value in dict(telemetry["same_person_control_variate"]).items()
            if name != "method"
        }
    if precision == "fp32":
        fp32 = dict(telemetry.get("fp32_target", {}))
        build_record["fp32_integrity"] = {
            name: fp32[name]
            for name in (
                "integrity_policy",
                "checksum_lambda",
                "maximum_checksum_ratio",
                "checked_columns",
                "recomputed_columns",
                "material_columns",
            )
            if name in fp32
        }
    raw_ledger = getattr(native_result, "ledger", None)
    if not isinstance(raw_ledger, Mapping):
        raise ValueError("native result lacks a pass ledger")
    pass_ledger = _canonical_native_pass_ledger(
        raw_ledger,
        num_variants=int(axes["variants"]["count"]),
    )
    diagnostic_record = dict(diagnostics)
    if basis is not None and "context_fourth_moments_standardized" not in diagnostic_record:
        diagnostic_record["context_fourth_moments_standardized"] = (
            context_fourth_moment_diagnostics(
                np.asarray(basis, dtype=np.float64),
                tuple(axes["basis"]["names"]),
                stacklevel=2,
            )
        )
    diagnostic_record["block_reconstruction_error"] = reconstruction_error
    if layer_record is not None:
        diagnostic_record["variant_layer"] = layer_diagnostics
    diagnostic_record["minimum_deleted_annotation_mass"] = float(
        np.min(np.asarray(axes["annotations"]["masses"])[None, :] - block_masses)
    )
    return build_generalized_gxe_variant_reference_v1(
        axes=axes,
        probe_spec=probe_spec,
        genotype_scale_plan=(
            native_scale if native_scale is not None else genotype_scale_plan
        ),
        arrays=arrays,
        pass_ledger=pass_ledger,
        performance_ledger=performance_ledger,
        provenance=provenance,
        diagnostics=diagnostic_record,
        mode=mode,
        reference_build=build_record,
        variant_layer=layer_record,
    )


def derive_generalized_gxe_reference_v1(
    reference: GeneralizedGxEVariantReferenceArtifactV1,
    *,
    arrays: Mapping[str, np.ndarray | None],
    masses: np.ndarray | None = None,
    blocks: tuple[np.ndarray, Sequence[str]] | None = None,
    manifest_updates: Mapping[str, Any] | None = None,
) -> GeneralizedGxEVariantReferenceArtifactV1:
    """A reference derived from ``reference`` without genotypes: target restrictions and block merges.

    ``arrays`` replaces arrays (None removes one), ``masses`` the annotation
    masses, ``blocks`` (block of each SNP, block labels) the jackknife blocks;
    ``manifest_updates`` adds records to the manifest.
    """
    manifest = _strict_json_loads(canonical_json(reference.manifest))
    values: dict[str, np.ndarray] = dict(_artifact_arrays(reference))
    for name, value in arrays.items():
        if value is None:
            values.pop(name, None)
        else:
            values[name] = value
    if masses is not None:
        manifest["axes"]["annotations"]["masses"] = [float(value) for value in masses]
    if blocks is not None:
        block_ids, labels = blocks
        manifest["axes"]["jackknife_blocks"] = {
            "variant_block_ids": [int(value) for value in block_ids],
            "block_labels": list(labels),
        }
        manifest["jackknife"]["num_blocks"] = len(labels)
        manifest["jackknife"]["block_labels"] = list(labels)
    manifest.update(dict(manifest_updates or {}))
    manifest["numeric_arrays"] = {
        name: _array_metadata(
            name,
            np.asarray(value) if name in _TYPED_ARRAY_DTYPES
            else np.asarray(value, dtype=np.float64),
        )
        for name, value in values.items()
    }
    return GeneralizedGxEVariantReferenceArtifactV1(
        manifest=manifest,
        **{
            name: values.get(name)
            for name in (*_REQUIRED_ARRAY_NAMES, *_OPTIONAL_ARRAY_NAMES)
        },
    )


def add_reference_projection_moments_v1(
    reference: GeneralizedGxEVariantReferenceArtifactV1,
    basis: np.ndarray,
    fixed_basis: np.ndarray,
) -> GeneralizedGxEVariantReferenceArtifactV1:
    """A copy of ``reference`` with its covariate-projection moments, without genotypes.

    For references built before the build recorded them (20 December 2026).
    ``basis`` (N x Q) and ``fixed_basis`` (N x r, orthonormal) must be the ones the
    build used, on its retained samples in order; the basis is checked against
    the stored context second moments.
    """
    values = np.asarray(basis, dtype=np.float64)
    fixed = np.asarray(fixed_basis, dtype=np.float64)
    axes = reference.manifest["axes"]
    if values.shape != (reference.n_samples, len(axes["basis"]["names"])):
        raise ValueError("basis must have one row per reference sample and one column per basis name")
    if fixed.shape != (reference.n_samples, int(axes["fixed_effects"]["rank"])):
        raise ValueError("fixed basis must have one row per reference sample and one column per fixed effect")
    if reference.context_second_moments is None or not _person_sums_agree(
        _context_second_moments(values), reference.context_second_moments, reference.n_samples
    ):
        raise ValueError("basis does not reproduce the reference's context second moments")
    return derive_generalized_gxe_reference_v1(
        reference, arrays=context_projection_moments(values, fixed).arrays()
    )


def _person_sums_agree(left: Any, right: Any, n_samples: int) -> bool:
    """Whether two Gram matrices ``S = X'X`` summed over the same ``n_samples``
    rows agree up to floating-point summation order.

    Any order of summing ``n`` products gives ``|fl(S_ij) - S_ij| <= gamma_n
    sum_k |x_ki x_kj| <= gamma_n sqrt(S_ii S_jj)`` with ``gamma_n = n u / (1 -
    n u)`` (Cauchy-Schwarz), so two computations differ by at most twice that.
    A different sample set or basis moves the sums by far more (order 1/n).
    """
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != a.shape[1]:
        return False
    if np.array_equal(a, b):
        return True
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return False
    unit = float(np.finfo(np.float64).eps) / 2.0
    terms = float(max(int(n_samples), 1)) + 2.0  # the sum plus the symmetrization
    if terms * unit >= 0.5:
        return False
    gamma = terms * unit / (1.0 - terms * unit)
    diagonal = np.maximum(np.abs(np.diagonal(a)), np.abs(np.diagonal(b)))
    bound = 2.0 * gamma * np.sqrt(np.outer(diagonal, diagonal)) * (1.0 + 4.0 * gamma)
    return bool(np.all(np.abs(a - b) <= bound))


def compose_generalized_gxe_variant_references_v1(
    selections: Sequence[
        tuple[GeneralizedGxEVariantReferenceArtifactV1, Sequence[str]]
    ],
    *,
    variant_block_ids: Sequence[int] | np.ndarray,
    block_labels: Sequence[str],
    mode: str = "summary",
) -> GeneralizedGxEVariantReferenceArtifactV1:
    """Compose selected annotation columns without genotype access."""
    if mode not in GENERALIZED_GXE_VARIANT_REFERENCE_MODES:
        raise ValueError("mode must be 'summary' or 'composable'")
    if not selections:
        raise ValueError("at least one reference selection is required")
    first = selections[0][0]
    if not isinstance(first, GeneralizedGxEVariantReferenceArtifactV1):
        raise TypeError("reference selections must contain generalized references")
    first.verify()
    first_axes = first.manifest["axes"]
    pair_count = len(first.component_index.pair_index)
    compatibility_fields = (
        "randomization",
        "genotype_scale",
        "scientific_contract",
        "feature_convention",
    )
    selected_names: list[str] = []
    selected_masses: list[float] = []
    annotation_columns: list[np.ndarray] = []
    directional_columns: list[np.ndarray] = []
    diagonal_rows: list[np.ndarray] = []
    source_count = 0
    for artifact, requested_names in selections:
        if not isinstance(
            artifact, GeneralizedGxEVariantReferenceArtifactV1
        ):
            raise TypeError(
                "reference selections must contain generalized references"
            )
        artifact.verify()
        if artifact.publication_mode != "composable":
            raise ValueError("reference selection is not composable")
        axes = artifact.manifest["axes"]
        mismatches = []
        if artifact.n_samples != first.n_samples:
            mismatches.append("sample_count")
        if artifact.n_variants != first.n_variants:
            mismatches.append("variant_count")
        if axes["basis"] != first_axes["basis"]:
            mismatches.append("basis_order")
        if axes["pairs"] != first_axes["pairs"]:
            mismatches.append("pair_order")
        if axes["fixed_effects"] != first_axes["fixed_effects"]:
            mismatches.append("fixed_effect_dimensions")
        if axes["residual_components"] != first_axes["residual_components"]:
            mismatches.append("residual_component_order")
        for field in compatibility_fields:
            if artifact.manifest.get(field) != first.manifest.get(field):
                mismatches.append(field)
        if (
            artifact.reference_build.get("target_precision")
            != first.reference_build.get("target_precision")
        ):
            mismatches.append("target_precision")
        if (
            artifact.reference_build.get("same_person_control_variate")
            != first.reference_build.get("same_person_control_variate")
        ):
            mismatches.append("same_person_control_variate")
        if (artifact.manifest.get("relatives") or {}).get("pairs_sha256") != (
            first.manifest.get("relatives") or {}
        ).get("pairs_sha256"):
            mismatches.append("relatives")
        if (artifact.affine_mean is None) != (first.affine_mean is None):
            mismatches.append("genotype_affine_presence")
        if artifact.affine_mean is not None and (
            not np.array_equal(artifact.affine_mean, first.affine_mean)
            or not np.array_equal(
                artifact.affine_inverse_scale,
                first.affine_inverse_scale,
            )
        ):
            mismatches.append("genotype_affine_values")
        if mismatches:
            hint = ""
            if "target_precision" in mismatches:
                # References built before FP32 became the default are FP64,
                # and so are those from builds without the FP32 product (any
                # BLAS but OpenBLAS with the GEMM checks, e.g. MKL).
                hint = (
                    "; the references were built with different target "
                    "precisions (fp32 and fp64): build the newer ones with "
                    "--target-precision fp64 (target_precision=\"fp64\"), or "
                    "rebuild the older ones. Builds without the single-"
                    "precision product (a BLAS other than OpenBLAS) always "
                    "use fp64, so references meant to be composed across "
                    "machines should all use fp64"
                )
            raise ValueError(
                "incompatible generalized reference bundles: "
                + ", ".join(sorted(set(mismatches)))
                + hint
            )
        assert artifact.annotations is not None
        assert artifact.directional_ldscores is not None
        assert artifact.component_kernel_diagonal is not None
        available = artifact.component_index.annotation_names
        requested = tuple(str(value) for value in requested_names)
        if not requested:
            raise ValueError("each reference selection must request annotations")
        for name in requested:
            try:
                annotation = available.index(name)
            except ValueError as exc:
                raise ValueError(f"unknown annotation {name!r}") from exc
            if name in selected_names:
                raise ValueError(f"duplicate composed annotation {name!r}")
            selected_names.append(name)
            selected_masses.append(float(artifact.annotation_masses[annotation]))
            annotation_columns.append(artifact.annotations[:, annotation])
            component_slice = slice(
                annotation * pair_count,
                (annotation + 1) * pair_count,
            )
            directional_columns.append(
                artifact.directional_ldscores[:, :, component_slice]
            )
            diagonal_rows.append(
                artifact.component_kernel_diagonal[component_slice, :]
            )
        source_count += 1

    annotations = np.ascontiguousarray(
        np.column_stack(annotation_columns), dtype=np.float64
    )
    directional = np.ascontiguousarray(
        np.concatenate(directional_columns, axis=2), dtype=np.float64
    )
    component_diagonal = np.ascontiguousarray(
        np.concatenate(diagonal_rows, axis=0), dtype=np.float64
    )
    component_count = directional.shape[2]
    directed = np.einsum(
        "mk,mpr->kpr",
        annotations,
        directional,
        dtype=np.float64,
        optimize=True,
    ).reshape(component_count, component_count)
    block_directed, block_masses, reconstruction_error = (
        reduce_generalized_gxe_reference_for_inference(
            directional_ldscores=directional,
            annotations=annotations,
            variant_block_ids=variant_block_ids,
            block_labels=block_labels,
            expected_directed_numerator=directed,
        )
    )
    symmetric = 0.5 * (directed + directed.T)
    component_masses = np.repeat(
        np.asarray(selected_masses, dtype=np.float64), pair_count
    )
    genetic_gram = (
        float(first.residual_rank**2)
        * symmetric
        / np.outer(component_masses, component_masses)
    )
    same_person = component_diagonal @ component_diagonal.T
    same_person = 0.5 * (same_person + same_person.T)
    axes = serialize_generalized_gxe_inference_axes(
        num_variants=first.n_variants,
        num_samples=first.n_samples,
        basis_names=tuple(first_axes["basis"]["names"]),
        fixed_effect_rank=int(first_axes["fixed_effects"]["rank"]),
        annotation_names=tuple(selected_names),
        annotation_masses=np.asarray(selected_masses, dtype=np.float64),
        variant_block_ids=variant_block_ids,
        block_labels=block_labels,
        residual_component_names=tuple(
            first_axes["residual_components"]["names"]
        ),
    )
    arrays: dict[str, np.ndarray] = {
        "directed_numerator": directed,
        "symmetric_numerator": symmetric,
        "genetic_gram": genetic_gram,
        "block_directed_numerator": block_directed,
        "block_annotation_mass": block_masses,
        "same_person": same_person,
    }
    if first.affine_mean is not None:
        arrays["affine_mean"] = first.affine_mean
        assert first.affine_inverse_scale is not None
        arrays["affine_inverse_scale"] = first.affine_inverse_scale
    # The fourth moments depend only on the shared samples and basis.  They
    # are kept when every source carries them; a source without them (an
    # older artifact) leaves the composition without them.
    # Each source computed them with its own BLAS (another library, CPU or
    # thread count gives other last bits), so they must agree to within the
    # rounding bound of a sum over the shared samples, not bit for bit.
    for name in ("context_fourth_moments", "context_second_moments"):
        values = [getattr(artifact, name) for artifact, _ in selections]
        if all(value is not None for value in values):
            if any(
                not _person_sums_agree(value, values[0], first.n_samples)
                for value in values
            ):
                raise ValueError(
                    f"incompatible generalized reference bundles: {name}"
                )
            arrays[name] = values[0]
    projections = [artifact.context_projection for artifact, _ in selections]
    if all(value is not None for value in projections):
        if any(not value.agrees_with(projections[0]) for value in projections):
            raise ValueError(
                "incompatible generalized reference bundles: projection moments"
            )
        arrays.update(projections[0].arrays())
    if mode == "composable":
        arrays.update(
            {
                "directional_ldscores": directional,
                "annotations": annotations,
                "component_kernel_diagonal": component_diagonal,
            }
        )
    randomization = first.manifest["randomization"]
    probe_spec = GlobalVariantProbeSpec(
        root_seed=int(randomization["root_seed"]),
        probe_offset=int(randomization["probe_offset"]),
        probe_count=int(randomization["probe_count"]),
        namespace=str(randomization["stream_namespace"]),
    )
    zero_phases = {
        name: 0.0 for name in ("pass1", "barrier", "pass2", "finalize")
    }
    composed = build_generalized_gxe_variant_reference_v1(
        axes=axes,
        probe_spec=probe_spec,
        genotype_scale_plan=first.genotype_scale,
        arrays=arrays,
        pass_ledger={
            "construction": "annotation_column_composition_v1",
            "source_bundle_count": source_count,
            "genotype_passes_during_composition": 0,
        },
        performance_ledger={
            "backend": "in_memory_directional_panel_reducer_v1",
            "threads": 1,
            "affinity": {},
            "numa_evidence": {},
            "phase_wall_seconds": dict(zero_phases),
            "phase_cpu_seconds": dict(zero_phases),
            "bytes_read": 0,
            "gemm_dimensions": [],
            "peak_rss_bytes": 0,
            "output_bytes": sum(value.nbytes for value in arrays.values()),
        },
        provenance={
            "construction": "annotation_column_composition_v1",
            "source_bundle_count": source_count,
            "genotype_accessed": False,
        },
        diagnostics={
            "block_reconstruction_error": reconstruction_error,
            "minimum_annotation_mass": float(np.min(selected_masses)),
            "minimum_deleted_annotation_mass": float(
                np.min(
                    np.asarray(selected_masses, dtype=np.float64)[None, :]
                    - block_masses
                )
            ),
            "all_values_finite": True,
        },
        mode=mode,
        # The composed Gram comes from the sources' directional panels, which
        # are probe averages; per-probe numerators do not compose.
        reference_build=_composed_reference_build(
            [artifact for artifact, _names in selections]
        ),
    )
    # The products of related people are the same for every annotation.
    relatives = first.manifest.get("relatives")
    return composed if relatives is None else derive_generalized_gxe_reference_v1(
        composed, arrays={}, manifest_updates={"relatives": relatives}
    )


def _composed_reference_build(
    artifacts: Sequence[GeneralizedGxEVariantReferenceArtifactV1],
) -> dict[str, Any]:
    """Build record of a composition: the first source's, with per-source diagnostics.

    The sources agree on the probe design, precision and control variate
    (checked above).  Each corrected its own numerators, so the control-variate
    diagnostics belong to the sources and are listed one per source.
    """
    record = {
        **artifacts[0].reference_build,
        "probe_column_diagnostic": False,
    }
    record.pop("same_person_control_variate_diagnostics", None)
    if record.get("same_person_control_variate"):
        record["same_person_control_variate_source_diagnostics"] = [
            dict(artifact.reference_build.get(
                "same_person_control_variate_diagnostics", {}
            ))
            for artifact in artifacts
        ]
    return record


def reference_moments_after_deleting_variant_blocks_v1(
    artifact: GeneralizedGxEVariantReferenceArtifactV1,
    blocks: Sequence[str],
    *,
    deletion_normalization: str | None = None,
) -> ReferenceMoments:
    """Subtract fixed full-genome target rows without any genotype access.

    The deleted Gram keeps the retained target mass on its rows and the full
    source mass on its columns.  By default (``"target_source"``) it is the
    rows-by-columns Gram of a fit on the SNPs outside the deleted blocks
    (summit.context.oracle.target_source_gram), not symmetric;
    ``"full_source"`` averages its two orientations and ``"retained"``
    reproduces fits made before 19 December 2026
    (summit.context.oracle.DELETED_GRAM_NORMALIZATIONS).
    """
    if not isinstance(artifact, GeneralizedGxEVariantReferenceArtifactV1):
        raise ValueError("artifact must be a generalized variant-LD-score reference")
    artifact.verify()
    return _reference_moments_after_deleting_variant_blocks_prevalidated_v1(
        artifact, blocks, deletion_normalization=deletion_normalization
    )


def _reference_moments_after_deleting_variant_blocks_prevalidated_v1(
    artifact: GeneralizedGxEVariantReferenceArtifactV1,
    blocks: Sequence[str],
    *,
    deletion_normalization: str | None = None,
) -> ReferenceMoments:
    """Subtract target rows after an enclosing artifact verification."""
    normalization = resolve_deleted_gram_normalization(
        deletion_normalization, target_source=True
    )
    if isinstance(blocks, (str, bytes)):
        raise ValueError("deleted variant blocks must be a sequence")
    requested = tuple(blocks)
    if any(not isinstance(value, str) or not value for value in requested):
        raise ValueError("deleted variant block labels must be nonempty strings")
    if len(set(requested)) != len(requested):
        raise ValueError("deleted variant block labels must be unique")
    unknown = set(requested) - set(artifact.block_labels)
    if unknown:
        raise ValueError(f"unknown variant blocks: {sorted(unknown)}")
    if normalization == "retained" and artifact.target_restriction is not None:
        raise ValueError(
            'deletion_normalization="retained" reproduces fits before 19 December 2026 and does not apply to a '
            "target-restricted reference"
        )
    if not requested:
        return artifact.full_moments
    indices = np.fromiter(
        (artifact.block_labels.index(value) for value in requested),
        dtype=np.int64,
        count=len(requested),
    )
    masses = artifact.annotation_masses
    retained_masses = masses - np.sum(
        artifact.block_annotation_mass[indices], axis=0, dtype=np.float64
    )
    if np.any(retained_masses <= 0.0):
        raise ValueError("variant-block deletion empties an annotation")
    directed = artifact.directed_numerator - np.sum(
        artifact.block_directed_numerator[indices], axis=0, dtype=np.float64
    )
    component_annotations = np.fromiter(
        (entry.annotation_index for entry in artifact.component_index.entries),
        dtype=np.int64,
        count=len(artifact.component_index),
    )
    component_masses = retained_masses[component_annotations]
    if artifact.target_restriction is not None or normalization == "target_source":
        # The replicate is the fit on the retained target SNPs: their rows
        # against every source SNP, plus the full numerator's antisymmetric
        # random-vector noise, so that its expected moments are T theta.
        gram = target_source_gram(
            directed,
            component_masses,
            artifact.source_masses[component_annotations],
            (
                artifact.directed_numerator
                if artifact.target_restriction is None
                else artifact.source_directed_numerator
            ),
            scale=float(artifact.residual_rank**2),
        )
    elif normalization == "full_source":
        # Rows are the retained SNPs; each keeps its frozen LD score over
        # every source SNP, the deleted block's included, so the columns keep
        # the full mass (summit.context.oracle.retained_target_gram).
        gram = retained_target_gram(
            directed,
            component_masses,
            artifact.source_masses[component_annotations],
            scale=float(artifact.residual_rank**2),
        )
    else:
        symmetric = 0.5 * (directed + directed.T)
        gram = (
            float(artifact.residual_rank**2)
            * symmetric
            / np.outer(component_masses, component_masses)
        )
    return ReferenceMoments(
        annotation_masses=retained_masses,
        gram=gram,
        same_person=artifact.same_person,
    )


def write_generalized_gxe_variant_reference_v1(
    artifact: GeneralizedGxEVariantReferenceArtifactV1,
    output: str | Path,
) -> Path:
    """Atomically publish one generalized reference V1 NPZ container."""
    if not isinstance(artifact, GeneralizedGxEVariantReferenceArtifactV1):
        raise ValueError("only the generalized variant-LD-score V1 artifact is accepted")
    artifact.verify()
    if artifact.publication_mode == "composable":
        warnings.warn(
            "--mode composable writes sample-aligned generalized GxE "
            "component kernel diagonals; this artifact should not be "
            "publicly shared (yet).",
            UserWarning,
            stacklevel=2,
        )
    arrays = _artifact_arrays(artifact)
    manifest_json = np.asarray(canonical_json(artifact.manifest))
    path = Path(output)
    if not path.name.endswith(GENERALIZED_GXE_VARIANT_REFERENCE_V1_SUFFIX):
        path = Path(str(path) + GENERALIZED_GXE_VARIANT_REFERENCE_V1_SUFFIX)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            writer = (
                np.savez
                if artifact.publication_mode == "composable"
                else np.savez_compressed
            )
            writer(
                handle,
                manifest_json=manifest_json,
                **arrays,
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_name, path)
        os.unlink(temporary_name)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return path


def load_generalized_gxe_variant_reference_v1(
    path: str | Path,
) -> GeneralizedGxEVariantReferenceArtifactV1:
    """Load only the distinct generalized variant-LD-score artifact family."""
    source = Path(path)
    if not source.name.endswith(GENERALIZED_GXE_VARIANT_REFERENCE_V1_SUFFIX):
        raise ValueError("generalized variant-LD-score loader requires its V1 suffix")
    try:
        with np.load(source, allow_pickle=False) as archive:
            if "manifest_json" not in archive.files:
                raise ValueError("generalized reference manifest is missing")
            manifest_value = np.asarray(archive["manifest_json"])
            if manifest_value.shape != () or manifest_value.dtype.kind not in "US":
                raise ValueError("generalized reference manifest is invalid")
            manifest_text = str(manifest_value.item())
            if len(manifest_text.encode("utf-8")) > 16 * 1024 * 1024:
                raise ValueError("generalized reference manifest is too large")
            manifest = _strict_json_loads(manifest_text)
            if manifest.get("kind") != GENERALIZED_GXE_VARIANT_REFERENCE_KIND:
                raise ValueError(
                    "other artifact families are not generalized variant LD scores"
                )
            metadata = manifest.get("numeric_arrays")
            if not isinstance(metadata, Mapping):
                raise ValueError("generalized reference numeric metadata is missing")
            names = set(metadata)
            required = set(_REQUIRED_ARRAY_NAMES)
            optional = set(_OPTIONAL_ARRAY_NAMES)
            if not required <= names or not names <= required | optional:
                raise ValueError("generalized reference numeric member set is invalid")
            expected_members = {"manifest_json", *names}
            observed_members = set(archive.files)
            if expected_members != observed_members:
                raise ValueError("generalized reference container key mismatch")
            arrays: dict[str, np.ndarray] = {}
            for name, record in metadata.items():
                expected_dtype = "float64"
                if name in _TYPED_ARRAY_DTYPES and isinstance(record, Mapping):
                    expected_dtype = str(record.get("dtype"))
                    allowed = _TYPED_ARRAY_DTYPES[name]
                    try:
                        stored = np.dtype(expected_dtype)
                    except TypeError as exc:
                        raise ValueError(f"generalized array metadata {name!r} is invalid") from exc
                    if (stored.kind != "S") if allowed == "S" else (stored != allowed):
                        raise ValueError(f"generalized array metadata {name!r} is invalid")
                if (
                    not isinstance(record, Mapping)
                    or record.get("dtype") != expected_dtype
                    or record.get("order") != "C"
                    or not isinstance(record.get("shape"), list)
                ):
                    raise ValueError(f"generalized array metadata {name!r} is invalid")
                shape = tuple(record["shape"])
                if any(
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                    for value in shape
                ):
                    raise ValueError(f"generalized array shape {name!r} is invalid")
                value = np.asarray(archive[name])
                if value.dtype != np.dtype(expected_dtype) or value.shape != shape:
                    raise ValueError(
                        f"generalized reference array {name!r} disagrees with metadata"
                    )
                # np.load has already materialized an owning array.  The
                # artifact constructor makes the sole defensive ownership
                # copy after the archive closes.
                arrays[name] = value
    except (OSError, ValueError) as exc:
        if isinstance(exc, ValueError) and (
            str(exc).startswith(_FAMILY)
            or "generalized" in str(exc)
            or "sample-probe" in str(exc)
        ):
            raise
        raise ValueError("not a valid generalized variant-LD-score artifact") from exc
    return GeneralizedGxEVariantReferenceArtifactV1(
        manifest=manifest,
        **{
            name: arrays.get(name)
            for name in (*_REQUIRED_ARRAY_NAMES, *_OPTIONAL_ARRAY_NAMES)
        },
    )
