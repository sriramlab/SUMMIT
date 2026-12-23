"""Annotation masses: the column sums of a SNP annotation matrix, rounded once.

A SUMMIT-GxE reference and a trait summary must carry bit-identical masses, because the fit divides both sides' sums by
them and checks that they agree exactly. Floating-point sums depend on the order of the additions, and the reference
and the trait summary add up the same annotations along different paths (a long-double running sum, pairwise sums,
scatter-adds over deletion groups). 0/1 memberships sum to integers exactly in any order, but fractional weights
(continuous annotations such as those of baseline-LD) do not, and the two sides then differ in the last bits.

Every mass is therefore the correctly rounded value of the exact sum (``math.fsum``), which does not depend on the order
or grouping of the terms, so all paths give the same bits. A column of integers whose partial sums stay below 2**53 is
summed exactly by NumPy in any order and takes that faster route; its value is the same.
"""
from __future__ import annotations

import math

import numpy as np

_EXACT_INTEGER_LIMIT = float(2 ** 53)

LEGACY_MASSES_MESSAGE = (
    "the annotation masses of the reference and the trait summary differ only in the last bits: one of them was built "
    "before SUMMIT summed fractional annotation weights exactly; rebuild the older one (usually the reference) with "
    "this version")


def _matrix(values: object) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError("annotation masses need an (SNPs, annotations) matrix")
    if not np.all(np.isfinite(array)):
        raise ValueError("annotation weights must be finite")
    return array


def _integer_columns(array: np.ndarray) -> np.ndarray:
    """Columns that NumPy sums exactly in any order: integers whose partial sums stay below 2**53."""
    if array.shape[0] == 0:
        return np.ones(array.shape[1], dtype=bool)
    integral = np.all(array == np.rint(array), axis=0)
    bound = np.max(np.abs(array), axis=0) * float(array.shape[0])
    return integral & (bound < _EXACT_INTEGER_LIMIT)


def _column_sums(array: np.ndarray, integer: np.ndarray) -> np.ndarray:
    out = np.zeros(array.shape[1], dtype=np.float64)
    if array.shape[0] == 0:
        return out
    if np.any(integer):
        out[integer] = np.sum(array[:, integer], axis=0, dtype=np.float64)
    for column in np.flatnonzero(~integer):
        out[column] = math.fsum(array[:, column].tolist())
    return out


def annotation_masses(annotations: object) -> np.ndarray:
    """Masses (K,) of an (M, K) annotation matrix: each column's exact sum, rounded once to binary64."""
    array = _matrix(annotations)
    return _column_sums(array, _integer_columns(array))


def group_annotation_masses(annotations: object, group_ids: object, n_groups: int | None = None) -> np.ndarray:
    """Masses (J, K) of the SNPs of each group: row j sums the rows whose group ID is j, rounded once.

    ``group_ids`` are integers 0..J-1 (any order); groups without SNPs get zero mass.
    """
    array = _matrix(annotations)
    ids = np.asarray(group_ids)
    if ids.shape != (array.shape[0],) or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("group IDs must be one integer per SNP")
    ids = ids.astype(np.int64, copy=False)
    count = (int(ids.max()) + 1 if ids.size else 0) if n_groups is None else int(n_groups)
    if ids.size and (ids.min() < 0 or ids.max() >= count):
        raise ValueError("group IDs fall outside the groups")
    out = np.zeros((count, array.shape[1]), dtype=np.float64)
    if not ids.size:
        return out
    integer = _integer_columns(array)
    if np.all(np.diff(ids) >= 0):
        ordered, sorted_ids = array, ids
    else:
        order = np.argsort(ids, kind="stable")
        ordered, sorted_ids = array[order], ids[order]
    present, starts = np.unique(sorted_ids, return_index=True)
    stops = np.append(starts[1:], sorted_ids.size)
    for group, start, stop in zip(present.tolist(), starts.tolist(), stops.tolist()):
        out[group] = _column_sums(ordered[start:stop], integer)
    return out


def differ_only_in_rounding(left: object, right: object, *, relative: float = 1.0e-12) -> bool:
    """True when two mass arrays of one shape differ, but by no more than summation order explains."""
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape or np.array_equal(a, b) or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return False
    scale = np.maximum(np.maximum(np.abs(a), np.abs(b)), np.finfo(np.float64).tiny)
    return bool(np.all(np.abs(a - b) <= relative * scale))


def without_variation(mean: object, inverse_scale: object) -> np.ndarray:
    """Which variants have calls that are all the same (or all missing) among a reference's people. Its standardization
    gives them mean 0, 1 or 2 and scale 1."""
    mean = np.asarray(mean)
    return (np.asarray(inverse_scale) == 1.0) & ((mean == 0.0) | (mean == 1.0) | (mean == 2.0))


def weights_of_varying_variants(annotations: object, mean: object, inverse_scale: object) -> np.ndarray:
    """The annotations with weight 0 for the variants `without_variation`. Their standardized columns are 0, so they
    keep their rows and count in no mass. The input itself is returned when every weighted variant varies."""
    return weights_without(annotations, without_variation(mean, inverse_scale))


def weights_without(annotations: object, flat: np.ndarray) -> np.ndarray:
    """The annotations with weight 0 in the rows ``flat`` (one truth value per variant); the input itself when those
    rows have no weight."""
    weights = np.asarray(annotations, dtype=np.float64)
    if flat.shape != weights.shape[:1]:
        raise ValueError("annotations and the reference's standardization have different variants")
    if not np.any(weights[flat]):
        return weights
    weights = weights.copy()
    weights[flat] = 0.0
    return weights


def matches_annotation_masses(masses: object, annotations: object, *, relative: float = 0.0) -> bool:
    """Whether ``masses`` are the column sums of ``annotations``, summed exactly (``annotation_masses``) or by NumPy along
    the SNP axis (how references were built before), within ``relative`` (0: bit for bit).

    For consistency checks inside one build (stored annotations against stored masses), which must keep accepting
    artifacts and callers that sum with NumPy. Agreement between a reference and a trait summary is not such a check:
    both sides must use ``annotation_masses``.
    """
    masses = np.asarray(masses, dtype=np.float64)
    array = _matrix(annotations)
    if masses.shape != (array.shape[1],):
        return False
    for candidate in (annotation_masses(array), np.sum(array, axis=0, dtype=np.float64)):
        if np.array_equal(masses, candidate) or (relative > 0.0
                                                 and np.allclose(masses, candidate, rtol=relative, atol=0.0)):
            return True
    return False
