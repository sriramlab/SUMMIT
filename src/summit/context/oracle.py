"""Dense and small-matrix oracles for unified contextual covariance.

All functions in this module are correctness references.  They intentionally
materialize dense projectors and kernels and must not be used for production
genome-wide workloads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .masses import annotation_masses
from .spec import (
    ContextComponentIndex,
    ContextPairIndex,
    ContextProjectionMoments,
    context_fourth_moments,
    context_projection_moments,
    context_second_moments,
    owned_readonly_array,
    validate_context_fourth_moments,
    validate_context_second_moments,
)
from .spec import validate_sample_rows as _sample_rows


@dataclass(frozen=True)
class ProjectorResult:
    projector: np.ndarray
    fixed_basis: np.ndarray
    rank: int
    residual_rank: int
    singular_values: np.ndarray
    tolerance: float
    maximum_leverage: float

    def __post_init__(self) -> None:
        for name in ("projector", "fixed_basis", "singular_values"):
            object.__setattr__(self, name, owned_readonly_array(getattr(self, name)))


@dataclass(frozen=True)
class ResidualMoments:
    rhs: np.ndarray
    traces: np.ndarray
    gram: np.ndarray

    def __post_init__(self) -> None:
        for name in ("rhs", "traces", "gram"):
            object.__setattr__(self, name, owned_readonly_array(getattr(self, name)))


@dataclass(frozen=True)
class DenseNormalEquations:
    matrix: np.ndarray
    rhs: np.ndarray
    traces: np.ndarray
    component_names: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "component_names", tuple(self.component_names))
        for name in ("matrix", "rhs", "traces"):
            object.__setattr__(self, name, owned_readonly_array(getattr(self, name)))


@dataclass(frozen=True)
class SymmetricRankDiagnostics:
    symmetry_error: float
    eigenvalues: np.ndarray
    singular_values: np.ndarray
    rank: int
    condition_number: float
    tolerance: float
    null_space: np.ndarray

    def __post_init__(self) -> None:
        for name in ("eigenvalues", "singular_values", "null_space"):
            object.__setattr__(self, name, owned_readonly_array(getattr(self, name)))


def _finite_float64(name: str, value: object, ndim: int | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional; got {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values.")
    return array


def rank_revealing_projector(
    fixed_effects: object, *, rtol: float | None = None
) -> ProjectorResult:
    """Build ``P=I-UU'`` by a deterministic rank-revealing SVD."""
    design = _finite_float64("fixed_effects", fixed_effects, ndim=2)
    n_samples, n_columns = design.shape
    if n_samples < 2:
        raise ValueError("At least two samples are required.")
    if n_columns == 0:
        singular = np.empty(0, dtype=np.float64)
        basis = np.empty((n_samples, 0), dtype=np.float64)
        tolerance = 0.0
    else:
        u, singular, _ = np.linalg.svd(design, full_matrices=False)
        scale = float(singular[0]) if singular.size else 0.0
        if rtol is None:
            tolerance = max(design.shape) * np.finfo(np.float64).eps * scale
        else:
            rtol = float(rtol)
            if not np.isfinite(rtol) or rtol <= 0.0:
                raise ValueError("rtol must be finite and positive.")
            tolerance = rtol * scale
        rank = int(np.sum(singular > tolerance))
        basis = np.ascontiguousarray(u[:, :rank], dtype=np.float64)
    rank = basis.shape[1]
    projector = np.eye(n_samples, dtype=np.float64) - basis @ basis.T
    projector = 0.5 * (projector + projector.T)
    leverage = np.sum(basis * basis, axis=1) if rank else np.zeros(n_samples)
    return ProjectorResult(
        projector=projector,
        fixed_basis=basis,
        rank=rank,
        residual_rank=n_samples - rank,
        singular_values=singular,
        tolerance=float(tolerance),
        maximum_leverage=float(np.max(leverage, initial=0.0)),
    )


def project_normalize_phenotype(
    phenotype: object, projector: ProjectorResult
) -> np.ndarray:
    raw = _finite_float64("phenotype", phenotype, ndim=1)
    if raw.shape[0] != projector.projector.shape[0]:
        raise ValueError("Phenotype and projector sample counts differ.")
    if projector.residual_rank < 1:
        raise ValueError(
            "The fixed-effect design leaves no residual degrees of freedom."
        )
    projected = projector.projector @ raw
    sum_squares = float(projected @ projected)
    # A relative threshold preserves the declared raw-scale estimand under a
    # change of phenotype units.  Zero input still fails because both sides
    # are exactly zero.
    minimum = np.finfo(np.float64).eps * float(raw @ raw)
    if not np.isfinite(sum_squares) or sum_squares <= minimum:
        raise ValueError("Phenotype has zero or invalid residual variance.")
    normalized = projected * np.sqrt(projector.residual_rank / sum_squares)
    return np.asarray(normalized, dtype=np.float64)


def common_scale_features(
    genotype: object, basis: object, projector: object
) -> np.ndarray:
    """Return a ``(Q,N,M)`` array of ``P diag(phi_q) G`` features."""
    genotype_array = _finite_float64("genotype", genotype, ndim=2)
    basis_array = _finite_float64("basis", basis, ndim=2)
    projector_array = _finite_float64("projector", projector, ndim=2)
    n_samples, _ = genotype_array.shape
    if basis_array.shape[0] != n_samples:
        raise ValueError("Basis and genotype sample counts differ.")
    if projector_array.shape != (n_samples, n_samples):
        raise ValueError("Projector shape is incompatible with genotype samples.")
    result = np.empty(
        (basis_array.shape[1], n_samples, genotype_array.shape[1]),
        dtype=np.float64,
    )
    for q in range(basis_array.shape[1]):
        result[q] = projector_array @ (basis_array[:, q, None] * genotype_array)
    return result


def validate_annotations(
    annotations: object, n_variants: int, n_annotations: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    weights = _finite_float64("annotations", annotations, ndim=2)
    if weights.shape[0] != n_variants:
        raise ValueError("Annotation and genotype variant counts differ.")
    if n_annotations is not None and weights.shape[1] != n_annotations:
        raise ValueError("Annotation count does not match the component index.")
    if np.any(weights < 0.0):
        raise ValueError("Annotation weights must be non-negative.")
    masses = annotation_masses(weights)
    if np.any(masses <= 0.0):
        raise ValueError("Every annotation must have positive mass.")
    return np.ascontiguousarray(weights), masses


def dense_genetic_kernels(
    features: object,
    annotations: object,
    components: ContextComponentIndex,
) -> np.ndarray:
    features_array = _finite_float64("features", features, ndim=3)
    q_count, n_samples, n_variants = features_array.shape
    if q_count != components.pair_index.num_basis:
        raise ValueError("Feature basis dimension does not match component index.")
    weights, masses = validate_annotations(
        annotations, n_variants, len(components.annotation_names)
    )
    kernels = np.empty((len(components), n_samples, n_samples), dtype=np.float64)
    for component in components.entries:
        weight = weights[:, component.annotation_index]
        left = features_array[component.q] * weight[None, :]
        if component.q == component.r:
            kernel = left @ features_array[component.q].T
        else:
            kernel = (
                left @ features_array[component.r].T
                + (features_array[component.r] * weight[None, :])
                @ features_array[component.q].T
            )
        kernels[component.index] = kernel / masses[component.annotation_index]
    return kernels


def dense_residual_kernels(projector: object, residual_basis: object) -> np.ndarray:
    projector_array = _finite_float64("projector", projector, ndim=2)
    basis = _finite_float64("residual_basis", residual_basis, ndim=2)
    n_samples = projector_array.shape[0]
    if projector_array.shape[1] != n_samples or basis.shape[0] != n_samples:
        raise ValueError("Residual basis and projector shapes are incompatible.")
    kernels = np.empty((basis.shape[1], n_samples, n_samples), dtype=np.float64)
    for h in range(basis.shape[1]):
        kernels[h] = (projector_array * basis[:, h][None, :]) @ projector_array
    return kernels


def kernel_gram(kernels: object) -> np.ndarray:
    array = _finite_float64("kernels", kernels, ndim=3)
    return np.einsum("aij,bij->ab", array, array, optimize=True)


def kernel_rhs(kernels: object, phenotype: object) -> np.ndarray:
    array = _finite_float64("kernels", kernels, ndim=3)
    y = _finite_float64("phenotype", phenotype, ndim=1)
    if array.shape[1:] != (y.size, y.size):
        raise ValueError("Kernel and phenotype sample dimensions differ.")
    return np.einsum("i,aij,j->a", y, array, y, optimize=True)


def kernel_traces(kernels: object) -> np.ndarray:
    array = _finite_float64("kernels", kernels, ndim=3)
    return np.trace(array, axis1=1, axis2=2)


def dense_normal_equations(
    genetic_kernels: object,
    residual_kernels: object,
    phenotype: object,
    genetic_names: Sequence[str],
    residual_names: Sequence[str],
) -> DenseNormalEquations:
    genetic = _finite_float64("genetic_kernels", genetic_kernels, ndim=3)
    residual = _finite_float64("residual_kernels", residual_kernels, ndim=3)
    if genetic.shape[1:] != residual.shape[1:]:
        raise ValueError("Genetic and residual kernels use different samples.")
    if (
        len(genetic_names) != genetic.shape[0]
        or len(residual_names) != residual.shape[0]
    ):
        raise ValueError("Kernel names do not match kernel counts.")
    all_kernels = np.concatenate([genetic, residual], axis=0)
    return DenseNormalEquations(
        matrix=kernel_gram(all_kernels),
        rhs=kernel_rhs(all_kernels, phenotype),
        traces=kernel_traces(all_kernels),
        component_names=tuple(genetic_names) + tuple(residual_names),
    )


def contextual_scores(
    features: object, phenotype: object, residual_rank: int
) -> np.ndarray:
    feature_array = _finite_float64("features", features, ndim=3)
    y = _finite_float64("phenotype", phenotype, ndim=1)
    if feature_array.shape[1] != y.size:
        raise ValueError("Feature and phenotype sample counts differ.")
    if residual_rank < 1:
        raise ValueError("residual_rank must be positive.")
    return np.einsum("qnm,n->qm", feature_array, y, optimize=True) / np.sqrt(
        residual_rank
    )


def genetic_rhs_from_scores(
    scores: object,
    annotations: object,
    components: ContextComponentIndex,
    residual_rank: int,
) -> np.ndarray:
    score_array = _finite_float64("scores", scores, ndim=2)
    if score_array.shape[0] != components.pair_index.num_basis:
        raise ValueError("Score basis dimension does not match component index.")
    weights, masses = validate_annotations(
        annotations, score_array.shape[1], len(components.annotation_names)
    )
    rhs = np.empty(len(components), dtype=np.float64)
    for component in components.entries:
        products = score_array[component.q] * score_array[component.r]
        numerator = (
            residual_rank
            * component.kernel_factor
            * np.dot(weights[:, component.annotation_index], products)
        )
        rhs[component.index] = numerator / masses[component.annotation_index]
    return rhs


def genetic_trace_from_features(
    features: object, annotations: object, components: ContextComponentIndex
) -> np.ndarray:
    feature_array = _finite_float64("features", features, ndim=3)
    weights, masses = validate_annotations(
        annotations, feature_array.shape[2], len(components.annotation_names)
    )
    result = np.empty(len(components), dtype=np.float64)
    for component in components.entries:
        per_variant = np.einsum(
            "nm,nm->m",
            feature_array[component.q],
            feature_array[component.r],
            optimize=True,
        )
        result[component.index] = (
            component.kernel_factor
            * np.dot(weights[:, component.annotation_index], per_variant)
            / masses[component.annotation_index]
        )
    return result


def genetic_residual_cross_traces(
    features: object,
    residual_basis: object,
    annotations: object,
    components: ContextComponentIndex,
) -> np.ndarray:
    feature_array = _finite_float64("features", features, ndim=3)
    basis = _finite_float64("residual_basis", residual_basis, ndim=2)
    if basis.shape[0] != feature_array.shape[1]:
        raise ValueError("Residual basis and features use different samples.")
    weights, masses = validate_annotations(
        annotations, feature_array.shape[2], len(components.annotation_names)
    )
    result = np.empty((len(components), basis.shape[1]), dtype=np.float64)
    for component in components.entries:
        weight = weights[:, component.annotation_index]
        for h in range(basis.shape[1]):
            per_variant = np.einsum(
                "nm,n,nm->m",
                feature_array[component.q],
                basis[:, h],
                feature_array[component.r],
                optimize=True,
            )
            result[component.index, h] = (
                component.kernel_factor
                * np.dot(weight, per_variant)
                / masses[component.annotation_index]
            )
    return result


def residual_moments_low_rank(
    fixed_basis: object, residual_basis: object, phenotype: object
) -> ResidualMoments:
    basis_u = _finite_float64("fixed_basis", fixed_basis, ndim=2)
    residual = _finite_float64("residual_basis", residual_basis, ndim=2)
    y = _finite_float64("phenotype", phenotype, ndim=1)
    n_samples = y.size
    if basis_u.shape[0] != n_samples or residual.shape[0] != n_samples:
        raise ValueError("Residual-moment inputs use different sample counts.")
    h_count = residual.shape[1]
    rhs = residual.T @ (y * y)
    traces = np.empty(h_count, dtype=np.float64)
    gram = np.empty((h_count, h_count), dtype=np.float64)
    compressed: list[np.ndarray] = []
    for h in range(h_count):
        d_h = residual[:, h]
        udu = basis_u.T @ (d_h[:, None] * basis_u)
        compressed.append(udu)
        traces[h] = np.sum(d_h, dtype=np.float64) - np.trace(udu)
    leverage = np.sum(basis_u * basis_u, axis=1)
    for h in range(h_count):
        for ell in range(h, h_count):
            product = residual[:, h] * residual[:, ell]
            value = (
                np.sum(product, dtype=np.float64)
                - 2.0 * np.dot(product, leverage)
                + np.trace(compressed[h] @ compressed[ell])
            )
            gram[h, ell] = gram[ell, h] = value
    return ResidualMoments(rhs=rhs, traces=traces, gram=gram)


def exact_same_person_matrix(genetic_kernels: object) -> np.ndarray:
    kernels = _finite_float64("genetic_kernels", genetic_kernels, ndim=3)
    diagonals = np.diagonal(kernels, axis1=1, axis2=2)
    return diagonals @ diagonals.T


SAME_PERSON_TRANSPORTS = (
    "own_rows_exact",
    "projection_moment_difference",
    "fourth_moment_difference",
    "scaled_legacy",
)
"""Recorded choices of the study same-person term in a transported Gram.

``own_rows_exact``: ``D_S = d[:, rows] d[:, rows]'`` from the reference's
per-person kernel diagonals on the study's own rows.
``projection_moment_difference``: ``f D_R + kron(c, E_S - f E_R)`` with ``E`` the
projected same-person moments of :class:`ContextProjectionMoments`.
``fourth_moment_difference``: the release-safe summary form
``f D_R + kron(c, G_S - f G_R)``.
``scaled_legacy``: the historical ``(n_S / n_R) D_R``, which assumes the study
is an exchangeable subset of the reference.
"""


class SamePersonTransportWarning(UserWarning):
    """The legacy scaled same-person term was used for a different-size study."""


def exact_study_same_person(
    component_kernel_diagonal: object, rows: object
) -> np.ndarray:
    """Return the study same-person matrix on its own reference rows.

    ``component_kernel_diagonal`` is the reference's sample-aligned ``C x N_R``
    kernel diagonal (composable references publish it); ``rows`` are the
    study's people as reference sample indices.  The result is
    ``D_S = d[:, rows] d[:, rows]'``.
    """
    diagonal = _finite_float64(
        "component_kernel_diagonal", component_kernel_diagonal, ndim=2
    )
    selected = _sample_rows("rows", rows, diagonal.shape[1])
    values = np.ascontiguousarray(diagonal[:, selected])
    result = values @ values.T
    return 0.5 * (result + result.T)


def approximate_study_same_person(
    reference_same_person: object,
    reference_fourth_moments: object,
    study_fourth_moments: object,
    *,
    reference_n: int,
    study_n: int,
    annotation_count: int,
) -> np.ndarray:
    """Release-safe study same-person matrix from aggregate moments only.

    ``D_S ~ f D_R + kron(c, G_S - f G_R)`` with ``f = n_S / n_R``.  ``G`` are
    :func:`context_fourth_moments` over each cohort's people, and ``c`` is the
    ``A x A`` matrix of intercept-pair entries of ``D_R`` divided by
    ``G_R[0, 0]``: ``c[a, b] = D_R[(a, 0), (b, 0)] / G_R[0, 0]``.  With the
    constant-one first basis column ``G_R[0, 0] = n_R`` exactly, so ``c`` is
    the reference mean of the per-person squared-genotype products.  The
    components are annotation-major, so the correction is ``kron(c, .)``.

    The form is exact when the study is the reference (``f = 1`` and
    ``G_S = G_R`` give ``D_R`` bit for bit), unbiased for an exchangeable
    subset, and corrects the composition difference otherwise.  It treats the
    per-person squared-genotype mass as unrelated to the contexts.  It is
    meant for bases that begin with the constant-one column (the SUMMIT-GxE
    convention); for another first column ``c`` is a ``phi_0^2``-weighted mean.
    """
    same = _finite_float64("reference_same_person", reference_same_person, ndim=2)
    reference_g = _finite_float64(
        "reference_fourth_moments", reference_fourth_moments, ndim=2
    )
    study_g = _finite_float64("study_fourth_moments", study_fourth_moments, ndim=2)
    if (
        isinstance(annotation_count, bool)
        or not isinstance(annotation_count, (int, np.integer))
        or annotation_count < 1
    ):
        raise ValueError("annotation_count must be a positive integer.")
    pair_count = reference_g.shape[0]
    if (
        reference_g.shape != (pair_count, pair_count)
        or study_g.shape != reference_g.shape
    ):
        raise ValueError("Context fourth-moment matrices must be equally square.")
    if same.shape != (int(annotation_count) * pair_count,) * 2:
        raise ValueError(
            "Same-person and fourth-moment dimensions disagree with the "
            "annotation count."
        )
    if (
        isinstance(reference_n, bool)
        or not isinstance(reference_n, (int, np.integer))
        or reference_n < 2
    ):
        raise ValueError("reference_n must be an integer >= 2.")
    if isinstance(study_n, bool) or not isinstance(study_n, (int, np.integer)) or study_n < 1:
        raise ValueError("study_n must be a positive integer.")
    intercept_mass = float(reference_g[0, 0])
    if not intercept_mass > 0.0:
        raise ValueError("Reference fourth moments have no intercept-pair mass.")
    fraction = float(study_n) / float(reference_n)
    scale = same[::pair_count, ::pair_count] / intercept_mass
    difference = study_g - fraction * reference_g
    # No symmetrization here: at S = R the difference is exactly zero and the
    # result is D_R bit for bit.  The transported Gram is symmetrized once.
    return fraction * same + np.kron(scale, difference)


def projection_study_same_person(
    reference_same_person: object,
    reference_projection: ContextProjectionMoments,
    study_projection: ContextProjectionMoments,
    *,
    annotation_count: int,
) -> np.ndarray:
    """Study same-person matrix from the projected moments of both cohorts.

    ``D_S ~ f D_R + kron(c, E_S - f E_R)`` with ``E`` the ``same`` moments of
    :class:`ContextProjectionMoments`, ``f = E_S[0, 0] / E_R[0, 0]`` and
    ``c[a, b] = D_R[(a, 0), (b, 0)] / E_R[0, 0]``.  It is
    :func:`approximate_study_same_person` with the projected kernel diagonals
    ``[P D_p P]_ii`` in place of the raw context products, which the residual
    projection shrinks by about ``1 - 2 H_ii``; at ``S = R`` it returns ``D_R``
    bit for bit.
    """
    same = _finite_float64("reference_same_person", reference_same_person, ndim=2)
    if not isinstance(reference_projection, ContextProjectionMoments) or not isinstance(
        study_projection, ContextProjectionMoments
    ):
        raise TypeError("projection moments must be ContextProjectionMoments.")
    reference_e, study_e = reference_projection.same, study_projection.same
    pair_count = reference_e.shape[0]
    if study_e.shape != reference_e.shape:
        raise ValueError("Reference and study projection moments disagree.")
    if (
        isinstance(annotation_count, bool)
        or not isinstance(annotation_count, (int, np.integer))
        or annotation_count < 1
        or same.shape != (int(annotation_count) * pair_count,) * 2
    ):
        raise ValueError("Same-person and projection dimensions disagree.")
    fraction = float(study_e[0, 0]) / float(reference_e[0, 0])
    scale = same[::pair_count, ::pair_count] / float(reference_e[0, 0])
    return fraction * same + np.kron(scale, study_e - fraction * reference_e)


def resolve_study_same_person(
    reference_same_person: object,
    *,
    reference_n: int,
    study_n: int,
    annotation_count: int,
    component_kernel_diagonal: object | None = None,
    study_rows: object | None = None,
    reference_fourth_moments: object | None = None,
    study_fourth_moments: object | None = None,
    reference_projection: ContextProjectionMoments | None = None,
    study_projection: ContextProjectionMoments | None = None,
    requested: str | None = None,
    stacklevel: int = 2,
) -> tuple[np.ndarray | None, str]:
    """Choose the study same-person term for a transported Gram.

    Returns ``(D_S, transport)``.  The exact own-row term is used when the
    reference kernel diagonals and the study's reference rows are both given,
    else the projection-moment difference when both cohorts' projection
    moments are given, else the fourth-moment difference when both
    fourth-moment matrices are given, else ``(None, "scaled_legacy")`` (the
    caller then keeps the historical ``(n_S / n_R) D_R``).  ``requested``
    forces one choice and fails when its inputs are missing; an explicit
    ``"scaled_legacy"`` request suppresses the
    :class:`SamePersonTransportWarning` that an automatic fallback emits when
    ``n_S != n_R``.
    """
    if requested is not None and requested not in SAME_PERSON_TRANSPORTS:
        raise ValueError(
            f"same_person_transport must be one of {SAME_PERSON_TRANSPORTS}."
        )
    exact_ready = component_kernel_diagonal is not None and study_rows is not None
    projection_ready = reference_projection is not None and study_projection is not None
    summary_ready = (
        reference_fourth_moments is not None and study_fourth_moments is not None
    )
    if requested == "own_rows_exact" and not exact_ready:
        raise ValueError(
            "own_rows_exact requires reference kernel diagonals and study rows."
        )
    if requested == "projection_moment_difference" and not projection_ready:
        raise ValueError(
            "projection_moment_difference requires both cohorts' projection moments."
        )
    if requested == "fourth_moment_difference" and not summary_ready:
        raise ValueError(
            "fourth_moment_difference requires reference and study fourth moments."
        )
    if requested in (None, "own_rows_exact") and exact_ready:
        rows = np.asarray(study_rows)
        if rows.ndim != 1 or rows.size != int(study_n):
            raise ValueError("study_rows must list exactly the study's people.")
        diagonal = np.asarray(component_kernel_diagonal)
        if diagonal.ndim != 2 or diagonal.shape[1] != int(reference_n):
            raise ValueError(
                "Reference kernel diagonals must have one column per reference person."
            )
        result = exact_study_same_person(diagonal, rows)
        same = np.asarray(reference_same_person)
        if result.shape != same.shape:
            raise ValueError("Kernel diagonals and same-person matrix disagree.")
        return result, "own_rows_exact"
    if requested in (None, "projection_moment_difference") and projection_ready:
        return (
            projection_study_same_person(
                reference_same_person,
                reference_projection,
                study_projection,
                annotation_count=annotation_count,
            ),
            "projection_moment_difference",
        )
    if requested in (None, "fourth_moment_difference") and summary_ready:
        return (
            approximate_study_same_person(
                reference_same_person,
                reference_fourth_moments,
                study_fourth_moments,
                reference_n=reference_n,
                study_n=study_n,
                annotation_count=annotation_count,
            ),
            "fourth_moment_difference",
        )
    if requested is None and int(study_n) != int(reference_n):
        import warnings

        warnings.warn(
            "Transported SUMMIT-GxE Gram uses the legacy scaled same-person term "
            "(n_S/n_R) D_R; it is biased when the study's people are not an "
            "exchangeable subset of the reference. Supply reference kernel "
            "diagonals with study rows, or reference and study context fourth "
            "moments.",
            SamePersonTransportWarning,
            stacklevel=stacklevel + 1,
        )
    return None, "scaled_legacy"


DIFFERENT_PERSON_TRANSPORTS = (
    "factorized",
    "projection_corrected",
    "composition_corrected",
    "scaled_legacy",
)
"""Recorded choices of the different-person part of a transported Gram.

``factorized``: ``kron(1, H_S) + kron(L, X_S)``, the expected different-person
part when the genotype similarity of two people does not depend on their
contexts and covariates.  ``H`` are the covariate-projection terms (``cross`` of
:class:`ContextProjectionMoments`), which do not grow with the cohort, ``X`` the
distinct-person exposure of the leverage-weighted moments
(:func:`projection_exposure`), both the study's, and ``L`` the reference's
per-block LD scalars, which come from its intercept-pair entries alone.
``projection_corrected``: ``kron(1, H_S) + s (O_R - kron(1, H_R)) + kron(L, X_S -
s X_R)`` with ``s = X_S[0, 0] / X_R[0, 0]``, which is the factorized part plus
``s`` times the reference's departure from it, ``O_R - kron(1, H_R) - kron(L,
X_R)``.  That departure is the realized fluctuation of the reference's pairs
around their expectation, together with the probe noise of a stochastic
reference.  It tells about the study's own fluctuation only through the pairs
the two share, so it belongs in the transport of a study within the reference
(and of the reference to itself), and only adds noise for a study of other
people, most of all from a small reference.  See
:func:`resolve_different_person_terms`.
``composition_corrected``: ``s O_R + kron(L, F_S - s F_R)``, the scaled
reference different-person part plus a correction for the study's context
composition (cross_trait_gram mode ``factorized_plus_residual``).
``scaled_legacy``: ``s O_R`` alone, which assumes the study's people are an
exchangeable subset of the reference.  ``s = n_S(n_S-1)/(n_R(n_R-1))``.
"""


class DifferentPersonTransportWarning(UserWarning):
    """A transported Gram used a different-person term that ignores part of the study's design.

    Emitted when the legacy scaled term is used for a different-size study, and
    when the composition correction is used without the covariate-projection
    terms for a study that is not the reference.
    """


@dataclass(frozen=True)
class DifferentPersonTerms:
    """The different-person part of a transported Gram, as resolved for one study.

    ``label`` is one of :data:`DIFFERENT_PERSON_TRANSPORTS`.  ``exposure_difference``
    (P x P) is ``X_S - s X_R`` (``X_S`` for ``factorized``, ``F_S - s F_R`` for
    ``composition_corrected``), None for ``scaled_legacy``.  ``scale`` is the
    weight ``s`` on the reference's different-person part (on its departure from
    the factorized form when the terms are projected), zero for ``factorized``.
    For the projected labels (``factorized`` and ``projection_corrected``,
    :attr:`projected`), ``study_cross`` and ``reference_cross`` are the
    projection terms ``H_S`` and ``H_R`` (P x P), ``pair_mass`` is ``X_R[0, 0]``,
    which normalizes the LD scalars in place of ``n_R (n_R - 1)``, and
    ``projection_intercept`` is ``H_R[0, 0]``, the projection share of a raw
    intercept numerator per unit of target and source mass.
    """

    label: str
    scale: float
    exposure_difference: np.ndarray | None = None
    study_cross: np.ndarray | None = None
    reference_cross: np.ndarray | None = None
    pair_mass: float | None = None
    projection_intercept: float = 0.0

    def __post_init__(self) -> None:
        if self.label not in DIFFERENT_PERSON_TRANSPORTS:
            raise ValueError(
                f"different-person label must be one of {DIFFERENT_PERSON_TRANSPORTS}."
            )
        if (self.exposure_difference is None) != (self.label == "scaled_legacy") or (
            self.projected
            != (self.study_cross is not None and self.reference_cross is not None
                and self.pair_mass is not None)
        ) or (self.label == "factorized" and self.scale != 0.0):
            raise ValueError("different-person terms do not match their label.")

    @property
    def projected(self) -> bool:
        """Whether the terms carry the covariate-projection terms and the projected LD scalars."""
        return self.label in ("factorized", "projection_corrected")

    @property
    def projection(self) -> tuple[np.ndarray, np.ndarray] | None:
        """``(H_S, H_R)`` for :func:`transfer_reference_gram`, or None."""
        if not self.projected:
            return None
        return self.study_cross, self.reference_cross


def projection_exposure(projection: ContextProjectionMoments) -> np.ndarray:
    """Distinct-person exposure ``X`` of the LD-driven part of a projected Gram.

    With genotype similarity of distinct people independent of their contexts and
    covariates, the LD-driven different-person part of the Gram is
    ``ell (x) X`` with, summing over the orientations ``o`` of pair ``t`` and
    ``o'`` of pair ``t'``,

    ``X[t,t'] = sum_{o,o'} Phi2P[o1,o1'] Phi2P[o2,o2'] + F[(o1,o1'),(o2,o2')]
    - 2 E[(o1,o1'),(o2,o2')]``,

    where ``Phi2P = sum_i P_ii phi phi'`` and, for products ``u = phi_a phi_b``
    and ``v = phi_c phi_d``, ``F = tr(P D_u P D_v)`` and
    ``E = sum_i (P D_u P)_ii (P D_v P)_ii``: the ``cross + same`` and ``same``
    moments without their kernel factors.  ``X[0,0] = r^2 + r - 2 sum_i P_ii^2``
    with ``r`` the residual rank.  Without projection it is
    :func:`distinct_pair_exposure`.
    """
    if not isinstance(projection, ContextProjectionMoments):
        raise TypeError("projection must be ContextProjectionMoments.")
    second = projection.second
    q = second.shape[0]
    pairs = ContextPairIndex(q).entries
    index = np.empty((q, q), dtype=np.intp)
    factors = np.empty(len(pairs))
    orientation = np.zeros((len(pairs), q * q), dtype=np.float64)
    for pair in pairs:
        index[pair.q, pair.r] = index[pair.r, pair.q] = pair.index
        factors[pair.index] = float(pair.kernel_factor)
        orientation[pair.index, pair.q * q + pair.r] = 1.0
        orientation[pair.index, pair.r * q + pair.q] = 1.0
    unit = np.outer(factors, factors)
    weights = (projection.cross - projection.same) / unit
    # ordered (o1, o2) by (o1', o2'): F - 2 E at the pairs (o1, o1') and (o2, o2').
    first = np.repeat(np.arange(q), q)
    last = np.tile(np.arange(q), q)
    extra = weights[index[first[:, None], first[None, :]], index[last[:, None], last[None, :]]]
    result = orientation @ (np.kron(second, second) + extra) @ orientation.T
    return 0.5 * (result + result.T)


def distinct_pair_exposure(second_moments: object, fourth_moments: object) -> np.ndarray:
    """Return the distinct-person exposure factor in the saved pair basis.

    ``F[p, s] = sum_{(a,b) in O(p)} sum_{(c,d) in O(s)} M[a,c] M[b,d] - G[p,s]``,
    where ``O(p)`` lists the orientations of pair ``p`` (one for a diagonal
    pair, two otherwise), ``M`` are a cohort's context second moments and
    ``G`` its fourth moments.  This equals
    ``cross_trait_gram.saved(exposure_factor(phi, rows), q)``: the sum over
    ordered pairs of distinct people ``i != j`` of the context products that
    multiply their kernel entries.
    """
    second = validate_context_second_moments(
        second_moments, np.asarray(second_moments).shape[0], name="second_moments"
    )
    q = second.shape[0]
    pairs = ContextPairIndex(q).entries
    fourth = _finite_float64("fourth_moments", fourth_moments, ndim=2)
    if fourth.shape != (len(pairs), len(pairs)):
        raise ValueError("fourth_moments must be P x P for the second moments' Q.")
    orientation = np.zeros((len(pairs), q * q), dtype=np.float64)
    for pair in pairs:
        orientation[pair.index, pair.q * q + pair.r] = 1.0
        orientation[pair.index, pair.r * q + pair.q] = 1.0
    result = orientation @ np.kron(second, second) @ orientation.T - fourth
    return 0.5 * (result + result.T)


def intercept_ld_scalars(
    block_numerators: object,
    block_masses: object,
    same_person_intercept: object,
    *,
    reference_n: int,
    pair_count: int,
    pair_mass: float | None = None,
) -> np.ndarray:
    """Per-block intercept-pair LD scalars ``ell_b`` in raw (mass-free) units.

    For block ``b`` with raw (mass-unnormalized) Gram numerator ``N_b`` the
    different-person part is ``N_b - frac_b D_raw``: the unit's same-person
    matrix in raw units, apportioned to blocks by each row annotation's block
    mass fraction ``frac_b[a] = m_b[a] / sum_b m_b[a]``.  Its intercept-pair
    entries over ``n_R(n_R-1)`` give

    ``ell_raw_b[a, c] = (N_b[(a,0),(c,0)] - frac_b[a] D_raw[a, c]) / (n_R(n_R-1))``

    where ``same_person_intercept`` is ``D_raw[a, c] = D[(a,0),(c,0)] M_a M_c``
    (K x K) for the masses ``M`` that normalize ``D``.  Dividing ``ell_raw`` by
    ``m_a m_c`` gives Gram units; with the full masses this is
    ``cross_trait_gram.chromosome_gram``'s ``ld_scalar``.  ``block_numerators``
    must be raw, e.g. ``residual_rank**2 * block_directed`` for chromosome and
    variant-LD-score references.  The "unit" is one chromosome for chromosome
    references and the whole genome for genome-wide references.

    ``pair_mass`` replaces ``n_R (n_R - 1)``; the projection-corrected
    transport passes ``X_R[0, 0]`` (:class:`DifferentPersonTerms`) together with
    an intercept that includes the projection share ``H_R[0, 0] m M'``.
    """
    numerators = _finite_float64("block_numerators", block_numerators, ndim=3)
    masses = _finite_float64("block_masses", block_masses, ndim=2)
    intercept = _finite_float64("same_person_intercept", same_person_intercept, ndim=2)
    if (
        isinstance(pair_count, bool)
        or not isinstance(pair_count, (int, np.integer))
        or pair_count < 1
    ):
        raise ValueError("pair_count must be a positive integer.")
    if (
        isinstance(reference_n, bool)
        or not isinstance(reference_n, (int, np.integer))
        or reference_n < 2
    ):
        raise ValueError("reference_n must be an integer >= 2.")
    k = masses.shape[1]
    c = k * int(pair_count)
    if numerators.shape != (masses.shape[0], c, c) or intercept.shape != (k, k):
        raise ValueError("LD-scalar inputs have inconsistent block/component axes.")
    if np.any(masses < 0.0):
        raise ValueError("Block masses must be nonnegative.")
    totals = np.sum(masses, axis=0, dtype=np.float64)
    fractions = np.divide(
        masses, totals, out=np.zeros_like(masses), where=totals > 0.0
    )
    off = (
        numerators[:, ::pair_count, ::pair_count]
        - fractions[:, :, None] * intercept[None]
    )
    if pair_mass is None:
        return off / (float(reference_n) * (float(reference_n) - 1.0))
    if not np.isfinite(pair_mass) or not float(pair_mass) > 0.0:
        raise ValueError("pair_mass must be positive.")
    return off / float(pair_mass)


def raw_same_person_intercept(
    same_person: object, masses: object, *, pair_count: int
) -> np.ndarray:
    """``D[(a,0),(c,0)] M_a M_c``: a mass-normalized same-person matrix in raw units."""
    same = _finite_float64("same_person", same_person, ndim=2)
    normalizing = _finite_float64("masses", masses, ndim=1)
    if same.shape != (normalizing.size * pair_count,) * 2:
        raise ValueError("Same-person matrix and masses disagree.")
    return same[::pair_count, ::pair_count] * np.outer(normalizing, normalizing)


DELETED_GRAM_NORMALIZATIONS = ("target_source", "full_source", "retained")
"""How a delete-block replicate forms its genetic Gram.

A replicate drops the deleted block's target rows: row ``c`` of its directed
numerator sums over the retained SNPs of component ``c``'s annotation, but
each of those SNPs keeps its LD score over every SNP of the source
annotation, the deleted block's included (the LD scores are frozen).  The
replicate's trait moment ``y' K_c^(b) y`` is normalized by the retained
target mass, and its coefficients are those of the genome-wide kernels,
which carry the full source mass.  So:

``target_source`` (default of the routes that support it): the replicate is
the fit on the SNPs outside the deleted block, rows by columns,
``T_(b) = N_(b) / (m_(b) M') + (S' - S) / (2 M M')`` (:func:`target_source_gram`,
``S`` the full numerator), not symmetrized, with the residual rows of the full
system.  Its expected moments are exactly ``T_(b) theta``.
``full_source``: ``T_(b) = sym(N_(b) / (m_(b) M'))``, the same masses averaged
over the two orientations, as fits from 19 to 20 December 2026 did.  With
several annotations the average is off by an amount that follows the deleted
block's share of each annotation's mass, which inflates the jackknife
variance (by a few tenths for overlapping annotations, far less for disjoint
ones).  The full fit is the same under every choice.
``retained``: ``T_(b) = sym(N_(b)) / (m_(b) m_(b)')``, the retained mass on
both sides, as fits before 19 December 2026 did.  It overstates the Gram by
about ``M / m_(b)``, so each replicate moves genetic variance into the
residual in proportion to the deleted block's mass.  Kept only to reproduce
earlier fits.
"""

DELETED_GRAM_NORMALIZATION_LABEL = "retained_target_rows_full_source_columns_v2"
"""Recorded label of the ``full_source`` normalization."""

DELETED_GRAM_NORMALIZATION_LABELS = {
    "target_source": "retained_target_rows_full_source_columns_directed_v3",
    "full_source": DELETED_GRAM_NORMALIZATION_LABEL,
    "retained": "retained_masses_both_sides_v1",
}
"""Recorded label of each deletion normalization."""


def resolve_deleted_gram_normalization(
    value: object, *, target_source: bool = False
) -> str:
    """Validate a ``deletion_normalization`` choice.

    Routes that solve their replicates rows by columns pass
    ``target_source=True``; None then means ``"target_source"``.  Elsewhere None
    means ``"full_source"`` and ``"target_source"`` is refused.
    """
    if value is None:
        return "target_source" if target_source else "full_source"
    if value not in DELETED_GRAM_NORMALIZATIONS:
        raise ValueError(
            f"deletion_normalization must be one of {DELETED_GRAM_NORMALIZATIONS}."
        )
    if value == "target_source" and not target_source:
        raise ValueError(
            'deletion_normalization="target_source" is not available on this route; '
            'use "full_source".'
        )
    return str(value)


def retained_target_gram(
    numerator: object,
    target_masses: object,
    source_masses: object,
    *,
    scale: float = 1.0,
) -> np.ndarray:
    """Gram of a delete-block replicate from its retained target rows.

    ``numerator`` (C x C) is the directed numerator summed over the retained
    target rows (row ``c``: the retained SNPs of component ``c``'s
    annotation; column ``c'``: their frozen LD over every SNP of the source
    annotation).  ``target_masses`` are the retained component masses and
    ``source_masses`` the full ones.  Returns
    ``scale * (N / (m M') + (N / (m M'))') / 2``: each orientation keeps its
    retained rows and full columns, and the average keeps the system
    symmetric.  With nothing deleted it is ``scale * sym(N) / (M M')``, the
    full Gram.  See :data:`DELETED_GRAM_NORMALIZATIONS`.
    """
    values = _finite_float64("numerator", numerator, ndim=2)
    target = _finite_float64("target_masses", target_masses, ndim=1)
    source = _finite_float64("source_masses", source_masses, ndim=1)
    if values.shape != (target.size, target.size) or source.shape != target.shape:
        raise ValueError("Numerator and component masses disagree.")
    if np.any(target <= 0.0) or np.any(source <= 0.0):
        raise ValueError("Component masses must be positive.")
    directed = values / np.outer(target, source)
    return float(scale) * (0.5 * (directed + directed.T))


def target_source_gram(
    numerator: object,
    target_masses: object,
    source_masses: object,
    source_numerator: object,
    *,
    scale: float = 1.0,
) -> np.ndarray:
    """Genetic block of a fit on some of the SNPs, rows by columns (C x C, not symmetric).

    A fit on kept target SNPs uses the moments ``y'K_c^kept y``, whose kernels average over the kept SNPs only, while
    every source SNP may carry effects. Its expectation is ``sum_c' theta_c' tr(K_c^kept K_c')``, so row ``c`` takes
    the kept SNPs of component ``c`` and column ``c'`` all SNPs of component ``c'``. Averaging the two orientations
    (:func:`retained_target_gram`) is right only when the kept SNPs have the LD scores of the others.

    ``numerator`` is the directed numerator of the kept rows, ``source_numerator`` that of every row. The latter's
    population value is symmetric, so ``(S' - S) / 2`` is random-vector noise; adding it gives the rows the noise of
    the symmetrized full Gram, and keeping every SNP returns that Gram.
    """
    values = _finite_float64("numerator", numerator, ndim=2)
    target = _finite_float64("target_masses", target_masses, ndim=1)
    source = _finite_float64("source_masses", source_masses, ndim=1)
    full = _finite_float64("source_numerator", source_numerator, ndim=2)
    if (
        values.shape != (target.size, target.size)
        or source.shape != target.shape
        or full.shape != values.shape
    ):
        raise ValueError("Numerator and component masses disagree.")
    if np.any(target <= 0.0) or np.any(source <= 0.0):
        raise ValueError("Component masses must be positive.")
    everything = full / np.outer(source, source)
    return float(scale) * (
        values / np.outer(target, source) + 0.5 * (everything.T - everything)
    )


def different_person_correction(
    ld_scalars: object,
    exposure_difference: object,
    *,
    masses: object,
    retained: object | None = None,
    source_masses: object | None = None,
    source_scalars: object | None = None,
) -> np.ndarray:
    """Return ``kron(L, F_S - s F_R)`` with ``L = sum_retained ell_raw_b / (m m')``.

    ``ld_scalars`` are :func:`intercept_ld_scalars` (blocks x K x K, raw);
    ``masses`` are the annotation masses that normalize the (possibly
    deleted) reference Gram; ``retained`` is a boolean block mask (all blocks
    when None).  Components are annotation-major, so the Kronecker order is
    annotation then pair.

    ``source_masses`` (the full annotation masses) normalize the source side
    of a deleted system, as :func:`retained_target_gram` does for its Gram:
    a block's LD scalar sums its own target rows against every source SNP, so
    ``L = sym(sum_retained ell_raw_b / (m M'))``.  When None, or equal to
    ``masses`` (nothing deleted), the result is the formula above bit for bit.

    ``source_scalars`` (K x K) are the summed LD scalars over every row of a
    reference restricted to some target SNPs; the LD scalars then stay rows by
    columns, as the restricted Gram does (:func:`target_source_gram`).
    """
    scalars = _finite_float64("ld_scalars", ld_scalars, ndim=3)
    difference = _finite_float64("exposure_difference", exposure_difference, ndim=2)
    normalizing = _finite_float64("masses", masses, ndim=1)
    if scalars.shape[1:] != (normalizing.size, normalizing.size):
        raise ValueError("LD scalars and masses disagree on the annotation axis.")
    if difference.shape[0] != difference.shape[1]:
        raise ValueError("exposure_difference must be square.")
    if np.any(normalizing <= 0.0):
        raise ValueError("Normalizing masses must be positive.")
    if retained is not None:
        keep = np.asarray(retained)
        if keep.dtype != np.bool_ or keep.shape != (scalars.shape[0],):
            raise ValueError("retained must be a boolean block mask.")
        scalars = scalars[keep]
    summed = np.sum(scalars, axis=0, dtype=np.float64)
    source = None
    if source_masses is not None:
        source = _finite_float64("source_masses", source_masses, ndim=1)
        if source.shape != normalizing.shape or np.any(source <= 0.0):
            raise ValueError("source_masses must be positive and match masses.")
        if source_scalars is None and np.array_equal(source, normalizing):
            source = None
    if source_scalars is not None:
        if source is None:
            raise ValueError("source_scalars need source_masses.")
        total = target_source_gram(summed, normalizing, source, source_scalars)
    elif source is None:
        total = summed / np.outer(normalizing, normalizing)
    else:
        total = retained_target_gram(summed, normalizing, source)
    return np.kron(total, difference)


def _same_cohort(study: object, reference: object, *, rtol: float = 1e-9) -> bool:
    """Whether two cohorts' moments agree up to the order of summation.

    A reference and a trait summary computed over the same people in separate
    runs (other thread counts or machines) differ in the last bits, whereas
    moments of different people differ at order ``1/sqrt(n)``.  Entries are
    compared on the scale of the largest one.
    """
    a = np.asarray(study, dtype=np.float64)
    b = np.asarray(reference, dtype=np.float64)
    if a.shape != b.shape:
        return False
    scale = float(np.max(np.abs(b))) if b.size else 0.0
    return bool(np.all(np.abs(a - b) <= rtol * scale))


def same_people(study_n: int, reference_n: int, study: ContextProjectionMoments | None,
                reference: ContextProjectionMoments | None) -> bool:
    """Whether a study is the reference itself, from the numbers of people and their projection moments (when both have them)."""
    return int(study_n) == int(reference_n) and (study is None or reference is None or all(
        _same_cohort(getattr(study, name), getattr(reference, name)) for name in ("cross", "same", "second")))


def resolve_different_person_terms(
    *,
    reference_n: int,
    study_n: int,
    reference_second_moments: object | None = None,
    reference_fourth_moments: object | None = None,
    study_second_moments: object | None = None,
    study_fourth_moments: object | None = None,
    reference_projection: ContextProjectionMoments | None = None,
    study_projection: ContextProjectionMoments | None = None,
    ld_scalars_available: bool = True,
    requested: str | None = None,
    study_within_reference: bool = False,
    stacklevel: int = 2,
) -> DifferentPersonTerms:
    """Choose the different-person transport of a study (:class:`DifferentPersonTerms`).

    ``factorized`` and ``projection_corrected`` need the reference's per-block LD
    scalars (``ld_scalars_available``) and both cohorts' projection moments;
    ``composition_corrected`` the LD scalars and both cohorts' context second and
    fourth moments.  With the projection moments the default is
    ``projection_corrected`` when the study is the reference (equal sizes and
    projection moments equal up to the order of summation, so a trait summary
    computed in another run still counts) or lies within it (``study_within_reference``,
    for example a subgroup given by its rows of the reference), and
    ``factorized`` for a study of other people.  Without them the first
    available of the others is used, else ``scaled_legacy``.  ``requested``
    forces a choice and fails when its inputs are missing.

    Without the projection terms a transported Gram scales the reference's
    covariate-projection means by ``s`` although they do not grow with the
    cohort, which biases the fit when the study is not the reference (most of
    all for small references and for context pairs with heavy-tailed products).
    An automatic choice of an older transport for such a study therefore emits
    a :class:`DifferentPersonTransportWarning`.
    """
    if requested is not None and requested not in DIFFERENT_PERSON_TRANSPORTS:
        raise ValueError(
            f"different_person_transport must be one of {DIFFERENT_PERSON_TRANSPORTS}."
        )
    if (
        isinstance(reference_n, bool)
        or not isinstance(reference_n, (int, np.integer))
        or reference_n < 2
        or isinstance(study_n, bool)
        or not isinstance(study_n, (int, np.integer))
        or study_n < 1
    ):
        raise ValueError("reference_n must be >= 2 and study_n positive.")
    projection_ready = (
        bool(ld_scalars_available)
        and reference_projection is not None
        and study_projection is not None
    )
    composition_ready = bool(ld_scalars_available) and all(
        value is not None
        for value in (
            reference_second_moments,
            reference_fourth_moments,
            study_second_moments,
            study_fourth_moments,
        )
    )
    if requested in ("factorized", "projection_corrected") and not projection_ready:
        raise ValueError(
            f"{requested} requires reference LD scalars and both cohorts' "
            "projection moments."
        )
    if requested == "composition_corrected" and not composition_ready:
        raise ValueError(
            "composition_corrected requires reference LD scalars and both cohorts' "
            "context second and fourth moments."
        )
    if requested in (None, "factorized", "projection_corrected") and projection_ready:
        study = projection_exposure(study_projection)
        reference = projection_exposure(reference_projection)
        label = requested
        if label is None:
            itself = same_people(study_n, reference_n, study_projection, reference_projection)
            label = "projection_corrected" if itself or study_within_reference else "factorized"
        scale = 0.0 if label == "factorized" else float(study[0, 0]) / float(reference[0, 0])
        return DifferentPersonTerms(
            label=label,
            scale=scale,
            exposure_difference=study - scale * reference,
            study_cross=study_projection.cross,
            reference_cross=reference_projection.cross,
            pair_mass=float(reference[0, 0]),
            projection_intercept=float(reference_projection.cross[0, 0]),
        )
    scale = (float(study_n) * (float(study_n) - 1.0)) / (
        float(reference_n) * (float(reference_n) - 1.0)
    )
    import warnings

    if requested in (None, "composition_corrected") and composition_ready:
        study_f = distinct_pair_exposure(study_second_moments, study_fourth_moments)
        reference_f = distinct_pair_exposure(
            reference_second_moments, reference_fourth_moments
        )
        if requested is None and (
            int(study_n) != int(reference_n)
            or not _same_cohort(study_f, reference_f)
        ):
            warnings.warn(
                "Transported SUMMIT-GxE Gram uses the composition correction without "
                "the covariate-projection terms, which scales the reference's "
                "projection means by n_S^2/n_R^2; it is biased when the study is not "
                "the reference. Rebuild the reference and the trait summary with "
                "their fixed-effect bases to record projection moments.",
                DifferentPersonTransportWarning,
                stacklevel=stacklevel + 1,
            )
        return DifferentPersonTerms(
            label="composition_corrected",
            scale=scale,
            exposure_difference=study_f - scale * reference_f,
        )
    if requested is None and int(study_n) != int(reference_n):
        warnings.warn(
            "Transported SUMMIT-GxE Gram scales the reference different-person "
            "term by n_S(n_S-1)/(n_R(n_R-1)); it is biased when the study's "
            "people are not an exchangeable subset of the reference. Supply "
            "reference and study context second and fourth moments.",
            DifferentPersonTransportWarning,
            stacklevel=stacklevel + 1,
        )
    return DifferentPersonTerms(label="scaled_legacy", scale=scale)


def resolve_different_person_exposure(
    *,
    reference_n: int,
    study_n: int,
    reference_second_moments: object | None = None,
    reference_fourth_moments: object | None = None,
    study_second_moments: object | None = None,
    study_fourth_moments: object | None = None,
    ld_scalars_available: bool = True,
    requested: str | None = None,
    stacklevel: int = 2,
) -> tuple[np.ndarray | None, str]:
    """``(F_S - s F_R, label)`` of the composition-corrected or legacy transport.

    The form used before the projection terms; :func:`resolve_different_person_terms`
    chooses among every transport.
    """
    if requested in ("factorized", "projection_corrected"):
        raise ValueError(f"use resolve_different_person_terms for {requested}.")
    terms = resolve_different_person_terms(
        reference_n=reference_n,
        study_n=study_n,
        reference_second_moments=reference_second_moments,
        reference_fourth_moments=reference_fourth_moments,
        study_second_moments=study_second_moments,
        study_fourth_moments=study_fourth_moments,
        ld_scalars_available=ld_scalars_available,
        requested=requested,
        stacklevel=stacklevel + 1,
    )
    return terms.exposure_difference, terms.label


def transfer_reference_gram(
    reference_gram: object,
    same_person: object,
    *,
    reference_n: int,
    study_n: int,
    study_same_person: object | None = None,
    different_person_correction: object | None = None,
    symmetric: bool = True,
    terms: DifferentPersonTerms | None = None,
) -> np.ndarray:
    """Transport a reference genetic Gram to a study of ``study_n`` people.

    ``T_S = D_S + s (T_R - D_R) + Delta_O`` with ``s = n_S(n_S-1)/(n_R(n_R-1))``.
    ``D_S`` is ``study_same_person`` when supplied (see
    :func:`resolve_study_same_person`), else the legacy ``(n_S / n_R) D_R``.
    ``Delta_O`` is ``different_person_correction`` (see
    :func:`different_person_correction`), else zero. ``symmetric=False``
    keeps the orientation of a :func:`target_source_gram`.

    ``terms`` (:class:`DifferentPersonTerms`) supply ``s``; projected terms also
    carry the projection terms, and
    ``T_S = D_S + kron(1, H_S) + s (T_R - D_R - kron(1, H_R)) + Delta_O``, with
    the components annotation-major (``s = 0`` for ``factorized``, which keeps
    nothing of the reference's different-person part but its LD scalars in
    ``Delta_O``).  The projection mean of an annotation's
    kernel is ``[P D_p P]`` times its mean per-person genotype mass, which is one
    for genotypes standardized on the cohort.
    """
    gram = _finite_float64("reference_gram", reference_gram, ndim=2)
    diagonal = _finite_float64("same_person", same_person, ndim=2)
    if gram.shape[0] != gram.shape[1] or diagonal.shape != gram.shape:
        raise ValueError(
            "Reference Gram and same-person matrices must be equally square."
        )
    if (
        isinstance(reference_n, bool)
        or not isinstance(reference_n, int)
        or reference_n < 2
    ):
        raise ValueError("reference_n must be an integer >= 2.")
    if isinstance(study_n, bool) or not isinstance(study_n, int) or study_n < 1:
        raise ValueError("study_n must be a positive integer.")
    correction = None
    if different_person_correction is not None:
        correction = _finite_float64(
            "different_person_correction", different_person_correction, ndim=2
        )
        if correction.shape != gram.shape:
            raise ValueError(
                "different_person_correction must match the reference Gram shape."
            )
        if not np.any(correction):
            # An exactly zero correction (study = reference) leaves the
            # historical result bit for bit.
            correction = None
    different_scale = study_n * (study_n - 1) / (reference_n * (reference_n - 1))
    projection = None
    if terms is not None:
        if not isinstance(terms, DifferentPersonTerms):
            raise TypeError("terms must be DifferentPersonTerms.")
        different_scale = float(terms.scale)
        projection = terms.projection
    different = gram - diagonal
    unchanged = correction is None and different_scale == 1.0
    if projection is not None:
        study_cross, reference_cross = projection
        pair_count = reference_cross.shape[0]
        if gram.shape[0] % pair_count or study_cross.shape != reference_cross.shape:
            raise ValueError("Projection terms do not match the Gram's pair axis.")
        ones = np.ones((gram.shape[0] // pair_count,) * 2)
        unchanged = unchanged and np.array_equal(study_cross, reference_cross)
        different = different - np.kron(ones, reference_cross)
    if study_same_person is None:
        if unchanged and reference_n == study_n:
            return gram.copy()
        same_scale = study_n / reference_n
        result = same_scale * diagonal + different_scale * different
    else:
        study = _finite_float64("study_same_person", study_same_person, ndim=2)
        if study.shape != gram.shape:
            raise ValueError("study_same_person must match the reference Gram shape.")
        if unchanged and reference_n == study_n and np.array_equal(study, diagonal):
            return gram.copy()
        result = study + different_scale * different
    if projection is not None:
        result = result + np.kron(ones, study_cross)
    if correction is not None:
        result = result + correction
    return 0.5 * (result + result.T) if symmetric else result


def context_kernel_actions(
    genotype: object,
    basis: object,
    projector: object,
    annotations: object,
    components: ContextComponentIndex,
    probes: object,
) -> np.ndarray:
    """Apply all contextual kernels without materializing them (Route B oracle)."""
    genotype_array = _finite_float64("genotype", genotype, ndim=2)
    basis_array = _finite_float64("basis", basis, ndim=2)
    projector_array = _finite_float64("projector", projector, ndim=2)
    probe_array = _finite_float64("probes", probes, ndim=2)
    n_samples, n_variants = genotype_array.shape
    if basis_array.shape != (n_samples, components.pair_index.num_basis):
        raise ValueError("Basis shape does not match genotype/component dimensions.")
    if (
        projector_array.shape != (n_samples, n_samples)
        or probe_array.shape[0] != n_samples
    ):
        raise ValueError("Projector/probe shapes are incompatible.")
    weights, masses = validate_annotations(
        annotations, n_variants, len(components.annotation_names)
    )
    projected_probes = projector_array @ probe_array
    source = [
        genotype_array.T @ (basis_array[:, q, None] * projected_probes)
        for q in range(basis_array.shape[1])
    ]
    targets: dict[tuple[int, int], np.ndarray] = {}
    for k in range(weights.shape[1]):
        for q in range(basis_array.shape[1]):
            targets[k, q] = genotype_array @ (weights[:, k, None] * source[q])
    actions = np.empty((len(components), n_samples, probe_array.shape[1]))
    for component in components.entries:
        value = (
            basis_array[:, component.q, None]
            * targets[component.annotation_index, component.r]
        )
        if component.q != component.r:
            value = (
                value
                + basis_array[:, component.r, None]
                * targets[component.annotation_index, component.q]
            )
        actions[component.index] = (
            projector_array @ value / masses[component.annotation_index]
        )
    return actions


def hutchinson_gram(actions: object) -> np.ndarray:
    action_array = _finite_float64("actions", actions, ndim=3)
    if action_array.shape[2] < 1:
        raise ValueError("At least one probe is required.")
    gram = np.einsum("anb,cnb->ac", action_array, action_array, optimize=True)
    gram /= action_array.shape[2]
    return 0.5 * (gram + gram.T)


def coefficients_to_omegas(
    coefficients: object, components: ContextComponentIndex
) -> np.ndarray:
    values = _finite_float64("coefficients", coefficients, ndim=1)
    if values.shape != (len(components),):
        raise ValueError("Coefficient count does not match component index.")
    q_count = components.pair_index.num_basis
    omegas = np.zeros((len(components.annotation_names), q_count, q_count))
    for component in components.entries:
        value = values[component.index]
        omegas[component.annotation_index, component.q, component.r] = value
        omegas[component.annotation_index, component.r, component.q] = value
    return omegas


def omegas_to_coefficients(
    omegas: object, components: ContextComponentIndex
) -> np.ndarray:
    array = _finite_float64("omegas", omegas, ndim=3)
    expected = (
        len(components.annotation_names),
        components.pair_index.num_basis,
        components.pair_index.num_basis,
    )
    if array.shape != expected:
        raise ValueError(f"Omega array has shape {array.shape}; expected {expected}.")
    if not np.allclose(array, np.swapaxes(array, 1, 2), rtol=0.0, atol=1e-12):
        raise ValueError("Every Omega matrix must be symmetric.")
    return np.asarray(
        [array[c.annotation_index, c.q, c.r] for c in components.entries],
        dtype=np.float64,
    )


def combine_genetic_kernels(
    genetic_kernels: object, coefficients: object
) -> np.ndarray:
    kernels = _finite_float64("genetic_kernels", genetic_kernels, ndim=3)
    values = _finite_float64("coefficients", coefficients, ndim=1)
    if kernels.shape[0] != values.size:
        raise ValueError("Kernel and coefficient counts differ.")
    return np.einsum("a,aij->ij", values, kernels, optimize=True)


def transform_omega(omega: object, basis_transform: object) -> np.ndarray:
    """Return ``A^-T Omega A^-1`` for ``phi'=A phi``."""
    matrix = _finite_float64("omega", omega, ndim=2)
    transform = _finite_float64("basis_transform", basis_transform, ndim=2)
    if matrix.shape[0] != matrix.shape[1] or transform.shape != matrix.shape:
        raise ValueError("Omega and basis transform must be equally square.")
    inverse = np.linalg.inv(transform)
    result = inverse.T @ matrix @ inverse
    return 0.5 * (result + result.T)


def context_covariance_surface(omega: object, context_values: object) -> np.ndarray:
    matrix = _finite_float64("omega", omega, ndim=2)
    values = _finite_float64("context_values", context_values, ndim=2)
    if matrix.shape != (values.shape[1], values.shape[1]):
        raise ValueError("Context values and Omega dimensions differ.")
    return values @ matrix @ values.T


def scale_aware_max_discrepancy(observed: object, expected: object) -> float:
    left = _finite_float64("observed", observed)
    right = _finite_float64("expected", expected)
    if left.shape != right.shape:
        raise ValueError("Discrepancy inputs have different shapes.")
    scale = np.maximum(1.0, np.maximum(np.abs(left), np.abs(right)))
    return float(np.max(np.abs(left - right) / scale, initial=0.0))


def symmetric_rank_diagnostics(
    matrix: object, *, rtol: float | None = None
) -> SymmetricRankDiagnostics:
    """Diagnose a small symmetric normal matrix without modifying it."""
    array = _finite_float64("matrix", matrix, ndim=2)
    if array.shape[0] != array.shape[1]:
        raise ValueError("Rank diagnostics require a square matrix.")
    scale = max(float(np.max(np.abs(array), initial=0.0)), 1.0)
    symmetry_error = float(np.max(np.abs(array - array.T), initial=0.0))
    if symmetry_error > 2.0e-10 * scale:
        raise ValueError(f"Matrix has material asymmetry ({symmetry_error:.6g}).")
    symmetric = 0.5 * (array + array.T)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    singular_values = np.linalg.svd(symmetric, compute_uv=False)
    leading = float(singular_values[0]) if singular_values.size else 0.0
    if rtol is None:
        tolerance = max(array.shape) * np.finfo(np.float64).eps * leading
    else:
        rtol = float(rtol)
        if not np.isfinite(rtol) or rtol <= 0.0:
            raise ValueError("rtol must be finite and positive.")
        tolerance = rtol * leading
    rank = int(np.sum(singular_values > tolerance))
    condition = (
        float("inf")
        if rank < array.shape[0] or singular_values[-1] <= 0.0
        else float(singular_values[0] / singular_values[-1])
    )
    null_mask = np.abs(eigenvalues) <= tolerance
    return SymmetricRankDiagnostics(
        symmetry_error=symmetry_error,
        eigenvalues=eigenvalues,
        singular_values=singular_values,
        rank=rank,
        condition_number=condition,
        tolerance=float(tolerance),
        null_space=eigenvectors[:, null_mask],
    )
