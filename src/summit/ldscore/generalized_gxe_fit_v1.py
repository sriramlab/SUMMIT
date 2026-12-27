"""Narrow adapter from variant-LD-score references to contextual trait/fit V1."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import least_squares

from summit.context.fit import (
    ContextJackknifeError,
    ContextNormalEquations,
    ContextRankError,
    solve_context_normal_equations,
)
from summit.context.fit_v1 import (
    DEFAULT_FIT_V1_RTOL,
    assemble_contextual_normal_equations_from_moments_v1,
)
from summit.context import crossblock_signal as _crossblock
from summit.context import normalization_term as _normalization
from summit.context import person_level as _person_level
from summit.context.masses import LEGACY_MASSES_MESSAGE, differ_only_in_rounding
from summit.context.oracle import (
    DELETED_GRAM_NORMALIZATION_LABELS,
    DifferentPersonTerms,
    coefficients_to_omegas,
    different_person_correction,
    omegas_to_coefficients,
    resolve_deleted_gram_normalization,
    resolve_different_person_terms,
    resolve_study_same_person,
    same_people,
)
from summit.context.spec import (
    ContextComponentIndex,
    freeze_context_mapping,
    owned_readonly_array,
)
from summit.context.trait_v1 import ContextualTraitMomentsV1
from summit.ldscore.generalized_gxe_reference_v1 import (
    GENERALIZED_GXE_VARIANT_JACKKNIFE_METHOD,
    GeneralizedGxEVariantReferenceArtifactV1,
    _reference_moments_after_deleting_variant_blocks_prevalidated_v1,
)
from summit.ldscore.generalized_gxe_probe_noise import (
    PROBE_COVARIANCE_METHOD,
    PROBE_NOISE_NOTE_SHARE,
    ProbeNoiseWarning,
    probe_noise_diagnostic,
    resolve_probe_covariance,
)
from summit.ldscore.generalized_gxe_variant import (
    GENERALIZED_GXE_VARIANT_REFERENCE_KIND,
    GENERALIZED_GXE_VARIANT_SCIENTIFIC_CONTRACT,
)
from summit.core.jackknife import delete_one as _size_weighted_delete_one
from summit.ldscore.generalized_gxe_third_moments import three_person_moments
from summit.ldscore.generalized_gxe_related import without_relatives
from summit.ldscore.generalized_gxe_variant_layer import (
    align_generalized_gxe_trait_targets_v1,
    merge_generalized_gxe_reference_blocks_v1,
    merge_generalized_gxe_trait_blocks_v1,
    note_emptied_blocks,
    restrict_generalized_gxe_reference_targets_v1,
)
from summit.ldscore.generalized_gxe_trait_summary import (
    GeneralizedGxETraitSummary,
)


PROBE_COVARIANCE_UNAVAILABLE_NOTE = (
    "the reference has no per-probe-column numerators, so the standard errors leave out the variance its random "
    "probe vectors add; rebuild the reference with them (the default for the symmetric layout) to include it")

GENERALIZED_GXE_VARIANT_FIT_KIND = "summit.generalized_gxe.variant_ldscore_fit"


@dataclass(frozen=True)
class ProfiledResponseRankFitResultV1:
    """PSD fit with a fixed rank for the baseline-orthogonal response block."""

    response_rank: int
    coefficients: np.ndarray
    genetic_coefficients: np.ndarray
    residual_coefficients: np.ndarray
    omega: np.ndarray
    alignment: np.ndarray
    conditional_response: np.ndarray
    response_factor: np.ndarray
    objective_metric: str
    objective_rank: int
    profiled_quadratic_distance: float
    optimizer_cost: float
    optimizer_optimality: float
    optimizer_evaluations: int
    optimizer_status: int
    optimizer_message: str
    normal_equation_relative_residual: float

    def __post_init__(self) -> None:
        for name in (
            "coefficients",
            "genetic_coefficients",
            "residual_coefficients",
            "omega",
            "alignment",
            "conditional_response",
            "response_factor",
        ):
            object.__setattr__(
                self, name, owned_readonly_array(getattr(self, name))
            )


def _rank_parameterization(
    parameters: np.ndarray,
    *,
    response_count: int,
    response_rank: int,
    components: ContextComponentIndex,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return genetic coefficients, Jacobian, Omega, alignment, and factor."""
    p = response_count
    r = response_rank
    expected = 1 + p + p * r
    if parameters.shape != (expected,):
        raise ValueError("rank-fit parameter vector has the wrong dimension")
    baseline = float(np.exp(parameters[0]))
    alignment = np.asarray(parameters[1 : 1 + p], dtype=np.float64)
    factor = np.asarray(parameters[1 + p :], dtype=np.float64).reshape(p, r)
    omega = np.zeros((p + 1, p + 1), dtype=np.float64)
    omega[0, 0] = baseline
    omega[0, 1:] = omega[1:, 0] = baseline * alignment
    omega[1:, 1:] = (
        baseline * np.outer(alignment, alignment) + factor @ factor.T
    )
    genetic = omegas_to_coefficients(omega[None, :, :], components)

    derivative_matrices: list[np.ndarray] = []
    baseline_derivative = np.zeros_like(omega)
    baseline_derivative[0, 0] = baseline
    baseline_derivative[0, 1:] = baseline_derivative[1:, 0] = (
        baseline * alignment
    )
    baseline_derivative[1:, 1:] = baseline * np.outer(
        alignment, alignment
    )
    derivative_matrices.append(baseline_derivative)
    for index in range(p):
        derivative = np.zeros_like(omega)
        unit = np.zeros(p, dtype=np.float64)
        unit[index] = 1.0
        derivative[0, 1:] = derivative[1:, 0] = baseline * unit
        derivative[1:, 1:] = baseline * (
            np.outer(unit, alignment) + np.outer(alignment, unit)
        )
        derivative_matrices.append(derivative)
    for column in range(r):
        for row in range(p):
            derivative = np.zeros_like(omega)
            unit = np.zeros(p, dtype=np.float64)
            unit[row] = 1.0
            derivative[1:, 1:] = np.outer(unit, factor[:, column]) + np.outer(
                factor[:, column], unit
            )
            derivative_matrices.append(derivative)
    jacobian = np.column_stack(
        [
            omegas_to_coefficients(value[None, :, :], components)
            for value in derivative_matrices
        ]
    )
    return genetic, jacobian, omega, alignment, factor


def fit_profiled_response_rank_v1(
    equations: ContextNormalEquations,
    components: ContextComponentIndex,
    *,
    response_rank: int,
    initial_genetic_coefficients: object | None = None,
    coefficient_covariance: object | None = None,
    maximum_evaluations: int = 4000,
) -> ProfiledResponseRankFitResultV1:
    """Fit rank 0 or 1 response geometry while profiling residual terms.

    The single-annotation covariance is parameterized as
    ``Omega=[[h, h*a.T], [h*a, h*a*a.T + B*B.T]]``.  This guarantees a PSD
    covariance and ``rank(S_perp) <= response_rank``.  Residual covariance
    components are solved exactly at every genetic parameter value.  When a
    coefficient covariance is supplied, the objective is the covariance-
    weighted distance from the raw genetic estimate; this is the appropriate
    default for method-of-moments systems whose normal matrix can be indefinite.
    """
    if not isinstance(equations, ContextNormalEquations):
        raise ValueError("equations must be ContextNormalEquations")
    if not isinstance(components, ContextComponentIndex):
        raise ValueError("components must be a ContextComponentIndex")
    if len(components.annotation_names) != 1:
        raise ValueError("response-rank fitting currently requires one annotation")
    q = components.pair_index.num_basis
    p = q - 1
    if isinstance(response_rank, bool) or response_rank not in (0, 1):
        raise ValueError("response_rank must be zero or one")
    if response_rank > p:
        raise ValueError("response_rank exceeds the response dimension")
    if (
        isinstance(maximum_evaluations, bool)
        or not isinstance(maximum_evaluations, int)
        or maximum_evaluations < 1
    ):
        raise ValueError("maximum_evaluations must be a positive integer")
    c = len(components)
    if equations.genetic_count != c:
        raise ValueError("normal equation genetic count does not match components")
    matrix = np.asarray(equations.matrix, dtype=np.float64)
    rhs = np.asarray(equations.rhs, dtype=np.float64)
    if matrix.shape != (len(rhs), len(rhs)) or len(rhs) <= c:
        raise ValueError("normal equation has incompatible dimensions")
    if equations.target_source and coefficient_covariance is None:
        raise ValueError("a fit on some target SNPs needs coefficient_covariance for its response rank")
    if not equations.target_source:
        matrix = 0.5 * (matrix + matrix.T)
    genetic_matrix = matrix[:c, :c]
    cross_matrix = matrix[:c, c:]
    residual_matrix = matrix[c:, c:]
    genetic_rhs = rhs[:c]
    residual_rhs = rhs[c:]
    residual_cross_solve = np.linalg.solve(residual_matrix, cross_matrix.T)
    residual_rhs_solve = np.linalg.solve(residual_matrix, residual_rhs)
    if coefficient_covariance is None:
        profile_matrix = genetic_matrix - cross_matrix @ residual_cross_solve
        profile_matrix = 0.5 * (profile_matrix + profile_matrix.T)
        profile_rhs = genetic_rhs - cross_matrix @ residual_rhs_solve
        profile_values, profile_vectors = np.linalg.eigh(profile_matrix)
        profile_scale = max(float(profile_values[-1]), 1.0)
        if profile_values[0] <= 1.0e-12 * profile_scale:
            raise ValueError(
                "profiled genetic normal matrix is not positive definite; "
                "supply coefficient_covariance for a covariance-weighted fit"
            )
        unrestricted = np.linalg.solve(profile_matrix, profile_rhs)
        retained_profile = np.ones(c, dtype=bool)
        objective_metric = "profiled_normal_equation"
    else:
        covariance = np.asarray(coefficient_covariance, dtype=np.float64)
        if covariance.shape != (c, c) or np.any(~np.isfinite(covariance)):
            raise ValueError("coefficient_covariance has incompatible dimensions")
        covariance_scale = max(
            float(np.max(np.abs(covariance), initial=0.0)),
            np.finfo(np.float64).tiny,
        )
        asymmetry = float(
            np.max(np.abs(covariance - covariance.T), initial=0.0)
        )
        if asymmetry > 1.0e-10 * covariance_scale:
            raise ValueError("coefficient_covariance is materially asymmetric")
        covariance = 0.5 * (covariance + covariance.T)
        covariance_values, covariance_vectors = np.linalg.eigh(covariance)
        covariance_tolerance = (
            max(100.0 * np.finfo(np.float64).eps, 1.0e-10)
            * max(float(np.max(np.abs(covariance_values))), np.finfo(np.float64).tiny)
        )
        if covariance_values[0] < -covariance_tolerance:
            raise ValueError("coefficient_covariance is not positive semidefinite")
        retained_covariance = covariance_values > covariance_tolerance
        if not np.any(retained_covariance):
            raise ValueError("coefficient_covariance has zero numerical rank")
        covariance_precision = (
            covariance_vectors[:, retained_covariance]
            / covariance_values[retained_covariance]
        ) @ covariance_vectors[:, retained_covariance].T
        profile_matrix = 0.5 * (
            covariance_precision + covariance_precision.T
        )
        profile_values, profile_vectors = np.linalg.eigh(profile_matrix)
        profile_tolerance = 1.0e-10 * max(
            float(np.max(np.abs(profile_values))), np.finfo(np.float64).tiny
        )
        retained_profile = profile_values > profile_tolerance
        unrestricted = np.linalg.solve(matrix, rhs)[:c]
        objective_metric = "genetic_jackknife_covariance_precision"
    profile_factor = (
        np.sqrt(profile_values[retained_profile])[:, None]
        * profile_vectors[:, retained_profile].T
    )

    if initial_genetic_coefficients is None:
        initial_omega = coefficients_to_omegas(unrestricted, components)[0]
        values, vectors = np.linalg.eigh(0.5 * (initial_omega + initial_omega.T))
        initial_omega = (vectors * np.maximum(values, 0.0)) @ vectors.T
    else:
        initial = np.asarray(initial_genetic_coefficients, dtype=np.float64)
        if initial.shape != (c,) or np.any(~np.isfinite(initial)):
            raise ValueError("initial genetic coefficients are invalid")
        initial_omega = coefficients_to_omegas(initial, components)[0]
        if np.linalg.eigvalsh(0.5 * (initial_omega + initial_omega.T))[0] < -1.0e-10:
            raise ValueError("initial genetic covariance must be positive semidefinite")
    omega_scale = max(float(np.max(np.abs(initial_omega), initial=0.0)), 1.0e-12)
    baseline = max(float(initial_omega[0, 0]), 1.0e-10 * omega_scale)
    alignment = initial_omega[0, 1:] / baseline
    conditional = initial_omega[1:, 1:] - baseline * np.outer(
        alignment, alignment
    )
    conditional_values, conditional_vectors = np.linalg.eigh(
        0.5 * (conditional + conditional.T)
    )
    order = np.argsort(conditional_values)[::-1]
    conditional_values = np.maximum(conditional_values[order], 0.0)
    conditional_vectors = conditional_vectors[:, order]

    starts: list[np.ndarray] = []
    base = np.concatenate(([np.log(baseline)], alignment))
    if response_rank == 0:
        starts.append(base)
    else:
        for index in range(p):
            magnitude = np.sqrt(
                max(float(conditional_values[index]), 1.0e-10 * omega_scale)
            )
            starts.append(
                np.concatenate((base, magnitude * conditional_vectors[:, index]))
            )
        starts.append(np.concatenate((base, np.zeros(p, dtype=np.float64))))

    def residual(parameters: np.ndarray) -> np.ndarray:
        genetic, _, _, _, _ = _rank_parameterization(
            parameters,
            response_count=p,
            response_rank=response_rank,
            components=components,
        )
        return profile_factor @ (genetic - unrestricted)

    def jacobian(parameters: np.ndarray) -> np.ndarray:
        _, genetic_jacobian, _, _, _ = _rank_parameterization(
            parameters,
            response_count=p,
            response_rank=response_rank,
            components=components,
        )
        return profile_factor @ genetic_jacobian

    lower = np.full(len(starts[0]), -np.inf, dtype=np.float64)
    upper = np.full(len(starts[0]), np.inf, dtype=np.float64)
    lower[0], upper[0] = -35.0, 35.0
    solutions = [
        least_squares(
            residual,
            start,
            jac=jacobian,
            bounds=(lower, upper),
            method="trf",
            ftol=1.0e-12,
            xtol=1.0e-12,
            gtol=1.0e-12,
            max_nfev=maximum_evaluations,
        )
        for start in starts
    ]
    successful = [solution for solution in solutions if solution.success]
    if not successful:
        messages = "; ".join(str(solution.message) for solution in solutions)
        raise RuntimeError(f"response-rank optimization failed: {messages}")
    solution = min(successful, key=lambda value: (value.cost, value.optimality))
    genetic, _, omega, fitted_alignment, response_factor = _rank_parameterization(
        np.asarray(solution.x, dtype=np.float64),
        response_count=p,
        response_rank=response_rank,
        components=components,
    )
    residual_coefficients = np.linalg.solve(
        residual_matrix, residual_rhs - cross_matrix.T @ genetic
    )
    coefficients = np.concatenate((genetic, residual_coefficients))
    normal_residual = matrix @ coefficients - rhs
    relative_residual = float(
        np.linalg.norm(normal_residual)
        / max(np.linalg.norm(rhs), np.finfo(np.float64).tiny)
    )
    fitted_conditional = response_factor @ response_factor.T
    minimum = float(np.linalg.eigvalsh(0.5 * (omega + omega.T))[0])
    if minimum < -1.0e-9 * max(float(np.max(np.abs(omega))), 1.0):
        raise RuntimeError("response-rank parameterization produced non-PSD Omega")
    return ProfiledResponseRankFitResultV1(
        response_rank=response_rank,
        coefficients=coefficients,
        genetic_coefficients=genetic,
        residual_coefficients=residual_coefficients,
        omega=omega,
        alignment=fitted_alignment,
        conditional_response=fitted_conditional,
        response_factor=response_factor,
        objective_metric=objective_metric,
        objective_rank=int(np.sum(retained_profile)),
        profiled_quadratic_distance=float(np.sqrt(2.0 * solution.cost)),
        optimizer_cost=float(solution.cost),
        optimizer_optimality=float(solution.optimality),
        optimizer_evaluations=int(solution.nfev),
        optimizer_status=int(solution.status),
        optimizer_message=str(solution.message),
        normal_equation_relative_residual=relative_residual,
    )


def _select_trait(
    trait: GeneralizedGxETraitSummary,
    selector: str | int | None,
) -> tuple[int, str]:
    if selector is None:
        if trait.n_traits != 1:
            raise ValueError("trait_selector is required for a multi-trait artifact")
        return 0, trait.trait_ids[0]
    index = trait.trait_index(selector)
    return index, trait.trait_ids[index]


def validate_generalized_gxe_trait_compatibility_v1(
    reference: GeneralizedGxEVariantReferenceArtifactV1,
    trait: GeneralizedGxETraitSummary,
) -> Mapping[str, Any]:
    """Check concrete axes and dimensions without cryptographic identities."""
    if not isinstance(reference, GeneralizedGxEVariantReferenceArtifactV1):
        raise ValueError("reference must be a generalized variant-LD-score artifact")
    if not isinstance(trait, GeneralizedGxETraitSummary):
        raise ValueError("trait must be a generalized per-variant trait summary")
    mismatches: list[str] = []
    if reference.component_index.entries != trait.component_index.entries:
        mismatches.append("component_order")
    if reference.block_labels != trait.group_ids:
        mismatches.append("group_ids")
    if reference.n_variants != trait.n_variants:
        mismatches.append("variant_count")
    if tuple(reference.manifest["axes"]["residual_components"]["names"]) != trait.residual_names:
        mismatches.append("residual_component_names")
    if not np.array_equal(reference.annotation_masses, trait.annotation_masses):
        mismatches.append("annotation_masses")
    if not np.array_equal(
        reference.block_annotation_mass, trait.group_annotation_masses
    ):
        mismatches.append("group_annotation_masses")
    if not np.array_equal(reference.group_variant_counts, trait.group_variant_counts):
        mismatches.append("group_variant_counts")
    if mismatches and set(mismatches) <= {"annotation_masses", "group_annotation_masses"} and all(
        np.array_equal(left, right) or differ_only_in_rounding(left, right)
        for left, right in ((reference.annotation_masses, trait.annotation_masses),
                            (reference.block_annotation_mass, trait.group_annotation_masses))
    ):
        raise ValueError(LEGACY_MASSES_MESSAGE)
    if mismatches:
        raise ValueError(
            "Generalized variant-LD-score reference/trait compatibility mismatch: "
            + ", ".join(sorted(set(mismatches)))
        )
    return freeze_context_mapping(
        {
            "reference_kind": GENERALIZED_GXE_VARIANT_REFERENCE_KIND,
            "variant_count": reference.n_variants,
            "basis_count": reference.component_index.pair_index.num_basis,
            "annotation_count": len(reference.component_index.annotation_names),
            "component_count": len(reference.component_index),
            "block_count": len(reference.block_labels),
            "group_sequence": list(reference.block_labels),
            "compatibility_policy": "direct_axes_dimensions_and_masses_v1",
        }
    )


def _trait_moments_after_deleting_blocks(
    trait: GeneralizedGxETraitSummary,
    blocks: Sequence[str],
) -> ContextualTraitMomentsV1:
    requested = tuple(blocks)
    if len(set(requested)) != len(requested):
        raise ValueError("deleted variant blocks must be unique")
    unknown = set(requested) - set(trait.group_ids)
    if unknown:
        raise ValueError(f"unknown variant blocks: {sorted(unknown)}")
    if not requested:
        return trait.full_moments
    deleted_set = set(requested)
    return trait.moments_without(np.asarray([label in deleted_set for label in trait.group_ids], dtype=bool))


def resolve_generalized_gxe_study_same_person_v1(
    reference: GeneralizedGxEVariantReferenceArtifactV1,
    trait: GeneralizedGxETraitSummary,
    *,
    study_rows: object | None = None,
    same_person_transport: str | None = None,
) -> tuple[np.ndarray | None, str]:
    """Choose the trait's same-person term for the transported reference Gram.

    ``study_rows`` are the trait's people as indices into the reference
    sample axis.  With a composable reference (per-person kernel diagonals)
    they give the exact own-row term.  Otherwise the reference and trait
    projection moments give the release-safe summary form, or, for artifacts
    without them, the context fourth moments.  Without either, the legacy
    ``(n_S/n_R) D_R`` is kept, with a warning when the sample sizes differ.
    ``same_person_transport`` forces one choice.
    """
    return resolve_study_same_person(
        reference.same_person,
        reference_n=reference.n_samples,
        study_n=trait.n_samples,
        annotation_count=len(reference.component_index.annotation_names),
        component_kernel_diagonal=reference.component_kernel_diagonal,
        study_rows=study_rows,
        reference_fourth_moments=reference.context_fourth_moments,
        study_fourth_moments=trait.context_fourth_moments,
        reference_projection=reference.context_projection,
        study_projection=trait.context_projection,
        requested=same_person_transport,
        stacklevel=3,
    )


def _without_related_people(
    reference: GeneralizedGxEVariantReferenceArtifactV1,
    trait: GeneralizedGxETraitSummary,
    study_rows: object | None,
) -> GeneralizedGxEVariantReferenceArtifactV1:
    """The reference without the pairs of related people that the fit leaves out (summit.ldscore.generalized_gxe_related)."""
    if reference.manifest.get("relatives") is None and trait.related is None:
        return reference
    itself = same_people(trait.n_samples, reference.n_samples, trait.context_projection, reference.context_projection)
    return without_relatives(reference, trait, itself=itself, within=study_rows is not None and not itself)


def resolve_generalized_gxe_different_person_v1(
    reference: GeneralizedGxEVariantReferenceArtifactV1,
    trait: GeneralizedGxETraitSummary,
    *,
    different_person_transport: str | None = None,
    deletion_normalization: str | None = None,
    study_rows: object | None = None,
) -> DifferentPersonTerms:
    """Resolve the different-person transport (summit.context.oracle.DifferentPersonTerms).

    With both cohorts' projection moments, a study of other people takes the
    factorized transport, ``kron(1, H_S) + kron(L, X_S)``: the study's projection
    terms and exposures with the reference's LD scalars.  The reference fitted to
    itself, and a study within it (given by ``study_rows``), take the
    projection-corrected transport, which also carries the reference's departure
    from that form (its realized different-person fluctuation and probe noise)
    for the pairs the two share.  Without projection moments the composition
    correction needs the context second and fourth moments; the reference's
    per-block LD scalars are derived from its published block numerators and
    same-person matrix.  Otherwise the legacy scaling is kept.  The
    ``"retained"`` deletion normalization, kept to reproduce fits made before 19
    December 2026, also keeps their transport.
    """
    retained = (
        resolve_deleted_gram_normalization(deletion_normalization, target_source=True)
        == "retained"
    )
    return resolve_different_person_terms(
        reference_n=reference.n_samples,
        study_n=trait.n_samples,
        reference_second_moments=reference.context_second_moments,
        reference_fourth_moments=reference.context_fourth_moments,
        study_second_moments=trait.context_second_moments,
        study_fourth_moments=trait.context_fourth_moments,
        reference_projection=None if retained else reference.context_projection,
        study_projection=None if retained else trait.context_projection,
        requested=different_person_transport,
        study_within_reference=study_rows is not None,
        stacklevel=3,
    )


def assemble_generalized_gxe_normal_equations_v1(
    reference: GeneralizedGxEVariantReferenceArtifactV1,
    trait: GeneralizedGxETraitSummary,
    *,
    trait_selector: str | int | None = None,
    deleted_blocks: Sequence[str] = (),
    study_rows: object | None = None,
    same_person_transport: str | None = None,
    different_person_transport: str | None = None,
    deletion_normalization: str | None = None,
) -> ContextNormalEquations:
    """Use the shared fit assembly from compact reference and trait moments."""
    return assemble_generalized_gxe_normal_equation_batch_v1(
        reference,
        trait,
        trait_selector=trait_selector,
        deleted_block_sets=(deleted_blocks,),
        study_rows=study_rows,
        same_person_transport=same_person_transport,
        different_person_transport=different_person_transport,
        deletion_normalization=deletion_normalization,
    )[0]


def _assemble_generalized_gxe_normal_equations_prevalidated_v1(
    reference: GeneralizedGxEVariantReferenceArtifactV1,
    trait: GeneralizedGxETraitSummary,
    *,
    trait_selector: str | int | None,
    deleted_blocks: Sequence[str],
    study_same_person: np.ndarray | None = None,
    same_person_transport: str | None = None,
    terms: DifferentPersonTerms | None = None,
    ld_scalars: np.ndarray | None = None,
    deletion_normalization: str | None = None,
) -> ContextNormalEquations:
    """Assemble after one enclosing compatibility validation.

    ``terms`` are the resolved different-person terms (None: legacy scaling)
    and ``ld_scalars`` the reference's LD scalars for them
    (``reference.transport_ld_scalars(terms)``), formed once per batch.
    """
    normalization = resolve_deleted_gram_normalization(
        deletion_normalization, target_source=True
    )
    trait_index, _ = _select_trait(trait, trait_selector)
    if isinstance(deleted_blocks, (str, bytes)):
        raise ValueError("deleted variant blocks must be a sequence")
    requested = tuple(deleted_blocks)
    # Rows by columns: a fit on some target SNPs, and by default every
    # delete-block replicate, which is the fit on the SNPs outside the block.
    directed = reference.target_restriction is not None or (
        normalization == "target_source" and bool(requested)
    )
    reference_moments = (
        _reference_moments_after_deleting_variant_blocks_prevalidated_v1(
            reference, requested, deletion_normalization=normalization
        )
    )
    trait_moments = _trait_moments_after_deleting_blocks(trait, requested)
    correction = None
    if terms is not None and terms.exposure_difference is not None:
        # Drop the deleted blocks' LD scalars; normalize and orient as the
        # deleted reference Gram is: retained target masses on the rows, full
        # source masses on the columns ("retained" uses the retained masses on
        # both), rows by columns for a directed system.
        retained = np.asarray(
            [label not in set(requested) for label in reference.block_labels],
            dtype=bool,
        )
        scalars = reference.transport_ld_scalars(terms) if ld_scalars is None else ld_scalars
        source_scalars = None
        if reference.target_restriction is not None:
            source_scalars = reference.transport_source_ld_scalars(terms)
        elif directed:
            source_scalars = np.sum(scalars, axis=0, dtype=np.float64)
        correction = different_person_correction(
            scalars,
            terms.exposure_difference,
            masses=reference_moments.annotation_masses,
            retained=retained,
            source_masses=(
                None if normalization == "retained" else reference.source_masses
            ),
            source_scalars=source_scalars,
        )
    return assemble_contextual_normal_equations_from_moments_v1(
        component_index=reference.component_index,
        reference_n=reference.n_samples,
        trait=trait,
        trait_index=trait_index,
        deleted_groups=requested,
        reference_moments=reference_moments,
        trait_moments=trait_moments,
        study_same_person=study_same_person,
        same_person_transport=same_person_transport,
        different_person_correction=correction,
        different_person_transport="scaled_legacy" if terms is None else terms.label,
        target_source=directed,
        different_person_terms=terms,
        # The residual moments do not involve the target SNPs: their rows keep
        # the full system's traces in every replicate.
        full_genetic_residual=trait.full_moments.genetic_residual if directed else None,
    )


def assemble_generalized_gxe_normal_equation_batch_v1(
    reference: GeneralizedGxEVariantReferenceArtifactV1,
    trait: GeneralizedGxETraitSummary,
    *,
    trait_selector: str | int | None = None,
    deleted_block_sets: Sequence[Sequence[str]],
    study_rows: object | None = None,
    same_person_transport: str | None = None,
    different_person_transport: str | None = None,
    deletion_normalization: str | None = None,
) -> tuple[ContextNormalEquations, ...]:
    """Validate once and assemble several full/deleted summary systems.

    The study same-person term and the exposure difference ``F_S - s F_R``
    are formed once. Every deleted system reuses the full study same-person
    term; its different-person correction drops the deleted blocks' LD
    scalars. A deleted Gram and its correction keep that deletion's retained
    annotation masses on the target rows and the full masses on the source
    columns. By default (``deletion_normalization="target_source"``) a deleted
    system is the fit on the SNPs outside the deleted blocks, rows by columns,
    with the residual rows of the full system; ``"full_source"`` averages the
    two orientations, as fits from 19 to 20 December 2026 did, and
    ``"retained"`` uses the retained masses on both sides, as fits before 19
    December 2026 did (summit.context.oracle.DELETED_GRAM_NORMALIZATIONS).
    """
    normalization = resolve_deleted_gram_normalization(
        deletion_normalization, target_source=True
    )
    validate_generalized_gxe_trait_compatibility_v1(reference, trait)
    reference = _without_related_people(reference, trait, study_rows)
    if isinstance(deleted_block_sets, (str, bytes)):
        raise ValueError("deleted_block_sets must be a sequence of sequences")
    study_same_person, transport = resolve_generalized_gxe_study_same_person_v1(
        reference,
        trait,
        study_rows=study_rows,
        same_person_transport=same_person_transport,
    )
    terms = resolve_generalized_gxe_different_person_v1(
        reference,
        trait,
        different_person_transport=different_person_transport,
        deletion_normalization=normalization,
        study_rows=study_rows,
    )
    scalars = (
        None if terms.exposure_difference is None else reference.transport_ld_scalars(terms)
    )
    return tuple(
        _assemble_generalized_gxe_normal_equations_prevalidated_v1(
            reference,
            trait,
            trait_selector=trait_selector,
            deleted_blocks=deleted,
            study_same_person=study_same_person,
            same_person_transport=transport,
            terms=terms,
            ld_scalars=scalars,
            deletion_normalization=normalization,
        )
        for deleted in deleted_block_sets
    )


@dataclass(frozen=True)
class GeneralizedGxEVariantFitResultV1:
    manifest: Mapping[str, Any]
    component_index: ContextComponentIndex
    selected_trait_id: str
    selected_trait_index: int
    normal_matrix: np.ndarray
    normal_rhs: np.ndarray
    traces: np.ndarray
    annotation_masses: np.ndarray
    reference_genetic_gram: np.ndarray
    transferred_genetic_gram: np.ndarray
    raw_coefficients: np.ndarray
    raw_genetic_coefficients: np.ndarray
    raw_residual_coefficients: np.ndarray
    raw_omegas: np.ndarray
    raw_loo_coefficients: np.ndarray
    raw_jackknife_covariance: np.ndarray
    raw_standard_errors: np.ndarray
    raw_solve_residual: np.ndarray
    raw_solve_eigenvalues: np.ndarray
    raw_solve_singular_values: np.ndarray
    raw_solve_retained_directions: np.ndarray
    raw_solve_null_space: np.ndarray
    # Between-block signal covariance added to the jackknife (zeros when not
    # applied), their sum, and the jackknife-only standard errors.
    # ``raw_standard_errors`` are the square roots of ``raw_covariance``,
    # except the N×E rows, which are NaN when the person-level term was not
    # applied (the jackknife holds their moments fixed).
    raw_crossblock_covariance: np.ndarray | None = None
    raw_covariance: np.ndarray | None = None
    raw_jackknife_standard_errors: np.ndarray | None = None
    # Person-level (same-person and cross) covariance of the coefficients
    # (summit.context.person_level), zeros when not applied; part of
    # ``raw_covariance``.
    raw_person_level_covariance: np.ndarray | None = None
    # Probe SD of every coefficient from the reference's per-probe-column
    # numerators (None when the reference does not carry them); details,
    # including the note, are in manifest["probe_noise"].
    raw_probe_standard_errors: np.ndarray | None = None
    # Probe covariance of the coefficients (the delete-one-probe jackknife,
    # summit.ldscore.generalized_gxe_probe_noise), zeros when not applied;
    # part of ``raw_covariance``.
    raw_probe_covariance: np.ndarray | None = None
    # The normalization term (summit.context.normalization_term) with the
    # floor's diagonal increments, zeros when not applied; part of
    # ``raw_covariance``. ``raw_degrees_of_freedom`` are
    # the effective degrees of freedom of each standard error for t intervals
    # (None in results made before the term existed).
    raw_normalization_covariance: np.ndarray | None = None
    raw_degrees_of_freedom: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.component_index, ContextComponentIndex):
            raise ValueError("component_index must be a ContextComponentIndex")
        if self.raw_crossblock_covariance is None:
            object.__setattr__(self, "raw_crossblock_covariance",
                               np.zeros_like(self.raw_jackknife_covariance))
        if self.raw_person_level_covariance is None:
            object.__setattr__(self, "raw_person_level_covariance",
                               np.zeros_like(self.raw_jackknife_covariance))
        if self.raw_probe_covariance is None:
            object.__setattr__(self, "raw_probe_covariance",
                               np.zeros_like(self.raw_jackknife_covariance))
        if self.raw_normalization_covariance is None:
            object.__setattr__(self, "raw_normalization_covariance",
                               np.zeros_like(self.raw_jackknife_covariance))
        if self.raw_covariance is None:
            object.__setattr__(self, "raw_covariance", np.asarray(
                self.raw_jackknife_covariance) + np.asarray(self.raw_crossblock_covariance)
                + np.asarray(self.raw_person_level_covariance) + np.asarray(self.raw_probe_covariance)
                + np.asarray(self.raw_normalization_covariance))
        if self.raw_jackknife_standard_errors is None:
            object.__setattr__(self, "raw_jackknife_standard_errors", np.sqrt(
                np.maximum(np.diag(np.asarray(self.raw_jackknife_covariance)), 0.0)))
        for name in (
            "normal_matrix",
            "normal_rhs",
            "traces",
            "annotation_masses",
            "reference_genetic_gram",
            "transferred_genetic_gram",
            "raw_coefficients",
            "raw_genetic_coefficients",
            "raw_residual_coefficients",
            "raw_omegas",
            "raw_loo_coefficients",
            "raw_jackknife_covariance",
            "raw_standard_errors",
            "raw_solve_residual",
            "raw_solve_eigenvalues",
            "raw_solve_singular_values",
            "raw_solve_retained_directions",
            "raw_solve_null_space",
            "raw_crossblock_covariance",
            "raw_covariance",
            "raw_jackknife_standard_errors",
            "raw_person_level_covariance",
            "raw_probe_covariance",
            "raw_normalization_covariance",
        ):
            object.__setattr__(
                self, name, owned_readonly_array(getattr(self, name))
            )
        if self.raw_degrees_of_freedom is not None:
            object.__setattr__(
                self, "raw_degrees_of_freedom", owned_readonly_array(self.raw_degrees_of_freedom)
            )
        if self.raw_probe_standard_errors is not None:
            object.__setattr__(
                self,
                "raw_probe_standard_errors",
                owned_readonly_array(self.raw_probe_standard_errors),
            )
        object.__setattr__(
            self, "manifest", freeze_context_mapping(dict(self.manifest))
        )

    @property
    def raw_rank(self) -> int:
        return int(self.manifest["solve"]["rank"])


def _target_matching_record(
    reference: GeneralizedGxEVariantReferenceArtifactV1,
    groups: Sequence[str],
    sizes: np.ndarray,
) -> dict[str, Any]:
    """What a restricted or merged fit changed: the restriction, the merge and the jackknife blocks it used."""
    restriction = reference.target_restriction
    merge = reference.block_merge
    return {
        "target_restriction": None if restriction is None else {
            name: restriction[name]
            for name in (
                "kept_variants", "dropped_variants", "kept_mask_sha256", "unmatched_ids",
                "kept_weight_fraction", "blocks_with_approximated_rows",
                "largest_approximated_share", "median_approximated_share", "emptied_blocks",
            )
        },
        "block_merge": None if merge is None else {
            "source_block_count": len(merge["source_block_labels"]),
            "merged_block_count": len(reference.block_labels),
        },
        "jackknife_weighting": "size_weighted_delete_one_kept_target_snps_v1",
        "jackknife_blocks": list(groups),
        "jackknife_block_sizes": [int(value) for value in sizes],
        "source_variants": "all_reference_snps",
    }


def fit_generalized_gxe_variant_model_v1(
    reference: GeneralizedGxEVariantReferenceArtifactV1,
    trait: GeneralizedGxETraitSummary,
    *,
    trait_selector: str | int | None = None,
    rtol: float | None = None,
    study_rows: object | None = None,
    same_person_transport: str | None = None,
    different_person_transport: str | None = None,
    standard_errors: str | None = None,
    person_level: str | bool | None = None,
    probe_covariance: str | bool | None = None,
    normalization_term: str | bool | None = None,
    deletion_normalization: str | None = None,
    snps: object | None = None,
    exclude_snps: object | None = None,
    jackknife_blocks: object | None = None,
) -> GeneralizedGxEVariantFitResultV1:
    """Solve the moment equations of one trait, with an every-block jackknife.

    See :func:`resolve_generalized_gxe_study_same_person_v1` for
    ``study_rows`` and ``same_person_transport`` and
    :func:`resolve_generalized_gxe_different_person_v1` for
    ``different_person_transport``: a trait of other people takes the
    factorized different-person part, and ``study_rows`` (a trait within the
    reference) the projection-corrected one.  Both choices are recorded in the
    fit manifest.

    ``standard_errors="crossblock"`` (the default) adds the between-block
    signal covariance of the genetic moments to the jackknife covariance
    (:mod:`summit.context.crossblock_signal`); it uses the reference's
    per-block LD scalars and the trait's context second and fourth moments.
    ``"jackknife"`` keeps the SNP-block jackknife alone. A trait summary
    without context moments falls back to the jackknife with a
    :class:`~summit.context.crossblock_signal.CrossBlockSignalUnavailableWarning`.

    ``person_level`` adds the person-level covariance of the moments
    (:mod:`summit.context.person_level`), which the SNP-block jackknife misses
    because it holds the N×E (residual) moments fixed: ``"auto"`` (the
    default) when the trait summary carries its aggregates (``run_trait_batch``
    forms them), ``"on"`` to require it, ``"off"`` to leave it out. Without
    it the N×E rows (residual terms other than a constant) get no standard
    error (NaN), with a
    :class:`~summit.context.person_level.PersonLevelUnavailableWarning` when
    it was not asked to be left out.

    A reference that carries per-probe-column numerators adds the probe-noise
    diagnostic (:mod:`summit.ldscore.generalized_gxe_probe_noise`): the probe
    SD of each coefficient, its ratio to the jackknife SE and its share of the
    sampling variance, in ``manifest["probe_noise"]``, with one note (and a
    :class:`ProbeNoiseWarning`) when a G x E coefficient's share exceeds 10 %.
    The reference's build record (probe design, B, seed, target precision)
    is carried into ``manifest["reference_build"]``.

    ``probe_covariance`` adds that probe covariance (the variance the random
    vectors add) to the standard errors: ``"auto"`` (the default) when the
    reference carries the per-probe numerators, ``"on"`` to require them,
    ``"off"`` to leave it out, as fits made before it was added did (the
    diagnostic and its note are still reported). A reference without them
    leaves the SEs unchanged and says so in ``manifest["uncertainty"]["probe"]``.

    ``normalization_term`` adds the normalization term
    (:mod:`summit.context.normalization_term`): the variance that the
    realized phenotypic variance and the N×E moments get from the genetic
    similarity of different people, which no SNP-block jackknife sees. It is
    negative, and largest for the additive variance and the residual variance
    when the sample is large against the number of effective SNPs. It is an
    optional refinement: ``"off"`` (the default) leaves it out, which keeps
    those standard errors somewhat conservative; ``"auto"`` applies it when
    the reference carries third moments (built with ``third_moments=True``)
    and the trait summary its context moments; ``"on"`` requires it. The term is derived for Gaussian SNP effects; with sparse or
    heavy-tailed effects the SEs it gives remain somewhat too large. With it,
    each reported variance less the probe variance is at least
    ``(sqrt(v_off) - sqrt(v_diag))^2`` (the off-diagonal and same-person
    statistics whose sum each estimate is; the floored coefficients are listed
    in the manifest, their SEs are the smallest consistent with the two parts,
    and the increments are part of ``raw_normalization_covariance``), and
    ``raw_degrees_of_freedom`` gives each SE's effective degrees of freedom for
    t intervals, ``(B_eff - 1) min(1, v_total / v_jackknife)^2`` and at least
    1, with ``B_eff`` the effective number of jackknife blocks (the number of
    blocks when they are equal). A variance that stays negative (possible
    without the person-level term, which gives the bound) leaves a blank SE
    and degrees of freedom, with a warning, and is counted in the manifest.
    The fit warns when the probe noise of the reference's three-person
    moments moves an SE by more than 1 per cent, when
    kept target SNPs differ in LD from all SNPs by more than 5 per cent, and
    when the covariate projection carries enough leverage to make the N×E SEs
    too small (``manifest["uncertainty"]["projection_guard"]``).

    ``raw_covariance`` is the sum of ``raw_jackknife_covariance`` and the
    added terms ``raw_crossblock_covariance``, ``raw_person_level_covariance``,
    ``raw_probe_covariance`` and ``raw_normalization_covariance`` (zeros where
    not applied); ``manifest["uncertainty"]`` records each and lists the
    applied ones in ``added_terms``. They are different sources: products of
    SNP effects across blocks, person-level sampling of the N×E moments, the
    random probe vectors of the reference, and LD between the squared
    phenotypes of different people.

    Each delete-block system normalizes its Gram with the retained target
    mass on the rows and the full source mass on the columns. By default
    (``deletion_normalization="target_source"``) it is the fit on the SNPs
    outside the block, rows by columns, whose expected moments are exact;
    ``"full_source"`` averages the two orientations, as fits from 19 to 20
    December 2026 did, which inflates the jackknife variance of
    class-specific coefficients when there are several annotations (little
    for disjoint classes, by a few tenths for overlapping annotations). The
    full fit is the same either way. ``"retained"`` reproduces fits made
    before 19 December 2026, which used the retained mass on both sides.

    ``snps`` keeps only these target SNPs and ``exclude_snps`` drops these
    (SNP IDs, or boolean masks over the reference's SNPs), through the
    reference's variant layer
    (:func:`~summit.ldscore.generalized_gxe_variant_layer.restrict_generalized_gxe_reference_targets_v1`);
    the source SNPs, over which heritability is defined, stay those of the
    reference. The trait summary must cover the same target SNPs: one formed
    on all SNPs is summed again over the kept SNPs from its per-SNP
    statistics. The equations of such a fit have the kept SNPs on their rows
    and every source SNP on their columns, so their matrix is not symmetric
    (:func:`~summit.context.oracle.target_source_gram`). ``jackknife_blocks``
    merges the reference's blocks into that
    many runs of whole blocks, or into chromosomes (``"chromosome"``), or
    takes one label per block. A restricted or merged fit weights each
    block's delete-one replicate by the target SNPs it keeps (the
    size-weighted delete-one jackknife), and a block left without target
    SNPs leaves the jackknife. Without these options the fit is unchanged.
    """
    if snps is not None or exclude_snps is not None:
        reference = restrict_generalized_gxe_reference_targets_v1(
            reference, snps=snps, exclude_snps=exclude_snps
        )
    if isinstance(reference, GeneralizedGxEVariantReferenceArtifactV1) and isinstance(
        trait, GeneralizedGxETraitSummary
    ):
        trait = align_generalized_gxe_trait_targets_v1(reference, trait)
        if jackknife_blocks is not None:
            reference = merge_generalized_gxe_reference_blocks_v1(reference, jackknife_blocks)
        if reference.block_merge is not None:
            trait = merge_generalized_gxe_trait_blocks_v1(trait, reference)
    elif jackknife_blocks is not None:
        raise ValueError("jackknife_blocks needs a generalized reference and trait summary")
    normalization = resolve_deleted_gram_normalization(
        deletion_normalization, target_source=True
    )
    requested_standard_errors = _crossblock.resolve_standard_errors(standard_errors)
    requested_person_level = _person_level.resolve(person_level)
    requested_probe = resolve_probe_covariance(probe_covariance)
    requested_normalization = _normalization.resolve(normalization_term)
    compatibility = validate_generalized_gxe_trait_compatibility_v1(
        reference, trait
    )
    reference = _without_related_people(reference, trait, study_rows)
    trait_index, trait_id = _select_trait(trait, trait_selector)
    if isinstance(rtol, bool):
        raise ValueError("rtol must be finite and positive")
    relative_tolerance = DEFAULT_FIT_V1_RTOL if rtol is None else float(rtol)
    if not np.isfinite(relative_tolerance) or relative_tolerance <= 0.0:
        raise ValueError("rtol must be finite and positive")
    matched = reference.target_restriction is not None or reference.block_merge is not None
    groups = reference.block_labels
    sizes = reference.block_target_counts
    fewer = matched or int(sizes.sum()) < reference.n_variants      # target SNPs left out, or without variation
    if fewer:
        # Blocks keep their places with the target SNPs they keep; a block
        # without any leaves the jackknife (summit.core.jackknife).
        live = (sizes > 0) & (np.sum(reference.block_annotation_mass, axis=1) > 0.0)
        note_emptied_blocks([label for label, alive in zip(groups, live) if not alive])
        groups = tuple(label for label, alive in zip(groups, live) if alive)
        sizes = sizes[live]
    if len(groups) < 2:
        raise ValueError("every-block jackknife requires at least two blocks")
    counts = reference.group_variant_counts
    if not fewer:
        if np.any(counts <= 0):
            raise ValueError("every-block jackknife requires nonempty blocks")
        # Blocks of unequal size, such as equal blocks within each chromosome, take the size-weighted
        # delete-one formula that restricted fits use; balanced blocks keep equal weights.
        sizes = np.asarray(counts, dtype=np.int64) if int(np.max(counts) - np.min(counts)) > 1 else None
    assembled = assemble_generalized_gxe_normal_equation_batch_v1(
        reference,
        trait,
        trait_selector=trait_index,
        deleted_block_sets=((), *((group,) for group in groups)),
        study_rows=study_rows,
        same_person_transport=same_person_transport,
        different_person_transport=different_person_transport,
        deletion_normalization=normalization,
    )
    equations = assembled[0]
    solve = solve_context_normal_equations(
        equations, rtol=relative_tolerance, require_full_rank=True
    )
    c = len(reference.component_index)
    h = len(trait.residual_names)
    raw = np.asarray(solve.coefficients, dtype=np.float64)
    loo = np.empty((len(groups), c + h), dtype=np.float64)
    for index, (group, deleted) in enumerate(
        zip(groups, assembled[1:], strict=True)
    ):
        try:
            deleted_solve = solve_context_normal_equations(
                deleted, rtol=relative_tolerance, require_full_rank=True
            )
        except ContextRankError as exc:
            raise ContextJackknifeError(group, exc) from exc
        loo[index] = deleted_solve.coefficients
    if sizes is None:
        centered = loo - np.mean(loo, axis=0, keepdims=True)
        covariance = (len(groups) - 1.0) / len(groups) * (centered.T @ centered)
        effective_blocks = float(len(groups))
    else:
        weighted = _size_weighted_delete_one(raw, loo, sizes)
        covariance = weighted.covariance
        effective_blocks = float(weighted.n_eff)
    covariance = 0.5 * (covariance + covariance.T)
    covariance_scale = max(
        float(np.max(np.abs(covariance), initial=0.0)), 1.0
    )
    eigenvalues = np.linalg.eigvalsh(covariance)
    if eigenvalues[0] < -1.0e-10 * covariance_scale:
        raise RuntimeError("raw jackknife covariance is materially indefinite")
    diagonal = np.diag(covariance)
    if np.min(diagonal) < -1.0e-10 * covariance_scale:
        raise RuntimeError("raw jackknife covariance has negative variance")
    jackknife_standard_errors = np.sqrt(np.maximum(diagonal, 0.0))
    added = np.zeros_like(covariance)
    crossblock_diagnostics = None
    if requested_standard_errors == "jackknife":
        crossblock_status = "not_requested"
    elif trait.context_second_moments is None or trait.context_fourth_moments is None:
        crossblock_status = _crossblock.warn_unavailable("missing_study_context_moments")
    else:
        inputs = _crossblock.CrossBlockSignalInputs(
            block_traces=_crossblock.block_traces_from_ld_scalars(
                reference.ld_scalars, reference.annotation_masses, trait.n_samples,
                source_masses=(None if reference.target_restriction is None
                               else reference.source_masses)),
            study_n=trait.n_samples,
            study_second_moments=trait.context_second_moments,
            study_fourth_moments=trait.context_fourth_moments + (
                0.0 if trait.related is None else trait.related.fourth_moments),
        )
        added, crossblock_diagnostics = _crossblock.crossblock_signal_covariance(
            equations.matrix, raw, reference.component_index, inputs)
        crossblock_status = "applied"
    person = np.zeros_like(covariance)
    person_diagnostics = None
    if requested_person_level == "off":
        person_status = "not_requested"
    elif trait.person_level is None:
        if requested_person_level == "on":
            raise ValueError(
                "person_level='on' needs a trait summary with person-level aggregates; "
                "form them in the trait pass (run_trait_batch with person_level=True)")
        person_status = "not_available"
    else:
        s_ff, y_fc, w_fh = trait.person_level.trait(trait_index)
        person, person_diagnostics = _person_level.covariance(
            equations.matrix, raw, trait.residual_rank, c, s_ff, y_fc, w_fh,
            symmetric=not equations.target_source)
        person_status = "applied"
    if person_status == "not_available":
        warnings.warn(
            "Person-level term not applied (the trait summary has no person-level "
            "aggregates); " + _person_level.NOTE + ". Rerun the trait pass with "
            "person_level=True for them.",
            _person_level.PersonLevelUnavailableWarning, stacklevel=2)
    normalization_covariance = np.zeros_like(covariance)
    normalization_diagnostics: dict[str, Any] | None = None
    normalization_checks: dict[str, Any] = {}
    if requested_normalization == "off":
        normalization_status = "not_requested"
    else:
        reason = _normalization_unavailable_reason(reference, trait)
        if reason is None:
            with warnings.catch_warnings():
                # The assembly above already warned about the transport.
                warnings.simplefilter("ignore")
                terms = resolve_generalized_gxe_different_person_v1(
                    reference, trait, different_person_transport=different_person_transport,
                    deletion_normalization=normalization, study_rows=study_rows)
            try:
                inputs, normalization_checks = _normalization_inputs(reference, trait, terms)
                normalization_covariance, normalization_diagnostics = _normalization.covariance(
                    equations.matrix, raw, trait.residual_rank, reference.component_index, inputs)
            except ValueError as exc:
                reason = str(exc)
        if reason is None:
            normalization_status = "applied"
        elif requested_normalization == "on":
            raise ValueError(f"normalization_term='on' cannot be formed: {reason}")
        else:
            normalization_status = "not_available"
            warnings.warn(f"Normalization term not applied ({reason}); " + _normalization.NOTE,
                          _normalization.NormalizationTermUnavailableWarning, stacklevel=2)

    blank_rows = np.zeros(len(raw), dtype=bool)
    if person_status != "applied":
        # Without the person-level term the N×E SEs miss their same-person variance, so they stay blank.
        blank_rows[c + np.flatnonzero(~_person_level.constant_residual_columns(
            trait.residual_traces, trait.residual_gram, trait.residual_rank))] = True

    def _standard_errors(*parts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """SEs from the sum of the covariance parts, and the rows whose variance is negative beyond rounding (blank
        SEs, never zero)."""
        variance = np.sum([np.diag(part) for part in parts], axis=0)
        size = np.sum([np.abs(np.diag(part)) for part in parts], axis=0)
        negative = variance < -1.0e-12 * size
        values = np.sqrt(np.maximum(variance, 0.0))
        values[negative | blank_rows] = np.nan
        return values, negative & ~blank_rows

    standard_errors, negative = _standard_errors(covariance, added, person, normalization_covariance)
    probe = np.zeros_like(covariance)
    probe_noise: dict[str, Any] | None = None
    probe_standard_errors = None
    if reference.probe_directed_numerator is not None:
        with warnings.catch_warnings():
            # The assembly above already warned about these choices.
            warnings.simplefilter("ignore")
            study_same_person, _ = resolve_generalized_gxe_study_same_person_v1(
                reference,
                trait,
                study_rows=study_rows,
                same_person_transport=same_person_transport,
            )
            terms = resolve_generalized_gxe_different_person_v1(
                reference,
                trait,
                different_person_transport=different_person_transport,
                deletion_normalization=normalization,
                study_rows=study_rows,
            )
        pair_labels = [
            (entry.q, entry.r)
            for entry in reference.component_index.pair_index.entries
        ]
        probe_noise, probe_covariance_matrix = probe_noise_diagnostic(
            probe_directed_numerator=reference.probe_directed_numerator,
            directed_numerator=reference.directed_numerator,
            normal_matrix=equations.matrix,
            coefficients=raw,
            residual_rank=reference.residual_rank,
            annotation_masses=reference.annotation_masses,
            pair_count=len(pair_labels),
            pair_labels=pair_labels,
            same_person=reference.same_person,
            reference_n=reference.n_samples,
            study_n=trait.n_samples,
            study_same_person=study_same_person,
            exposure_difference=terms.exposure_difference,
            different_person_terms=terms,
            transferred_genetic_gram=equations.transferred_genetic_gram,
            jackknife_standard_errors=jackknife_standard_errors,
            standard_errors=standard_errors,
            note_share=PROBE_NOISE_NOTE_SHARE,
            return_covariance=True,
            included=requested_probe != "off",
            source_masses=(
                None if reference.target_restriction is None else reference.source_masses
            ),
            source_directed_numerator=reference.source_directed_numerator,
        )
        probe_standard_errors = np.asarray(
            probe_noise["probe_standard_errors"], dtype=np.float64
        )
        if probe_noise["note"] is not None:
            warnings.warn(probe_noise["note"], ProbeNoiseWarning, stacklevel=2)
        if requested_probe == "off":
            probe_status = "not_requested"
        else:
            # The SEs include the probe variance; the shares above are of the variance without it.
            probe = probe_covariance_matrix
            probe_status = "applied"
        probe_noise["added_to_standard_errors"] = probe_status == "applied"
    else:
        if requested_probe == "on":
            raise ValueError(
                "probe_covariance='on' needs a reference with per-probe-column numerators; build "
                "it with them (the default for the symmetric layout)")
        probe_status = "not_requested" if requested_probe == "off" else "not_available"
        probe_noise = {
            "schema": "summit.generalized_gxe.probe_noise.v1",
            "available": False,
            "reason": "reference has no per-probe-column numerators",
            "note": None,
        }
    total_covariance = covariance + added + person + probe + normalization_covariance
    if probe_status == "applied":
        standard_errors, negative = _standard_errors(covariance, added, person, probe, normalization_covariance)
    same_person_variances = (
        None if person_diagnostics is None else person_diagnostics.pop("same_person_variances", None))
    coefficient_names = (*reference.component_index.names, *trait.residual_names)
    if normalization_status == "applied":
        normalization_diagnostics.update(normalization_checks)
        floored_names: list[str] = []
        if same_person_variances is not None:
            # Each estimate is the sum of the pairs-of-people statistic (jackknife and between-block
            # variance) and the weighted squared phenotypes (same-person and two-person variance); the
            # probe variance is independent of both and stays outside the bound.
            probe_variance = np.diag(probe)
            unfloored = np.diag(total_covariance) - probe_variance
            floored, below = _normalization.floor(
                unfloored, np.diag(covariance + added),
                np.asarray(same_person_variances) + normalization_diagnostics["two_person_diagonal"])
            # The floor caps how far the normalization term lowers each variance; its increments join that term,
            # so the covariance (and a model made from the fit) gives these SEs.
            increment = np.diag(np.where(below, floored - unfloored, 0.0))
            normalization_covariance = normalization_covariance + increment
            total_covariance = total_covariance + increment
            standard_errors, negative = _standard_errors(covariance, added, person, probe, normalization_covariance)
            floored_names = [coefficient_names[index] for index in np.flatnonzero(below)]
        # The floor gives the smallest variance consistent with the two parts, so these SEs are optimistic.
        normalization_diagnostics["floored_variances"] = len(floored_names)
        normalization_diagnostics["floored_coefficients"] = floored_names
        _normalization_accuracy(normalization_diagnostics, standard_errors, coefficient_names)
    negative_names = [coefficient_names[index] for index in np.flatnonzero(negative)]
    if negative_names:
        warnings.warn(
            f"The variance of {', '.join(negative_names)} is negative (the added terms outweigh the jackknife "
            "variance), so the standard error is left blank"
            + ("; the person-level aggregates of the trait pass would bound it."
               if person_status != "applied" and normalization_status == "applied" else "."),
            _normalization.NormalizationTermAccuracyWarning if normalization_status == "applied"
            else RuntimeWarning, stacklevel=2)
    degrees_of_freedom = _normalization.degrees_of_freedom(
        np.diag(covariance), np.square(standard_errors), effective_blocks)
    if normalization_status == "applied":
        normalization_diagnostics["negative_variances"] = len(negative_names)
        normalization_diagnostics["negative_coefficients"] = negative_names
    if person_status == "applied":
        # Variances still negative after the floor (rare when the normalization term applies).
        person_diagnostics["negative_variances"] = len(negative_names)
    projection_guard = None
    if person_status == "applied" and getattr(trait, "residual_gram_same_person", None) is not None:
        projection_guard, message = _normalization.projection_guard(
            _normalization.projection_shares(trait.residual_gram, trait.residual_gram_same_person),
            trait.residual_names)
        if message is not None:
            warnings.warn(message, _normalization.ProjectionLeverageWarning, stacklevel=2)
    uncertainty = _crossblock.uncertainty_record(
        requested_standard_errors, crossblock_status, crossblock_diagnostics)
    uncertainty["person_level"] = _person_level.record(
        requested_person_level, person_status, person_diagnostics)
    if person_status == "applied":
        uncertainty["covariance"] += " + raw_person_level_covariance"
    uncertainty["probe"] = {
        "requested": requested_probe, "status": probe_status,
        "method": PROBE_COVARIANCE_METHOD if probe_status == "applied" else None,
        "probe_count": (None if reference.probe_directed_numerator is None
                        else int(np.shape(reference.probe_directed_numerator)[0])),
    }
    if probe_status == "not_available":
        uncertainty["probe"]["note"] = PROBE_COVARIANCE_UNAVAILABLE_NOTE
    if probe_status == "applied":
        uncertainty["covariance"] += " + raw_probe_covariance"
    uncertainty["normalization"] = _normalization.record(
        requested_normalization, normalization_status, normalization_diagnostics)
    # The share of the N×E variances that the covariate projection makes between different people
    # (summit.context.normalization_term); None without N×E standard errors or with an older trait summary.
    uncertainty["projection_guard"] = projection_guard
    if normalization_status == "applied":
        uncertainty["covariance"] += " + raw_normalization_covariance"
    uncertainty["degrees_of_freedom"] = {
        "method": _normalization.DEGREES_OF_FREEDOM_METHOD,
        "blocks": len(groups),
        "effective_blocks": effective_blocks,
    }
    uncertainty["added_terms"] = [name for name, applied in (
        ("crossblock", crossblock_status == "applied"), ("person_level", person_status == "applied"),
        ("probe", probe_status == "applied"), ("normalization", normalization_status == "applied")) if applied]
    manifest = {
        "kind": GENERALIZED_GXE_VARIANT_FIT_KIND,
        "schema_version": 1,
        "scientific_contract": GENERALIZED_GXE_VARIANT_SCIENTIFIC_CONTRACT,
        "source_reference_kind": GENERALIZED_GXE_VARIANT_REFERENCE_KIND,
        "selected_trait_id": trait_id,
        "selected_trait_index": trait_index,
        "jackknife_method": GENERALIZED_GXE_VARIANT_JACKKNIFE_METHOD,
        # Equal weights for balanced blocks; otherwise block sizes (kept target SNPs, or all SNPs of unequal blocks).
        "jackknife_weighting": "equal_weight_delete_one_v1" if sizes is None else "size_weighted_delete_one_v1",
        "same_person_jackknife": "reuse_full_same_person_v1",
        "same_person_transport": equations.same_person_transport,
        "different_person_transport": equations.different_person_transport,
        "different_person_jackknife": {
            "target_source": "drop_deleted_block_ld_scalars_target_by_source_v3",
            "full_source": "drop_deleted_block_ld_scalars_retained_target_full_source_v2",
            "retained": "drop_deleted_block_ld_scalars_retained_masses_v1",
        }[normalization],
        "deleted_gram_normalization": DELETED_GRAM_NORMALIZATION_LABELS[normalization],
        "uncertainty": uncertainty,
        "summary_only_fit": True,
        "per_variant_panel_accessed": False,
        **({"target_matching": _target_matching_record(reference, groups, sizes)} if matched else {}),
        "compatibility": dict(compatibility),
        "reference_build": reference.reference_build,
        **({} if trait.related is None else {"relatives": {
            **trait.related.record(), "moments": [float(value) for value in trait.related.rhs[:, trait_index]]}}),
        "probe_noise": probe_noise,
        "solve": {
            "policy": ("raw_rank_checked_target_source_v1" if equations.target_source
                       else "raw_rank_checked_symmetric_v1"),
            "require_full_rank": True,
            "rtol": relative_tolerance,
            "rank": solve.rank,
            "condition_number": solve.condition_number,
            "relative_residual": solve.relative_residual,
            "ridge": False,
            "pseudoinverse": False,
            "coefficient_clipping": False,
            "psd_replacement": False,
        },
    }
    return GeneralizedGxEVariantFitResultV1(
        manifest=manifest,
        component_index=reference.component_index,
        selected_trait_id=trait_id,
        selected_trait_index=trait_index,
        normal_matrix=equations.matrix,
        normal_rhs=equations.rhs,
        traces=equations.traces,
        annotation_masses=equations.annotation_masses,
        reference_genetic_gram=equations.reference_genetic_gram,
        transferred_genetic_gram=equations.transferred_genetic_gram,
        raw_coefficients=raw,
        raw_genetic_coefficients=raw[:c],
        raw_residual_coefficients=raw[c:],
        raw_omegas=coefficients_to_omegas(raw[:c], reference.component_index),
        raw_loo_coefficients=loo,
        raw_jackknife_covariance=covariance,
        raw_standard_errors=standard_errors,
        raw_solve_residual=solve.solve_residual,
        raw_solve_eigenvalues=(
            np.linalg.eigvalsh(0.5 * (equations.matrix + equations.matrix.T))
            if equations.target_source else solve.diagnostics.eigenvalues),
        raw_solve_singular_values=solve.diagnostics.singular_values,
        raw_solve_retained_directions=solve.retained_directions,
        raw_solve_null_space=solve.diagnostics.null_space,
        raw_crossblock_covariance=added,
        raw_covariance=total_covariance,
        raw_jackknife_standard_errors=jackknife_standard_errors,
        raw_person_level_covariance=person,
        raw_probe_standard_errors=probe_standard_errors,
        raw_probe_covariance=probe,
        raw_normalization_covariance=normalization_covariance,
        raw_degrees_of_freedom=degrees_of_freedom,
    )


def _normalization_unavailable_reason(
    reference: GeneralizedGxEVariantReferenceArtifactV1, trait: GeneralizedGxETraitSummary
) -> str | None:
    if getattr(reference, "third_moment_cubic", None) is None:
        return ("the reference has no third moments: it was built without them (third_moments=True "
                "of run_reference stores them) or composed from several references")
    if reference.manifest.get("relatives") is not None or trait.related is not None:
        return "its moments of three people are those of unrelated people"
    return None


def _normalization_inputs(
    reference: GeneralizedGxEVariantReferenceArtifactV1,
    trait: GeneralizedGxETraitSummary,
    terms: DifferentPersonTerms,
) -> tuple[_normalization.NormalizationInputs, dict[str, Any]]:
    """The reference's LD constants (distinct pairs from its LD scalars, distinct triples from its third
    moments, both over every source SNP) and the study's context moments; and the checks of those constants
    (the probe noise of lam3 and, for a fit on some target SNPs, how the kept SNPs' LD compares with all SNPs')."""
    masses = reference.source_masses
    names = tuple(reference.component_index.annotation_names)
    moments = three_person_moments(reference)
    diagonal = moments.relative_standard_error[np.arange(len(names)), np.arange(len(names)), np.arange(len(names))]
    checks: dict[str, Any] = {
        "third_moment_probes": moments.probes,
        "third_moment_relative_standard_errors": {name: float(value) for name, value in zip(names, diagonal)},
        "kept_middle": moments.kept_middle,
    }
    if reference.target_restriction is not None:
        scalars = reference.transport_source_ld_scalars(terms)
        full = scalars / np.outer(masses, masses)
        kept_masses = reference.annotation_masses
        with np.errstate(divide="ignore", invalid="ignore"):
            kept = np.sum(reference.transport_ld_scalars(terms), axis=0) / np.outer(kept_masses, masses)
            ratio = kept / full
        # The entries that carry the LD: at least a tenth of the largest diagonal entry, kept mass present.
        dominant = (np.abs(full) >= 0.1 * np.max(np.abs(np.diag(full)))) & (kept_masses[:, None] > 0.0)
        deviation = np.where(dominant & np.isfinite(ratio), np.abs(ratio - 1.0), 0.0)
        a, b = np.unravel_index(int(np.argmax(deviation)), deviation.shape)
        checks["kept_ld_ratio"] = {
            "largest_deviation": float(deviation[a, b]),
            "entry": [names[a], names[b]],
            "ratio": float(ratio[a, b]) if dominant[a, b] else 1.0,
        }
    else:
        scalars = np.sum(reference.transport_ld_scalars(terms), axis=0)
    inputs = _normalization.NormalizationInputs(
        ell=scalars / np.outer(masses, masses),
        lam3=moments.value,
        residual_traces=trait.residual_traces,
        pairs=_normalization.residual_pairs(trait.residual_names, reference.manifest["axes"]["basis"]["names"]),
        fourth_moments=trait.context_fourth_moments,
        lam3_replicates=moments.replicates,
    )
    return inputs, checks


def _normalization_accuracy(
    diagnostics: dict[str, Any], standard_errors: np.ndarray, coefficient_names: Sequence[str]
) -> None:
    """Record and warn about the accuracy of the applied normalization term: the change in each standard error
    from the probe noise of lam3 (its variance's probe SE over twice the variance), and the kept SNPs' LD."""
    spread = diagnostics.pop("variance_probe_standard_errors", None)
    if spread is not None:
        variance = np.square(standard_errors)
        with np.errstate(divide="ignore", invalid="ignore"):
            effect = np.where(variance > 0.0, spread / (2.0 * variance), np.nan)
        finite = np.isfinite(effect)
        largest = float(np.max(effect[finite])) if finite.any() else 0.0
        where = coefficient_names[int(np.nanargmax(np.where(finite, effect, -np.inf)))] if finite.any() else None
        diagnostics["third_moment_standard_error_effect"] = {"largest": largest, "coefficient": where}
        if largest > _normalization.THIRD_MOMENT_EFFECT_LIMIT:
            warnings.warn(
                f"The probe noise of the reference's three-person LD moments moves the standard error of {where} "
                f"by about {largest:.1%} (jackknife over probes, conservative); a reference built with more probes "
                "reduces it.", _normalization.NormalizationTermAccuracyWarning, stacklevel=3)
    kept = diagnostics.get("kept_ld_ratio")
    if kept is not None and kept["largest_deviation"] > _normalization.KEPT_LD_LIMIT:
        warnings.warn(
            f"The kept target SNPs differ in LD from all SNPs (LD per unit weight of {kept['entry'][0]} x "
            f"{kept['entry'][1]} at {kept['ratio']:.2f} of all SNPs'), so the three-person moments of the kept "
            "SNPs, apportioned by annotation weight within each chromosome, can be off by about three times as "
            "much; the normalization term carries that error.",
            _normalization.NormalizationTermAccuracyWarning, stacklevel=3)
