"""Per-variant sufficient statistics for generalized GxE inference.

This module expresses the study-side computation in terms of ordinary linear
cross-products.  The dense implementation is a correctness oracle and a
specification for efficient PLINK2 ``--variant-score`` or native streaming
backends; it does not materialize an N-by-N projector.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import tempfile
from typing import Sequence

import numpy as np

from summit.context.oracle import (
    context_fourth_moments,
    context_second_moments,
    validate_context_fourth_moments,
    validate_context_second_moments,
)
from summit.context import person_level as _person_level
from summit.context.masses import annotation_masses, group_annotation_masses
from summit.context.person_level import PersonLevelMoments
from summit.context.related import RelatedMoments
from summit.context.spec import (
    ContextComponentIndex,
    ContextPairIndex,
    PROJECTION_ARRAY_NAMES,
    ContextProjectionMoments,
    array_sha256,
    context_projection_moments,
)
from summit.context.trait_v1 import ContextualTraitMomentsV1


def _finite_matrix(name: str, value: object) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite matrix")
    return result


def _readonly(value: object, *, dtype: np.dtype | type = np.float64) -> np.ndarray:
    result = np.array(value, dtype=dtype, order="C", copy=True)
    result.setflags(write=False)
    return result


def _fourth_moments(value: object, pair_count: int) -> np.ndarray:
    """Validate an optional P x P study context fourth-moment matrix."""
    return validate_context_fourth_moments(value, pair_count)


def _person_level_weights(value: object, variant_count: int) -> np.ndarray:
    """Annotation weights (M x K) of the person-level term: those of the fit."""
    weights = _finite_matrix("person_level_annotations", value)
    if (
        weights.shape[0] != variant_count
        or weights.shape[1] < 1
        or np.any(weights < 0.0)
        or np.any(np.sum(weights, axis=0) <= 0.0)
    ):
        raise ValueError(
            "person_level_annotations must be non-negative M by K weights with positive masses"
        )
    return np.ascontiguousarray(weights)


def _check_same_person_gram(owner: object, residual_count: int) -> None:
    """Validate and freeze ``owner.residual_gram_same_person`` (H x H or None)."""
    value = getattr(owner, "residual_gram_same_person")
    if value is None:
        return
    array = _readonly(value)
    if array.shape != (residual_count, residual_count) or not np.all(np.isfinite(array)):
        raise ValueError("residual_gram_same_person must be a finite H by H matrix")
    object.__setattr__(owner, "residual_gram_same_person", array)


def _check_projection(value: object, num_basis: int) -> None:
    if value is None:
        return
    if not isinstance(value, ContextProjectionMoments):
        raise TypeError("context_projection must be ContextProjectionMoments")
    if value.second.shape != (num_basis, num_basis):
        raise ValueError("projection moments do not match the context basis")


def _check_related(value: object, pair_count: int, residual: int, traits: int) -> None:
    if value is None:
        return
    if not isinstance(value, RelatedMoments):
        raise TypeError("related must be RelatedMoments")
    if value.genetic != pair_count or value.rhs.shape != (pair_count + residual, traits):
        raise ValueError("the related people's moments do not match the context pairs, residual functions and traits")


@dataclass(frozen=True)
class GeneralizedGxEPerVariantTraitStatistics:
    """Per-SNP score, information, and heteroskedastic information rows."""

    scores: np.ndarray
    information: np.ndarray
    residual_information: np.ndarray
    normalized_phenotypes: np.ndarray | None
    residual_rhs: np.ndarray
    residual_traces: np.ndarray
    residual_gram: np.ndarray
    residual_rank: int
    # Study context fourth moments G_S over the study's own people (P x P);
    # None for statistics computed before they were recorded.
    context_fourth_moments: np.ndarray | None = None
    # Study context second moments M_S (Q x Q) over the same people.
    context_second_moments: np.ndarray | None = None
    # Person-level aggregates of the N×E standard errors (summit.context.person_level)
    # for the annotation weights whose SHA-256 is person_level_annotations; None when
    # the pass did not form them.
    person_level: PersonLevelMoments | None = None
    person_level_annotations: str | None = None
    # The study's covariate-projection moments, for the projection-corrected
    # transport; None for statistics computed before they were recorded.
    context_projection: ContextProjectionMoments | None = None
    # The same-person part sum_i d_h(i) d_h'(i) (1 - H_i)^2 of residual_gram
    # (H x H, H_i the covariate leverage); residual_gram minus it is the part
    # that the covariate projection makes between different people. None for
    # statistics computed before 20 December 2026.
    residual_gram_same_person: np.ndarray | None = None
    # The part of the listed pairs of related people in the moments, for the
    # summary; the rows include these pairs. None without pairs.
    related: RelatedMoments | None = None

    def __post_init__(self) -> None:
        if (self.person_level is None) != (self.person_level_annotations is None):
            raise ValueError("person-level moments need the digest of their annotations")
        _check_projection(self.context_projection, self.scores.shape[1])
        _check_related(self.related, self.information.shape[1], self.residual_information.shape[2], self.scores.shape[2])
        _check_same_person_gram(self, self.residual_information.shape[2])
        if self.person_level is not None and (
            not isinstance(self.person_level, PersonLevelMoments)
            or self.person_level.n_traits != self.scores.shape[2]
            or self.person_level.n_functions != self.residual_information.shape[2] + 1
        ):
            raise ValueError("person-level moments do not match the trait and residual axes")
        for name in (
            "scores",
            "information",
            "residual_information",
            "residual_rhs",
            "residual_traces",
            "residual_gram",
        ):
            object.__setattr__(self, name, _readonly(getattr(self, name)))
        if self.normalized_phenotypes is not None:
            object.__setattr__(
                self,
                "normalized_phenotypes",
                _readonly(self.normalized_phenotypes),
            )
        if self.scores.ndim != 3:
            raise ValueError("scores must have shape M by Q by L")
        m, q, _ = self.scores.shape
        p = q * (q + 1) // 2
        if self.context_fourth_moments is not None:
            object.__setattr__(
                self,
                "context_fourth_moments",
                _fourth_moments(self.context_fourth_moments, p),
            )
        if self.context_second_moments is not None:
            object.__setattr__(
                self,
                "context_second_moments",
                validate_context_second_moments(self.context_second_moments, q),
            )
        if self.information.shape != (m, p):
            raise ValueError("information must have shape M by Q(Q+1)/2")
        if self.residual_information.ndim != 3 or (
            self.residual_information.shape[:2] != (m, p)
        ):
            raise ValueError(
                "residual_information must have shape M by Q(Q+1)/2 by H"
            )
        h = self.residual_information.shape[2]
        n = None
        if self.normalized_phenotypes is not None:
            n = self.normalized_phenotypes.shape[0]
            if self.normalized_phenotypes.shape[1] != self.scores.shape[2]:
                raise ValueError(
                    "normalized phenotype and score trait axes differ"
                )
        if self.residual_rhs.shape != (h, self.scores.shape[2]):
            raise ValueError("residual_rhs has the wrong shape")
        if self.residual_traces.shape != (h,) or self.residual_gram.shape != (h, h):
            raise ValueError("residual trace/Gram arrays have the wrong shape")
        if (
            isinstance(self.residual_rank, bool)
            or not isinstance(self.residual_rank, int)
            or self.residual_rank < 1
            or (n is not None and self.residual_rank > n)
        ):
            raise ValueError("residual_rank is invalid")
        for name in (
            "scores",
            "information",
            "residual_information",
            "residual_rhs",
            "residual_traces",
            "residual_gram",
        ):
            if not np.all(np.isfinite(getattr(self, name))):
                raise ValueError(f"{name} contains nonfinite values")
        if (
            self.normalized_phenotypes is not None
            and not np.all(np.isfinite(self.normalized_phenotypes))
        ):
            raise ValueError("normalized_phenotypes contains nonfinite values")

    @property
    def n_variants(self) -> int:
        return self.scores.shape[0]

    @property
    def n_basis(self) -> int:
        return self.scores.shape[1]

    @property
    def n_traits(self) -> int:
        return self.scores.shape[2]

    @property
    def n_residual(self) -> int:
        return self.residual_information.shape[2]


@dataclass(frozen=True)
class GeneralizedGxETraitSummary:
    """Compact full/block study moments with directly checked numeric axes."""

    n_samples: int
    n_variants: int
    residual_rank: int
    component_index: ContextComponentIndex
    group_ids: tuple[str, ...]
    trait_ids: tuple[str, ...]
    residual_names: tuple[str, ...]
    genetic_rhs: np.ndarray
    genetic_traces: np.ndarray
    genetic_residual: np.ndarray
    residual_rhs: np.ndarray
    residual_traces: np.ndarray
    residual_gram: np.ndarray
    group_rhs_unnormalized_num: np.ndarray
    group_trace_unnormalized_num: np.ndarray
    group_genetic_residual_num: np.ndarray
    annotation_masses: np.ndarray
    group_annotation_masses: np.ndarray
    group_variant_counts: np.ndarray
    per_variant: GeneralizedGxEPerVariantTraitStatistics | None = None
    # Study context fourth moments G_S (P x P) over the trait's own people.
    # They let a transported fit form its same-person term from aggregates;
    # None (older summaries) means they are not available.
    context_fourth_moments: np.ndarray | None = None
    # Study context second moments M_S (Q x Q), for the different-person
    # composition correction.  None (older summaries) means not available.
    context_second_moments: np.ndarray | None = None
    # Person-level aggregates of the N×E standard errors, one set per trait
    # (summit.context.person_level), and the SHA-256 of the annotation weights
    # they were formed with.  None means not formed.
    person_level: PersonLevelMoments | None = None
    person_level_annotations: str | None = None
    # The study's covariate-projection moments (summit.context.spec.
    # ContextProjectionMoments) for the projection-corrected transport; None
    # for summaries written before 20 December 2026.
    context_projection: ContextProjectionMoments | None = None
    # The same-person part of residual_gram, sum_i d_h(i) d_h'(i) (1 - H_i)^2
    # (H x H); None for summaries written before 20 December 2026.
    residual_gram_same_person: np.ndarray | None = None
    # The part of the listed pairs of related people in the moments
    # (summit.context.related). `moments_without` leaves it out; the sums above
    # include these pairs, and the person-level aggregates do not. None without
    # pairs.
    related: RelatedMoments | None = None

    def __post_init__(self) -> None:
        _check_projection(
            self.context_projection, self.component_index.pair_index.num_basis
        )
        _check_related(self.related, len(self.component_index.pair_index), len(self.residual_names), len(self.trait_ids))
        _check_same_person_gram(self, len(self.residual_names))
        object.__setattr__(self, "group_ids", tuple(self.group_ids))
        if (self.person_level is None) != (self.person_level_annotations is None):
            raise ValueError("person-level moments need the digest of their annotations")
        object.__setattr__(self, "trait_ids", tuple(self.trait_ids))
        object.__setattr__(self, "residual_names", tuple(self.residual_names))
        if not isinstance(self.component_index, ContextComponentIndex):
            raise TypeError("component_index must be a ContextComponentIndex")
        if len(set(self.group_ids)) != len(self.group_ids):
            raise ValueError("group IDs must be unique")
        if len(set(self.trait_ids)) != len(self.trait_ids):
            raise ValueError("trait IDs must be unique")
        if len(set(self.residual_names)) != len(self.residual_names):
            raise ValueError("residual names must be unique")
        if (
            isinstance(self.n_samples, bool)
            or not isinstance(self.n_samples, int)
            or self.n_samples < 2
            or isinstance(self.n_variants, bool)
            or not isinstance(self.n_variants, int)
            or self.n_variants < 1
            or isinstance(self.residual_rank, bool)
            or not isinstance(self.residual_rank, int)
            or self.residual_rank < 1
            or self.residual_rank > self.n_samples
        ):
            raise ValueError("trait summary dimensions are invalid")
        float_arrays = (
            "genetic_rhs",
            "genetic_traces",
            "genetic_residual",
            "residual_rhs",
            "residual_traces",
            "residual_gram",
            "group_rhs_unnormalized_num",
            "group_trace_unnormalized_num",
            "group_genetic_residual_num",
            "annotation_masses",
            "group_annotation_masses",
        )
        for name in float_arrays:
            object.__setattr__(self, name, _readonly(getattr(self, name)))
        object.__setattr__(
            self,
            "group_variant_counts",
            _readonly(self.group_variant_counts, dtype=np.int64),
        )
        c = len(self.component_index)
        k = len(self.component_index.annotation_names)
        j = len(self.group_ids)
        l = len(self.trait_ids)
        h = len(self.residual_names)
        expected = {
            "genetic_rhs": (c, l),
            "genetic_traces": (c,),
            "genetic_residual": (c, h),
            "residual_rhs": (h, l),
            "residual_traces": (h,),
            "residual_gram": (h, h),
            "group_rhs_unnormalized_num": (j, c, l),
            "group_trace_unnormalized_num": (j, c),
            "group_genetic_residual_num": (j, c, h),
            "annotation_masses": (k,),
            "group_annotation_masses": (j, k),
            "group_variant_counts": (j,),
        }
        for name, shape in expected.items():
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} has shape {getattr(self, name).shape}, expected {shape}")
        if any(not np.all(np.isfinite(getattr(self, name))) for name in float_arrays):
            raise ValueError("trait summary contains nonfinite values")
        if np.any(self.annotation_masses <= 0.0) or np.any(
            self.group_variant_counts <= 0
        ):
            raise ValueError("annotation masses and group counts must be positive")
        if int(np.sum(self.group_variant_counts)) != self.n_variants:
            raise ValueError("group counts do not reconstruct the variant count")
        if self.context_fourth_moments is not None:
            object.__setattr__(
                self,
                "context_fourth_moments",
                _fourth_moments(
                    self.context_fourth_moments, len(self.component_index.pair_index)
                ),
            )
        if self.context_second_moments is not None:
            object.__setattr__(
                self,
                "context_second_moments",
                validate_context_second_moments(
                    self.context_second_moments,
                    self.component_index.pair_index.num_basis,
                ),
            )
        if not np.allclose(
            np.sum(self.group_annotation_masses, axis=0),
            self.annotation_masses,
            rtol=1.0e-13,
            atol=1.0e-13,
        ):
            raise ValueError("group masses do not reconstruct annotation masses")
        if self.person_level is not None and (
            not isinstance(self.person_level, PersonLevelMoments)
            or self.person_level.n_traits != l
            or self.person_level.n_functions != h + 1
            or self.person_level.n_components != c
        ):
            raise ValueError("person-level moments do not match the trait summary axes")
        if self.per_variant is not None and (
            self.per_variant.n_variants != self.n_variants
            or self.per_variant.n_basis
            != self.component_index.pair_index.num_basis
            or self.per_variant.n_traits != l
            or self.per_variant.n_residual != h
            or self.per_variant.residual_rank != self.residual_rank
            or (
                self.per_variant.normalized_phenotypes is not None
                and self.per_variant.normalized_phenotypes.shape[0]
                != self.n_samples
            )
        ):
            raise ValueError("per-variant statistics disagree with compact axes")

    @property
    def n_traits(self) -> int:
        return len(self.trait_ids)

    def trait_index(self, selector: str | int) -> int:
        if isinstance(selector, bool):
            raise ValueError("trait selector must be a name or integer index")
        if isinstance(selector, int):
            if selector < 0 or selector >= self.n_traits:
                raise ValueError("trait index is out of range")
            return selector
        if isinstance(selector, str):
            try:
                return self.trait_ids.index(selector)
            except ValueError as exc:
                raise ValueError(f"unknown trait ID {selector!r}") from exc
        raise ValueError("trait selector must be a name or integer index")

    def moments_without(self, deleted: np.ndarray | None = None) -> ContextualTraitMomentsV1:
        """The moments of a fit, without the variants of the ``deleted`` groups (a mask) and without the listed pairs of
        related people."""
        masses, sums = self.annotation_masses, [self.genetic_rhs, self.genetic_traces, self.genetic_residual]
        if deleted is not None and np.any(deleted):
            masses = masses - np.sum(self.group_annotation_masses[deleted], axis=0, dtype=np.float64)
            if np.any(masses <= 0.0):
                raise ValueError("variant-block deletion empties an annotation")
            of = np.repeat(masses, len(self.component_index.pair_index))
            sums = [
                np.sum(groups[~deleted], axis=0, dtype=np.float64) / (of if groups.ndim == 2 else of[:, None])
                for groups in (self.group_rhs_unnormalized_num, self.group_trace_unnormalized_num,
                               self.group_genetic_residual_num)
            ]
        rhs, traces, cross = sums
        residual_rhs, residual_gram = self.residual_rhs, self.residual_gram
        if self.related is not None:
            own, gram, p = self.related.rhs, self.related.gram, self.related.genetic
            rhs = rhs - np.tile(own[:p], (len(masses), 1))
            cross = cross - np.tile(gram[:p, p:], (len(masses), 1))
            residual_rhs, residual_gram = residual_rhs - own[p:], residual_gram - gram[p:, p:]
        return ContextualTraitMomentsV1(
            annotation_masses=masses,
            genetic_rhs=rhs,
            genetic_traces=traces,
            genetic_residual=cross,
            residual_rhs=residual_rhs,
            residual_traces=self.residual_traces,
            residual_gram=residual_gram,
        )

    @property
    def full_moments(self) -> ContextualTraitMomentsV1:
        return self.moments_without()

    def verify(self) -> None:
        # Construction performs all direct structural and numerical checks.
        return None


def generalized_gxe_per_variant_trait_statistics(
    *,
    genotype: object,
    basis: object,
    fixed_basis: object,
    phenotypes: object,
    residual_basis: object,
    person_level_annotations: object | None = None,
) -> GeneralizedGxEPerVariantTraitStatistics:
    """Compute exact per-SNP statistics through low-rank cross-products.

    This is algebraically identical to explicitly constructing
    ``F_q = (I-UU.T) diag(phi_q) G``, but it never constructs the projector or
    a projected N-by-M feature panel.  With ``person_level_annotations`` (the
    M by K annotation weights of the fit) it also forms the person-level
    aggregates of the N×E standard errors (``summit.context.person_level``).
    """
    g = _finite_matrix("genotype", genotype)
    study = StudyDesign.of(basis, fixed_basis, phenotypes, residual_basis)
    phi, u, y, d = study.basis, study.fixed, study.phenotypes, study.residual
    n, m = g.shape
    if phi.shape[0] != n:
        raise ValueError("all inputs must use the same sample axis")
    q_count = phi.shape[1]
    pair_index = ContextPairIndex(q_count)
    packed_score_weights = (phi[:, :, None] * y[:, None, :]).reshape(
        n, q_count * y.shape[1]
    )
    scores = (g.T @ packed_score_weights).reshape(m, q_count, y.shape[1])
    person = digest = None
    if person_level_annotations is not None:
        weights = _person_level_weights(person_level_annotations, m)
        functions, eps, s_ff, w_fh = _person_level.diagonal_aggregates(y, d)
        weighted = np.stack([
            np.moveaxis(g.T @ (value[:, None, :] * phi[:, :, None]).reshape(n, -1), 0, -1).reshape(q_count, -1, m)
            for value in np.moveaxis(_person_level.weighted_phenotypes(y, functions, eps), 1, 0)
        ])
        products = _person_level.scored_products(
            np, np.moveaxis(scores, 0, -1).swapaxes(0, 1), weighted, weights, _pair_arrays(pair_index)[:2])
        person = _person_level.moments_of(s_ff, products, w_fh, annotation_masses(weights), _pair_arrays(pair_index)[2])
        digest = array_sha256(weights)

    fixed_cross = [g.T @ (phi[:, q, None] * u) for q in range(q_count)]
    squared = g * g
    information = np.empty((m, len(pair_index)), dtype=np.float64)
    residual_information = np.empty(
        (m, len(pair_index), d.shape[1]), dtype=np.float64
    )
    residual_fixed_cross = [
        [g.T @ ((d[:, h] * phi[:, q])[:, None] * u) for q in range(q_count)]
        for h in range(d.shape[1])
    ]

    for pair in pair_index.entries:
        q, r = pair.q, pair.r
        information[:, pair.index] = (
            squared.T @ (phi[:, q] * phi[:, r])
            - np.einsum("mp,mp->m", fixed_cross[q], fixed_cross[r])
        )
        for h in range(d.shape[1]):
            left = fixed_cross[q]
            right = fixed_cross[r]
            weighted_left = residual_fixed_cross[h][q]
            weighted_right = residual_fixed_cross[h][r]
            residual_information[:, pair.index, h] = (
                squared.T @ (d[:, h] * phi[:, q] * phi[:, r])
                - np.einsum("mp,mp->m", left, weighted_right)
                - np.einsum("mp,mp->m", weighted_left, right)
                + np.einsum(
                    "mp,pv,mv->m",
                    left,
                    study.compressed_residual[h],
                    right,
                    optimize=True,
                )
            )

    return GeneralizedGxEPerVariantTraitStatistics(
        scores=scores,
        information=information,
        residual_information=residual_information,
        person_level=person,
        person_level_annotations=digest,
        **study.moments(),
    )


@dataclass(frozen=True)
class StudyDesign:
    """The people of a study: contexts (n x Q), orthonormal fixed effects (n x R), residual functions (n x H), and
    phenotypes (n x T) with the fixed effects projected out and squared norm n - R."""

    basis: np.ndarray
    fixed: np.ndarray
    phenotypes: np.ndarray
    residual: np.ndarray
    compressed_residual: np.ndarray     # H x R x R, U'D_h U

    @classmethod
    def of(cls, basis: object, fixed_basis: object, phenotypes: object, residual_basis: object) -> "StudyDesign":
        phi = _finite_matrix("basis", basis)
        u = _finite_matrix("fixed_basis", fixed_basis)
        d = _finite_matrix("residual_basis", residual_basis)
        raw = np.asarray(phenotypes, dtype=np.float64)
        raw = _finite_matrix("phenotypes", raw[:, None] if raw.ndim == 1 else raw)
        n = phi.shape[0]
        if any(value.shape[0] != n for value in (u, raw, d)):
            raise ValueError("all inputs must use the same sample axis")
        if u.shape[1] >= n:
            raise ValueError("fixed-effect rank must be smaller than N")
        if np.max(np.abs(u.T @ u - np.eye(u.shape[1])), initial=0.0) > 1.0e-10:
            raise ValueError("fixed_basis columns must be orthonormal")
        y = raw - u @ (u.T @ raw)
        sums = np.sum(y * y, axis=0, dtype=np.float64)
        if np.any(sums <= np.finfo(np.float64).eps * n):
            raise ValueError("phenotype has zero residual variance")
        y *= np.sqrt((n - u.shape[1]) / sums)
        return cls(phi, u, y, d, np.stack([u.T @ (d[:, h, None] * u) for h in range(d.shape[1])]))

    def moments(self) -> dict[str, object]:
        """The part of the trait statistics that needs no genotypes, by field name."""
        d, compressed = self.residual, self.compressed_residual
        leverage = np.sum(self.fixed * self.fixed, axis=1)
        gram = (
            d.T @ d
            - 2.0 * d.T @ (d * leverage[:, None])
            + np.einsum("hpv,lvp->hl", compressed, compressed)
        )
        return {
            "normalized_phenotypes": self.phenotypes,
            "residual_rhs": d.T @ (self.phenotypes * self.phenotypes),
            "residual_traces": d.sum(axis=0) - np.trace(compressed, axis1=1, axis2=2),
            "residual_gram": 0.5 * (gram + gram.T),
            "residual_rank": int(d.shape[0] - self.fixed.shape[1]),
            "context_fourth_moments": context_fourth_moments(self.basis),
            "context_second_moments": context_second_moments(self.basis),
            "context_projection": context_projection_moments(self.basis, self.fixed),
            # Its same-person part: P_ii = 1 - H_i.
            "residual_gram_same_person": d.T @ (d * np.square(1.0 - leverage)[:, None]),
        }


_STUDY_FIELDS = (
    "normalized_phenotypes", "residual_rhs", "residual_traces", "residual_gram", "residual_rank",
    "context_fourth_moments", "context_second_moments", "context_projection", "residual_gram_same_person", "related",
)


def _pair_arrays(pairs: ContextPairIndex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """q, r and kernel factor of every context pair."""
    return tuple(np.array([getattr(pair, name) for pair in pairs.entries]) for name in ("q", "r", "kernel_factor"))


class GeneticSums:
    """The genetic moments of a study: sums over the variants of each group, weighted by annotation, of
    z_q z_r for every trait, I_qr, and I_qrh for every residual function. ``xp`` is NumPy or CuPy."""

    def __init__(self, xp: object, groups: int, annotations: int, pairs: ContextPairIndex, traits: int,
                 residual: int) -> None:
        self.xp, self.pairs = xp, pairs
        self.q, self.r = (xp.asarray(value) for value in _pair_arrays(pairs)[:2])
        self.parts = [xp.zeros((groups, width * len(pairs), annotations)) for width in (traits, 1, residual)]

    def add(self, scores: object, information: object, residual_information: object, weights: object,
            groups: np.ndarray) -> None:
        """Add variants (the last axis): scores T x Q, information pairs, residual_information H x pairs, weights
        variants x K, and the group of each variant, equal values together."""
        rows = [scores[:, self.q] * scores[:, self.r], information, residual_information]
        starts = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]])
        for part, row in zip(self.parts, rows):
            row = row.reshape(-1, row.shape[-1])
            for lo, hi in zip(starts, np.r_[starts[1:], groups.size]):
                part[int(groups[lo])] += row[:, lo:hi] @ weights[lo:hi]

    def arrays(self, to_host: object = np.asarray) -> list[np.ndarray]:
        """Right-hand sides (groups x components x T), traces (groups x components x 1) and residual cross-traces
        (groups x components x H); components are annotation-major, with the kernel factor."""
        factor = _pair_arrays(self.pairs)[2]
        out = []
        for part in self.parts:
            value = to_host(part)
            value = value.reshape(value.shape[0], -1, factor.size, value.shape[-1]) * factor[:, None]
            out.append(np.ascontiguousarray(value.transpose(0, 3, 2, 1).reshape(value.shape[0], -1, value.shape[1])))
        return out


@dataclass(frozen=True)
class TraitAxes:
    """The checked axes of a trait summary: annotation weights, jackknife groups, traits and residual functions."""

    weights: np.ndarray
    annotation_names: tuple[str, ...]
    groups: np.ndarray
    group_labels: tuple[str, ...]
    trait_ids: tuple[str, ...]
    residual_names: tuple[str, ...]

    @classmethod
    def of(cls, variants: int, traits: int, residual: int, *, annotations: object, annotation_names: Sequence[str],
           variant_group_ids: object, group_labels: Sequence[str], trait_ids: Sequence[str],
           residual_names: Sequence[str]) -> "TraitAxes":
        weights = np.ascontiguousarray(_finite_matrix("annotations", annotations))
        if weights.shape[0] != variants or np.any(weights < 0.0):
            raise ValueError("annotations have the wrong variant axis or negative weights")
        names = tuple(str(value) for value in annotation_names)
        if len(names) != weights.shape[1] or len(set(names)) != len(names):
            raise ValueError("annotation names must uniquely match annotation columns")
        groups = np.asarray(variant_group_ids)
        labels = tuple(str(value) for value in group_labels)
        if groups.shape != (variants,) or groups.dtype.kind not in "iu":
            raise ValueError("variant_group_ids must be an integer vector of length M")
        groups = groups.astype(np.int64, copy=False)
        if len(labels) < 1 or np.any(groups < 0) or np.any(groups >= len(labels)):
            raise ValueError("variant group IDs are outside group_labels")
        if np.any(np.bincount(groups, minlength=len(labels)) == 0):
            raise ValueError("variant group IDs must be contiguous and nonempty")
        trait_names = tuple(str(value) for value in trait_ids)
        residual_labels = tuple(str(value) for value in residual_names)
        if len(trait_names) != traits:
            raise ValueError("trait IDs do not match score columns")
        if len(residual_labels) != residual:
            raise ValueError("residual names do not match residual-information columns")
        return cls(weights, names, groups, labels, trait_names, residual_labels)

    def summary(self, study: dict[str, object], sums: GeneticSums, *, n_samples: int, to_host: object = np.asarray,
                per_variant: GeneralizedGxEPerVariantTraitStatistics | None,
                person: tuple[PersonLevelMoments | None, str | None]) -> GeneralizedGxETraitSummary:
        """The summary from the genotype-free moments (StudyDesign.moments) and the sums over variants."""
        rhs, traces, genetic_residual = sums.arrays(to_host)
        components = ContextComponentIndex(self.annotation_names, sums.pairs)
        masses = annotation_masses(self.weights)
        component_masses = np.repeat(masses, len(components.pair_index))[:, None]
        return GeneralizedGxETraitSummary(
            n_samples=int(n_samples),
            n_variants=self.weights.shape[0],
            component_index=components,
            group_ids=self.group_labels,
            trait_ids=self.trait_ids,
            residual_names=self.residual_names,
            genetic_rhs=np.sum(rhs, axis=0) / component_masses,
            genetic_traces=(np.sum(traces, axis=0) / component_masses)[:, 0],
            genetic_residual=np.sum(genetic_residual, axis=0) / component_masses,
            group_rhs_unnormalized_num=rhs,
            group_trace_unnormalized_num=traces[:, :, 0],
            group_genetic_residual_num=genetic_residual,
            annotation_masses=masses,
            group_annotation_masses=group_annotation_masses(self.weights, self.groups, len(self.group_labels)),
            group_variant_counts=np.bincount(self.groups, minlength=len(self.group_labels)),
            per_variant=per_variant,
            person_level=person[0],
            person_level_annotations=person[1],
            **{name: value for name, value in study.items() if name != "normalized_phenotypes"},
        )


def aggregate_generalized_gxe_trait_statistics(
    statistics: GeneralizedGxEPerVariantTraitStatistics,
    *,
    annotations: object,
    annotation_names: Sequence[str],
    variant_group_ids: object,
    group_labels: Sequence[str],
    trait_ids: Sequence[str],
    residual_names: Sequence[str],
    n_samples: int,
    retain_per_variant: bool = True,
    context_fourth_moments: object | None = None,
    context_second_moments: object | None = None,
    context_projection: ContextProjectionMoments | None = None,
) -> GeneralizedGxETraitSummary:
    """Reduce per-SNP rows to full and block numerators in one linear pass.

    The study context and projection moments are taken from ``statistics``
    unless ``context_fourth_moments``, ``context_second_moments`` or
    ``context_projection`` supply them.
    """
    if not isinstance(statistics, GeneralizedGxEPerVariantTraitStatistics):
        raise TypeError("statistics must be generalized per-variant statistics")
    axes = TraitAxes.of(
        statistics.n_variants, statistics.n_traits, statistics.n_residual, annotations=annotations,
        annotation_names=annotation_names, variant_group_ids=variant_group_ids, group_labels=group_labels,
        trait_ids=trait_ids, residual_names=residual_names)
    sums = GeneticSums(np, len(axes.group_labels), axes.weights.shape[1], ContextPairIndex(statistics.n_basis),
                       statistics.n_traits, statistics.n_residual)
    for start in range(0, statistics.n_variants, 8192):
        part = slice(start, min(start + 8192, statistics.n_variants))
        order = start + np.argsort(axes.groups[part], kind="stable")
        sums.add(np.transpose(statistics.scores[order], (2, 1, 0)), statistics.information[order].T,
                 np.transpose(statistics.residual_information[order], (2, 1, 0)), axes.weights[order], axes.groups[order])
    study = {name: getattr(statistics, name) for name in _STUDY_FIELDS}
    for name, value in (("context_fourth_moments", context_fourth_moments),
                        ("context_second_moments", context_second_moments), ("context_projection", context_projection)):
        study[name] = study[name] if value is None else value
    # The person-level aggregates hold for the annotation weights of the pass
    # that formed them; another panel drops them (its fits leave N×E SEs out).
    person = None, None
    if (
        statistics.person_level is not None
        and statistics.person_level_annotations == array_sha256(axes.weights)
    ):
        person = statistics.person_level, statistics.person_level_annotations
    return axes.summary(study, sums, n_samples=n_samples,
                        per_variant=statistics if retain_per_variant else None, person=person)


def reaggregate_generalized_gxe_trait_summary(
    summary: GeneralizedGxETraitSummary,
    *,
    annotations: object,
    annotation_names: Sequence[str],
    variant_group_ids: object,
    group_labels: Sequence[str],
    retain_per_variant: bool = True,
) -> GeneralizedGxETraitSummary:
    """Reaggregate saved per-SNP trait rows for a new annotation panel."""
    if not isinstance(summary, GeneralizedGxETraitSummary):
        raise TypeError("summary must be a generalized GxE trait summary")
    if summary.per_variant is None:
        raise ValueError(
            "trait summary lacks per-variant statistics required for "
            "annotation reaggregation"
        )
    statistics = summary.per_variant
    if statistics.person_level is None and summary.person_level is not None:
        # A loaded summary keeps its person-level aggregates on the summary;
        # they carry over when the new panel has the same annotation weights.
        statistics = replace(
            statistics,
            person_level=summary.person_level,
            person_level_annotations=summary.person_level_annotations,
        )
    return aggregate_generalized_gxe_trait_statistics(
        statistics,
        annotations=annotations,
        annotation_names=annotation_names,
        variant_group_ids=variant_group_ids,
        group_labels=group_labels,
        trait_ids=summary.trait_ids,
        residual_names=summary.residual_names,
        n_samples=summary.n_samples,
        retain_per_variant=retain_per_variant,
        context_fourth_moments=summary.context_fourth_moments,
        context_second_moments=summary.context_second_moments,
        context_projection=summary.context_projection,
    )


GENERALIZED_GXE_TRAIT_SUMMARY_SUFFIX = ".generalized-gxe-trait-summary-v1.npz"


def write_generalized_gxe_trait_summary(
    summary: GeneralizedGxETraitSummary,
    output: str | Path,
) -> Path:
    """Atomically write compact and optional per-SNP statistics."""
    if not isinstance(summary, GeneralizedGxETraitSummary):
        raise TypeError("summary must be a GeneralizedGxETraitSummary")
    path = Path(output)
    if not path.name.endswith(GENERALIZED_GXE_TRAIT_SUMMARY_SUFFIX):
        path = Path(str(path) + GENERALIZED_GXE_TRAIT_SUMMARY_SUFFIX)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "kind": "summit.generalized_gxe.trait_summary",
        "schema_version": 1,
        "n_samples": summary.n_samples,
        "n_variants": summary.n_variants,
        "residual_rank": summary.residual_rank,
        "basis_count": summary.component_index.pair_index.num_basis,
        "annotation_names": list(summary.component_index.annotation_names),
        "group_ids": list(summary.group_ids),
        "trait_ids": list(summary.trait_ids),
        "residual_names": list(summary.residual_names),
        "per_variant_included": summary.per_variant is not None,
        "context_fourth_moments_included": summary.context_fourth_moments is not None,
        "context_second_moments_included": summary.context_second_moments is not None,
    }
    if summary.context_projection is not None:
        # Declared only when present, so earlier summaries keep their metadata.
        metadata["context_projection_included"] = True
    if summary.residual_gram_same_person is not None:
        metadata["residual_gram_same_person_included"] = True
    if summary.related is not None:
        metadata["relatives"] = summary.related.record()
    if summary.person_level is not None:
        # Declared only when present, so summaries without the person-level
        # aggregates keep the earlier metadata exactly.
        metadata["person_level_method"] = summary.person_level.method
        metadata["person_level_annotations_sha256"] = summary.person_level_annotations
    arrays = {
        "metadata_json": np.asarray(
            json.dumps(metadata, sort_keys=True, separators=(",", ":"))
        ),
        "genetic_rhs": summary.genetic_rhs,
        "genetic_traces": summary.genetic_traces,
        "genetic_residual": summary.genetic_residual,
        "residual_rhs": summary.residual_rhs,
        "residual_traces": summary.residual_traces,
        "residual_gram": summary.residual_gram,
        "group_rhs_unnormalized_num": summary.group_rhs_unnormalized_num,
        "group_trace_unnormalized_num": summary.group_trace_unnormalized_num,
        "group_genetic_residual_num": summary.group_genetic_residual_num,
        "annotation_masses": summary.annotation_masses,
        "group_annotation_masses": summary.group_annotation_masses,
        "group_variant_counts": summary.group_variant_counts,
    }
    if summary.context_fourth_moments is not None:
        arrays["context_fourth_moments"] = summary.context_fourth_moments
    if summary.context_second_moments is not None:
        arrays["context_second_moments"] = summary.context_second_moments
    if summary.context_projection is not None:
        arrays.update(summary.context_projection.arrays())
    if summary.residual_gram_same_person is not None:
        arrays["residual_gram_same_person"] = summary.residual_gram_same_person
    if summary.related is not None:
        arrays.update({f"related_{name}": getattr(summary.related, name) for name in RelatedMoments.ARRAYS})
    if summary.person_level is not None:
        arrays.update(
            {
                "person_level_s_ff": summary.person_level.s_ff,
                "person_level_y_fc": summary.person_level.y_fc,
                "person_level_w_fh": summary.person_level.w_fh,
            }
        )
    if summary.per_variant is not None:
        arrays.update(
            {
                "variant_scores": summary.per_variant.scores,
                "variant_information": summary.per_variant.information,
                "variant_residual_information": (
                    summary.per_variant.residual_information
                ),
            }
        )
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.savez(handle, **arrays)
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


def load_generalized_gxe_trait_summary(
    source: str | Path,
) -> GeneralizedGxETraitSummary:
    """Load compact generalized trait moments using direct structural checks."""
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(path)
    required = {
        "metadata_json",
        "genetic_rhs",
        "genetic_traces",
        "genetic_residual",
        "residual_rhs",
        "residual_traces",
        "residual_gram",
        "group_rhs_unnormalized_num",
        "group_trace_unnormalized_num",
        "group_genetic_residual_num",
        "annotation_masses",
        "group_annotation_masses",
        "group_variant_counts",
    }
    with np.load(path, allow_pickle=False) as archive:
        missing = sorted(required.difference(archive.files))
        if missing:
            raise ValueError(
                "generalized trait summary is missing arrays: "
                + ", ".join(missing)
            )
        try:
            metadata = json.loads(str(np.asarray(archive["metadata_json"]).item()))
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError("generalized trait metadata is malformed") from exc
        if (
            metadata.get("kind") != "summit.generalized_gxe.trait_summary"
            or metadata.get("schema_version") != 1
        ):
            raise ValueError("not a generalized GxE trait-summary V1 artifact")
        arrays = {
            name: np.asarray(archive[name])
            for name in required
            if name != "metadata_json"
        }
        per_variant_names = {
            "variant_scores",
            "variant_information",
            "variant_residual_information",
        }
        included = metadata.get("per_variant_included")
        if not isinstance(included, bool):
            raise ValueError(
                "generalized trait summary per-variant declaration is invalid"
            )
        present = per_variant_names.intersection(archive.files)
        if included is True and present != per_variant_names:
            raise ValueError(
                "generalized trait summary has an incomplete per-variant payload"
            )
        if included is not True and present:
            raise ValueError(
                "generalized trait summary has undeclared per-variant arrays"
            )
        variant_arrays = (
            {name: np.asarray(archive[name]) for name in per_variant_names}
            if included is True
            else None
        )
        # Summaries written before the fourth moments were recorded have no
        # declaration and no array; both mean "not available".
        fourth_included = metadata.get("context_fourth_moments_included", False)
        if not isinstance(fourth_included, bool) or fourth_included != (
            "context_fourth_moments" in archive.files
        ):
            raise ValueError(
                "generalized trait summary context fourth-moment declaration is invalid"
            )
        fourth_moments = (
            np.asarray(archive["context_fourth_moments"]) if fourth_included else None
        )
        second_included = metadata.get("context_second_moments_included", False)
        if not isinstance(second_included, bool) or second_included != (
            "context_second_moments" in archive.files
        ):
            raise ValueError(
                "generalized trait summary context second-moment declaration is invalid"
            )
        second_moments = (
            np.asarray(archive["context_second_moments"]) if second_included else None
        )
        projection_included = metadata.get("context_projection_included", False)
        projection_present = set(PROJECTION_ARRAY_NAMES).intersection(archive.files)
        if not isinstance(projection_included, bool) or (
            projection_present != set(PROJECTION_ARRAY_NAMES)
            if projection_included
            else bool(projection_present)
        ):
            raise ValueError(
                "generalized trait summary projection-moment declaration is invalid"
            )
        projection_arrays = (
            [np.asarray(archive[name]) for name in PROJECTION_ARRAY_NAMES]
            if projection_included
            else None
        )
        same_included = metadata.get("residual_gram_same_person_included", False)
        if not isinstance(same_included, bool) or same_included != (
            "residual_gram_same_person" in archive.files
        ):
            raise ValueError(
                "generalized trait summary same-person residual Gram declaration is invalid"
            )
        same_gram = (
            np.asarray(archive["residual_gram_same_person"]) if same_included else None
        )
        related = metadata.get("relatives")
        if related is not None:
            try:
                related = RelatedMoments.of(related, {name: archive[f"related_{name}"] for name in RelatedMoments.ARRAYS})
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("generalized trait summary relatives are invalid") from exc
        person_names = ("person_level_s_ff", "person_level_y_fc", "person_level_w_fh")
        person_method = metadata.get("person_level_method")
        person_present = set(person_names).intersection(archive.files)
        if (person_method is None) != (not person_present) or (
            person_present and person_present != set(person_names)
        ):
            raise ValueError(
                "generalized trait summary person-level declaration is invalid"
            )
        person_arrays = (
            {name: np.asarray(archive[name]) for name in person_names}
            if person_present
            else None
        )
    try:
        projection = (
            None
            if projection_arrays is None
            else ContextProjectionMoments(*projection_arrays)
        )
        person_level = None
        if person_arrays is not None:
            person_level = PersonLevelMoments(
                s_ff=person_arrays["person_level_s_ff"],
                y_fc=person_arrays["person_level_y_fc"],
                w_fh=person_arrays["person_level_w_fh"],
                method=str(person_method),
            )
        pair_index = ContextPairIndex(int(metadata["basis_count"]))
        component_index = ContextComponentIndex(
            tuple(str(value) for value in metadata["annotation_names"]),
            pair_index,
        )
        per_variant = None
        if variant_arrays is not None:
            per_variant = GeneralizedGxEPerVariantTraitStatistics(
                scores=variant_arrays["variant_scores"],
                information=variant_arrays["variant_information"],
                residual_information=variant_arrays[
                    "variant_residual_information"
                ],
                normalized_phenotypes=None,
                residual_rhs=arrays["residual_rhs"],
                residual_traces=arrays["residual_traces"],
                residual_gram=arrays["residual_gram"],
                residual_rank=int(metadata["residual_rank"]),
                context_fourth_moments=fourth_moments,
                context_second_moments=second_moments,
                context_projection=projection,
                residual_gram_same_person=same_gram,
                related=related,
            )
        summary = GeneralizedGxETraitSummary(
            n_samples=int(metadata["n_samples"]),
            n_variants=int(metadata["n_variants"]),
            residual_rank=int(metadata["residual_rank"]),
            component_index=component_index,
            group_ids=tuple(str(value) for value in metadata["group_ids"]),
            trait_ids=tuple(str(value) for value in metadata["trait_ids"]),
            residual_names=tuple(
                str(value) for value in metadata["residual_names"]
            ),
            per_variant=per_variant,
            context_fourth_moments=fourth_moments,
            context_second_moments=second_moments,
            context_projection=projection,
            residual_gram_same_person=same_gram,
            related=related,
            person_level=person_level,
            person_level_annotations=(
                None
                if person_level is None
                else str(metadata["person_level_annotations_sha256"])
            ),
            **arrays,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("generalized trait summary structure is invalid") from exc
    return summary


__all__ = [
    "GeneralizedGxEPerVariantTraitStatistics",
    "GeneralizedGxETraitSummary",
    "GENERALIZED_GXE_TRAIT_SUMMARY_SUFFIX",
    "aggregate_generalized_gxe_trait_statistics",
    "generalized_gxe_per_variant_trait_statistics",
    "load_generalized_gxe_trait_summary",
    "reaggregate_generalized_gxe_trait_summary",
    "write_generalized_gxe_trait_summary",
]
