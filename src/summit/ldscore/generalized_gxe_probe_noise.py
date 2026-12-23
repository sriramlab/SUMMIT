"""Reference-build metadata and the dense-probe noise diagnostic of SUMMIT-GxE.

The variant-LD-score reference estimates its Gram with ``B`` dense Rademacher
probe columns and averages them, so the directed numerator ``D`` is the mean of
``B`` independent, identically distributed per-column numerators ``D_b``.
A reference built with the probe-column diagnostic stores them
(``probe_directed_numerator``, ``B x C x C``).  The fitted coefficients depend
on the reference only through the transported genetic Gram, which is affine in
``D``, and the normal-equation right-hand side does not depend on the probes.
The probe variance of the fitted values is the delete-one-probe jackknife:
the fit is re-solved with ``D_(-b) = (B D - D_b) / (B - 1)`` for every ``b``
(``B`` solves of the ``(C + H)``-square normal system) and the variance is
``(B - 1) / B * sum_b (theta_(-b) - mean)^2``.  Its first-order version, the
infinitesimal jackknife ``sum_b u_b u_b' / (B (B - 1))`` with
``u_b = -A^{-1} dA(D_b - D) theta``, is reported alongside; the two agree when
the probe error is small, and the exact jackknife is the more robust of the
two when the normal matrix is ill-conditioned and B is small.

The delete-block jackknife sees only part of this variance: probe error that is
common to all blocks does not change when one block is deleted.  The fit
therefore reports, for every coefficient, the probe SD, its ratio to the
jackknife SE and the probe share of the sampling variance (``SE^2``), and adds
one note when a G x E coefficient's share exceeds
``PROBE_NOISE_NOTE_SHARE``.  At 10 % the reported SE is at most about 5 % too
small even if the jackknife saw none of the probe noise
(``sqrt(1.1) = 1.049``).  At the paper's M/n the share was at most 3.5 % at the
95th percentile for typical exposures, and 9-28 % in the worst traits for
heavy-tailed ones (E[phi^4] of 5-7), so the note separates the two regimes.

The probe error of a G x E term grows with the fourth moment of the
standardized exposure; the reference build therefore records ``E[phi^4]`` of
every standardized non-constant context column and warns above
``CONTEXT_FOURTH_MOMENT_WARNING`` (5).
"""

from __future__ import annotations

import warnings
from typing import Any, Mapping, Sequence

import numpy as np

from summit.context.oracle import (
    DifferentPersonTerms,
    different_person_correction,
    intercept_ld_scalars,
    raw_same_person_intercept,
    target_source_gram,
    transfer_reference_gram,
)

REFERENCE_BUILD_SCHEMA = "summit.generalized_gxe.reference_build.v1"
PROBE_NOISE_SCHEMA = "summit.generalized_gxe.probe_noise.v1"
PROBE_NOISE_NOTE_SHARE = 0.10
PROBE_COVARIANCE_CHOICES = ("auto", "on", "off")
PROBE_COVARIANCE_METHOD = "delete_one_probe_column_jackknife_v1"

CONTEXT_FOURTH_MOMENT_WARNING = 5.0
# How the native kernels accumulate the target products, by precision, as their telemetry names it. The FP32 one
# works in person chunks.
NATIVE_ACCUMULATION = {
    "fp64": "fp64_dgemm_v1",
    "fp32": "fp32_sgemm_per_person_chunk_fp64_across_chunks_v1",
}
# Recorded for references written before the build record existed: they all
# used dense Rademacher probes and the FP64 target product.
LEGACY_REFERENCE_BUILD = {
    "schema": REFERENCE_BUILD_SCHEMA,
    "probe_design": "dense",
    "target_precision": "fp64",
    "target_accumulation": NATIVE_ACCUMULATION["fp64"],
    "target_person_chunk": None,
    "probe_column_diagnostic": False,
    "same_person_control_variate": None,
    "recorded": False,
}


class HeavyTailedContextWarning(UserWarning):
    """A standardized context column has E[phi^4] above the warning level."""


class ProbeNoiseWarning(UserWarning):
    """Probe noise is a material share of a G x E coefficient's variance."""


def reference_build_record(
    *,
    probe_count: int,
    root_seed: int,
    probe_offset: int,
    target_precision: str,
    target_person_chunk: int | None,
    probe_column_diagnostic: bool,
    target_accumulation: str | None = None,
    same_person_control_variate: str | None = None,
) -> dict[str, Any]:
    """The manifest record of how the reference's Gram was estimated.

    ``same_person_control_variate`` names the control variate subtracted from the random-vector numerators
    (summit.ldscore.generalized_gxe_control_variate), None for references built without it. ``target_accumulation``
    names how the target products were summed; None stands for the native kernels at this precision.
    """
    if target_precision not in {"fp64", "fp32"}:
        raise ValueError("target_precision must be 'fp64' or 'fp32'")
    accumulation = target_accumulation if target_accumulation is not None else NATIVE_ACCUMULATION[target_precision]
    if accumulation == NATIVE_ACCUMULATION["fp32"]:
        if (
            isinstance(target_person_chunk, bool)
            or not isinstance(target_person_chunk, int)
            or target_person_chunk < 1
        ):
            raise ValueError("an FP32 build records a positive person chunk")
    elif target_person_chunk not in (None, 0):
        raise ValueError("only a native FP32 build has a person chunk")
    return {
        "schema": REFERENCE_BUILD_SCHEMA,
        "probe_design": "dense",
        "probe_distribution": "rademacher",
        "probe_count": int(probe_count),
        "root_seed": int(root_seed),
        "probe_offset": int(probe_offset),
        "target_precision": target_precision,
        "target_accumulation": accumulation,
        "target_person_chunk": (
            int(target_person_chunk) if target_person_chunk else None
        ),
        "probe_column_diagnostic": bool(probe_column_diagnostic),
        "same_person_control_variate": (
            str(same_person_control_variate) if same_person_control_variate is not None else None
        ),
        "recorded": True,
    }


def reference_build_of(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The reference's build record, or the legacy FP64 dense record."""
    record = manifest.get("reference_build")
    if isinstance(record, Mapping):
        return dict(record)
    randomization = dict(manifest.get("randomization", {}))
    legacy = dict(LEGACY_REFERENCE_BUILD)
    legacy.update(
        probe_distribution=str(randomization.get("distribution", "rademacher")),
        probe_count=randomization.get("probe_count"),
        root_seed=randomization.get("root_seed"),
        probe_offset=randomization.get("probe_offset"),
    )
    return legacy


def standardized_context_fourth_moments(
    basis: np.ndarray,
    basis_names: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """E[phi^4] of every non-constant context column, standardized (ddof 0).

    Aggregates only; a constant column (the intercept) is reported with
    ``None``.
    """
    values = np.asarray(basis, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2:
        raise ValueError("basis must be an N x Q matrix")
    names = (
        [f"context_{index}" for index in range(values.shape[1])]
        if basis_names is None
        else [str(name) for name in basis_names]
    )
    if len(names) != values.shape[1]:
        raise ValueError("basis names must match the basis columns")
    result = []
    for index, name in enumerate(names):
        column = values[:, index]
        centered = column - np.mean(column)
        variance = float(np.mean(centered * centered))
        scale = max(float(np.max(np.abs(column))), 1.0)
        if not np.isfinite(variance) or variance <= (1.0e-12 * scale) ** 2:
            result.append({"column": index, "name": name, "fourth_moment": None})
            continue
        standardized = centered / np.sqrt(variance)
        fourth = float(np.mean(standardized**4))
        result.append(
            {
                "column": index,
                "name": name,
                "fourth_moment": fourth,
                "above_warning": fourth > CONTEXT_FOURTH_MOMENT_WARNING,
            }
        )
    return result


def context_fourth_moment_diagnostics(
    basis: np.ndarray,
    basis_names: Sequence[str] | None = None,
    *,
    warn: bool = True,
    stacklevel: int = 2,
) -> dict[str, Any]:
    """The reference-build diagnostic record, warning above the level."""
    moments = standardized_context_fourth_moments(basis, basis_names)
    heavy = [entry["name"] for entry in moments if entry.get("above_warning")]
    if heavy and warn:
        warnings.warn(
            "standardized context column(s) "
            + ", ".join(heavy)
            + f" have E[phi^4] above {CONTEXT_FOURTH_MOMENT_WARNING:g}; the "
            "probe error of their G x E terms is large for this exposure "
            "distribution. Transform the exposure or build with a larger B and "
            "check the fit's probe-noise diagnostic.",
            HeavyTailedContextWarning,
            stacklevel=stacklevel + 1,
        )
    return {
        "standardization": "population_sd_ddof0_v1",
        "warning_level": CONTEXT_FOURTH_MOMENT_WARNING,
        "columns": moments,
        "heavy_tailed_columns": heavy,
    }


def _transferred_genetic_gram(
    directed: np.ndarray,
    *,
    residual_rank: int,
    annotation_masses: np.ndarray,
    pair_count: int,
    same_person: np.ndarray,
    reference_n: int,
    study_n: int,
    study_same_person: np.ndarray | None,
    exposure_difference: np.ndarray | None,
    source_masses: np.ndarray | None = None,
    source_directed: np.ndarray | None = None,
    terms: DifferentPersonTerms | None = None,
) -> np.ndarray:
    """The fit's transported genetic Gram as a function of the directed numerator.

    Mirrors the full (no deleted block) assembly: the reference Gram
    ``r^2 sym(D) / (m m')`` and, with the composition correction, the LD
    scalars of all blocks, whose sum depends on ``D`` alone. ``source_masses``
    (the full masses of a target-restricted reference) normalize the source
    columns and ``source_directed`` is the numerator of every row, as in the
    restricted Gram (target_source_gram). ``terms`` are the fit's resolved
    different-person terms; for the projection-corrected transport they remove
    the projection share from the LD scalars and carry the projection terms.
    """
    if terms is not None:
        exposure_difference = terms.exposure_difference
    share, pair_mass = 0.0, None
    if terms is not None and terms.projected:
        share, pair_mass = float(terms.projection_intercept), float(terms.pair_mass)
    rank_squared = float(residual_rank) ** 2
    component_masses = np.repeat(annotation_masses, pair_count)
    if source_masses is None:
        gram = (
            rank_squared
            * 0.5
            * (directed + directed.T)
            / np.outer(component_masses, component_masses)
        )
        raw_intercept = raw_same_person_intercept(
            same_person, annotation_masses, pair_count=pair_count
        )
    else:
        gram = target_source_gram(
            directed,
            component_masses,
            np.repeat(source_masses, pair_count),
            source_directed,
            scale=rank_squared,
        )
        raw_intercept = same_person[::pair_count, ::pair_count] * np.outer(
            annotation_masses, source_masses
        )
    correction = None
    if exposure_difference is not None:
        sizes = dict(reference_n=reference_n, pair_count=pair_count, pair_mass=pair_mass)
        source = annotation_masses if source_masses is None else source_masses
        scalars = intercept_ld_scalars(
            rank_squared * directed[None, :, :],
            annotation_masses[None, :],
            raw_intercept + share * np.outer(annotation_masses, source),
            **sizes,
        )
        source_scalars = None
        if source_masses is not None:
            source_scalars = intercept_ld_scalars(
                rank_squared * source_directed[None, :, :],
                source_masses[None, :],
                (same_person[::pair_count, ::pair_count] + share)
                * np.outer(source_masses, source_masses),
                **sizes,
            )[0]
        correction = different_person_correction(
            scalars, exposure_difference, masses=annotation_masses,
            source_masses=source_masses, source_scalars=source_scalars,
        )
    return transfer_reference_gram(
        gram,
        same_person,
        reference_n=reference_n,
        study_n=study_n,
        study_same_person=study_same_person,
        different_person_correction=correction,
        symmetric=source_masses is None,
        terms=terms,
    )


def resolve_probe_covariance(value: object) -> str:
    """Validate a ``probe_covariance`` choice of the SUMMIT-GxE fit (None selects "auto").

    "auto" adds the probe covariance when the reference carries its per-probe numerators, "on" requires them, "off"
    leaves it out (for comparison with fits made before it was added; the diagnostic is still reported).
    """
    if value is None:
        return "auto"
    if isinstance(value, bool):
        return "on" if value else "off"
    if not isinstance(value, str) or value not in PROBE_COVARIANCE_CHOICES:
        raise ValueError(f"probe_covariance must be one of {PROBE_COVARIANCE_CHOICES}")
    return value


def probe_noise_diagnostic(
    *,
    probe_directed_numerator: np.ndarray,
    directed_numerator: np.ndarray,
    normal_matrix: np.ndarray,
    coefficients: np.ndarray,
    residual_rank: int,
    annotation_masses: np.ndarray,
    pair_count: int,
    pair_labels: Sequence[tuple[int, int]],
    same_person: np.ndarray,
    reference_n: int,
    study_n: int,
    study_same_person: np.ndarray | None,
    exposure_difference: np.ndarray | None,
    transferred_genetic_gram: np.ndarray,
    jackknife_standard_errors: np.ndarray,
    standard_errors: np.ndarray,
    note_share: float = PROBE_NOISE_NOTE_SHARE,
    return_covariance: bool = False,
    included: bool = False,
    source_masses: np.ndarray | None = None,
    source_directed_numerator: np.ndarray | None = None,
    different_person_terms: DifferentPersonTerms | None = None,
) -> dict[str, Any] | tuple[dict[str, Any], np.ndarray]:
    """Probe SD of every fitted coefficient from the per-column numerators.

    ``pair_labels`` are the context pairs (q, r) of the genetic components in
    order; a G x E coefficient is a genetic component whose pair is not
    (0, 0).  Returns the manifest record; its ``note`` is None unless some G x
    E coefficient's probe variance exceeds ``note_share`` of ``SE^2``. With
    ``return_covariance`` also the probe covariance of the coefficients (the
    delete-one-probe jackknife, (C + H) square), which the fit adds to its
    standard errors. ``included`` says the fit's standard errors include it,
    which changes only the wording of the note; the shares are always of the
    variance without it (``standard_errors``). ``source_masses`` are the full
    masses of a target-restricted reference and ``source_directed_numerator``
    the numerator of its every row (None otherwise); each probe then moves
    the kept and the full numerators alike, and the system stays rows by
    columns. ``different_person_terms`` are the fit's resolved
    different-person terms (summit.context.oracle.DifferentPersonTerms), needed
    to reproduce a projection-corrected Gram.
    """
    columns = np.asarray(probe_directed_numerator, dtype=np.float64)
    directed = np.asarray(directed_numerator, dtype=np.float64)
    matrix = np.asarray(normal_matrix, dtype=np.float64)
    theta = np.asarray(coefficients, dtype=np.float64)
    c = directed.shape[0]
    if columns.ndim != 3 or columns.shape[1:] != (c, c) or columns.shape[0] < 2:
        raise ValueError("per-probe numerators must be B x C x C with B >= 2")
    probes = columns.shape[0]
    masses = np.asarray(annotation_masses, dtype=np.float64)
    arguments = dict(
        residual_rank=residual_rank,
        annotation_masses=masses,
        pair_count=pair_count,
        same_person=np.asarray(same_person, dtype=np.float64),
        reference_n=int(reference_n),
        study_n=int(study_n),
        study_same_person=study_same_person,
        exposure_difference=exposure_difference,
        terms=different_person_terms,
        source_masses=(
            None if source_masses is None
            else np.asarray(source_masses, dtype=np.float64)
        ),
    )
    restricted = source_masses is not None
    every_row = (
        np.asarray(source_directed_numerator, dtype=np.float64) if restricted else None
    )

    def transferred(numerator: np.ndarray) -> np.ndarray:
        if not restricted:
            return _transferred_genetic_gram(numerator, **arguments)
        return _transferred_genetic_gram(
            numerator, source_directed=every_row + (numerator - directed), **arguments
        )

    base = transferred(directed)
    reproduction = float(
        np.max(np.abs(base - transferred_genetic_gram))
        / max(float(np.max(np.abs(transferred_genetic_gram))), 1e-300)
    )
    if reproduction > 1.0e-10:
        raise RuntimeError(
            "probe-noise diagnostic does not reproduce the fit's transported Gram"
        )
    genetic = theta[:c]
    rhs = matrix @ theta
    shifts = np.empty((probes, matrix.shape[0]), dtype=np.float64)
    perturbation = np.zeros((matrix.shape[0], probes), dtype=np.float64)
    deleted = np.empty((probes, matrix.shape[0]), dtype=np.float64)
    for probe in range(probes):
        changed = transferred(columns[probe]) - base
        if not restricted:
            changed = 0.5 * (changed + changed.T)
        perturbation[:c, probe] = changed @ genetic
        # Delete-one-probe system: D_(-b) - D = -(D_b - D) / (B - 1), and
        # the transported Gram is affine in D.
        system = matrix.copy()
        system[:c, :c] -= changed / (probes - 1.0)
        try:
            deleted[probe] = np.linalg.solve(system, rhs)
        except np.linalg.LinAlgError:
            deleted[probe] = np.linalg.lstsq(system, rhs, rcond=None)[0]
    shifts[:] = -np.linalg.solve(matrix, perturbation).T
    mean_shift = np.mean(shifts, axis=0)
    linear_covariance = (shifts.T @ shifts) / (probes * (probes - 1.0))
    linear_sd = np.sqrt(np.maximum(np.diag(linear_covariance), 0.0))
    centered = deleted - np.mean(deleted, axis=0, keepdims=True)
    covariance = (probes - 1.0) / probes * (centered.T @ centered)
    probe_variance = np.maximum(np.diag(covariance), 0.0)
    probe_sd = np.sqrt(probe_variance)
    jackknife = np.asarray(jackknife_standard_errors, dtype=np.float64)
    reported = np.asarray(standard_errors, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(jackknife > 0.0, probe_sd / jackknife, np.nan)
        share = np.where(reported > 0.0, probe_variance / reported**2, np.nan)
    labels = list(pair_labels)
    gxe = np.zeros(theta.size, dtype=bool)
    for index in range(c):
        q, r = labels[index % pair_count]
        gxe[index] = (q, r) != (0, 0)
    gxe_share = share[gxe]
    finite = gxe_share[np.isfinite(gxe_share)]
    maximum_gxe_share = float(np.max(finite)) if finite.size else 0.0
    flagged = [
        int(index)
        for index in np.flatnonzero(gxe & np.isfinite(share) & (share > note_share))
    ]
    note = None
    if flagged and included:
        note = (
            f"probe noise exceeds {100.0 * note_share:g}% of the sampling "
            f"variance for {len(flagged)} G x E coefficient(s) (largest "
            f"{100.0 * maximum_gxe_share:.1f}%); the standard errors include "
            "it, and a reference with a larger B would narrow them."
        )
    elif flagged:
        note = (
            f"probe noise exceeds {100.0 * note_share:g}% of the sampling "
            f"variance for {len(flagged)} G x E coefficient(s) (largest "
            f"{100.0 * maximum_gxe_share:.1f}%); the jackknife SE may miss part "
            "of it. Rebuild the reference with a larger B, or add the probe "
            "variance to these SEs."
        )
    record = {
        "schema": PROBE_NOISE_SCHEMA,
        "method": PROBE_COVARIANCE_METHOD,
        "probe_count": int(probes),
        "degrees_of_freedom": int(probes - 1),
        "note_share": float(note_share),
        "probe_standard_errors": probe_sd.tolist(),
        "infinitesimal_jackknife_standard_errors": linear_sd.tolist(),
        "ratio_to_jackknife_standard_errors": [
            None if not np.isfinite(value) else float(value) for value in ratio
        ],
        "share_of_sampling_variance": [
            None if not np.isfinite(value) else float(value) for value in share
        ],
        "gxe_coefficients": [int(index) for index in np.flatnonzero(gxe)],
        "maximum_gxe_share": maximum_gxe_share,
        "flagged_coefficients": flagged,
        "linearization_mean_shift_max": float(np.max(np.abs(mean_shift))),
        "note": note,
    }
    if return_covariance:
        return record, 0.5 * (covariance + covariance.T)
    return record
