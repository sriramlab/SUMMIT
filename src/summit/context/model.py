"""Model files (``summit.core.model``) from SUMMIT-GxE fits.

``write_model(path, fit, reference=..., trait=...)`` writes the fit of ``fit_generalized_gxe_variant_model_v1`` (or of
``fit_context_model``) as one model file that ``summit propagate --source`` and ``summit report`` read. It replaces the
``np.savez`` recipe for propagate's ``gxe:`` source; old ``fit.npz`` files of that recipe are read by
``model_from_fit_file``.

Parameters are the fit's coefficients in its own order: the genetic coefficients (one per SNP class and pair of
features, annotation major) and then the residual coefficients. Groups:

- ``omega``: Omega summed over SNP classes, features x features (role ``genetic covariance``, read by propagate);
- ``omega_by_class``: Omega of each class, classes x features x features (with more than one class);
- ``psi``: the residual coefficients, by residual term.

The jackknife of SUMMIT-GxE weighs every block equally (its blocks differ in size by at most one SNP), so the model
records equal weights; ``report`` then reproduces the fit's own standard errors. The between-block covariance of the
fit is kept when the fit applied it.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..core.model import GENETIC_COVARIANCE, Group, Model, ModelError, block_definition, matrix_group, \
    unique_identifiers
from ..core.model import write_model as _write

KEYWORDS = ["gxe", "nxe"]


def _names(given: Sequence[str] | None, n: int, what: str, default: Sequence[str] | None = None) -> list[str] | None:
    """Labels of an axis: the given ones (checked), else the default, else None."""
    for value in (given, default):
        if value is None:
            continue
        names = [str(x) for x in value]
        if len(names) != n:
            raise ModelError(f"{len(names)} {what} names for {n} {what}s")
        if len(set(names)) != n:
            raise ModelError(f"{what} names repeat")
        return names
    return None


def _axes_of(reference: Any) -> dict:
    manifest = getattr(reference, "manifest", None)
    if manifest is None or "axes" not in manifest:
        raise ModelError("reference must be a SUMMIT-GxE reference (with manifest['axes'])")
    return manifest["axes"]


def _fit_parts(fit: Any) -> dict:
    """Coefficients, replicates and descriptions of a SUMMIT-GxE fit object, whichever of the two fit functions made it."""
    if hasattr(fit, "raw_loo_coefficients") and hasattr(fit, "selected_trait_id"):
        manifest = fit.manifest
        uncertainty = manifest.get("uncertainty", {})
        applied = uncertainty.get("crossblock_status") == "applied"
        compatibility = manifest.get("compatibility", {})
        notes = []
        if not applied:
            notes.append(f"the fit's between-block term was not applied ({uncertainty.get('crossblock_status')}); "
                         "standard errors are the jackknife alone, which understates the variance of G-GxE "
                         "covariances (amplification)")
        person_record = uncertainty.get("person_level") or {}
        person_applied = person_record.get("status") == "applied"
        if person_record and not person_applied:
            notes.append(f"the fit's person-level term was not applied ({person_record.get('status')}); the "
                         "jackknife alone understates the variance of the context-dependent residual (N×E) terms, "
                         "so their standard errors here are too small; form the person-level aggregates in the "
                         "trait pass (run_trait_batch person_level=True) and refit for valid ones")
        probe_record = uncertainty.get("probe") or {}
        probe_applied = probe_record.get("status") == "applied"
        if probe_record.get("status") == "not_available":
            notes.append("the fit's standard errors leave out the probe variance: " + str(
                probe_record.get("note") or "the reference has no per-probe-column numerators"))
        normalization_record = uncertainty.get("normalization") or {}
        normalization_applied = normalization_record.get("status") == "applied"
        if normalization_record.get("status") == "not_available":
            notes.append("the fit's standard errors leave out the normalization term, so those of the additive "
                         "and residual variances are too large when the sample is large against the number of "
                         "effective SNPs; references built with third moments (variant layer, December 2026) "
                         "give it")
        added = {}
        if applied:
            added["crossblock"] = np.asarray(fit.raw_crossblock_covariance)
        if person_applied:
            added["person_level"] = np.asarray(fit.raw_person_level_covariance)
        if probe_applied:
            added["probe"] = np.asarray(fit.raw_probe_covariance)
        if normalization_applied:
            added["normalization"] = np.asarray(fit.raw_normalization_covariance)
        return dict(
            made_from="SUMMIT-GxE fit (fit_generalized_gxe_variant_model_v1)",
            coefficients=fit.raw_coefficients, loo=fit.raw_loo_coefficients,
            added=added,
            index=fit.component_index, trait=str(fit.selected_trait_id), residual_names=None,
            labels=compatibility.get("group_sequence"), n_snps=compatibility.get("variant_count"), n=None,
            normal=dict(normal_matrix=fit.normal_matrix, normal_rhs=fit.normal_rhs, traces=fit.traces),
            method=uncertainty.get("method"), jackknife=manifest.get("jackknife_method"),
            transport={k: manifest.get(k) for k in ("same_person_transport", "different_person_transport",
                                                    "deleted_gram_normalization")},
            notes=notes)
    if hasattr(fit, "loo_coefficients") and hasattr(fit, "jackknife_groups"):
        manifest = fit.manifest
        dims = manifest.get("dimensions", {})
        return dict(
            made_from="SUMMIT-GxE fit in memory (fit_context_model)",
            coefficients=fit.raw_coefficients, loo=fit.loo_coefficients, added={},
            index=fit.component_index, trait=None, residual_names=list(fit.residual_names),
            labels=list(fit.jackknife_groups), n_snps=dims.get("n_variants"), n=dims.get("n_samples"),
            normal=dict(normal_matrix=fit.equations.matrix, normal_rhs=fit.equations.rhs, traces=fit.equations.traces),
            method="snp_block_jackknife", jackknife=manifest.get("approximate_loo", {}).get("method"),
            transport={**{k: manifest.get("assembly", {}).get(k)
                          for k in ("same_person_transport", "different_person_transport")},
                       "deleted_gram_normalization": manifest.get("approximate_loo", {}).get(
                           "deleted_gram_normalization")},
            notes=["fit_context_model adds no between-block term; standard errors are the jackknife alone"])
    raise ModelError("fit must be a SUMMIT-GxE fit (from fit_generalized_gxe_variant_model_v1 or fit_context_model)")


def _gxe_groups(index: Any, features: list[str], classes: list[str], residual_names: list[str]) -> dict:
    """omega (summed over classes), omega_by_class (with several classes) and psi."""
    K, Q = len(classes), len(features)
    by_class = np.full((K, Q, Q), -1, dtype=np.int64)
    for entry in index.entries:
        by_class[entry.annotation_index, entry.q, entry.r] = entry.index
        by_class[entry.annotation_index, entry.r, entry.q] = entry.index
    groups = {"omega": matrix_group(features, np.moveaxis(by_class, 0, -1), axis_name="feature",
                                    role=GENETIC_COVARIANCE, component="total")}
    if K > 1:
        groups["omega_by_class"] = Group(axes=(tuple(classes), tuple(features), tuple(features)), index=by_class,
                                         axis_names=("class", "feature", "feature"))
    if residual_names:
        c = len(index)
        groups["psi"] = Group(axes=(tuple(residual_names),), index=np.arange(c, c + len(residual_names)),
                              axis_names=("residual term",))
    return groups


def _parameter_names(index: Any, features: list[str], classes: list[str], residual_names: list[str]) -> list[str]:
    genetic = [f"omega_{features[e.q]}_{features[e.r]}" if len(classes) == 1 else
               f"omega_{classes[e.annotation_index]}_{features[e.q]}_{features[e.r]}" for e in index.entries]
    return unique_identifiers(genetic + [f"psi_{name}" for name in residual_names])


def gxe_model(fit: Any, *, reference: Any = None, trait: Any = None, basis_names: Sequence[str] | None = None,
              residual_names: Sequence[str] | None = None, residual_sd: float | None = None,
              snp_axis: str | None = None, normal_equations: bool = True, status: str | None = None) -> Model:
    """The model of a SUMMIT-GxE fit.

    ``reference`` (the reference the fit used) and ``trait`` (its trait summary) supply the feature names, the residual
    terms, the block sizes, the number of people and their context moments; ``basis_names`` and ``residual_names``
    give or override the names. ``residual_sd`` is the trait's residual SD after the design of the fit (the unit of its
    genetic shifts, which propagate --source-sd takes). ``snp_axis`` is a fingerprint of the reference's SNP axis
    (for example a SHA-256 of its variant table); with it, models fitted on the same reference pair their replicates
    in summit report. ``normal_equations`` keeps the full normal matrix, right-hand side and traces.
    """
    parts = _fit_parts(fit)
    index = parts["index"]
    coefficients = np.asarray(parts["coefficients"], dtype=np.float64)
    loo = np.asarray(parts["loo"], dtype=np.float64)
    c = len(index)
    h = coefficients.size - c
    if h < 0 or loo.ndim != 2 or loo.shape[1] != coefficients.size:
        raise ModelError("the fit's coefficients and replicates do not match its component index")
    Q = index.pair_index.num_basis
    classes = [str(x) for x in index.annotation_names]
    axes = _axes_of(reference) if reference is not None else None
    features = _names(basis_names, Q, "feature", None if axes is None else axes["basis"]["names"])
    named_features = features is not None
    if features is None:
        features = [f"f{q}" for q in range(Q)]
    default_residual = (getattr(trait, "residual_names", None) or parts["residual_names"]
                        or (None if axes is None else axes["residual_components"]["names"]))
    residual = _names(residual_names, h, "residual term", default_residual) or [f"r{k}" for k in range(h)]
    B = loo.shape[0]
    sizes = None
    if trait is not None and getattr(trait, "group_variant_counts", None) is not None:
        sizes = np.asarray(trait.group_variant_counts)
    elif reference is not None and getattr(reference, "group_variant_counts", None) is not None:
        sizes = np.asarray(reference.group_variant_counts)
    if sizes is not None and sizes.size != B:
        raise ModelError(f"the trait or reference has {sizes.size} blocks; the fit has {B} replicates")
    labels = parts["labels"] if parts["labels"] is not None and len(parts["labels"]) == B else None
    blocks, weights = block_definition(
        B, weights="equal", sizes=sizes, labels=labels, rule="balanced", n_snps=parts["n_snps"], snp_axis=snp_axis,
        weights_source="the fit's own jackknife: equal weights over blocks whose sizes differ by at most one SNP")
    n = getattr(trait, "n_samples", None) or parts["n"]
    trait_ids = tuple(getattr(trait, "trait_ids", ()) or ())
    trait_name = parts["trait"] or (str(trait_ids[0]) if len(trait_ids) == 1 else None)
    sample: dict = {}
    counts: dict = {}
    if n is not None:
        sample["n"] = int(n)
        counts[f"people in the fit{' of ' + trait_name if trait_name else ''}"] = int(n)
    if axes is not None:
        sample["reference_n"] = int(axes["samples"]["count"])
        counts["people in the reference"] = int(axes["samples"]["count"])
    second = getattr(trait, "context_second_moments", None)
    if second is not None and n:
        sample["context_second_moments_per_person"] = (np.asarray(second, dtype=np.float64) / float(n)).tolist()
    if residual_sd is not None:
        value = float(residual_sd)
        if not np.isfinite(value) or value <= 0:
            raise ModelError("residual_sd must be a positive number")
        sample["residual_sd"] = value
    notes = list(parts["notes"])
    if not named_features:
        notes.append("the feature names were not given, so the features are called f0, f1, ...; pass basis_names or "
                     "the reference to write_model")
    extra = {k: np.asarray(v, dtype=np.float64) for k, v in parts["normal"].items()} if normal_equations else {}
    model = Model(
        parameters=_parameter_names(index, features, classes, residual), estimate=coefficients, replicates=loo,
        block_weights=weights, blocks=blocks, groups=_gxe_groups(index, features, classes, residual),
        added=parts["added"], extra=extra, command="fit", keywords=list(KEYWORDS),
        status=status,
        traits=[trait_name] if trait_name else [], features=features if named_features else [], classes=classes,
        sample=sample, counts=counts,
        source={"made_from": parts["made_from"], "uncertainty": parts["method"], "jackknife": parts["jackknife"],
                **{k: v for k, v in parts["transport"].items() if v is not None}},
        notes=notes)
    return model.validate()


def write_model(path: str | os.PathLike, fit: Any, *, reference: Any = None, trait: Any = None,
                basis_names: Sequence[str] | None = None, residual_names: Sequence[str] | None = None,
                residual_sd: float | None = None, snp_axis: str | None = None, normal_equations: bool = True,
                overwrite: bool = False) -> Path:
    """Write a SUMMIT-GxE fit as a model file (PATH, or PREFIX.model.npz) for summit propagate and summit report.

    ``reference`` and ``trait``, the inputs of the fit, give the names of the features, residual terms and SNP classes,
    the block sizes and the number of people; the other options are those of ``gxe_model``. Returns the path written.
    """
    model = gxe_model(fit, reference=reference, trait=trait, basis_names=basis_names, residual_names=residual_names,
                      residual_sd=residual_sd, snp_axis=snp_axis, normal_equations=normal_equations)
    return _write(path, model, overwrite=overwrite)


# --------------------------------------------------------------------------------- fit.npz of the propagate recipe
FIT_FILE_KEYS = ("omega", "coefficients")
# The covariances a fit.npz may carry besides the jackknife, by added-term name (summit.core.model.ADDED_TERMS); the
# fit's raw_crossblock_covariance, raw_person_level_covariance, raw_probe_covariance and raw_normalization_covariance
# saved under these keys.
FIT_FILE_ADDED = {"crossblock": "crossblock_covariance", "person_level": "person_level_covariance",
                  "probe": "probe_covariance", "normalization": "normalization_covariance"}


def is_fit_file(path: str | os.PathLike) -> bool:
    """An .npz with omega and coefficients (propagate's gxe: source), and no model header."""
    p = Path(path)
    if not (p.is_file() and p.suffix == ".npz"):
        return False
    try:
        with np.load(p, allow_pickle=False) as archive:
            return all(k in archive.files for k in FIT_FILE_KEYS) and "header" not in archive.files
    except Exception:
        return False


def model_from_fit_file(path: str | os.PathLike, *, basis_names: Sequence[str] | None = None) -> Model:
    """The model of a SUMMIT-GxE ``fit.npz`` written for propagate's ``gxe:`` source (omega, coefficients,
    loo_coefficients and optionally crossblock_covariance, person_level_covariance, probe_covariance and
    normalization_covariance, the fit's added terms; FIT_FILE_ADDED). The file holds no names: SNP classes are class0, class1, ...
    as in the gxe: source, features f0, f1, ... unless ``basis_names`` is given, residual terms r0, r1, ...."""
    from .oracle import coefficients_to_omegas
    from .spec import ContextComponentIndex, ContextPairIndex

    with np.load(path, allow_pickle=False) as archive:
        if not all(k in archive.files for k in FIT_FILE_KEYS):
            raise ModelError(f"{path}: not a SUMMIT GxE fit (no omega or coefficients)")
        if "loo_coefficients" not in archive.files:
            raise ModelError(f"{path}: the fit file has no loo_coefficients, so it has no jackknife replicates")
        omega = np.asarray(archive["omega"], dtype=np.float64)
        coefficients = np.asarray(archive["coefficients"], dtype=np.float64)
        loo = np.asarray(archive["loo_coefficients"], dtype=np.float64)
        added = {name: np.asarray(archive[key], dtype=np.float64) for name, key in FIT_FILE_ADDED.items()
                 if key in archive.files}
    cross = added.get("crossblock")
    if omega.ndim != 3 or omega.shape[1] != omega.shape[2]:
        raise ModelError(f"{path}: omega must be (classes, Q, Q)")
    K, Q = omega.shape[0], omega.shape[1]
    index = ContextComponentIndex(annotation_names=tuple(f"class{k}" for k in range(K)),
                                  pair_index=ContextPairIndex(int(Q)))
    c = len(index)
    if coefficients.ndim != 1 or coefficients.size < c:
        raise ModelError(f"{path}: coefficients must hold at least the {c} genetic coefficients")
    if not np.array_equal(coefficients_to_omegas(coefficients[:c], index), omega):
        raise ModelError(f"{path}: the stored omega does not follow SUMMIT's coefficient layout")
    if loo.ndim != 2 or loo.shape[1] != coefficients.size:
        raise ModelError(f"{path}: loo_coefficients must be (blocks, {coefficients.size})")
    for name, value in added.items():
        if value.shape != (coefficients.size, coefficients.size):
            raise ModelError(f"{path}: {FIT_FILE_ADDED[name]} must be square over the {coefficients.size} coefficients")
    features = _names(basis_names, Q, "feature")
    labels = features or [f"f{q}" for q in range(Q)]
    classes = list(index.annotation_names)
    residual = [f"r{k}" for k in range(coefficients.size - c)]
    blocks, weights = block_definition(loo.shape[0], weights="equal", rule="balanced",
                                       weights_source="SUMMIT-GxE's jackknife weighs blocks equally")
    notes = ["read from a fit.npz, which holds no names: SNP classes are class0, class1, ..., residual terms r0, r1, "
             "...; write SUMMIT-GxE fits with summit.context.model.write_model to keep the names"]
    if cross is None:
        notes.append("the fit file has no crossblock_covariance, so standard errors leave out the between-block term")
    model = Model(parameters=_parameter_names(index, labels, classes, residual), estimate=coefficients, replicates=loo,
                  block_weights=weights, blocks=blocks, groups=_gxe_groups(index, labels, classes, residual),
                  added=added, command="fit", keywords=list(KEYWORDS),
                  status=None, classes=classes,
                  features=features or [], source={"made_from": f"SUMMIT-GxE fit file {os.fspath(path)}"},
                  notes=notes, path=os.fspath(path))
    return model.validate()
