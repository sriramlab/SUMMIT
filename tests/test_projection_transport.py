"""Projection-corrected and factorized transport of SUMMIT-GxE reference Grams.

A fit residualizes on r covariates, P = I - UU', so the projected kernel of two
unrelated people has mean [P D_p P]_{ii'}. Its squared sum over pairs of
different people (the projection term H) stays of order r whatever the cohort
size, so it must be carried to a study exactly rather than scaled with the
LD-driven part:

    T_S = D_S + kron(1, H_S) + s (T_R - D_R - kron(1, H_R)) + kron(L, X_S - s X_R).

This is the factorized form D_S + kron(1, H_S) + kron(L, X_S) plus s times the
reference's departure from it. For a study of other people that departure is
noise, and the default transport (factorized) leaves it out.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

from summit.context.oracle import (
    DifferentPersonTransportWarning,
    approximate_study_same_person,
    common_scale_features,
    context_fourth_moments,
    context_projection_moments,
    context_second_moments,
    dense_genetic_kernels,
    different_person_correction,
    exact_same_person_matrix,
    intercept_ld_scalars,
    kernel_gram,
    projection_exposure,
    projection_study_same_person,
    raw_same_person_intercept,
    resolve_different_person_terms,
    resolve_study_same_person,
    transfer_reference_gram,
)
from summit.context.spec import ContextComponentIndex, ContextPairIndex, ContextProjectionMoments

PAIRS = 6  # Q = 3


def _cohort(rng, n, threshold, extra):
    """People of one population: LD runs of 12 SNPs, an exposure, its square, and the cohort's own covariates."""
    m = threshold.size

    def haplotype():
        z = rng.standard_normal((n, m))
        for j in range(1, m):
            if j % 12:
                z[:, j] = 0.8 * z[:, j - 1] + 0.6 * z[:, j]
        return (z > threshold).astype(float)

    g = haplotype() + haplotype()
    g = (g - g.mean(axis=0)) / g.std(axis=0)
    e = rng.standard_normal(n)
    phi = np.column_stack([np.ones(n), e, (e**2 - 1.0) / np.sqrt(2.0)])
    covariates = rng.standard_normal((n, extra))
    u = np.linalg.qr(np.column_stack([phi, covariates, covariates[:, :3] * e[:, None]]))[0]
    return phi, g, u


def _exact(phi, g, u, annotations, components):
    projector = np.eye(len(phi)) - u @ u.T
    kernels = dense_genetic_kernels(common_scale_features(g, phi, projector), annotations, components)
    return kernel_gram(kernels), exact_same_person_matrix(kernels)


def _two_cohorts(seed, n_reference=150, n_study=500, m=1200):
    rng = np.random.default_rng(seed)
    threshold = norm.ppf(1.0 - (0.1 + 0.4 * rng.random(m)))
    annotations = np.column_stack([np.ones(m), (rng.random(m) < 0.4).astype(float)])
    components = ContextComponentIndex(("all", "half"), ContextPairIndex(3))
    reference = _cohort(rng, n_reference, threshold, 6)
    study = _cohort(rng, n_study, threshold, 9)
    return reference, study, annotations, components


def _transported(reference, study, annotations, gram_r, same_r, same_s, label):
    (phi_r, _, u_r), (phi_s, _, u_s) = reference, study
    n_r, n_s = len(phi_r), len(phi_s)
    masses = annotations.sum(axis=0)
    component_masses = np.repeat(masses, PAIRS)
    options = dict(
        reference_second_moments=context_second_moments(phi_r),
        reference_fourth_moments=context_fourth_moments(phi_r),
        study_second_moments=context_second_moments(phi_s),
        study_fourth_moments=context_fourth_moments(phi_s),
    )
    if label in ("factorized", "projection_corrected"):
        options.update(reference_projection=context_projection_moments(phi_r, u_r),
                       study_projection=context_projection_moments(phi_s, u_s))
    terms = resolve_different_person_terms(reference_n=n_r, study_n=n_s, requested=label, **options)
    numerator = (gram_r * np.outer(component_masses, component_masses))[None]
    intercept = raw_same_person_intercept(same_r, masses, pair_count=PAIRS)
    scalars = intercept_ld_scalars(
        numerator, masses[None], intercept + terms.projection_intercept * np.outer(masses, masses),
        reference_n=n_r, pair_count=PAIRS, pair_mass=terms.pair_mass,
    )
    correction = different_person_correction(scalars, terms.exposure_difference, masses=masses)
    return transfer_reference_gram(gram_r, same_r, reference_n=n_r, study_n=n_s, study_same_person=same_s,
                                   different_person_correction=correction, terms=terms)


def test_projection_moments_match_the_dense_projection() -> None:
    rng = np.random.default_rng(3)
    n = 120
    phi = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    rows = np.sort(rng.choice(n, size=70, replace=False))
    for selection in (None, rows):
        people = phi if selection is None else phi[selection]
        u = np.linalg.qr(np.column_stack([people, rng.standard_normal((len(people), 4))]))[0]
        observed = context_projection_moments(phi, u, selection, person_chunk=17)
        projector = np.eye(len(people)) - u @ u.T
        means = [projector @ np.diag(e.kernel_factor * people[:, e.q] * people[:, e.r]) @ projector
                 for e in ContextPairIndex(3).entries]
        diagonals = np.stack([np.diag(a) for a in means])
        same = diagonals @ diagonals.T
        cross = np.array([[np.sum(a * b) for b in means] for a in means]) - same
        np.testing.assert_allclose(observed.same, same, rtol=1e-12)
        np.testing.assert_allclose(observed.cross, cross, rtol=1e-10, atol=1e-10 * np.abs(cross).max())
        np.testing.assert_allclose(observed.second, (people * np.diag(projector)[:, None]).T @ people, rtol=1e-12)
        assert ContextProjectionMoments.from_arrays(observed.arrays()).agrees_with(observed)
    # Centering alone: H = J/n, so the intercept-pair term is 1 - 1/n.
    alone = context_projection_moments(phi, np.full((n, 1), 1.0 / np.sqrt(n)))
    assert alone.cross[0, 0] == pytest.approx(1.0 - 1.0 / n, rel=1e-10)
    with pytest.raises(ValueError, match="orthonormal"):
        context_projection_moments(phi, np.ones((n, 1)))
    with pytest.raises(ValueError, match="incomplete"):
        ContextProjectionMoments.from_arrays({"projection_cross_moments": observed.cross})


def test_projected_exposure_is_the_ld_coefficient_of_the_different_person_part() -> None:
    """X[t,t'] is the coefficient of ell in E[O] when U = I + E with Cov(E_ab, E_cd) = ell (d_ac d_bd + d_ad d_bc)."""
    rng = np.random.default_rng(2)
    n, q = 90, 3
    phi = np.column_stack([np.ones(n), rng.standard_normal((n, q - 1))])
    phi[:, 2] = phi[:, 2] ** 2
    u = np.linalg.qr(np.column_stack([phi, rng.standard_normal((n, 4))]))[0]
    projector = np.eye(n) - u @ u.T

    def mean(a, b):
        return projector @ np.diag(phi[:, a] * phi[:, b]) @ projector

    def orientations(pair):
        return [(pair.q, pair.r)] if pair.q == pair.r else [(pair.q, pair.r), (pair.r, pair.q)]

    pairs = ContextPairIndex(q).entries
    off = ~np.eye(n, dtype=bool)
    expected = np.zeros((len(pairs), len(pairs)))
    for left in pairs:
        for right in pairs:
            for o1, o2 in orientations(left):
                for p1, p2 in orientations(right):
                    terms = np.outer(np.diag(mean(o1, p1)), np.diag(mean(o2, p2))) + mean(o1, p2) * mean(o2, p1)
                    expected[left.index, right.index] += terms[off].sum()
    observed = projection_exposure(context_projection_moments(phi, u))
    np.testing.assert_allclose(observed, expected, rtol=1e-12, atol=1e-12 * np.abs(expected).max())
    rank = n - u.shape[1]
    assert observed[0, 0] == pytest.approx(rank**2 + rank - 2 * np.sum(np.diag(projector) ** 2), rel=1e-12)


def test_transport_at_the_reference_is_the_reference_gram() -> None:
    reference, _, annotations, components = _two_cohorts(0, m=240)
    phi, g, u = reference
    gram, same = _exact(phi, g, u, annotations, components)
    moments = context_projection_moments(phi, u)
    terms = resolve_different_person_terms(reference_n=len(phi), study_n=len(phi), reference_projection=moments,
                                           study_projection=moments)
    assert terms.label == "projection_corrected" and terms.scale == 1.0 and not np.any(terms.exposure_difference)
    study_same, label = resolve_study_same_person(same, reference_n=len(phi), study_n=len(phi), annotation_count=2,
                                                  reference_projection=moments, study_projection=moments)
    assert label == "projection_moment_difference"
    np.testing.assert_array_equal(study_same, same)
    result = transfer_reference_gram(gram, same, reference_n=len(phi), study_n=len(phi), study_same_person=study_same,
                                     terms=terms)
    np.testing.assert_array_equal(result, gram)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_projection_transport_tracks_the_study_gram(seed) -> None:
    """A 150-person reference carried to a 500-person cohort with other covariates.

    Without the projection terms the transported different-person part misses the study's by about its own size
    (0.9 to 2.7 times on these seeds); with them the error is a fraction of it.
    """
    reference, study, annotations, components = _two_cohorts(seed)
    gram_r, same_r = _exact(*reference, annotations, components)
    gram_s, same_s = _exact(*study, annotations, components)
    scale = np.linalg.norm(gram_s - same_s)
    errors = {
        label: np.linalg.norm(_transported(reference, study, annotations, gram_r, same_r, same_s, label) - gram_s)
        / scale
        for label in ("composition_corrected", "projection_corrected")
    }
    assert errors["projection_corrected"] < 0.4
    assert errors["projection_corrected"] < 0.4 * errors["composition_corrected"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_factorized_transport_tracks_the_study_gram_better(seed) -> None:
    """The reference's departure from the factorized form is its own realized fluctuation, unrelated to the study's.

    Leaving it out (factorized) misses the study's different-person part by 0.02 to 0.06 times its size on these
    seeds, against 0.09 to 0.31 times with it (projection-corrected).
    """
    reference, study, annotations, components = _two_cohorts(seed)
    gram_r, same_r = _exact(*reference, annotations, components)
    gram_s, same_s = _exact(*study, annotations, components)
    scale = np.linalg.norm(gram_s - same_s)
    errors = {
        label: np.linalg.norm(_transported(reference, study, annotations, gram_r, same_r, same_s, label) - gram_s)
        / scale
        for label in ("factorized", "projection_corrected")
    }
    assert errors["factorized"] < 0.1
    assert errors["factorized"] < 0.5 * errors["projection_corrected"]


def test_factorized_transport_uses_only_the_reference_ld_scalars() -> None:
    """Changing the reference Gram off its intercept-pair entries leaves the factorized transport unchanged."""
    reference, study, annotations, components = _two_cohorts(4, m=240)
    gram_r, same_r = _exact(*reference, annotations, components)
    _, same_s = _exact(*study, annotations, components)
    noise = np.random.default_rng(0).standard_normal(gram_r.shape) * 0.1 * np.abs(gram_r).max()
    noise = noise + noise.T
    noise[::PAIRS, :] = 0.0
    noise[:, ::PAIRS] = 0.0
    for label, changes in (("factorized", False), ("projection_corrected", True)):
        before = _transported(reference, study, annotations, gram_r, same_r, same_s, label)
        after = _transported(reference, study, annotations, gram_r + noise, same_r, same_s, label)
        assert (not np.allclose(before, after)) == changes
    np.testing.assert_allclose(
        _transported(reference, study, annotations, gram_r + noise, same_r, same_s, "factorized"),
        _transported(reference, study, annotations, gram_r, same_r, same_s, "factorized"), rtol=1e-12, atol=1e-12)


def test_default_transport_follows_whether_the_study_shares_people() -> None:
    reference, study, *_ = _two_cohorts(0, m=24)
    (phi_r, _, u_r), (phi_s, _, u_s) = reference, study
    moments_r, moments_s = context_projection_moments(phi_r, u_r), context_projection_moments(phi_s, u_s)
    other = resolve_different_person_terms(reference_n=len(phi_r), study_n=len(phi_s), reference_projection=moments_r,
                                           study_projection=moments_s)
    assert other.label == "factorized" and other.scale == 0.0 and other.projected
    np.testing.assert_array_equal(other.exposure_difference, projection_exposure(moments_s))
    within = resolve_different_person_terms(reference_n=len(phi_r), study_n=len(phi_s), reference_projection=moments_r,
                                            study_projection=moments_s, study_within_reference=True)
    assert within.label == "projection_corrected" and within.scale > 0.0
    assert within.pair_mass == other.pair_mass and within.projection_intercept == other.projection_intercept
    itself = resolve_different_person_terms(reference_n=len(phi_r), study_n=len(phi_r), reference_projection=moments_r,
                                            study_projection=moments_r)
    assert itself.label == "projection_corrected" and itself.scale == 1.0
    forced = resolve_different_person_terms(reference_n=len(phi_r), study_n=len(phi_r), reference_projection=moments_r,
                                            study_projection=moments_r, requested="factorized")
    assert forced.label == "factorized"
    with pytest.raises(ValueError, match="factorized requires"):
        resolve_different_person_terms(reference_n=len(phi_r), study_n=len(phi_s), requested="factorized",
                                       reference_projection=moments_r)
    with pytest.raises(ValueError, match="do not match"):
        replace(other, scale=0.5)


def test_the_reference_is_recognized_across_runs() -> None:
    """Moments of the same people from another run differ in the last bits and still count as the reference."""
    reference, *_ = _two_cohorts(0, m=24)
    phi_r, _, u_r = reference
    moments = context_projection_moments(phi_r, u_r)
    n = len(phi_r)

    def label(factor: float) -> str:
        rerun = replace(moments, cross=moments.cross * factor, same=moments.same * factor)
        return resolve_different_person_terms(reference_n=n, study_n=n, reference_projection=moments,
                                              study_projection=rerun).label

    assert label(1.0 + 4e-16) == "projection_corrected"
    assert label(1.0 + 1e-6) == "factorized"
    second, fourth = context_second_moments(phi_r), context_fourth_moments(phi_r)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        terms = resolve_different_person_terms(
            reference_n=n, study_n=n, reference_second_moments=second, reference_fourth_moments=fourth,
            study_second_moments=second * (1.0 + 4e-16), study_fourth_moments=fourth * (1.0 + 4e-16))
    assert terms.label == "composition_corrected"


def test_projection_same_person_tracks_the_study_term() -> None:
    reference, study, annotations, components = _two_cohorts(1)
    _, same_r = _exact(*reference, annotations, components)
    _, same_s = _exact(*study, annotations, components)
    (phi_r, _, u_r), (phi_s, _, u_s) = reference, study
    projected = projection_study_same_person(
        same_r, context_projection_moments(phi_r, u_r), context_projection_moments(phi_s, u_s), annotation_count=2)
    fourth = approximate_study_same_person(
        same_r, context_fourth_moments(phi_r), context_fourth_moments(phi_s), reference_n=len(phi_r),
        study_n=len(phi_s), annotation_count=2)
    error = lambda value: np.linalg.norm(value - same_s) / np.linalg.norm(same_s)  # noqa: E731
    assert error(projected) < 0.1
    assert error(projected) < 0.25 * error(fourth)


def test_older_inputs_keep_the_composition_correction_and_say_so() -> None:
    reference, study, *_ = _two_cohorts(0, m=24)
    (phi_r, _, u_r), (phi_s, _, u_s) = reference, study
    options = dict(
        reference_n=len(phi_r), study_n=len(phi_s),
        reference_second_moments=context_second_moments(phi_r),
        reference_fourth_moments=context_fourth_moments(phi_r),
        study_second_moments=context_second_moments(phi_s),
        study_fourth_moments=context_fourth_moments(phi_s),
    )
    with pytest.warns(DifferentPersonTransportWarning, match="projection"):
        older = resolve_different_person_terms(**options, reference_projection=context_projection_moments(phi_r, u_r))
    assert older.label == "composition_corrected" and older.projection is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        explicit = resolve_different_person_terms(**options, requested="composition_corrected")
    np.testing.assert_array_equal(explicit.exposure_difference, older.exposure_difference)
    with pytest.raises(ValueError, match="projection moments"):
        resolve_different_person_terms(**options, requested="projection_corrected")


# ---------------------------------------------------------------- artifacts built by the native executor


def _native_case(tmp_path: Path):
    from test_generalized_gxe_variant_layer import N, _layer_available, _ld_case

    if not _layer_available():
        pytest.skip("needs the native module")
    from test_generalized_gxe_aggregate_reference import _workflow

    wf = _workflow()
    prefix, _, basis, _, annotations, phenotypes, _ = _ld_case(tmp_path, 9200)
    rng = np.random.default_rng(5)
    reference_rows = np.arange(0, 400)
    study_rows = np.arange(400, N)
    block_ids, labels = wf.balanced_inference_block_ids(annotations.shape[0], 8)
    residual, residual_names, _ = wf.symmetric_context_residual_basis(basis)

    def fixed(rows, extra):
        e = basis[rows, 1:]
        covariates = rng.standard_normal((len(rows), extra))
        return np.asfortranarray(np.linalg.qr(np.column_stack([basis[rows], e**2, covariates,
                                                               covariates[:, :2] * e[:, :1]]))[0])

    from summit import gxeldcore
    from test_generalized_gxe_aggregate_reference import _threads

    def reference(rows, fixed_basis):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return wf.run_reference(
                axes=wf.read_plink_axes(prefix), basis=np.asfortranarray(basis[rows]), basis_names=("c0", "c1", "c2"),
                fixed=fixed_basis, annotations=annotations, annotation_names=("a", "b"),
                inference_block_ids=block_ids, inference_block_labels=labels, residual_names=residual_names,
                probes=32, seed=17, threads=_threads(), memory_bytes=1024**3, native_module=gxeldcore,
                row_selection=rows, variant_block_width=40,
            )

    def trait(run, rows, fixed_basis):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            summary, _, _ = wf.run_trait_batch(
                axes=wf.read_plink_axes(prefix), reference_run=run, basis=np.asfortranarray(basis[rows]),
                fixed=fixed_basis, annotations=annotations, annotation_names=("a", "b"),
                inference_block_ids=block_ids, inference_block_labels=labels,
                phenotypes=np.asfortranarray(phenotypes[rows]), trait_names=("trait",),
                residual_basis=np.asfortranarray(residual[rows]), residual_names=residual_names, row_selection=rows)
        return summary

    fixed_r, fixed_s = fixed(reference_rows, 3), fixed(study_rows, 6)
    run_r = reference(reference_rows, fixed_r)
    run_s = reference(study_rows, fixed_s)
    return dict(run_r=run_r, run_s=run_s, trait=trait(run_r, study_rows, fixed_s),
                in_sample=trait(run_s, study_rows, fixed_s), basis=basis, study_rows=study_rows, fixed_s=fixed_s,
                fixed_r=fixed_r)


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    return _native_case(tmp_path_factory.mktemp("projection"))


def test_artifacts_carry_the_projection_moments(native, tmp_path) -> None:
    from summit.ldscore.generalized_gxe_reference_v1 import (
        load_generalized_gxe_variant_reference_v1,
        write_generalized_gxe_variant_reference_v1,
    )
    from summit.ldscore.generalized_gxe_trait_summary import (
        load_generalized_gxe_trait_summary,
        write_generalized_gxe_trait_summary,
    )

    reference, trait = native["run_r"].artifact, native["trait"]
    expected = context_projection_moments(native["basis"][native["study_rows"]], native["fixed_s"])
    assert trait.context_projection.agrees_with(expected)
    assert reference.context_projection is not None
    loaded = load_generalized_gxe_variant_reference_v1(write_generalized_gxe_variant_reference_v1(
        reference, tmp_path / "reference"))
    np.testing.assert_array_equal(loaded.context_projection.cross, reference.context_projection.cross)
    summary = load_generalized_gxe_trait_summary(write_generalized_gxe_trait_summary(trait, tmp_path / "trait"))
    np.testing.assert_array_equal(summary.context_projection.same, trait.context_projection.same)


def test_fits_use_the_factorized_transport_for_other_people(native) -> None:
    """A study of other people takes the factorized transport, assembled exactly from the stored moments.

    The projection-corrected transport, on request, adds s times the reference's departure from the factorized
    form. (In a cohort this small the LD-driven part of the Gram dwarfs the projection terms, so accuracy is
    checked on the explicit kernels above.)
    """
    from summit.ldscore.generalized_gxe_fit_v1 import (
        assemble_generalized_gxe_normal_equation_batch_v1,
        fit_generalized_gxe_variant_model_v1,
    )

    reference, trait = native["run_r"].artifact, native["trait"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("error", DifferentPersonTransportWarning)
        fit = fit_generalized_gxe_variant_model_v1(reference, trait)
        corrected = fit_generalized_gxe_variant_model_v1(
            reference, trait, different_person_transport="projection_corrected")
        full, deleted = assemble_generalized_gxe_normal_equation_batch_v1(
            reference, trait, deleted_block_sets=((), (reference.block_labels[2],)))
    assert fit.manifest["different_person_transport"] == "factorized"
    assert corrected.manifest["different_person_transport"] == "projection_corrected"
    assert fit.manifest["same_person_transport"] == "projection_moment_difference"
    assert np.all(np.isfinite(fit.raw_coefficients)) and np.all(np.isfinite(fit.raw_standard_errors[:6]))
    assert deleted.different_person_transport == "factorized"
    terms = resolve_different_person_terms(
        reference_n=reference.n_samples, study_n=trait.n_samples,
        reference_projection=reference.context_projection, study_projection=trait.context_projection)
    assert terms.label == "factorized"
    study_same = projection_study_same_person(
        reference.same_person, reference.context_projection, trait.context_projection, annotation_count=2)
    masses = reference.annotation_masses
    scalars = reference.transport_ld_scalars(terms)
    expected = (study_same + np.kron(np.ones((2, 2)), trait.context_projection.cross)
                + different_person_correction(scalars, terms.exposure_difference, masses=masses))
    expected = 0.5 * (expected + expected.T)  # the full system is symmetric
    tolerance = dict(rtol=1e-13, atol=1e-13 * np.abs(expected).max())
    np.testing.assert_allclose(full.transferred_genetic_gram, expected, **tolerance)
    np.testing.assert_allclose(fit.transferred_genetic_gram, expected, **tolerance)
    # The projection-corrected transport adds s times the reference's departure from the factorized form.
    within = resolve_different_person_terms(
        reference_n=reference.n_samples, study_n=trait.n_samples, study_within_reference=True,
        reference_projection=reference.context_projection, study_projection=trait.context_projection)
    exposure_r = projection_exposure(reference.context_projection)
    departure = (reference.genetic_gram - reference.same_person
                 - np.kron(np.ones((2, 2)), reference.context_projection.cross)
                 - different_person_correction(scalars, exposure_r, masses=masses))
    np.testing.assert_allclose(corrected.transferred_genetic_gram - fit.transferred_genetic_gram,
                               within.scale * 0.5 * (departure + departure.T), rtol=1e-10,
                               atol=1e-10 * np.abs(expected).max())
    # The projection share leaves the LD scalars: their intercept numerators lose H_R[0, 0] m M'.
    plain = reference.ld_scalars
    np.testing.assert_allclose(
        scalars.sum(axis=0) * terms.pair_mass,
        plain.sum(axis=0) * reference.n_samples * (reference.n_samples - 1)
        - terms.projection_intercept * np.outer(masses, masses),
        rtol=1e-10, atol=1e-10 * np.abs(plain.sum(axis=0)).max() * reference.n_samples**2)


def test_references_without_projection_moments_fall_back(native) -> None:
    from summit.ldscore.generalized_gxe_fit_v1 import fit_generalized_gxe_variant_model_v1
    from summit.ldscore.generalized_gxe_reference_v1 import derive_generalized_gxe_reference_v1

    reference, trait = native["run_r"].artifact, native["trait"]
    older = derive_generalized_gxe_reference_v1(reference, arrays={
        name: None for name in ("projection_cross_moments", "projection_same_moments", "projection_second_moments")})
    assert older.context_projection is None
    with pytest.warns(DifferentPersonTransportWarning, match="projection"), warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("always", DifferentPersonTransportWarning)
        fit = fit_generalized_gxe_variant_model_v1(older, trait)
    assert fit.manifest["different_person_transport"] == "composition_corrected"
    assert fit.manifest["same_person_transport"] == "fourth_moment_difference"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        same = fit_generalized_gxe_variant_model_v1(
            reference, trait, different_person_transport="composition_corrected",
            same_person_transport="fourth_moment_difference")
    np.testing.assert_array_equal(same.raw_coefficients, fit.raw_coefficients)


def test_in_sample_fits_are_unchanged(native) -> None:
    from summit.ldscore.generalized_gxe_fit_v1 import assemble_generalized_gxe_normal_equations_v1

    reference, trait = native["run_s"].artifact, native["in_sample"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("error", DifferentPersonTransportWarning)
        equations = assemble_generalized_gxe_normal_equations_v1(reference, trait)
    np.testing.assert_array_equal(equations.transferred_genetic_gram, reference.genetic_gram)


def test_chromosome_route_projection_transport() -> None:
    from test_different_person_transport import _design

    from summit.ldscore.generalized_gxe_chromosome import (
        prepare_chromosome_transport,
        transferred_chromosome_equations,
    )

    reference, study, diagonals, phi, rows, moments = _design()
    rng = np.random.default_rng(8)
    n = phi.shape[0]
    fixed_r = np.linalg.qr(np.column_stack([phi, rng.standard_normal((n, 3))]))[0]
    fixed_s = np.linalg.qr(np.column_stack([phi[rows], rng.standard_normal((len(rows), 5))]))[0]
    transport = prepare_chromosome_transport(reference, diagonals, phi, fixed_basis=fixed_r)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DifferentPersonTransportWarning)
        projected = transferred_chromosome_equations(reference, study, **transport.for_study(rows, fixed_s),
                                                     **moments)
        deleted = transferred_chromosome_equations(reference, study, **transport.for_study(rows, fixed_s),
                                                   **moments, deleted_blocks=(1,))
    assert projected.different_person_transport == deleted.different_person_transport == "projection_corrected"
    assert projected.same_person_transport == "own_rows_exact"
    # Without the study's fixed basis the earlier transport is kept exactly.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        older = transferred_chromosome_equations(reference, study, **transport.for_study(rows), **moments)
        plain = prepare_chromosome_transport(reference, diagonals, phi)
        before = transferred_chromosome_equations(reference, study, **plain.for_study(rows), **moments)
    assert older.different_person_transport == "composition_corrected"
    np.testing.assert_array_equal(older.matrix, before.matrix)
    assert not np.allclose(projected.transferred_genetic_gram, older.transferred_genetic_gram)
    # The reference carried to itself is the reference.
    itself = [replace(chunk, cohort_identity="itself") for chunk in reference]
    same = dict(moments, residual_gram=moments["reference_residual_gram"],
                residual_traces=moments["reference_residual_traces"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", DifferentPersonTransportWarning)
        identity = transferred_chromosome_equations(reference, itself, **transport.for_study(np.arange(n), fixed_r),
                                                    **same)
    np.testing.assert_array_equal(identity.transferred_genetic_gram, identity.reference_genetic_gram)
    with pytest.raises(ValueError, match="projection moments"):
        plain.for_study(rows, fixed_s)


def test_older_references_gain_projection_moments_without_genotypes(native) -> None:
    from summit.ldscore.generalized_gxe_reference_v1 import (
        add_reference_projection_moments_v1,
        derive_generalized_gxe_reference_v1,
    )

    reference = native["run_r"].artifact
    older = derive_generalized_gxe_reference_v1(reference, arrays=dict.fromkeys(
        ("projection_cross_moments", "projection_same_moments", "projection_second_moments")))
    basis, fixed = native["basis"][:400], native["fixed_r"]
    added = add_reference_projection_moments_v1(older, basis, fixed)
    assert added.context_projection.agrees_with(reference.context_projection)
    with pytest.raises(ValueError, match="second moments"):
        add_reference_projection_moments_v1(older, native["basis"][400:800], fixed)
