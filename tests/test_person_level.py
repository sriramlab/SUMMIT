"""Person-level covariance of the moments (the N×E standard errors), summit.context.person_level, on synthetic data.

No participant data: every genotype, exposure and phenotype here is simulated.
"""
from __future__ import annotations

from dataclasses import replace
import warnings

import numpy as np
import pytest

from summit.context import person_level
from summit.context.person_level import PersonLevelMoments, PersonLevelUnavailableWarning
from summit.ldscore.generalized_gxe_trait_summary import (
    aggregate_generalized_gxe_trait_statistics,
    generalized_gxe_per_variant_trait_statistics,
    load_generalized_gxe_trait_summary,
    reaggregate_generalized_gxe_trait_summary,
    stream_generalized_gxe_per_variant_trait_statistics_from_bed,
    write_generalized_gxe_trait_summary,
)


def _study(rng, n=60, m=40, traits=2):
    genotype = rng.normal(size=(n, m))
    fixed, _ = np.linalg.qr(np.column_stack([np.ones(n), rng.normal(size=(n, 2))]), mode="reduced")
    e = rng.gamma(2.0, 1.0, size=n)
    e = (e - e.mean()) / e.std()
    basis = np.column_stack([np.ones(n), e])
    residual = np.column_stack([np.ones(n), e, e * e])
    phenotypes = rng.normal(size=(n, traits)) * (1.0 + 0.4 * np.abs(e))[:, None]
    return genotype, fixed, basis, residual, phenotypes


def _explicit_kernel(genotype, basis, weights, entry, mass):
    """A_c of the module docstring, built from the genotype matrix."""
    k, q, r = entry.annotation_index, entry.q, entry.r
    left = basis[:, q, None] * genotype
    right = basis[:, r, None] * genotype
    core = (left * weights[:, k]) @ right.T
    return 0.5 * float(entry.kernel_factor) * (core + core.T) / mass[k]


def test_aggregates_match_explicit_kernels() -> None:
    rng = np.random.default_rng(20261219)
    genotype, fixed, basis, residual, phenotypes = _study(rng)
    weights = rng.uniform(0.2, 1.0, size=(genotype.shape[1], 2))
    statistics = generalized_gxe_per_variant_trait_statistics(
        genotype=genotype, basis=basis, fixed_basis=fixed, phenotypes=phenotypes,
        residual_basis=residual, person_level_annotations=weights)
    summary = aggregate_generalized_gxe_trait_statistics(
        statistics, annotations=weights, annotation_names=("a", "b"),
        variant_group_ids=np.arange(genotype.shape[1]) % 4, group_labels=("g0", "g1", "g2", "g3"),
        trait_ids=("t0", "t1"), residual_names=("const", "e", "e2"), n_samples=genotype.shape[0])
    assert summary.person_level is statistics.person_level
    y = statistics.normalized_phenotypes
    mass = weights.sum(axis=0)
    f = np.column_stack([residual, np.ones(len(y))])
    eps = y * y - f @ np.linalg.lstsq(f, y * y, rcond=None)[0]
    for t in range(y.shape[1]):
        np.testing.assert_allclose(summary.person_level.s_ff[t], (f * eps[:, t, None] ** 2).T @ f, rtol=1e-11)
        np.testing.assert_allclose(summary.person_level.w_fh[t],
                                   (f * (eps[:, t] * y[:, t] ** 2)[:, None]).T @ residual, rtol=1e-11, atol=1e-11)
        for entry in summary.component_index.entries:
            ay = _explicit_kernel(genotype, basis, weights, entry, mass) @ y[:, t]
            # the kernel is the one whose quadratic form is the fit's moment
            np.testing.assert_allclose(y[:, t] @ ay, summary.genetic_rhs[entry.index, t], rtol=1e-11)
            np.testing.assert_allclose(summary.person_level.y_fc[t, :, entry.index],
                                       f.T @ (eps[:, t] * y[:, t] * ay), rtol=1e-10, atol=1e-12)


def test_other_annotations_drop_the_aggregates_and_the_file_keeps_them(tmp_path) -> None:
    rng = np.random.default_rng(3)
    genotype, fixed, basis, residual, phenotypes = _study(rng, traits=1)
    weights = np.ones((genotype.shape[1], 1))
    statistics = generalized_gxe_per_variant_trait_statistics(
        genotype=genotype, basis=basis, fixed_basis=fixed, phenotypes=phenotypes,
        residual_basis=residual, person_level_annotations=weights)
    common = dict(variant_group_ids=np.arange(genotype.shape[1]) % 3, group_labels=("g0", "g1", "g2"),
                  trait_ids=("t0",), residual_names=("const", "e", "e2"), n_samples=genotype.shape[0])
    summary = aggregate_generalized_gxe_trait_statistics(
        statistics, annotations=weights, annotation_names=("all",), retain_per_variant=True, **common)
    path = write_generalized_gxe_trait_summary(summary, tmp_path / "trait.npz")
    loaded = load_generalized_gxe_trait_summary(path)
    for name in ("s_ff", "y_fc", "w_fh"):
        np.testing.assert_array_equal(getattr(loaded.person_level, name), getattr(summary.person_level, name))
    assert loaded.person_level_annotations == summary.person_level_annotations
    same = reaggregate_generalized_gxe_trait_summary(
        loaded, annotations=weights, annotation_names=("all",), **{k: common[k] for k in (
            "variant_group_ids", "group_labels")})
    assert same.person_level is not None
    other = reaggregate_generalized_gxe_trait_summary(
        loaded, annotations=np.column_stack([weights, rng.uniform(size=weights.shape)]),
        annotation_names=("all", "x"), **{k: common[k] for k in ("variant_group_ids", "group_labels")})
    assert other.person_level is None
    # a summary without the aggregates writes the earlier file exactly
    plain = replace(summary, person_level=None, person_level_annotations=None)
    plain_path = write_generalized_gxe_trait_summary(plain, tmp_path / "plain.npz")
    with np.load(plain_path) as archive:
        assert not any(name.startswith("person_level") for name in archive.files)
        assert "person_level" not in str(archive["metadata_json"])


def test_stream_matches_the_dense_statistics(tmp_path) -> None:
    from gwas_helpers import write_bed

    rng = np.random.default_rng(17)
    n, m = 50, 37
    counts = rng.binomial(2, rng.uniform(0.1, 0.5, size=m), size=(n, m)).astype(float)
    counts[:, 0] = np.r_[np.zeros(n - 2), [1.0, 2.0]]
    write_bed(tmp_path / "toy", counts)
    mean = counts.mean(axis=0)
    inverse = 1.0 / counts.std(axis=0)
    genotype = (counts - mean) * inverse
    _, fixed, basis, residual, phenotypes = _study(rng, n=n, m=m)
    weights = rng.uniform(0.1, 1.0, size=(m, 2))
    dense = generalized_gxe_per_variant_trait_statistics(
        genotype=genotype, basis=basis, fixed_basis=fixed, phenotypes=phenotypes,
        residual_basis=residual, person_level_annotations=weights)
    common = dict(bed_path=tmp_path / "toy.bed", raw_sample_count=n, variant_count=m,
                  sample_indices=np.arange(n), affine_mean=mean, affine_inverse_scale=inverse, basis=basis,
                  fixed_basis=fixed, phenotypes=phenotypes, residual_basis=residual, variant_block_width=8)
    streamed, report = stream_generalized_gxe_per_variant_trait_statistics_from_bed(
        **common, person_level_annotations=weights)
    assert report["person_level_columns"] == 2 * 2 * 2 and "person_level_seconds" in report
    for name in ("s_ff", "y_fc", "w_fh"):
        np.testing.assert_allclose(getattr(streamed.person_level, name), getattr(dense.person_level, name),
                                   rtol=1e-10, atol=1e-10)
    assert streamed.person_level_annotations == dense.person_level_annotations
    plain, plain_report = stream_generalized_gxe_per_variant_trait_statistics_from_bed(**common)
    assert plain.person_level is None and "person_level_columns" not in plain_report
    assert "person_level_seconds" not in plain_report
    for name in ("scores", "information", "residual_information"):
        np.testing.assert_array_equal(getattr(plain, name), getattr(streamed, name))
    for name in ("residual_gram", "residual_gram_same_person"):
        np.testing.assert_allclose(getattr(streamed, name), getattr(dense, name), rtol=1e-12, atol=1e-12)


def test_covariance_term_matches_the_direct_sandwich() -> None:
    """The fit-side algebra (gamma, lift, delta map) against the direct per-person sandwich it compresses."""
    rng = np.random.default_rng(8)
    n, m = 300, 120
    genotype = rng.normal(size=(n, m))
    fixed, _ = np.linalg.qr(np.ones((n, 1)), mode="reduced")
    e = rng.gamma(2.0, 1.0, size=n)
    e = (e - e.mean()) / e.std()
    basis = np.column_stack([np.ones(n), e])
    residual = np.column_stack([np.ones(n), e, e * e])
    weights = np.ones((m, 1))
    phenotypes = rng.normal(size=(n, 1)) * (1.0 + 0.5 * np.abs(e))[:, None]
    statistics = generalized_gxe_per_variant_trait_statistics(
        genotype=genotype, basis=basis, fixed_basis=fixed, phenotypes=phenotypes,
        residual_basis=residual, person_level_annotations=weights)
    summary = aggregate_generalized_gxe_trait_statistics(
        statistics, annotations=weights, annotation_names=("all",), variant_group_ids=np.arange(m) % 4,
        group_labels=("g0", "g1", "g2", "g3"), trait_ids=("t",), residual_names=("c", "e", "e2"), n_samples=n)
    c = len(summary.component_index)
    y = statistics.normalized_phenotypes[:, 0]
    kernels = [_explicit_kernel(genotype, basis, weights, entry, np.array([float(m)]))
               for entry in summary.component_index.entries]
    # a normal matrix from the explicit kernels (projection by the intercept only)
    proj = np.eye(n) - np.full((n, n), 1.0 / n)
    mats = [proj @ k @ proj for k in kernels] + [proj @ np.diag(residual[:, h]) @ proj for h in range(3)]
    a = np.array([[np.sum(x * z) for z in mats] for x in mats])
    b = np.array([y @ x @ y for x in mats])
    theta = np.linalg.solve(a, b)
    r = n - 1
    cov, diagnostics = person_level.covariance(a, theta, r, c, *summary.person_level.trait(0))
    # direct: psi_d and psi_o per person, then J S J'
    gamma = np.linalg.solve(a[c:, c:], a[c:, :c])
    m_diag = np.vstack([(residual @ gamma).T, residual.T, np.ones((1, n))])          # (c + 3 + 1) x n
    f = np.column_stack([residual, np.ones(n)])
    eps = y * y - f @ np.linalg.lstsq(f, y * y, rcond=None)[0]
    psi_d = m_diag * eps
    psi_o = np.zeros_like(psi_d)
    for index, k in enumerate(kernels):
        psi_o[index] = 2.0 * y * (k @ y - m_diag[index] * y)
    s = psi_d @ psi_d.T + psi_d @ psi_o.T + psi_o @ psi_d.T
    j = np.column_stack([np.linalg.inv(a), -theta / r])
    np.testing.assert_allclose(cov, j @ s @ j.T, rtol=1e-9, atol=1e-12 * np.max(np.abs(cov)))
    assert diagnostics["diagonal_functions"] == 4
    # The same-person variances (for the normalization term's floor) stay out of the manifest record.
    jd = j @ np.vstack([psi_d, np.zeros((0, n))])
    np.testing.assert_allclose(diagnostics["same_person_variances"], np.sum(jd * jd, axis=1), rtol=1e-9,
                               atol=1e-12 * np.max(np.abs(cov)))
    entry = person_level.record("auto", "applied", diagnostics)
    assert "same_person_variances" not in entry["diagnostics"] and entry["diagnostics"]["diagonal_functions"] == 4


def test_constant_residual_columns() -> None:
    rng = np.random.default_rng(1)
    n = 80
    fixed, _ = np.linalg.qr(np.column_stack([np.ones(n), rng.normal(size=n)]), mode="reduced")
    proj = np.eye(n) - fixed @ fixed.T
    e = rng.normal(size=n)
    d = np.column_stack([np.full(n, 2.0), e, e * e])
    mats = [proj @ np.diag(d[:, h]) @ proj for h in range(3)]
    traces = np.array([np.trace(x) for x in mats])
    gram = np.array([[np.sum(x * z) for z in mats] for x in mats])
    np.testing.assert_array_equal(person_level.constant_residual_columns(traces, gram, n - 2), [True, False, False])


def _synthetic_fit_pair(monkeypatch):
    from test_generalized_gxe_fit_v1 import _synthetic_pair

    return _synthetic_pair(monkeypatch)


def _with_moments(trait, rng):
    t, h, c = trait.n_traits, len(trait.residual_names), len(trait.component_index)
    f = h + 1
    s = rng.normal(size=(t, f, f))
    s = np.einsum("tab,tcb->tac", s, s) + f * np.eye(f)
    moments = PersonLevelMoments(s, 0.1 * rng.normal(size=(t, f, c)), 0.1 * rng.normal(size=(t, f, h)))
    return replace(trait, person_level=moments, person_level_annotations="0" * 64)


def test_variant_fit_adds_the_person_level_term(monkeypatch) -> None:
    from summit.ldscore.generalized_gxe_fit_v1 import fit_generalized_gxe_variant_model_v1

    reference, trait = _synthetic_fit_pair(monkeypatch)
    rng = np.random.default_rng(4)
    with_moments = _with_moments(trait, rng)
    fit = fit_generalized_gxe_variant_model_v1(reference, with_moments, standard_errors="jackknife")
    c = len(reference.component_index)
    expected, _ = person_level.covariance(fit.normal_matrix, fit.raw_coefficients, trait.residual_rank, c,
                                          *with_moments.person_level.trait(0))
    np.testing.assert_allclose(fit.raw_person_level_covariance, expected, rtol=1e-13, atol=1e-300)
    np.testing.assert_allclose(fit.raw_covariance, fit.raw_jackknife_covariance + expected, rtol=1e-13)
    record = fit.manifest["uncertainty"]["person_level"]
    assert record["status"] == "applied" and record["method"] == person_level.METHOD
    assert fit.manifest["uncertainty"]["covariance"].endswith("+ raw_person_level_covariance")

    with warnings.catch_warnings():
        warnings.simplefilter("error", PersonLevelUnavailableWarning)
        off = fit_generalized_gxe_variant_model_v1(reference, with_moments, standard_errors="jackknife",
                                                   person_level="off")
    constant = person_level.constant_residual_columns(trait.residual_traces, trait.residual_gram,
                                                       trait.residual_rank)
    nxe = c + np.flatnonzero(~constant)
    assert nxe.size and np.all(np.isnan(off.raw_standard_errors[nxe]))
    keep = np.setdiff1d(np.arange(off.raw_standard_errors.size), nxe)
    np.testing.assert_array_equal(off.raw_standard_errors[keep],
                                  np.sqrt(np.maximum(np.diag(off.raw_jackknife_covariance), 0.0))[keep])
    np.testing.assert_array_equal(off.raw_person_level_covariance, 0.0)
    np.testing.assert_array_equal(off.raw_coefficients, fit.raw_coefficients)
    assert off.manifest["uncertainty"]["person_level"]["status"] == "not_requested"

    with pytest.warns(PersonLevelUnavailableWarning):
        auto = fit_generalized_gxe_variant_model_v1(reference, trait, standard_errors="jackknife")
    assert auto.manifest["uncertainty"]["person_level"]["status"] == "not_available"
    np.testing.assert_array_equal(auto.raw_standard_errors, off.raw_standard_errors)
    with pytest.raises(ValueError, match="person-level aggregates"):
        fit_generalized_gxe_variant_model_v1(reference, trait, person_level="on")


def test_model_file_carries_the_person_level_term(monkeypatch, tmp_path) -> None:
    from summit.context.model import gxe_model
    from summit.core.model import read_model, write_model
    from summit.ldscore.generalized_gxe_fit_v1 import fit_generalized_gxe_variant_model_v1

    reference, trait = _synthetic_fit_pair(monkeypatch)
    with_moments = _with_moments(trait, np.random.default_rng(5))
    fit = fit_generalized_gxe_variant_model_v1(reference, with_moments, standard_errors="jackknife")
    model = gxe_model(fit, reference=reference, trait=with_moments)
    np.testing.assert_array_equal(model.added["person_level"], fit.raw_person_level_covariance)
    path = write_model(tmp_path / "fit", model)
    back = read_model(path)
    assert back.header["schema"] == 2
    np.testing.assert_allclose(back.covariance(), back.jackknife().covariance + fit.raw_person_level_covariance)
    with pytest.warns(PersonLevelUnavailableWarning):
        plain = fit_generalized_gxe_variant_model_v1(reference, trait, standard_errors="jackknife")
    plain_model = gxe_model(plain, reference=reference, trait=trait)
    assert "person_level" not in plain_model.added
    assert any("person-level term was not applied" in x for x in plain_model.notes)
    assert read_model(write_model(tmp_path / "plain", plain_model)).header["schema"] == 1
