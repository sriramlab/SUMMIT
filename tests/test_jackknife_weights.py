"""Jackknife blocks of unequal size are weighted by their SNPs (the delete-m_j jackknife), across SUMMIT's fits."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from summit.core.jackknife import delete_one, delete_one_covariance, delete_one_se, unequal


def test_unequal_blocks_are_those_differing_by_more_than_one_snp():
    assert not unequal(None)
    assert not unequal([5, 6, 6, 5])
    assert unequal([0, 7, 7])                          # the weighted formula leaves the empty block out
    assert unequal([5, 7])
    assert unequal([36021, 6793])


def test_weighted_covariance_matches_delete_one_and_reduces_to_the_equal_formula():
    rng = np.random.default_rng(1)
    full = rng.normal(size=3)
    reps = full + 0.1 * rng.normal(size=(9, 3))
    sizes = rng.integers(10, 400, 9)
    np.testing.assert_allclose(delete_one_covariance(full, reps, sizes), delete_one(full, reps, sizes).covariance,
                               rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(np.sqrt(np.diag(delete_one_covariance(full, reps, sizes))),
                               delete_one_se(full, reps, sizes), rtol=1e-12)
    centred = reps - reps.mean(axis=0)
    np.testing.assert_allclose(delete_one_covariance(full, reps, np.full(9, 50)), 8 / 9 * centred.T @ centred,
                               rtol=1e-10, atol=1e-15)
    reps[2, 1] = np.nan                                 # an invalid deletion is not silently dropped
    covariance = delete_one_covariance(full, reps, sizes)
    assert np.isnan(covariance[1, 1]) and np.isfinite(covariance[0, 0])


def _chromosome_fit(counts):
    from test_different_person_transport import _design

    from summit.ldscore.generalized_gxe_chromosome import (
        fit_transferred_chromosome_models,
        prepare_chromosome_transport,
    )
    reference, study, diagonals, phi, rows, moments = _design()
    if counts is not None:
        reference = [replace(x, block_variant_counts=np.asarray(c)) for x, c in zip(reference, counts)]
        study = [replace(x, block_variant_counts=np.asarray(c)) for x, c in zip(study, counts)]
    transport = prepare_chromosome_transport(reference, diagonals, phi)
    restricted = None
    return reference, fit_transferred_chromosome_models(
        reference, study, transport=transport, study_rows=rows, standard_errors="jackknife", **moments,
        models=restricted)


def test_chromosome_transferred_fit_weights_blocks_by_their_variants(tmp_path):
    from summit.ldscore.generalized_gxe_chromosome import (
        chromosome_paired_contrast,
        load_chromosome_moments,
        write_chromosome_moments,
    )
    counts = ([30, 120, 55], [12, 200])
    reference, fits = _chromosome_fit(counts)
    fit = fits["full"]
    sizes = np.concatenate(counts)
    assert np.array_equal(fit.block_sizes, sizes)
    np.testing.assert_allclose(fit.jackknife_covariance,
                               delete_one(fit.coefficients, fit.loo_coefficients, sizes).covariance,
                               rtol=1e-10, atol=1e-14)
    amplification = lambda om: om.sum(axis=0)[0, 1] / om.sum(axis=0)[0, 0]
    derived = fit.derived(amplification)
    values = np.array([amplification(o) for o in _omegas(fit, fit.loo_coefficients)])
    expected = delete_one_se(np.float64(derived["estimate"]), values, sizes) ** 2
    assert derived["jackknife_variance"] == pytest.approx(float(expected), rel=1e-10)
    contrast = chromosome_paired_contrast(fit, amplification, fit, lambda om: 0.5 * amplification(om))
    assert contrast["jackknife_variance"] == pytest.approx(0.25 * float(expected), rel=1e-8)
    # equal counts keep the equal-weight formula bit for bit, as do moments written before the counts existed
    _, equal = _chromosome_fit(([7, 7, 7], [7, 7]))
    _, older = _chromosome_fit(None)
    assert older["full"].block_sizes is None
    np.testing.assert_array_equal(equal["full"].jackknife_covariance, older["full"].jackknife_covariance)
    centred = older["full"].loo_coefficients - older["full"].loo_coefficients.mean(axis=0)
    b = len(centred)
    np.testing.assert_allclose(older["full"].jackknife_covariance, (b - 1) / b * centred.T @ centred, rtol=1e-12,
                               atol=1e-300)
    # the counts survive the artifact
    write_chromosome_moments(tmp_path / "c1.npz", reference[0], provenance={"fixture": "weights"})
    back, _ = load_chromosome_moments(tmp_path / "c1.npz")
    assert np.array_equal(back.block_variant_counts, counts[0])


def _omegas(fit, rows):
    from summit.context.oracle import coefficients_to_omegas
    c = len(fit.component_index)
    return [coefficients_to_omegas(r[:c], fit.component_index) for r in rows]


def test_classic_gxe_fit_weights_blocks_and_records_their_sizes(tmp_path, monkeypatch):
    from test_model_adapters import _gxe_cli_inputs

    from summit.core.model import read_model

    cli, run, reference, scores = _gxe_cli_inputs(tmp_path, monkeypatch)
    run(monkeypatch, cli, "--gxe-fit", reference, "--gxe-gwas", f"{scores}.Y1.gxe.gwas.tsv.gz", "--gwis",
        f"{scores}.Y1.gxe.gwis.tsv.gz", "--gxe-moments", f"{scores}.Y1.gxe.moments.json", "--gxe-max-condition",
        "1e16", "--allow-ill-conditioned-gxe", "--njack", "3", "--write-model", "--out", tmp_path / "fit")
    payload = json.loads((tmp_path / "fit.gxe.fit.json").read_text())
    sizes = np.asarray(payload["jackknife_block_sizes"], dtype=float)
    assert payload["jackknife_weights"] == "snp_count" and sizes.tolist() == [5, 6, 6] and unequal(sizes) is False
    k = len(payload["component_names"])
    # the person-level term of the N×E SEs and the between-block term add to the weighted jackknife (blank where the
    # sum is negative)
    person = np.diag(np.asarray(payload["person_level_covariance"], dtype=float))
    assert payload["crossblock"]["status"] == "applied"
    person = person + np.diag(np.asarray(payload["crossblock_covariance"], dtype=float))
    for kind, values, part in (("coefficient", "coefficients", slice(0, k)), ("proportion", "proportions",
                                                                              slice(k, 2 * k))):
        full = np.asarray(payload[values], dtype=float)
        reps = np.asarray(payload[f"jackknife_{values}"], dtype=float)
        variance = np.diag(delete_one(full, reps, sizes).covariance) + person[part]
        reported = np.array([np.nan if x is None else x for x in payload[f"{kind}_standard_errors"]])
        np.testing.assert_array_equal(np.isnan(reported), variance < 0)
        np.testing.assert_allclose(reported[variance >= 0], np.sqrt(variance[variance >= 0]), rtol=1e-12)
    model = read_model(tmp_path / "fit.model.npz")
    reported = np.array([np.nan if x is None else x for x in payload["coefficient_standard_errors"]])
    given = np.isfinite(reported)
    np.testing.assert_allclose(model.standard_errors()[:k][given], reported[given], rtol=1e-12)
    np.testing.assert_allclose(model.block_weights, sizes / sizes.sum(), rtol=1e-12)


def test_a_block_without_weighted_variants_leaves_the_jackknife():
    """Its deletion deletes nothing: every fit then has the standard errors of the other blocks."""
    from summit.context.annotations import _jackknife_covariance
    from summit.core.jackknife import weighted_block_sizes

    weights = np.array([[1.0, 0.0], [0.0, 0.5], [0.0, 0.0], [0.0, 0.0], [2.0, 1.0], [1.0, 1.0]])
    np.testing.assert_array_equal(weighted_block_sizes(weights, np.array([0, 0, 1, 1, 2, 2]), 3), [2, 0, 2])
    with pytest.raises(ValueError, match="two blocks"):
        weighted_block_sizes(weights, np.array([0, 0, 1, 1, 0, 0]), 2)
    rng = np.random.default_rng(4)
    full = rng.normal(size=2)
    reps = full + 0.1 * rng.normal(size=(6, 2))
    whole = _jackknife_covariance(np.insert(reps, 3, full, axis=0), full, np.array([5, 5, 5, 0, 5, 5, 5]))
    np.testing.assert_allclose(whole, _jackknife_covariance(reps, full, np.full(6, 5)), rtol=1e-10)

    counts = ([30, 0, 55], [12, 200])
    fit = _chromosome_fit(counts)[1]["full"]
    keep = np.concatenate(counts) > 0
    np.testing.assert_allclose(
        fit.jackknife_covariance,
        delete_one(fit.coefficients, fit.loo_coefficients[keep], np.concatenate(counts)[keep]).covariance,
        rtol=1e-10, atol=1e-14)
