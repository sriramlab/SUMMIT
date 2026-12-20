"""Between-block signal term of the classic one-context G×E fit (summit fit gxe): the closed form, the default fit,
the option to leave it out, the fit JSON and the model file.

Synthetic data only (genotypes, contexts and traits are simulated)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from summit.core.jackknife import delete_one


@pytest.fixture
def restored_environment():
    """The CLI writes its thread settings (OMP_THREAD_LIMIT and others) into os.environ; put them back so later
    tests in the same process, and the subprocesses they start, see the environment they started with."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def test_classic_term_matches_closed_form() -> None:
    from summit.inference.gxe import GxENormalEquations, _classic_crossblock_covariance

    rng = np.random.default_rng(5)
    k, nblock, n = 2, 6, 500
    e = rng.gamma(2.0, size=n)
    e -= e.mean()
    s2, s4 = float(np.sum(e ** 2)), float(np.sum(e ** 4))
    moments = {"n_samples": n, "residual_rank": n - 3, "sum": float(np.sum(e)), "sum_squares": s2,
               "sum_fourth_powers": s4}
    raw = rng.uniform(0.5, 1.5, size=(nblock, k, k))
    scalars = 0.5 * (raw + np.swapaxes(raw, 1, 2)) * 1e-3
    masses = np.array([300.0, 120.0])
    prepared = SimpleNamespace(population_ld_scalars=scalars, annotation_masses=masses, annotation_names=("a", "b"),
                               payload={"feature_convention": "standardized_projected"})
    p = 2 * k + 2
    root = rng.normal(size=(p, p))
    matrix = root @ root.T + p * np.eye(p)
    equations = GxENormalEquations(component_names=("G:a", "G:b", "GxE:a", "GxE:b", "NxE", "residual"),
                                   matrix=matrix, rhs=np.zeros(p), traces=np.ones(p))
    theta = np.array([0.2, 0.1, 0.05, 0.02, 0.1, 0.5])
    added, diagnostics = _classic_crossblock_covariance(prepared, equations, theta, moments, n)
    assert isinstance(diagnostics, dict)
    # closed form: abar_x = (n - 1) ell_x / (M M'); C = 4 sum_{x != y} abar_x abar_y sum_i w w, with
    # w_G(i) = sigma2_G and w_GxE(i) = sigma2_GxE e_i^2 for the centered environment
    abar = (n - 1.0) * scalars / np.outer(masses, masses)[None]
    total = abar.sum(axis=0)
    g = np.einsum("ab,cd->abcd", total, total) - np.einsum("xab,xcd->abcd", abar, abar)
    sg, sw = theta[:k], theta[k:2 * k]
    m2 = s2 / n
    c = np.zeros((2 * k, 2 * k))
    c[:k, :k] = 4.0 * np.einsum("abcd,b,d->ac", g, sg, sg) * n
    c[:k, k:] = 4.0 * np.einsum("abcd,b,d->ac", g, sg, sw) * s2 / m2
    c[k:, :k] = c[:k, k:].T
    c[k:, k:] = 4.0 * np.einsum("abcd,b,d->ac", g, sw, sw) * s4 / m2 ** 2
    inverse = np.linalg.inv(matrix)[:, :2 * k]
    expected = nblock / (nblock - 1.0) * inverse @ c @ inverse.T
    np.testing.assert_allclose(added, expected, rtol=1e-10, atol=1e-16)
    # unavailable inputs give no term and a reason
    missing = SimpleNamespace(**{**prepared.__dict__, "population_ld_scalars": None})
    assert _classic_crossblock_covariance(missing, equations, theta, moments, n) == \
        (None, "reference_without_block_ld_scalars")
    assert _classic_crossblock_covariance(prepared, equations, theta, None, n)[0] is None


def test_fit_adds_the_between_block_term_by_default(tmp_path, monkeypatch, restored_environment):
    from test_person_level_classic import _score
    from summit.inference.gxe import fit_from_files
    from summit.inference.model_file import gxe_fit_model, model_from_gxe_fit_json

    cli, run, reference, scores = _score(tmp_path, monkeypatch)
    files = (f"{scores}.Y1.gxe.moments.json", f"{scores}.Y1.gxe.gwas.tsv.gz", f"{scores}.Y1.gxe.gwis.tsv.gz")
    options = dict(njack=3, allow_ill_conditioned=True, max_condition=1e16)
    fit, equations = fit_from_files(reference, *files, **options)
    assert fit.crossblock["status"] == "applied" and fit.person_level["status"] == "applied"
    p = len(fit.coefficients)
    sizes = np.asarray(fit.jackknife_block_sizes, dtype=np.float64)
    jk_coef = np.diag(delete_one(fit.coefficients, fit.jackknife_coefficients, sizes).covariance)
    jk_prop = np.diag(delete_one(fit.proportions, fit.jackknife_proportions, sizes).covariance)
    between, person = np.diag(fit.crossblock_covariance), np.diag(fit.person_level_covariance)
    assert np.all(between[:2] > 0.0)
    np.testing.assert_allclose(fit.coefficient_standard_errors ** 2, jk_coef + person[:p] + between[:p], rtol=1e-10)
    np.testing.assert_allclose(fit.proportion_standard_errors ** 2, jk_prop + person[p:] + between[p:], rtol=1e-10)
    # the N×E and residual moments are not deleted, so their rows carry the term only through the normal matrix
    left_out, _ = fit_from_files(reference, *files, crossblock="off", **options)
    assert left_out.crossblock["status"] == "not_requested" and left_out.crossblock_covariance is None
    np.testing.assert_array_equal(left_out.coefficients, fit.coefficients)
    without = jk_coef + person[:p]           # negative in this tiny example for one row, whose SE is then blank
    np.testing.assert_allclose(left_out.coefficient_standard_errors ** 2, np.where(without >= 0, without, np.nan),
                               rtol=1e-10)
    with pytest.raises(ValueError, match="crossblock"):
        fit_from_files(reference, *files, crossblock="sometimes", **options)
    # the model file reproduces the standard errors with the term added
    model = gxe_fit_model(fit)
    assert set(model.added) == {"crossblock", "person_level"}
    # the CLI records it, and --gxe-crossblock-se off leaves it out
    for flag, status in (("auto", "applied"), ("off", "not_requested")):
        out = tmp_path / f"fit_{flag}"
        run(monkeypatch, cli, "--gxe-fit", reference, "--gxe-gwas", files[1], "--gwis", files[2], "--gxe-moments",
            files[0], "--gxe-max-condition", "1e16", "--allow-ill-conditioned-gxe", "--njack", "3",
            "--gxe-crossblock-se", flag, "--out", out)
        payload = json.loads(Path(f"{out}.gxe.fit.json").read_text())
        assert payload["crossblock"]["status"] == status
        assert ("crossblock_covariance" in payload) == (status == "applied")
    reread = model_from_gxe_fit_json(tmp_path / "fit_auto.gxe.fit.json")
    assert "crossblock" in reread.added
