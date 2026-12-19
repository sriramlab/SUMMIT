"""N×E standard errors of the classic one-context G×E fit (summit sumstats gxe / summit fit gxe): the person-level
moments the scorer writes, both scoring backends, the fit's use of them and the option to leave them out.

Synthetic data only (genotypes, contexts and traits are simulated)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from summit.context import person_level


def test_classic_moments_match_explicit_kernels() -> None:
    from summit.ldscore.gxe_score import _person_level_blocks, _person_level_phenotypes

    rng = np.random.default_rng(31)
    n, m, k, t = 80, 25, 2, 2
    covariate = rng.normal(size=n)
    basis = np.column_stack([np.full(n, 1 / np.sqrt(n)), covariate])
    basis, _ = np.linalg.qr(basis)
    fixed = basis[:, 1:]
    proj = np.eye(n) - basis @ basis.T
    r = n - 2
    e = rng.gamma(2.0, size=n)
    genotype = rng.normal(size=(n, m))
    x = proj @ genotype
    w = proj @ (genotype * e[:, None])
    x *= np.sqrt(r / np.sum(x * x, axis=0))
    w *= np.sqrt(r / np.sum(w * w, axis=0))
    y = proj @ (rng.normal(size=(n, t)) * (1 + 0.5 * e)[:, None])
    y *= np.sqrt(r / np.sum(y * y, axis=0))
    weighted, s_ff, w_fh = _person_level_phenotypes(y, e, fixed)
    scored = np.column_stack([y, weighted])
    score_x, score_w = x.T @ scored / np.sqrt(r), w.T @ scored / np.sqrt(r)
    annotations = rng.uniform(0.1, 1.0, size=(m, k))
    reference = SimpleNamespace(payload={"annotation_names": ["a", "b"]},
                                diagonal=pd.DataFrame({f"ANNOT_{j}": annotations[:, j] for j in range(k)}))
    blocks = _person_level_blocks(reference, score_x[:, :t], score_w[:, :t], score_x[:, t:], score_w[:, t:],
                                  s_ff, w_fh, r)
    masses = annotations.sum(axis=0)
    kernels = [(x * annotations[:, j]) @ x.T / masses[j] for j in range(k)]
    kernels += [(w * annotations[:, j]) @ w.T / masses[j] for j in range(k)]
    f = np.column_stack([e * e, np.ones(n), np.ones(n)])
    for index in range(t):
        yi = y[:, index]
        eps = yi * yi - f @ np.linalg.lstsq(f, yi * yi, rcond=None)[0]
        block = blocks[index]
        assert block["components"] == ["G:a", "G:b", "GxE:a", "GxE:b"]
        expected = np.array([[f[:, h] @ (eps * yi * (kern @ yi)) for kern in kernels] for h in range(3)])
        np.testing.assert_allclose(block["y_fc"], expected, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(block["s_ff"], (f * eps[:, None] ** 2).T @ f, rtol=1e-11)
        np.testing.assert_allclose(block["w_fh"], (f * (eps * yi * yi)[:, None]).T @ f[:, :2], rtol=1e-11)


def _score(tmp_path, monkeypatch, *, python_backend=False, extra=()):
    from test_gxe_cli_workflow import _inputs, _run
    from summit import cli
    from summit.ldscore import gxe_score

    monkeypatch.setattr(cli, "apply_env", lambda _: None)
    monkeypatch.setattr(cli, "_make_low_level_env", lambda _: {})
    if python_backend:
        monkeypatch.setattr(gxe_score, "_direct_native_score_module", lambda reference: None)
    genotype, environment, covariates, phenotypes = _inputs(tmp_path)
    reference = tmp_path / "reference"
    if not Path(f"{reference}.gxe.ref.json").exists():
        _run(monkeypatch, cli, "--geno", genotype, "--env", environment, "--covar", covariates,
             "--gxe-kernel-mode", "standardized_projected", "--gxe-genotype-scale", "sample", "--rand-dist",
             "rademacher", "--dtype", "float64", "--block-size", "17", "--num-threads", "1", "--memory-gib", "0.01",
             "--nvecs", "100", "--seed", "81", "--out", reference)
    scores = tmp_path / ("scores_py" if python_backend else "scores") if not extra else tmp_path / "scores_off"
    _run(monkeypatch, cli, "--gxe-score-reference", f"{reference}.gxe.ref.json", "--geno", genotype, "--env",
         environment, "--covar", covariates, "--gxe-pheno", phenotypes, "--gxe-pheno-cols", "Y1,Y2", "--block-size",
         "17", "--num-threads", "1", *extra, "--out", scores)
    return cli, _run, Path(f"{reference}.gxe.ref.json"), scores


def test_both_backends_write_the_same_person_level_moments(tmp_path, monkeypatch):
    _, _, _, native = _score(tmp_path, monkeypatch)
    _, _, _, python = _score(tmp_path, monkeypatch, python_backend=True)
    for trait in ("Y1", "Y2"):
        a = json.loads(Path(f"{native}.{trait}.gxe.moments.json").read_text())
        b = json.loads(Path(f"{python}.{trait}.gxe.moments.json").read_text())
        assert a["person_level"]["method"] == person_level.METHOD
        for key in ("s_ff", "y_fc", "w_fh"):
            np.testing.assert_allclose(a["person_level"][key], b["person_level"][key], rtol=1e-9, atol=1e-10)
        for suffix in ("gwas", "gwis"):
            sa = pd.read_csv(f"{native}.{trait}.gxe.{suffix}.tsv.gz", sep="\t")["SCORE"].to_numpy()
            sb = pd.read_csv(f"{python}.{trait}.gxe.{suffix}.tsv.gz", sep="\t")["SCORE"].to_numpy()
            np.testing.assert_allclose(sa, sb, rtol=1e-9, atol=1e-12)


def test_fit_adds_the_term_and_leaves_nxe_blank_without_it(tmp_path, monkeypatch):
    from summit.inference.gxe import fit_from_files

    cli, run, reference, scores = _score(tmp_path, monkeypatch)
    _, _, _, plain = _score(tmp_path, monkeypatch, extra=("--gxe-nxe-se", "off"))
    on = json.loads(Path(f"{scores}.Y1.gxe.moments.json").read_text())
    off = json.loads(Path(f"{plain}.Y1.gxe.moments.json").read_text())
    assert "person_level" in on and "person_level" not in off
    assert {k: v for k, v in on.items() if k not in ("person_level", "files")} == \
        {k: v for k, v in off.items() if k not in ("person_level", "files")}
    files = lambda prefix: (f"{prefix}.Y1.gxe.moments.json", f"{prefix}.Y1.gxe.gwas.tsv.gz",
                            f"{prefix}.Y1.gxe.gwis.tsv.gz")
    options = dict(njack=3, allow_ill_conditioned=True, max_condition=1e16)
    fit, equations = fit_from_files(reference, *files(scores), **options)
    assert fit.person_level["status"] == "applied"
    k = len(fit.component_names)
    expected, _ = person_level.covariance(equations.matrix, fit.coefficients, on["residual_rank"], k - 2,
                                          *(np.asarray(on["person_level"][key]) for key in ("s_ff", "y_fc", "w_fh")))
    np.testing.assert_allclose(fit.person_level_covariance[:k, :k], expected, rtol=1e-12, atol=1e-15)
    # without the moments (or with --nxe-se off) the N×E SE is blank and every other SE is the jackknife's
    blank, _ = fit_from_files(reference, *files(plain), **options)
    assert blank.person_level["status"] == "not_available" and blank.notes
    assert np.isnan(blank.coefficient_standard_errors[k - 2]) and np.isnan(blank.proportion_standard_errors[k - 2])
    left_out, _ = fit_from_files(reference, *files(scores), person_level="off", **options)
    assert left_out.person_level["status"] == "not_requested"
    np.testing.assert_array_equal(left_out.coefficients, fit.coefficients)
    np.testing.assert_array_equal(left_out.coefficient_standard_errors, blank.coefficient_standard_errors)
    np.testing.assert_array_equal(left_out.proportion_standard_errors, blank.proportion_standard_errors)
    with pytest.raises(ValueError, match="person-level moments"):
        fit_from_files(reference, *files(plain), person_level="on", **options)
    # the CLI writes the record and the note
    run(monkeypatch, cli, "--gxe-fit", reference, "--gxe-gwas", files(plain)[1], "--gwis", files(plain)[2],
        "--gxe-moments", files(plain)[0], "--gxe-max-condition", "1e16", "--allow-ill-conditioned-gxe", "--njack",
        "3", "--out", tmp_path / "fit_plain")
    payload = json.loads((tmp_path / "fit_plain.gxe.fit.json").read_text())
    assert payload["person_level"]["status"] == "not_available" and "N×E has no standard error" in payload["notes"][0]
    table = pd.read_csv(tmp_path / "fit_plain.gxe.results.tsv", sep="\t")
    row = table.loc[table["component"] == "NxE"].iloc[0]
    assert np.isnan(row["coefficient_se"]) and np.isnan(row["coefficient_p"]) and np.isfinite(row["coefficient"])
