"""Model files made from SUMMIT fits: SUMMIT-GxE fits, fit.npz files, h2 and rg replicate dumps, cross-quantile
matrices and summit --gxe-fit fits (synthetic data only). Each model reproduces the standard errors of its fit."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from summit.core import jackknife
from summit.core.model import ModelError, read_model


# ------------------------------------------------------------------------------------------------ SUMMIT-GxE
def _rows_with_se(fit, trait):
    from test_crossblock_signal import _rows_with_se as rows

    return rows(fit, trait)


@pytest.fixture(scope="module")
def gxe_fit():
    from test_crossblock_signal import _with_context_moments
    from test_generalized_gxe_fit_v1 import _synthetic_pair
    from summit.ldscore.generalized_gxe_fit_v1 import fit_generalized_gxe_variant_model_v1

    mp = pytest.MonkeyPatch()
    try:
        reference, trait = _synthetic_pair(mp)
        trait = _with_context_moments(trait, np.random.default_rng(11))
        fit = fit_generalized_gxe_variant_model_v1(reference, trait)
        plain = fit_generalized_gxe_variant_model_v1(reference, trait, standard_errors="jackknife")
    finally:
        mp.undo()
    return reference, trait, fit, plain


def test_gxe_fit_writes_a_model_with_the_fit_standard_errors(gxe_fit, tmp_path):
    from summit.context.model import write_model

    reference, trait, fit, plain = gxe_fit
    path = write_model(tmp_path / "fit", fit, reference=reference, trait=trait, residual_sd=1.3)
    m = read_model(path)
    assert path.name == "fit.model.npz" and m.keywords == ["gxe", "nxe"]
    assert m.features == list(reference.manifest["axes"]["basis"]["names"])
    np.testing.assert_array_equal(m.estimate, fit.raw_coefficients)
    np.testing.assert_array_equal(m.replicates, fit.raw_loo_coefficients)
    rows = _rows_with_se(fit, trait)          # the fit leaves N×E SEs out without its person-level term
    np.testing.assert_allclose(m.standard_errors()[rows], fit.raw_standard_errors[rows], rtol=1e-12)
    assert any("person-level term was not applied" in n for n in m.notes)
    np.testing.assert_allclose(m.crossblock, fit.raw_crossblock_covariance)
    np.testing.assert_allclose(m.group_values("omega"), fit.raw_omegas.sum(0), rtol=0, atol=0)
    assert m.blocks["weights"] == "equal" and m.blocks["sizes"] is not None
    assert m.sample["n"] == trait.n_samples and m.sample["residual_sd"] == 1.3
    assert any(k.startswith("people in the fit") for k in m.counts)
    assert set(m.extra) == {"normal_matrix", "normal_rhs", "traces"}
    # a jackknife-only fit has no between-block term, and the model says so
    p = read_model(write_model(tmp_path / "plain", plain, reference=reference, trait=trait))
    assert p.crossblock is None and any("not applied" in n for n in p.notes)
    np.testing.assert_allclose(p.standard_errors()[rows], plain.raw_standard_errors[rows], rtol=1e-12)
    with pytest.raises(ModelError, match="feature names"):
        write_model(tmp_path / "x", fit, basis_names=["a", "b", "c"][: len(m.features) + 1])


def test_context_fit_model():
    from test_context_fit import _balanced_groups, _build_objects, _fixture
    from summit.context import fit_context_model
    from summit.context.model import gxe_model

    fixture = _fixture(seed=191)
    reference, summary = _build_objects(fixture)
    fitted = fit_context_model(reference, summary, loo_groups=_balanced_groups(fixture))
    m = gxe_model(fitted, basis_names=["intercept", "e"])
    np.testing.assert_allclose(m.jackknife().covariance, fitted.jackknife_covariance, rtol=1e-10, atol=1e-14)
    assert m.blocks["labels"] == list(fitted.jackknife_groups) and m.crossblock is None
    assert m.groups["psi"].axes[0] == tuple(fitted.residual_names)


def test_fit_npz_reads_as_a_model(gxe_fit, tmp_path):
    from summit.context.model import is_fit_file, model_from_fit_file

    _, trait, fit, _ = gxe_fit
    rows = _rows_with_se(fit, trait)
    np.savez(tmp_path / "fit.npz", omega=fit.raw_omegas, coefficients=fit.raw_coefficients,
             loo_coefficients=fit.raw_loo_coefficients, crossblock_covariance=fit.raw_crossblock_covariance)
    assert is_fit_file(tmp_path / "fit.npz")
    m = model_from_fit_file(tmp_path / "fit.npz")
    np.testing.assert_allclose(m.standard_errors()[rows], fit.raw_standard_errors[rows], rtol=1e-12)
    assert m.classes == ["class0"] and "holds no names" in m.notes[0]
    np.savez(tmp_path / "noloo.npz", omega=fit.raw_omegas, coefficients=fit.raw_coefficients)
    with pytest.raises(ModelError, match="no loo_coefficients"):
        model_from_fit_file(tmp_path / "noloo.npz")


# ------------------------------------------------------------------------------------------------ h2 and rg dumps
@pytest.fixture(scope="module")
def fits(tmp_path_factory):
    import gwas_helpers as H
    from summit.entrypoint import main
    from summit.gwas.run import run_sumstats

    tmp = tmp_path_factory.mktemp("dumps")
    d = H.synthetic(tmp, n=600, m=300, seed=11)
    out = run_sumstats(geno=str(d["prefix"]), pheno=str(tmp / "pheno.tsv"), covar=str(tmp / "covar.tsv"),
                       out=str(tmp / "gw"), binary=True, quiet=True)
    main(["--geno", str(d["prefix"]), "--out", str(tmp / "ld"), "--nvecs", "10", "--seed", "1", "--suppress"])
    ld = str(tmp / "ld.gw.ldscore.gz")
    main(["--h2", f"{out}:q1", "--ldscores", ld, "--out", str(tmp / "h2_20"), "--write-jack", "--njack", "20",
          "--suppress"])
    main(["--rg", f"{out}:q1,{out}:b2", "--ldscores", ld, "--out", str(tmp / "rg"), "--write-jack", "--njack", "20",
          "--suppress"])
    return tmp


def test_h2_dump_reproduces_the_reported_se(fits):
    from summit.inference.model_file import h2_model

    m = h2_model(fits / "h2_20.q1.jack")
    row = (fits / "h2_20.results.tsv").read_text().splitlines()
    head, values = row[0].split("\t"), row[1].split("\t")
    se = float(values[head.index("h2_se")])
    k = m.index("total_h2")
    assert m.standard_errors()[k] == pytest.approx(se, rel=1e-8)
    assert m.blocks["weights"] == "sizes" and sum(m.blocks["sizes"]) == m.blocks["n_snps"]
    assert m.traits == ["q1"] and m.group_values("h2")[0, 0] == m.estimate[k]
    assert any(key.startswith("GWAS N of q1") for key in m.counts)
    # equal weights do not reproduce it here (blocks of 14 and 15 SNPs)
    equal = jackknife.delete_one(m.estimate, m.replicates, np.ones(m.n_blocks)).se[k]
    assert abs(equal / se - 1) > 1e-6


def test_h2_dump_needs_sizes_it_cannot_read(fits, tmp_path):
    from summit.inference.model_file import h2_model

    # a chromosome jackknife: the log does not give the sizes, and a delete-d jackknife is not a model's
    log = (fits / "h2_20.log").read_text()
    for name, line, message in (("chr1", "[jackknife] chr delete-1: using ALL combinations C(22,1) = 22.",
                                 "do not reproduce"),
                                ("chr2", "[jackknife] chr delete-2: using ALL combinations C(22,2) = 231.",
                                 "delete-2 chromosome jackknife")):
        shutil.copy(fits / "h2_20.q1.jack", tmp_path / f"{name}.q1.jack")
        shutil.copy(fits / "h2_20.results.tsv", tmp_path / f"{name}.results.tsv")
        text = "\n".join(line if x.startswith("[jackknife]") else x for x in log.splitlines())
        (tmp_path / f"{name}.log").write_text(text)
        with pytest.raises(ModelError, match=message):
            h2_model(tmp_path / f"{name}.q1.jack")
    # a dump without its results or log: give sizes, or ask for equal weights
    alone = tmp_path / "copy.q1.jack"
    shutil.copy(fits / "h2_20.q1.jack", alone)
    with pytest.raises(ModelError, match="give block_sizes, or equal_weights"):
        h2_model(alone)
    m = h2_model(alone, equal_weights=True)
    assert m.blocks["weights"] == "equal" and "not checked" in m.notes[0]
    sizes = h2_model(fits / "h2_20.q1.jack").blocks["sizes"]
    assert h2_model(alone, block_sizes=sizes).blocks["sizes"] == sizes
    with pytest.raises(ModelError, match="not both"):
        h2_model(alone, block_sizes=sizes, equal_weights=True)
    # wrong sizes with a reported SE: refused
    with pytest.raises(ModelError, match="do not reproduce"):
        h2_model(fits / "h2_20.q1.jack", block_sizes=list(range(1, 21)))


def test_rg_dump_reproduces_the_reported_se(fits):
    from summit.inference.model_file import rg_model

    m = rg_model(fits / "rg.rg.jack")
    log = (fits / "rg.log").read_text()
    se = float(log.split("Total genetic covariance (gamma_g): ")[1].split("(SE: ")[1].split(")")[0])
    assert m.standard_errors()[m.index("gamma_g_total")] == pytest.approx(se, rel=1e-5)
    assert m.traits == ["q1", "b2"] and m.counts["people in both GWAS"] > 0
    assert m.blocks["weights"] == "sizes"


def test_dumps_must_be_whole(tmp_path):
    from summit.inference.model_file import read_dump

    (tmp_path / "a.jack").write_text("# replicate\tx\n0\t1\n1\t2\n")
    with pytest.raises(ModelError, match="then full"):
        read_dump(tmp_path / "a.jack")
    (tmp_path / "b.jack").write_text("# replicate\tx\n0\t1\n1\tabc\nfull\t1\n")
    with pytest.raises(ModelError, match="not a number"):
        read_dump(tmp_path / "b.jack")


# ------------------------------------------------------------------------------------------------ quantile matrix
def _matrix(tmp_path, *, equal=False, n_snps=None, B=40):
    from summit.quantile.matrix import GeneticCovariance, save_matrix
    from summit.quantile.phenotypes import phenotype_names

    rng = np.random.default_rng(8)
    names = phenotype_names("ldl")
    p = len(names)
    A = rng.normal(size=(p, p))
    G = A @ A.T / p
    Gr = np.stack([G + 0.01 * (lambda E: E + E.T)(rng.normal(size=(p, p))) for _ in range(B)])
    n_snps = 2 * B + 1 if n_snps is None else n_snps
    w = np.ones(B) if equal else np.diff(jackknife.Blocks.even(n_snps, B).bounds).astype(float)
    se = jackknife.delete_one(G.ravel(), Gr.reshape(B, -1), w).se.reshape(p, p)
    se = np.array([[float(f"{x:.6g}") for x in row] for row in se])           # as the log prints them
    m = GeneticCovariance(names=names, comps=["total"], G=G[None], Gr=Gr[None], cov=np.zeros((p, p)), se_summit=se,
                          n_snps=np.array([n_snps]))
    path = str(tmp_path / (("equal" if equal else "sized") + ".gmat.npz"))
    save_matrix(path, m)
    return path, m


def test_quantile_matrix_reads_as_a_model(tmp_path):
    from summit.quantile.matrix import model_from_matrix_file

    path, m = _matrix(tmp_path)
    model = model_from_matrix_file(path)
    assert model.blocks["weights"] == "sizes" and model.keywords == ["quantile"]
    np.testing.assert_array_equal(model.group_values("G"), m.G[0])
    np.testing.assert_array_equal(model.group_values("G", model.replicates), m.Gr[0])
    assert model.parameters[:2] == ["G_ldl_z_ldl_z", "G_ldl_z_" + m.names[1]]
    assert model.groups["G"].role == "genetic covariance" and np.all(model.standard_errors() > 0)
    path, m = _matrix(tmp_path, equal=True)
    assert model_from_matrix_file(path).blocks["weights"] == "equal"
    # SEs that neither weighting reproduces
    from summit.quantile.matrix import GeneticCovariance, save_matrix
    bad = GeneticCovariance(names=m.names, comps=m.comps, G=m.G, Gr=m.Gr, cov=m.cov, se_summit=m.se_summit * 1.1,
                            n_snps=m.n_snps)
    save_matrix(str(tmp_path / "bad.gmat.npz"), bad)
    with pytest.raises(ModelError, match="do not reproduce"):
        model_from_matrix_file(tmp_path / "bad.gmat.npz")


# ------------------------------------------------------------------------------------------------ summit --gxe-fit
def _gxe_cli_inputs(tmp_path, monkeypatch):
    from test_gxe_cli_workflow import _inputs, _run
    from summit import cli

    monkeypatch.setattr(cli, "apply_env", lambda _: None)
    monkeypatch.setattr(cli, "_make_low_level_env", lambda _: {})
    genotype, environment, covariates, phenotypes = _inputs(tmp_path)
    reference = tmp_path / "reference"
    _run(monkeypatch, cli, "--geno", genotype, "--env", environment, "--covar", covariates,
         "--gxe-kernel-mode", "standardized_projected", "--gxe-genotype-scale", "sample", "--rand-dist", "rademacher",
         "--dtype", "float64", "--block-size", "17", "--num-threads", "1", "--memory-gib", "0.01", "--nvecs", "100",
         "--seed", "81", "--out", reference)
    scores = tmp_path / "scores"
    _run(monkeypatch, cli, "--gxe-score-reference", f"{reference}.gxe.ref.json", "--geno", genotype, "--env",
         environment, "--covar", covariates, "--gxe-pheno", phenotypes, "--gxe-pheno-cols", "Y1,Y2", "--block-size",
         "17", "--num-threads", "1", "--out", scores)
    return cli, _run, Path(f"{reference}.gxe.ref.json"), scores


def test_gxe_fit_write_model_adds_a_file_and_changes_nothing_else(tmp_path, monkeypatch):
    from summit.inference.model_file import model_from_gxe_fit_json

    cli, run, reference, scores = _gxe_cli_inputs(tmp_path, monkeypatch)
    common = ("--gxe-fit", reference, "--gxe-gwas", f"{scores}.Y1.gxe.gwas.tsv.gz", "--gwis",
              f"{scores}.Y1.gxe.gwis.tsv.gz", "--gxe-moments", f"{scores}.Y1.gxe.moments.json",
              "--gxe-max-condition", "1e16", "--allow-ill-conditioned-gxe", "--njack", "3")
    run(monkeypatch, cli, *common, "--out", tmp_path / "plain")
    run(monkeypatch, cli, *common, "--write-model", "--out", tmp_path / "with")
    for suffix in (".gxe.results.tsv", ".gxe.fit.json"):
        assert (tmp_path / f"plain{suffix}").read_bytes() == (tmp_path / f"with{suffix}").read_bytes()
    assert not (tmp_path / "plain.model.npz").exists()
    m = read_model(tmp_path / "with.model.npz")
    payload = json.loads((tmp_path / "with.gxe.fit.json").read_text())
    k = len(payload["component_names"])
    se = m.standard_errors()
    reported = np.array([np.nan if x is None else x for x in payload["coefficient_standard_errors"]
                         + payload["proportion_standard_errors"]])
    given = np.isfinite(reported)       # blank where jackknife plus added variances are negative (41 people)
    np.testing.assert_allclose(se[given], reported[given], rtol=1e-12)
    assert list(m.added) == ["crossblock", "person_level"] and payload["person_level"]["status"] == "applied"
    assert payload["crossblock"]["status"] == "applied"
    assert m.parameters[:k] == ["G_L2_0", "GxE_L2_0", "NxE", "residual"]
    assert m.traits == ["Y1"] and m.counts["people in the fit of Y1"] == 41 and m.keywords == ["gxe"]
    assert m.blocks["labels"] == payload["jackknife_block_labels"]
    j = model_from_gxe_fit_json(tmp_path / "with.gxe.fit.json")
    np.testing.assert_array_equal(j.estimate, m.estimate)
    np.testing.assert_array_equal(j.replicates, m.replicates)
    # an existing model file is not replaced without --gxe-overwrite
    with pytest.raises(SystemExit):
        run(monkeypatch, cli, *common, "--write-model", "--out", tmp_path / "with")
    run(monkeypatch, cli, *common, "--write-model", "--gxe-overwrite", "--out", tmp_path / "with")


def test_gxe_fit_batch_writes_a_model_per_trait(tmp_path, monkeypatch):
    cli, run, reference, scores = _gxe_cli_inputs(tmp_path, monkeypatch)
    manifest = tmp_path / "batch.json"
    manifest.write_text(json.dumps({
        "kind": "summit.gxe.fit_batch", "schema_version": 1, "reference": reference.name,
        "traits": [{"name": t, "moments": f"{scores.name}.{t}.gxe.moments.json",
                    "gwas": f"{scores.name}.{t}.gxe.gwas.tsv.gz", "gwis": f"{scores.name}.{t}.gxe.gwis.tsv.gz",
                    "out": f"batch-{t}"} for t in ("Y1", "Y2")]}))
    run(monkeypatch, cli, "--gxe-fit-batch", manifest, "--gxe-max-condition", "1e16", "--allow-ill-conditioned-gxe",
        "--njack", "3", "--write-model", "--out", tmp_path / "job")
    for t in ("Y1", "Y2"):
        assert read_model(tmp_path / f"batch-{t}.model.npz").traits == [t]


def test_write_model_is_refused_outside_gxe_fits(tmp_path, monkeypatch, capsys):
    from summit import cli
    monkeypatch.setattr(sys, "argv", ["summit", "--h2", "x.sumstats", "--ldscores", "y", "--write-model", "--out",
                                      str(tmp_path / "o")])
    with pytest.raises(SystemExit):
        cli.main()
    assert "--write-model is valid only with --gxe-fit" in capsys.readouterr().out
