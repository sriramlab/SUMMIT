"""summit propagate with a model file as the source (--source model:PATH or a bare path): the same predictions and
SEs as the gxe: and rg: sources it replaces (synthetic numbers and people only)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from summit.entrypoint import main as summit_main
from summit.propagate.predict import gxe_source, matrix_source, parse_source, propagate


def _fake_fit(rng, Q=3, K=2, B=15, crossblock=True):
    """A SUMMIT-GxE fit object with the fields write_model reads (Q features, K SNP classes)."""
    from summit.context.oracle import omegas_to_coefficients
    from summit.context.spec import ContextComponentIndex, ContextPairIndex

    idx = ContextComponentIndex(annotation_names=tuple(f"class{k}" for k in range(K)),
                                pair_index=ContextPairIndex(Q))
    A = rng.normal(size=(K, Q, Q))
    omegas = np.einsum("kab,kcb->kac", A, A) / Q + np.eye(Q)
    coef = np.r_[omegas_to_coefficients(omegas, idx), rng.normal(size=2)]
    loo = coef + 0.02 * rng.normal(size=(B, coef.size))
    W = rng.normal(size=(coef.size, coef.size))
    cross = 1e-3 * W @ W.T if crossblock else np.zeros((coef.size, coef.size))
    manifest = {"uncertainty": {"crossblock_status": "applied" if crossblock else "not_requested",
                                "method": "test"},
                "compatibility": {"group_sequence": [f"b{i}" for i in range(B)], "variant_count": 100 * B}}
    fit = SimpleNamespace(raw_coefficients=coef, raw_loo_coefficients=loo, raw_crossblock_covariance=cross,
                          raw_omegas=omegas, component_index=idx, selected_trait_id="y", manifest=manifest,
                          normal_matrix=np.eye(coef.size), normal_rhs=coef, traces=np.ones(coef.size))
    return fit


def _save_recipe(path, fit):
    np.savez(path, omega=fit.raw_omegas, coefficients=fit.raw_coefficients, loo_coefficients=fit.raw_loo_coefficients,
             crossblock_covariance=fit.raw_crossblock_covariance)


def _loadings(rng, Q, P=4, B=12):
    L = rng.normal(size=(P, Q))
    Lg = np.stack([L + 0.01 * rng.normal(size=(P, Q)) for _ in range(B)])
    return SimpleNamespace(at=lambda delta: (L, Lg), sd=np.ones(P), targets=[f"t{i}" for i in range(P)],
                           target_kind="other")


def _same(a, b):
    """The outputs of propagate agree exactly."""
    assert {k for k in a if k.startswith("G")} == {k for k in b if k.startswith("G")}
    for key in (k for k in a if k.startswith("G")):
        np.testing.assert_array_equal(a[key], b[key])
    assert len(a["entries"]) == len(b["entries"])
    for x, y in zip(a["entries"], b["entries"]):
        assert x.keys() == y.keys()
        for k in x:
            assert x[k] == y[k] or (isinstance(x[k], float) and np.isnan(x[k]) and np.isnan(y[k])), k


@pytest.mark.parametrize("crossblock", [True, False])
def test_model_source_equals_the_gxe_source(tmp_path, crossblock):
    from summit.context.model import write_model

    rng = np.random.default_rng(21)
    fit = _fake_fit(rng, crossblock=crossblock)
    _save_recipe(tmp_path / "fit.npz", fit)
    path = write_model(tmp_path / "fit", fit, basis_names=["intercept", "age", "bmi"])
    ld = _loadings(rng, 3)
    old = propagate(ld, gxe_source(tmp_path / "fit.npz"))
    new = propagate(ld, parse_source(f"model:{path}", ["intercept", "age", "bmi"]))
    bare = propagate(ld, parse_source(str(path), ["intercept", "age", "bmi"]))
    _same(old, new)
    _same(new, bare)
    if crossblock:
        assert np.all(new["G_se_source"] > propagate(ld, gxe_source(_strip(tmp_path, fit)))["G_se_source"])


def _strip(tmp_path, fit):
    np.savez(tmp_path / "jk.npz", omega=fit.raw_omegas, coefficients=fit.raw_coefficients,
             loo_coefficients=fit.raw_loo_coefficients)
    return tmp_path / "jk.npz"


def test_model_source_checks_the_features(tmp_path):
    from summit.context.model import write_model

    fit = _fake_fit(np.random.default_rng(2))
    path = write_model(tmp_path / "fit", fit, basis_names=["intercept", "age", "bmi"])
    with pytest.raises(ValueError, match="give --features columns named as the model's"):
        parse_source(f"model:{path}", ["intercept", "bmi", "age"])
    unnamed = write_model(tmp_path / "unnamed", fit)            # no feature names: the order is the user's to keep
    assert parse_source(f"model:{unnamed}", ["intercept", "bmi", "age"]).omega.shape == (3, 3)
    with pytest.raises(ValueError, match="unknown source"):
        parse_source(str(tmp_path / "fit.npz.missing"), ["intercept"])


def test_matrix_model_equals_the_rg_source_with_equal_weights(tmp_path):
    from summit.core.model import write_model
    from summit.quantile.matrix import load_matrix, matrix_model
    from test_model_adapters import _matrix

    path, _ = _matrix(tmp_path, equal=True)
    model = matrix_model(load_matrix(path))
    assert model.blocks["weights"] == "equal"
    mpath = write_model(tmp_path / "m", model)
    names = load_matrix(path).names[:4]
    rng = np.random.default_rng(3)
    ld = _loadings(rng, 4)
    _same(propagate(ld, matrix_source(path, names)), propagate(ld, parse_source(f"model:{mpath}", names)))
    # size weights (as SUMMIT's rg fits use) move the SEs slightly and nothing else
    spath, _ = _matrix(tmp_path)
    sized = write_model(tmp_path / "s", matrix_model(load_matrix(spath)))
    a, b = propagate(ld, matrix_source(spath, names)), propagate(ld, parse_source(f"model:{sized}", names))
    np.testing.assert_array_equal(a["G"], b["G"])
    np.testing.assert_allclose(a["G_se_source"], b["G_se_source"], rtol=0.05)


def test_h2_model_is_a_one_trait_source(tmp_path):
    from summit.core.model import GENETIC_COVARIANCE, Model, block_definition, matrix_group, write_model

    rng = np.random.default_rng(4)
    blocks, w = block_definition(10, sizes=np.arange(5, 15))
    m = Model(parameters=["total_h2"], estimate=np.array([0.3]), replicates=0.3 + 0.01 * rng.normal(size=(10, 1)),
              block_weights=w, blocks=blocks,
              groups={"h2": matrix_group(["y"], np.array([[0]]), axis_name="trait", role=GENETIC_COVARIANCE,
                                         component="total")})
    path = write_model(tmp_path / "h2", m)
    src = parse_source(f"model:{path}", ["y"])
    assert src.omega[0, 0] == 0.3 and src.replicates.shape == (10, 1, 1) and src.kind == "rg"
    no_group = Model(parameters=["x"], estimate=np.array([0.3]), replicates=m.replicates, block_weights=w,
                     blocks=blocks)
    write_model(tmp_path / "x", no_group)
    with pytest.raises(ValueError, match="no genetic covariance group"):
        parse_source(f"model:{tmp_path / 'x.model.npz'}", ["y"])


def test_command_line_gives_the_same_files(tmp_path):
    from summit.context.model import write_model

    rng = np.random.default_rng(17)
    n = 1500
    ids = np.array([f"p{i}" for i in range(n)])
    e1 = rng.normal(size=n)
    y = np.exp(0.3 * rng.normal(size=n) + 0.1 * e1)
    pd.DataFrame({"FID": ids, "IID": ids, "y": y, "sex": rng.integers(0, 2, n)}).to_csv(tmp_path / "ph.tsv", sep="\t",
                                                                                         index=False)
    pd.DataFrame({"FID": ids, "IID": ids, "intercept": 1.0, "e1": e1}).to_csv(tmp_path / "feat.tsv", sep="\t",
                                                                               index=False)
    out = str(tmp_path / "o" / "y")
    assert summit_main(["propagate", "loadings", "--pheno", str(tmp_path / "ph.tsv"), "--trait", "y", "--target",
                        "quantile", "--features", str(tmp_path / "feat.tsv"), "--scale", "log",
                        "--source-sd", "0.3", "--deltas", "0.1", "--out", out]) == 0
    fit = _fake_fit(rng, Q=2, K=1)
    _save_recipe(tmp_path / "fit.npz", fit)
    model = write_model(tmp_path / "fit", fit, basis_names=["intercept", "e1"])
    for name, source in (("old", f"gxe:{tmp_path / 'fit.npz'}"), ("new", f"model:{model}"), ("bare", str(model))):
        assert summit_main(["propagate", "predict", "--loadings", out + ".loadings.npz", "--source", source,
                            "--out", str(tmp_path / "p" / name)]) == 0
    for suffix in ("entries.tsv", "statistics.tsv"):
        old = (tmp_path / "p" / f"old.{suffix}").read_bytes()
        assert old == (tmp_path / "p" / f"new.{suffix}").read_bytes() == (tmp_path / "p" / f"bare.{suffix}").read_bytes()
    with np.load(tmp_path / "p" / "old.propagate.npz") as a, np.load(tmp_path / "p" / "new.propagate.npz") as b:
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    log = (tmp_path / "p" / "new.log").read_text()
    assert "with the model's between-block term" in log


def test_model_source_adds_every_named_term(tmp_path):
    """The person-level and probe covariances of a model add to the SEs like its between-block term: a model holding
    C (between-block) and P (probe) gives the SEs of one whose between-block term is C + P."""
    from summit.context.model import write_model
    from summit.core.model import read_model
    from summit.propagate.predict import model_source

    rng = np.random.default_rng(23)
    fit = _fake_fit(rng)
    model = read_model(write_model(tmp_path / "fit", fit, basis_names=["intercept", "age", "bmi"]))
    p = model.n_parameters
    W = rng.normal(size=(p, p))
    C, P = model.crossblock, 1e-3 * W @ W.T
    features = ["intercept", "age", "bmi"]
    ld = _loadings(rng, 3)

    def se(added):
        model.added = added
        return propagate(ld, model_source(model.validate(), features))["G_se_source"]

    np.testing.assert_allclose(se({"crossblock": C, "probe": P}), se({"crossblock": C + P}), rtol=1e-9)
    np.testing.assert_allclose(se({"person_level": P}), se({"crossblock": P}), rtol=1e-9)
    assert np.all(se({"crossblock": C, "probe": P}) > se({"crossblock": C}))


def test_fit_file_carries_named_added_terms(tmp_path):
    """A fit.npz may hold the person-level and probe covariances next to the between-block one; the gxe: source and
    the model read from the file add each, as one between-block term of their sum would."""
    from summit.context.model import model_from_fit_file
    from summit.propagate.predict import model_source

    rng = np.random.default_rng(29)
    fit = _fake_fit(rng)
    p = fit.raw_coefficients.size
    W = rng.normal(size=(p, p))
    P = 1e-3 * W @ W.T
    base = dict(omega=fit.raw_omegas, coefficients=fit.raw_coefficients, loo_coefficients=fit.raw_loo_coefficients)
    np.savez(tmp_path / "named.npz", crossblock_covariance=fit.raw_crossblock_covariance, probe_covariance=P,
             person_level_covariance=0.5 * P, **base)
    np.savez(tmp_path / "summed.npz", crossblock_covariance=fit.raw_crossblock_covariance + 1.5 * P, **base)
    ld = _loadings(rng, 3)
    named = propagate(ld, gxe_source(tmp_path / "named.npz"))["G_se_source"]
    np.testing.assert_allclose(named, propagate(ld, gxe_source(tmp_path / "summed.npz"))["G_se_source"], rtol=1e-9)
    model = model_from_fit_file(tmp_path / "named.npz")
    assert list(model.added) == ["crossblock", "person_level", "probe"]
    np.testing.assert_allclose(propagate(ld, model_source(model, ["f0", "f1", "f2"]))["G_se_source"], named,
                               rtol=1e-12)
