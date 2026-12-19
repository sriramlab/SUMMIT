"""Functions of model parameters (summit.core.functions): the expression language, jackknife and between-block SEs,
and pairing of replicates across models, on synthetic numbers."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from summit.core import jackknife
from summit.core.functions import ExpressionError, compile_function, evaluate, parse_assignment, parse_model_option
from summit.core.model import GENETIC_COVARIANCE, Group, Model, block_definition, matrix_group


def _model(seed=1, B=30, snp_axis=None, crossblock=None, sizes=None, path=None, added=None):
    rng = np.random.default_rng(seed)
    names = ["h2", "o_ii", "o_ia", "o_aa"]
    estimate = np.array([0.3, 0.2, 0.05, 0.1])
    replicates = estimate + 0.01 * rng.normal(size=(B, 4))
    sizes = np.arange(50, 50 + B) if sizes is None else sizes
    blocks, weights = block_definition(B, sizes=sizes, rule="contiguous", snp_axis=snp_axis)
    groups = {"omega": matrix_group(["intercept", "age"], np.array([[1, 2], [2, 3]]), axis_name="feature",
                                    role=GENETIC_COVARIANCE, component="total")}
    return Model(parameters=names, estimate=estimate, replicates=replicates, block_weights=weights, blocks=blocks,
                 groups=groups, added=dict(added or {}, **({} if crossblock is None else {"crossblock": crossblock})),
                 path=path).validate()


def _run(text, models, labels=(None,), names=("fit",)):
    return evaluate(compile_function("f", text, models, list(labels)), models, list(names))


def test_parse_options():
    assert parse_assignment("r=omega[1,1]/h2") == ("r", "omega[1,1]/h2")
    assert parse_model_option("men=fits/men.model.npz") == ("men", "fits/men.model.npz")
    for bad in ("=h2", "r=", "r h2", "a b=h2"):
        with pytest.raises(ExpressionError, match="--function"):
            parse_assignment(bad)


@pytest.mark.parametrize("text, message", [
    ("__import__('os')", "not available"),
    ("h2.real", "no model labeled"),
    ("h2 if h2 else 1", "not allowed"),
    ("h2 > 0", "not allowed"),
    ("max(h2, 1)", "max"),
    ("sqrt(h2, 2)", "one"),
    ("hh2", "no parameter"),
    ("omega['bmi', 'age']", "no label 'bmi'"),
    ("omega[5, 0]", "outside"),
    ("omega[0]", "2 subscripts"),
    ("omega[0:1, 0]", "labels in quotes or positions"),
    ("1 + 2", "uses no parameter"),
    ("h2 +", "not a valid expression"),
    ("lambda: h2", "not allowed"),
])
def test_expressions_are_restricted(text, message):
    with pytest.raises((ExpressionError, ValueError), match=message):
        compile_function("f", text, [_model()], [None])


def test_linear_function_matches_the_model_covariance():
    m = _model()
    r = _run("omega['intercept', 'intercept'] + 2 * omega['age', 'intercept'] - h2", [m])
    a = np.array([-1.0, 1.0, 2.0, 0.0])
    cov = m.covariance()
    assert r["estimate"] == pytest.approx(a @ m.estimate)
    assert r["se"] == pytest.approx(np.sqrt(a @ cov @ a), rel=1e-12)
    jk = jackknife.delete_one(m.estimate, m.replicates, m.block_weights)
    assert r["n_eff"] == pytest.approx(jk.n_eff) and r["df"] == pytest.approx(jk.df)
    t = r["estimate"] / r["se"]
    assert r["p"] == pytest.approx(2 * stats.t.sf(abs(t), jk.df))
    half = stats.t.ppf(0.975, jk.df) * r["se"]
    assert (r["ci_low"], r["ci_high"]) == (pytest.approx(r["estimate"] - half), pytest.approx(r["estimate"] + half))
    assert r["blocks"] == "one fit" and r["replicates_used"] == m.n_blocks


def test_nonlinear_function_uses_every_replicate():
    m = _model()
    r = _run("omega[1, 1] / sqrt(omega[0, 0] * h2) + exp(-abs(log(h2)))", [m])

    def f(t):
        return t[..., 3] / np.sqrt(t[..., 1] * t[..., 0]) + np.exp(-np.abs(np.log(t[..., 0])))
    expect = jackknife.delete_one(np.array([f(m.estimate)]), f(m.replicates)[:, None], m.block_weights)
    assert r["estimate"] == pytest.approx(f(m.estimate), rel=1e-14)
    assert r["se"] == pytest.approx(expect.se[0], rel=1e-12)
    assert r["se_between_block"] == 0.0


def test_between_block_term_by_the_delta_method():
    rng = np.random.default_rng(4)
    W = rng.normal(size=(4, 4))
    C = 1e-4 * W @ W.T
    m = _model(crossblock=C)
    r = _run("omega[1, 1] / omega[0, 0]", [m])
    th = m.estimate
    g = np.array([0.0, -th[3] / th[1] ** 2, 0.0, 1.0 / th[1]])
    assert r["se_between_block"] == pytest.approx(np.sqrt(g @ C @ g), rel=1e-6)
    assert r["se"] ** 2 == pytest.approx(r["se_jackknife"] ** 2 + r["se_between_block"] ** 2, rel=1e-12)
    assert "between-block term of fit included" in r["note"]
    # the same as SUMMIT-GxE's derived_variance for equal block weights
    from summit.context.crossblock_signal import derived_variance
    equal = _model(crossblock=C, sizes=np.ones(30))
    r = _run("omega[1, 1] / omega[0, 0]", [equal])
    dv = derived_variance(lambda t: t[3] / t[1], equal.estimate, equal.replicates, C)
    assert r["se"] == pytest.approx(dv["standard_error"], rel=1e-7)
    assert r["se_jackknife"] ** 2 == pytest.approx(dv["jackknife_variance"], rel=1e-12)


def test_named_added_terms_by_the_delta_method():
    rng = np.random.default_rng(6)
    W, V = rng.normal(size=(4, 4)), rng.normal(size=(4, 4))
    C, P = 1e-4 * W @ W.T, 2e-4 * V @ V.T
    m = _model(crossblock=C, added={"probe": P}, sizes=np.ones(30))
    r = _run("omega[1, 1] / omega[0, 0]", [m])
    th = m.estimate
    g = np.array([0.0, -th[3] / th[1] ** 2, 0.0, 1.0 / th[1]])
    assert r["se_between_block"] == pytest.approx(np.sqrt(g @ C @ g), rel=1e-6)    # the between-block part only
    assert r["se"] ** 2 == pytest.approx(r["se_jackknife"] ** 2 + g @ (C + P) @ g, rel=1e-6)
    assert "added terms of fit included" in r["note"]
    # derived_variance takes the same terms by name
    from summit.context.crossblock_signal import derived_variance
    dv = derived_variance(lambda t: t[3] / t[1], m.estimate, m.replicates, {"crossblock": C, "probe": P})
    assert r["se"] == pytest.approx(dv["standard_error"], rel=1e-7)
    assert dv["crossblock_variance"] == pytest.approx(g @ C @ g, rel=1e-6)
    assert dv["added_variances"]["probe"] == pytest.approx(g @ P @ g, rel=1e-6)
    assert dv["added_variance"] == pytest.approx(g @ (C + P) @ g, rel=1e-6)
    single = derived_variance(lambda t: t[3] / t[1], m.estimate, m.replicates, C)
    assert list(single["added_variances"]) == ["crossblock"]
    # a person-level term alone: no between-block part
    pl = _model(added={"person_level": P})
    r = _run("omega[1, 1] / omega[0, 0]", [pl])
    assert r["se_between_block"] == 0.0 and r["se"] ** 2 == pytest.approx(r["se_jackknife"] ** 2 + g @ P @ g,
                                                                          rel=1e-6)


def test_models_on_the_same_blocks_pair_their_replicates():
    a, b = _model(1, snp_axis="ref1"), _model(2, snp_axis="ref1")
    r = _run("a.h2 - b.h2", [a, b], labels=("a", "b"), names=("a", "b"))
    d = a.replicates[:, 0] - b.replicates[:, 0]
    expect = jackknife.delete_one(np.array([a.estimate[0] - b.estimate[0]]), d[:, None], a.block_weights)
    assert r["se"] == pytest.approx(expect.se[0], rel=1e-12)
    assert r["blocks"] == "paired by block (a, b)" and "independent" not in r["note"]
    # a model with itself: the difference has no variance
    same = _run("a.h2 - b.h2", [a, a], labels=("a", "b"), names=("a", "b"))
    assert same["se"] == pytest.approx(0.0, abs=1e-15)


def test_models_on_other_blocks_add_their_variances():
    a, b = _model(1, snp_axis="ref1"), _model(2, B=24, snp_axis="ref2")
    r = _run("a.h2 - b.h2", [a, b], labels=("a", "b"), names=("a", "b"))
    va = jackknife.delete_one(a.estimate, a.replicates, a.block_weights)
    vb = jackknife.delete_one(b.estimate, b.replicates, b.block_weights)
    assert r["se"] == pytest.approx(np.hypot(va.se[0], vb.se[0]), rel=1e-12)
    assert r["blocks"] == "independent fits (a | b)"
    assert "the SE assumes independent fits" in r["note"]
    welch = (va.se[0] ** 2 + vb.se[0] ** 2) ** 2 / (va.se[0] ** 4 / va.df + vb.se[0] ** 4 / vb.df)
    assert r["df"] == pytest.approx(welch)
    # without a recorded SNP axis, blocks never pair (unless it is the same file)
    c, d = _model(1), _model(2)
    assert "independent" in _run("a.h2 - b.h2", [c, d], labels=("a", "b"), names=("a", "b"))["blocks"]
    e, f = _model(1, path="/x/m.model.npz"), _model(1, path="/x/m.model.npz")
    assert _run("a.h2 - b.h2", [e, f], labels=("a", "b"), names=("a", "b"))["blocks"].startswith("paired")


def test_unlabeled_and_labeled_names():
    a, b = _model(1), _model(2)
    r = _run("h2 / b.h2", [a, b], labels=(None, "b"), names=("fit", "b"))
    assert r["estimate"] == pytest.approx(1.0)
    with pytest.raises(ExpressionError, match="no model labeled 'c'"):
        _run("c.h2", [a, b], labels=(None, "b"))
    with pytest.raises(ExpressionError):
        _run("h2", [a, b], labels=("a", "b"))


def test_replicates_without_a_finite_value_are_left_out():
    m = _model()
    m.replicates[3, 0] = -1.0                  # log of a negative value
    r = _run("log(h2)", [m])
    assert r["replicates_used"] == m.n_blocks - 1 and "1 of 30 replicates" in r["note"]
    assert np.isfinite(r["se"])


def test_group_with_empty_elements():
    m = _model()
    m.groups["partial"] = Group(axes=(("x", "y"),), index=np.array([[0], [-1]]))
    m.validate()
    assert _run("partial['x']", [m])["estimate"] == pytest.approx(0.3)
    with pytest.raises(ExpressionError, match="not a parameter"):
        _run("partial['y']", [m])
