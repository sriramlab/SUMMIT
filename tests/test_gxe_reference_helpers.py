from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from summit.ldscore.gwe_ldscore import (
    GenomewideEnvLDScore,
    _build_balanced_vtiles,
    _orthonormalize_columns,
    _stable_center_and_scale,
    read_env_and_cov,
)


def test_svd_projector_preserves_rank_deficient_design_span():
    rng = np.random.default_rng(4)
    a = rng.normal(size=50)
    b = rng.normal(size=50)
    design = np.column_stack([a, a, b, 2.0 * a - b])
    q = _orthonormalize_columns(design)
    assert q.shape == (50, 2)
    residual = design - q @ (q.T @ design)
    assert np.linalg.norm(residual) / np.linalg.norm(design) < 1e-13
    np.testing.assert_allclose(q.T @ q, np.eye(2), atol=2e-14)


def test_fixed_effect_standardization_uses_deterministic_reductions():
    values = np.asarray(
        [1.0e8, -3.0, 2.0, 7.5, -1.0e8, 11.25, 4.0], dtype=np.float64
    )
    centered, mean, scale = _stable_center_and_scale(values, ddof=1)
    # Use the implementation's explicit mathematical contract rather than a
    # NumPy reduction whose order may vary across releases.
    expected_mean = math.fsum(float(value) for value in values) / values.size
    expected_centered = values - expected_mean
    expected_scale = math.sqrt(
        math.fsum(float(value) * float(value) for value in expected_centered)
        / (values.size - 1)
    )
    assert mean == expected_mean
    assert scale == expected_scale
    np.testing.assert_array_equal(centered, expected_centered)


def test_probe_tiles_never_exceed_memory_derived_cap():
    for total, cap in ((1000, 64), (2000, 64), (101, 17), (3, 8)):
        required_tiles = (total + cap - 1) // cap
        tiles = _build_balanced_vtiles(
            total, cap, max_tiles=max(8, required_tiles)
        )
        assert sum(size for _, size in tiles) == total
        assert max(size for _, size in tiles) <= cap
        assert [start for start, _ in tiles] == list(
            np.cumsum([0] + [size for _, size in tiles[:-1]])
        )


def test_single_fractional_annotation_is_applied():
    obj = GenomewideEnvLDScore.__new__(GenomewideEnvLDScore)
    obj.nbins = 1
    source = np.arange(12, dtype=float).reshape(4, 3)
    probes = np.array([[1.0, -1.0], [0.5, 2.0], [-2.0, 1.0]])
    annot = np.array([[0.25], [1.0], [0.0]])
    observed = np.zeros((4, 2), dtype=float)
    obj._accumulate_sketch_block(observed, source, probes, annot)
    expected = (source * np.sqrt(annot[:, 0])[None, :]) @ probes
    np.testing.assert_allclose(observed, expected)


def test_complete_case_reader_treats_minus9_as_missing_and_deduplicates_rank(tmp_path):
    n = 10
    ids = [f"id{i}" for i in range(n)]
    fam = tmp_path / "x.fam"
    env = tmp_path / "x.env"
    cov = tmp_path / "x.cov"
    phen = tmp_path / "x.pheno"
    pd.DataFrame({0: ids, 1: ids, 2: 0, 3: 0, 4: 0, 5: -9}).to_csv(
        fam, sep="\t", header=False, index=False
    )
    e = np.linspace(-2.0, 2.0, n).astype(object)
    e[3] = "-9"
    pd.DataFrame({"FID": ids, "IID": ids, "E": e}).to_csv(env, sep="\t", index=False)
    c = np.linspace(0.0, 1.0, n) ** 2
    pd.DataFrame({"FID": ids, "IID": ids, "C1": c, "Cdup": c}).to_csv(
        cov, sep="\t", index=False
    )
    y = np.sin(np.arange(n, dtype=float)).astype(object)
    y[7] = "-9"
    pd.DataFrame({"FID": ids, "IID": ids, "Y": y}).to_csv(phen, sep="\t", index=False)

    evec, _, q, _, keep, cols, yvec, name, residual_fraction, env_transform = read_env_and_cov(
        str(env), str(fam), str(cov), pheno_filename=str(phen)
    )
    assert len(keep) == n - 2
    assert 3 not in keep and 7 not in keep
    assert q.shape[1] == 2  # one covariate span plus E, despite duplicated C
    assert cols == ["C1", "Cdup"]
    assert name == "Y"
    assert abs(evec.mean()) < 1e-14
    assert abs(yvec.mean()) < 1e-14
    assert np.linalg.norm(q.T @ yvec) < 1e-13
    assert np.isclose(yvec @ yvec, len(keep) - q.shape[1] - 1)
    assert 0.0 < residual_fraction <= 1.0 + 1e-12
    assert env_transform["standardized"] is True
    assert env_transform["units"] == "per_environment_sd"


def test_people_are_left_out_by_missing_values_and_not_by_missing_rows(tmp_path):
    rng = np.random.default_rng(3)
    ids = [f"i{i}" for i in range(20)]
    fam, env, cov = (tmp_path / name for name in ("x.fam", "env.tsv", "cov.tsv"))
    pd.DataFrame({"FID": ids, "IID": ids, "a": 0, "b": 0, "sex": 1, "y": -9}).to_csv(fam, sep="\t", header=False, index=False)
    contexts = pd.DataFrame({"FID": ids, "IID": ids, "E": rng.normal(size=20)})
    covariates = pd.DataFrame({"FID": ids, "IID": ids, "C": rng.normal(size=20)})
    contexts.loc[3, "E"] = covariates.loc[8, "C"] = np.nan
    contexts.to_csv(env, sep="\t", index=False, na_rep="NA")
    covariates.to_csv(cov, sep="\t", index=False, na_rep="NA")
    keep = read_env_and_cov(str(env), str(fam), str(cov))[4]
    assert sorted(set(range(20)) - set(keep)) == [3, 8]
    for table, path, name in ((contexts, env, "context"), (covariates, cov, "covariate")):
        table[2:].to_csv(path, sep="\t", index=False, na_rep="NA")
        with pytest.raises(ValueError, match=f"^2 people .* no row in the {name} table.*NA for people to leave out"):
            read_env_and_cov(str(env), str(fam), str(cov))
        table.to_csv(path, sep="\t", index=False, na_rep="NA")


def test_nxe_trace_formula_matches_explicit_projected_kernel():
    rng = np.random.default_rng(9)
    n = 31
    c = rng.normal(size=(n, 3))
    c -= c.mean(axis=0)
    q = _orthonormalize_columns(c)
    e = rng.normal(size=n)
    obj = GenomewideEnvLDScore.__new__(GenomewideEnvLDScore)
    obj.nsamp = n
    obj.C_int = q
    obj.env = e
    trace_d, trace_d2 = obj._nxe_reference_traces()
    qfull = _orthonormalize_columns(np.column_stack([np.ones(n), q]))
    pmat = np.eye(n) - qfull @ qfull.T
    hn = pmat @ np.diag(e * e) @ pmat
    np.testing.assert_allclose(trace_d, np.trace(hn), rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(trace_d2, np.trace(hn @ hn), rtol=2e-14, atol=2e-14)
