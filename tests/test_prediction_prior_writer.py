"""The public writer of polygenic-score prior files: a round trip through load_prior, and its refusals. Synthetic data."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from summit.prediction import context_identity, fit_contexts, load_prior, write_prior


def _recipe(n=200):
    rng = np.random.default_rng(3)
    sources = pd.DataFrame({"age": rng.normal(50, 8, n), "group": rng.integers(0, 3, n)})
    return fit_contexts(sources, [
        {"name": "age", "kind": "continuous"},
        {"name": "group", "kind": "categorical", "categories": [0, 1, 2], "reference_category": 0}])


def test_written_prior_loads_with_its_recipe_and_scale(tmp_path):
    from test_pcgc_io import fixture
    scale = fixture(32, 24)[4]
    phi, spec, metric = _recipe()
    q = phi.shape[1]
    assert len(spec["names"]) == q
    omega = 0.05 * np.eye(q) + 0.01
    geometry = {"metric": metric[1:, 1:], "reference": "discovery", "anchor": "context_zero"}
    write_prior(tmp_path / "prior.json", omega, context_spec=spec, scale=scale,
                provenance={"source": "synthetic"}, geometry=geometry)
    loaded, value = load_prior(tmp_path / "prior.json", context_spec=spec, scale=scale)
    np.testing.assert_allclose(loaded, omega)
    assert value["context_identity"] == context_identity(spec)
    assert np.asarray(value["geometry"]["metric"]).shape == (q - 1, q - 1)
    with pytest.raises(FileExistsError):
        write_prior(tmp_path / "prior.json", omega, context_spec=spec, scale=scale, provenance={"source": "x"})
    with pytest.raises(ValueError, match="columns"):
        write_prior(tmp_path / "wrong.json", np.eye(q + 1), context_spec=spec, scale=scale, provenance={"s": 1})
    with pytest.raises(ValueError, match="provenance"):
        write_prior(tmp_path / "bare.json", omega, context_spec=spec, scale=scale, provenance={})
    other = json.loads(json.dumps(spec))
    other["names"] = list(reversed(other["names"]))
    with pytest.raises(ValueError, match="identity mismatch"):
        load_prior(tmp_path / "prior.json", context_spec=other, scale=scale)
