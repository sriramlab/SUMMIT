"""SNPs without variation in the population sample keep their rows and change no binary-trait estimate."""
import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace

from prediction_helpers import prediction_threads
from summit.pcgc.cli import population_scale
from summit.pcgc.cross_gxe_fit import fit_cross_gxe
from summit.pcgc.cross_gxe_io import prepare_cross_from_source
from summit.pcgc.cross_gxe_model import binary_trait, quantitative_trait
from summit.pcgc.genotype import population_varying_weights, prepare_from_source
from summit.pcgc.gxe import fit_gxe
from summit.pcgc.gxe_io import prepare_gxe_from_source
from summit.pcgc.moments import fit_moments
from summit.prediction.genotype import FileGenotypeSource
from summit.prediction.spec import GenotypeScale, VariantAxis
from test_pcgc_gxe_io import write_bed
from test_pcgc_io import fixture

N, M, FLAT, BLOCKS = 144, 128, 24, 8


@pytest.fixture(scope="module")
def studies(tmp_path_factory):
    """The study of ``fixture``, and the same study with SNPs added after it that the population sample lacks: calls all
    0, all 2, all missing, and one SNP that varies in the study only."""
    folder = tmp_path_factory.mktemp("population_invariant")
    raw, _, axis, risk, scale = fixture(N, M)
    extra = np.tile(np.array([0.0, 2.0, np.nan]), (N, FLAT // 3))
    extra[:, 0] = np.arange(N) % 3 == 0
    mean = np.tile([0.0, 2.0, 0.0], FLAT // 3)
    m = M + FLAT
    wide_axis = VariantAxis(tuple(f"rs{i}" for i in range(m)), ("1",) * m, tuple(range(1, m + 1)), ("A",) * m, ("G",) * m,
                            "test")
    wide_scale = GenotypeScale(np.r_[scale.mean, mean], np.r_[scale.inverse_scale, np.ones(FLAT)], wide_axis.identity,
                               "declared_population", {"population_scale": True, "source": "simulation"}, ddof=0)
    write_bed(folder / "narrow.bed", raw, axis)
    write_bed(folder / "wide.bed", np.column_stack((raw, extra)), wide_axis)
    reference = np.random.default_rng(210).binomial(2, .3, (192, M)).astype(float)
    write_bed(folder / "narrow_ref.bed", reference, axis, label="ref")
    write_bed(folder / "wide_ref.bed", np.column_stack((reference, np.tile(np.nan_to_num(extra[:1], nan=0.0), (192, 1)))),
              wide_axis, label="ref")
    ids = np.arange(M) * BLOCKS // M
    # The added SNPs sit in the last block, or in a block of their own that then holds no weight.
    layouts = [np.r_[ids, np.full(FLAT, BLOCKS - 1)], np.r_[ids, np.full(FLAT, BLOCKS)]]
    annotations = np.random.default_rng(5).uniform(.2, 1, (m, 2))
    return SimpleNamespace(folder=folder, risk=risk, ids=ids, layouts=layouts, annotations=annotations,
                           narrow=(axis, scale), wide=(wide_axis, wide_scale))


def _both(studies, prepare):
    """``prepare(source, reference, scale, annotations)`` on each of the two studies."""
    result = []
    for name in ("narrow", "wide"):
        axis, scale = getattr(studies, name)
        with FileGenotypeSource(studies.folder / f"{name}.bed", genome_build="test") as source, \
             FileGenotypeSource(studies.folder / f"{name}_ref.bed", genome_build="test") as reference:
            result.append(prepare(source, reference, scale, studies.annotations[:len(axis.ids)]))
    return result


OPTIONS = dict(probes=61, seed=81, block_size=37)


@pytest.mark.parametrize("method", ["pcgc", "pcgc-ld"])
def test_additive_estimates_and_standard_errors(studies, method):
    narrow, wide = _both(studies, lambda source, reference, scale, a: prepare_from_source(
        source, scale, np.arange(N), studies.risk, a, annotation_names=["a", "b"], method=method,
        reference_source=reference if method == "pcgc-ld" else None, threads=prediction_threads(), **OPTIONS))
    assert len(wide.manifest["variant_axis"]["ids"]) == M + FLAT                                  # no row is dropped
    assert wide.manifest["diagnostics"]["variants_without_population_variation"] == FLAT
    assert "variants_without_population_variation" not in narrow.manifest["diagnostics"]
    expected = fit_moments(narrow.moments, block_ids=studies.ids)
    for blocks in studies.layouts:
        found = fit_moments(wide.moments, block_ids=blocks)
        for key in ("conditional_components", "conditional_jackknife_covariance", "marginal_standard_errors"):
            np.testing.assert_allclose(found[key], expected[key], rtol=1e-8)
        assert found["jackknife_blocks"] == BLOCKS


@pytest.mark.parametrize("method", ["pcgc", "pcgc-ld"])
def test_context_estimates_and_standard_errors(studies, method):
    contexts = np.column_stack((np.ones(N), np.random.default_rng(2719).uniform(-1, 1, N)))
    extra = {"factorization_contract": __import__("summit.pcgc.gxe", fromlist=["x"]).EXTERNAL_CONTRACT}
    narrow, wide = _both(studies, lambda source, reference, scale, a: prepare_gxe_from_source(
        source, scale, np.arange(N), studies.risk, a, contexts, annotation_names=["a", "b"],
        context_names=["intercept", "E"], liability_sd=1.3, method=method,
        reference_source=reference if method == "pcgc-ld" else None, threads=prediction_threads(),
        **(extra if method == "pcgc-ld" else {}), **OPTIONS))
    assert wide.manifest["diagnostics"]["variants_without_population_variation"] == FLAT
    expected = fit_gxe(narrow.moments, block_ids=studies.ids)
    for blocks in studies.layouts:
        found = fit_gxe(wide.moments, block_ids=blocks)
        for key in ("omega", "standard_errors", "population_heritability_se"):
            np.testing.assert_allclose(found[key], expected[key], rtol=1e-7)
        assert found["jackknife_blocks"] == BLOCKS


def test_cross_trait_estimates_and_standard_errors(studies):
    rng = np.random.default_rng(12)
    samples = tuple(("study", f"i{i}") for i in range(N))
    environment = np.column_stack((np.ones(N), rng.uniform(-1, 1, N)))
    traits = [binary_trait("A", samples, (studies.risk.z > 0).astype(int), environment, context_names=("intercept", "E"),
                           liability_sd=1., selection="outcome_independent", population_risk=studies.risk.population_risk),
              quantitative_trait("B", samples, rng.normal(size=N), np.ones((N, 1)), context_names=("intercept",),
                                 population_sd=1., selection="outcome_independent")]
    narrow, wide = _both(studies, lambda source, reference, scale, a: prepare_cross_from_source(
        source, scale, traits, a, threads=prediction_threads(), **OPTIONS))
    assert wide.diagnostics["variants_without_population_variation"] == FLAT
    expected = fit_cross_gxe(narrow, block_ids=studies.ids)
    for blocks in studies.layouts:
        found = fit_cross_gxe(wide, block_ids=blocks)
        np.testing.assert_allclose(found["components"], expected["components"], rtol=1e-7)
        np.testing.assert_allclose(found["standard_errors"], expected["standard_errors"], rtol=1e-7)
        assert found["jackknife_block_count"] == BLOCKS


def test_scale_table_accepts_an_infinite_inverse_sd_only_without_variation(tmp_path):
    axis = VariantAxis(("a", "b", "c"), ("1",) * 3, (1, 2, 3), ("A",) * 3, ("G",) * 3, "test")
    table = pd.DataFrame(dict(SNP=axis.ids, A1=axis.counted, A2=axis.other, MEAN=[0.0, 0.6, 2.0],
                              INV_SD=[np.inf, 1.5, np.inf]))
    path = tmp_path / "scale.tsv"
    table.to_csv(path, sep="\t", index=False)
    scale = population_scale(path, SimpleNamespace(variants=axis))
    np.testing.assert_array_equal(scale.inverse_scale, [1.0, 1.5, 1.0])
    weights, flat = population_varying_weights(np.ones((3, 1)), ["all"], scale)
    assert flat == 2 and weights.ravel().tolist() == [0.0, 1.0, 0.0]
    with pytest.raises(ValueError, match="rare varies in the population"):
        population_varying_weights(np.array([[1.0, 1.0], [1.0, 0.0], [1.0, 1.0]]), ["all", "rare"], scale)
    table.loc[1, "INV_SD"] = np.inf
    table.to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError):
        population_scale(path, SimpleNamespace(variants=axis))
