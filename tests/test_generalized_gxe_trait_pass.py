"""The trait pass (summit.ldscore.generalized_gxe_trait_pass) against the dense statistics of the same genotypes.

The pass runs with NumPy here; set SUMMIT_TEST_DEVICE=cuda to run it on a GPU as well. Synthetic data only.
"""
from __future__ import annotations

import os
from contextlib import closing

import numpy as np
import pytest

from summit.core import genotype as G
from summit.ldscore.generalized_gxe_trait_pass import ROW_LIMIT, TraitInputs, column_span, generalized_gxe_trait_pass
from summit.ldscore.generalized_gxe_trait_summary import (
    aggregate_generalized_gxe_trait_statistics, generalized_gxe_per_variant_trait_statistics,
    reaggregate_generalized_gxe_trait_summary,
)

import gwas_helpers as H
from test_gwas_pgen import write_pgen

DEVICES = [("cpu",), ("cpu", "cpu")] + [tuple(d.split("+")) for d in os.environ.get("SUMMIT_TEST_DEVICE", "").split(",") if d]
SUMS = ("genetic_rhs", "genetic_traces", "genetic_residual", "group_rhs_unnormalized_num", "group_trace_unnormalized_num",
        "group_genetic_residual_num", "residual_rhs", "residual_traces", "residual_gram", "residual_gram_same_person",
        "annotation_masses", "group_annotation_masses", "group_variant_counts", "context_fourth_moments",
        "context_second_moments")
ROWS = ("scores", "information", "residual_information")


def _study(tmp_path, seed=3, n_total=210, n=150, m=70, contexts=3, traits=2, annotations=2, contiguous=True):
    """Files, the pass's arguments, and the standardized genotypes of the people used."""
    rng = np.random.default_rng(seed)
    counts = rng.binomial(2, rng.uniform(0.01, 0.99, size=m), size=(n_total, m)).astype(float)
    rows = np.sort(rng.choice(n_total, n, replace=False))
    counts[:, 0], counts[rows, 1], counts[:, 2] = 0.0, 1.0, 2.0                    # no variation
    counts[rows, 3] = np.r_[1.0, np.zeros(n - 1)]                                  # one copy
    counts[rows, 4] = np.r_[1.0, np.full(n - 1, 2.0)]
    counts[:, 5:][rng.random((n_total, m - 5)) < 0.03] = np.nan
    counts[rng.random(n_total) < 0.4, 6] = np.nan                                  # missing in many people
    H.write_bed(tmp_path / "bed", counts)
    write_pgen(tmp_path / "pgen", counts, [f"p{i}" for i in range(n_total)])
    # The reference standardizes with its own people: any mean and scale.
    mean = np.nanmean(counts, axis=0) + rng.normal(0, 0.05, m) * (np.arange(m) > 2)
    inverse = rng.uniform(0.7, 3.0, m)
    used = counts[rows]
    standardized = np.where(np.isfinite(used), (np.nan_to_num(used) - mean) * inverse, 0.0)
    e = rng.gamma(2.0, 1.0, size=(n, contexts - 1))
    basis = np.column_stack([np.ones(n), (e - e.mean(axis=0)) / e.std(axis=0)])
    residual = np.column_stack([np.ones(n), basis[:, 1], basis[:, 1] ** 2, basis[:, -1]])
    fixed, _ = np.linalg.qr(np.column_stack([basis, rng.normal(size=(n, 2))]))
    phenotypes = rng.normal(size=(n, traits)) * (1.0 + 0.4 * np.abs(basis[:, 1:2])) + standardized[:, 7:9] * 0.3
    weights = rng.uniform(0.0, 1.0, size=(m, annotations)) * (rng.random((m, annotations)) < 0.7)
    groups = np.arange(m) * 5 // m if contiguous else rng.permutation(np.arange(m) % 5)
    axes = dict(annotations=weights, annotation_names=[f"a{k}" for k in range(annotations)], variant_group_ids=groups,
                group_labels=[f"g{j}" for j in range(5)], trait_ids=[f"t{t}" for t in range(traits)],
                residual_names=["const", "e", "e2", "last"])
    people = dict(basis=basis, fixed_basis=fixed, phenotypes=phenotypes, residual_basis=residual)
    run = dict(sample_indices=rows, affine_mean=mean, affine_inverse_scale=inverse, **people, **axes)
    return n_total, m, run, standardized, people, axes


def _expected(standardized, people, axes):
    statistics = generalized_gxe_per_variant_trait_statistics(
        genotype=standardized, **people, person_level_annotations=axes["annotations"])
    return aggregate_generalized_gxe_trait_statistics(statistics, n_samples=len(standardized), **axes)


def _close(found, expected, name, tolerance=1e-9):
    a, b = np.asarray(getattr(expected, name)), np.asarray(getattr(found, name))
    np.testing.assert_allclose(b, a, rtol=0, atol=tolerance * max(1.0, np.abs(a).max(initial=0)), err_msg=name)


def _compare(found, expected, tolerance=1e-9):
    for name in SUMS:
        _close(found, expected, name, tolerance)
    for name in ("s_ff", "y_fc", "w_fh"):
        _close(found.person_level, expected.person_level, name, tolerance)
    assert found.person_level_annotations == expected.person_level_annotations
    for name in ("group_ids", "trait_ids", "residual_names", "residual_rank", "n_samples", "n_variants"):
        assert getattr(found, name) == getattr(expected, name)


@pytest.mark.parametrize("devices", DEVICES, ids="+".join)
@pytest.mark.parametrize("contiguous, width", [(True, 16), (False, 33), (True, 500)])
def test_the_pass_matches_the_dense_statistics(tmp_path, devices, contiguous, width):
    n_total, m, run, standardized, people, axes = _study(tmp_path, contiguous=contiguous)
    expected = _expected(standardized, people, axes)
    for files in (G.resolve_genotypes(tmp_path / "bed"), G.resolve_genotypes(tmp_path / "pgen")):
        reader = G.open_genotypes(files, n_total, m)
        try:
            found, report = generalized_gxe_trait_pass(reader, devices=devices, variant_block_width=width, **run)
            compact, _ = generalized_gxe_trait_pass(reader, devices=devices, variant_block_width=width, per_variant=False,
                                                    person_level=False, **run)
        finally:
            reader.close()
        _compare(found, expected)
        for name in ROWS:
            _close(found.per_variant, expected.per_variant, name)
        assert report["blocks"] == -(-m // width) and report["devices"] == list(devices) and report["per_variant_rows"]
        assert compact.per_variant is None and compact.person_level is None
        for name in SUMS:                                                        # keeping rows changes no sum
            np.testing.assert_array_equal(getattr(compact, name), getattr(found, name), err_msg=name)


@pytest.mark.parametrize("devices", DEVICES, ids="+".join)
def test_a_study_without_fixed_effects(tmp_path, devices):
    n_total, m, run, standardized, people, axes = _study(tmp_path)
    none = dict(fixed_basis=run["fixed_basis"][:, :0])
    with closing(G.open_genotypes(G.resolve_genotypes(tmp_path / "bed"), n_total, m)) as reader:
        found, _ = generalized_gxe_trait_pass(reader, devices=devices, variant_block_width=16, **{**run, **none})
    _compare(found, _expected(standardized, {**people, **none}, axes))


def test_a_file_that_changes_during_the_pass_is_refused(tmp_path):
    n_total, m, run, *_ = _study(tmp_path)

    class Changing(G.BedFile):
        def read_into(self, out, start, part=0):
            super().read_into(out, start, part)
            os.utime(self.path, ns=(1, 1))

    reader = Changing(str(tmp_path / "bed.bed"), n_total, m)
    try:
        with pytest.raises(G.GenotypeError, match="changed while it was being read"):
            generalized_gxe_trait_pass(reader, **run)
    finally:
        reader.close()


def test_rows_support_other_annotations_and_variants(tmp_path):
    """Summing kept rows again over fewer variants equals a pass on those variants, which skips unused blocks."""
    n_total, m, run, _, _, axes = _study(tmp_path)
    keep = np.arange(m) >= 20
    keep[::7] = False
    keep[[15, 19]] = True                                                        # blocks 0..13 use no variant
    fewer = {**axes, "annotations": axes["annotations"] * keep[:, None]}
    reader = G.open_genotypes(G.resolve_genotypes(tmp_path / "bed"), n_total, m)
    try:
        whole, _ = generalized_gxe_trait_pass(reader, variant_block_width=7, **run)
        part, report = generalized_gxe_trait_pass(reader, variant_block_width=7, per_variant=False, **{**run, **fewer})
    finally:
        reader.close()
    again = reaggregate_generalized_gxe_trait_summary(whole, **{name: fewer[name] for name in (
        "annotations", "annotation_names", "variant_group_ids", "group_labels")})
    for name in SUMS:
        _close(part, again, name, 1e-12)
    assert again.person_level is None and part.person_level is not None
    assert report["blocks"] == 8                                                 # of 10


def test_large_rows_are_left_out_unless_asked_for(tmp_path, monkeypatch):
    n_total, m, run, *_ = _study(tmp_path)
    monkeypatch.setattr("summit.ldscore.generalized_gxe_trait_pass.ROW_LIMIT", 1000)
    reader, said = G.open_genotypes(G.resolve_genotypes(tmp_path / "bed"), n_total, m), []
    try:
        assert generalized_gxe_trait_pass(reader, log=said.append, **run)[0].per_variant is None
        assert "per_variant=True" in said[0] and "exclude_snps" in said[0]
        assert generalized_gxe_trait_pass(reader, per_variant=True, **run)[0].per_variant is not None
    finally:
        reader.close()
    assert ROW_LIMIT == 4 << 30


def test_the_span_is_as_small_as_the_functions_allow():
    rng = np.random.default_rng(1)
    e = rng.normal(size=400)
    values = np.column_stack([np.ones(400), e, e, e * e])                        # 1, e and e x 1, e
    basis, coefficients = column_span(values)
    assert basis.shape == (400, 3)
    np.testing.assert_allclose(basis @ coefficients, values, atol=1e-12)
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)
    with pytest.raises(ValueError, match="all zero"):
        column_span(np.zeros((10, 2)))


def test_block_width_follows_the_memory_of_the_gpu(tmp_path):
    from summit.context.spec import ContextPairIndex
    from summit.ldscore.generalized_gxe_trait_summary import StudyDesign, TraitAxes

    _, m, run, _, people, axes = _study(tmp_path)
    study = StudyDesign.of(people["basis"], people["fixed_basis"], people["phenotypes"], people["residual_basis"])
    inputs = TraitInputs(run["sample_indices"], run["affine_mean"], run["affine_inverse_scale"], study,
                         TraitAxes.of(m, 2, 4, **axes), ContextPairIndex(3), column_span(study.basis),
                         column_span(study.basis), study.phenotypes)
    widths = [inputs.block_width(gib << 30, 500_000) for gib in (4, 6, 48)]
    assert widths == sorted(widths) and widths[-1] == 16384 and inputs.block_width(0, 500_000) == 2048
    with pytest.raises(MemoryError, match="fewer traits"):
        inputs.block_width(1 << 30, 500_000)


def test_bad_inputs_are_refused(tmp_path):
    n_total, m, run, *_ = _study(tmp_path)
    reader = G.open_genotypes(G.resolve_genotypes(tmp_path / "bed"), n_total, m)
    try:
        for change, message in (
            ({"sample_indices": run["sample_indices"] + n_total}, "in range"),
            ({"affine_inverse_scale": np.zeros(m)}, "affine"),
            ({"fixed_basis": 2 * run["fixed_basis"]}, "orthonormal"),
            ({"phenotypes": run["fixed_basis"][:, :1], "trait_ids": ["t0"]}, "zero residual variance"),
            ({"annotations": np.zeros_like(run["annotations"])}, "positive weight"),
            ({"group_labels": [f"g{j}" for j in range(6)]}, "contiguous"),
            ({"trait_ids": ["one"]}, "trait IDs"),
        ):
            with pytest.raises(ValueError, match=message):
                generalized_gxe_trait_pass(reader, **{**run, **change})
    finally:
        reader.close()


def test_the_workflow_reads_either_format_with_very_rare_variants(tmp_path):
    """Reference, trait pass and fit from a .bed and from the .pgen of the same calls: every array agrees exactly."""
    from summit import gxeldcore
    from summit.ldscore.generalized_gxe_fit_v1 import fit_generalized_gxe_variant_model_v1
    from test_generalized_gxe_variant_layer import _threads, _workflow

    wf, rng = _workflow(), np.random.default_rng(11)
    n_total, n, m = 260, 200, 160
    rare = np.arange(m) % 2 == 0
    counts = rng.binomial(2, rng.uniform(0.1, 0.9, m), size=(n_total, m)).astype(float)
    rows = np.sort(rng.choice(n_total, n, replace=False))
    for j in np.flatnonzero(rare):                                              # one to three copies, of either allele
        counts[:, j] = 0.0
        counts[rng.choice(rows, 1 + j % 3, replace=False), j] = 1.0
        if j % 4 == 0:
            counts[:, j] = 2.0 - counts[:, j]
    counts[rng.random(counts.shape) < 0.01] = np.nan
    H.write_bed(tmp_path / "study", counts)
    write_pgen(tmp_path / "study2", counts, [f"p{i}" for i in range(n_total)])
    e = rng.normal(size=n)
    basis = np.column_stack([np.ones(n), (e - e.mean()) / e.std()])
    fixed = np.linalg.qr(basis)[0]
    annotations = np.column_stack([rare, ~rare]).astype(float)
    residual, residual_names, _ = wf.symmetric_context_residual_basis(basis)
    blocks, labels = wf.balanced_inference_block_ids(m, 8)
    shared = dict(basis=basis, fixed=fixed, annotations=annotations, annotation_names=("rare", "common"),
                  inference_block_ids=blocks, inference_block_labels=labels, residual_names=residual_names, row_selection=rows)
    made = []
    for name in ("study", "study2"):
        axes = wf.read_plink_axes(tmp_path / name)
        assert (axes.n, axes.m) == (n_total, m) and axes.counted_alleles[0] == "A"
        run = wf.run_reference(axes=axes, basis_names=("one", "e"), probes=16, seed=5, threads=_threads(),
                               memory_bytes=1 << 30, native_module=gxeldcore, target_precision="fp64", **shared)
        trait, path, report = wf.run_trait_batch(axes=axes, reference_run=run, phenotypes=rng_phenotypes(n, basis),
                                                 trait_names=("a", "b"), residual_basis=residual, output=tmp_path / name,
                                                 **shared)
        fit = fit_generalized_gxe_variant_model_v1(run.artifact, trait, trait_selector="a")
        made.append((run.artifact, trait, fit))
        assert path.is_file() and report["performance"]["missing_genotype_calls"] > 0
    (reference, trait, fit), (reference2, trait2, fit2) = made
    assert np.all(np.isfinite(fit.raw_coefficients)) and np.all(fit.raw_standard_errors > 0)
    for name in ("block_directed_numerator", "same_person", "affine_mean", "affine_inverse_scale"):
        np.testing.assert_array_equal(getattr(reference2, name), getattr(reference, name), err_msg=name)
    for name in SUMS:
        np.testing.assert_array_equal(getattr(trait2, name), getattr(trait, name), err_msg=name)
    np.testing.assert_array_equal(fit2.raw_coefficients, fit.raw_coefficients)
    np.testing.assert_array_equal(fit2.raw_standard_errors, fit.raw_standard_errors)


@pytest.mark.parametrize("devices", DEVICES)
def test_the_workflow_on_devices(tmp_path, monkeypatch, devices):
    """Reference, trait pass, saved files and fit of the workflow with its products on devices, against the native ones."""
    from summit import gxeldcore
    from summit.ldscore.generalized_gxe_fit_v1 import fit_generalized_gxe_variant_model_v1
    from summit.ldscore.generalized_gxe_reference_v1 import load_generalized_gxe_variant_reference_v1
    from test_generalized_gxe_variant_layer import _threads, _workflow

    wf, rng = _workflow(), np.random.default_rng(17)
    monkeypatch.setattr(wf, "resolve_devices", lambda device: () if device == "cpu" else devices)
    monkeypatch.setattr(wf, "free_device_memory", lambda devices: 8 << 30)
    n, m = 200, 160
    counts = rng.binomial(2, rng.uniform(0.1, 0.9, m), size=(n, m)).astype(float)
    H.write_bed(tmp_path / "study", counts)
    e = rng.normal(size=n)
    basis = np.column_stack([np.ones(n), (e - e.mean()) / e.std()])
    fixed = np.linalg.qr(basis)[0]
    residual, residual_names, _ = wf.symmetric_context_residual_basis(basis)
    blocks, labels = wf.balanced_inference_block_ids(m, 8)
    axes = wf.read_plink_axes(tmp_path / "study")
    shared = dict(axes=axes, basis=basis, fixed=fixed, annotations=np.ones((m, 1)), annotation_names=("all",),
                  inference_block_ids=blocks, inference_block_labels=labels, residual_names=residual_names)
    fits = {}
    for name, device, precision in (("native", "cpu", "fp64"), ("long", "cuda", "fp64"), ("short", "cuda", None)):
        options = {} if precision is None else {"target_precision": precision}
        run = wf.run_reference(basis_names=("one", "e"), probes=16, seed=5, threads=_threads(), memory_bytes=1 << 30,
                               native_module=gxeldcore, device=device, output=tmp_path / f"{name}.ref", **options, **shared)
        trait, *_ = wf.run_trait_batch(reference_run=run, phenotypes=rng_phenotypes(n, basis), trait_names=("a", "b"),
                                       residual_basis=residual, device=device, output=tmp_path / f"{name}.trait", **shared)
        saved = load_generalized_gxe_variant_reference_v1(next(tmp_path.glob(f"{name}.ref*")))
        build = saved.reference_build
        assert build == run.artifact.reference_build
        fits[name] = fit_generalized_gxe_variant_model_v1(saved, trait, trait_selector="a")
        if device != "cpu":
            assert build["target_accumulation"] == f"fixed_point_{38 if name == 'long' else 22}_bit_words_exact_sums_v1"
            assert build["target_person_chunk"] is None and build["target_precision"] == ("fp64" if name == "long" else "fp32")
    for name, tolerance in (("long", 1e-8), ("short", 1e-4)):
        for field in ("raw_coefficients", "raw_standard_errors"):
            np.testing.assert_allclose(getattr(fits[name], field), getattr(fits["native"], field), rtol=tolerance, err_msg=field)


def test_variants_without_variation_change_no_estimate(tmp_path):
    """Variants that nobody, everybody or no call carries, added to the file: the same estimates and standard errors."""
    from summit import gxeldcore
    from summit.ldscore.generalized_gxe_fit_v1 import fit_generalized_gxe_variant_model_v1
    from test_generalized_gxe_variant_layer import _threads, _workflow

    wf, rng = _workflow(), np.random.default_rng(13)
    n, m, flat = 200, 160, 24
    counts = rng.binomial(2, rng.uniform(0.1, 0.9, m), size=(n, m)).astype(float)
    counts[rng.random(counts.shape) < 0.01] = np.nan
    added = np.repeat([[0.0, 2.0, 1.0, np.nan]], flat // 4, axis=0).ravel()[None, :] * np.ones((n, 1))
    added[:30, :4] = np.nan                                                      # some calls missing, the rest equal
    e = rng.normal(size=n)
    basis = np.column_stack([np.ones(n), (e - e.mean()) / e.std()])
    fixed = np.linalg.qr(basis)[0]
    residual, residual_names, _ = wf.symmetric_context_residual_basis(basis)
    blocks, labels = wf.balanced_inference_block_ids(m, 8)
    made = []
    for name, extra in (("whole", added), ("fewer", added[:, :0])):
        H.write_bed(tmp_path / name, np.column_stack([counts, extra]))
        axes, more = wf.read_plink_axes(tmp_path / name), extra.shape[1]
        shared = dict(basis=basis, fixed=fixed, annotation_names=("odd", "even"), inference_block_labels=labels,
                      annotations=np.column_stack([np.arange(m + more) % 2, np.arange(m + more) % 2 == 0]).astype(float),
                      inference_block_ids=np.append(blocks, np.full(more, blocks[-1])), residual_names=residual_names)
        run = wf.run_reference(axes=axes, basis_names=("one", "e"), probes=16, seed=5, threads=_threads(),
                               memory_bytes=1 << 30, native_module=gxeldcore, target_precision="fp64", **shared)
        trait, *_ = wf.run_trait_batch(axes=axes, reference_run=run, phenotypes=rng_phenotypes(n, basis),
                                       trait_names=("a", "b"), residual_basis=residual, **shared)
        made.append((run.artifact, trait, fit_generalized_gxe_variant_model_v1(run.artifact, trait, trait_selector="a")))
    (reference, trait, fit), (reference2, trait2, fit2) = made
    assert reference.n_variants == trait.n_variants == m + flat
    np.testing.assert_array_equal(reference.annotation_masses, [m / 2, m / 2])
    np.testing.assert_array_equal(reference.block_target_counts, reference2.block_target_counts)
    for one, two in ((reference.genetic_gram, reference2.genetic_gram), (reference.same_person, reference2.same_person),
                     (trait.genetic_rhs, trait2.genetic_rhs), (fit.raw_coefficients, fit2.raw_coefficients),
                     (fit.raw_standard_errors, fit2.raw_standard_errors)):
        np.testing.assert_allclose(one, two, rtol=1e-9, atol=1e-12)


def rng_phenotypes(n, basis):
    rng = np.random.default_rng(12)
    return rng.normal(size=(n, 2)) * (1.0 + 0.3 * np.abs(basis[:, 1:]))
