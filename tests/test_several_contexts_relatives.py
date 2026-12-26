"""The G×E model with several contexts and pairs=... against kernels written out for every pair of people. Simulated families only; the
passes run with NumPy here (set SUMMIT_TEST_DEVICE=cuda to run them on a GPU as well)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from summit import gxeldcore
from summit.context.spec import ContextPairIndex
from summit.ldscore.generalized_gxe_fit_v1 import (
    assemble_generalized_gxe_normal_equation_batch_v1, fit_generalized_gxe_variant_model_v1,
)
from summit.ldscore.generalized_gxe_reference_v1 import (
    compose_generalized_gxe_variant_references_v1, load_generalized_gxe_variant_reference_v1,
)
from summit.ldscore.generalized_gxe_trait_summary import (
    load_generalized_gxe_trait_summary, reaggregate_generalized_gxe_trait_summary,
)

import gwas_helpers as H
from test_generalized_gxe_trait_pass import DEVICES
from test_generalized_gxe_variant_layer import _threads, _workflow

pytestmark = pytest.mark.filterwarnings("ignore")
BLOCKS = 6


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = H.families(tmp_path_factory.mktemp("several"), sibships=50, alone=150, m=240, causal=60)
    n, m, rng = len(d["X"]), 240, np.random.default_rng(8)
    root = np.linalg.cholesky(d["S"] + (1 + 1e-9) * np.eye(n))
    contexts = root @ rng.normal(size=(n, 2)) + 0.5 * rng.normal(size=(n, 2))                      # alike among relatives
    contexts = (contexts - contexts.mean(0)) / contexts.std(0)
    basis = np.column_stack([np.ones(n), contexts])
    wf = _workflow()
    residual, residual_names, _ = wf.symmetric_context_residual_basis(basis)
    weights = rng.uniform(0.2, 1.0, size=(m, 2)) * (rng.random((m, 2)) < 0.7)
    weights[weights.sum(1) == 0, 0] = 1.0
    blocks, labels = wf.balanced_inference_block_ids(m, BLOCKS)
    d.update(wf=wf, basis=basis, residual=residual, rows=np.arange(n), weights=weights, blocks=blocks,
             fixed=np.linalg.qr(np.column_stack([basis, contexts ** 2, d["covar"]]))[0], kinship=d["tmp"] / "pairs.txt",
             traits=np.column_stack([d["Y"][:, 0], d["Y"][:, 0] * (1 + 0.5 * contexts[:, 0])]), axes=wf.read_plink_axes(d["prefix"]),
             common=dict(annotation_names=("a", "b"), inference_block_ids=blocks, inference_block_labels=labels,
                         residual_names=residual_names))
    d["reference"], d["near"] = (_reference(d, pairs=pairs) for pairs in (None, d["kinship"]))
    d["all"], d["without"] = (_trait(d, d["reference"], pairs=pairs) for pairs in (None, d["kinship"]))
    return d


def _reference(d, **options):
    return d["wf"].run_reference(**{**dict(
        axes=d["axes"], basis=np.asfortranarray(d["basis"]), basis_names=("one", "e1", "e2"), fixed=np.asfortranarray(d["fixed"]),
        annotations=d["weights"], probes=300, seed=3, threads=_threads(), memory_bytes=1 << 30, native_module=gxeldcore,
        target_precision="fp64", **d["common"]), **options})


def _trait(d, reference, rows=None, **options):
    rows = d["rows"] if rows is None else rows
    fixed = d["fixed"] if len(rows) == len(d["rows"]) else np.linalg.qr(d["fixed"][rows])[0]
    return d["wf"].run_trait_batch(**{**dict(
        axes=d["axes"], reference_run=reference, basis=d["basis"][rows], fixed=fixed, annotations=d["weights"],
        phenotypes=d["traits"][rows], trait_names=("q", "w"), residual_basis=d["residual"][rows], row_selection=rows, **d["common"]),
        **options})[0]


class Dense:
    """The kernels of a study's people written out, for the variants of the reference."""

    def __init__(self, d, reference, rows=None, weights=None):
        rows = d["rows"] if rows is None else rows
        artifact, X = reference.artifact, d["X"][rows]
        G = np.where(np.isfinite(X), np.nan_to_num(X) - artifact.affine_mean, 0.0) * artifact.affine_inverse_scale
        U = np.linalg.qr(d["fixed"][rows])[0]
        self.n, self.phi, self.D, self.near = len(rows), d["basis"][rows], d["residual"][rows], d["S"][np.ix_(rows, rows)] > 0
        self.S, P = d["S"][np.ix_(rows, rows)], np.eye(len(rows)) - U @ U.T
        self.y = P @ d["traits"][rows]
        self.y *= np.sqrt((self.n - U.shape[1]) / np.square(self.y).sum(0))
        self.pairs = ContextPairIndex(3).entries
        features = [P @ (self.phi[:, [q]] * G) for q in range(3)]
        weights = d["weights"] if weights is None else weights
        used = (weights.sum(1) > 0).astype(float)
        self.classes = [self._kernels(features, w) for w in weights.T]
        self.mean = self._kernels(features, used)
        self.every = self.mean + [P @ (self.D[:, [h]] * P) for h in range(self.D.shape[1])]
        # K y with the fixed effects projected out of y and not of the result, as the person-level sums take it
        plain = [self.phi[:, [q]] * G for q in range(3)]
        self.smooth = [pair.kernel_factor / 2 * sum((plain[q] * w) @ (features[r].T @ self.y) for q, r in ((pair.q, pair.r), (pair.r, pair.q)))
                       / w.sum() for w in weights.T for pair in self.pairs]

    def _kernels(self, features, w):
        halves = [pair.kernel_factor / 2 * (features[pair.q] * w) @ features[pair.r].T / w.sum() for pair in self.pairs]
        return [half + half.T for half in halves]

    def rhs(self):
        """y'K y without the listed pairs, components x traits."""
        return np.array([[y @ (K - self.near * L) @ y for y in self.y.T] for kernels in self.classes for K, L in zip(kernels, self.mean)])

    def gram(self):
        return np.array([[(K * L * self.near).sum() for L in self.every] for K in self.every])

    def person_level(self, t):
        f = np.column_stack([self.D, np.ones(self.n)])
        square = self.y[:, t] ** 2
        eps = square - f @ np.linalg.lstsq(f, square, rcond=None)[0]
        own = f * eps[:, None]
        both = own + self.near @ own
        smooth = np.column_stack([Ky[:, t] - (self.near * L) @ self.y[:, t] for Ky, L in zip(self.smooth, 2 * self.mean)])
        return own.T @ both, both.T @ (self.y[:, [t]] * smooth), both.T @ (self.D * square[:, None])


def _close(found, expected, tolerance=1e-6):
    np.testing.assert_allclose(found, expected, rtol=0, atol=tolerance * np.abs(expected).max())


def _compare(trait, dense):
    related = trait.related
    _close(trait.full_moments.genetic_rhs, dense.rhs())
    _close(trait.full_moments.genetic_residual, [[(K * R).sum() - (L * R * dense.near).sum() for R in dense.every[6:]]
                                                 for kernels in dense.classes for K, L in zip(kernels, dense.mean)])
    _close(trait.full_moments.residual_gram, [[(R * V * ~dense.near).sum() for V in dense.every[6:]] for R in dense.every[6:]])
    _close(trait.full_moments.residual_rhs, [[y @ (R * ~dense.near) @ y for y in dense.y.T] for R in dense.every[6:]])
    _close(related.gram, dense.gram())
    _close(related.rhs, [[y @ (K * dense.near) @ y for y in dense.y.T] for K in dense.every])
    u = np.column_stack([pair.kernel_factor * dense.phi[:, pair.q] * dense.phi[:, pair.r] for pair in dense.pairs])
    _close(related.fourth_moments, u.T @ np.square(dense.S) @ u, 1e-10)
    for t in range(2):
        for name, expected in zip(("s_ff", "y_fc", "w_fh"), dense.person_level(t)):
            _close(getattr(trait.person_level, name)[t], expected)
    assert related.pairs == np.triu(dense.near).sum() and 0.8 < related.genotype_relatedness < 1.2


@pytest.mark.parametrize("devices", DEVICES, ids="+".join)
@pytest.mark.parametrize("groups", ["in order", "mixed"])
def test_the_pairs_of_every_sum_over_people(data, monkeypatch, tmp_path, devices, groups):
    monkeypatch.setattr(data["wf"], "resolve_devices", lambda device: devices)
    monkeypatch.setattr(data["wf"], "free_device_memory", lambda devices: 0)
    more = {} if groups == "in order" else {"inference_block_ids": np.random.default_rng(1).permutation(data["blocks"])}
    trait = _trait(data, data["reference"], pairs=data["kinship"], variant_block_width=50, output=tmp_path / "trait", **more)
    dense = Dense(data, data["reference"])
    _compare(trait, dense)
    saved = load_generalized_gxe_trait_summary(next(tmp_path.glob("trait*")))
    assert saved.related.record() == trait.related.record()
    keep = np.random.default_rng(2).random(240) < 0.5
    few = data["weights"] * keep[:, None]
    again = reaggregate_generalized_gxe_trait_summary(
        saved, annotations=few, annotation_names=("a", "b"), variant_group_ids=more.get("inference_block_ids", data["blocks"]),
        group_labels=data["common"]["inference_block_labels"])
    part = Dense(data, data["reference"], weights=few)
    part.mean = dense.mean                                                                        # which stays that of the pass
    _close(again.full_moments.genetic_rhs, part.rhs())
    deleted = np.arange(BLOCKS) == 2
    part = Dense(data, data["reference"], weights=few * (more.get("inference_block_ids", data["blocks"]) != 2)[:, None])
    part.mean = dense.mean
    _close(again.moments_without(deleted).genetic_rhs, part.rhs())


def test_a_study_without_fixed_effects(data):
    none = np.empty((len(data["X"]), 0))
    trait = _trait(data, data["reference"], pairs=data["kinship"], fixed=none)
    _compare(trait, Dense({**data, "fixed": none}, data["reference"]))


def test_nobody_analysed_has_a_relative(data, tmp_path):
    first, second = np.argwhere(np.triu(data["S"]) > 0)[0]
    (tmp_path / "one.txt").write_text(f"IID1 IID2 KINSHIP\np{first} p{second} 0.25\n")
    rows, fits = np.delete(data["rows"], first), []
    people = dict(basis=np.asfortranarray(data["basis"][rows]), fixed=np.asfortranarray(np.linalg.qr(data["fixed"][rows])[0]), row_selection=rows)
    for pairs in (None, tmp_path / "one.txt"):
        reference = _reference(data, pairs=pairs, **people)
        trait = _trait(data, reference, rows, pairs=pairs)
        fits.append(fit_generalized_gxe_variant_model_v1(reference.artifact, trait, trait_selector="q"))
    assert trait.related.pairs == 0 and reference.artifact.manifest["relatives"]["pairs"] == 0
    np.testing.assert_array_equal(fits[0].raw_coefficients, fits[1].raw_coefficients)
    np.testing.assert_allclose(fits[0].raw_standard_errors, fits[1].raw_standard_errors, rtol=1e-12)


def test_the_fit_leaves_the_pairs_out(data, tmp_path):
    reference, near = data["reference"].artifact, data["near"].artifact
    _close(near.manifest["relatives"]["gram"], Dense(data, data["reference"]).gram()[:6, :6])
    deleted = ((), *((label,) for label in reference.block_labels))
    systems = {name: assemble_generalized_gxe_normal_equation_batch_v1(artifact, trait, trait_selector="w", deleted_block_sets=deleted)
               for name, artifact, trait in (("all", reference, data["all"]), ("without", reference, data["without"]),
                                             ("near", near, data["without"]))}
    kernel = np.r_[np.arange(6), np.arange(12)]                                                    # two annotations, six residual terms
    shares, moments = data["without"].related.gram[np.ix_(kernel, kernel)], data["without"].related.rhs[kernel, 1]
    for before, after, other in zip(*systems.values()):                                           # in every replicate alike
        _close(before.matrix - after.matrix, shares, 1e-9)
        _close(before.rhs - after.rhs, moments, 1e-9)
        _close(other.matrix, after.matrix)
    fits = [fit_generalized_gxe_variant_model_v1(artifact, data["without"], trait_selector="w") for artifact in (reference, near)]
    np.testing.assert_allclose(fits[0].raw_coefficients, fits[1].raw_coefficients, rtol=1e-4)
    np.testing.assert_allclose(fits[0].raw_standard_errors, fits[1].raw_standard_errors, rtol=1e-4)
    np.testing.assert_allclose(fits[0].normal_matrix, systems["without"][0].matrix, rtol=1e-12)
    assert fits[0].manifest["relatives"]["pairs"] == data["without"].related.pairs
    assert "relatives" not in fit_generalized_gxe_variant_model_v1(reference, data["all"], trait_selector="w").manifest
    with pytest.raises(ValueError, match="made without them"):
        fit_generalized_gxe_variant_model_v1(near, data["all"], trait_selector="w")
    few = tmp_path / "few.txt"
    few.write_text("".join(data["kinship"].read_text().splitlines(True)[:40]))
    with pytest.raises(ValueError, match="different pairs"):
        fit_generalized_gxe_variant_model_v1(near, _trait(data, data["reference"], pairs=few), trait_selector="w")


def test_traits_of_some_of_the_people_of_a_reference(data, tmp_path):
    rows = np.sort(np.random.default_rng(4).choice(len(data["X"]), 320, replace=False))
    near = _reference(data, pairs=data["kinship"], output=tmp_path / "near", mode="composable")
    saved = load_generalized_gxe_variant_reference_v1(next(tmp_path.glob("near*")))
    trait, dense = _trait(data, near, rows, pairs=data["kinship"]), Dense(data, near, rows)
    _compare(trait, dense)
    expected = np.array([[(K * L * ~dense.near).sum() for a in dense.classes for L in a] for b in dense.classes for K in b])
    for study in ({"study_rows": rows}, {}):                                                      # within the reference, or other people
        fit = fit_generalized_gxe_variant_model_v1(saved, trait, trait_selector="q", **study)
        _close(fit.normal_matrix[:12, :12], expected, 0.05)
        assert np.isfinite(fit.raw_standard_errors).all()
    plain = _trait(data, near, rows)
    with pytest.raises(ValueError, match="the trait summary was made without them"):
        fit_generalized_gxe_variant_model_v1(saved, plain, trait_selector="q", study_rows=rows)
    for reference, summary, said in ((saved, plain, "the trait summary was made without pairs"),
                                     (data["reference"].artifact, trait, "the reference was made without pairs")):
        with pytest.warns(UserWarning, match=said):
            fit_generalized_gxe_variant_model_v1(reference, summary, trait_selector="q")
    with pytest.raises(ValueError, match="build the reference with the same pairs"):
        fit_generalized_gxe_variant_model_v1(data["reference"].artifact, trait, trait_selector="q", study_rows=rows)
    both = compose_generalized_gxe_variant_references_v1(
        [(saved, ("b",)), (saved, ("a",))], variant_block_ids=data["blocks"], block_labels=data["common"]["inference_block_labels"])
    assert both.manifest["relatives"] == saved.manifest["relatives"]


def test_fewer_variants_and_merged_blocks(data):
    keep = np.random.default_rng(6).random(240) < 0.8
    options = dict(trait_selector="w", snps=keep, jackknife_blocks=3)
    before = fit_generalized_gxe_variant_model_v1(data["reference"].artifact, data["all"], **options)
    after = fit_generalized_gxe_variant_model_v1(data["reference"].artifact, data["without"], **options)
    related = data["without"].related
    _close(before.normal_matrix[:12, :12] - after.normal_matrix[:12, :12], np.kron(np.ones((2, 2)), related.gram[:6, :6]), 1e-9)
    _close(before.normal_rhs[:12] - after.normal_rhs[:12], np.tile(related.rhs[:6, 1], 2), 1e-9)
    formed = _trait(data, data["reference"], pairs=data["kinship"], snps=keep)                    # its pairs average over the kept variants
    again = fit_generalized_gxe_variant_model_v1(data["reference"].artifact, formed, **options)
    assert np.all(np.abs(again.raw_coefficients - after.raw_coefficients)[:12] < 0.1 * after.raw_standard_errors[:12])
