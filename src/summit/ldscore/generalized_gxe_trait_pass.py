"""The trait pass of SUMMIT-GxE: the study side of the normal equations from one traversal of the genotypes.

Variant j has the standardized genotype g_j. With contexts phi_q, residual functions d_h, P = I - UU' the projection
off the fixed effects and phenotypes y_t (projected, squared norm n - R), its rows are

    z_j[q, t]     = (phi_q g_j)'y_t
    I_j[q, r]     = (phi_q g_j)'P (phi_r g_j)        = g_j^2'(phi_q phi_r) - L_q'L_r
    I_j[q, r, h]  = (phi_q g_j)'P D_h P (phi_r g_j)  = g_j^2'(d_h phi_q phi_r) - L_q'Y_hr - Y_hq'L_r

with L_q = U'(phi_q g_j) and Y_hq = U'(d_h phi_q g_j) - (U'D_h U) L_q / 2. A fit needs only their sums over the variants
of each jackknife block, weighted by annotation, so the rows are added up block by block and are kept only on request
(at 10 million variants, 10 contexts and 10 residual functions they would take 56 GB). The person-level sums of the
N x E standard errors (`summit.context.person_level`) come from scores of the same kind, (phi_q g_j)'(d_h eps y_t).

Every row is therefore a product of g_j or g_j^2 with columns over people, computed exactly by
`summit.core.products` on the CPU or on GPUs. The multipliers phi_q, d_h phi_q and phi_q phi_r, d_h phi_q phi_r are
products of a few functions and often linearly dependent; their span is compressed first. Blocks go to the devices in
turn, and each device keeps its own sums until the end.

With listed pairs of related people the summary also records what these pairs contribute to the moments, which a fit leaves out,
and the person-level sums count relatives together and leave the pairs out (`summit.context.related`). The pass then also
accumulates the products of the genotypes of the pairs, on the CPU, from the L_q above.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import time
from typing import Callable, Sequence

import numpy as np

from ..context import person_level as _person_level
from ..context import related as _related
from ..context.masses import annotation_masses, weights_of_varying_variants
from ..context.spec import ContextPairIndex, array_sha256
from ..core.blocks import BlockPipeline, block_width
from ..core.products import PERSON_CHUNK, open_products
from ..core.relatives import Relatives
from ..core.runtime import allowed_cpus
from .generalized_gxe_trait_summary import (
    GeneralizedGxEPerVariantTraitStatistics, GeneralizedGxETraitSummary, GeneticSums, StudyDesign, TraitAxes, _pair_arrays,
)

WIDEST_BLOCK, CPU_BLOCK = 16384, 2048   # variants
ROW_LIMIT = 4 << 30                     # bytes of per-variant rows kept without being asked


def column_span(values: np.ndarray, tolerance: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """`basis, coefficients` with values = basis @ coefficients and orthonormal basis columns, as few as `values`
    needs (singular values below `tolerance` times the largest are dropped; default: rounding error)."""
    left, singular, right = np.linalg.svd(values, full_matrices=False)
    if singular[0] <= 0.0:
        raise ValueError("the context functions are all zero")
    tolerance = 8.0 * np.finfo(np.float64).eps * max(values.shape) if tolerance is None else float(tolerance)
    rank = max(1, int(np.count_nonzero(singular > tolerance * singular[0])))
    basis, coefficients = left[:, :rank], singular[:rank, None] * right[:rank]
    if np.linalg.norm(values - basis @ coefficients) > 1.0e-10 * max(np.linalg.norm(values), 1.0):
        raise RuntimeError("the compressed context functions do not reproduce the originals")
    return basis, coefficients


@dataclass(frozen=True)
class TraitInputs:
    """What a device needs for the rows of its variants and their sums."""
    rows: np.ndarray                    # retained people, as positions in the genotype file
    mean: np.ndarray                    # of each variant's column-5 allele count, and the factor that standardizes it
    inverse_sd: np.ndarray
    study: StudyDesign
    axes: TraitAxes
    pairs: ContextPairIndex
    linear: tuple[np.ndarray, np.ndarray]     # span of phi_q, then d_h phi_q
    square: tuple[np.ndarray, np.ndarray]     # span of phi_q phi_r, then d_h phi_q phi_r
    weighted: np.ndarray | None               # people x T, eps y (person-level sums)
    others: np.ndarray | None = None          # people x (functions x T), what relatives add to f eps y
    related: bool = False                     # return L of every variant, for the products of related people

    @property
    def values(self) -> int:
        """Float64 values per variant that a block holds at once, counted generously."""
        q, traits = self.study.basis.shape[1], self.study.phenotypes.shape[1]
        fixed, functions, pairs = self.study.fixed.shape[1], 1 + self.study.residual.shape[1], len(self.pairs)
        scored = self.linear[0].shape[1] * (fixed + traits) + q * traits + 2 * self.square[0].shape[1]
        return (3 * scored + 5 * functions * q * (fixed + q) + 4 * pairs * (traits + functions)
                + (4 * functions * (pairs + q * traits) if self.weighted is not None else 0)
                + (3 * q * self.others.shape[1] if self.others is not None else 0))

    def block_width(self, free_bytes: int, n_total: int) -> int:
        """Variants per block on a device with `free_bytes` of memory (0: the CPU)."""
        if not free_bytes:
            return CPU_BLOCK
        n = self.rows.size
        columns = (self.study.basis.shape[1] + self.study.fixed.shape[1] + 2 * self.linear[0].shape[1]
                   + self.square[0].shape[1] + 2 * self.study.phenotypes.shape[1]
                   + (0 if self.others is None else self.others.shape[1]))
        fixed = 16 * n * columns + (3 << 30)
        each = (n_total + 4 * n) // 4 + 3 * min(n, PERSON_CHUNK) + 8 * self.values
        return block_width(free_bytes, fixed=fixed, each=each, widest=WIDEST_BLOCK, less="Give fewer traits at a time",
                           what=f"the trait pass for {n:,} people and {self.study.phenotypes.shape[1]} traits")


class _Worker:
    """The work on one device. Its methods run on the device's own thread."""

    def __init__(self, inputs: TraitInputs, device: str, n_total: int, keep_rows: bool) -> None:
        self.inputs, self.keep_rows = inputs, keep_rows
        self.p = open_products(device, n_total, inputs.rows)
        xp = self.xp = self.p.xp
        study, axes = inputs.study, inputs.axes
        # Two words for the products of three or four functions of a person, where an outlier dwarfs everyone else.
        self.columns = [self.p.columns(study.basis, study.phenotypes),
                        self.p.columns(study.fixed, inputs.linear[0], parts=2)]
        self.person = None
        if inputs.weighted is not None:
            self.columns.append(self.p.columns(inputs.linear[0], inputs.weighted))
            if inputs.others is not None:
                self.columns.append(self.p.columns(study.basis, inputs.others))
            self.person = xp.zeros((study.phenotypes.shape[1], 1 + study.residual.shape[1], len(inputs.pairs),
                                    axes.weights.shape[1]))
        self.squares = self.p.columns(inputs.square[0], parts=2)
        self.linear, self.square = xp.asarray(inputs.linear[1].T), xp.asarray(inputs.square[1].T)
        self.compressed = xp.asarray(study.compressed_residual)[:, None]
        self.sums = GeneticSums(xp, len(axes.group_labels), axes.weights.shape[1], inputs.pairs,
                                study.phenotypes.shape[1], study.residual.shape[1])
        self.missing_calls = 0

    def block(self, start: int, packed: np.ndarray):
        """Add the variants start, start + 1, ...; returns their order, their rows (host arrays, variants last) if kept, and with
        related people their genotypes and L in the order of the file."""
        inputs, xp = self.inputs, self.xp
        order = start + np.argsort(inputs.axes.groups[start: start + len(packed)], kind="stable")
        block = self.p.block(packed, order - start)
        self.missing_calls += int((self.p.n - block.observed).sum())
        block = replace(block, mean=inputs.mean[order], inverse_sd=inputs.inverse_sd[order])
        weights = xp.asarray(inputs.axes.weights[order])
        q, r = self.sums.q, self.sums.r
        contexts, fixed = inputs.study.basis.shape[1], inputs.study.fixed.shape[1]
        functions = 1 + inputs.study.residual.shape[1]

        values = self.p.transpose(block, self.squares, *self.columns)                             # decoded once
        squares = next(values)
        scores = next(values)                                                                     # T x Q x variants
        cross = (self.linear @ next(values).reshape(self.linear.shape[1], -1)).reshape(functions, contexts, fixed, block.width)
        if self.person is not None:
            weighted = xp.moveaxis(next(values), 1, 0)                                            # span x T x variants
            weighted = (self.linear @ weighted.reshape(self.linear.shape[1], -1)).reshape(functions, contexts, *weighted.shape[1:])
            weighted = xp.concatenate([weighted[1:], weighted[:1]])                               # d_1, ..., d_H, 1
            if inputs.others is not None:
                more = next(values)                                                               # (functions x T) x Q x variants
                weighted = weighted + more.reshape(functions, -1, *more.shape[1:]).swapaxes(1, 2)
            self.person += _person_level.scored_products(xp, scores, weighted, weights, (q, r))
            del weighted
        squares = self.square @ self.p.transpose_squares(block, self.squares, squares)[0]
        squares = squares.reshape(functions, q.size, -1)

        toward = None
        if inputs.related:
            toward = self.p.to_host(cross[0])[..., np.argsort(order)]
        half = cross[1:] - 0.5 * (self.compressed @ cross[:1])                                    # Y: H x Q x R x variants
        left = xp.ascontiguousarray(xp.moveaxis(cross[0], -1, 0))                                 # L: variants x Q x R
        half = xp.ascontiguousarray(half.transpose(0, 3, 2, 1))                                   # H x variants x R x Q
        del cross
        information = squares[0] - (left @ left.swapaxes(1, 2))[:, q, r].T
        mixed = left @ half                                                                       # L_q'Y_hr
        residual = squares[1:] - (mixed[:, :, q, r] + mixed[:, :, r, q]).swapaxes(1, 2)
        self.sums.add(scores, information, residual, weights, inputs.axes.groups[order])
        rows = [self.p.to_host(row) for row in (scores, information, residual)] if self.keep_rows else None
        return order, rows, packed, toward

    def parts(self) -> list[np.ndarray]:
        """The sums of this device's variants."""
        parts = self.sums.parts + ([] if self.person is None else [self.person])
        return [self.p.to_host(part) for part in parts]


def generalized_gxe_trait_pass(
    genotypes, *, sample_indices: object, affine_mean: object, affine_inverse_scale: object, basis: object,
    fixed_basis: object, phenotypes: object, residual_basis: object, annotations: object, annotation_names: Sequence[str],
    variant_group_ids: object, group_labels: Sequence[str], trait_ids: Sequence[str], residual_names: Sequence[str],
    person_level: bool = True, per_variant: bool | None = None, devices: Sequence[str] = ("cpu",), free_bytes: int = 0,
    variant_block_width: int | None = None, reader_threads: int = 4, span_relative_tolerance: float | None = None,
    relatives: Relatives | None = None, log: Callable[[str], None] = lambda text: None,
) -> tuple[GeneralizedGxETraitSummary, dict[str, object]]:
    """The trait summary of a study, and a report of the run.

    `genotypes` is a `summit.core.genotype` BedFile or PgenFile; `sample_indices` are the study's people in it, and
    `affine_mean`, `affine_inverse_scale` the standardization of the reference (of the .bim column-5 allele, .pvar ALT).
    `devices` are "cpu" or GPUs with `free_bytes` of memory each. `person_level` adds the sums that give the N x E
    coefficients their standard errors. `per_variant` keeps the rows of every variant, with which the summary can be
    formed again for other annotations or fewer variants; by default they are kept when they take up to 4 GiB.
    `relatives` lists the pairs of related people by position in `sample_indices`.
    """
    began = time.perf_counter()
    variants, n_total = genotypes.n_variants, genotypes.n_samples
    rows = np.asarray(sample_indices)
    if rows.ndim != 1 or rows.dtype.kind not in "iu" or rows.size < 2:
        raise ValueError("sample_indices must be a nonempty integer vector")
    rows = rows.astype(np.int64)
    if np.any(rows[1:] <= rows[:-1]) or rows[0] < 0 or rows[-1] >= n_total:
        raise ValueError("sample indices must be strictly increasing and in range")
    mean, inverse = (np.asarray(value, dtype=np.float64) for value in (affine_mean, affine_inverse_scale))
    if (mean.shape != (variants,) or inverse.shape != (variants,) or not np.all(np.isfinite(mean))
            or not np.all(np.isfinite(inverse)) or np.any(inverse <= 0.0)):
        raise ValueError("affine genotype vectors are invalid")
    annotations = weights_of_varying_variants(annotations, mean, inverse)    # as the reference counts them
    study = StudyDesign.of(basis, fixed_basis, phenotypes, residual_basis)
    if study.basis.shape[0] != rows.size:
        raise ValueError("study matrices do not match the selected sample count")
    phi, y, d = study.basis, study.phenotypes, study.residual
    axes = TraitAxes.of(variants, y.shape[1], d.shape[1], annotations=annotations, annotation_names=annotation_names,
                        variant_group_ids=variant_group_ids, group_labels=group_labels, trait_ids=trait_ids,
                        residual_names=residual_names)
    if np.any(axes.weights.sum(axis=0) <= 0.0):
        raise ValueError("every annotation needs a variant with a positive weight")
    pairs = ContextPairIndex(phi.shape[1])
    q, r, kernel_factor = _pair_arrays(pairs)
    functions = [np.ones(rows.size), *d.T]                              # the multipliers of each context (pair)
    products = phi[:, q] * phi[:, r]
    linear = column_span(np.column_stack([f[:, None] * phi for f in functions]), span_relative_tolerance)
    square = column_span(np.column_stack([f[:, None] * products for f in functions]), span_relative_tolerance)
    del products
    others = None
    if person_level:
        f, eps, s_ff, w_fh = _person_level.diagonal_aggregates(y, d)
        if relatives is not None and relatives.pairs:
            extra, s_ff, w_fh = _related.person_level(relatives, y, d, f, eps, s_ff, w_fh)
            others = np.zeros((rows.size, extra[0].size))
            others[relatives.people] = extra.reshape(len(extra), others.shape[1])
    used = np.any(axes.weights > 0.0, axis=1)
    features = None if relatives is None else _related.FeaturePairs(
        relatives, rows, study.fixed, [phi], len(allowed_cpus()), residual=d)
    inputs = TraitInputs(rows, mean, inverse, study, axes, pairs, linear, square, eps * y if person_level else None, others,
                         features is not None)

    row_bytes = 8 * variants * (y.shape[1] * phi.shape[1] + len(pairs) * (1 + d.shape[1]))
    keep = row_bytes <= ROW_LIMIT if per_variant is None else bool(per_variant)
    if per_variant is None and not keep:
        log(f"the per-variant rows ({row_bytes / 2**30:.0f} GiB) are not kept; to fit fewer SNPs, run the trait pass on "
            "them (snps, exclude_snps), or ask for the rows (per_variant=True)")
    kept = [np.empty((variants, *shape)) for shape in
            ((phi.shape[1], y.shape[1]), (len(pairs),), (len(pairs), d.shape[1]))] if keep else None

    def store(result) -> None:
        order, values, packed, toward = result
        for whole, value in zip(kept or (), values or ()):
            whole[order] = value.transpose()
        if features is not None:
            block = slice(order.min(), order.max() + 1)
            features.add(packed, mean[block], (inverse * used)[None, block], [toward * used[block]])

    width = int(variant_block_width) if variant_block_width else inputs.block_width(int(free_bytes), n_total)
    if width < 1:
        raise ValueError("variant_block_width must be positive")
    pipeline = BlockPipeline(devices, lambda index: _Worker(inputs, devices[index], n_total, keep), genotypes,
                             reader_threads=reader_threads)
    try:
        for start in range(0, variants, width):
            stop = min(variants, start + width)
            if keep or used[start:stop].any():
                pipeline.submit(start, stop, lambda worker, packed, start=start: worker.block(start, packed), then=store)
        parts = [sum(values) for values in zip(*pipeline.each(lambda worker: worker.parts()))]
        missing_calls = sum(worker.missing_calls for worker in pipeline.workers)
        evidence = pipeline.evidence()
    finally:
        pipeline.close()

    sums = GeneticSums(np, len(axes.group_labels), axes.weights.shape[1], pairs, y.shape[1], d.shape[1])
    sums.parts = parts[:3]
    person = None, None
    if person_level:
        person = (_person_level.moments_of(s_ff, parts[3], w_fh, annotation_masses(axes.weights), kernel_factor),
                  array_sha256(axes.weights))
    moments = study.moments()
    if features is not None:
        found = features.kernels([(0, pair.q, pair.r, pair.kernel_factor) for pair in pairs.entries])
        moments["related"] = _related.RelatedMoments(
            **found.entry(0, log), rhs=found.products(y, y), gram=found.gram(),
            fourth_moments=_related.fourth_moments(relatives, kernel_factor * phi[:, q] * phi[:, r]))
        if others is not None:
            others = others.reshape(rows.size, -1, y.shape[1])
            in_pairs = [found.products(f[:, [h]] * eps * y + others[:, h], y)[:len(pairs)] for h in range(f.shape[1])]     # of y_fc
            y_fc = person[0].y_fc.reshape(*person[0].y_fc.shape[:2], -1, len(pairs)) - np.transpose(in_pairs, (2, 0, 1))[:, :, None]
            person = replace(person[0], y_fc=y_fc.reshape(person[0].y_fc.shape)), person[1]
    statistics = None if kept is None else GeneralizedGxEPerVariantTraitStatistics(
        *kept, person_level=person[0], person_level_annotations=person[1], **moments)
    summary = axes.summary(moments, sums, n_samples=rows.size, per_variant=statistics, person=person)
    return summary, {
        "backend": "summit.core.products", "genotype_passes": 1, "variant_block_width": width,
        "missing_genotype_calls": missing_calls, "linear_columns": phi.shape[1] * y.shape[1]
        + linear[0].shape[1] * (study.fixed.shape[1] + (y.shape[1] if person_level else 0)),
        "fixed_multiplier_rank": linear[0].shape[1], "square_multiplier_rank": square[0].shape[1],
        "per_variant_rows": keep, "wall_seconds": time.perf_counter() - began, **evidence,
    }


__all__ = ["column_span", "generalized_gxe_trait_pass"]
