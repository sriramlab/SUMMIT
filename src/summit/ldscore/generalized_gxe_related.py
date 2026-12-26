"""Related people in a reference of the G×E model with several contexts (--pairs).

A trait summary records what the listed pairs of its people contribute to the products of the kernels (`summit.context.related`),
which is all that a fit to the reference's own people needs. When a trait was measured in other people, or in some of them, the
Gram of the fit comes from the reference, and the products of the reference's own related people have to leave it. `reference_pairs`
forms them in one more pass over the genotypes, and `leave_pairs_out` takes them off the numerators of a reference. The numerators
are sums over variants, and the part of the pairs is the same for every unit of annotation mass (`summit.context.related`).
"""
from __future__ import annotations

import warnings
from typing import Any, Callable, Sequence

import numpy as np

from ..context.related import FeaturePairs
from ..context.spec import ContextPairIndex
from ..core.blocks import BlockPipeline, block_width
from ..core.products import PERSON_CHUNK, open_products
from ..core.relatives import Relatives
from ..core.runtime import allowed_cpus

WIDEST_BLOCK, CPU_BLOCK = 16384, 2048   # variants


class _Worker:
    """U'(phi_q g_j) of the variants on one device."""

    def __init__(self, device: str, n_total: int, rows: np.ndarray, basis: np.ndarray, fixed: np.ndarray) -> None:
        self.p = open_products(device, n_total, rows)
        self.columns = self.p.columns(fixed, basis, parts=2)

    def cross(self, packed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        block = self.p.block(packed)
        return packed, block.mean, self.p.to_host(next(self.p.transpose(block, self.columns)))


def reference_pairs(relatives: Relatives, genotypes, *, rows: np.ndarray, inverse_sd: np.ndarray, basis: np.ndarray, fixed: np.ndarray,
                    annotations: np.ndarray, devices: Sequence[str] = ("cpu",), free_bytes: int = 0, reader_threads: int = 4,
                    log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """What a reference says about its related people (`relatives`, by position in `rows`): their number, and the sums over them of
    the products of the kernels, "gram". `inverse_sd` and `annotations` (0 for a variant without variation) are the reference's."""
    pairs = ContextPairIndex(basis.shape[1])
    features = FeaturePairs(relatives, rows, fixed, [basis], len(allowed_cpus()))
    scale = np.where(np.any(annotations > 0.0, axis=1), inverse_sd, 0.0)
    q, r, n, variants = basis.shape[1], fixed.shape[1], rows.size, genotypes.n_variants
    width = CPU_BLOCK if not free_bytes else block_width(
        free_bytes, fixed=16 * n * (r + 2 * q) + (3 << 30),
        each=(genotypes.n_samples + 4 * n) // 4 + 3 * min(n, PERSON_CHUNK) + 24 * q * r, widest=WIDEST_BLOCK,
        what=f"the related people among {n:,}", less="Run it on the CPU")
    if relatives.pairs:
        pipeline = BlockPipeline(devices, lambda index: _Worker(devices[index], genotypes.n_samples, rows, basis, fixed), genotypes,
                                 reader_threads=reader_threads)
        try:
            for start in range(0, variants, width):
                own = scale[start: start + width]
                pipeline.submit(start, start + len(own), lambda worker, packed: worker.cross(packed),
                                then=lambda found, own=own: features.add(found[0], found[1], own[None], [found[2] * (own > 0)]))
            pipeline.wait()
            pipeline.evidence()
        finally:
            pipeline.close()
    found = features.kernels([(0, pair.q, pair.r, pair.kernel_factor) for pair in pairs.entries])
    return {**found.entry(0, log), "gram": found.gram().tolist()}


def leave_pairs_out(reference, gram: np.ndarray):
    """`reference` (a GeneralizedGxEVariantReferenceArtifactV1) without the pairs whose products of the kernels are `gram`, for a fit.
    The scores of single variants, from which a fit on fewer variants starts, keep them."""
    from .generalized_gxe_reference_v1 import derive_generalized_gxe_reference_v1

    classes, gram = len(reference.component_index.annotation_names), np.asarray(gram, dtype=np.float64)
    shares = np.kron(np.ones((classes, classes)), gram)
    width = lambda masses: np.repeat(masses, len(gram), axis=-1)
    scale = float(reference.residual_rank) ** 2
    kept, source = width(reference.annotation_masses), width(reference.source_masses)
    of = lambda rows: rows[..., :, None] * source * shares / scale          # in the numerators, for target masses `rows`
    directed = reference.directed_numerator - of(kept)
    arrays = {"directed_numerator": directed, "symmetric_numerator": 0.5 * (directed + directed.T),
              "genetic_gram": reference.genetic_gram - shares,
              "block_directed_numerator": reference.block_directed_numerator - of(width(reference.block_annotation_mass)),
              "deleted_genetic_gram": None}
    if reference.source_directed_numerator is not None:
        arrays["source_directed_numerator"] = reference.source_directed_numerator - of(source)
    if reference.probe_directed_numerator is not None:
        arrays["probe_directed_numerator"] = reference.probe_directed_numerator - of(kept)
    return derive_generalized_gxe_reference_v1(reference, arrays=arrays, manifest_updates={"relatives_left_out": True})


def without_relatives(reference, trait, *, itself: bool, within: bool):
    """`reference` as a fit to `trait` uses it. The two agree on their related people when the trait was measured in the reference's
    own people (`itself`); a study in other people, or in some of them (`within`), needs those of the reference."""
    if reference.manifest.get("relatives_left_out"):
        return reference
    listed, own = reference.manifest.get("relatives"), trait.related
    if (itself or within) and listed is not None and own is None:
        raise ValueError("the reference leaves out related people (pairs), and the trait summary was made without them; make it again "
                         "with the same pairs")
    if itself and listed is not None and listed["pairs_sha256"] != own.pairs_sha256:
        raise ValueError("the reference and the trait summary were made with different pairs of related people")
    if within and listed is None and own is not None:
        raise ValueError("the trait was measured in some of the reference's people and leaves out their related people; build the "
                         "reference with the same pairs, so that its own can be left out too")
    if not itself and (listed is None) != (own is None):
        without, with_ = ("reference", "trait summary") if listed is None else ("trait summary", "reference")
        warnings.warn(f"the {with_} leaves out related people and the {without} was made without pairs, which is right only when its "
                      "own people are unrelated; otherwise make it again with its own pairs", stacklevel=2)
    gram = listed["gram"] if listed is not None else own.gram[:own.genetic, :own.genetic] if itself and own is not None else None
    return reference if gram is None or not np.any(gram) else leave_pairs_out(reference, gram)
