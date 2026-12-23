"""Descriptor-owned native generalized per-variant GxE LD-score execution."""

from __future__ import annotations

from dataclasses import dataclass
import sys
import threading
import time
from types import MappingProxyType
from typing import Any, Mapping, Sequence, TextIO
import warnings

import numpy as np

from summit.context.masses import annotation_masses as annotation_masses_of
from summit.context.spec import (
    ContextComponentIndex,
    ContextPairIndex,
)
from summit.core.genotype import BedFile, ParallelReader, PgenFile
from summit.core.products import FINE, STANDARD
from summit.ldscore.generalized_gxe_device import GeneralizedGxEDeviceEngine, device_inputs
from summit.ldscore.generalized_gxe_pass2 import build_pair_product_plan
from summit.ldscore.generalized_gxe_control_variate import apply_control_variate
from summit.ldscore.generalized_gxe_third_moments import THIRD_MOMENT_ARRAY_NAMES
from summit.ldscore.generalized_gxe_variant import (
    GeneralizedGxEWorkPlan,
    GlobalVariantProbeSpec,
    context_product_families,
)

# Agreement required between supplied and exact annotation masses: rounding of another summation order
# (a few units in the last place over millions of SNPs), far below any real mismatch of annotations.
_MASS_RELATIVE_TOLERANCE = 1e-12


Array = np.ndarray


def _readonly(value: Array) -> Array:
    value.setflags(write=False)
    return value


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class GeneralizedGxENativeResult:
    # The per-SNP panel (M x P x C), or None when the run kept only its sums
    # within variant groups (group_directed_numerator).
    directional_ldscores: Array | None
    directed_numerator: Array
    symmetric_numerator: Array
    genetic_gram: Array
    same_person: Array
    annotation_masses: Array
    affine_mean: Array
    affine_inverse_scale: Array
    component_kernel_diagonal: Array | None
    contextual_sources: Array | None
    base_sources: Array | None
    pair_table: tuple[tuple[int, int], ...]
    component_table: tuple[tuple[int, int], ...]
    residual_rank: int
    genotype_scale: Mapping[str, str]
    ledger: Mapping[str, Any]
    telemetry: Mapping[str, Any]
    presymmetry_absolute_error: float
    presymmetry_relative_error: float
    trait_scores: Array | None = None
    trait_residual_information: Array | None = None
    # Per-probe-column directed numerators (B x C x C) whose mean over the
    # probes is directed_numerator; present when the plan asked for the
    # probe-column diagnostic.
    probe_directed_numerator: Array | None = None
    # Sums of the annotation-weighted per-SNP rows within the requested
    # variant groups (G x C x C, the delete-block numerators of the fit) and
    # the group of each variant (M,); None when no groups were requested.
    group_directed_numerator: Array | None = None
    variant_group_ids: Array | None = None
    # The variant layer (variant_strata > 0): each SNP's intercept entries
    # L_j[(0,0), (l,(0,0))] (M x K), its stratum in each annotation (M x K,
    # -1 where its weight is zero), the minor-allele-frequency edges of the
    # strata (partitions x K x (S - 1)) and the sums of the
    # annotation-weighted rows within the strata (partitions x K x S x P x C),
    # with the partition of each variant (M,).
    variant_intercept: Array | None = None
    variant_stratum: Array | None = None
    variant_stratum_edges: Array | None = None
    stratum_directed_numerator: Array | None = None
    variant_partition_ids: Array | None = None
    # Third moments (planned with the variant layer and at least 4 probes):
    # per partition h, unbiased probe estimates of tr(K_a K_b K_c)
    # (partitions x K x K x K) and tr(K_a K_b) (partitions x K x K) from the
    # unprojected pass-1 sketches, and tr(K_a) (partitions x K, exact), with
    # K_a = X^h diag(A_a) X^h' over the standardized genotypes of h's SNPs;
    # and the three-person sum over partitions without each probe in turn
    # (B x K x K x K), for the delete-one-probe jackknife.
    third_moment_cubic: Array | None = None
    third_moment_square: Array | None = None
    third_moment_trace: Array | None = None
    third_moment_probe_deleted: Array | None = None


def generalized_gxe_performance_ledger_from_native(
    result: GeneralizedGxENativeResult,
) -> dict[str, Any]:
    """Return the closed artifact performance ledger from measured native data."""
    if not isinstance(result, GeneralizedGxENativeResult):
        raise TypeError("result must be a GeneralizedGxENativeResult")
    telemetry = dict(result.telemetry)
    phases = {"pass1", "barrier", "pass2", "finalize"}
    wall = dict(telemetry.get("phase_wall_seconds", {}))
    cpu = dict(telemetry.get("phase_cpu_seconds", {}))
    if set(wall) != phases or set(cpu) != phases:
        raise ValueError("native telemetry lacks the four measured phases")
    for name, values in (("wall", wall), ("CPU", cpu)):
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or value < 0.0
            for value in values.values()
        ):
            raise ValueError(f"native {name} phase telemetry is invalid")
    dimensions = telemetry.get("gemm_dimensions")
    if not isinstance(dimensions, list):
        raise ValueError("native telemetry lacks GEMM dimensions")
    return {
        "backend": str(telemetry["backend"]),
        "threads": int(telemetry["blas_threads"]),
        "affinity": dict(telemetry.get("affinity", {})),
        "numa_evidence": dict(telemetry.get("numa_evidence", {})),
        "phase_wall_seconds": {name: float(wall[name]) for name in sorted(phases)},
        "phase_cpu_seconds": {name: float(cpu[name]) for name in sorted(phases)},
        "bytes_read": int(telemetry["logical_genotype_bytes_read"]),
        "gemm_dimensions": [dict(value) for value in dimensions],
        "peak_rss_bytes": int(telemetry["peak_rss_bytes"]),
        "output_bytes": int(telemetry["output_bytes"]),
    }


class InvariantVariantsWarning(UserWarning):
    """Variants without variation among the reference's people take part in its annotation masses."""


class GeneralizedGxENativeBEDExecutor:
    """Validate and run the single-owner native two-pass context.

    The genotypes are open PLINK 1 files, given by their descriptors, which
    the native context duplicates and maps; or a reader of
    summit.core.genotype (BedFile, PgenFile), which serves the same records.
    """

    def __init__(
        self,
        *,
        stable_descriptors: Mapping[str, int] | None = None,
        genotypes: BedFile | PgenFile | None = None,
        row_selection: Sequence[int] | Array | None,
        ddof: int,
        basis: Array,
        fixed_effect_basis: Array,
        annotations: Array,
        annotation_names: Sequence[str],
        annotation_masses: Sequence[float] | Array,
        probe_spec: GlobalVariantProbeSpec,
        work_plan: GeneralizedGxEWorkPlan,
        probe_tile_width: int | None = None,
        source_probe_tile_width: int | None = None,
        same_person_sample_tile_width: int = 4096,
        threads: int | None = None,
        decode_threads: int | None = None,
        retain_base_sources: bool = False,
        publish_component_kernel_diagonal: bool = False,
        retain_contextual_sources: bool = False,
        backend: str = "dense",
        qualification_fault_injection: Mapping[str, Any] | None = None,
        native_module: Any | None = None,
        variant_start: int = 0,
        phenotypes: Array | None = None,
        residual_basis: Array | None = None,
        publish_directional_panel: bool | None = None,
        variant_group_ids: Sequence[int] | Array | None = None,
        variant_group_count: int | None = None,
        variant_partition_ids: Sequence[int] | Array | None = None,
        variant_strata: int = 0,
        devices: Sequence[str] = (),
    ) -> None:
        """``devices`` names the devices that form the genotype products
        (summit.ldscore.generalized_gxe_device), for example ("cuda:0",
        "cuda:1"); the plan must budget as many. Empty: the native kernels.

        ``publish_directional_panel`` keeps the M x P x C per-SNP panel;
        None follows the work plan (``write_directional_panel``). Without it
        the run never holds the panel. ``variant_group_ids`` (one group in
        ``0..variant_group_count-1`` per variant, the jackknife blocks) adds
        every per-SNP row, weighted by its annotations, to the C x C sum of
        its group; the plan must budget the same number of groups
        (``num_inference_blocks``). Each cell sums its variants in order, so
        the sums do not depend on the tile width or the thread count.

        ``variant_strata`` > 0 also forms the variant layer (see
        GeneralizedGxENativeResult) with that many minor-allele-frequency
        strata per partition and annotation; ``variant_partition_ids`` give
        each variant's partition 0..partitions-1 (its chromosome). The plan
        must budget the same strata and partitions. A plan with
        ``third_moments`` (the default with a variant layer) also forms the
        third-moment traces of every partition; each partition's variants
        must then be contiguous.
        """
        if (stable_descriptors is None) == (genotypes is None):
            raise TypeError("give either stable_descriptors or a genotypes reader")
        descriptors = dict.fromkeys((".bed", ".bim", ".fam"), -1)
        if genotypes is None:
            if not isinstance(stable_descriptors, Mapping):
                raise TypeError("stable_descriptors must be a mapping")
            for suffix in descriptors:
                value = stable_descriptors.get(suffix)
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"stable descriptor {suffix!r} is unavailable")
                descriptors[suffix] = value
        elif backend != "dense":
            raise ValueError("a genotypes reader needs the dense backend")
        if ddof not in {0, 1}:
            raise ValueError("ddof must be zero or one")
        if not isinstance(probe_spec, GlobalVariantProbeSpec):
            raise TypeError("probe_spec must be a GlobalVariantProbeSpec")
        if not isinstance(work_plan, GeneralizedGxEWorkPlan):
            raise TypeError("work_plan must be a GeneralizedGxEWorkPlan")
        if work_plan.descriptor.get("format") != ("pgen" if isinstance(genotypes, PgenFile) else "bed"):
            raise ValueError("the work plan is for another genotype format")
        if work_plan.descriptor.get("planned_complete_passes") != 2:
            raise ValueError("native work plan must require exactly two passes")

        basis_value = np.array(basis, dtype=np.float64, order="F", copy=True)
        fixed_value = np.array(
            fixed_effect_basis, dtype=np.float64, order="F", copy=True
        )
        annotation_value = np.array(
            annotations, dtype=np.float64, order="C", copy=True
        )
        masses = np.array(annotation_masses, dtype=np.float64, copy=True)
        if basis_value.ndim != 2 or fixed_value.ndim != 2:
            raise ValueError("basis and fixed_effect_basis must be matrices")
        n, q = basis_value.shape
        if fixed_value.shape[0] != n:
            raise ValueError("fixed_effect_basis has the wrong sample axis")
        if annotation_value.ndim != 2:
            raise ValueError("annotations must be a matrix")
        m, k = annotation_value.shape
        if isinstance(variant_start, bool) or not isinstance(variant_start, int) or variant_start < 0:
            raise ValueError("variant_start must be a nonnegative integer")
        if (phenotypes is None) != (residual_basis is None):
            raise ValueError("phenotypes and residual_basis must be supplied together")
        trait_count = residual_count = 0
        if phenotypes is not None:
            phenotype_value = np.asarray(phenotypes, dtype=np.float64, order="F")
            residual_value = np.asarray(residual_basis, dtype=np.float64, order="F")
            if (phenotype_value.ndim != 2 or residual_value.ndim != 2
                    or phenotype_value.shape[0] != n or residual_value.shape[0] != n
                    or phenotype_value.shape[1] < 1 or residual_value.shape[1] < 1
                    or not np.isfinite(phenotype_value).all()
                    or not np.isfinite(residual_value).all()):
                raise ValueError("invalid fused trait input dimensions or values")
            trait_count, residual_count = phenotype_value.shape[1], residual_value.shape[1]
        if (work_plan.dimensions.get("T", 0) != trait_count
                or work_plan.dimensions.get("H", 0) != residual_count):
            raise ValueError("work plan does not cover the requested fused trait statistics")
        plan_panel = bool(work_plan.tiling.get("directional_panel", True))
        if publish_directional_panel is None:
            publish_directional_panel = plan_panel
        if not isinstance(publish_directional_panel, bool):
            raise ValueError("publish_directional_panel must be boolean or None")
        if publish_directional_panel and not plan_panel:
            raise MemoryError(
                "work plan does not admit the per-SNP directional panel; plan "
                "with write_directional_panel=True"
            )
        group_ids: Array | None = None
        group_count = 0
        if variant_group_ids is None:
            if variant_group_count is not None:
                raise ValueError("variant_group_count needs variant_group_ids")
        else:
            raw_groups = np.asarray(variant_group_ids)
            if raw_groups.shape != (m,) or raw_groups.dtype.kind not in "iu":
                raise ValueError(
                    "variant_group_ids must be an integer vector with one "
                    "group per variant"
                )
            group_ids = np.array(raw_groups, dtype=np.int64, order="C", copy=True)
            if variant_group_count is None:
                group_count = int(group_ids.max()) + 1 if m else 0
            else:
                group_count = _positive_int("variant_group_count", variant_group_count)
            if np.any(group_ids < 0) or np.any(group_ids >= group_count):
                raise ValueError("variant_group_ids are outside 0..variant_group_count-1")
            group_ids.setflags(write=False)
        partition_ids: Array | None = None
        partition_count = 0
        if isinstance(variant_strata, bool) or not isinstance(variant_strata, int) or not 0 <= variant_strata <= 255:
            raise ValueError("variant_strata must be an integer from 0 to 255")
        if variant_strata:
            raw_partitions = np.asarray(variant_partition_ids)
            if raw_partitions.shape != (m,) or raw_partitions.dtype.kind not in "iu":
                raise ValueError("variant_partition_ids must be an integer vector with one partition per variant")
            partition_ids = np.array(raw_partitions, dtype=np.int64, order="C", copy=True)
            if m and partition_ids.min() < 0:
                raise ValueError("variant_partition_ids must be nonnegative")
            partition_count = int(partition_ids.max()) + 1 if m else 0
            partition_ids.setflags(write=False)
        elif variant_partition_ids is not None:
            raise ValueError("variant_partition_ids need variant_strata > 0")
        if (int(work_plan.dimensions.get("S", 0)) != variant_strata
                or int(work_plan.dimensions.get("partitions", 0)) != partition_count):
            raise ValueError(
                "work plan does not budget the requested variant layer "
                "(variant_layer_strata and num_variant_partitions must match)"
            )
        if int(work_plan.dimensions.get("J", 0)) != group_count:
            raise ValueError(
                "work plan does not budget the requested variant group sums "
                "(num_inference_blocks must equal the number of groups)"
            )
        names = tuple(str(name) for name in annotation_names)
        if len(names) != k or masses.shape != (k,):
            raise ValueError("annotation names or masses are mis-sized")
        if not (
            np.all(np.isfinite(basis_value))
            and np.all(np.isfinite(fixed_value))
            and np.all(np.isfinite(annotation_value))
            and np.all(np.isfinite(masses))
        ):
            raise ValueError("native scientific inputs must be finite")
        if np.any(annotation_value < 0.0) or np.any(masses <= 0.0):
            raise ValueError("annotations must be nonnegative with positive masses")
        # Masses are the correctly rounded column sums (summit.context.masses), so that a reference and a trait
        # summary carry the same bits. Callers that summed the weights another way (pairwise, long double, which is
        # plain double on some platforms) differ only in the last bits: such masses are replaced by the exact ones.
        observed_masses = annotation_masses_of(annotation_value)
        if not np.allclose(masses, observed_masses, rtol=_MASS_RELATIVE_TOLERANCE, atol=0.0):
            raise ValueError("annotation masses do not match annotations")
        masses = observed_masses
        pair_index = ContextPairIndex(q)
        component_index = ContextComponentIndex(names, pair_index)
        pairs = tuple((entry.q, entry.r) for entry in pair_index.entries)
        components = tuple(
            (entry.annotation_index, entry.pair_index)
            for entry in component_index.entries
        )
        pair_table = np.asarray(pairs, dtype=np.int64, order="C")
        component_table = np.asarray(components, dtype=np.int64, order="C")
        product_plan = build_pair_product_plan(q)
        offsets = [0]
        terms: list[tuple[int, int, int, int]] = []
        for row in product_plan.terms:
            for cell in row:
                terms.extend(term.to_tuple() for term in cell)
                offsets.append(len(terms))
        product_offsets = np.asarray(offsets, dtype=np.int64)
        product_terms = np.asarray(terms, dtype=np.int64, order="C")

        dimensions = dict(work_plan.dimensions)
        expected_dimensions = {
            "N": n,
            "M": m,
            "Q": q,
            "P": len(pairs),
            "K": k,
            "C": len(components),
            "B": probe_spec.probe_count,
        }
        for name, expected in expected_dimensions.items():
            if int(dimensions.get(name, -1)) != expected:
                raise ValueError(f"work plan dimension {name} does not match inputs")
        if work_plan.peak_resident_bytes > work_plan.memory_limit_bytes:
            raise MemoryError("native work plan exceeds its memory limit")
        # The native context runs the symmetric target layout: one GEMM
        # family per distinct nonzero product phi_a*phi_c plus a rank-R
        # correction. Its plan must budget that layout.
        tiling = work_plan.tiling
        if tiling.get("target_layout") != "symmetric":
            raise ValueError(
                "native execution requires a work plan with "
                "target_layout='symmetric'"
            )
        if tiling.get("probe_design", "dense") != "dense":
            raise NotImplementedError("only the dense probe design is implemented")
        target_precision = str(tiling.get("target_precision", "fp64"))
        if target_precision not in {"fp64", "fp32"}:
            raise NotImplementedError("target_precision must be 'fp64' or 'fp32'")
        devices = tuple(devices)
        if len(devices) != int(tiling.get("device_count", 0)):
            raise ValueError("work plan does not budget the requested devices (device_count must match)")
        if devices and backend != "dense":
            raise ValueError("devices replace the dense backend")
        target_person_chunk = 0
        if target_precision == "fp32" and not devices:
            if backend != "dense":
                raise ValueError(
                    "the FP32 target product needs the dense backend; plan "
                    "with target_precision='fp64' for the packed backend"
                )
            target_person_chunk = _positive_int(
                "target_person_chunk", int(tiling["target_person_chunk"])
            )
        probe_column_diagnostic = bool(tiling.get("probe_column_diagnostic", False))
        control_variate = bool(tiling.get("same_person_control_variate", False))
        family, family_count = context_product_families(basis_value)
        if family_count > int(tiling["target_family_count"]):
            raise ValueError(
                "work plan budgets fewer context product families than the basis has"
            )
        if retain_contextual_sources and (
            work_plan.peak_resident_bytes + 8 * n * k * q * probe_spec.probe_count
            > work_plan.memory_limit_bytes
        ):
            raise MemoryError(
                "memory limit does not admit retained contextual sources"
            )

        if threads is None:
            threads = 1
        threads = _positive_int("threads", threads)
        if decode_threads is None:
            decode_threads = threads
        decode_threads = _positive_int("decode_threads", decode_threads)
        planned_probe_tile_width = int(
            work_plan.tiling.get(
                "probe_tile_width",
                min(
                    probe_spec.probe_count,
                    int(work_plan.tiling["rhs_tile_columns"])
                    // int(work_plan.tiling["target_family_count"]),
                ),
            )
        )
        if probe_tile_width is None:
            probe_tile_width = planned_probe_tile_width
        probe_tile_width = _positive_int(
            "probe_tile_width", probe_tile_width
        )
        if probe_tile_width > probe_spec.probe_count:
            raise ValueError("probe tile exceeds the global probe count")
        if probe_tile_width != planned_probe_tile_width:
            raise ValueError("probe tile does not match the bounded work plan")
        planned_source_probe_tile_width = int(
            work_plan.tiling.get(
                "source_probe_tile_width", planned_probe_tile_width
            )
        )
        if source_probe_tile_width is None:
            source_probe_tile_width = planned_source_probe_tile_width
        source_probe_tile_width = _positive_int(
            "source_probe_tile_width", source_probe_tile_width
        )
        if source_probe_tile_width > probe_spec.probe_count:
            raise ValueError("source probe tile exceeds the global probe count")
        if source_probe_tile_width != planned_source_probe_tile_width:
            raise ValueError(
                "source probe tile does not match the bounded work plan"
            )
        source_annotation_batch_width = _positive_int(
            "source_annotation_batch_width",
            int(work_plan.tiling.get("source_annotation_batch_width", 1)),
        )
        target_annotation_batch_width = _positive_int(
            "target_annotation_batch_width",
            int(work_plan.tiling.get("target_annotation_batch_width", 1)),
        )
        sample_tile = _positive_int(
            "same_person_sample_tile_width", same_person_sample_tile_width
        )
        if not isinstance(retain_base_sources, bool):
            raise ValueError("retain_base_sources must be boolean")
        if not isinstance(publish_component_kernel_diagonal, bool):
            raise ValueError(
                "publish_component_kernel_diagonal must be boolean"
            )
        if not isinstance(retain_contextual_sources, bool):
            raise ValueError("retain_contextual_sources must be boolean")
        if backend not in {"dense", "packed"}:
            raise ValueError("backend must be 'dense' or 'packed'")
        fault_phase = "none"
        fault_row = -1
        fault_column = -1
        fault_delta = 0.0
        if qualification_fault_injection is not None:
            if not isinstance(qualification_fault_injection, Mapping):
                raise TypeError("qualification_fault_injection must be a mapping")
            fault = dict(qualification_fault_injection)
            if set(fault) != {"phase", "row", "column", "delta"}:
                raise ValueError("qualification fault injection has wrong fields")
            fault_phase = fault["phase"]
            fault_row = fault["row"]
            fault_column = fault["column"]
            fault_delta = fault["delta"]
            if (
                fault_phase not in {
                    "pass1_nn", "pass2_tn", "pass2_tn_left",
                    "pass2_tn_fp32_vendor", "pass2_correction_nn",
                }
                or isinstance(fault_row, bool)
                or not isinstance(fault_row, int)
                or fault_row < 0
                or isinstance(fault_column, bool)
                or not isinstance(fault_column, int)
                or fault_column < 0
                or isinstance(fault_delta, bool)
                or not isinstance(fault_delta, (int, float))
                or not np.isfinite(fault_delta)
                or float(fault_delta) == 0.0
                or backend != "dense"
            ):
                raise ValueError("qualification fault injection is invalid")
        if row_selection is None:
            rows = np.arange(n, dtype=np.int64)
        else:
            rows = np.asarray(row_selection, dtype=np.int64)
            if rows.ndim != 1 or rows.size != n:
                raise ValueError("row_selection must match the basis sample axis")
            rows = np.ascontiguousarray(rows)

        if native_module is None:
            from summit import gxeldcore as native_module
        context_type = getattr(
            native_module, "GeneralizedGxELDScoreDirectContext", None
        )
        if context_type is None:
            raise RuntimeError(
                "loaded native extension lacks generalized descriptor execution"
            )
        self._reader = None if genotypes is None else ParallelReader(genotypes, min(16, threads))
        self._context = context_type(
            genotypes=self._reader,
            bed_descriptor=descriptors[".bed"],
            bim_descriptor=descriptors[".bim"],
            fam_descriptor=descriptors[".fam"],
            row_sel=rows,
            ddof=ddof,
            basis=basis_value,
            fixed_effect_basis=fixed_value,
            annotations=annotation_value,
            annotation_masses=np.ascontiguousarray(masses),
            pair_table=pair_table,
            component_table=component_table,
            product_offsets=product_offsets,
            product_terms=product_terms,
            root_seed=probe_spec.root_seed,
            namespace_key=probe_spec.namespace_key,
            probe_offset=probe_spec.probe_offset,
            probe_count=probe_spec.probe_count,
            variant_block_width=int(work_plan.tiling["variant_block_width"]),
            source_probe_tile_width=source_probe_tile_width,
            source_annotation_batch_width=source_annotation_batch_width,
            probe_tile_width=probe_tile_width,
            target_annotation_batch_width=target_annotation_batch_width,
            same_person_sample_tile_width=sample_tile,
            max_workspace_bytes=work_plan.memory_limit_bytes,
            decode_threads=decode_threads,
            threads=threads,
            retain_base_sources=retain_base_sources,
            # The control variate reads the diagonals; they leave the result
            # unless the caller asked for them.
            publish_component_kernel_diagonal=(
                publish_component_kernel_diagonal or control_variate
            ),
            retain_contextual_sources=retain_contextual_sources,
            dense_blas_hybrid=backend == "dense",
            precompute_rhs=bool(work_plan.tiling["rhs_precomputed"]),
            qualification_fault_phase=fault_phase,
            qualification_fault_row=fault_row,
            qualification_fault_column=fault_column,
            qualification_fault_delta=float(fault_delta),
            variant_start=variant_start,
            variant_stop=variant_start + m,
            target_precision="fp64" if devices else target_precision,
            target_person_chunk=target_person_chunk,
            probe_column_diagnostic=probe_column_diagnostic,
        )
        if trait_count:
            self._context.enable_trait_statistics(phenotype_value, residual_value)
        if not publish_directional_panel or group_count:
            configure = getattr(self._context, "configure_variant_outputs", None)
            if configure is None:
                raise RuntimeError(
                    "loaded native extension cannot omit the per-SNP panel or "
                    "sum it within variant groups; rebuild the native module"
                )
            configure(
                publish_directional_panel=publish_directional_panel,
                variant_group_ids=(
                    group_ids if group_ids is not None
                    else np.zeros(0, dtype=np.int64)
                ),
                group_count=group_count,
            )
        if variant_strata:
            configure_layer = getattr(self._context, "configure_variant_layer", None)
            if configure_layer is None:
                raise RuntimeError(
                    "loaded native extension cannot form the variant layer; "
                    "rebuild the native module"
                )
            configure_layer(
                variant_partition_ids=partition_ids,
                partition_count=partition_count,
                strata_per_annotation=variant_strata,
            )
        third_moments = bool(work_plan.tiling.get("third_moments", False))
        if third_moments:
            configure_third = getattr(self._context, "configure_third_moments", None)
            if configure_third is None:
                raise RuntimeError(
                    "loaded native extension cannot form third moments; "
                    "rebuild the native module"
                )
            configure_third()
        if control_variate:
            configure_variate = getattr(
                self._context, "configure_same_person_control_variate", None
            )
            if configure_variate is None:
                raise RuntimeError(
                    "loaded native extension cannot form the same-person "
                    "control variate; rebuild the native module"
                )
            configure_variate()
        self._target_precision = target_precision
        self._engine = None
        if devices:
            self._engine = GeneralizedGxEDeviceEngine(
                devices,
                device_inputs(
                    genotypes=descriptors[".bed"] if genotypes is None else genotypes, variant_start=variant_start, rows=rows, ddof=ddof,
                    basis=basis_value, fixed=fixed_value, annotations=annotation_value, family=family,
                    product_offsets=product_offsets, product_terms=product_terms, probes=probe_spec.probe_count,
                    digits=STANDARD if target_precision == "fp32" else FINE,
                ),
                reader_threads=min(16, threads),
                scratch_bytes=int(tiling["device_scratch_bytes"]),
            )
            self._context.configure_device(self._engine)
        self._annotations = annotation_value
        self._control_variate = control_variate
        self._control_variate_threads = threads
        self._control_variate_ddof = ddof
        self._control_variate_inputs = (
            {
                "basis": basis_value,
                "masses": masses,
                "pairs": pair_table,
                "components": component_table,
            }
            if control_variate
            else None
        )
        self._third_moments = third_moments
        self._variant_strata = variant_strata
        self._variant_partition_ids = partition_ids
        self._publish_directional_panel = publish_directional_panel
        self._variant_group_ids = group_ids
        self._variant_group_count = group_count
        self._trait_count = trait_count
        self._residual_count = residual_count
        self._pairs = pairs
        self._components = components
        self._dimensions = expected_dimensions
        self._retain_base_sources = retain_base_sources
        self._publish_component_kernel_diagonal = (
            publish_component_kernel_diagonal
        )
        self._retain_contextual_sources = retain_contextual_sources
        self._backend = backend
        self._rhs_precomputed = bool(work_plan.tiling["rhs_precomputed"])
        self._probe_column_diagnostic = probe_column_diagnostic
        self._variant_block_width = int(
            work_plan.tiling["variant_block_width"]
        )

    def _apply_control_variate(
        self,
        raw: Mapping[str, Any],
        shapes: Mapping[str, tuple[int, ...]],
        *,
        residual_rank: int,
        invariant: Array,
        component_diagonal: Array,
        arrays: Mapping[str, Array | None],
    ) -> tuple[dict[str, Array | None], dict[str, Any]]:
        """Subtract the same-person control variate from every numerator
        (summit.ldscore.generalized_gxe_control_variate)."""
        inputs = self._control_variate_inputs
        k, b, n = shapes["control_variate_sources"]
        sources = np.asarray(raw["control_variate_sources"], dtype=np.float64)
        squares = np.asarray(raw["person_square_mass"], dtype=np.float64)
        if sources.size != k * b * n or squares.size != k * n:
            raise RuntimeError("native control-variate inputs have the wrong element count")
        # The sketches are stored annotation x probe x person; the view puts
        # them in the documented annotation x person x probe order.
        sources = sources.reshape(k, b, n).transpose(0, 2, 1)
        squares = squares.reshape(k, n)
        if not (np.all(np.isfinite(sources)) and np.all(np.isfinite(squares))):
            raise RuntimeError("native control-variate inputs are nonfinite")
        # Every standardized column has squared norm n - ddof (0 without
        # variation), so each annotation's squared-genotype masses add up to
        # (n - ddof) sum_j A_jk over the variants that vary.
        annotations = self._annotations * ~invariant[:, None] if invariant.any() else self._annotations
        expected = (n - self._control_variate_ddof) * annotations.sum(axis=0)
        observed = squares.sum(axis=1)
        square_mass_error = float(np.max(
            np.abs(observed - expected) / np.maximum(np.abs(expected), 1e-300), initial=0.0
        ))
        if not square_mass_error <= 1e-9:
            raise RuntimeError(
                f"native squared-genotype masses disagree with the column norms (relative error {square_mass_error:.3g})"
            )
        corrected, diagnostics = apply_control_variate(
            arrays=arrays,
            base_sources=sources,
            person_square_mass=squares,
            component_diagonal=np.asarray(component_diagonal, dtype=np.float64),
            basis=inputs["basis"],
            annotations=annotations,
            pair_table=inputs["pairs"],
            component_table=inputs["components"],
            annotation_masses=inputs["masses"],
            residual_rank=residual_rank,
            variant_group_ids=self._variant_group_ids,
            variant_partition_ids=self._variant_partition_ids,
            strata_per_annotation=self._variant_strata,
            threads=self._control_variate_threads,
            # The panel view is this run's own; it is corrected in place.
            panel_in_place=True,
        )
        for name, value in corrected.items():
            if value is not None and name != "variant_stratum" and not np.all(np.isfinite(value)):
                raise RuntimeError(f"corrected {name} is nonfinite")
        diagnostics["square_mass_relative_error"] = square_mass_error
        return corrected, diagnostics

    def info(self) -> Mapping[str, Any]:
        return MappingProxyType(dict(self._context.info()))

    def progress(self) -> Mapping[str, Any]:
        """Return a coherent lock-free snapshot of native execution progress."""
        snapshot = dict(self._context.progress())
        if snapshot.get("schema") != (
            "summit.generalized_gxe.native_progress.v1"
        ):
            raise RuntimeError("native generalized GxE progress schema is unsupported")
        return MappingProxyType(snapshot)

    def request_cancel(self) -> None:
        """Request cancellation at the next safe native tile boundary."""
        self._context.request_cancel()

    @staticmethod
    def _status_line(snapshot: Mapping[str, Any]) -> str:
        completed = int(snapshot["completed_blocks"])
        total = int(snapshot["total_blocks"])
        unit_done = int(snapshot["completed_units"])
        unit_total = int(snapshot["total_units"])
        block_text = f"blocks={completed}/{total}" if total else "blocks=0/0"
        unit_text = (
            f" units={unit_done}/{unit_total}" if unit_total > 0 else ""
        )
        eta = snapshot.get("phase_eta_seconds")
        eta_text = (
            f" phase_eta={float(eta):.0f}s" if eta is not None else ""
        )
        subphase_elapsed = snapshot.get("subphase_elapsed_seconds")
        subphase_text = (
            f" subphase_elapsed={float(subphase_elapsed):.0f}s"
            if subphase_elapsed is not None
            else ""
        )
        peak_rss = int(snapshot.get("peak_rss_bytes", 0))
        memory_text = (
            f" peak_rss={peak_rss / 1024**3:.1f}GiB"
            if peak_rss > 0
            else ""
        )
        return (
            "[generalized-gxe] "
            f"phase={snapshot['phase']} subphase={snapshot['subphase']} "
            f"{block_text}{unit_text} "
            f"elapsed={float(snapshot['elapsed_seconds']):.1f}s"
            f"{subphase_text}{eta_text}{memory_text}"
        )

    def _run_with_progress(
        self,
        *,
        stream: TextIO,
        poll_interval_seconds: float,
        status_interval_seconds: float,
    ) -> dict[str, Any]:
        if not np.isfinite(poll_interval_seconds) or poll_interval_seconds <= 0.0:
            raise ValueError("poll_interval_seconds must be positive and finite")
        if not np.isfinite(status_interval_seconds) or status_interval_seconds <= 0.0:
            raise ValueError("status_interval_seconds must be positive and finite")

        reporter_failure: dict[str, BaseException] = {}
        finished = threading.Event()
        total_blocks = (
            self._dimensions["M"] + self._variant_block_width - 1
        ) // self._variant_block_width
        interactive = bool(getattr(stream, "isatty", lambda: False)())
        progress_bar: Any | None = None
        if interactive:
            from tqdm import tqdm

            progress_bar = tqdm(
                total=total_blocks,
                desc="GxE reference",
                unit="block",
                file=stream,
                dynamic_ncols=True,
                leave=True,
            )
        else:
            print(
                f"[generalized-gxe] started blocks={total_blocks}",
                file=stream,
                flush=True,
            )

        def reporter() -> None:
            previous_phase: str | None = None
            previous_subphase: str | None = None
            previous_completed = 0
            last_status = time.monotonic()
            phase_started = last_status
            subphase_started = last_status

            def emit(snapshot: Mapping[str, Any], *, final: bool) -> None:
                nonlocal previous_phase, previous_subphase
                nonlocal previous_completed, last_status
                nonlocal phase_started, subphase_started
                phase = str(snapshot["phase"])
                subphase = str(snapshot["subphase"])
                completed = int(snapshot["completed_blocks"])
                now = time.monotonic()
                if phase != previous_phase:
                    phase_started = now
                if phase != previous_phase or subphase != previous_subphase:
                    subphase_started = now
                enriched = dict(snapshot)
                if phase in {"pass1", "pass2"} and completed > 0:
                    rate = completed / max(now - phase_started, 1.0e-12)
                    enriched["phase_eta_seconds"] = max(
                        0.0, (total_blocks - completed) / rate
                    )
                enriched["subphase_elapsed_seconds"] = max(
                    0.0, now - subphase_started
                )
                if progress_bar is not None:
                    if phase in {"pass1", "pass2"} and phase != previous_phase:
                        progress_bar.reset(total=total_blocks)
                        previous_completed = 0
                    if phase in {"pass1", "pass2"}:
                        delta = max(0, completed - previous_completed)
                        if delta:
                            progress_bar.update(delta)
                        previous_completed = max(previous_completed, completed)
                    progress_bar.set_description_str(
                        f"GxE {phase}/{snapshot['subphase']}"
                    )
                    units = int(snapshot["total_units"])
                    postfix = []
                    if units > 0:
                        postfix.append(
                            f"units {snapshot['completed_units']}/{units}"
                        )
                    peak_rss = int(snapshot.get("peak_rss_bytes", 0))
                    if peak_rss > 0:
                        postfix.append(f"rss≤{peak_rss / 1024**3:.1f}GiB")
                    progress_bar.set_postfix_str(" ".join(postfix))
                elif (
                    final
                    or phase != previous_phase
                    or now - last_status >= status_interval_seconds
                ):
                    print(self._status_line(enriched), file=stream, flush=True)
                    last_status = now
                previous_phase = phase
                previous_subphase = subphase

            try:
                while not finished.wait(poll_interval_seconds):
                    emit(self.progress(), final=False)
                emit(self.progress(), final=True)
            except BaseException as exc:
                reporter_failure["exception"] = exc
                self.request_cancel()

        thread = threading.Thread(
            target=reporter,
            name="summit-generalized-gxe-progress",
            daemon=True,
        )
        thread.start()
        try:
            raw = dict(self._context.run())
        finally:
            finished.set()
            thread.join()
            if progress_bar is not None:
                progress_bar.close()
        if "exception" in reporter_failure:
            raise reporter_failure["exception"]
        return raw

    def execute(
        self,
        *,
        show_progress: bool = False,
        progress_stream: TextIO | None = None,
        poll_interval_seconds: float = 1.0,
        status_interval_seconds: float = 300.0,
    ) -> GeneralizedGxENativeResult:
        if not isinstance(show_progress, bool):
            raise TypeError("show_progress must be boolean")
        try:
            if show_progress:
                raw = self._run_with_progress(
                    stream=sys.stderr if progress_stream is None else progress_stream,
                    poll_interval_seconds=float(poll_interval_seconds),
                    status_interval_seconds=float(status_interval_seconds),
                )
            else:
                raw = dict(self._context.run())
        finally:
            if self._engine is not None:
                self._engine.close()
            if self._reader is not None:
                self._reader.close()
        shapes = {name: tuple(value) for name, value in dict(raw["shapes"]).items()}

        def reshape(name: str) -> Array:
            value = np.asarray(raw[name], dtype=np.float64)
            expected = shapes[name]
            if value.size != int(np.prod(expected, dtype=np.int64)):
                raise RuntimeError(f"native {name} has the wrong element count")
            return _readonly(np.ascontiguousarray(value.reshape(expected)))

        contextual: Array | None
        if self._retain_contextual_sources:
            contextual = reshape("contextual_sources")
        else:
            if raw["contextual_sources"] is not None:
                raise RuntimeError(
                    "native context published unrequested contextual sources"
                )
            contextual = None
        component_diagonal: Array | None
        if self._publish_component_kernel_diagonal or self._control_variate:
            component_diagonal = reshape("component_kernel_diagonal")
        else:
            if raw["component_kernel_diagonal"] is not None:
                raise RuntimeError(
                    "native context published an unrequested component diagonal"
                )
            component_diagonal = None
        directional: Array | None
        if self._publish_directional_panel:
            directional = reshape("directional_ldscores")
        else:
            if raw["directional_ldscores"] is not None:
                raise RuntimeError(
                    "native context published an unrequested directional panel"
                )
            directional = None
        group_directed: Array | None = None
        if self._variant_group_count:
            group_directed = reshape("group_directed_numerator")
            if not np.all(np.isfinite(group_directed)):
                raise RuntimeError("native variant group sums are nonfinite")
        elif raw.get("group_directed_numerator") is not None:
            raise RuntimeError(
                "native context published unrequested variant group sums"
            )
        layer: dict[str, Array | None] = dict.fromkeys(
            ("variant_intercept", "variant_stratum", "variant_stratum_edges",
             "stratum_directed_numerator"))
        if self._variant_strata:
            for name in ("variant_intercept", "variant_stratum_edges",
                         "stratum_directed_numerator"):
                layer[name] = reshape(name)
                if not np.all(np.isfinite(layer[name])):
                    raise RuntimeError(f"native {name} is nonfinite")
            strata = np.asarray(raw["variant_stratum"], dtype=np.int32)
            if strata.size != int(np.prod(shapes["variant_stratum"], dtype=np.int64)):
                raise RuntimeError("native variant_stratum has the wrong element count")
            strata = strata.reshape(shapes["variant_stratum"])
            if np.any(strata < -1) or np.any(strata >= self._variant_strata):
                raise RuntimeError("native variant strata are out of range")
            layer["variant_stratum"] = _readonly(np.ascontiguousarray(strata))
        elif raw.get("stratum_directed_numerator") is not None:
            raise RuntimeError("native context published an unrequested variant layer")
        third: dict[str, Array | None] = dict.fromkeys(THIRD_MOMENT_ARRAY_NAMES)
        if self._third_moments:
            for name in third:
                third[name] = reshape(name)
                if not np.all(np.isfinite(third[name])):
                    raise RuntimeError(f"native {name} is nonfinite")
        elif raw.get("third_moment_cubic") is not None:
            raise RuntimeError("native context published unrequested third moments")
        base: Array | None
        if self._retain_base_sources:
            base = reshape("base_sources")
        else:
            if raw["base_sources"] is not None:
                raise RuntimeError("native context published unrequested base sources")
            base = None
        same = _readonly(np.ascontiguousarray(raw["same_person"], dtype=np.float64))
        directed = _readonly(
            np.ascontiguousarray(raw["directed_numerator"], dtype=np.float64)
        )
        symmetric = _readonly(
            np.ascontiguousarray(raw["symmetric_numerator"], dtype=np.float64)
        )
        gram = _readonly(np.ascontiguousarray(raw["genetic_gram"], dtype=np.float64))
        masses = _readonly(
            np.ascontiguousarray(raw["annotation_masses"], dtype=np.float64)
        )
        affine_mean = _readonly(
            np.ascontiguousarray(raw["affine_mean"], dtype=np.float64)
        )
        affine_inverse_scale = _readonly(
            np.ascontiguousarray(raw["affine_inverse_scale"], dtype=np.float64)
        )
        expected_scale_shape = (self._dimensions["M"],)
        if (
            affine_mean.shape != expected_scale_shape
            or affine_inverse_scale.shape != expected_scale_shape
            or not np.all(np.isfinite(affine_mean))
            or not np.all(np.isfinite(affine_inverse_scale))
            or np.any(affine_inverse_scale <= 0.0)
        ):
            raise RuntimeError("native genotype-scale vectors are invalid")
        # Without variation the mean is 0, 1 or 2 copies and the scale is set to 1.
        invariant = (affine_inverse_scale == 1.0) & np.isin(affine_mean, (0.0, 1.0, 2.0))
        if invariant.any():
            weights = self._annotations
            share = float(np.max(weights[invariant].sum(axis=0) / weights.sum(axis=0)))
            warnings.warn(
                f"{int(invariant.sum()):,} of {invariant.size:,} variants do not vary among the reference's people. They "
                f"add nothing to the LD scores but count in the annotation masses (up to {share:.1%} of one), so the "
                "genetic variances and heritability come out too large by about that share. Leave them out of the genotype "
                "file (plink2 --mac 1 with --keep) and build the reference again",
                InvariantVariantsWarning,
                stacklevel=2,
            )
        scale_fields = (
            "genotype_scale_policy",
            "allele_orientation",
            "allele_coding",
            "centering_source",
            "centering_formula",
            "scaling_formula",
            "missing_imputation",
            "ploidy_policy",
        )
        try:
            scale = {name: str(raw[name]) for name in scale_fields}
        except KeyError as exc:
            raise RuntimeError("native genotype-scale metadata is incomplete") from exc
        if any(not value for value in scale.values()):
            raise RuntimeError("native genotype-scale metadata is invalid")
        ledger = dict(raw["ledger"])
        expected_visits = 2 * self._dimensions["M"]
        if (
            int(ledger["observed_reference_genotype_passes"]) != 2
            or int(ledger["observed_retained_variant_visits"]) != expected_visits
            or int(ledger["duplicate_variant_visits"]) != 0
            or int(ledger["integrity_failures"]) != 0
        ):
            raise RuntimeError("native two-pass ledger is not a clean completion")
        telemetry = dict(raw["telemetry"])
        if self._engine is not None:
            telemetry["target_precision"] = self._target_precision
        if telemetry.get("schema") != (
            "summit.generalized_gxe.native_execution_telemetry.v2"
        ):
            raise RuntimeError("native execution telemetry schema is unsupported")
        if int(telemetry.get("full_serial_output_witness_calls", -1)) != 0:
            raise RuntimeError("native execution used a forbidden serial witness")
        if int(telemetry.get("tile_induced_descriptor_rereads", -1)) != 0:
            raise RuntimeError("native execution reread descriptors for a tile")
        if telemetry.get("same_person_method") != (
            "exact_component_kernel_diagonal_v1"
        ):
            raise RuntimeError("native execution used an unsupported same-person method")
        if self._backend == "dense" and self._engine is None and int(
            telemetry.get("integrity_audit_count", 0)
        ) < 2:
            raise RuntimeError("native dense execution lacks phase checksum audits")
        probe_directed: Array | None = None
        if self._probe_column_diagnostic:
            probe_directed = reshape("probe_directed_numerator")
            if not np.all(np.isfinite(probe_directed)):
                raise RuntimeError("native per-probe directed numerators are nonfinite")
        elif raw.get("probe_directed_numerator") is not None:
            raise RuntimeError(
                "native context published unrequested per-probe numerators"
            )
        if self._control_variate:
            corrected, variate = self._apply_control_variate(
                raw,
                shapes,
                residual_rank=int(raw["residual_rank"]),
                invariant=invariant,
                component_diagonal=component_diagonal,
                arrays={
                    "directed_numerator": directed,
                    "probe_directed_numerator": probe_directed,
                    "group_directed_numerator": group_directed,
                    "directional_ldscores": directional,
                    "variant_intercept": layer["variant_intercept"],
                    "variant_stratum": layer["variant_stratum"],
                    "stratum_directed_numerator": layer["stratum_directed_numerator"],
                },
            )
            directed = _readonly(np.ascontiguousarray(corrected["directed_numerator"]))
            symmetric = _readonly(np.ascontiguousarray(corrected["symmetric_numerator"]))
            gram = _readonly(np.ascontiguousarray(corrected["genetic_gram"]))
            for name in ("probe_directed_numerator", "group_directed_numerator", "directional_ldscores"):
                if corrected.get(name) is not None:
                    value = _readonly(np.ascontiguousarray(corrected[name]))
                    if name == "probe_directed_numerator":
                        probe_directed = value
                    elif name == "group_directed_numerator":
                        group_directed = value
                    else:
                        directional = value
            for name in ("variant_intercept", "stratum_directed_numerator"):
                if corrected.get(name) is not None:
                    layer[name] = _readonly(np.ascontiguousarray(corrected[name]))
            # The asymmetry of the directed numerator is random-vector noise; report that of the corrected one.
            asymmetry = float(np.max(np.abs(directed - directed.T), initial=0.0))
            telemetry["presymmetry_absolute_error"] = asymmetry
            telemetry["presymmetry_relative_error"] = asymmetry / max(
                1.0, float(np.max(np.abs(directed), initial=0.0))
            )
            telemetry["same_person_control_variate"] = variate
            if not self._publish_component_kernel_diagonal:
                component_diagonal = None
        else:
            telemetry["same_person_control_variate"] = None
        scores = information = None
        if self._trait_count:
            m, q, p = (self._dimensions[key] for key in ("M", "Q", "P"))
            scores = _readonly(np.asarray(raw["trait_scores"]).reshape(
                self._trait_count, q, m).transpose(2, 1, 0))
            information = _readonly(np.asarray(raw["trait_residual_information"]).reshape(
                p, self._residual_count, m).transpose(2, 0, 1))
            if not np.isfinite(scores).all() or not np.isfinite(information).all():
                raise RuntimeError("nonfinite fused trait statistics")
        return GeneralizedGxENativeResult(
            directional_ldscores=directional,
            directed_numerator=directed,
            symmetric_numerator=symmetric,
            genetic_gram=gram,
            same_person=same,
            annotation_masses=masses,
            affine_mean=affine_mean,
            affine_inverse_scale=affine_inverse_scale,
            component_kernel_diagonal=component_diagonal,
            contextual_sources=contextual,
            base_sources=base,
            pair_table=self._pairs,
            component_table=self._components,
            residual_rank=int(raw["residual_rank"]),
            genotype_scale=MappingProxyType(scale),
            ledger=MappingProxyType(ledger),
            telemetry=MappingProxyType(telemetry),
            presymmetry_absolute_error=float(
                telemetry["presymmetry_absolute_error"]
            ),
            presymmetry_relative_error=float(
                telemetry["presymmetry_relative_error"]
            ),
            trait_scores=scores,
            trait_residual_information=information,
            probe_directed_numerator=probe_directed,
            group_directed_numerator=group_directed,
            variant_group_ids=self._variant_group_ids,
            variant_partition_ids=self._variant_partition_ids,
            **layer,
            **third,
        )
