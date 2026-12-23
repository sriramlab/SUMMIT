"""Contracts for the generalized per-variant GxE LD-score estimator.

This module owns the estimator identity, global variant/probe counter stream,
work/memory planning, and two-pass accounting. Inference artifacts and their
post-hoc block reductions live in ``generalized_gxe_reference_v1``.
It deliberately contains no genotype traversal or LD-score kernel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from summit.core.blocks import SLOTS
from summit.core.products import FINE, STANDARD
from summit.ldscore.generalized_gxe_control_variate import CONTROL_VARIATE_ROW_TILE_ELEMENTS, MIN_FITTED_PROBES
from summit.ldscore.generalized_gxe_device import device_plan

GENERALIZED_GXE_VARIANT_REFERENCE_KIND = (
    "summit.generalized_gxe.variant_ldscore_reference"
)
GENERALIZED_GXE_VARIANT_SCHEMA_VERSION = 1
GENERALIZED_GXE_VARIANT_SCIENTIFIC_CONTRACT = (
    "generalized_gxe_variant_ldscore_v1"
)
GENERALIZED_GXE_VARIANT_ESTIMATOR_FAMILY = (
    "variant_probe_two_pass_per_variant_ldscore"
)
GENERALIZED_GXE_VARIANT_PROBE_ALGORITHM = (
    "counter_global_variant_global_probe_v1"
)
GENERALIZED_GXE_VARIANT_PROBE_NAMESPACE = (
    "summit.generalized_gxe.variant_ldscore.reference"
)
GENERALIZED_GXE_VARIANT_FEATURE_CONVENTION = (
    "raw_projected_common_genotype_scale_v1"
)
GENERALIZED_GXE_VARIANT_NORMAL_ASSEMBLY = (
    "symmetrized_directional_variant_ldscore_v1"
)
_MASK64 = (1 << 64) - 1
_MAX_INT64 = (1 << 63) - 1
_MIX_VARIANT = 0xD2B74407B1CE6E93
_MIX_PROBE = 0xCA5A826395121157
_MIX_ROOT = 0x9E3779B97F4A7C15
_COMPONENT_PAIR_BATCH_LIMIT = 8
_COMPONENT_PAIR_BATCH_BYTE_LIMIT = 256 * 1024**2
_SOURCE_ANNOTATION_BATCH_LIMIT = 8
_SOURCE_ANNOTATION_BATCH_BYTE_LIMIT = 2 * 1024**3
_TARGET_ANNOTATION_BATCH_LIMIT = 8
# Default target GEMM width (columns per call, all annotations of a batch
# included). Narrow calls run the dominant pass-2 product far below the
# machine's DGEMM rate; the planner aims at the preferred width and only
# narrows the tile to the floor before it shrinks the genotype block.
_TARGET_GEMM_PREFERRED_COLUMNS = 1024
_TARGET_GEMM_MINIMUM_COLUMNS = 512
_PLANNER_MINIMUM_PREFERRED_BLOCK = 1024
# Reducer chunk (variants per task) of the symmetric target layout.
_SYMMETRIC_REDUCER_CHUNK = 8
TARGET_LAYOUTS = ("ordered", "symmetric")
PROBE_DESIGNS = ("dense",)
TARGET_PRECISIONS = ("fp64", "fp32")
# Arithmetic of the native (symmetric-layout) target product when none is
# requested. FP32 moved fitted values by at most ~1e-7 of their SE in the
# same-probe check (checks/gxe_fp32_20261219); "fp64" stays available. The
# ordered layout of the Python reference executors is FP64 only, and a native
# build without the FP32 product (not OpenBLAS, or no GEMM integrity checks)
# defaults to FP64 (default_target_precision).
DEFAULT_TARGET_PRECISION = "fp32"
# People per SGEMM call of the FP32 target product; the chunk products are
# accumulated in FP64, so the FP32 error of an entry is that of one
# chunk-length dot product whatever the number of people. On the L1 shape
# (n 60,000, M 8,192, Q 10, K 4, B 64, R 200; checks/gxe_fp32_20261219) the
# target product took 66.8, 64.6, 56.3, 53.5 and 51.3 s with chunks of 2,048,
# 4,096, 8,192, 16,384 and 60,000 people (FP64: 111.5 s), with the same Gram
# error (2e-9 of its diagonal scale up to 16,384, 4e-9 unchunked).
DEFAULT_FP32_TARGET_PERSON_CHUNK = 16384
# Variants per fixed partition of the probe-column diagnostic's partial sums
# (kGeneralizedProbePartitionVariants of the native context).
PROBE_DIAGNOSTIC_PARTITION_VARIANTS = 256


def native_fp32_target_available() -> bool:
    """Whether the installed native module has the FP32 target product.

    Read from the CMake-generated build description, which imports without
    loading the native module; a source tree without a build reports False.
    """
    try:
        from summit._native_build_config import (
            GENERALIZED_GXE_FP32_TARGET_AVAILABLE,
        )
    except ImportError:
        return False
    return bool(GENERALIZED_GXE_FP32_TARGET_AVAILABLE)


def default_target_precision(target_layout: str = "symmetric") -> str:
    """Target precision used when none is requested.

    DEFAULT_TARGET_PRECISION for the symmetric layout when the native build
    has the FP32 product, and "fp64" otherwise.
    """
    if target_layout == "symmetric" and native_fp32_target_available():
        return DEFAULT_TARGET_PRECISION
    return "fp64"
_COLORED_PROBES_NOT_BUILT = (
    "probe_design='colored' is not built: on real LD it was little better "
    "than dense B=64 for the G x E terms and loses the per-probe-column "
    "variance estimate; use dense probes with a larger B instead"
)


def _require_positive_int(name: str, value: Any, *, allow_zero: bool = False) -> int:
    minimum = 0 if allow_zero else 1
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        qualifier = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a {qualifier} integer")
    if value > _MAX_INT64:
        raise OverflowError(f"{name} exceeds signed 64-bit range")
    return value


def _checked_product(name: str, *values: int) -> int:
    result = 1
    for value in values:
        _require_positive_int(name, value, allow_zero=True)
        result *= value
        if result > _MAX_INT64:
            raise OverflowError(f"{name} exceeds signed 64-bit range")
    return result


def _splitmix64(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def probe_namespace_key(namespace: str) -> int:
    if not isinstance(namespace, str) or not namespace:
        raise ValueError("probe namespace must be a nonempty string")
    # This is only a deterministic PRNG stream selector. FNV-1a keeps the
    # namespace-to-stream mapping stable across processes and languages.
    value = 0xCBF29CE484222325
    for byte in namespace.encode("utf-8"):
        value ^= byte
        value = (value * 0x100000001B3) & _MASK64
    return value


def global_probe_sign(
    *,
    root_seed: int,
    global_variant_index: int,
    global_probe_index: int,
    namespace_key: int,
) -> float:
    """Return one addressable Rademacher sign using fixed uint64 arithmetic."""
    for name, value in (
        ("root_seed", root_seed),
        ("global_variant_index", global_variant_index),
        ("global_probe_index", global_probe_index),
        ("namespace_key", namespace_key),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
        if value < 0 or value > _MASK64:
            raise ValueError(f"{name} must be in uint64 range")
    state = _splitmix64((root_seed ^ namespace_key ^ _MIX_ROOT) & _MASK64)
    state ^= _splitmix64((global_variant_index + _MIX_VARIANT) & _MASK64)
    state ^= _splitmix64((global_probe_index + _MIX_PROBE) & _MASK64)
    return 1.0 if (_splitmix64(state) >> 63) else -1.0


def generate_global_variant_probes(
    variant_indices: Sequence[int] | np.ndarray,
    probe_indices: Sequence[int] | np.ndarray,
    *,
    root_seed: int,
    namespace: str = GENERALIZED_GXE_VARIANT_PROBE_NAMESPACE,
) -> np.ndarray:
    """Generate a Fortran-order matrix indexed only by global logical axes."""
    variants = np.asarray(variant_indices)
    probes = np.asarray(probe_indices)
    if variants.ndim != 1 or probes.ndim != 1:
        raise ValueError("variant_indices and probe_indices must be one-dimensional")
    if variants.size < 1 or probes.size < 1:
        raise ValueError("at least one variant and one probe are required")
    if variants.dtype.kind not in "iu" or probes.dtype.kind not in "iu":
        raise ValueError("variant_indices and probe_indices must be integers")
    variant_values = [int(value) for value in variants]
    probe_values = [int(value) for value in probes]
    if any(value < 0 or value > _MASK64 for value in variant_values):
        raise ValueError("variant_indices must be in uint64 range")
    if any(value < 0 or value > _MASK64 for value in probe_values):
        raise ValueError("probe_indices must be in uint64 range")
    if isinstance(root_seed, bool) or not isinstance(root_seed, int):
        raise ValueError("root_seed must be an integer")
    if root_seed < 0 or root_seed > _MASK64:
        raise ValueError("root_seed must be in uint64 range")
    namespace_value = probe_namespace_key(namespace)
    output = np.empty(
        (len(variant_values), len(probe_values)), dtype=np.float64, order="F"
    )
    for column, probe in enumerate(probe_values):
        for row, variant in enumerate(variant_values):
            output[row, column] = global_probe_sign(
                root_seed=root_seed,
                global_variant_index=variant,
                global_probe_index=probe,
                namespace_key=namespace_value,
            )
    return output


def context_product_families(basis: np.ndarray) -> tuple[np.ndarray, int]:
    """Map ordered context pairs to distinct nonzero products phi_a * phi_c.

    Returns ``(family, count)``: ``family[a, c]`` is the index of the product
    column used by the symmetric target layout, or -1 when the product is
    identically zero (for example two disjoint one-hot contexts). Products are
    deduplicated only when bitwise equal, the same rule the native executor
    applies, so one-hot contexts need Q product families and continuous
    contexts need Q(Q+1)/2.
    """
    values = np.asarray(basis, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("basis must be a nonempty matrix")
    q = values.shape[1]
    family = np.full((q, q), -1, dtype=np.int64)
    kept: list[np.ndarray] = []
    for left in range(q):
        for right in range(left, q):
            product = values[:, left] * values[:, right]
            if not np.any(product != 0.0):
                continue
            index = -1
            for candidate, existing in enumerate(kept):
                if np.array_equal(
                    product.view(np.uint64), existing.view(np.uint64)
                ):
                    index = candidate
                    break
            if index < 0:
                index = len(kept)
                kept.append(np.ascontiguousarray(product))
            family[left, right] = family[right, left] = index
    return family, len(kept)


@dataclass(frozen=True)
class GlobalVariantProbeSpec:
    root_seed: int
    probe_offset: int
    probe_count: int
    namespace: str = GENERALIZED_GXE_VARIANT_PROBE_NAMESPACE

    def __post_init__(self) -> None:
        for name in ("root_seed", "probe_offset", "probe_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if self.root_seed < 0 or self.root_seed > _MASK64:
            raise ValueError("root_seed must be in uint64 range")
        if self.probe_offset < 0 or self.probe_count < 1:
            raise ValueError("probe_offset must be nonnegative and probe_count positive")
        if self.probe_offset + self.probe_count - 1 > _MASK64:
            raise OverflowError("probe range exceeds uint64")
        probe_namespace_key(self.namespace)

    @property
    def namespace_key(self) -> int:
        return probe_namespace_key(self.namespace)

    @property
    def probe_indices(self) -> np.ndarray:
        return np.arange(
            self.probe_offset,
            self.probe_offset + self.probe_count,
            dtype=np.uint64,
        )

    def generate(self, variant_indices: Sequence[int] | np.ndarray) -> np.ndarray:
        return generate_global_variant_probes(
            variant_indices,
            self.probe_indices,
            root_seed=self.root_seed,
            namespace=self.namespace,
        )

    def to_metadata(self) -> dict[str, Any]:
        return {
            "distribution": "rademacher",
            "algorithm": GENERALIZED_GXE_VARIANT_PROBE_ALGORITHM,
            "root_seed": self.root_seed,
            "probe_offset": self.probe_offset,
            "probe_count": self.probe_count,
            "variant_index_space": "retained_ordered_variant_axis_v1",
            "tile_invariant": True,
            "shared_with_same_person": False,
            "stream_namespace": self.namespace,
            "stream_namespace_key_uint64": self.namespace_key,
        }


def native_global_variant_probes(
    variant_indices: Sequence[int] | np.ndarray,
    probe_indices: Sequence[int] | np.ndarray,
    *,
    root_seed: int,
    namespace: str = GENERALIZED_GXE_VARIANT_PROBE_NAMESPACE,
    threads: int = 1,
    native_module: Any | None = None,
) -> np.ndarray:
    """Call the native implementation of the same global counter stream."""
    if native_module is None:
        from summit import gxeldcore as native_module

    function = getattr(native_module, "global_variant_rademacher", None)
    if not callable(function):
        raise RuntimeError("The loaded native extension lacks global probe support")
    variants = np.asarray(variant_indices, dtype=np.int64)
    probes = np.asarray(probe_indices, dtype=np.int64)
    return np.asarray(
        function(
            variants,
            probes,
            int(root_seed),
            probe_namespace_key(namespace),
            int(threads),
        ),
        dtype=np.float64,
        order="F",
    )


_VARIANT_IDENTIFIER_BYTES = 32
"""Planned bytes per SNP for the variant layer's identifiers (ID, alleles,
position, chromosome); the stored size depends on the ID and allele lengths."""

DEFAULT_VARIANT_BLOCK_WIDTH = 4096

DEFAULT_VARIANT_LAYER_STRATA = 10
"""Minor-allele-frequency strata per chromosome and annotation in the variant
layer."""


@dataclass(frozen=True)
class GeneralizedGxEPlanInputs:
    num_samples: int
    num_variants: int
    num_basis: int
    num_annotations: int
    num_probes: int
    memory_limit_bytes: int
    genotype_format: str
    fixed_effect_rank: int = 0
    threads: int = 1
    # None: DEFAULT_VARIANT_BLOCK_WIDTH, or on devices the widest block that
    # fits their memory.
    preferred_variant_block_width: int | None = None
    preferred_rhs_tile_columns: int | None = None
    preferred_source_probe_tile_width: int | None = None
    preferred_source_annotation_batch_width: int | None = None
    preferred_target_annotation_batch_width: int | None = None
    rhs_policy: str = "auto"
    # Whether the run holds (and may write) the M x P x C per-SNP panel. The
    # native executor holds it only when it is planned; without it the fit's
    # block numerators come from num_inference_blocks group sums, and the
    # Python executor hands its rows to a sink.
    write_directional_panel: bool = True
    # Jackknife blocks whose sums of the per-SNP rows (J x C x C) the native
    # executor accumulates during pass 2; 0 accumulates none.
    num_inference_blocks: int = 0
    # The variant layer that lets a fit drop target SNPs: per SNP and
    # annotation an intercept LD score and a minor-allele-frequency stratum,
    # and the sums of the per-SNP rows within variant_layer_strata strata per
    # partition (chromosome) and annotation, (partitions x K x S) x P x C
    # during pass 2. 0 forms no layer.
    variant_layer_strata: int = 0
    num_variant_partitions: int = 0
    output_storage_bytes: int = 8
    component_diagonal_sample_tile_width: int = 1024
    write_composable_payload: bool = False
    headroom_fraction: float = 0.15
    num_traits: int = 0
    num_residual_components: int = 0
    # "ordered" plans the Q^2 ordered-pair right-hand side of the Python
    # reference executors; "symmetric" plans the native layout, which forms
    # one product family per distinct phi_a*phi_c plus a rank-R correction.
    target_layout: str = "ordered"
    # Distinct nonzero context products (symmetric layout only); defaults to
    # Q(Q+1)/2. ``context_product_families(basis)[1]`` gives the exact count.
    target_family_count: int | None = None
    preferred_target_probe_tile_width: int | None = None
    # Only the dense Rademacher design with 1/B averaging is built. The
    # symmetric layout's target product runs in FP32 with FP64 accumulation
    # across person chunks of target_person_chunk people (default
    # DEFAULT_FP32_TARGET_PERSON_CHUNK) or in FP64. None resolves to
    # default_target_precision(target_layout): DEFAULT_TARGET_PRECISION for
    # the symmetric layout of a native build with the FP32 product, "fp64"
    # otherwise.
    probe_design: str = "dense"
    target_precision: str | None = None
    target_person_chunk: int | None = None
    # Keep each probe column's directed numerator (B x C x C, summed over the
    # SNPs, so its size does not grow with M) for the fit's probe variance.
    # None resolves to True for the symmetric layout, the only one that has it.
    probe_column_diagnostic: bool | None = None
    # Per partition of the variant layer, the third-moment traces of the
    # unprojected pass-1 sketches (partitions x K^3, x K^2 and x K), from
    # which a fit can estimate the three-person moments of the kernels for
    # the optional normalization term of its standard errors. Pass 1 then
    # holds one partition's sketches (N x K x B) and their Gram at a time.
    # Optional: None resolves to False; True needs a variant layer and at
    # least 4 probes.
    third_moments: bool | None = None
    # Subtract from every random-vector numerator the fluctuation of its
    # same-person terms, whose mean is known exactly
    # (summit.ldscore.generalized_gxe_control_variate). The run then keeps
    # the pass-1 sketches through pass 2 and adds up each person's
    # squared-genotype mass. None resolves to True for the symmetric layout
    # of the native executor and to False for the ordered layout of the
    # Python reference executors, which do not form it.
    same_person_control_variate: bool | None = None
    # Devices that form the genotype products of the native executor
    # (summit.ldscore.generalized_gxe_device; 0: none, the processor does),
    # and the free memory of the smallest. target_precision "fp32" then means
    # the 22-bit fixed-point word and "fp64" the 38-bit one.
    device_count: int = 0
    device_memory_bytes: int = 0

    @property
    def effective_third_moments(self) -> bool:
        """Whether pass 1 forms the third-moment traces: only on request."""
        return bool(self.third_moments)

    @property
    def effective_same_person_control_variate(self) -> bool:
        """Whether the numerators take the same-person control variate: the
        request, or True for the symmetric (native) layout when the per-probe
        numerators, on which its coefficients are fitted, are kept. Composable
        references leave it out by default: each part would be corrected on
        its own, and the composition would no longer equal a joint build."""
        if self.same_person_control_variate is None:
            return (
                self.target_layout == "symmetric"
                and self.effective_probe_column_diagnostic
                and not self.write_composable_payload
                and self.num_probes >= MIN_FITTED_PROBES
            )
        return bool(self.same_person_control_variate)

    @property
    def effective_target_precision(self) -> str:
        """The target precision used: the request, or the layout's default."""
        if self.target_precision is None:
            return (DEFAULT_TARGET_PRECISION if self.device_count
                    else default_target_precision(self.target_layout))
        return self.target_precision

    @property
    def effective_probe_column_diagnostic(self) -> bool:
        """Whether the per-probe numerators are kept: the request, or True for
        the symmetric layout, the only one that has them."""
        if self.probe_column_diagnostic is None:
            return self.target_layout == "symmetric"
        return bool(self.probe_column_diagnostic)

    def __post_init__(self) -> None:
        for name in (
            "num_samples",
            "num_variants",
            "num_basis",
            "num_annotations",
            "num_probes",
            "memory_limit_bytes",
            "threads",
            "output_storage_bytes",
            "component_diagonal_sample_tile_width",
        ):
            _require_positive_int(name, getattr(self, name))
        _require_positive_int(
            "fixed_effect_rank", self.fixed_effect_rank, allow_zero=True
        )
        for name in ("num_traits", "num_residual_components", "num_inference_blocks",
                     "variant_layer_strata", "num_variant_partitions", "device_count", "device_memory_bytes"):
            _require_positive_int(name, getattr(self, name), allow_zero=True)
        if self.preferred_variant_block_width is not None:
            _require_positive_int("preferred_variant_block_width", self.preferred_variant_block_width)
        if self.device_count and (self.target_layout != "symmetric" or self.num_traits or self.rhs_policy == "precompute"):
            raise ValueError("devices form the symmetric target layout, without fused trait statistics or a precomputed "
                             "right-hand side")
        if bool(self.variant_layer_strata) != bool(self.num_variant_partitions):
            raise ValueError("variant_layer_strata and num_variant_partitions must both be positive or zero")
        if self.variant_layer_strata > 255:
            raise ValueError("variant_layer_strata must be at most 255")
        if self.third_moments is not None and not isinstance(self.third_moments, bool):
            raise TypeError("third_moments must be boolean or None")
        if self.third_moments and (not self.variant_layer_strata or self.num_probes < 4):
            raise ValueError("third_moments need the variant layer and at least 4 probes")
        if self.same_person_control_variate is not None and not isinstance(
            self.same_person_control_variate, bool
        ):
            raise TypeError("same_person_control_variate must be boolean or None")
        if self.same_person_control_variate and self.target_layout != "symmetric":
            raise ValueError(
                "the same-person control variate is formed by the native executor, which needs the symmetric layout"
            )
        if self.same_person_control_variate and (
            self.probe_column_diagnostic is False or self.num_probes < MIN_FITTED_PROBES
        ):
            raise ValueError(
                "the same-person control variate fits its coefficients on the per-probe numerators of at least "
                f"{MIN_FITTED_PROBES} probes; keep them (probe_column_diagnostic)"
            )
        if bool(self.num_traits) != bool(self.num_residual_components):
            raise ValueError("fused trait and residual counts must both be positive or zero")
        if self.fixed_effect_rank >= self.num_samples:
            raise ValueError("fixed_effect_rank must be smaller than num_samples")
        if self.preferred_rhs_tile_columns is not None:
            _require_positive_int(
                "preferred_rhs_tile_columns", self.preferred_rhs_tile_columns
            )
        if self.preferred_source_probe_tile_width is not None:
            _require_positive_int(
                "preferred_source_probe_tile_width",
                self.preferred_source_probe_tile_width,
            )
            if self.preferred_source_probe_tile_width > self.num_probes:
                raise ValueError(
                    "preferred_source_probe_tile_width exceeds num_probes"
                )
        for name in (
            "preferred_source_annotation_batch_width",
            "preferred_target_annotation_batch_width",
        ):
            value = getattr(self, name)
            if value is not None:
                _require_positive_int(name, value)
                if value > self.num_annotations:
                    raise ValueError(f"{name} exceeds num_annotations")
        if self.genotype_format not in {"bed", "pgen"}:
            raise ValueError("genotype_format must be 'bed' or 'pgen'")
        if self.target_layout not in TARGET_LAYOUTS:
            raise ValueError("target_layout must be 'ordered' or 'symmetric'")
        if self.target_family_count is not None:
            if self.target_layout != "symmetric":
                raise ValueError("target_family_count applies to the symmetric layout")
            _require_positive_int("target_family_count", self.target_family_count)
            if self.target_family_count > self.num_basis * (self.num_basis + 1) // 2:
                raise ValueError("target_family_count exceeds Q(Q+1)/2")
        if self.preferred_target_probe_tile_width is not None:
            _require_positive_int(
                "preferred_target_probe_tile_width",
                self.preferred_target_probe_tile_width,
            )
            if self.preferred_target_probe_tile_width > self.num_probes:
                raise ValueError(
                    "preferred_target_probe_tile_width exceeds num_probes"
                )
        if self.probe_design == "colored":
            raise NotImplementedError(_COLORED_PROBES_NOT_BUILT)
        if self.probe_design not in PROBE_DESIGNS:
            raise NotImplementedError(
                "only the dense Rademacher probe design is implemented"
            )
        # target_precision and probe_column_diagnostic keep the request (None:
        # the default); effective_target_precision and
        # effective_probe_column_diagnostic resolve it, so that
        # dataclasses.replace(..., target_layout=...) resolves it again.
        precision = self.effective_target_precision
        if precision not in TARGET_PRECISIONS:
            raise NotImplementedError(
                "target_precision must be 'fp64' or 'fp32'"
            )
        if precision == "fp32" and self.target_layout != "symmetric":
            raise ValueError("the FP32 target product needs the symmetric layout")
        if self.target_person_chunk is not None:
            if precision != "fp32":
                raise ValueError("target_person_chunk applies to the FP32 target product")
            _require_positive_int("target_person_chunk", self.target_person_chunk)
        if self.probe_column_diagnostic is not None and not isinstance(
            self.probe_column_diagnostic, bool
        ):
            raise ValueError("probe_column_diagnostic must be boolean or None")
        if self.probe_column_diagnostic and self.target_layout != "symmetric":
            raise ValueError("the probe-column diagnostic needs the symmetric layout")
        if self.rhs_policy not in {"auto", "precompute", "tiled"}:
            raise ValueError("rhs_policy must be auto, precompute, or tiled")
        if self.output_storage_bytes not in {4, 8}:
            raise ValueError("output_storage_bytes must be 4 or 8")
        if not isinstance(self.write_directional_panel, bool):
            raise ValueError("write_directional_panel must be boolean")
        if not isinstance(self.write_composable_payload, bool):
            raise ValueError("write_composable_payload must be boolean")
        if self.write_composable_payload and not self.write_directional_panel:
            raise ValueError(
                "a composable reference stores the per-SNP panel; plan with "
                "write_directional_panel=True"
            )
        if (
            not np.isfinite(self.headroom_fraction)
            or self.headroom_fraction < 0.0
            or self.headroom_fraction > 1.0
        ):
            raise ValueError("headroom_fraction must be between zero and one")


@dataclass(frozen=True)
class GeneralizedGxEWorkPlan:
    dimensions: Mapping[str, int]
    work: Mapping[str, int]
    memory: Mapping[str, int]
    tiling: Mapping[str, Any]
    descriptor: Mapping[str, Any]
    ledger: Mapping[str, int]
    output_size_bytes: int
    peak_resident_bytes: int
    memory_limit_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimensions": dict(self.dimensions),
            "work": dict(self.work),
            "memory": dict(self.memory),
            "tiling": dict(self.tiling),
            "descriptor": dict(self.descriptor),
            "ledger": dict(self.ledger),
            "output_size_bytes": self.output_size_bytes,
            "peak_resident_bytes": self.peak_resident_bytes,
            "memory_limit_bytes": self.memory_limit_bytes,
        }


# Host arrays that hold decoded genotypes or their products, which a run on devices does not form.
_HOST_PRODUCT_ARRAYS = (
    "pass1_source_rhs", "pass1_source_contribution", "pass2_rhs", "decoded_genotype_block",
    "singleton_annotation_source_genotype", "cross_sketch_block", "pair_reduction_scratch",
    "pair_reduction_tile_scratch", "target_row_block", "component_diagonal_weighted_fixed_basis",
    "component_diagonal_projection_coefficients", "component_diagonal_fixed_tile", "component_diagonal_feature_tile",
    "component_diagonal_genotype_tile", "component_diagonal_pair_tile", "component_diagonal_annotation_product",
    "target_correction_block", "protected_rhs_snapshot", "fp32_decoded_genotype_block", "fp32_chunk_output",
    "fp32_left_checksum_vectors", "gemm_integrity_left_projection", "component_diagonal_permuted_coefficients",
    "component_diagonal_weighted_left", "component_diagonal_annotation_columns", "probe_diagnostic_tile",
)


def _memory_candidate(
    inputs: GeneralizedGxEPlanInputs,
    *,
    variant_width: int,
    rhs_resident_columns: int,
    target_tile_columns: int,
    source_probe_tile_width: int,
    source_annotation_batch_width: int,
    target_annotation_batch_width: int,
    target_probe_tile_width: int = 1,
    rhs_precomputed: bool = False,
) -> tuple[dict[str, int], int]:
    n = inputs.num_samples
    m = inputs.num_variants
    q = inputs.num_basis
    k = inputs.num_annotations
    b = inputs.num_probes
    p = q * (q + 1) // 2
    c = k * p
    v = min(variant_width, m)
    sample_tile = min(inputs.component_diagonal_sample_tile_width, n)
    one_pair_tile = _checked_product(
        "component diagonal pair tile bytes", 8, sample_tile, v
    )
    pair_batch_width = min(
        p,
        _COMPONENT_PAIR_BATCH_LIMIT,
        max(1, _COMPONENT_PAIR_BATCH_BYTE_LIMIT // one_pair_tile),
    )
    memory = {
        "base_sources": _checked_product("base source bytes", 8, n, k, b),
        "contextual_sources": _checked_product(
            "contextual source bytes", 8, n, k, q, b
        ),
        "pass1_probe_signs": _checked_product(
            "pass-1 probe bytes", 8, v, source_probe_tile_width
        ),
        "pass1_source_rhs": _checked_product(
            "pass-1 source RHS bytes",
            8,
            v,
            source_probe_tile_width,
            source_annotation_batch_width,
        ),
        "pass1_source_contribution": _checked_product(
            "pass-1 source contribution bytes",
            8,
            n,
            source_probe_tile_width,
            source_annotation_batch_width,
        ),
        "pass2_rhs": _checked_product(
            "pass-2 RHS bytes", 8, n, rhs_resident_columns
        ),
        "decoded_genotype_block": _checked_product(
            "decoded genotype bytes", 8, n, v
        ),
        # A proven single-nonzero annotation layout may compact one bin's
        # genotype columns before its source GEMM.  The planner does not
        # inspect annotation values, so reserve the conservative all-variants
        # upper bound; overlapping annotations do not materialize this arena.
        "singleton_annotation_source_genotype": (
            _checked_product(
                "singleton annotation source genotype bytes", 8, n, v
            )
            if k > 1
            else 0
        ),
        "cross_sketch_block": _checked_product(
            "cross-sketch bytes",
            8,
            v,
            target_tile_columns,
            target_annotation_batch_width,
        ),
        "pair_reduction_scratch": _checked_product(
            "pair reduction bytes",
            8,
            v,
            p,
            p,
            target_annotation_batch_width,
        ),
        "pair_reduction_tile_scratch": _checked_product(
            "pair reduction tile bytes",
            8,
            v,
            p,
            p,
            target_annotation_batch_width,
        ),
        "target_row_block": _checked_product(
            "target row block bytes", 8, v, p, c
        ),
        "component_kernel_diagonal": _checked_product(
            "component kernel diagonal bytes", 8, c, n
        ),
        "component_diagonal_weighted_fixed_basis": _checked_product(
            "component diagonal weighted fixed basis bytes",
            8,
            n,
            q,
            inputs.fixed_effect_rank,
        ),
        "component_diagonal_projection_coefficients": _checked_product(
            "component diagonal projection bytes",
            8,
            q,
            inputs.fixed_effect_rank,
            v,
        ),
        "component_diagonal_fixed_tile": _checked_product(
            "component diagonal fixed tile bytes",
            8,
            sample_tile,
            inputs.fixed_effect_rank,
        ),
        "component_diagonal_feature_tile": _checked_product(
            "component diagonal feature tile bytes", 8, q, sample_tile, v
        ),
        "component_diagonal_genotype_tile": _checked_product(
            "component diagonal genotype tile bytes", 8, sample_tile, v
        ),
        "component_diagonal_pair_tile": _checked_product(
            "component diagonal pair tile bytes",
            one_pair_tile,
            pair_batch_width,
        ),
        "component_diagonal_annotation_product": _checked_product(
            "component diagonal annotation product bytes",
            8,
            sample_tile,
            k,
            pair_batch_width,
        ),
        "same_person_small_matrices": _checked_product(
            "same-person matrix bytes", 8, 3, c, c
        ),
        "aggregate_matrices": _checked_product(
            "aggregate matrix bytes", 8, 3, c, c
        ),
        # The M x P x C panel is resident only when it is requested; the
        # fit needs only its J x C x C sums within the jackknife blocks.
        "directional_panel": (
            _checked_product("directional panel bytes", 8, m, p, c)
            if inputs.write_directional_panel
            else 0
        ),
    }
    if inputs.num_inference_blocks:
        memory["block_directed_numerators"] = _checked_product(
            "block directed numerator bytes",
            8,
            inputs.num_inference_blocks,
            c,
            c,
        )
    if inputs.variant_layer_strata:
        # Stratum sums (FP64), per-SNP intercepts (FP64) and strata (int32).
        memory["variant_layer"] = _checked_product(
            "variant layer stratum sum bytes", 8, inputs.num_variant_partitions,
            k, inputs.variant_layer_strata, p, c,
        ) + _checked_product("variant layer per-SNP bytes", 12, m, k)
    if inputs.effective_third_moments:
        # One partition's sketches (N x KB), their Gram, a B x KB panel and
        # two B x B rotations; the per-partition traces and the B deleted
        # three-person sums.
        memory["third_moment_sketches"] = (
            _checked_product("third-moment sketch bytes", 8, n, k, b)
            + _checked_product("third-moment Gram bytes", 8, k * b, k * b + b)
            + _checked_product("third-moment rotation bytes", 16, b, b)
            + _checked_product(
                "third-moment output bytes", 8,
                inputs.num_variant_partitions + b, k, k, k,
            )
        )
    if inputs.target_layout == "symmetric":
        # The symmetric target product reads the base sources V_k and the
        # context products phi_a*phi_c in pass 2. The projected contextual
        # sources exist only transiently at the barrier (one (k, c) panel at
        # a time, for the leakage audit), and the rank-R correction needs
        # U^T D_c V_k from the barrier plus one correction block per tile.
        families = (
            inputs.target_family_count
            if inputs.target_family_count is not None
            else p
        )
        r = inputs.fixed_effect_rank
        memory["contextual_sources"] = _checked_product(
            "barrier contextual source bytes", 8, n, b
        )
        memory["barrier_fixed_coefficients"] = _checked_product(
            "barrier fixed coefficient bytes", 8, k, q, r, b
        )
        memory["context_products"] = _checked_product(
            "context product bytes", 8, n, families
        )
        memory["target_correction_block"] = _checked_product(
            "target correction bytes",
            8,
            v * q + r,
            q,
            target_probe_tile_width,
            target_annotation_batch_width,
        )
        memory["pair_reduction_tile_scratch"] = _checked_product(
            "pair reduction tile bytes",
            8,
            inputs.threads,
            q * q * target_probe_tile_width * 3 + 3 * q * q,
            _SYMMETRIC_REDUCER_CHUNK,
        )
        memory["protected_rhs_snapshot"] = (
            0
            if rhs_precomputed
            else _checked_product(
                "protected RHS snapshot bytes",
                8,
                n,
                target_tile_columns,
                target_annotation_batch_width,
            )
        )
        if inputs.effective_target_precision == "fp32":
            # FP32 right-hand sides (precomputed panel or tile and its
            # snapshot), an FP32 copy of the decoded block, one FP32 chunk
            # output, and the extra left-operand checksum vectors.
            memory["pass2_rhs"] //= 2
            memory["protected_rhs_snapshot"] //= 2
            memory["fp32_decoded_genotype_block"] = _checked_product(
                "FP32 decoded genotype bytes", 4, n, v
            )
            memory["fp32_chunk_output"] = _checked_product(
                "FP32 chunk output bytes",
                4,
                v,
                target_tile_columns,
                target_annotation_batch_width,
            )
            memory["fp32_left_checksum_vectors"] = _checked_product(
                "FP32 checksum vector bytes", 8, 9, n
            )
        memory["gemm_integrity_left_projection"] = _checked_product(
            "left projection bytes", 8, 8, n
        )
        memory["component_diagonal_permuted_coefficients"] = (
            _checked_product(
                "permuted projection bytes", 8, q, r, v
            )
            if k > 1
            else 0
        )
        # Same-person pair sums: each thread weights one sample's features
        # by an annotation and reduces every pair over contiguous variants,
        # so no genotype-sized pair tile exists; all pairs share one
        # annotation-product tile, and overlapping annotations keep a
        # transposed copy of the block's annotation weights.
        memory["component_diagonal_weighted_left"] = _checked_product(
            "weighted left feature bytes", 8, inputs.threads, q, v
        )
        memory["component_diagonal_pair_tile"] = 0
        memory["component_diagonal_annotation_product"] = _checked_product(
            "component diagonal annotation product bytes", 8, sample_tile, k, p
        )
        memory["component_diagonal_annotation_columns"] = _checked_product(
            "component diagonal annotation column bytes", 8, k, v
        )
    if inputs.effective_same_person_control_variate:
        # The squared-genotype masses (K x N), and for the correction after
        # pass 2 one annotation's z^2 - s (N x B) with one context-weighted
        # copy per thread, the B x C x C corrections, their fitted
        # coefficients and their mean, and one
        # tile of per-SNP row corrections (the panel is corrected in place).
        # The sketches and the diagonals it reads are counted above
        # (base_sources and component_kernel_diagonal).
        memory["same_person_control_variate"] = (
            _checked_product("squared-genotype mass bytes", 8, k, n)
            + _checked_product("square deviation bytes", 8, inputs.threads + 1, n, b)
            + _checked_product("control variate bytes", 8, b + 1, c, c)
            # The leave-one-vector-out coefficients: centred copies, sums and
            # the fitted corrections (B x C x C each).
            + _checked_product("control variate coefficient bytes", 8, 4, b, c, c)
            + 8 * min(_checked_product("row correction elements", m, p, c), CONTROL_VARIATE_ROW_TILE_ELEMENTS)
        )
    if inputs.effective_probe_column_diagnostic:
        # B per-probe C x C numerators, and per target tile the
        # annotation-weighted per-probe Gram cell sums of every fixed
        # partition of PROBE_DIAGNOSTIC_PARTITION_VARIANTS variants
        # (K x K_batch x P^2 x probes each).
        memory["probe_directed_numerators"] = _checked_product(
            "per-probe directed numerator bytes", 8, b, c, c
        )
        memory["probe_diagnostic_tile"] = _checked_product(
            "probe diagnostic tile bytes",
            8,
            -(-v // PROBE_DIAGNOSTIC_PARTITION_VARIANTS),
            k,
            target_annotation_batch_width,
            p,
            p,
            target_probe_tile_width,
        )
    if inputs.num_traits:
        t, h = inputs.num_traits, inputs.num_residual_components
        memory["fused_trait_inputs"] = _checked_product("trait inputs", 16, n, t + h)
        memory["fused_trait_scores"] = _checked_product("trait scores", 8, m, q, t)
        memory["fused_residual_information"] = _checked_product("trait information", 8, m, p, h)
        memory["fused_trait_pair_tile"] = one_pair_tile
        memory["fused_trait_score_tile"] = _checked_product("trait score tile", 8, v, q, t)
        memory["fused_trait_information_tile"] = _checked_product("trait information tile", 8, v, h)
    if inputs.device_count:
        for name in _HOST_PRODUCT_ARRAYS:
            memory.pop(name, None)
        # Per block in flight its PLINK bytes and probe signs; one device's
        # sketches; and every device's sums, once each and once in total.
        parts = inputs.device_count + 1
        memory["device_blocks"] = _checked_product(
            "device block bytes", SLOTS * inputs.device_count, v, -(-n // 4) + b)
        memory["device_context_products"] = memory["context_products"]
        memory["device_sources"] = _checked_product("device sketch bytes", 8, n, k, b)
        memory["device_diagonal_sums"] = _checked_product("device diagonal bytes", 8 * parts, n, k, q + 1)
        memory["device_set_sums"] = _checked_product(
            "device sum bytes", 8 * parts,
            b + inputs.num_inference_blocks + inputs.num_variant_partitions * inputs.variant_layer_strata, c, c)
        memory["device_variant_cancellation"] = _checked_product("device cancellation bytes", 16, m)
    subtotal = sum(memory.values())
    if subtotal > _MAX_INT64:
        raise OverflowError("resident memory subtotal exceeds signed 64-bit range")
    memory["allocator_headroom"] = math.ceil(
        subtotal * inputs.headroom_fraction
    )
    memory["thread_headroom"] = _checked_product(
        "thread headroom bytes", inputs.threads, 8 * 1024**2
    )
    memory["telemetry_publication_headroom"] = 64 * 1024**2
    peak = sum(memory.values())
    if peak > _MAX_INT64:
        raise OverflowError("peak resident memory exceeds signed 64-bit range")
    return memory, peak


def plan_generalized_gxe_variant_work(
    inputs: GeneralizedGxEPlanInputs,
) -> GeneralizedGxEWorkPlan:
    """Plan bounded memory without ever increasing physical descriptor passes."""
    n = inputs.num_samples
    m = inputs.num_variants
    q = inputs.num_basis
    k = inputs.num_annotations
    b = inputs.num_probes
    p = _checked_product("pair count numerator", q, q + 1) // 2
    c = _checked_product("component count", k, p)
    symmetric = inputs.target_layout == "symmetric"
    # GEMM columns per (annotation, probe) of the pass-2 target product.
    families = (
        (inputs.target_family_count if inputs.target_family_count is not None else p)
        if symmetric
        else q * q
    )
    total_rhs_columns = _checked_product("total RHS columns", k, families, b)
    pass1_flops = _checked_product("pass-1 work", 2, n, m, k, b)
    pass2_flops = _checked_product("pass-2 work", 2, n, m, k, families, b)
    if pass1_flops + pass2_flops > _MAX_INT64:
        raise OverflowError("total leading work exceeds signed 64-bit range")
    reduction_terms = (
        # One product per unordered pair of ordered-pair families: the
        # probe Gram Y Y^T is symmetric, so each product is formed once.
        _checked_product(
            "pair reduction product terms", m, k, b, q * q * (q * q + 1) // 2
        )
        if symmetric
        else _checked_product(
            "pair reduction product terms", m, k, b, q, q, q, q
        )
    )
    target_correction_flops = (
        _checked_product(
            "target correction work", 2, m, k, q, q, b, inputs.fixed_effect_rank
        )
        if symmetric
        else 0
    )
    barrier_projection_flops = _checked_product(
        "barrier projection work", 6, n, k, q, b, inputs.fixed_effect_rank
    )
    component_residualization_flops = _checked_product(
        "component residualization work",
        4,
        n,
        m,
        q,
        inputs.fixed_effect_rank,
    )
    component_annotation_flops = _checked_product(
        "component annotation work", 2, n, m, k, p
    )
    output_size = (
        _checked_product(
            "directional output bytes",
            inputs.output_storage_bytes,
            m,
            k,
            p,
            p,
        )
        if inputs.write_directional_panel
        else 0
    )
    output_size += _checked_product(
        "block directed numerator output bytes",
        8,
        inputs.num_inference_blocks,
        c,
        c,
    )
    if inputs.variant_layer_strata:
        # Intercept LD scores (float32) and strata (uint8) per SNP and
        # annotation, the ratio matrices (float32, partitions x K x S x K x P
        # x P), the annotations (FP64, also kept by composable references) and
        # about _VARIANT_IDENTIFIER_BYTES of identifiers per SNP.
        output_size += _checked_product("variant layer per-SNP output bytes", 5, m, k)
        output_size += _checked_product(
            "variant layer ratio output bytes", 4, inputs.num_variant_partitions,
            k, inputs.variant_layer_strata, k, p, p,
        )
        output_size += _checked_product(
            "variant layer identifier output bytes", _VARIANT_IDENTIFIER_BYTES, m
        )
        if not inputs.write_composable_payload:
            output_size += _checked_product("variant layer annotation output bytes", 8, m, k)
    if inputs.write_composable_payload:
        output_size += _checked_product(
            "composable annotation output bytes", 8, m, k
        )
        output_size += _checked_product(
            "composable component diagonal output bytes", 8, c, n
        )
    if inputs.num_traits:
        output_size += _checked_product("fused trait output bytes", 8, m,
            q*inputs.num_traits+p*inputs.num_residual_components)

    preferred_variant_width = min(inputs.preferred_variant_block_width or DEFAULT_VARIANT_BLOCK_WIDTH, m)
    preferred_target_batch = min(
        k,
        _TARGET_ANNOTATION_BATCH_LIMIT
        if inputs.preferred_target_annotation_batch_width is None
        else inputs.preferred_target_annotation_batch_width,
    )
    explicit_target_tile = (
        inputs.preferred_target_probe_tile_width is not None
        or inputs.preferred_rhs_tile_columns is not None
    )
    if inputs.preferred_target_probe_tile_width is not None:
        preferred_probe_tile_width = inputs.preferred_target_probe_tile_width
    elif inputs.preferred_rhs_tile_columns is not None:
        preferred_probe_tile_width = min(
            b, max(1, inputs.preferred_rhs_tile_columns // families)
        )
    else:
        # Decoupled default: enough probes that one target GEMM call has
        # about _TARGET_GEMM_PREFERRED_COLUMNS columns.
        preferred_probe_tile_width = min(
            b,
            max(
                1,
                math.ceil(
                    _TARGET_GEMM_PREFERRED_COLUMNS
                    / (families * preferred_target_batch)
                ),
            ),
        )
    minimum_probe_tile_width = (
        1
        if explicit_target_tile
        else min(
            preferred_probe_tile_width,
            max(
                1,
                math.ceil(
                    _TARGET_GEMM_MINIMUM_COLUMNS
                    / (families * preferred_target_batch)
                ),
            ),
        )
    )
    explicit_source_tile = inputs.preferred_source_probe_tile_width is not None
    # Pass 1 forms each source with one GEMM per block and annotation batch
    # by default. Source and target tiles are independent: only the target
    # tile shapes the pass-2 right-hand side.
    preferred_source_probe_tile_width = (
        b if not explicit_source_tile else inputs.preferred_source_probe_tile_width
    )

    def source_batch_limit(probe_tile_width: int) -> int:
        one_annotation_output = _checked_product(
            "one-annotation source output bytes", 8, n, probe_tile_width
        )
        return min(
            k,
            (
                _SOURCE_ANNOTATION_BATCH_LIMIT
                if inputs.preferred_source_annotation_batch_width is None
                else inputs.preferred_source_annotation_batch_width
            ),
            max(1, _SOURCE_ANNOTATION_BATCH_BYTE_LIMIT // one_annotation_output),
        )

    def candidate_at(
        *,
        variant_width: int,
        probe_tile_width: int,
        source_probe_tile_width: int,
        rhs_precomputed: bool,
    ) -> tuple[int, int, int, int, int, bool, dict[str, int], int] | None:
        target_tile_columns = _checked_product(
            "target tile columns", families, probe_tile_width
        )
        maximum_target_batch_width = preferred_target_batch
        for target_batch_width in range(maximum_target_batch_width, 0, -1):
            rhs_resident_columns = (
                total_rhs_columns
                if rhs_precomputed
                else target_tile_columns * target_batch_width
            )
            for source_batch_width in range(
                source_batch_limit(source_probe_tile_width), 0, -1
            ):
                memory, peak = _memory_candidate(
                    inputs,
                    variant_width=variant_width,
                    rhs_resident_columns=rhs_resident_columns,
                    target_tile_columns=target_tile_columns,
                    source_probe_tile_width=source_probe_tile_width,
                    source_annotation_batch_width=source_batch_width,
                    target_annotation_batch_width=target_batch_width,
                    target_probe_tile_width=probe_tile_width,
                    rhs_precomputed=rhs_precomputed,
                )
                if peak <= inputs.memory_limit_bytes:
                    return (
                        variant_width,
                        probe_tile_width,
                        source_probe_tile_width,
                        source_batch_width,
                        target_batch_width,
                        rhs_precomputed,
                        memory,
                        peak,
                    )
        return None

    def tiled_ladder():
        """Yield (variant, target tile, source tile) in order of preference.

        Narrow the target tile to the minimum GEMM width first, then the
        source tile, then the genotype block down to 1024 variants; only
        then fall back to the original order (block to one variant, then
        target tile, then source tile). Explicit tiles are kept until the
        final fallback.
        """
        variant_width = preferred_variant_width
        probe_tile_width = preferred_probe_tile_width
        source_probe_tile_width = preferred_source_probe_tile_width
        yield variant_width, probe_tile_width, source_probe_tile_width
        while probe_tile_width > minimum_probe_tile_width:
            probe_tile_width = max(minimum_probe_tile_width, probe_tile_width // 2)
            yield variant_width, probe_tile_width, source_probe_tile_width
        if not explicit_source_tile:
            floor = min(source_probe_tile_width, max(1, probe_tile_width))
            while source_probe_tile_width > floor:
                source_probe_tile_width = max(floor, source_probe_tile_width // 2)
                yield variant_width, probe_tile_width, source_probe_tile_width
        variant_floor = min(variant_width, _PLANNER_MINIMUM_PREFERRED_BLOCK)
        while variant_width > variant_floor:
            variant_width = max(variant_floor, variant_width // 2)
            yield variant_width, probe_tile_width, source_probe_tile_width
        while variant_width > 1:
            variant_width = max(1, variant_width // 2)
            yield variant_width, probe_tile_width, source_probe_tile_width
        while probe_tile_width > 1:
            probe_tile_width = max(1, probe_tile_width // 2)
            yield 1, probe_tile_width, source_probe_tile_width
        while source_probe_tile_width > 1:
            source_probe_tile_width = max(1, source_probe_tile_width // 2)
            yield 1, 1, source_probe_tile_width

    selected: tuple[
        int, int, int, int, int, bool, dict[str, int], int
    ] | None = None
    device: dict[str, int] = {}
    if inputs.device_count:
        device = device_plan(
            inputs.device_memory_bytes, n=n, q=q, r=inputs.fixed_effect_rank, k=k, families=families, probes=b,
            sets=inputs.num_inference_blocks + inputs.num_variant_partitions * inputs.variant_layer_strata,
            panel=inputs.write_directional_panel,
            digits=STANDARD if inputs.effective_target_precision == "fp32" else FINE,
        )
        if not device["block"]:
            raise MemoryError(
                f"this reference needs {device['standing_bytes'] / 0.85 / 2**30:.1f} GiB of GPU memory before any block "
                f"of variants, and a GPU has {inputs.device_memory_bytes / 2**30:.1f} GiB free; use fewer random "
                "vectors, annotations or contexts, or a larger GPU"
            )
        variant_width = min(inputs.preferred_variant_block_width or device["block"], device["block"], m)
        while selected is None and variant_width:
            selected = candidate_at(variant_width=variant_width, probe_tile_width=b, source_probe_tile_width=b,
                                    rhs_precomputed=False)
            variant_width //= 2
    elif inputs.rhs_policy in {"auto", "precompute"}:
        selected = candidate_at(
            variant_width=preferred_variant_width,
            probe_tile_width=preferred_probe_tile_width,
            source_probe_tile_width=preferred_source_probe_tile_width,
            rhs_precomputed=True,
        )
        if selected is None and inputs.rhs_policy == "precompute":
            variant_width = preferred_variant_width
            probe_tile_width = preferred_probe_tile_width
            source_probe_tile_width = preferred_source_probe_tile_width
            while selected is None:
                if variant_width > 1:
                    variant_width = max(1, variant_width // 2)
                elif probe_tile_width > 1:
                    probe_tile_width = max(1, probe_tile_width // 2)
                elif source_probe_tile_width > 1:
                    source_probe_tile_width = max(
                        1, source_probe_tile_width // 2
                    )
                else:
                    break
                selected = candidate_at(
                    variant_width=variant_width,
                    probe_tile_width=probe_tile_width,
                    source_probe_tile_width=source_probe_tile_width,
                    rhs_precomputed=True,
                )

    if selected is None and inputs.rhs_policy != "precompute" and not inputs.device_count:
        for variant_width, probe_tile_width, source_probe_tile_width in tiled_ladder():
            selected = candidate_at(
                variant_width=variant_width,
                probe_tile_width=probe_tile_width,
                source_probe_tile_width=source_probe_tile_width,
                rhs_precomputed=False,
            )
            if selected is not None:
                break
    if selected is None:
        panel = _checked_product("per-SNP panel bytes", inputs.output_storage_bytes, inputs.num_variants,
                                 inputs.num_annotations, *(2*[inputs.num_basis*(inputs.num_basis+1)//2]))
        raise MemoryError(
            "memory limit cannot admit fixed global sources and minimum two-pass tiles"
            + (f"; the per-SNP LD scores of every component alone take {panel/1e9:,.0f} GB, which a reference "
               "that stores their sums within the jackknife blocks does not hold (composable references need them; "
               "build one reference with all annotation columns instead)"
               if inputs.write_directional_panel and 2*panel > inputs.memory_limit_bytes else "")
        )

    (
        variant_width,
        probe_tile_width,
        source_probe_tile_width,
        source_annotation_batch_width,
        target_annotation_batch_width,
        rhs_precomputed,
        memory,
        peak,
    ) = selected
    rhs_width = _checked_product(
        "selected target tile columns", families, probe_tile_width
    )
    decoded_blocks = math.ceil(m / variant_width)
    pass1_rhs_products = _checked_product(
        "pass-1 RHS products", m, k, b
    )
    pass2_rhs_products = _checked_product(
        "pass-2 RHS products",
        n,
        k,
        families,
        b,
        1 if rhs_precomputed else decoded_blocks,
    )
    target_cross_scale_products = _checked_product(
        "target cross scaling products", m, k, q, q, b
    )
    pair_reduction_flops = _checked_product(
        "pair reduction flops", 2, reduction_terms
    )
    directed_aggregation_flops = _checked_product(
        "directed aggregation flops", 2, m, k, k, p, p
    )
    # Per partition the Gram, then per unordered annotation triple three
    # B x B products (its share of the panel and the two rotations).
    third_moment_flops = (
        _checked_product(
            "third-moment Gram flops", 2, n, k * b, k * b,
            inputs.num_variant_partitions,
        )
        + _checked_product(
            "third-moment triple flops", 6, b, b, b,
            k * (k + 1) * (k + 2) // 6, inputs.num_variant_partitions,
        )
        if inputs.effective_third_moments
        else 0
    )
    total_estimated_flops = sum(
        (
            pass1_flops,
            pass2_flops,
            barrier_projection_flops,
            component_residualization_flops,
            component_annotation_flops,
            pair_reduction_flops,
            directed_aggregation_flops,
            third_moment_flops,
            target_correction_flops,
        )
    )
    if total_estimated_flops > _MAX_INT64:
        raise OverflowError("total estimated work exceeds signed 64-bit range")
    selected_sample_tile = min(
        inputs.component_diagonal_sample_tile_width, n
    )
    selected_one_pair_tile = _checked_product(
        "selected component pair tile bytes",
        8,
        selected_sample_tile,
        min(variant_width, m),
    )
    component_pair_batch_width = (
        p
        if symmetric
        else memory["component_diagonal_pair_tile"] // selected_one_pair_tile
    )
    descriptor_bytes_per_pass = (
        _checked_product("BED bytes", math.ceil(n / 4), m)
        if inputs.genotype_format == "bed"
        else None
    )
    return GeneralizedGxEWorkPlan(
        dimensions={
            "N": n,
            "M": m,
            "Q": q,
            "P": p,
            "K": k,
            "C": c,
            "B": b,
            **({"T": inputs.num_traits, "H": inputs.num_residual_components}
               if inputs.num_traits else {}),
            **({"J": inputs.num_inference_blocks}
               if inputs.num_inference_blocks else {}),
            **({"S": inputs.variant_layer_strata,
                "partitions": inputs.num_variant_partitions}
               if inputs.variant_layer_strata else {}),
        },
        work={
            "pass1_flops": pass1_flops,
            "pass2_flops": pass2_flops,
            "total_leading_flops": pass1_flops + pass2_flops,
            "barrier_projection_flops": barrier_projection_flops,
            "component_residualization_flops": (
                component_residualization_flops
            ),
            "component_annotation_flops": component_annotation_flops,
            "pair_reduction_product_terms": reduction_terms,
            "pair_reduction_flops": pair_reduction_flops,
            "directed_aggregation_flops": directed_aggregation_flops,
            "third_moment_flops": third_moment_flops,
            "total_estimated_flops": total_estimated_flops,
            "pass1_rhs_products": pass1_rhs_products,
            "pass2_rhs_products": pass2_rhs_products,
            "target_cross_scale_products": target_cross_scale_products,
            **(
                {"target_correction_flops": target_correction_flops}
                if symmetric
                else {}
            ),
        },
        memory=memory,
        tiling={
            "variant_block_width": variant_width,
            "total_rhs_columns": total_rhs_columns,
            "rhs_tile_columns": rhs_width,
            "rhs_precomputed": rhs_precomputed,
            "probe_tile_width": probe_tile_width,
            "source_probe_tile_width": source_probe_tile_width,
            "source_annotation_batch_width": source_annotation_batch_width,
            "target_annotation_batch_width": target_annotation_batch_width,
            "component_pair_batch_width": component_pair_batch_width,
            "pass1_decoded_blocks": decoded_blocks,
            "pass2_decoded_blocks": decoded_blocks,
            "target_layout": inputs.target_layout,
            "target_family_count": families,
            "target_gemm_columns": rhs_width * target_annotation_batch_width,
            "probe_design": inputs.probe_design,
            "target_precision": inputs.effective_target_precision,
            "target_person_chunk": (
                min(
                    n,
                    inputs.target_person_chunk
                    if inputs.target_person_chunk is not None
                    else DEFAULT_FP32_TARGET_PERSON_CHUNK,
                )
                if inputs.effective_target_precision == "fp32" and not inputs.device_count
                else None
            ),
            "device_count": inputs.device_count,
            "device_scratch_bytes": device.get("scratch_bytes", 0),
            "probe_column_diagnostic": inputs.effective_probe_column_diagnostic,
            "third_moments": inputs.effective_third_moments,
            "same_person_control_variate": inputs.effective_same_person_control_variate,
            "directional_panel": inputs.write_directional_panel,
        },
        descriptor={
            "format": inputs.genotype_format,
            "planned_complete_passes": 2,
            "planned_variant_record_visits": 2 * m,
            "estimated_bytes_per_pass": descriptor_bytes_per_pass,
        },
        ledger={
            "planned_reference_genotype_passes": 2,
            "observed_reference_genotype_passes": 0,
            "planned_retained_variant_visits": 2 * m,
            "observed_retained_variant_visits": 0,
            "duplicate_retained_variant_visits": 0,
            "pass1_decoded_blocks": 0,
            "pass2_decoded_blocks": 0,
            "retry_count": 0,
            "repair_count": 0,
            "fallback_count": 0,
            "integrity_failure_count": 0,
        },
        output_size_bytes=output_size,
        peak_resident_bytes=peak,
        memory_limit_bytes=inputs.memory_limit_bytes,
    )


@dataclass
class TwoPassLedger:
    num_variants: int
    planned_reference_genotype_passes: int = 2
    observed_reference_genotype_passes: int = 0
    planned_retained_variant_visits: int = field(init=False)
    observed_retained_variant_visits: int = 0
    duplicate_retained_variant_visits: int = 0
    pass1_decoded_blocks: int = 0
    pass2_decoded_blocks: int = 0
    retry_count: int = 0
    repair_count: int = 0
    fallback_count: int = 0
    integrity_failure_count: int = 0
    _active_pass: int | None = field(default=None, init=False, repr=False)
    _next_variant: dict[int, int] = field(
        default_factory=lambda: {1: 0, 2: 0}, init=False, repr=False
    )

    def __post_init__(self) -> None:
        _require_positive_int("num_variants", self.num_variants)
        if self.planned_reference_genotype_passes != 2:
            raise ValueError("the generalized estimator always plans exactly two passes")
        self.planned_retained_variant_visits = 2 * self.num_variants

    def begin_pass(self, pass_number: int) -> None:
        if pass_number not in {1, 2}:
            raise ValueError("pass_number must be 1 or 2")
        if self._active_pass is not None:
            raise RuntimeError("a descriptor pass is already active")
        if pass_number != self.observed_reference_genotype_passes + 1:
            raise RuntimeError("descriptor passes must occur once in order")
        self._active_pass = pass_number
        self.observed_reference_genotype_passes += 1

    def record_block(self, row_start: int, row_stop: int) -> None:
        if self._active_pass is None:
            raise RuntimeError("no descriptor pass is active")
        if (
            isinstance(row_start, bool)
            or isinstance(row_stop, bool)
            or not isinstance(row_start, int)
            or not isinstance(row_stop, int)
            or row_start < 0
            or row_stop <= row_start
            or row_stop > self.num_variants
        ):
            raise ValueError("decoded block bounds are invalid")
        pass_number = self._active_pass
        expected = self._next_variant[pass_number]
        if row_start < expected:
            self.duplicate_retained_variant_visits += min(expected, row_stop) - row_start
        elif row_start > expected:
            self.integrity_failure_count += 1
            raise RuntimeError("descriptor pass skipped retained variants")
        self.observed_retained_variant_visits += row_stop - row_start
        self._next_variant[pass_number] = max(expected, row_stop)
        if pass_number == 1:
            self.pass1_decoded_blocks += 1
        else:
            self.pass2_decoded_blocks += 1

    def finish_pass(self) -> None:
        if self._active_pass is None:
            raise RuntimeError("no descriptor pass is active")
        pass_number = self._active_pass
        if self._next_variant[pass_number] != self.num_variants:
            self.integrity_failure_count += 1
            raise RuntimeError("descriptor pass ended before all variants were visited")
        self._active_pass = None

    def record_retry(self) -> None:
        self.retry_count += 1

    def record_repair(self) -> None:
        self.repair_count += 1

    def record_fallback(self) -> None:
        self.fallback_count += 1

    def record_integrity_failure(self) -> None:
        self.integrity_failure_count += 1

    def validate_pass1_barrier(self) -> None:
        """Validate the hard barrier after exactly one complete source pass."""
        if self._active_pass is not None:
            raise RuntimeError("pass 1 remains active at the source barrier")
        expected = {
            "observed_reference_genotype_passes": 1,
            "observed_retained_variant_visits": self.num_variants,
            "duplicate_retained_variant_visits": 0,
            "pass2_decoded_blocks": 0,
            "retry_count": 0,
            "fallback_count": 0,
            "integrity_failure_count": 0,
        }
        for name, value in expected.items():
            if getattr(self, name) != value:
                raise RuntimeError(
                    f"clean pass-1 barrier requires {name}={value}"
                )
        if self._next_variant[1] != self.num_variants:
            raise RuntimeError("pass-1 barrier precedes the final retained variant")
        if self._next_variant[2] != 0:
            raise RuntimeError("pass 2 started before the pass-1 barrier")

    def validate_clean_completion(self) -> None:
        if self._active_pass is not None:
            raise RuntimeError("a descriptor pass remains active")
        expected = {
            "observed_reference_genotype_passes": 2,
            "duplicate_retained_variant_visits": 0,
            "observed_retained_variant_visits": 2 * self.num_variants,
            "retry_count": 0,
            "fallback_count": 0,
            "integrity_failure_count": 0,
        }
        for name, value in expected.items():
            if getattr(self, name) != value:
                raise RuntimeError(f"clean two-pass ledger requires {name}={value}")

    def to_dict(self) -> dict[str, int]:
        return {
            "planned_reference_genotype_passes": self.planned_reference_genotype_passes,
            "observed_reference_genotype_passes": self.observed_reference_genotype_passes,
            "planned_retained_variant_visits": self.planned_retained_variant_visits,
            "observed_retained_variant_visits": self.observed_retained_variant_visits,
            "duplicate_retained_variant_visits": self.duplicate_retained_variant_visits,
            "pass1_decoded_blocks": self.pass1_decoded_blocks,
            "pass2_decoded_blocks": self.pass2_decoded_blocks,
            "retry_count": self.retry_count,
            "repair_count": self.repair_count,
            "fallback_count": self.fallback_count,
            "integrity_failure_count": self.integrity_failure_count,
        }
