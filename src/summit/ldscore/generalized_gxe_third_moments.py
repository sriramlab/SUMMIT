"""Three-person moments of the reference kernels, for the fit's standard errors.

For annotation a let K_a = X diag(A_a) X' / M_a, with X the standardized genotypes of the reference people and M_a the
annotation mass, so that the different-person entries of K_a average the LD scores (Gram units). The variance of the
fit's quadratic forms has a part that involves three distinct people,

    lambda3[a, b, c] = mean over ordered distinct (i, i', i'') of K_a[i, i'] K_b[i', i''] K_c[i'', i],

a property of the population's LD (like an LD score), not of the sample size, so one reference serves every trait and
every sample size drawn from the same population. Pass 1 of the reference build estimates it per partition h of the
variant layer (a chromosome). With K^h_a the kernel of h's SNPs, the stored arrays (raw, without the 1/M_a) are
unbiased probe estimates of tr(K^h_a K^h_b K^h_c) (``third_moment_cubic``) and tr(K^h_a K^h_b) (``third_moment_square``)
from the Gram of the unprojected pass-1 sketches over pairs of distinct probes, and the exact traces tr(K^h_a)
(``third_moment_trace``). The three-person part of partition h removes the terms in which a person repeats, with each
person's diagonal entry replaced by the partition mean chi[h, a] = tr(K^h_a) / n:

    T3[h] = cubic[h] - sum over the three roles of chi_a square_bc + 2 n chi_a chi_b chi_c,

and lambda3 = sum_h T3[h] / (M_a M_b M_c n (n - 1) (n - 2)). Triples of SNPs on different chromosomes have no LD, so
their three-person moments vanish in the population and the per-partition sums drop only their sketch noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

THIRD_MOMENT_ARRAY_NAMES = ("third_moment_cubic", "third_moment_square", "third_moment_trace")
THIRD_MOMENT_SCHEMA = "summit.generalized_gxe.third_moments.v1"
THIRD_MOMENT_ESTIMATOR = "partition_gram_of_unprojected_pass1_sketches_distinct_probes_v1"
REPEATED_PERSON_TERMS = "partition_mean_diagonal_v1"


def third_moment_record(probes: int) -> dict[str, Any]:
    """The manifest record of the third-moment arrays (inside the variant layer record)."""
    return {
        "schema": THIRD_MOMENT_SCHEMA,
        "estimator": THIRD_MOMENT_ESTIMATOR,
        "probes": int(probes),
        "repeated_person_terms": REPEATED_PERSON_TERMS,
        "units": "raw_traces_of_partition_kernels",
    }


def validate_third_moments(layer_record: Mapping[str, Any] | None, arrays: Mapping[str, Any], *, k: int) -> None:
    """The third-moment arrays come whole, inside a variant layer whose record describes them."""
    present = set(THIRD_MOMENT_ARRAY_NAMES).intersection(arrays)
    record = None if layer_record is None else layer_record.get("third_moments")
    if present and present != set(THIRD_MOMENT_ARRAY_NAMES):
        raise ValueError("generalized reference third moments are incomplete")
    if bool(present) != (record is not None):
        raise ValueError("generalized reference third moments and their record disagree")
    if not present:
        return
    if not isinstance(record, Mapping) or record.get("schema") != THIRD_MOMENT_SCHEMA:
        raise ValueError("generalized reference third-moment schema is unsupported")
    partitions = len(layer_record["partitions"]["labels"])
    expected = {
        "third_moment_cubic": (partitions, k, k, k),
        "third_moment_square": (partitions, k, k),
        "third_moment_trace": (partitions, k),
    }
    for name, shape in expected.items():
        value = np.asarray(arrays[name])
        if value.shape != shape or not np.all(np.isfinite(value)):
            raise ValueError(f"generalized reference array {name!r} is invalid")
    if int(record.get("probes", 0)) < 3:
        raise ValueError("generalized reference third moments need at least 3 probes")


@dataclass(frozen=True)
class ThreePersonMoments:
    """lambda3 (K x K x K, Gram units) and each partition's raw three-person sum T3 (partitions x K x K x K)."""

    value: np.ndarray
    partition_sums: np.ndarray
    partitions: tuple[str, ...]


def three_person_moments(reference: Any, *, partitions: Any = None) -> ThreePersonMoments | None:
    """lambda3 of ``reference`` over all its partitions, or over the partition labels in ``partitions``.

    None when the reference has no third moments (built before 21 December 2026, without a variant layer, or composed
    from several references).
    """
    if getattr(reference, "third_moment_cubic", None) is None:
        return None
    labels = tuple(str(label) for label in reference.manifest["variant_layer"]["partitions"]["labels"])
    n = float(reference.n_samples)
    masses = np.asarray(reference.manifest["axes"]["annotations"]["masses"], dtype=np.float64)
    cubic = np.asarray(reference.third_moment_cubic, dtype=np.float64)
    square = np.asarray(reference.third_moment_square, dtype=np.float64)
    chi = np.asarray(reference.third_moment_trace, dtype=np.float64) / n
    repeated = (
        np.einsum("ha,hbc->habc", chi, square)
        + np.einsum("hb,hca->habc", chi, square)
        + np.einsum("hc,hab->habc", chi, square)
    )
    sums = cubic - repeated + 2.0 * n * np.einsum("ha,hb,hc->habc", chi, chi, chi)
    if partitions is None:
        keep = np.ones(len(labels), dtype=bool)
    else:
        wanted = {str(label) for label in partitions}
        unknown = wanted.difference(labels)
        if unknown:
            raise ValueError(f"unknown partitions: {sorted(unknown)}")
        keep = np.array([label in wanted for label in labels])
    scale = np.einsum("a,b,c->abc", masses, masses, masses) * n * (n - 1.0) * (n - 2.0)
    value = sums[keep].sum(axis=0) / scale
    value.setflags(write=False)
    sums.setflags(write=False)
    return ThreePersonMoments(value=value, partition_sums=sums, partitions=labels)
