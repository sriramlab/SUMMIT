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

The cubic estimate is a third-order U-statistic in the B probes. Its first-order part has relative variance about
18 / (B N_eff), with N_eff = (sum_h tr C_h^3)^2 / sum_h tr C_h^6 the effective number of LD blocks behind the cubic
traces (long-range LD lowers it); the second- and third-order parts fall as 1 / B^2 and 1 / B^3 and grow with the
number of LD blocks in a partition, which is why the sums are kept per chromosome (the probes' entries on different
chromosomes are independent, and so are the partitions' estimates). Pass 1 also stores ``third_moment_probe_deleted``
(B x K x K x K), the sum over partitions of T3 recomputed without each probe in turn. Probe s enters the cubic trace
only through the s-th diagonal entries of the three rotations of G_ab G_bc G_ca (same-probe Gram entries are zero, so
no term holds s twice) and the square sums only through row and column s, so all B deletions cost two extra B x B
products per triple. Their delete-one jackknife gives the standard error of lambda3. It counts the second- and
third-order parts two and three times (the Efron-Stein bias), so it is close when a few LD blocks dominate, the case of
most probe noise, and conservative otherwise.

A fit on some of the target SNPs needs the kept-SNP kernel in the middle (the kernel of the moment) and the full
kernels outside (those of the phenotypic covariance). The three-person sum is linear in its middle kernel, a sum over
the middle SNPs j of A_jb tau_j[a, c] with tau_j a per-SNP third-order LD score. The reference keeps each partition's
sum, not tau_j, so whole partitions are kept or dropped exactly, and a partition that loses some SNPs keeps the share
of its annotation weight that they carry (its kept SNPs are taken as representative of it). The middle mass is the
kept mass M_b, the outer masses the full ones. The LD score does not predict tau_j well enough to apportion by it:
wide blocks of weak LD and tight blocks of strong LD with the same LD scores differ several-fold in tau_j.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

THIRD_MOMENT_ARRAY_NAMES = (
    "third_moment_cubic",
    "third_moment_square",
    "third_moment_trace",
    "third_moment_probe_deleted",
)
# The delete-one-probe jackknife needs B - 3 > 0 probes in every deletion.
MINIMUM_THIRD_MOMENT_PROBES = 4
THIRD_MOMENT_SCHEMA = "summit.generalized_gxe.third_moments.v1"
THIRD_MOMENT_ESTIMATOR = "partition_gram_of_unprojected_pass1_sketches_distinct_probes_v1"
REPEATED_PERSON_TERMS = "partition_mean_diagonal_v1"
KEPT_MIDDLE = "kept_partitions_exact_within_partition_by_annotation_weight_v1"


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
        if set(THIRD_MOMENT_ARRAY_NAMES) - present == {"third_moment_probe_deleted"}:
            raise ValueError("generalized reference third moments lack their delete-one-probe sums (a development "
                             "build before 21 December 2026); rebuild the reference")
        raise ValueError("generalized reference third moments are incomplete")
    if bool(present) != (record is not None):
        raise ValueError("generalized reference third moments and their record disagree")
    if not present:
        return
    if not isinstance(record, Mapping) or record.get("schema") != THIRD_MOMENT_SCHEMA:
        raise ValueError("generalized reference third-moment schema is unsupported")
    probes = int(record.get("probes", 0))
    if probes < MINIMUM_THIRD_MOMENT_PROBES:
        raise ValueError(f"generalized reference third moments need at least {MINIMUM_THIRD_MOMENT_PROBES} probes")
    partitions = len(layer_record["partitions"]["labels"])
    expected = {
        "third_moment_cubic": (partitions, k, k, k),
        "third_moment_square": (partitions, k, k),
        "third_moment_trace": (partitions, k),
        "third_moment_probe_deleted": (probes, k, k, k),
    }
    for name, shape in expected.items():
        value = np.asarray(arrays[name])
        if value.shape != shape or not np.all(np.isfinite(value)):
            raise ValueError(f"generalized reference array {name!r} is invalid")


@dataclass(frozen=True)
class ThreePersonMoments:
    """lambda3 (K x K x K, Gram units; middle index = the kernel of the moment), its delete-one-probe replicates
    (B x K x K x K, same units), its probe standard error and the relative standard error of the all-SNP lambda3
    (both K x K x K), each partition's raw three-person sum T3 (partitions x K x K x K, all SNPs), and how a target
    restriction entered (None without one)."""

    value: np.ndarray
    replicates: np.ndarray
    standard_error: np.ndarray
    relative_standard_error: np.ndarray
    partition_sums: np.ndarray
    partitions: tuple[str, ...]
    probes: int
    kept_middle: str | None = None


def kept_partition_shares(reference: Any) -> np.ndarray:
    """The share of each partition's three-person sum that its kept target SNPs carry in the middle kernel
    (partitions x K, by middle annotation b): the kept annotation weight of the partition over its weight over all
    SNPs, 1 for an intact partition and 0 for a dropped one. A restricted reference stores the kept weights only, so
    the weights over all SNPs come from its restriction record (``source_partition_masses``)."""
    labels = reference.manifest["variant_layer"]["partitions"]["labels"]
    weights = np.asarray(reference.annotations, dtype=np.float64)
    partition = np.asarray(reference.variant_layer_partition, dtype=np.int64)
    kept = np.asarray(reference.target_mask_bool, dtype=np.float64)
    retained = np.zeros((len(labels), weights.shape[1]))
    np.add.at(retained, partition, weights * kept[:, None])
    restriction = getattr(reference, "target_restriction", None) or {}
    if "source_partition_masses" not in restriction:
        raise ValueError("the restricted reference does not record its partitions' weights over all SNPs; restrict "
                         "the unrestricted reference again")
    total = np.asarray(restriction["source_partition_masses"], dtype=np.float64)
    if total.shape != retained.shape or np.any(retained > total * (1.0 + 1e-9) + 1e-12):
        raise ValueError("the restriction record's partition weights do not match the reference")
    return np.divide(retained, total, out=np.zeros_like(total), where=total > 0.0)


def three_person_moments(reference: Any) -> ThreePersonMoments | None:
    """lambda3 of ``reference`` with its delete-one-probe jackknife standard error.

    None when the reference has no third moments (built before 21 December 2026, without a variant layer, or composed
    from several references). The deleted sums run over all partitions and all SNPs. A target restriction keeps
    their relative deviations from the all-SNP lambda3, scaled by
    f = sqrt(sum_h s_h^2 |T3_h| sum_h |T3_h|) / sum_h s_h |T3_h| for kept shares s_h, which is 1 for a restriction that
    keeps the same share of every partition and sqrt(1 / kept fraction) for one that drops whole partitions (taking
    each partition's noise variance as proportional to its sum).
    """
    if getattr(reference, "third_moment_cubic", None) is None:
        return None
    labels = tuple(str(label) for label in reference.manifest["variant_layer"]["partitions"]["labels"])
    n = float(reference.n_samples)
    # The traces run over every SNP, so they take the full (source) masses, also after a target restriction.
    source = getattr(reference, "source_masses", None)
    masses = np.asarray(
        reference.manifest["axes"]["annotations"]["masses"] if source is None else source, dtype=np.float64
    )
    cubic = np.asarray(reference.third_moment_cubic, dtype=np.float64)
    square = np.asarray(reference.third_moment_square, dtype=np.float64)
    chi = np.asarray(reference.third_moment_trace, dtype=np.float64) / n
    repeated = (
        np.einsum("ha,hbc->habc", chi, square)
        + np.einsum("hb,hca->habc", chi, square)
        + np.einsum("hc,hab->habc", chi, square)
    )
    sums = cubic - repeated + 2.0 * n * np.einsum("ha,hb,hc->habc", chi, chi, chi)
    deleted = np.asarray(reference.third_moment_probe_deleted, dtype=np.float64)
    probes = deleted.shape[0]
    full_scale = np.einsum("a,b,c->abc", masses, masses, masses) * n * (n - 1.0) * (n - 2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        full = np.where(full_scale > 0.0, sums.sum(axis=0) / full_scale, 0.0)
        replicates = np.where(full_scale > 0.0, deleted / full_scale, 0.0)
        spread = replicates - replicates.mean(axis=0)
        full_error = np.sqrt((probes - 1.0) / probes * np.einsum("sabc,sabc->abc", spread, spread))
        relative = np.where(full != 0.0, full_error / np.abs(full), np.inf)
    relative = np.where(full_scale > 0.0, relative, 0.0)
    value, error, kept_middle = full, full_error, None
    if getattr(reference, "target_restriction", None) is not None:
        shares = kept_partition_shares(reference)[:, None, :, None]
        middle = np.asarray(reference.annotations, dtype=np.float64)[reference.target_mask_bool].sum(axis=0)
        scale = np.einsum("a,b,c->abc", masses, middle, masses) * n * (n - 1.0) * (n - 2.0)
        size = np.abs(sums)
        with np.errstate(divide="ignore", invalid="ignore"):
            value = np.where(scale > 0.0, (sums * shares).sum(axis=0) / scale, 0.0)
            inflation = np.sqrt((shares * shares * size).sum(axis=0) * size.sum(axis=0)) / (shares * size).sum(axis=0)
            inflation = np.where(np.isfinite(inflation), inflation, 1.0)
            # Each replicate keeps its relative deviation from the all-SNP lambda3, scaled by the inflation.
            replicates = np.where(full != 0.0, value * (1.0 + inflation * (replicates / full - 1.0)), value)
        error = np.where(np.isfinite(relative), relative * inflation * np.abs(value), full_error)
        kept_middle = KEPT_MIDDLE
    for array in (value, replicates, error, relative, sums):
        array.setflags(write=False)
    return ThreePersonMoments(
        value=value,
        replicates=replicates,
        standard_error=error,
        relative_standard_error=relative,
        partition_sums=sums,
        partitions=labels,
        probes=probes,
        kept_middle=kept_middle,
    )
