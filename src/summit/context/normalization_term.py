"""Normalization term of the G×E standard errors: the LD part of the same-person statistics (N).

An optional refinement, off by default: it needs a reference built with third moments, and without it the standard
errors of the additive and residual variances are somewhat conservative.

The coefficients of a fit are, to first order, quadratic forms ``y' C_j y`` of the phenotype normalized to
``y'y = r``, with ``C_j = sum_m J_jm K_m - (theta_j / r) P``. Each splits into a weighted sum of squared phenotypes
``sum_i c_j(i) y_i^2`` (from the normalization, the N×E moments and the kernel diagonals) and a sum over pairs of
people, which is a sum over SNP blocks. The SNP-block jackknife and the between-block term see the variance of the
second, the person-level term the parts in which one person appears twice. What no other term sees is the
different-person part of the variance of the first and of its covariance with the second: squared phenotypes of
different people are correlated through their genetic similarity, D2 for pairs and T for triples of people. For a
genetic coefficient the weights average to ``-theta_j / r``, so this is the variance from normalizing by the
realized ``y'y``; it is negative. For Gaussian SNP effects at biobank sample sizes (n several times the number of
effective SNPs) it is about a sixth of the variance of the additive variance and of the residual variance in
simulations. The term is derived for Gaussian effects. With sparse or heavy-tailed effects the normalization
removes a further part of the jackknife variance that the plug-in does not contain, so those standard errors stay
somewhat too large (by 10 to 90 per cent in variance for excess kurtosis 12 to 57 in simulations).

Under the model the term is a plug-in in moment space (math review, section 4.3): for moments m, m' (genetic,
residual, then ``y'y``) with ``B_m[q, r] = sum_i K_m(i, i) phi_q(i) phi_r(i)`` (Q x Q),

    N_mom[m, m'] = 2 sum_ab ell_ab tr(Omega_a B_m Omega_b B_m')
                   + T[m, m'] + T[m', m],
    T[m, m']     = 2 sum_ac lam3[a, k(m'), c] <E_t(m'), Phi2P Omega_c B_m Omega_a Phi2P>   (m' genetic, else 0),

and the covariance of the coefficients is ``J_ext N_mom J_ext'`` with the delta map ``J_ext = [A^-1, -theta / r]``.
``Omega_a`` holds annotation a's genetic coefficients as a symmetric Q x Q matrix, ``ell`` and ``lam3`` are the
distinct-pair and distinct-triple moments of the kernels (Gram units; population constants of the LD), ``E_t`` the
unit pair matrix of pair t, and ``Phi2P = sum_i P_ii phi_i phi_i'`` the context second moments weighted by the
leverage complement of the covariate projection P (it is ``B`` of ``y'y``): the genetic covariance of two people
reaches the third through the projection on both sides. Every residual column of the fit is a product of
two context columns (or a linear combination of such products), and every moment kernel carries the projection on
both sides, so ``B_m`` comes exactly from the normal matrix: ``B_m[q, r] = A[m, h(q, r)] / kappa_qr`` for the
residual column h(q, r) = kappa_qr phi_q phi_r, and the residual traces for ``y'y``.

Checks that go with the term. ``lam3`` carries the probe noise of the reference sketches; N is linear in it, so
the reference's delete-one-probe replicates of ``lam3`` pushed through the fit give the noise of each coefficient's
variance, and a warning when it moves a standard error by more than one per cent. A fit on some of the target SNPs
puts the kept-SNP kernel in the middle of ``lam3``, which the reference has only per partition; when the kept SNPs
differ in LD from all SNPs (their LD per unit weight off by more than 5 per cent) that ``lam3`` can be off by about
three times as much, and the fit warns. Finally, the covariate projection makes squared phenotypes of different
people correlated by itself, which falls on the N×E coefficients and is not estimated. Its share of an N×E
moment's variance is about rho_h = 1 - sum_i d_h(i)^2 (1 - H_i)^2 / tr(P D_h P D_h), the d_h^2-weighted mean
leverage (about R / n, negligible in biobanks); above 0.01 the fit warns that the N×E standard errors are too
small (relative variance error up to 2 rho_h), and above 0.05 it marks them unreliable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from summit.context.oracle import coefficients_to_omegas
from summit.context.spec import ContextComponentIndex

METHOD = "plug_in_ld_moments_of_the_diagonal_statistics_v1"
CHOICES = ("auto", "on", "off")
# Optional: the term needs the reference's third moments, which references form only on request.
DEFAULT = "off"
NOTE = ("the standard errors leave out the LD part of the variance of the normalization and N×E moments, which "
        "makes those of the additive and residual variances too large when the sample is large against the number "
        "of effective SNPs")


# Warn when the probe noise of lam3 moves a standard error by more than this fraction.
THIRD_MOMENT_EFFECT_LIMIT = 0.01
# Warn when the kept SNPs' LD per unit weight differs from all SNPs' by more than this fraction.
KEPT_LD_LIMIT = 0.05
# Projection share rho_h: warn above the first, mark the N×E standard errors unreliable above the second.
PROJECTION_WARN = 0.01
PROJECTION_UNRELIABLE = 0.05
PROJECTION_METHOD = "different_person_share_of_projected_residual_gram_v1"


class NormalizationTermUnavailableWarning(UserWarning):
    """The normalization term could not be formed; the standard errors leave it out."""


class NormalizationTermAccuracyWarning(UserWarning):
    """The normalization term was applied, but one of its reference constants is less accurate than usual."""


class ProjectionLeverageWarning(UserWarning):
    """The covariate projection carries enough leverage that the N×E standard errors are too small."""


def resolve(value: object) -> str:
    """Validate a ``normalization_term`` choice (None selects the default, "off")."""
    if value is None:
        return DEFAULT
    if isinstance(value, bool):
        return "on" if value else "off"
    if not isinstance(value, str) or value not in CHOICES:
        raise ValueError(f"normalization_term must be one of {CHOICES}")
    return value


def residual_pairs(residual_names: Sequence[str], basis_names: Sequence[str]) -> tuple[tuple[int, int] | None, ...]:
    """The context pair (q, r), q <= r, of each residual column, from the names the workflow gives them
    (``residual_q_r`` or ``residual_<name q>_x_<name r>``); None for a column that is not such a product."""
    index = {str(name): position for position, name in enumerate(basis_names)}
    out: list[tuple[int, int] | None] = []
    for name in residual_names:
        pair = None
        numbered = re.fullmatch(r"residual_(\d+)_(\d+)", str(name))
        if numbered is not None:
            q, r = int(numbered.group(1)), int(numbered.group(2))
            if q < len(index) and r < len(index):
                pair = (min(q, r), max(q, r))
        elif str(name).startswith("residual_") and "_x_" in str(name):
            left, _, right = str(name)[len("residual_"):].partition("_x_")
            if left in index and right in index:
                pair = (min(index[left], index[right]), max(index[left], index[right]))
        out.append(pair)
    return tuple(out)


def kernel_diagonal_matrices(
    matrix: np.ndarray,
    genetic_count: int,
    component_index: ContextComponentIndex,
    pairs: Sequence[tuple[int, int] | None],
    residual_traces: np.ndarray,
    fourth_moments: np.ndarray | None,
) -> np.ndarray:
    """``B_m`` for every moment (genetic, residual, ``y'y``): (C + H + 1) x Q x Q.

    A pair product that is not itself a residual column must be a linear combination of them (the rank-reduced
    residual basis drops such products); its coefficients come from the context fourth moments. Raises ValueError
    when a residual column is not a pair product or a product lies outside their span.
    """
    a = np.asarray(matrix, dtype=np.float64)
    c = int(genetic_count)
    h = a.shape[1] - c
    pair_index = component_index.pair_index
    q_count = pair_index.num_basis
    if len(pairs) != h or np.shape(residual_traces) != (h,):
        raise ValueError("residual pairs and traces must give one entry per residual column")
    if any(pair is None for pair in pairs):
        raise ValueError("a residual column is not a product of two context columns")
    columns = [pair_index.index(q, r) for q, r in pairs]
    if len(set(columns)) != len(columns):
        raise ValueError("two residual columns are the same context product")
    # Rows: the moments' traces against every residual column, then y'y (its kernel P against D_h).
    against = np.vstack([a[:, c:], np.asarray(residual_traces, dtype=np.float64)[None, :]])   # (C+H+1) x H
    # u_t = kappa_t phi_q phi_r for every pair t as a combination of the residual columns u_h.
    combination = np.zeros((len(pair_index), h))
    combination[columns, np.arange(h)] = 1.0
    missing = [entry.index for entry in pair_index.entries if entry.index not in columns]
    if missing:
        if fourth_moments is None:
            raise ValueError("the context fourth moments are needed for products outside the residual columns")
        f = np.asarray(fourth_moments, dtype=np.float64)
        kept = f[np.ix_(columns, columns)]
        solved = np.linalg.lstsq(kept, f[np.ix_(columns, missing)], rcond=None)[0]             # H x missing
        residual = f[np.ix_(missing, missing)] - f[np.ix_(missing, columns)] @ solved
        scale = max(float(np.max(np.abs(np.diag(f)))), 1e-300)
        if np.max(np.abs(np.diag(residual)), initial=0.0) > 1e-8 * scale:
            raise ValueError("a context product lies outside the span of the residual columns")
        combination[missing] = solved.T
    traces = against @ combination.T                                                            # moments x pairs
    out = np.zeros((against.shape[0], q_count, q_count))
    for entry in pair_index.entries:
        value = traces[:, entry.index] / float(entry.kernel_factor)
        out[:, entry.q, entry.r] = value
        out[:, entry.r, entry.q] = value
    return out


def _three_person_part(kernel_diagonals: np.ndarray, omega: np.ndarray, lam3: np.ndarray,
                       component_index: ContextComponentIndex) -> np.ndarray:
    """``T + T'`` over the moments, linear in ``lam3``."""
    b = kernel_diagonals
    middle = b[-1]
    z = np.einsum("akc,pq,cqs,mst,atu,uv->mkpv", lam3, middle, omega, b, omega, middle, optimize=True)
    triples = np.zeros((b.shape[0], b.shape[0]))
    for entry in component_index.entries:
        value = z[:, entry.annotation_index, entry.q, entry.r]
        if entry.q != entry.r:
            value = value + z[:, entry.annotation_index, entry.r, entry.q]
        triples[:, entry.index] = 2.0 * value
    return triples + triples.T


def moment_covariance(
    kernel_diagonals: np.ndarray,
    omega: np.ndarray,
    ell: np.ndarray,
    lam3: np.ndarray,
    component_index: ContextComponentIndex,
) -> tuple[np.ndarray, np.ndarray]:
    """``N_mom`` over the moments and its two-person part D2 (both (C + H + 1) square). The last kernel diagonal
    matrix is that of ``y'y``, ``Phi2P``, which also sits between the three people of T."""
    b = kernel_diagonals
    y = np.einsum("ab,aqs,mst,btr->mqr", ell, omega, b, omega, optimize=True)
    pairs = 2.0 * np.einsum("mqr,nrq->mn", y, b, optimize=True)
    total = pairs + _three_person_part(b, omega, lam3, component_index)
    return 0.5 * (total + total.T), 0.5 * (pairs + pairs.T)


@dataclass(frozen=True)
class NormalizationInputs:
    """What the term needs besides the fit: ``ell`` (K x K) and ``lam3`` (K x K x K) of the reference (Gram
    units), and the study's residual traces (H), residual pairs and context fourth moments (P x P, or None; needed
    only when some context product is not itself a residual column). ``lam3_replicates`` (B x K x K x K, or None)
    are the reference's delete-one-probe values of ``lam3``, for the probe noise of the term."""

    ell: np.ndarray
    lam3: np.ndarray
    residual_traces: np.ndarray
    pairs: tuple[tuple[int, int] | None, ...]
    fourth_moments: np.ndarray | None = None
    lam3_replicates: np.ndarray | None = None


def covariance(
    matrix: object,
    coefficients: object,
    residual_rank: int,
    component_index: ContextComponentIndex,
    inputs: NormalizationInputs,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Covariance of the normalized coefficients of one trait, ``J_ext N_mom J_ext'``, and diagnostics.

    With ``inputs.lam3_replicates`` the diagnostics also hold ``variance_probe_standard_errors``, the
    delete-one-probe jackknife standard error of each coefficient's variance from the probe noise of ``lam3``
    (conservative, like the jackknife of lam3 itself)."""
    a = np.asarray(matrix, dtype=np.float64)
    theta = np.asarray(coefficients, dtype=np.float64)
    c = len(component_index)
    p = a.shape[0]
    if a.shape != (p, p) or theta.shape != (p,) or p <= c:
        raise ValueError("normal matrix and coefficients do not match")
    r = float(residual_rank)
    b = kernel_diagonal_matrices(a, c, component_index, inputs.pairs, inputs.residual_traces, inputs.fourth_moments)
    omega = coefficients_to_omegas(theta[:c], component_index)
    n_mom, pairs = moment_covariance(b, omega, np.asarray(inputs.ell, dtype=np.float64),
                                     np.asarray(inputs.lam3, dtype=np.float64), component_index)
    jacobian = np.column_stack([np.linalg.solve(a, np.eye(p)), -theta / r])
    out = jacobian @ n_mom @ jacobian.T
    out = 0.5 * (out + out.T)
    two_person = jacobian @ pairs @ jacobian.T
    diagonal = np.diag(out)
    diagnostics: dict[str, Any] = {
        "two_person_variance_trace": float(np.trace(two_person)),
        "three_person_variance_trace": float(np.trace(out - two_person)),
        "minimum_eigenvalue": float(np.linalg.eigvalsh(out)[0]),
        "two_person_diagonal": np.diag(two_person),
        "diagonal": diagonal,
    }
    if inputs.lam3_replicates is not None:
        replicates = np.asarray(inputs.lam3_replicates, dtype=np.float64)
        count = replicates.shape[0]
        variances = np.array([
            np.einsum("ij,jk,ik->i", jacobian, _three_person_part(b, omega, value, component_index), jacobian)
            for value in replicates])
        spread = variances - variances.mean(axis=0)
        diagnostics["variance_probe_standard_errors"] = np.sqrt(
            (count - 1.0) / count * np.einsum("si,si->i", spread, spread))
    return out, diagnostics


def projection_shares(residual_gram: object, same_person_gram: object) -> np.ndarray:
    """rho_h = 1 - sum_i d_h(i)^2 (1 - H_i)^2 / tr(P D_h P D_h) for each residual column: the share of an N×E
    moment's variance (under constant per-person variance) from the correlation that the covariate projection makes
    between different people, about the d_h^2-weighted mean leverage."""
    gram = np.diag(np.asarray(residual_gram, dtype=np.float64))
    same = np.diag(np.asarray(same_person_gram, dtype=np.float64))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(gram > 0.0, 1.0 - same / gram, 0.0)


def projection_guard(shares: np.ndarray, residual_names: Sequence[str]) -> tuple[dict[str, Any], str | None]:
    """The manifest entry of the projection check and the warning to give (None when the shares are small)."""
    shares = np.asarray(shares, dtype=np.float64)
    largest = float(np.max(shares, initial=0.0))
    status = ("unreliable" if largest > PROJECTION_UNRELIABLE
              else "too_small" if largest > PROJECTION_WARN else "ok")
    entry = {
        "method": PROJECTION_METHOD,
        "shares": {str(name): float(value) for name, value in zip(residual_names, shares)},
        "largest": largest,
        "status": status,
    }
    message = None
    if status != "ok":
        name = str(residual_names[int(np.argmax(shares))])
        message = (
            f"The covariate projection makes squared phenotypes of different people correlated (largest share "
            f"{largest:.3f}, column {name}), which the standard errors leave out: the N×E standard errors are too "
            f"small, their variances by up to {2.0 * largest:.0%}"
            + ("; treat them as unreliable (the person-level term is also biased low here)"
               if status == "unreliable" else "")
            + ". High-leverage covariates (for example context products among the covariates of a small sample) "
              "cause this.")
    return entry, message


DEGREES_OF_FREEDOM_METHOD = "effective_jackknife_blocks_minus_one_times_min_one_total_over_jackknife_squared_v1"


def degrees_of_freedom(jackknife_variance: np.ndarray, total_variance: np.ndarray, effective_blocks: float
                       ) -> np.ndarray:
    """Effective degrees of freedom of each SE, ``(B_eff - 1) min(1, v_total / v_jackknife)^2``.

    ``B_eff = 1 / sum_b w_b^2`` is the effective number of jackknife blocks with weights w_b (B for equal blocks):
    the size-weighted jackknife variance is a sum of terms of expectation w_b v, so its variance is about
    ``2 v^2 sum_b w_b^2``. A nearly fixed negative term (the normalization term) leaves the jackknife's noise on a
    smaller total, which lowers the degrees of freedom by the squared ratio. Positive added terms (the person-level
    term) have noise of their own that is not estimated, so they do not raise them above the jackknife's. Blocks
    with few independent SNPs give fewer degrees of freedom than this. At least 1 (as in
    :func:`summit.core.functions.evaluate`); NaN where the SE is blank or the jackknife variance is zero."""
    jack = np.asarray(jackknife_variance, dtype=np.float64)
    total = np.asarray(total_variance, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(jack > 0.0, np.minimum(total / jack, 1.0), np.nan)
    return np.maximum((float(effective_blocks) - 1.0) * ratio * ratio, 1.0)


def floor(total_variance: np.ndarray, off_diagonal_variance: np.ndarray, diagonal_variance: np.ndarray
          ) -> tuple[np.ndarray, np.ndarray]:
    """``v_total >= (sqrt(v_off) - sqrt(v_diag))^2``: each estimate is the sum of the weighted squared phenotypes
    (variance v_diag) and the pairs-of-people statistic (v_off), so its variance cannot be smaller. Returns the
    floored variances and where the floor bound; a zero bound (v_off = v_diag) leaves a negative variance negative,
    since it says nothing about its size."""
    off = np.sqrt(np.maximum(np.asarray(off_diagonal_variance, dtype=np.float64), 0.0))
    diag = np.sqrt(np.maximum(np.asarray(diagonal_variance, dtype=np.float64), 0.0))
    bound = (off - diag) ** 2
    total = np.asarray(total_variance, dtype=np.float64)
    below = (total < bound) & (bound > 0.0)
    return np.where(below, bound, total), below


def record(requested: str, status: str, diagnostics: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Manifest entry of the normalization term."""
    entry = {"requested": requested, "status": status, "method": METHOD if status == "applied" else None}
    if diagnostics:
        entry["diagnostics"] = {key: value for key, value in diagnostics.items()
                                if not isinstance(value, np.ndarray)}
    return entry
