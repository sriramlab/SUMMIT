"""Person-level covariance of variance-component moments (the N×E standard errors).

The moments of a G×E fit are quadratic forms ``b_k = y' M_k y`` of the phenotype normalized to ``y'y = r``. Split
each into its diagonal (same person) and off-diagonal parts,

    b_k = sum_i m_k(i) y_i^2 + sum_{i != j} M_k(i, j) y_i y_j.

The residual (N×E) moments ``y' D_h y`` are all diagonal, and the diagonal part of a genetic moment is nearly the same
in every SNP block, so the SNP-block jackknife holds them fixed and misses two person-level parts of the variance:
the same-person part ``Var(sum_i m(i) y_i^2)`` and its covariance with the off-diagonal parts (the cross term). For
the exposure-by-exposure N×E coefficients the same-person part is more than half of the variance, so the jackknife SE
alone is about 0.6 of the true SD; the cross term is large and negative for the intercept-by-exposure terms, the
residual variance and h2.

The person-level covariance of the moment vector is the sandwich

    S = sum_i psi_d(i) psi_d(i)' + psi_d(i) psi_o(i)' + psi_o(i) psi_d(i)',
    psi_d,k(i) = m_k(i) eps_i,        eps = y^2 minus its least-squares fit on the diagonal functions,
    psi_o,c(i) = 2 y_i ((A_c y)_i - m_c(i) y_i)   (genetic components c only),

with ``A_c y`` the kernel-smoothed phenotype of component c. The genetic diagonals are taken as their projection on
the residual span in the trace inner product of the normal matrix, ``m_c = D gamma_c`` with
``gamma = A_hh^-1 A_hc``; what lies outside that span is person-level noise of a few per cent and does not bias the
term. The moment vector carries the genetic moments, the residual moments and ``y'y`` (the normalization, function
1), so every diagonal function is one of ``f = (d_1, ..., d_H, 1)`` and the term needs three aggregates per trait:

    s_ff = sum_i f(i) f(i)' eps_i^2                (F x F, F = H + 1)
    y_fc = sum_i f(i) eps_i y_i (A_c y)_i          (F x C)
    w_fh = sum_i f(i) eps_i d_h(i) y_i^2           (F x H)

The fit forms ``X = 2 y_fc - 2 w_fh gamma`` and the covariance ``J S J'`` with the delta map of the normalized
coefficients ``J = [A^-1, -theta / r]``. It is added to the jackknife covariance (and to the between-block term),
like a covariance with infinitely many degrees of freedom.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

METHOD = "person_level_same_person_and_cross_v1"
CHOICES = ("auto", "on", "off")
DEFAULT = "auto"
NOTE = ("the person-level term of the N×E (residual) moments, which the SNP-block jackknife holds fixed, is left "
        "out, so N×E standard errors are not given")


class PersonLevelUnavailableWarning(UserWarning):
    """The person-level term could not be formed; N×E standard errors are left blank."""


def resolve(value: object) -> str:
    """Validate a ``person_level`` choice (None selects the default, "auto")."""
    if value is None:
        return DEFAULT
    if isinstance(value, bool):
        return "on" if value else "off"
    if not isinstance(value, str) or value not in CHOICES:
        raise ValueError(f"person_level must be one of {CHOICES}")
    return value


def _finite(name: str, value: object, ndim: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != ndim or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite {ndim}-dimensional array")
    return array


@dataclass(frozen=True)
class PersonLevelMoments:
    """Person-level aggregates of every trait of a summary, in normalized-phenotype moment units.

    ``s_ff`` (T, F, F), ``y_fc`` (T, F, C) and ``w_fh`` (T, F, H) as in the module docstring; F = H + 1 diagonal
    functions (the residual basis, then the constant) and C genetic components in the fit's component order.
    """

    s_ff: np.ndarray
    y_fc: np.ndarray
    w_fh: np.ndarray
    method: str = METHOD

    def __post_init__(self) -> None:
        s = _finite("s_ff", self.s_ff, 3)
        y = _finite("y_fc", self.y_fc, 3)
        w = _finite("w_fh", self.w_fh, 3)
        t, f, _ = s.shape
        if s.shape != (t, f, f) or f < 2 or y.shape[:2] != (t, f) or w.shape != (t, f, f - 1) or y.shape[2] < 1:
            raise ValueError("person-level moments have inconsistent shapes")
        if np.max(np.abs(s - np.swapaxes(s, 1, 2)), initial=0.0) > 1e-10 * max(1.0, float(np.max(np.abs(s)))):
            raise ValueError("s_ff must be symmetric")
        if self.method != METHOD:
            raise ValueError(f"unsupported person-level method {self.method!r}")
        for name, value in (("s_ff", s), ("y_fc", y), ("w_fh", w)):
            value = np.array(value, dtype=np.float64, copy=True)
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    @property
    def n_traits(self) -> int:
        return self.s_ff.shape[0]

    @property
    def n_functions(self) -> int:
        return self.s_ff.shape[1]

    @property
    def n_components(self) -> int:
        return self.y_fc.shape[2]

    def trait(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.s_ff[index], self.y_fc[index], self.w_fh[index]

    def select(self, indices) -> "PersonLevelMoments":
        ix = np.asarray(indices, dtype=np.int64)
        return PersonLevelMoments(self.s_ff[ix], self.y_fc[ix], self.w_fh[ix])


def diagonal_functions(residual_basis: object) -> np.ndarray:
    """``f = (d_1, ..., d_H, 1)``: the residual basis and the constant of the normalization (n x (H + 1))."""
    d = _finite("residual_basis", residual_basis, 2)
    return np.column_stack([d, np.ones(d.shape[0])])


def centered_squares(phenotypes: object, functions: np.ndarray) -> np.ndarray:
    """``eps = y^2`` minus its least-squares fit on the diagonal functions (n x T)."""
    y = _finite("phenotypes", phenotypes, 2)
    left, singular, _ = np.linalg.svd(functions, full_matrices=False)
    keep = singular > singular[0] * max(functions.shape) * np.finfo(np.float64).eps
    basis = left[:, keep]
    squares = y * y
    return squares - basis @ (basis.T @ squares)


def diagonal_aggregates(phenotypes: object, residual_basis: object) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                                                                np.ndarray]:
    """``(f, eps, s_ff, w_fh)`` of every trait; the person-level parts that need no genotype data."""
    y = _finite("phenotypes", phenotypes, 2)
    d = _finite("residual_basis", residual_basis, 2)
    if d.shape[0] != y.shape[0]:
        raise ValueError("phenotypes and residual basis have different sample axes")
    f = diagonal_functions(d)
    eps = centered_squares(y, f)
    s_ff = np.einsum("ia,ib,it->tab", f, f, eps * eps, optimize=True)
    s_ff = 0.5 * (s_ff + np.swapaxes(s_ff, 1, 2))
    w_fh = np.einsum("ia,ih,it->tah", f, d, eps * y * y, optimize=True)
    return f, eps, s_ff, w_fh


def weighted_phenotypes(phenotypes: object, functions: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """``v_h = f_h eps y`` for every function and trait (n x F x T): scored like the phenotype, they give ``y_fc``
    as ``sum_j a_c(j) (f_j' v_h)(f_j' y) / mass_c`` without a pass over people per SNP."""
    y = _finite("phenotypes", phenotypes, 2)
    return functions[:, :, None] * (eps * y)[:, None, :]


def backprojected_products(phenotypes: object, eps: np.ndarray, functions: np.ndarray, basis: object,
                           backprojected: object, masses: object, component_index: Any) -> np.ndarray:
    """``y_fc`` (T, F, C) from back-projected scores ``w[i, k, q, t] = sum_j G_ij a_k(j) z_q,t(j)``.

    With ``A_c y = (kappa / 2) (phi_q w_k,r + phi_r w_k,q) / mass_k`` for component c = (annotation k, pair q r,
    kernel factor kappa), ``y_fc[h, c] = (kappa / 2) (U[h, q, k, r] + U[h, r, k, q]) / mass_k`` where
    ``U[h, q, k, r] = sum_i f_h eps y phi_q w_k,r``: one product per trait.
    """
    y = _finite("phenotypes", phenotypes, 2)
    phi = _finite("basis", basis, 2)
    w = _finite("backprojected", backprojected, 4)
    mass = _finite("masses", masses, 1)
    n, t_count = y.shape
    q_count = phi.shape[1]
    k_count = mass.size
    if w.shape != (n, k_count, q_count, t_count) or phi.shape[0] != n or eps.shape != (n, t_count):
        raise ValueError("back-projected scores do not match the phenotypes, basis and annotations")
    f_count = functions.shape[1]
    out = np.empty((t_count, f_count, len(component_index)), dtype=np.float64)
    for t in range(t_count):
        g = functions * (eps[:, t] * y[:, t])[:, None]                       # n x F
        left = (g[:, :, None] * phi[:, None, :]).reshape(n, f_count * q_count)
        u = (left.T @ w[:, :, :, t].reshape(n, k_count * q_count)).reshape(f_count, q_count, k_count, q_count)
        for entry in component_index.entries:
            k, q, r = entry.annotation_index, entry.q, entry.r
            out[t, :, entry.index] = (0.5 * float(entry.kernel_factor)
                                      * (u[:, q, k, r] + u[:, r, k, q]) / mass[k])
    return out


def constant_residual_columns(residual_traces: object, residual_gram: object, residual_rank: int) -> np.ndarray:
    """Residual columns that are a constant (the residual variance rather than N×E): ``tr(PDP)^2 = r tr(PDP PDP)``
    holds exactly for a constant column and fails for any other (Cauchy-Schwarz)."""
    traces = _finite("residual_traces", residual_traces, 1)
    gram = _finite("residual_gram", residual_gram, 2)
    r = float(residual_rank)
    diagonal = np.diag(gram)
    return np.abs(traces * traces - r * diagonal) <= 1e-9 * np.maximum(r * np.abs(diagonal), 1e-300)


def covariance(matrix: object, coefficients: object, residual_rank: int, genetic_count: int, s_ff: object,
               y_fc: object, w_fh: object, *, symmetric: bool = True) -> tuple[np.ndarray, dict[str, Any]]:
    """Person-level covariance of the normalized coefficients of one trait, ``J S J'`` (see the module docstring).

    ``matrix`` is the full normal matrix the fit solved (genetic block first, residual block last) and
    ``coefficients`` its solution; ``genetic_count`` = C. ``symmetric=False`` for a system whose rows and columns
    differ (a fit on some target SNPs). Returns the (C + H) square covariance and diagnostics.
    """
    a = _finite("matrix", matrix, 2)
    theta = _finite("coefficients", coefficients, 1)
    c = int(genetic_count)
    p = a.shape[0]
    h = p - c
    s = _finite("s_ff", s_ff, 2)
    y = _finite("y_fc", y_fc, 2)
    w = _finite("w_fh", w_fh, 2)
    f = h + 1
    if a.shape != (p, p) or theta.shape != (p,) or c < 1 or h < 1:
        raise ValueError("normal matrix and coefficients do not match")
    if s.shape != (f, f) or y.shape != (f, c) or w.shape != (f, h):
        raise ValueError("person-level aggregates do not match the normal matrix")
    r = float(residual_rank)
    if not np.isfinite(r) or r <= 0:
        raise ValueError("residual_rank must be positive")
    if symmetric:
        a = 0.5 * (a + a.T)
    gamma = np.linalg.solve(a[c:, c:], a[c:, :c])                     # H x C
    cross = 2.0 * y - 2.0 * w @ gamma                                 # F x C
    lift = np.zeros((p + 1, f))
    lift[:c, :h] = gamma.T
    lift[c:p, :h] = np.eye(h)
    lift[p, h] = 1.0
    embed = np.zeros((p + 1, c))
    embed[:c, :c] = np.eye(c)
    mixed = lift @ cross @ embed.T
    meat = lift @ s @ lift.T + mixed + mixed.T
    jacobian = np.column_stack([np.linalg.solve(a, np.eye(p)), -theta / r])
    out = jacobian @ meat @ jacobian.T
    out = 0.5 * (out + out.T)
    same = jacobian @ (lift @ s @ lift.T) @ jacobian.T
    diagnostics = {
        "diagonal_functions": f,
        "same_person_variance_trace": float(np.trace(same)),
        # Per coefficient, for the floor of the reported variances (summit.context.normalization_term.floor);
        # the fit removes it before recording the diagnostics.
        "same_person_variances": [float(value) for value in np.diag(same)],
        "cross_term_variance_trace": float(np.trace(out - same)),
        "minimum_eigenvalue": float(np.linalg.eigvalsh(out)[0]),
    }
    return out, diagnostics


def record(requested: str, status: str, diagnostics: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Manifest entry of the person-level term."""
    entry = {"requested": requested, "status": status,
             "method": METHOD if status == "applied" else None}
    if diagnostics:
        # The per-coefficient same-person variances feed the normalization term's floor, not the manifest.
        entry["diagnostics"] = {key: value for key, value in diagnostics.items() if key != "same_person_variances"}
    return entry
