"""The normalization term of the SUMMIT-GxE standard errors (summit.context.normalization_term).

A coefficient is, to first order, a quadratic form of the projected phenotype normalized to ``y'y = r``. The part of
its variance that no SNP-block jackknife or person-level term sees is that of its weighted squared phenotypes across
different people, D2 for pairs and T for triples. The tests build dense kernels from synthetic genotypes with LD and
check that the kernel diagonal matrices come exactly from the normal matrix (also for a rank-reduced residual basis),
that the plug-in agrees with the exact LD-driven part of the variance, that the probe noise of lam3 propagates through
it exactly, the helpers (names, floor, degrees of freedom, the projection share and its guard), and that a fit applies
the term and records it with its checks. Synthetic data only.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from summit.context import normalization_term as nt
from summit.context.spec import ContextComponentIndex, ContextPairIndex


# ------------------------------------------------------------------ a dense synthetic case


def _case(seed: int = 3, n: int = 500, m: int = 360, q: int = 2, binary: bool = False, extra: int = 2):
    rng = np.random.default_rng(seed)
    # Runs of SNPs share a latent factor, so LD varies along the genome.
    sizes = []
    while sum(sizes) < m:
        sizes.append(int(rng.choice([1, 3, 6, 12])))
    run = np.repeat(np.arange(len(sizes)), sizes)[:m]
    shared = rng.normal(size=(n, len(sizes)))[:, run]
    raw = (np.sqrt(0.85) * shared + np.sqrt(0.15) * rng.normal(size=(n, m)) > rng.normal(size=m)).astype(float)
    raw += (np.sqrt(0.85) * shared + np.sqrt(0.15) * rng.normal(size=(n, m)) > rng.normal(size=m))
    x = raw - raw.mean(axis=0)
    x /= np.sqrt(np.mean(x * x, axis=0))
    annotations = np.zeros((m, 2))
    annotations[np.arange(m), (rng.uniform(size=m) < 0.5).astype(int)] = 1.0
    masses = annotations.sum(axis=0)
    u = [x @ (annotations[:, [a]] * x.T) / masses[a] for a in range(2)]
    if binary:
        exposure = (rng.uniform(size=(n, q - 1)) < 0.4).astype(float)
    else:
        exposure = rng.gamma(2.0, size=(n, q - 1))
        exposure = (exposure - exposure.mean(axis=0)) / exposure.std(axis=0)
    phi = np.column_stack([np.ones(n), exposure])
    covariates = np.column_stack([phi, exposure ** 2, rng.normal(size=(n, extra))])
    basis, _ = np.linalg.qr(covariates)
    projection = np.eye(n) - basis @ basis.T
    index = ContextComponentIndex(annotation_names=("a0", "a1"), pair_index=ContextPairIndex(q))
    return dict(x=x, u=u, phi=phi, projection=projection, index=index, n=n)


def _genetic_kernel(u, phi, entry):
    core = phi[:, [entry.q]] * u[entry.annotation_index] * phi[None, :, entry.r]
    return core + core.T if entry.q != entry.r else core


def _offdiag(matrix):
    out = matrix.copy()
    np.fill_diagonal(out, 0.0)
    return out


def _system(case, residual_pairs):
    """Projected moment kernels, the normal matrix over genetic and residual columns, and the residual traces."""
    phi, p, index = case["phi"], case["projection"], case["index"]
    genetic = [_genetic_kernel(case["u"], phi, entry) for entry in index.entries]
    pair_index = index.pair_index
    residual = [np.diag(float(pair_index.entries[pair_index.index(qq, rr)].kernel_factor) * phi[:, qq] * phi[:, rr])
                for qq, rr in residual_pairs]
    rows = [p @ k @ p for k in genetic + residual]
    matrix = np.array([[np.sum(a * b) for b in rows] for a in rows])
    traces = np.array([np.sum(np.diag(p) * np.diag(d)) for d in residual])
    return dict(genetic=genetic, residual=residual, rows=rows, matrix=matrix, traces=traces,
                rank=float(np.trace(p)))


def _ld_constants(u, n):
    off = [_offdiag(k) for k in u]
    ell = np.array([[np.sum(a * b) for b in off] for a in off]) / (n * (n - 1.0))
    lam3 = np.array([[[np.sum((a @ b) * c.T) for c in off] for b in off] for a in off]) / (n * (n - 1.0) * (n - 2.0))
    return ell, lam3


def _truth(index):
    omega = np.array([[[0.20, 0.03], [0.03, 0.05]], [[0.12, -0.02], [-0.02, 0.06]]])
    theta = np.array([omega[e.annotation_index, e.q, e.r] for e in index.entries])
    return omega, theta


# ------------------------------------------------------------------ kernel diagonals from the normal matrix


def test_residual_pairs_read_both_name_formats() -> None:
    basis = ("intercept", "age", "smoking")
    names = ("residual_0_0", "residual_2_1", "residual_age_x_smoking", "residual_intercept_x_intercept", "pc1",
             "residual_9_9")
    assert nt.residual_pairs(names, basis) == ((0, 0), (1, 2), (1, 2), (0, 0), None, None)


@pytest.mark.parametrize("binary", (False, True))
def test_kernel_diagonals_come_from_the_normal_matrix(binary: bool) -> None:
    case = _case(binary=binary, n=300, m=200)
    index, phi, p = case["index"], case["phi"], case["projection"]
    pairs = [(e.q, e.r) for e in index.pair_index.entries]
    if binary:
        # phi_1^2 = phi_1 for a binary exposure, so the rank-reduced residual basis drops the product (1, 1).
        pairs = [pair for pair in pairs if pair != (1, 1)]
    system = _system(case, pairs)
    c = len(index)
    u_all = np.column_stack([float(e.kernel_factor) * phi[:, e.q] * phi[:, e.r] for e in index.pair_index.entries])
    fourth = u_all.T @ u_all
    b = nt.kernel_diagonal_matrices(system["matrix"], c, index, pairs, system["traces"], fourth)
    direct = np.array([np.einsum("i,iq,ir->qr", np.diag(k), phi, phi) for k in system["rows"] + [p]])
    np.testing.assert_allclose(b, direct, rtol=1e-9, atol=1e-9 * np.max(np.abs(direct)))
    if binary:
        with pytest.raises(ValueError, match="fourth moments"):
            nt.kernel_diagonal_matrices(system["matrix"], c, index, pairs, system["traces"], None)
    with pytest.raises(ValueError, match="not a product"):
        nt.kernel_diagonal_matrices(system["matrix"], c, index, [None] + pairs[1:], system["traces"], fourth)


def test_a_product_outside_the_residual_columns_is_refused() -> None:
    case = _case(n=300, m=200)
    index, phi = case["index"], case["phi"]
    pairs = [(0, 0), (0, 1)]                      # (1, 1) is not a combination of these for a continuous exposure
    system = _system(case, pairs)
    u_all = np.column_stack([float(e.kernel_factor) * phi[:, e.q] * phi[:, e.r] for e in index.pair_index.entries])
    with pytest.raises(ValueError, match="span"):
        nt.kernel_diagonal_matrices(system["matrix"], len(index), index, pairs, system["traces"], u_all.T @ u_all)


# ------------------------------------------------------------------ the plug-in against the exact LD part


def _exact_ld_part(case, system, theta):
    """Exact different-person covariance of the moments (genetic, residual, y'y) from the LD of the kernels.

    The residual moments are sums of y_i^2 with weights d_h(i) and y'y has weight 1 (as in the person-level term);
    V_o is the different-person genetic covariance through the projection, P G_o P off its diagonal.
    """
    p = case["projection"]
    kernels = system["genetic"] + system["residual"] + [np.eye(case["n"])]
    g = _offdiag(sum(t * k for t, k in zip(theta, system["genetic"])))
    v = _offdiag(p @ g @ p)
    kd = np.array([np.diag(k) for k in kernels])
    d2 = 2.0 * kd @ (v * v) @ kd.T
    tri = np.array([np.einsum("il,li->i", v @ _offdiag(k), v) for k in kernels])
    half = 2.0 * kd @ tri.T
    return d2 + half + half.T


def _exact_total(case, system, theta, psi):
    """Var of the normalized coefficients, 2 tr(C_j V C_j' V), for a Gaussian phenotype with covariance V."""
    p = case["projection"]
    c = len(theta)
    v = sum(t * k for t, k in zip(theta, system["genetic"])) + sum(s * d for s, d in zip(psi, system["residual"]))
    coefficients = np.concatenate([theta, psi])
    jacobian = np.column_stack([np.linalg.inv(system["matrix"]), -coefficients / system["rank"]])
    rows = system["rows"] + [p]
    cv = [sum(jacobian[j, m] * rows[m] for m in range(len(rows))) @ v for j in range(jacobian.shape[0])]
    total = np.array([[2.0 * np.sum(a * b.T) for b in cv] for a in cv])
    assert c + len(psi) == total.shape[0]
    return total, jacobian


def test_plug_in_matches_the_exact_ld_part() -> None:
    case = _case(seed=5, n=600, m=420)
    index, phi = case["index"], case["phi"]
    pairs = [(e.q, e.r) for e in index.pair_index.entries]
    system = _system(case, pairs)
    _, theta = _truth(index)
    psi = np.array([0.45, 0.04, 0.03])
    ell, lam3 = _ld_constants(case["u"], case["n"])
    u_all = np.column_stack([float(e.kernel_factor) * phi[:, e.q] * phi[:, e.r] for e in index.pair_index.entries])
    inputs = nt.NormalizationInputs(ell=ell, lam3=lam3, residual_traces=system["traces"], pairs=tuple(pairs),
                                    fourth_moments=u_all.T @ u_all)
    coefficients = np.concatenate([theta, psi])
    formula, diagnostics = nt.covariance(system["matrix"], coefficients, system["rank"], index, inputs)
    total, jacobian = _exact_total(case, system, theta, psi)
    exact = jacobian @ _exact_ld_part(case, system, theta) @ jacobian.T
    scale = np.sqrt(np.outer(np.diag(total), np.diag(total)))
    error = (formula - exact) / scale
    # The term is a sizeable negative share of the variance of the intercept rows ...
    for row in (0, len(index) // 2, len(index)):
        assert exact[row, row] / total[row, row] < -0.03
    # ... and the plug-in recovers it, row by row and between rows (one genotype draw: errors of about 0.01 of the
    # variance are sampling noise of the LD constants against this draw's kernels).
    share, recovered = np.diag(exact) / np.diag(total), np.diag(formula) / np.diag(total)
    large = np.abs(share) > 0.05
    np.testing.assert_allclose(recovered[large], share[large], rtol=0.15)
    assert np.max(np.abs(error)) < 0.03
    assert np.linalg.norm(formula - exact) < 0.1 * np.linalg.norm(exact)
    np.testing.assert_allclose(diagnostics["diagonal"], np.diag(formula))
    assert diagnostics["two_person_variance_trace"] < 0.0 or diagnostics["three_person_variance_trace"] < 0.0


def test_probe_noise_of_lam3_propagates_through_the_term() -> None:
    """N is linear in lam3, so the jackknife spread of each coefficient's variance over the delete-one-probe
    replicates of lam3 equals that of the full term recomputed with each replicate."""
    case = _case(seed=6, n=240, m=160)
    index, phi = case["index"], case["phi"]
    pairs = [(e.q, e.r) for e in index.pair_index.entries]
    system = _system(case, pairs)
    _, theta = _truth(index)
    coefficients = np.concatenate([theta, [0.45, 0.04, 0.03]])
    ell, lam3 = _ld_constants(case["u"], case["n"])
    rng = np.random.default_rng(61)
    replicates = lam3[None] * (1.0 + 0.05 * rng.normal(size=(9,) + lam3.shape))
    replicates = 0.5 * (replicates + np.transpose(replicates, (0, 3, 2, 1)))
    u_all = np.column_stack([float(e.kernel_factor) * phi[:, e.q] * phi[:, e.r] for e in index.pair_index.entries])

    def inputs(value, extra=None):
        return nt.NormalizationInputs(ell=ell, lam3=value, residual_traces=system["traces"], pairs=tuple(pairs),
                                      fourth_moments=u_all.T @ u_all, lam3_replicates=extra)

    _, diagnostics = nt.covariance(system["matrix"], coefficients, system["rank"], index, inputs(lam3, replicates))
    each = np.array([np.diag(nt.covariance(system["matrix"], coefficients, system["rank"], index, inputs(r))[0])
                     for r in replicates])
    spread = each - each.mean(axis=0)
    expected = np.sqrt(8.0 / 9.0 * np.sum(spread * spread, axis=0))
    np.testing.assert_allclose(diagnostics["variance_probe_standard_errors"], expected, rtol=1e-9,
                               atol=1e-12 * np.max(expected))
    assert np.max(expected) > 0.0
    _, still = nt.covariance(system["matrix"], coefficients, system["rank"], index,
                             inputs(lam3, np.repeat(lam3[None], 4, axis=0)))
    np.testing.assert_allclose(still["variance_probe_standard_errors"], 0.0, atol=1e-12 * np.max(expected))


# ------------------------------------------------------------------ helpers


def test_resolve_and_record() -> None:
    # Optional: off unless asked for.
    assert nt.resolve(None) == "off" and nt.resolve(True) == "on" and nt.resolve(False) == "off"
    assert nt.resolve("auto") == "auto"
    with pytest.raises(ValueError):
        nt.resolve("sometimes")
    entry = nt.record("auto", "applied", {"floored_variances": 0, "diagonal": np.ones(3)})
    assert entry["method"] == nt.METHOD and entry["diagnostics"] == {"floored_variances": 0}
    assert nt.record("off", "not_requested")["method"] is None


def test_floor_and_degrees_of_freedom() -> None:
    floored, below = nt.floor(np.array([0.5, 0.2, -0.1, -0.1]), np.array([1.0, 1.0, 1.0, 1.0]),
                              np.array([0.09, 1.0, 0.0, 1.0]))
    np.testing.assert_allclose(floored, [0.5, 0.2, 1.0, -0.1])      # a zero bound leaves the variance negative
    np.testing.assert_array_equal(below, [False, False, True, False])
    dof = nt.degrees_of_freedom(np.array([1.0, 1.0, 0.0, 1.0, 1.0]), np.array([0.5, 3.0, 1.0, 0.01, np.nan]), 22.0)
    np.testing.assert_allclose(dof[:2], [21.0 * 0.25, 21.0])
    assert np.isnan(dof[2]) and dof[3] == 1.0 and np.isnan(dof[4])    # at least 1, blank with a blank SE


def test_projection_share_and_its_guard() -> None:
    """rho_h = sum_{i != l} d_h(i) d_h(l) P_il^2 / tr(P D_h P D_h) from the residual Gram and its same-person part,
    (R - sum_i H_i^2) / (n - R) for the constant column; the guard warns above 0.01 and marks above 0.05."""
    rng = np.random.default_rng(71)
    n = 120
    e = rng.standard_t(3, size=n)
    covariates = np.column_stack([np.ones(n), e, e * e, rng.normal(size=(n, 3))])
    basis, _ = np.linalg.qr(covariates)
    projection = np.eye(n) - basis @ basis.T
    d = np.column_stack([np.ones(n), e * e, 2.0 * e])
    gram = np.array([[np.trace(projection @ np.diag(a) @ projection @ np.diag(b)) for b in d.T] for a in d.T])
    same = d.T @ (d * np.diag(projection)[:, None] ** 2)
    shares = nt.projection_shares(gram, same)
    off = _offdiag(projection) ** 2
    exact = np.array([column @ off @ column / gram[h, h] for h, column in enumerate(d.T)])
    np.testing.assert_allclose(shares, exact, rtol=1e-10)
    leverage = np.sum(basis * basis, axis=1)
    rank = basis.shape[1]
    np.testing.assert_allclose(shares[0], (rank - np.sum(leverage ** 2)) / (n - rank), rtol=1e-10)
    names = ("residual_0_0", "residual_1_1", "residual_0_1")
    entry, message = nt.projection_guard(np.array([0.002, 0.004, 0.003]), names)
    assert entry["status"] == "ok" and message is None and entry["method"] == nt.PROJECTION_METHOD
    entry, message = nt.projection_guard(np.array([0.002, 0.03, 0.003]), names)
    assert entry["status"] == "too_small" and "residual_1_1" in message and "unreliable" not in message
    entry, message = nt.projection_guard(shares, names)
    assert entry["status"] == "unreliable" and "unreliable" in message
    assert entry["shares"] == {name: float(value) for name, value in zip(names, shares)}


# ------------------------------------------------------------------ in a fit


def _fit_case(tmp_path, **options):
    from test_generalized_gxe_aggregate_reference import _reference, _workflow
    from test_generalized_gxe_variant_layer import _ld_case

    wf = _workflow()
    prefix, genotype, basis, fixed, annotations, phenotypes, _ = _ld_case(tmp_path, 9102)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run, axes = _reference(wf, (prefix, genotype, basis, fixed, annotations, phenotypes), blocks=8, **options)
        block_ids, labels, residual, residual_names, names = axes
        summary, _, _ = wf.run_trait_batch(
            axes=wf.read_plink_axes(prefix), reference_run=run, basis=basis, fixed=fixed, annotations=annotations,
            annotation_names=names, inference_block_ids=block_ids, inference_block_labels=labels,
            phenotypes=phenotypes, trait_names=("trait",), residual_basis=residual, residual_names=residual_names,
            person_level=True)
    return run.artifact, summary


def _third_moments_available() -> bool:
    from test_generalized_gxe_third_moments import _third_moments_available as available

    return available()


@pytest.mark.skipif(not _third_moments_available(), reason="needs the native module with third moments")
def test_fit_applies_and_records_the_term(tmp_path) -> None:
    from summit.context.model import gxe_model
    from summit.ldscore.generalized_gxe_fit_v1 import fit_generalized_gxe_variant_model_v1

    reference, summary = _fit_case(tmp_path, variant_strata=4, third_moments=True)

    def fit(**options):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fit_generalized_gxe_variant_model_v1(reference, summary, probe_covariance="off", **options)

    with_term, without = fit(normalization_term="auto"), fit()
    record = with_term.manifest["uncertainty"]["normalization"]
    assert record["status"] == "applied" and record["method"] == nt.METHOD
    assert "normalization" in with_term.manifest["uncertainty"]["added_terms"]
    assert without.manifest["uncertainty"]["normalization"]["status"] == "not_requested"
    np.testing.assert_array_equal(without.raw_normalization_covariance, 0.0)
    np.testing.assert_allclose(with_term.raw_covariance - without.raw_covariance,
                               with_term.raw_normalization_covariance, atol=1e-15)
    np.testing.assert_allclose(with_term.raw_coefficients, without.raw_coefficients)
    term = with_term.raw_normalization_covariance
    assert np.allclose(term, term.T) and np.all(np.isfinite(term))
    assert term[0, 0] < 0.0                       # the intercept genetic row of the first annotation
    dof = np.asarray(with_term.raw_degrees_of_freedom)
    blocks = with_term.manifest["uncertainty"]["degrees_of_freedom"]["effective_blocks"]
    assert np.all(dof[np.isfinite(dof)] <= blocks - 1.0 + 1e-9) and np.all(dof[np.isfinite(dof)] >= 1.0)
    model = gxe_model(with_term)
    assert "normalization" in model.added
    # The floor's increments are part of the normalization term, so the covariance, and the model made from the
    # fit, give the fit's SEs.
    se = np.asarray(with_term.raw_standard_errors)
    np.testing.assert_allclose(np.sqrt(np.diag(with_term.raw_covariance)), se, rtol=1e-9)
    np.testing.assert_allclose(model.standard_errors(), se, rtol=1e-9)
    # The checks that go with the term.
    diagnostics = record["diagnostics"]
    names = tuple(reference.component_index.annotation_names)
    assert diagnostics["third_moment_probes"] == 16 and diagnostics["kept_middle"] is None
    assert set(diagnostics["third_moment_relative_standard_errors"]) == set(names)
    effect = diagnostics["third_moment_standard_error_effect"]
    assert np.isfinite(effect["largest"]) and effect["largest"] >= 0.0
    assert effect["coefficient"] in (*reference.component_index.names, *summary.residual_names)
    assert diagnostics["floored_variances"] == len(diagnostics["floored_coefficients"])
    assert diagnostics["negative_variances"] == 0 and diagnostics["negative_coefficients"] == []
    assert "kept_ld_ratio" not in diagnostics
    guard = with_term.manifest["uncertainty"]["projection_guard"]
    assert guard["status"] in ("ok", "too_small", "unreliable")
    assert set(guard["shares"]) == set(summary.residual_names)
    assert all(0.0 <= value < 0.5 for value in guard["shares"].values())
    # A fit on some target SNPs puts the kept SNPs in the middle of lam3 and compares their LD with all SNPs'.
    kept = fit(normalization_term="auto", exclude_snps=np.arange(reference.annotations.shape[0]) % 3 == 0)
    diagnostics = kept.manifest["uncertainty"]["normalization"]["diagnostics"]
    assert diagnostics["kept_middle"] is not None
    assert diagnostics["kept_ld_ratio"]["largest_deviation"] >= 0.0
    assert set(diagnostics["kept_ld_ratio"]["entry"]) <= set(names)


@pytest.mark.skipif(not _third_moments_available(), reason="needs the native module with third moments")
def test_negative_variances_are_blank_not_zero(tmp_path, monkeypatch) -> None:
    """Without the person-level term there is no floor: a variance the added terms make negative leaves a blank SE
    (and blank degrees of freedom), counted and warned about, never a zero SE."""
    from summit.ldscore.generalized_gxe_fit_v1 import fit_generalized_gxe_variant_model_v1

    reference, summary = _fit_case(tmp_path, variant_strata=4, third_moments=True)
    original = nt.covariance

    def inflated(*args, **kwargs):
        term, diagnostics = original(*args, **kwargs)
        return 1.0e3 * term, diagnostics

    monkeypatch.setattr(nt, "covariance", inflated)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = fit_generalized_gxe_variant_model_v1(reference, summary, probe_covariance="off", person_level="off",
                                                   normalization_term="auto")
    variance = np.diag(fit.raw_covariance)
    c = len(reference.component_index.names)
    negative = np.flatnonzero(variance[:c] < 0.0)
    assert negative.size > 0
    se = np.asarray(fit.raw_standard_errors)
    assert np.all(np.isnan(se[negative])) and np.all(np.isnan(np.asarray(fit.raw_degrees_of_freedom)[negative]))
    assert np.all(se[:c][variance[:c] >= 0.0] >= 0.0)
    diagnostics = fit.manifest["uncertainty"]["normalization"]["diagnostics"]
    names = (*reference.component_index.names, *summary.residual_names)
    named = [names.index(name) for name in diagnostics["negative_coefficients"]]
    assert diagnostics["negative_variances"] == len(named)
    assert set(negative) <= set(named) and np.all(variance[named] < 0.0) and np.all(np.isnan(se[named]))
    assert any(issubclass(w.category, nt.NormalizationTermAccuracyWarning) and "left blank" in str(w.message)
               for w in caught)


@pytest.mark.skipif(not _third_moments_available(), reason="needs the native module with third moments")
def test_references_without_third_moments_leave_it_out(tmp_path) -> None:
    from summit.ldscore.generalized_gxe_fit_v1 import fit_generalized_gxe_variant_model_v1

    bare, summary = _fit_case(tmp_path, variant_layer=False)
    assert bare.third_moment_cubic is None
    # The default leaves the term out without a warning.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        # Checked first: the most recent filter wins.
        warnings.simplefilter("error", nt.NormalizationTermUnavailableWarning)
        default = fit_generalized_gxe_variant_model_v1(bare, summary, probe_covariance="off")
    assert default.manifest["uncertainty"]["normalization"]["status"] == "not_requested"
    with pytest.warns(nt.NormalizationTermUnavailableWarning, match="third moments"):
        fit = fit_generalized_gxe_variant_model_v1(bare, summary, probe_covariance="off", normalization_term="auto")
    assert fit.manifest["uncertainty"]["normalization"]["status"] == "not_available"
    with pytest.raises(ValueError, match="normalization_term='on'"):
        fit_generalized_gxe_variant_model_v1(bare, summary, probe_covariance="off", normalization_term="on")
