"""Predicted genetic covariance of target phenotypes from loadings and a source model (aggregate step).

G = L Omega L^T / (sd sd^T). Sources:

  gxe:FIT       a SUMMIT generalized GxE fit (``fit.npz`` with omega, coefficients and loo_coefficients, and
                crossblock_covariance when the fit added a between-block term to its jackknife): Omega summed over the
                annotation classes, delete-one-block replicates rebuilt from loo_coefficients with SUMMIT's coefficient layout;
                features are the context basis (intercept first). The between-block covariance of the coefficients is
                added to the jackknife variance of every predicted quantity by the delta method (exact for covariances,
                which are linear in the coefficients).
  rg:MATRIX     a genetic covariance matrix of the traits (an npz with names, G and optionally Gr, for example a
                ``summit quantile collect`` matrix): one feature per trait; with n_snps, its replicates are weighted by
                the SNP counts of the rg fits' blocks, as SUMMIT weighs them
  h2:VALUE      the heritability of a single trait
  model:MODEL   a SUMMIT model file (``summit.core.model``; a bare path whose header says it is a model also works): the
                group with role ``genetic covariance`` (Omega summed over SNP classes for a SUMMIT-GxE fit, a matrix over
                traits otherwise), its replicates with the model's block weights, and the model's between-block
                covariance. For a G×E model the loadings' features must be the model's features in its order.

SEs combine the source's replicates and the person groups of the loadings as independent. A comparison with a measured matrix
adds its jackknife as a third independent part.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..quantile.matrix import jack_se
from ..quantile.phenotypes import INDICATORS, SUFFIXES


def predict(L, Omega, sd):
    """L Omega L^T standardized by sd (vector over the targets). Omega may carry leading replicate axes."""
    G = np.einsum("aq,...qr,br->...ab", L, Omega, L)
    return G / np.outer(sd, sd)


def predict_groups(Lg, Omega, sd):
    """Predicted G for each delete-one-group loading replicate (Lg: (B, P, Q))."""
    G = np.einsum("baq,qr,bcr->bac", Lg, Omega, Lg)
    return G / np.outer(sd, sd)


def split_omega(Om):
    """Omega of a context model (feature 0 the intercept) = amplification part a v v^T with v = (1, gamma), gamma = b / a
    (the context only scales the additive genetic effects) + heterogeneity part (zero except the context block
    C - b b^T / a). Works on (..., Q, Q)."""
    a = Om[..., 0, 0]
    b = Om[..., 1:, 0]
    gam = b / a[..., None]
    A = np.zeros_like(Om)
    H = np.zeros_like(Om)
    v = np.concatenate([np.ones_like(a)[..., None], gam], axis=-1)
    A[...] = a[..., None, None] * v[..., :, None] * v[..., None, :]
    H[..., 1:, 1:] = Om[..., 1:, 1:] - b[..., :, None] * b[..., None, :] / a[..., None, None]
    return A, H


@dataclass
class Source:
    kind: str
    label: str
    omega: np.ndarray
    replicates: np.ndarray | None = None
    names: list | None = None
    # gxe sources: the covariances the fit adds to its jackknife over the genetic coefficients (ng x ng each), by name
    # (summit.core.model.ADDED_TERMS: crossblock, person_level, probe), and, for each coefficient, the change of Omega
    # (summed over classes) per unit change of that coefficient (ng x Q x Q)
    added: dict | None = None
    directions: np.ndarray | None = None
    # the weight (or SNP count) of each jackknife block of model and rg sources (None: equal weights, jack_se)
    weights: np.ndarray | None = None
    origin: str = ""

    @property
    def crossblock(self) -> np.ndarray | None:
        """The between-block covariance, or None."""
        return None if self.added is None else self.added.get("crossblock")


def source_se(reps, full, weights=None):
    """Delete-one jackknife SE over the first axis of ``reps``: jack_se with equal (or no) block weights, otherwise
    SUMMIT's size-weighted formula around the full-data value ``full`` (core.jackknife, element by element)."""
    if weights is None:
        return jack_se(reps)
    w = np.asarray(weights, dtype=float)
    if np.all(w == w[0]):
        return jack_se(reps)
    return jack_se(reps, np.asarray(full, dtype=float), w)


def gxe_source(path):
    """Omega (summed over annotation classes) of a SUMMIT generalized GxE fit, its delete-one-block replicates, and the
    covariances the fit adds to its jackknife (crossblock_covariance, person_level_covariance, probe_covariance,
    normalization_covariance)."""
    from ..context.model import FIT_FILE_ADDED
    from ..context.oracle import coefficients_to_omegas
    from ..context.spec import ContextComponentIndex, ContextPairIndex

    with np.load(path, allow_pickle=False) as F:
        if "omega" not in F.files or "coefficients" not in F.files:
            raise ValueError(f"{path}: not a SUMMIT GxE fit (no omega or coefficients)")
        omega = np.asarray(F["omega"], dtype=float)
        coef = np.asarray(F["coefficients"], dtype=float)
        loo = np.asarray(F["loo_coefficients"], dtype=float) if "loo_coefficients" in F.files else None
        stored = {name: np.asarray(F[key], dtype=float) for name, key in FIT_FILE_ADDED.items() if key in F.files}
    if omega.ndim != 3 or omega.shape[1] != omega.shape[2]:
        raise ValueError(f"{path}: omega must be (classes, Q, Q)")
    idx = ContextComponentIndex(annotation_names=tuple(f"class{k}" for k in range(omega.shape[0])),
                                pair_index=ContextPairIndex(int(omega.shape[1])))
    ng = len(idx)
    if not np.array_equal(coefficients_to_omegas(coef[:ng], idx), omega):
        raise ValueError(f"{path}: the stored omega does not follow SUMMIT's coefficient layout")
    reps = None if loo is None else np.stack([coefficients_to_omegas(c[:ng], idx) for c in loo]).sum(1)
    directions = added = None
    if stored:
        for name, value in stored.items():
            if value.ndim != 2 or value.shape[0] != value.shape[1] or value.shape[0] < ng:
                raise ValueError(f"{path}: {FIT_FILE_ADDED[name]} must be square over the coefficients ({coef.size})")
        added = {name: value[:ng, :ng] for name, value in stored.items()}
        directions = np.stack([coefficients_to_omegas(e, idx).sum(0) for e in np.eye(ng)])
    return Source("gxe", str(path), omega.sum(0), reps, added=added, directions=directions)


def read_matrix(path, component="total"):
    """names, G (p x p) and replicates Gr (B x p x p or None) of a matrix file: keys names, G and optionally Gr, with a
    leading component axis selected by ``comps`` when present."""
    return _read_matrix(path, component)[:3]


def _read_matrix(path, component="total"):
    """``read_matrix`` and the weights of the jackknife blocks: the SNP counts of the rg fits' blocks (from n_snps,
    ``quantile.matrix.replicate_sizes``), or None (equal weights) when the file has no single SNP count or its logged
    SEs were computed with equal weights."""
    from ..quantile.matrix import replicate_sizes

    with np.load(path, allow_pickle=False) as Z:
        names = [str(x) for x in Z["names"]]
        G = np.asarray(Z["G"], dtype=float)
        Gr = np.asarray(Z["Gr"], dtype=float) if "Gr" in Z.files else None
        comps = [str(x) for x in Z["comps"]] if "comps" in Z.files else None
        n_snps = [int(x) for x in np.atleast_1d(Z["n_snps"]) if int(x) > 0] if "n_snps" in Z.files else []
        se_summit = np.asarray(Z["se_summit"], dtype=float) if "se_summit" in Z.files else None
    total = (G, Gr)
    if G.ndim == 3:
        if comps is None or component not in comps:
            raise ValueError(f"{path}: no component {component!r}")
        c = comps.index(component)
        t = comps.index("total") if "total" in comps else c
        total = (G[t], None if Gr is None else Gr[t])
        G = G[c]
        Gr = None if Gr is None else Gr[c]
    p = len(names)
    if G.shape != (p, p) or (Gr is not None and Gr.shape[1:] != (p, p)):
        raise ValueError(f"{path}: G does not match its names")
    sizes = None
    if Gr is not None and len(n_snps) == 1:
        sizes = replicate_sizes(total[0], total[1], se_summit if se_summit is not None and se_summit.shape == (p, p)
                                else None, n_snps[0])
    return names, G, Gr, sizes


def _select(path, names_m, G, Gr, wanted):
    miss = [n for n in wanted if n not in names_m]
    if miss:
        raise ValueError(f"{path}: no entries {miss}")
    ix = [names_m.index(n) for n in wanted]
    return G[np.ix_(ix, ix)], (None if Gr is None else Gr[:, ix][:, :, ix])


def matrix_source(path, names, component="total"):
    """The genetic covariance of the traits ``names`` (in the order of the loadings' features) from a matrix file."""
    names_m, G, Gr, sizes = _read_matrix(path, component)
    G, Gr = _select(path, names_m, G, Gr, list(names))
    return Source("rg", str(path), G, Gr, list(names), weights=sizes)


def model_source(model, features, names=None, component="total"):
    """The genetic covariance of a model file (a path or a ``Model``) for the loadings' ``features``.

    G×E models (keyword gxe) give Omega summed over SNP classes with its replicates and, with the model's
    between-block covariance, the change of Omega per unit change of each parameter it depends on. Other models give
    the entries ``names`` (default the features) of their matrix over traits."""
    from ..core.model import read_model

    path = getattr(model, "path", None) or str(model)
    if not hasattr(model, "parameters"):
        model = read_model(model)
    _, group = model.genetic_covariance(component)
    if len(group.shape) != 2 or group.shape[0] != group.shape[1] or group.axes[0] != group.axes[1]:
        raise ValueError(f"{path}: the genetic covariance group must be a square matrix over one set of labels")
    labels = list(group.axes[0])
    gxe = "gxe" in model.keywords
    if gxe:
        if model.features and list(features) != list(model.features):
            raise ValueError(f"{path}: the loadings' features ({', '.join(features)}) differ from the model's "
                             f"({', '.join(model.features)}); give --features columns named as the model's, in its order")
        ix = list(range(len(labels)))
        names = None
    else:
        wanted = list(names or features)
        miss = [n for n in wanted if n not in labels]
        if miss:
            raise ValueError(f"{path}: no entries {miss}")
        ix = [labels.index(n) for n in wanted]
        names = wanted
    omega = group.values(model.estimate)
    reps = group.values(model.replicates)
    if not gxe:
        omega, reps = omega[np.ix_(ix, ix)], reps[:, ix][:, :, ix]
    if not np.all(np.isfinite(omega)):
        raise ValueError(f"{path}: the genetic covariance has entries that are not finite parameters of the model")
    added_terms = directions = None
    if model.added:                             # every covariance the model adds to its jackknife, by name
        counts = np.zeros((model.n_parameters,) + group.shape)
        for position in np.ndindex(*group.shape):
            for k in group.terms(position):
                counts[(k,) + position] += 1.0
        counts = counts[(slice(None),) + np.ix_(ix, ix)]
        used = np.flatnonzero(np.any(counts != 0, axis=(1, 2)))
        if np.array_equal(used, np.arange(used.size)):     # leading block (the genetic coefficients of a G×E fit),
            added_terms = {n: v[: used.size, : used.size]     # read as gxe: reads it, to the last digit
                           for n, v in model.added.items()}
        else:
            added_terms = {n: v[np.ix_(used, used)] for n, v in model.added.items()}
        directions = counts[used]
    return Source("gxe" if gxe else "rg", str(path), omega, reps, names, added=added_terms, directions=directions,
                  weights=np.asarray(model.block_weights, dtype=float), origin="model")


def h2_source(value):
    return Source("h2", f"h2:{value}", np.array([[float(value)]]))


def parse_source(spec, features, component="total", names=None):
    """A source from ``gxe:FIT``, ``rg:MATRIX`` (``names``: matrix entries for the features, default the feature names),
    ``h2:VALUE``, ``model:MODEL`` or the path of a model file."""
    from ..core.model import is_model

    kind, _, arg = str(spec).partition(":")
    if kind == "gxe":
        src = gxe_source(arg)
    elif kind == "rg":
        src = matrix_source(arg, names or features, component)
    elif kind == "h2":
        src = h2_source(arg)
    elif kind == "model":
        src = model_source(arg, features, names, component)
    elif is_model(spec):
        src = model_source(str(spec), features, names, component)
    else:
        raise ValueError(f"unknown source {spec!r}: gxe:FIT, rg:MATRIX, h2:VALUE, model:MODEL or a model file")
    if src.omega.shape != (len(features), len(features)):
        raise ValueError(f"the source has {src.omega.shape[0]} features; the loadings have {len(features)} ({features})")
    if src.kind == "gxe" and features[0] != "intercept":
        raise ValueError("a GxE source needs the intercept as the first feature of the loadings")
    return src


def quantile_statistics(G):
    """Statistics of a matrix of the 11 rank functions (order of SUFFIXES), on (..., 11, 11): heritability of z, the
    off-level spread P_hz2 = G(hz2) - G(hz2, z)^2 / G(z), its ratio to h2_z, the correlation of hz2 with z, and at each
    cut-off the liability-scale parts H, T, S, R, rg and proj of ``summit.quantile.stats.parts``."""
    from ..quantile.stats import parts

    nm = list(SUFFIXES)
    z, s = nm.index("z"), nm.index("hz2")
    gz = G[..., z, z]
    with np.errstate(invalid="ignore", divide="ignore"):
        P = G[..., s, s] - G[..., s, z] ** 2 / gz
        o = dict(h2_z=gz, P_hz2=P, P_hz2_rel=P / gz, rg_hz2_z=G[..., s, z] / np.sqrt(G[..., s, s] * gz))
        pr = parts(nm, G)
    for k in INDICATORS:
        for q in ("H", "T", "S", "R", "rg", "proj"):
            o[f"{q}_{k}"] = pr[k][q]
    return o


def _rg(G):
    d = np.sqrt(np.clip(np.diagonal(G, axis1=-2, axis2=-1), 0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        return G / (d[..., :, None] * d[..., None, :])


def propagate(ld, source, *, delta=None, measured=None, measured_names=None, component="total"):
    """Predicted genetic covariance of the loadings' targets under ``source`` (a ``Source``).

    Returns a dict: names, G, G_se_source, G_se_groups (zeros where there are no replicates), and for GxE sources
    G_amplification and G_heterogeneity; ``entries`` (rows per pair: covariance and correlation with SEs, and the measured
    values and z of measured - predicted when ``measured`` (a matrix file) is given); ``statistics`` (rows, quantile targets
    only). ``measured_names``: the matrix entries of the targets (default the target names)."""
    L, Lg = ld.at(delta)
    sd = np.asarray(ld.sd, dtype=float)
    names = list(ld.targets)
    Om = source.omega
    G = predict(L, Om, sd)
    Gs = None if source.replicates is None else predict(L, source.replicates, sd)
    Gg = predict_groups(Lg, Om, sd)
    # Added terms of a gxe source (between-block, person-level, probe): the change of G per unit change of each genetic
    # coefficient (G is linear in Omega), with steps of a small fraction of each coefficient's largest added SD for the
    # nonlinear quantities; each term adds g' C g.
    dG = steps = None
    terms = {n: np.asarray(v, dtype=float) for n, v in (source.added or {}).items()}
    if terms:
        # the between-block term is positive semidefinite (its diagonal, as before); the person-level term may have
        # negative or zero diagonal entries with nonzero cross terms, so its largest entry in each row sets the step
        scale = np.max(np.stack([np.maximum(np.diag(v), 0.0) if n == "crossblock" else np.max(np.abs(v), axis=1)
                                 for n, v in terms.items()]), axis=0)
        if np.any(scale > 0):
            dG = predict(L, source.directions, sd)
            steps = 1e-4 * np.sqrt(scale)

    def between_block_variance(fun):
        """Delta-method variance of each quantity of ``fun`` under the added covariances (zeros without them)."""
        base = fun(G)
        if dG is None:
            return {k: np.zeros_like(np.asarray(v, dtype=float)) for k, v in base.items()}
        grads = {k: [] for k in base}
        for k, h in enumerate(steps):
            if h == 0:
                for key in grads:
                    grads[key].append(np.zeros_like(np.asarray(base[key], dtype=float)))
                continue
            up, down = fun(G + h * dG[k]), fun(G - h * dG[k])
            for key in grads:
                grads[key].append((np.asarray(up[key], dtype=float) - np.asarray(down[key], dtype=float)) / (2 * h))
        total = sum(terms.values())
        return {key: np.einsum("k...,kl,l...->...", np.stack(g), total, np.stack(g)) for key, g in grads.items()}

    se_jk = np.zeros_like(G) if Gs is None else source_se(Gs, G, source.weights)
    var_cb = between_block_variance(lambda M: {"gcov": M})["gcov"]
    # people per jackknife group (random groups differ in size; older loadings files lack them: equal weights)
    group_sizes = (getattr(ld, "counts", None) or {}).get("jackknife_group_sizes")
    out = dict(names=names, G=G, G_se_source=np.sqrt(se_jk ** 2 + var_cb), G_se_groups=source_se(Gg, G, group_sizes))
    extra = {}
    if source.kind == "gxe":
        A, H = split_omega(Om)
        out["G_amplification"] = predict(L, A, sd)
        out["G_heterogeneity"] = predict(L, H, sd)
        extra["amplification_only"] = out["G_amplification"]
    Gm = Gmr = measured_sizes = None
    if measured is not None:
        nm_m, Gm, Gmr, measured_sizes = _read_matrix(measured, component)
        Gm, Gmr = _select(measured, nm_m, Gm, Gmr, list(measured_names or names))
        out["G_measured"] = Gm

    def table(fun, keys):
        """Rows for the quantities ``fun`` computes from a matrix (dict of arrays, with replicate axes for stacks); ``keys``:
        (quantity key, index into its array, columns that name the row)."""
        full = fun(G)
        with np.errstate(invalid="ignore"):         # statistics that are not defined (0/0) in some replicates give NaN SEs
            se_s = ({k: source_se(v, full[k], source.weights) for k, v in fun(Gs).items()} if Gs is not None
                    else None)
            if dG is not None:
                cb = between_block_variance(fun)
                se_s = {k: np.sqrt((se_s[k] if se_s is not None else 0.0) ** 2 + cb[k]) for k in cb}
            se_g = {k: source_se(v, full[k], group_sizes) for k, v in fun(Gg).items()}
            mse = ({k: source_se(v, fun(Gm)[k], measured_sizes) for k, v in fun(Gmr).items()} if Gmr is not None
                   else None)
        ex = {lab: fun(M) for lab, M in extra.items()}
        mfull = fun(Gm) if Gm is not None else None
        rows = []
        for key, idx, base in keys:
            r = dict(base)
            r["predicted"] = float(np.asarray(full[key])[idx])
            r["se_source"] = float(np.asarray(se_s[key])[idx]) if se_s is not None else 0.0
            r["se_groups"] = float(np.asarray(se_g[key])[idx])
            r["se"] = float(np.hypot(r["se_source"], r["se_groups"]))
            for lab, v in ex.items():
                r[f"predicted_{lab}"] = float(np.asarray(v[key])[idx])
            if mfull is not None:
                r["measured"] = float(np.asarray(mfull[key])[idx])
                r["measured_se"] = float(np.asarray(mse[key])[idx]) if mse is not None else np.nan
                tot = np.hypot(r["se"], r["measured_se"] if np.isfinite(r["measured_se"]) else 0.0)
                r["difference"] = r["measured"] - r["predicted"]
                r["z"] = r["difference"] / tot if tot > 0 else np.nan
            rows.append(r)
        return rows

    p = len(names)
    cov_keys = [("gcov", (a, b), dict(quantity="gcov", a=names[a], b=names[b])) for a in range(p) for b in range(a, p)]
    rg_keys = [("rg", (a, b), dict(quantity="rg", a=names[a], b=names[b])) for a in range(p) for b in range(a + 1, p)]
    out["entries"] = table(lambda M: {"gcov": M}, cov_keys) + table(lambda M: {"rg": _rg(M)}, rg_keys)
    if ld.target_kind == "quantile":
        out["statistics"] = table(quantile_statistics, [(k, (), dict(statistic=k)) for k in quantile_statistics(G)])
    return out
