"""First-order loadings of target phenotypes on the genetic features of a source model (the participant-level step).

A source model describes genetic effects as shifts of measured traits on an analysis scale: variant j moves person i's value of
trait k(q) by s_k phi_q(i) beta_qj, summed over features q, with Cov over variants of (beta_q) = Omega (``predict``). For a
target phenotype psi that is a function of the traits and of variables that do not depend on genotype, to first order in the
variant effects and with genotype independent of the features,

    Cov(psi, x_j) / Var(x_j) = sum_q L_psi,q beta_qj,      L_psi,q = d/dd E[psi(y + d s_k phi_q)] at d = 0,

with the target's map (rank map, cut-off, transform) held fixed. Summed over variants, G(psi, psi') = L_psi Omega L_psi'^T on the
scale of psi; divided by the SDs of the targets after the GWAS covariates it is the genetic covariance of the standardized
GWAS phenotypes. L is a symmetric finite difference with step d (in units of s), averaged over the evaluation sample, with
delete-one-group replicates over random groups of people for its SE. Only these averages leave this module.
"""
from __future__ import annotations

import json
import os
import zlib
from dataclasses import dataclass, field

import numpy as np

from .scales import Scale
from .targets import make_target

ID = ["FID", "IID"]


def residual_sd(phenotypes, covariates=None):
    """SD (divisor n) of each phenotype after least squares on an intercept and ``covariates`` (n x c, or None), and the raw
    SD. These standardize predicted covariances to the scale of a GWAS with these covariates."""
    phenotypes = [np.asarray(p, dtype=float) for p in phenotypes]
    n = len(phenotypes[0])
    X = np.ones((n, 1)) if covariates is None else np.column_stack([np.ones(n), np.asarray(covariates, dtype=float)])
    QC, RC = np.linalg.qr(X)
    if np.linalg.matrix_rank(RC) != X.shape[1]:
        raise ValueError("the covariates are not of full rank")
    raw = np.array([p.std() for p in phenotypes])
    adj = np.array([np.sqrt(np.mean((p - QC @ (QC.T @ p)) ** 2)) for p in phenotypes])
    return adj, raw


def finite_difference_loadings(fn, n_targets, V, phi, feature_trait, scales, source_sd, deltas, groups, n_groups):
    """L (P x Q) and its delete-one-group replicates (n_groups x P x Q) for each step in ``deltas``.

    fn: measured values (n x K) -> list of P target arrays (the bound target); V: measured values of the evaluation sample;
    phi: features (n x Q); feature_trait: trait index of each feature; scales: one ``Scale`` per trait; source_sd: one unit s
    per trait; groups: group of each person (0..n_groups-1, every group non-empty)."""
    V = np.asarray(V, dtype=float)
    phi = np.asarray(phi, dtype=float)
    n, Q = phi.shape
    K = V.shape[1]
    ya = [scales[k].to(V[:, k]) for k in range(K)]
    if not all(np.isfinite(a).all() for a in ya):
        raise ValueError("a trait is not finite on its analysis scale")
    groups = np.asarray(groups)
    cnt = np.bincount(groups, minlength=n_groups).astype(float)
    if len(cnt) != n_groups or not (cnt > 0).all():
        raise ValueError("every jackknife group needs people")
    out = {}
    for d in deltas:
        S = np.zeros((n_targets, Q))
        Sg = np.zeros((n_groups, n_targets, Q))
        for q in range(Q):
            k = int(feature_trait[q])
            s = source_sd[k]
            Vu = V.copy()
            Vd = V.copy()
            Vu[:, k] = scales[k].frm(ya[k] + d * s * phi[:, q])
            Vd[:, k] = scales[k].frm(ya[k] - d * s * phi[:, q])
            up = fn(Vu)
            dn = fn(Vd)
            for a in range(n_targets):
                diff = (up[a] - dn[a]) / (2 * d)
                S[a, q] = diff.sum()
                Sg[:, a, q] = np.bincount(groups, weights=diff, minlength=n_groups)
            if not np.isfinite(S[:, q]).all():
                raise ValueError(f"loadings on feature {q} are not finite (is every target defined after the shift?)")
        out[d] = (S / n, (S[None] - Sg) / (n - cnt)[:, None, None])
    return out


def jackknife_groups(n, n_groups=20, seed=20261215, label=""):
    """Random group of each of n people, from a stream seeded with (seed, CRC-32 of ``label``)."""
    return np.random.default_rng([int(seed), zlib.crc32(str(label).encode())]).integers(0, n_groups, n)


@dataclass
class Loadings:
    """Loadings of P targets on Q features at D steps: L (D, P, Q), Lg (D, groups, P, Q); sd and sd_raw (P) are the SDs of
    the targets on the target sample after and before the covariates."""
    targets: list
    target_kind: str
    target_spec: str
    traits: list
    scales: list
    source_sd: np.ndarray
    features: list
    feature_trait: np.ndarray
    deltas: np.ndarray
    L: np.ndarray
    Lg: np.ndarray
    sd: np.ndarray
    sd_raw: np.ndarray
    counts: dict = field(default_factory=dict)

    def at(self, delta=None):
        """(L, Lg) at step ``delta`` (default 0.1 if computed, else the only step)."""
        d = list(np.asarray(self.deltas, dtype=float))
        if delta is None:
            if 0.1 in d:
                delta = 0.1
            elif len(d) == 1:
                delta = d[0]
            else:
                raise ValueError(f"several steps {d}; choose one")
        if float(delta) not in d:
            raise ValueError(f"no loadings at step {delta}; steps {d}")
        i = d.index(float(delta))
        return self.L[i], self.Lg[i]


def save_loadings(path, ld):
    """Aggregate file of a ``Loadings`` (atomic write)."""
    tmp = path + ".tmp.npz"
    np.savez(tmp, targets=np.array(ld.targets), target_kind=np.array(ld.target_kind), target_spec=np.array(ld.target_spec),
             traits=np.array(ld.traits), scales=np.array(ld.scales), source_sd=np.asarray(ld.source_sd, dtype=float),
             features=np.array(ld.features), feature_trait=np.asarray(ld.feature_trait, dtype=np.int64),
             deltas=np.asarray(ld.deltas, dtype=float), L=ld.L, Lg=ld.Lg, sd=ld.sd, sd_raw=ld.sd_raw,
             counts_json=np.array(json.dumps(ld.counts, sort_keys=True)))
    os.replace(tmp, path)


def load_loadings(path):
    with np.load(path, allow_pickle=False) as Z:
        ld = Loadings(targets=[str(x) for x in Z["targets"]], target_kind=str(Z["target_kind"]),
                      target_spec=str(Z["target_spec"]), traits=[str(x) for x in Z["traits"]],
                      scales=[str(x) for x in Z["scales"]], source_sd=Z["source_sd"], features=[str(x) for x in Z["features"]],
                      feature_trait=Z["feature_trait"], deltas=Z["deltas"], L=Z["L"], Lg=Z["Lg"], sd=Z["sd"],
                      sd_raw=Z["sd_raw"], counts=json.loads(str(Z["counts_json"])))
    P, Q = len(ld.targets), len(ld.features)
    if ld.L.shape != (len(ld.deltas), P, Q) or ld.Lg.shape[0] != len(ld.deltas) or ld.Lg.shape[2:] != (P, Q):
        raise ValueError(f"{path}: loadings do not match the targets and features")
    return ld


def compute_loadings(pheno, *, traits, target, name=None, value=None, covar=None, features=None, age=None, group=None,
                     scales=None, source_sd=None, deltas=(0.1,), n_groups=20, seed=20261215, label=None,
                     tie_seed=20261214, log=None):
    """Loadings of a target on the features of a source model, from participant-level tables (pandas DataFrames with FID and
    IID; values already numeric).

    pheno: the traits and any ``age`` and ``group`` columns. The target sample (the people of the target's GWAS) is everyone
    with the traits, age, groups and complete ``covar``, in the order of ``pheno``; the target's map and the SDs come from it.
    features: one column per source feature (``intercept`` first if present, else an intercept of ones is added); None means
    one feature per trait with value 1 (genetic-correlation and heritability sources). The evaluation sample is the people of
    ``features`` (in its order) in the target sample with finite features and values defined on every source scale.
    scales: source analysis scale per trait (``Scale`` specifications, default raw; irnt uses the evaluation sample as its
    reference). source_sd: the unit s of each trait's shifts (for a SUMMIT-GxE source the residual SD of its fit); default
    the SD of the trait on its scale after the covariates in the evaluation sample. Groups of people for the jackknife are
    drawn with (``seed``, CRC-32 of ``label``, default ``name``)."""
    import pandas as pd

    log = log or (lambda m: None)
    traits = list(traits)
    name = name or (traits[0] if len(traits) == 1 else "target")
    groups_cols = [] if group is None else ([group] if isinstance(group, str) else list(group))
    cols = traits + ([age] if age else []) + groups_cols
    missing = [c for c in ID + cols if c not in pheno.columns]
    if missing:
        raise ValueError(f"the phenotype table has no column {missing}")
    T = pheno[ID + cols].copy()
    covcols = []
    if covar is not None:
        covcols = [c for c in covar.columns if c not in ID]
        C = covar[ID + covcols].rename(columns={c: f"_cov_{c}" for c in covcols})
        T = T.merge(C, on=ID, how="inner", validate="one_to_one")
        covcols = [f"_cov_{c}" for c in covcols]
    num = traits + ([age] if age else []) + covcols
    ok = np.isfinite(T[num].to_numpy(float)).all(axis=1) & T[groups_cols].notna().all(axis=1).to_numpy()
    T = T[ok].reset_index(drop=True)
    n_t = len(T)
    if n_t == 0:
        raise ValueError("no one has the traits and complete covariates")
    Vt = T[traits].to_numpy(float)
    from ..quantile.phenotypes import group_codes
    gcode = group_codes(*[T[g].to_numpy() for g in groups_cols]) if groups_cols else None
    tgt = make_target(target, Vt, traits, name=name, value=value, age=T[age].to_numpy(float) if age else None,
                      groups=gcode, seed=tie_seed)
    Ct = T[covcols].to_numpy(float) if covcols else None
    sd, sd_raw = residual_sd(tgt.phenotypes(), Ct)
    # evaluation sample
    key = T[ID].copy()
    key["_row"] = np.arange(n_t)
    if features is not None:
        fcols = [c for c in features.columns if c not in ID]
        if not fcols:
            raise ValueError("the feature table has no feature columns")
        if "intercept" in fcols and fcols[0] != "intercept":
            raise ValueError("the intercept must be the first feature column (the order of the source's features)")
        if len(traits) != 1:
            raise ValueError("a feature table needs a single trait (features act on it)")
        E = features[ID + fcols].merge(key, on=ID, how="inner", validate="one_to_one")
        phi = E[fcols].to_numpy(float)
        okf = np.isfinite(phi).all(axis=1)
        E = E[okf].reset_index(drop=True)
        phi = phi[okf]
        if "intercept" in fcols:
            if not np.allclose(phi[:, 0], 1.0):
                raise ValueError("the intercept column is not 1")
            fnames = fcols
        else:
            phi = np.column_stack([np.ones(len(E)), phi])
            fnames = ["intercept"] + fcols
        ftrait = np.zeros(len(fnames), dtype=np.int64)
        n_frows = int(len(features))
    else:
        E = key
        fnames = list(traits)
        ftrait = np.arange(len(traits), dtype=np.int64)
        phi = np.ones((n_t, len(traits)))
        n_frows = None
    rows = E["_row"].to_numpy()
    Ve = Vt[rows]
    specs = list(scales) if scales is not None else ["raw"] * len(traits)
    if len(specs) != len(traits):
        raise ValueError("give one scale per trait")
    okv = np.ones(len(rows), dtype=bool)
    for k, spec in enumerate(specs):            # irnt is defined for any finite value; its reference is the evaluation sample
        okv &= np.isfinite(Ve[:, k]) if str(spec).strip() == "irnt" else Scale.parse(spec).valid(Ve[:, k])
    rows, phi, Ve = rows[okv], phi[okv], Ve[okv]
    sc = [Scale.parse(spec, ref=Ve[:, k]) for k, spec in enumerate(specs)]
    n_e = len(rows)
    if n_e == 0:
        raise ValueError("the evaluation sample is empty")
    if source_sd is None:
        Ce = Ct[rows] if Ct is not None else None
        source_sd = residual_sd([sc[k].to(Ve[:, k]) for k in range(len(traits))], Ce)[0]
    source_sd = np.asarray(source_sd, dtype=float).reshape(-1)
    if source_sd.shape != (len(traits),) or not (source_sd > 0).all():
        raise ValueError("give one positive source SD per trait")
    grp = jackknife_groups(n_e, n_groups, seed, label if label is not None else name)
    deltas = [float(d) for d in deltas]
    LD = finite_difference_loadings(tgt.bind(rows), len(tgt.names), Ve, phi, ftrait, sc, source_sd, deltas, grp, n_groups)
    counts = dict(n_pheno_rows=int(len(pheno)), n_target=int(n_t), n_feature_rows=n_frows, n_eval=int(n_e),
                  n_eval_dropped_scale=int((~okv).sum()), jackknife_groups=int(n_groups),
                  jackknife_group_sizes=np.bincount(grp, minlength=n_groups).astype(int).tolist(), **tgt.info)
    log(f"[propagate] target {tgt.spec} ({len(tgt.names)} phenotypes) on {n_t} people; evaluation sample {n_e} people, "
        f"{len(fnames)} features, steps {deltas}, {n_groups} jackknife groups")
    return Loadings(targets=list(tgt.names), target_kind=tgt.kind, target_spec=tgt.spec, traits=traits,
                    scales=[s.label for s in sc], source_sd=source_sd, features=list(fnames), feature_trait=ftrait,
                    deltas=np.array(deltas), L=np.stack([LD[d][0] for d in deltas]), Lg=np.stack([LD[d][1] for d in deltas]),
                    sd=sd, sd_raw=sd_raw, counts=counts)
