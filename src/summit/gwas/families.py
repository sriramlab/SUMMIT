"""Score-test families of `summit sumstats`: trait models whose test of a variant is the score test from the null model
of the trait on its covariates.

For a trait with null mean mu (fitted on the covariate columns Z over the trait's people), score residual r = y - mu and
weight w (the variance of y given the covariates, which for a canonical link is also d mu / d eta), the test of a
variant with minor-allele count x is

    U = x'r,   I = x'Wx - |C'x|^2,   C = W Z L^-T,   L L' = Z'WZ,

and the engine computes U and I for every family from one product of each block of variants with [r | C | w]. A family
supplies the rest: how trait values are coded, the null fit (mean and weight), optional extra null quantities, a
calibration of the P values (the saddlepoint for the logistic model), a refit of pairs with small P values (Firth for the
logistic model), its manifest entry and its table of refits. Its arrays are NAME_z, NAME_p, NAME_u and NAME_info (traits
of the family x variants). A new family is one class registered with `register`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import linalg, stats

from .. import gwascore
from ..core import tables as core_tables
from .null import SeparationError, fit_logistic_null

Z_TRIGGER = float(stats.norm.isf(0.025))
ARRAYS = ("z", "p", "u", "info")


@dataclass
class NullFit:
    coefficients: np.ndarray      # on the design columns given (intercept first)
    mean: np.ndarray              # fitted mean of each person's trait
    weight: np.ndarray            # the score test's weight of each person
    iterations: int


@dataclass
class ScoreModels:
    """The null models of one family's traits, over the analysed people (zero outside each trait's people)."""
    family: "Family"
    index: np.ndarray             # positions of the family's traits among all traits
    mean: np.ndarray              # n x T
    resid: np.ndarray             # n x T  y - mean
    weight: np.ndarray            # n x T
    y: np.ndarray                 # n x T  trait values as analysed
    L: list                       # per trait: Cholesky factor of Z_t' W Z_t
    kept: list                    # per trait: kept columns of Z
    meanZ: np.ndarray             # T x K  sum_i mean_i z_i over the trait's people
    weight_sum: np.ndarray        # T  sum_i w_i
    null_coef: np.ndarray         # T x K  null coefficients on Z (0 on columns not kept)
    iterations: list
    offset: np.ndarray            # n x T  fixed term of the linear predictor (a whole-genome predictor), or n x 0
    extra: dict = field(default_factory=dict)     # what the family's calibration and refit need besides

    @property
    def T(self) -> int:
        return int(self.index.size)


@dataclass
class ScoreBlock:
    """What a family's calibration and refit see for one block of variants (rows) and its traits (columns).

    A block can straddle the range being computed (a part of the variants). Calibrate and refit every candidate pair of
    the block, so that batched steps (the triangular solves of beta_x) see the same pairs as in a run over every
    variant and give the same bits; count and keep only the pairs whose rows are ``inside``."""
    setup: object
    models: ScoreModels
    opts: object
    dense: np.ndarray             # decoded minor-allele counts of the dense variants (float32)
    slot: np.ndarray              # row of each variant in ``dense`` (-1 on the carrier path)
    car_ptr: np.ndarray
    car_idx: np.ndarray
    car_val: np.ndarray
    mis_ptr: np.ndarray
    mis_idx: np.ndarray
    mean_x: np.ndarray            # mean minor-allele count of each variant (missing calls are set to it)
    flip: np.ndarray              # True where the minor allele is A2
    maf: np.ndarray               # block x T minor-allele frequency among each trait's people
    U: np.ndarray                 # block x T
    I: np.ndarray                 # block x T, 1 where not valid
    cx: list                      # per trait: block x r_t, C_t'x
    valid: np.ndarray             # block x T
    inside: np.ndarray            # block: rows inside the range being computed
    z: np.ndarray
    p: np.ndarray                 # P values; the calibration replaces some
    output: np.ndarray            # block: output index of each row
    calibrated: np.ndarray        # block x T: pairs whose P value a GPU has replaced already (see device_pairs)


def score_statistics(xp, U, I, spread, s, n, centered, opts):
    """Minor-allele frequency, which pairs are tested, their information (1 for the others) and z = U / sqrt(I). `s` and
    `n` are the minor alleles and the people called of each trait. `spread` is the weighted variance of the allele count
    before the covariate adjustment; an information below `spread` / vif means that the variant is nearly a covariate."""
    mac = xp.minimum(s, 2.0 * n - s)
    maf = xp.where(n > 0, s / xp.maximum(2.0 * n, 1.0), 0.0)
    valid = (mac >= opts.min_mac) & (centered > 1e-8) & (I > 0) & (spread <= opts.vif * I)
    safe = xp.where(valid, I, 1.0)
    return maf, valid, safe, xp.where(valid, U / xp.sqrt(safe), np.nan)


def normal_p(z: np.ndarray) -> np.ndarray:
    """Two-sided P values; NaN where z is."""
    return 2.0 * stats.norm.sf(np.abs(z))


def calibrate_and_refit(block: ScoreBlock, refits: list, summary: dict, timing: dict) -> None:
    """The family's own steps for a block: P values in block.p, rows of `refits`, counts and seconds."""
    family = block.models.family
    for step, name, *more in ((family.calibrate, family.calibration_timing), (family.refit, family.refit_timing, refits)):
        began = time.perf_counter()
        for key, value in step(block, *more).items():
            summary[key] = summary.get(key, 0) + value
        if name:
            timing[name] = timing.get(name, 0.0) + time.perf_counter() - began


class Family:
    """A score-test family. Subclasses set ``name`` and define ``fit_null``; the rest is optional."""
    name = ""
    counts: tuple = ()            # keys this family adds to the run summary, in order
    calibration_timing = None     # timing key of its calibration, if any
    refit_timing = None           # timing key of its refit, if any
    refit_table = None            # file name of the refit table in the output, if any

    @property
    def arrays(self) -> dict:
        return {role: f"{self.name}_{role}" for role in ARRAYS}

    def code(self, values: np.ndarray, trait: str) -> np.ndarray:
        """Trait values as the model reads them (NaN missing)."""
        return values

    def annotate(self, design, y: np.ndarray) -> None:
        """Add the family's counts (cases and controls, say) to a trait's design entry."""

    def fit_null(self, design: np.ndarray, y: np.ndarray, names: Sequence[str], *, trait: str) -> NullFit:
        raise NotImplementedError

    def null_message(self, trait: str, design, fit: NullFit) -> str:
        return f"trait {trait!r}: null {self.name} model converged in {fit.iterations} iterations"

    def prepare(self, models: ScoreModels, setup) -> None:
        """Extra null quantities for the calibration and refit, stored in ``models.extra``."""

    def candidates(self, valid: np.ndarray, z: np.ndarray, p: np.ndarray, calibrated: np.ndarray, opts) -> np.ndarray:
        """The tested pairs whose P value `calibrate` may replace or that `refit` may fit, from the score test's z and the
        P values so far. After products on a GPU, only the variants with such a pair come to those two."""
        steps = type(self).calibrate is not Family.calibrate or type(self).refit is not Family.refit
        return valid if steps else np.zeros_like(valid)

    def device_calibration(self, products, models: ScoreModels, people: np.ndarray, observed: np.ndarray, design):
        """An object whose `p_values` replaces P values on a GPU (summit.gwas.saddlepoint), or None. `people` puts the
        rows of the null models in the order of `products`, and `observed` and `design` are in that order."""
        return None

    def device_pairs(self, valid: np.ndarray, z: np.ndarray, maf: np.ndarray, opts) -> np.ndarray:
        """The pairs whose P value that object replaces. `calibrate` then takes care of the others."""
        return np.zeros_like(valid)

    def device_counts(self, calibrated: np.ndarray, failed: np.ndarray) -> dict:
        """What those pairs add to the run summary."""
        return {}

    def calibrate(self, block: ScoreBlock) -> dict:
        """Replace P values in ``block.p``; returns counts for the run summary."""
        return {}

    def refit(self, block: ScoreBlock, rows: list) -> dict:
        """Refit pairs and append their rows to ``rows``; returns counts for the run summary."""
        return {}

    def describe(self, opts) -> dict:
        """The family's manifest entry."""
        return {"test": "score", "missing_calls": "minor-allele mean", "min_mac": opts.min_mac, "vif_max": opts.vif}

    def summary_message(self, summary: dict) -> str | None:
        return None

    def write_refits(self, directory, rows: list, setup, models: ScoreModels, first: int) -> None:
        """Write the refit table (rows as ``refit`` appended them; variant indices relative to the output)."""


_REGISTRY: dict[str, Family] = {}


def register(family: Family) -> Family:
    if not family.name or family.name == "linear":
        raise ValueError("a family needs a name other than 'linear'")
    _REGISTRY[family.name] = family
    return family


def unregister(name: str) -> None:
    if name == "logistic":
        raise ValueError("the logistic family is part of SUMMIT")
    _REGISTRY.pop(name, None)


def get(name: str) -> Family:
    if name not in _REGISTRY:
        raise core_tables.TableError(f"no score-test family named {name!r}; families: {', '.join(_REGISTRY)}")
    return _REGISTRY[name]


def registered() -> list[Family]:
    return list(_REGISTRY.values())


def weighted_covariates(setup, models: "ScoreModels", j: int) -> np.ndarray:
    """W Z L^-T of the family's trait j (people x covariates kept): x'(this) squared and summed is what the covariates take
    out of the variance of the score."""
    s, w = setup.obs[:, models.index[j]], models.weight[:, j]
    out = np.zeros((setup.n, models.kept[j].size))
    out[s] = linalg.solve_triangular(models.L[j], (setup.Z[np.ix_(s, models.kept[j])] * w[s, None]).T, lower=True).T
    return out


def prepare_models(setup, family: Family, index: np.ndarray, names: Sequence[str], log=None,
                   predictor: np.ndarray | None = None) -> ScoreModels:
    """Null fits of the family's traits. `predictor` (people x traits of the family) enters the null model of each trait with
    its square, since the log odds of a rare trait are not linear in a strong predictor. The tests hold both terms fixed."""
    n, K = setup.Z.shape
    T = index.size
    mean = np.zeros((n, T))
    resid = np.zeros((n, T))
    weight = np.zeros((n, T))
    yv = np.zeros((n, T))
    L_list, kept_list, iterations = [], [], []
    meanZ = np.zeros((T, K))
    null_coef = np.zeros((T, K))
    offset = np.zeros((n, 0 if predictor is None else T))
    for j, t in enumerate(index):
        s = setup.obs[:, t]
        kept = np.flatnonzero(setup.colmask[t])
        Zt = setup.Z[np.ix_(s, kept)]
        y = setup.Y[s, t]
        columns = [names[c] for c in kept]
        null = None
        if predictor is not None and np.ptp(predictor[s, j]) > 0:
            x = (predictor[s, j] - predictor[s, j].mean()) / predictor[s, j].std()
            x = np.column_stack([x, x * x - 1.0])
            for terms in (2, 1):
                try:
                    null = family.fit_null(np.column_stack([Zt, x[:, :terms]]), y, columns + ["the predictor", "its square"][:terms],
                                           trait=setup.traits[t])
                except SeparationError:                                   # too few cases for the term
                    continue
                offset[s, j] = x[:, :terms] @ null.coefficients[-terms:]
                break
        if null is None:
            null = family.fit_null(Zt, y, columns, trait=setup.traits[t])
        m = null.mean
        null_coef[j, kept] = null.coefficients[: kept.size]
        w = null.weight
        mean[s, j] = m
        resid[s, j] = y - m
        weight[s, j] = w
        yv[s, j] = y
        Hw = (Zt * w[:, None]).T @ Zt
        L = linalg.cholesky(Hw, lower=True)
        L_list.append(L)
        kept_list.append(kept)
        iterations.append(null.iterations)
        meanZ[j] = m @ setup.Z[s]
        if log and predictor is None:
            log.info(family.null_message(setup.traits[t], setup.designs[t], null))
    models = ScoreModels(family, np.asarray(index), mean, resid, weight, yv, L_list, kept_list, meanZ,
                         weight.sum(0), null_coef, iterations, np.ascontiguousarray(offset))
    family.prepare(models, setup)
    return models


def beta_x(models: ScoreModels, cx, vv, jj, K) -> np.ndarray:
    """H_t^{-1} Z'W_t x for each pair, on all K columns (zero on columns the trait leaves out)."""
    out = np.zeros((vv.size, K))
    for j in np.unique(jj):
        sel = np.flatnonzero(jj == j)
        L = models.L[j]
        coef = linalg.solve_triangular(L.T, cx[j][vv[sel]].T, lower=False).T
        out[np.ix_(sel, models.kept[j])] = coef
    return np.ascontiguousarray(out)


# ------------------------------------------------------------------------------------------------ logistic family
class Logistic(Family):
    """Binary traits: the logistic score test, saddlepoint P values below normal P 0.05 (the carriers-only form below
    a minor-allele frequency) and Firth-penalized estimates below a P threshold."""
    name = "logistic"
    counts = ("spa", "spa_fast", "spa_failed", "firth", "firth_failed")
    calibration_timing = "spa"
    refit_timing = "firth"
    refit_table = "firth.tsv"

    def code(self, values, trait):
        return core_tables.binary_coding(values)

    def annotate(self, design, y):
        design.n_cases = int(y.sum())
        design.n_controls = int(y.size - y.sum())

    def fit_null(self, design, y, names, *, trait):
        null = fit_logistic_null(design, y, names, trait=trait)
        m = null.mu
        return NullFit(null.coefficients, m, m * (1.0 - m), null.iterations)

    def null_message(self, trait, design, fit):
        return (f"trait {trait!r}: {design.n_cases} cases, {design.n_controls} controls; null logistic model "
                f"converged in {fit.iterations} iterations")

    def prepare(self, models, setup):
        mu = models.mean
        with np.errstate(divide="ignore"):
            eta = np.where(mu > 0, np.log(mu) - np.log1p(-mu), 0.0)
        models.extra["eta"] = np.ascontiguousarray(eta)
        models.extra["sp0"] = np.array([np.logaddexp(0.0, eta[setup.obs[:, t], j]).sum()
                                        for j, t in enumerate(models.index)])
        models.extra["mu"] = np.ascontiguousarray(mu)
        models.extra["y"] = np.ascontiguousarray(models.y)
        models.extra["kept_mask"] = np.ascontiguousarray(setup.colmask[models.index])

    def candidates(self, valid, z, p, calibrated, opts):
        return ((self._triggered(valid, z, opts) & ~calibrated)
                | (valid & (np.nan_to_num(p, nan=1.0) < opts.firth_threshold)))

    def device_calibration(self, products, models, people, observed, design):
        from .saddlepoint import Saddlepoint
        return Saddlepoint(products, models.extra["eta"][people], observed, design)

    def device_pairs(self, valid, z, maf, opts):
        """The carriers-only form is quick on the CPU."""
        return self._triggered(valid, z, opts) & (maf >= opts.spa_fast_maf)

    def device_counts(self, calibrated, failed):
        return {"spa": int(calibrated.sum()), "spa_failed": int(failed.sum())}

    @staticmethod
    def _triggered(valid, z, opts):
        return valid & opts.spa & (np.abs(np.nan_to_num(z)) > Z_TRIGGER)

    def calibrate(self, block):
        opts = block.opts
        vv, jj = np.nonzero(self._triggered(block.valid, block.z, opts) & ~block.calibrated)
        if not vv.size:
            return {}
        m, setup = block.models, block.setup
        bx = beta_x(m, block.cx, vv, jj, setup.Z.shape[1])
        fast = (block.maf[vv, jj] < opts.spa_fast_maf).astype(np.uint8)
        pv = np.empty(vv.size)
        gwascore.spa_batch(vv.astype(np.int32), jj.astype(np.int32), fast, block.dense, block.slot, block.car_ptr,
                           block.car_idx, block.car_val, block.mis_ptr, block.mis_idx, block.mean_x, setup.Z,
                           m.extra["mu"], m.extra["eta"], m.extra["sp0"], bx, np.ascontiguousarray(block.U[vv, jj]),
                           np.ascontiguousarray(block.I[vv, jj]), m.meanZ, pv, opts.threads)
        failed = pv < 0
        block.p[vv[~failed], jj[~failed]] = pv[~failed]
        inside = block.inside[vv]
        return {"spa": int(inside.sum()), "spa_fast": int(fast[inside].sum()), "spa_failed": int(failed[inside].sum())}

    def refit(self, block, rows):
        opts = block.opts
        if not opts.firth_threshold > 0:
            return {}
        vv, jj = np.nonzero(block.valid & (np.nan_to_num(block.p, nan=1.0) < opts.firth_threshold))
        if not vv.size:
            return {}
        m, setup = block.models, block.setup
        args = (vv.astype(np.int32), jj.astype(np.int32), block.dense, block.slot, block.car_ptr, block.car_idx,
                block.car_val, block.mis_ptr, block.mis_idx, block.mean_x, setup.Z, m.extra["mu"])
        if opts.firth == "exact":
            # all covariates refitted; started from the one-step estimate U / I
            start = block.U[vv, jj] / block.I[vv, jj]
            fb = np.empty(vv.size)
            lrt = np.empty(vv.size)
            var = np.empty(vv.size)
            conv = np.empty(vv.size, np.uint8)
            gwascore.firth_exact_batch(*args, m.extra["y"], m.extra["kept_mask"], m.null_coef, m.offset,
                                       np.ascontiguousarray(start), fb, lrt, var, conv, 100, 5.0, opts.threads)
        else:
            bx = beta_x(m, block.cx, vv, jj, setup.Z.shape[1])
            fb = np.empty(vv.size)
            lrt = np.empty(vv.size)
            conv = np.empty(vv.size, np.uint8)
            gwascore.firth_batch(*args, m.extra["eta"], m.extra["y"], bx, fb, lrt, conv, 50, 5.0, opts.threads)
        sgn = np.where(block.flip[vv], -1.0, 1.0)
        inside = block.inside[vv]
        for q in np.flatnonzero(inside):
            rows.append((int(block.output[vv[q]]), int(jj[q]), float(sgn[q] * fb[q]), float(lrt[q]), bool(conv[q])))
        return {"firth": int(inside.sum()), "firth_failed": int((conv[inside] == 0).sum())}

    def describe(self, opts):
        return {**super().describe(opts),
                "spa": "saddlepoint below normal P 0.05" if opts.spa else "off",
                "spa_carriers_only_below_maf": opts.spa_fast_maf,
                "firth_threshold": opts.firth_threshold,
                "firth": ("all covariates refitted, penalized likelihood-ratio test" if opts.firth == "exact"
                          else "covariate effects fixed at the null model (approximate)")}

    def summary_message(self, summary):
        return (f"saddlepoint P values {summary['spa']} ({summary['spa_fast']} carriers-only, "
                f"{summary['spa_failed']} fell back to normal); Firth fits {summary['firth']} "
                f"({summary['firth_failed']} did not converge)")

    def write_refits(self, directory, rows, setup, models, first):
        if not rows:
            return
        index = np.array([r[0] for r in rows])
        trait_names = [setup.traits[models.index[r[1]]] for r in rows]
        beta = np.array([r[2] for r in rows])
        lrt = np.array([r[3] for r in rows])
        with np.errstate(divide="ignore", invalid="ignore"):
            se = np.where(lrt > 0, np.abs(beta) / np.sqrt(lrt), np.nan)
        firth = pd.DataFrame({"VARIANT_INDEX": index, "SNP": setup.bim["SNP"].to_numpy()[first + index],
                              "TRAIT": trait_names, "BETA": beta, "SE": se, "P": stats.chi2.sf(lrt, 1),
                              "CONVERGED": np.array([r[4] for r in rows], dtype=int)})
        firth.to_csv(directory / self.refit_table, sep="\t", index=False, float_format="%.8g")


LOGISTIC = register(Logistic())
