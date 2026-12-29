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

from concurrent.futures import ThreadPoolExecutor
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
    unexplained: np.ndarray       # block x T: unexplained_share of the linear model of each trait's people


def unexplained_share(xp, xpx, centered, called, rank):
    """The share of the allele count's spread that the covariates of the linear model leave, over the share that covariates
    unrelated to the allele count leave on average. `xpx` and `centered` are the sums of squares of the allele count among
    the people called, after the covariates and about its mean; `rank` counts the intercept. 1 where it is not defined."""
    ok = (centered > 0) & (called > rank)
    return xp.where(ok, xpx / xp.where(ok, centered, 1.0) * (called - 1.0) / xp.where(ok, called - rank, 1.0), 1.0)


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
    companions: tuple = ()        # (suffix, required): columns NAME_suffix of the phenotype table that belong to trait NAME
    always_counted = True         # False: the family's counts and timings are in a run's summary only when it has traits

    @property
    def arrays(self) -> dict:
        return {role: f"{self.name}_{role}" for role in ARRAYS}

    def code(self, values: np.ndarray, trait: str) -> np.ndarray:
        """Trait values as the model reads them (NaN missing)."""
        return values

    def annotate(self, design, y: np.ndarray) -> None:
        """Add the family's counts (cases and controls, say) to a trait's design entry."""

    def with_companions(self, values: np.ndarray, trait: str, columns: dict) -> np.ndarray:
        """Trait values given its companion columns (suffix -> values): NaN where the person lacks the trait."""
        return values

    def examine(self, trait: str, values: np.ndarray, columns: dict) -> list:
        """What the user should know of the companion columns of a trait among the people analyzed: sentences for the log. Raises
        TableError when the columns cannot be what they should."""
        return []

    def extra_traits(self, trait: str, values: np.ndarray, columns: dict) -> list:
        """Suffixes of the traits that the family adds beside a trait, for the same people, with the linear model."""
        return []

    @staticmethod
    def _triggered(valid, z, opts):
        """The statistics whose normal P value is replaced by a saddlepoint approximation."""
        return valid & opts.spa & (np.abs(np.nan_to_num(z)) > Z_TRIGGER)

    def warm_up(self, pool) -> None:
        """Compute, with the threads of the pool, what `derive` needs for every trait."""

    def derive(self, trait: str, covariates: np.ndarray, names: Sequence[str], values: np.ndarray, columns: dict,
               extra: Sequence[str], strata: np.ndarray | None, options: dict):
        """For a family whose linear model is not fitted to the coded values: an object with `residuals` (people x
        (1 + extra traits), the traits that the linear model gets), `outcome` (the values that the score test reads)
        and `null` (its NullFit on an intercept and `covariates`). None (default): the coded values are used."""
        return None

    def record(self, derived: dict) -> dict:
        """What the manifest keeps of the objects of `derive` (trait -> object): aggregates only."""
        return {}

    def derived_message(self, trait: str, made) -> str:
        return f"trait {trait!r}: the linear model reads what the {self.name} model makes of it"

    def digest(self, values: np.ndarray, columns: dict) -> list:
        """The arrays that identify the inputs of a trait with companion columns, for the digest of a part."""
        return [values] + [columns[key] for key in sorted(columns)]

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


def independent_columns(H: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """The columns of a Gram matrix, taken in order, that the earlier ones do not determine (the first is the intercept)."""
    scale = np.sqrt(np.maximum(np.diag(H), 0.0))
    free: list = []
    for c in range(H.shape[0]):
        if scale[c] <= 0.0:
            continue
        if free:
            inner = H[np.ix_(free, free)] / np.outer(scale[free], scale[free])
            cross = H[free, c] / (scale[free] * scale[c])
            if 1.0 - cross @ np.linalg.solve(inner, cross) <= tol:
                continue
        free.append(c)
    return np.asarray(free, dtype=np.int64)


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
        made = setup.derived.get(setup.traits[t])
        y = setup.Y[s, t] if made is None else made.outcome
        columns = [names[c] for c in kept]
        null = None if made is None else made.null
        if made is not None and predictor is not None:
            raise core_tables.TableError(f"whole-genome predictors are not available yet for {family.name} traits "
                                         f"(trait {setup.traits[t]!r})")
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
        if made is not None:                    # a covariate can be constant among the people with weight (a group without events)
            free = independent_columns(Hw)
            if free.size < kept.size:
                kept, Hw = kept[free], Hw[np.ix_(free, free)]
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


# ------------------------------------------------------------------------------------------------ survival family
@dataclass
class _Derived:
    residuals: np.ndarray         # people x (1 + extra traits)
    outcome: np.ndarray           # 1 for an event while at risk
    null: NullFit
    record: dict
    names: tuple = ()             # suffixes of the extra traits made
    tail: np.ndarray | None = None      # people: the variance of the residual given the covariates, for the tail P values


class Survival(Family):
    """Event times: the Cox score test from the null model with late entry (summit.gwas.survival). A trait NAME is 1 for an
    event and 0 for none, NAME_time is the time of the event or the end of follow-up, and NAME_entry, if present, the time
    from which the person is followed. The linear model is fitted to the residual of the null model, d - H, and to the
    residuals of the thirds of the event times (NAME_early, NAME_middle, NAME_late); heritability and genetic correlation
    are estimated from those. P values below normal P 0.05 come from a saddlepoint approximation to the law of the score,
    with the variance that the score has given the covariates (calibrate)."""
    name = "survival"
    always_counted = False
    counts = ("survival_spa", "survival_spa_failed")
    calibration_timing = "survival_spa"
    companions = (("time", True), ("entry", False))
    PAIRS = 400                   # pairs per saddlepoint batch

    def code(self, values, trait):
        seen = values[np.isfinite(values)]
        if seen.size and not np.isin(seen, (0.0, 1.0)).all():
            raise core_tables.TableError(f"event-time trait {trait!r} must be 1 (an event) or 0 (none); its time is in "
                                         f"the column {trait}_time")
        return values

    def with_companions(self, values, trait, columns):
        out = np.array(values, dtype=np.float64)
        for key, column in columns.items():
            out[~np.isfinite(column)] = np.nan
        return out

    def examine(self, trait, values, columns):
        coded, event = np.isfinite(values), values == 1
        time, entry = columns["time"], columns.get("entry")
        timed = np.isfinite(time)
        if (coded & ~event).any() and not (coded & ~event & timed).any():
            raise core_tables.TableError(f"{trait}_time is missing for everyone without the event; give the time at which their follow-up ends")
        if entry is None and (time[coded & timed] < 0).any():
            raise core_tables.TableError(f"{trait}_time has values below 0 and there is no column {trait}_entry; give the time from which "
                                         f"each person is followed in {trait}_entry")
        said = []
        lacking = coded & ~timed
        if lacking.any():
            said.append(f"{int(lacking.sum())} people have no {trait}_time ({int((lacking & event).sum())} of them with the event) and are left out")
        if entry is not None:
            unknown = coded & timed & ~np.isfinite(entry)
            if unknown.any():
                said.append(f"{int(unknown.sum())} people have no {trait}_entry ({int((unknown & event).sum())} of them with the event) and are left out")
            early = coded & ~event & (time < entry)
            if early.any():
                said.append(f"{int(early.sum())} people without the event have {trait}_time before {trait}_entry, and are never at risk")
        return said

    @staticmethod
    def _times(values, columns):
        have = np.isfinite(values)
        exit_ = columns["time"][have]
        entry = columns["entry"][have] if "entry" in columns else None
        return have, entry, exit_, values[have] > 0

    def extra_traits(self, trait, values, columns):
        from . import survival
        _, entry, exit_, status = self._times(values, columns)
        event = status if entry is None else status & (exit_ > entry)
        return [label for label, _, _ in survival.thirds_of(exit_, event)]

    def annotate(self, design, y):
        pass

    def warm_up(self, pool):
        from . import survival
        list(pool.map(survival.profile_table, survival.GRID[1:]))

    def derive(self, trait, covariates, names, values, columns, extra, strata, options):
        from . import survival
        entry = columns.get("entry")
        made = survival.survival_trait(trait, covariates, entry, columns["time"], values > 0, columns=list(names), strata=strata,
                                       ties=options.get("ties", "efron"), thirds=bool(extra),
                                       risk_groups=int(options.get("risk_groups", survival.RISK_GROUPS)))
        if list(made.names) != list(extra):
            raise RuntimeError(f"trait {trait!r}: the thirds of the event times changed between two steps")
        coefficients = np.r_[0.0, made.fit.coefficients]                   # the baseline hazard takes the intercept's place
        coefficients[1 + np.array(made.fit.lost, dtype=int)] = 0.0         # arbitrary: they ran away until the information was gone
        return _Derived(made.residuals, made.fit.status, NullFit(coefficients, made.fit.H, made.fit.H, made.fit.iterations),
                        made.record, tuple(made.names), made.tail)

    def record(self, derived):
        return {trait: made.record for trait, made in derived.items()}

    def null_message(self, trait, design, fit):
        return f"trait {trait!r}: null Cox model converged in {fit.iterations} iterations"

    def derived_message(self, trait, made):
        r = made.record
        from . import survival
        thirds = "; ".join(f"{t['name']} {t['events']} events {survival.window_text(t['window'])}" for t in r["thirds"])
        lost = r.get("covariates_without_information") or []
        return (f"trait {trait!r}: {r['events']} events among {r['people_at_risk']} people at risk, "
                + (f"followed from time 0 (there is no column {trait}_entry)" if r["entry"] == "the time origin" else
                   f"{r['events_before_entry']} people with the event before entry") + (f"; thirds of the event times: {thirds}" if thirds else
                                                        "; too few events or too many tied times for thirds")
                + (f"; the covariate(s) {', '.join(map(repr, lost))} set apart people without events, so their coefficients in "
                   "the null model are arbitrary (the statistics do not depend on them)" if lost else ""))

    def prepare(self, models, setup):
        from . import survival
        models.extra["law"] = [survival.ResidualLaw(models.resid[setup.obs[:, t], j]) for j, t in enumerate(models.index)]
        # for the variance of a score in the tail (see calibrate): the variance of each person's residual given the covariates,
        # and 1 for the people of the trait, which counts them
        models.extra["tail"] = []
        for t in models.index:
            weights = np.zeros((models.weight.shape[0], 2))
            weights[setup.obs[:, t], 0] = setup.derived[setup.traits[t]].tail
            weights[setup.obs[:, t], 1] = 1.0
            models.extra["tail"].append(weights)

    def candidates(self, valid, z, p, calibrated, opts):
        return self._triggered(valid, z, opts) & ~calibrated

    @staticmethod
    def _moments(block, rows, weights):
        """For each variant of `rows` and each column w of `weights` (people x columns): the sums of w x and w x^2 over the
        people with a call, x being the minor-allele count, and the sum of w over the people without one."""
        first, second, absent = (np.zeros((rows.size, weights.shape[1])) for _ in range(3))
        for k, b in enumerate(rows):
            if block.slot[b] >= 0:
                x, of = block.dense[block.slot[b]].astype(np.float64), weights
            else:
                a, e = block.car_ptr[b], block.car_ptr[b + 1]
                x, of = np.asarray(block.car_val[a:e], dtype=np.float64), weights[block.car_idx[a:e]]
            first[k], second[k] = x @ of, (x * x) @ of
            absent[k] = weights[block.mis_idx[block.mis_ptr[b]:block.mis_ptr[b + 1]]].sum(axis=0)
        return first, second, absent

    def calibrate(self, block):
        from . import survival
        vv, jj = np.nonzero(self._triggered(block.valid, block.z, block.opts) & ~block.calibrated)
        if not vv.size:
            return {}
        m = block.models
        failed = np.zeros(vv.size, dtype=bool)
        for j in np.unique(jj):
            sel = np.flatnonzero(jj == j)
            rows = vv[sel]
            # The variance of the score for the tail. The model's information weights each carrier by the cumulative hazard
            # accrued up to the carrier's own event or exit, which is small when the event came early and the residual is
            # large: with few carriers a score over its square root has heavier tails than normal. Here each person's weight
            # is the variance of the residual given the covariates (survival.tail_variances), and the spread of the allele
            # count under these weights is multiplied by the share that the covariates of the linear model leave of it.
            law, weights, mean = m.extra["law"][j], m.extra["tail"][j], block.mean_x[rows]
            first, second, absent = self._moments(block, rows, weights)
            total, people = weights.sum(axis=0)
            two = 0.5 * (second[:, 1] - first[:, 1])
            one = first[:, 1] - 2.0 * two
            zero = people - absent[:, 1] - one - two
            centre = first[:, 0] + mean * absent[:, 0]                     # a missing call counts as the mean, as in the score
            variance = (second[:, 0] + mean ** 2 * absent[:, 0] - centre ** 2 / total) * block.unexplained[rows, j]
            at = block.U[rows, j] / np.sqrt(np.where(variance > 0, variance, np.nan))
            parts = [slice(a, a + self.PAIRS) for a in range(0, sel.size, self.PAIRS)]
            with ThreadPoolExecutor(max(1, min(int(block.opts.threads), len(parts)))) as pool:
                values = list(pool.map(lambda part: survival.saddlepoint_p(law, at[part], zero[part], one[part], two[part]),
                                       parts))
            found = np.concatenate(values)
            good = np.isfinite(found)
            block.p[rows[good], j] = found[good]
            failed[sel] = ~good
        inside = block.inside[vv]
        return {"survival_spa": int(inside.sum()), "survival_spa_failed": int(failed[inside].sum())}

    def describe(self, opts):
        return {**super().describe(opts),
                "model": "Cox proportional hazards; the linear model of each trait is fitted to the residual of its null model",
                "spa": ("below normal P 0.05, a saddlepoint approximation to the law of the score, with the variance that the "
                        "score has given the covariates"
                        if opts.spa else "off")}

    def summary_message(self, summary):
        return (f"saddlepoint P values of event-time traits {summary['survival_spa']} "
                f"({summary['survival_spa_failed']} fell back to normal)")


SURVIVAL = register(Survival())
