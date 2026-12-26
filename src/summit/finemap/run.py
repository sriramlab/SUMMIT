"""Fine-mapping of the traits of one region (summit finemap).

With LD from the people of the GWAS: the sum of single effects with an estimated residual variance, then, when a
genome-wide heritability fit gives the per-variant variances, the same on top of the region's many small effects.
With other LD: two fits with a fixed residual variance, 1 and then 1 + the variance that errors of the matrix add for the
effects found, and no background. When the matrix cannot carry several effects, the result is that of one effect, which
does not use the LD.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import background, effects as single
from .effects import FitError
from .prior import VariantPrior
from .statistics import Region, RegionError

MOST_EFFECTS = 40
DUPLICATE = 0.999                                    # |correlation| from which two variants must have the same statistic
LARGEST_INFLATION = 2.0                              # residual variance beyond which a reference matrix gives one effect
EDGE = 50_000                                        # base pairs from the end of the region
FEW_COPIES = 20                                      # minor alleles (in the smaller group of a binary trait) to rely on z
SPARE = 1.0                                          # log Bayes factor below which an effect is spare
MANY_TIMES = 4.0                                     # joint over largest single variance explained that calls for a check
GPU_VARIANTS = 4000                                  # region size from which --device auto uses the GPU
SAME_SAMPLE = 0.9                                    # smallest N of a variant relative to the largest


@dataclass
class Options:
    effects: int = 10
    coverage: float = 0.95
    purity: float = 0.5
    background: bool = True


@dataclass
class Result:
    variants: pd.DataFrame                           # one row per variant (PIP_COLUMNS)
    sets: pd.DataFrame                               # one row per credible set (SET_COLUMNS)
    record: dict = field(default_factory=dict)


PIP_COLUMNS = ["TRAIT", "SNP", "CHR", "BP", "COUNTED", "OTHER", "MAC", "Z", "N", "PRIOR", "PIP", "PIP_FLAT", "SET",
               "EFFECT", "EFFECT_SD", "BETA", "BETA_SD"]
SET_COLUMNS = ["TRAIT", "SET", "LEAD", "LEAD_PIP", "SIZE", "CHR", "START", "END", "COVERAGE", "PURITY", "LOG10_BF"]


def pairs(R: np.ndarray, threshold: float):
    """(j, k, R_jk) of the pairs j < k with |R_jk| >= threshold, a band of rows at a time."""
    for a in range(0, len(R), background.TILE):
        band = R[a: a + background.TILE, a:]
        j, k = np.nonzero(np.abs(band) >= threshold)
        above = k > j
        j, k = j[above], k[above]
        yield j + a, k + a, band[j, k].astype(np.float64)


def contradictions(R: np.ndarray, z: np.ndarray) -> tuple[int, float]:
    """Pairs of nearly identical variants whose statistics differ by more than one strong signal and noise allow, and the
    largest |z| among them. A turned allele or LD from other people shows here."""
    room, count, largest = 4.0 + np.abs(z).max(), 0, 0.0
    for j, k, r in pairs(R, DUPLICATE):
        # 1 - |R| is rounded to single precision, hence the small allowance
        bad = np.abs(z[j] - np.sign(r) * z[k]) > np.sqrt(2.0 * np.maximum(1.0 - np.abs(r), 0.0) + 1e-6) * room
        if bad.any():
            count += int(bad.sum())
            largest = max(largest, float(np.abs(z[j[bad]]).max()), float(np.abs(z[k[bad]]).max()))
    return count, largest


def misfit(R: np.ndarray, left: np.ndarray, noise: float) -> float:
    """The largest |residual of a variant given a variant correlated with it at 0.9 or more|, in standard errors."""
    worst = 0.0
    for j, k, r in pairs(R, 0.9):
        spread = np.sqrt(np.maximum(1.0 - r * r, 1e-3) * noise)
        for one, other in ((j, k), (k, j)):
            if r.size:
                worst = max(worst, float(np.abs((left[one] - r * left[other]) / spread).max()))
    return worst


def correlation_scale(t: np.ndarray, n: np.ndarray) -> np.ndarray:
    """sqrt(n) times the partial correlation behind a t statistic with n - 1 degrees of freedom."""
    return t * np.sqrt(n / (t * t + n - 1.0))


def _several(R, z, weights, options: Options, *, purity_of, people=None, noise=1.0, xp=np, say=None):
    """The fit with as many effects as it needs, up to MOST_EFFECTS, refined. An effect whose posterior sits on a few
    correlated variants has a log Bayes factor of 3 or more against its prior spread over the region, so one below
    SPARE is not needed and says that there are enough."""
    count = options.effects
    while True:
        result = single.fit(R, z, weights, effects=count, people=people, noise=noise, xp=xp)
        if count >= min(MOST_EFFECTS, len(purity_of)) or result.log_bf.min() < SPARE:
            break
        count = min(2 * count, MOST_EFFECTS)
    found = single.credible_sets(result, purity_of, coverage=options.coverage, purity=options.purity)
    return single.refine(R, z, weights, result, [s.members for s in found], effects=count, people=people, noise=noise,
                         xp=xp, say=say)


def _with_background(R, on_device, z, weights, flat, shape, people, options, xp, record, say):
    """(fit, the same under a flat prior) of statistics whose LD is that of their own people."""
    plain = _several(on_device, z, weights, options, purity_of=R, people=people, xp=xp, say=say)
    if plain.noise > 1.01:
        raise FitError(f"the residual variance is {plain.noise:.3f}: the statistics and the LD matrix come from different "
                       "people, covariates or genotypes")
    left = single._numbers(z - plain.products.sum(axis=0))
    record.update(residual_variance=plain.noise, misfit=misfit(R, left, plain.noise))
    if shape is not None and options.background and background.matters(R, shape, plain.noise):
        found = background.region(R, z, shape, weights, plain, people=people, compare=flat, purity=options.purity,
                                  coverage=options.coverage, xp=xp, say=say)
        plain_sets = single.credible_sets(plain, R, coverage=options.coverage, purity=options.purity)
        record.update(model="several effects and a background", residual_variance=found.noise,
                      background_scale=found.scale, background_inflation=found.inflation,
                      background_settled=found.settled, sets_without_background=len(plain_sets))
        return found.fit, found.other
    record["model"] = "several effects"
    other = None if flat is None else single.fit(on_device, z, flat, effects=len(plain.scale), people=people, start=plain,
                                                 xp=xp)
    return plain, other


def _with_reference(R, on_device, z, weights, flat, error, options, xp, record, say):
    """The two fits for LD of other people; None when the errors of the matrix would add more than the noise itself."""
    first = _several(on_device, z, weights, options, purity_of=R, xp=xp, say=say)
    moments = single._numbers((first.probability * first.second).sum(axis=0))
    noise = 1.0 + float(np.mean(error @ moments))
    record["residual_variance"] = noise
    if noise > LARGEST_INFLATION:
        return None
    record["model"] = "several effects, residual variance raised for the errors of the LD matrix"
    result = _several(on_device, z, weights, options, purity_of=R, noise=noise, xp=xp, say=say)
    other = None if flat is None else single.fit(on_device, z, flat, effects=len(result.scale), noise=noise, start=result,
                                                 xp=xp)
    return result, other


def _error_of(region: Region, rows, R, n: float) -> np.ndarray:
    """Predicted variance of the entries of a matrix that does not come from the people of the GWAS."""
    if region.error is not None:
        error = np.array(region.error[np.ix_(rows, rows)], dtype=np.float64)
    elif region.people and "FREQ" in region.variants:
        from ..admixed_ld.finemap import var_corr
        frequency = region.variants.FREQ.to_numpy(np.float64)[rows]
        error = var_corr(frequency, R.astype(np.float64)) * (1.0 / region.people + 1.0 / n)
    else:
        raise RegionError(f"{region.prefix} does not say how precise its LD is; make it with --error-variance")
    error = np.maximum(0.5 * (error + error.T), 0.0)
    np.fill_diagonal(error, 0.0)
    return error


def _lift(R: np.ndarray) -> tuple[np.ndarray, float]:
    """R with its smallest eigenvalue raised to 0, by a constant on the diagonal and a rescaling."""
    from scipy.linalg import eigvalsh
    lowest = float(eigvalsh(R.astype(np.float64), subset_by_index=[0, 0])[0])
    if lowest >= -1e-6:
        return R, 0.0
    R = R / np.float32(1.0 - lowest)
    np.fill_diagonal(R, 1.0)
    return R, -lowest


def finemap_trait(region: Region, table: pd.DataFrame, trait: str, *, in_sample: bool, prior: VariantPrior | None = None,
                  options: Options = Options(), xp=np, log=None) -> Result:
    """Fine-map one trait. `table` holds ROW (of region.variants), Z (t statistics) and N, with BETA and SE when they are
    known; `in_sample` says that the matrix comes from the people of these statistics.

    Two more columns say what a GWAS did to them. NOISE: the squared statistics were divided by this factor for related people. The
    statistics then have the noise and the effects of N / NOISE unrelated people. SHARE: the share of the trait's variance that a
    whole-genome predictor of the other chromosomes left. An effect gives the statistic that it has in N / SHARE people without the
    predictor. Neither changes the LD."""
    say = log.info if log else (lambda text: None)
    warn = log.warn if log else (lambda text: None)
    record = dict(trait=trait, in_sample=in_sample)
    variants, c = region.variants, float(region.info.get("covariate_columns", 1))
    table = table[np.isfinite(table.Z) & np.isfinite(table.N) & (table.N > c + 1)]
    if len(table) < 2:
        raise RegionError(f"{trait}: fewer than two variants can be used")
    record["without_statistics"] = len(variants) - len(table)
    if record["without_statistics"]:
        warn(f"{trait}: {record['without_statistics']} of the region's {len(variants)} variants have no statistic; if one of "
             "them has an effect, the fit gives it to the variants correlated with it")
    # Missing calls lower a variant's N, and its correlations in a matrix of the same people. Other differences in N do not
    # show in the matrix.
    largest = float(table.N.max())
    called = variants.CALLED.to_numpy(np.float64)[table.ROW] / region.people if in_sample else 1.0
    enough = (table.N >= SAME_SAMPLE * largest * called).to_numpy()
    reason = None
    if not enough.all():
        reason = (f"{int((~enough).sum())} variant(s) were measured in less than {SAME_SAMPLE:.0%} of the people of the others, "
                  "and the correlations of the matrix do not hold between different people")
    cases = (region.info.get("cases") or {}).get(trait)
    mac = variants.MAC.to_numpy(np.float64)[table.ROW] if in_sample else np.full(len(table), np.nan)
    copies, where = mac, ""
    if cases:
        copies, where = mac * min(cases, region.people - cases) / region.people, " expected in the smaller group"
    rows = table.ROW.to_numpy(np.int64)
    factor, share = (float(np.median(table[name])) if name in table else 1.0 for name in ("NOISE", "SHARE"))
    p, n = len(rows), (largest - c) / factor         # n: unrelated people with the same noise, and `power` with the same effects
    power = n / share
    record.update({name: value for name, value in (("noise_factor", factor), ("variance_left", share)) if value != 1.0})
    whole = p == len(variants) and np.array_equal(rows, np.arange(p))
    R = region.R if whole else region.R[np.ix_(rows, rows)]
    t = table.Z.to_numpy(np.float64)
    z = correlation_scale(t, (table.N.to_numpy(np.float64) - c) / factor)
    top = float(np.abs(t).max())
    record.update(variants=p, people=int(largest), largest_z=top)

    weights = np.ones(p) if prior is None else prior.enrichment[rows]
    flat = np.ones(p) if np.ptp(weights) > 0 else None
    shape = None
    if prior is not None:
        part = np.ones(p)                            # of a variant's variance that the called genotypes and covariates leave
        if "LEFT" in variants:
            part = (variants.LEFT * variants.CALLED / region.people).to_numpy(np.float64)[rows]
        shape = power * prior.mean_variance * prior.background[rows] * part
        record["prior"] = dict(h2=prior.h2, spread=prior.spread, blocks_left_out=prior.blocks, unknown=prior.unknown)

    wrong, size = contradictions(R, z)
    record["contradictory_pairs"] = wrong
    if wrong:
        warn(f"{trait}: {wrong} pair(s) of nearly identical variants have statistics that contradict their correlation; "
             "check the alleles and that the LD comes from the people of the GWAS")
        if size > 5.0:
            reason = reason or "the statistics of nearly identical variants contradict the LD matrix"
    if top > 50:
        warn(f"{trait}: the largest |z| is {top:.0f}; at this strength the statistics need the same genotypes and the same "
             "rule for missing calls as the LD")
    elif cases and top > 30:
        warn(f"{trait}: a binary trait with |z| of {top:.0f}: effects that add up on the log-odds scale can show as an "
             "additional signal")

    host_z, fitted = z, None
    if reason is None:
        if not in_sample:
            error = _error_of(region, rows, R, n)
            R, raised = _lift(R)
            if raised:
                record["eigenvalue_raised"] = raised
        z = xp.asarray(z)
        tell = lambda text: say(f"{trait}: {text}")
        on_device = R if xp is np else xp.asarray(R)
        if in_sample:
            fitted = _with_background(R, on_device, z, weights, flat, shape, n, options, xp, record, tell)
        else:
            fitted = _with_reference(R, on_device, z, weights, flat, error, options, xp, record, tell)
            if fitted is None:
                reason = (f"the errors of the LD matrix would multiply the noise by {record['residual_variance']:.2f}; use LD "
                          "of the people of the GWAS")
        del on_device
    if fitted is None:
        warn(f"{trait}: one effect only, because {reason}")
        record.update(model="one effect", why_one_effect=reason, residual_variance=1.0)
        fitted = (single.fit(R, host_z, weights, effects=1),
                  None if flat is None else single.fit(R, host_z, flat, effects=1))
    result, other = fitted
    if not result.converged:
        warn(f"{trait}: the fit had not settled after {result.sweeps} sweeps")
    record.update(converged=result.converged, sweeps=result.sweeps, effects=int((result.log_bf >= SPARE).sum()),
                  objective=result.objective)
    if record.get("residual_variance", 1.0) < 0.5:
        say(f"{trait}: the region explains more than half of the variance (residual {record['residual_variance']:.2f})")
    if record.get("misfit", 0.0) > 6.0:
        warn(f"{trait}: after the fit a variant is {record['misfit']:.1f} standard errors from what its neighbours predict")
    explained, alone = 1.0 - record.get("residual_variance", 1.0), float((host_z ** 2).max()) / n
    if in_sample and explained > max(0.1, MANY_TIMES * alone):
        warn(f"{trait}: together the variants explain {explained:.0%} of the variance and none explains more than {alone:.1%} "
             "alone. Many independent signals can do this, and so can a turned allele or LD that comes from other people; "
             "check both")

    sets = single.credible_sets(result, R, coverage=options.coverage, purity=options.purity)
    if reason is not None:
        sets = sets or _unfiltered(result, R, options)
    if in_sample:
        record["few_copies"] = int((copies < FEW_COPIES).sum())
    for number, found in enumerate(sets, start=1):
        if copies[found.members[0]] < FEW_COPIES:
            warn(f"{trait}: the strongest variant of credible set {number} has {copies[found.members[0]]:.0f} minor "
                 f"alleles{where}; a statistic from so few carriers can be far from normal, so confirm it with another test")
    return Result(*_tables(region, table, trait, rows, power, factor, share, mac, weights, result, other, sets, warn), record)


def _unfiltered(result, R, options):
    return single.credible_sets(result, R, coverage=options.coverage, purity=0.0)


def _tables(region, table, trait, rows, n, factor, share, mac, weights, result, other, sets, warn):
    here = region.variants.iloc[rows].reset_index(drop=True)
    pip = single._numbers(result.inclusion())
    mean = single._numbers(result.effects.sum(axis=0)) / np.sqrt(n)
    sd = np.sqrt(np.maximum(single._numbers(result.variance()), 0.0) / n)
    frame = here[["SNP", "CHR", "BP", "COUNTED", "OTHER"]].assign(
        TRAIT=trait, MAC=mac, Z=table.Z.to_numpy(), N=table.N.to_numpy(), PRIOR=weights / weights.sum(), PIP=pip,
        PIP_FLAT=pip if other is None else single._numbers(other.inclusion()), SET=0, EFFECT=mean, EFFECT_SD=sd,
        BETA=np.nan, BETA_SD=np.nan)
    if "SE" in table:                                # from standardized genotypes to copies of the counted allele
        t, own = table.Z.to_numpy(), (table.N.to_numpy() - float(region.info.get("covariate_columns", 1))) / factor
        copies = table.SE.to_numpy() * np.sqrt((t * t + own - 1.0) / share)
        frame["BETA"], frame["BETA_SD"] = mean * copies, sd * copies
    listed = []
    for number, found in enumerate(sets, start=1):
        members = found.members
        frame.loc[members[frame.SET.to_numpy()[members] == 0], "SET"] = number
        bp = here.BP.to_numpy()[members]
        lead = members[0]
        if min(here.BP.iloc[lead] - here.BP.min(), here.BP.max() - here.BP.iloc[lead]) < EDGE and len(here) > 2:
            warn(f"{trait}: credible set {number} has its strongest variant within {EDGE // 1000} kb of the region's end; "
                 "a wider region could hold a better one")
        listed.append([trait, number, here.SNP.iloc[lead], pip[lead], members.size, here.CHR.iloc[lead], bp.min(), bp.max(),
                       found.coverage, found.purity, found.log10_bf])
    return frame[PIP_COLUMNS], pd.DataFrame(listed, columns=SET_COLUMNS)


def arrays(device: str, variants: int, background_too: bool, log=None):
    """The array module of the fit: CuPy when `device` names a GPU that can hold the matrices, else NumPy. "auto" uses the
    GPU from GPU_VARIANTS on; a GPU that is named and too small is an error."""
    from ..core.devices import DeviceError, free_device_memory, resolve_devices
    found = resolve_devices(device)[:1]
    if not found or (device == "auto" and variants < GPU_VARIANTS):
        return np
    needed = variants ** 2 * (4 + (3 * 8 if background_too else 0)) + (1 << 28)
    if free_device_memory(found) < needed:
        text = f"{variants} variants need {needed / 1e9:.1f} GB on the GPU and {free_device_memory(found) / 1e9:.1f} GB are free"
        if device != "auto":
            raise DeviceError(text)
        if log:
            log.info(text + "; the fit runs on the CPU")
        return np
    import cupy
    cupy.cuda.Device(int(found[0].partition(":")[2])).use()
    if log:
        log.info(f"the fit runs on {found[0]}")
    return cupy
