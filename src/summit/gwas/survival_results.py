"""Heritability of an event time under three models, from the residual traits of ``summit sumstats survival``.

The model (``summit.gwas.survival``): the hazard of a person is lambda0(t) exp(covariates + g + f), with g the genetic value
of the SNPs (variance vg) and f the other lasting differences in risk between people, normal (variance vf). Then

    log Lambda0(T) = -(covariates + g + f) + e,

with T the event time, Lambda0 the cumulative baseline hazard and e the chance in the timing, which has variance pi^2/6. Two
shares of the variance of log Lambda0(T) among people with the same covariates describe a trait:

    risk share  s  = (vg + vf) / (vg + vf + pi^2/6)     lasting differences in risk between people, genetic or not
    heritability h2 =       vg / (vg + vf + pi^2/6)     the part of them that the SNPs explain

h2 = s is proportional hazards with no other difference in risk (vf = 0), where h2 = vg / (vg + pi^2/6). s = 1 is the
liability-threshold model, where h2 is the liability-scale heritability. The heritability h_r of the residual trait fixes h2
only once s is given: h2 = h_r A(s), with A(s) = residual variance x people^2 / G(s)^2 and G(s) = sqrt(vg + vf + pi^2/6) times
the sum over the events of B(S; vg + vf), all recorded by summit sumstats survival.

The thirds of the event times give three estimates of h2 that agree at the true s, and the whole trait gives the most precise
one. ``fit_share`` fits s and h2 by one criterion: the misfit of the thirds to a common heritability, a function of s alone,
plus the squared distance, in standard errors, of h_r from the value that h2 and s imply. The SNPs cannot explain more than all
lasting differences in risk do, so h2 <= s. The intervals of s and h2 hold the values that raise the criterion by at most 3.84.
The tests compare its smallest value under proportional hazards (h2 = s) and at s = 1 with its smallest value anywhere. Both
models are on the boundary of the allowed range, so a statistic is 0 with probability one half under its own model and
chi-square with 1 degree of freedom otherwise.
"""
from __future__ import annotations

import argparse
import sys
from typing import Sequence

import numpy as np

from .survival import BANDS, EULER, GRID, earlier_events

KIND = "survival"
SCHEMA = 1
RECORD, TABLE = ".survival.json", ".results.tsv"
_VU = np.asarray(GRID, dtype=float)
KNOTS = np.r_[_VU / (_VU + EULER), 1.0]                    # the risk share at each tabulated variance, and its limit
FINE = np.unique(np.r_[np.linspace(0.0, 0.1, 1001), np.linspace(0.1, 1.0, 1801), KNOTS])
CHI2_95 = 3.841458820694124
MIN_BLOCKS = 10                                            # jackknife blocks that the covariance of the thirds needs (effective number)


# --------------------------------------------------------------------------------------------------- conversions
def conversion(sums: dict, people: int, residual_variance: float) -> np.ndarray:
    """A(s) on FINE: the heritability at risk share s is that of the residual trait times A(s)."""
    from scipy.interpolate import PchipInterpolator

    log_g = np.r_[np.log(np.asarray(sums["profile"], dtype=float)) + 0.5 * np.log(_VU + EULER), np.log(float(sums["liability"]))]
    return residual_variance * float(people) ** 2 / np.exp(2.0 * PchipInterpolator(KNOTS, log_g)(FINE))


def hazards_point(h: float, A: np.ndarray) -> float:
    """The risk share at which h2 = s (proportional hazards with no other difference in risk): the smallest s with
    h A(s) <= s. A negative h gives minus the point of -h, so that the estimate is continuous and odd in h."""
    if not np.isfinite(h) or h == 0.0:
        return 0.0 if h == 0.0 else float("nan")
    if h < 0:
        return -hazards_point(-h, A)
    excess = h * A - FINE
    below = np.flatnonzero(excess <= 0.0)
    if not below.size:
        return 1.0
    j = int(below[0])
    if j == 0:
        return 0.0
    return float(FINE[j - 1] + (FINE[j] - FINE[j - 1]) * excess[j - 1] / (excess[j - 1] - excess[j]))


def variance_of(s: float) -> float:
    """vg + vf at risk share s."""
    return float(EULER * s / (1.0 - s)) if s < 1.0 else float("inf")


def boundary_p(statistic: float) -> float:
    """P value of a statistic that is 0 with probability one half and chi-square with 1 degree of freedom otherwise."""
    from scipy.stats import chi2

    return 0.5 * float(chi2.sf(statistic, 1)) if statistic > 0 else 1.0


def fit_share(h: float, variance: float, A: np.ndarray, thirds: np.ndarray, V: np.ndarray, A_thirds: np.ndarray,
              blocks: float = float("inf")) -> dict | None:
    """The risk share s and the heritability h2 of a trait. h, variance and A (on FINE) are the residual heritability of the
    whole trait, its sampling variance and its conversion; thirds, V and A_thirds (thirds x FINE) those of the thirds, with
    their covariance. None when the whole trait or its thirds show no positive heritability: every risk share then fits alike.

    The criterion at s and h2 is Q(s) + (h - h2 / A(s))^2 / variance with h2 <= s, where Q(s) is the generalized
    least-squares misfit of the thirds to one heritability of their own. The thirds tell the risk shares apart by their
    pattern, and the whole trait, whose estimate is the more precise, fixes the level.

    `blocks`: the effective number of the jackknife blocks behind V. The inverse of a covariance matrix estimated from b blocks is
    too large on average, by (b - 1) / (b - 2 - 3) for three estimates, and is scaled down by it."""
    from scipy.stats import chi2

    Vinv = np.linalg.inv(V)
    if np.isfinite(blocks):
        Vinv = Vinv * ((blocks - 2.0 - thirds.size) / (blocks - 1.0))
    c = 1.0 / A_thirds                                          # the expected heritability of a residual is h2 c(s)
    level = np.maximum(np.einsum("kf,kl,l->f", c, Vinv, thirds) / np.einsum("kf,kl,lf->f", c, Vinv, c), 0.0)
    if h <= 0 or not (level > 0).any():
        return None
    residual = thirds[:, None] - level * c
    Q = np.einsum("kf,kl,lf->f", residual, Vinv, residual)
    h2 = h * A                                                  # the best h2 at each s, unless it is larger than s
    held = h2 > FINE
    on_edge = Q + (h - FINE / A) ** 2 / variance                # the criterion at h2 = s, proportional hazards
    J = np.where(held, on_edge, Q)
    j = int(np.argmin(J))
    least = float(J[j])
    at_hazards = bool(held[j] or (j > 0 and held[j - 1]))       # in the second case the minimum lies between j - 1 and j
    at_liability = j == FINE.size - 1
    hazards = 0.0 if at_hazards else max(float(on_edge.min()) - least, 0.0)
    liability = max(float(J[-1]) - least, 0.0)
    # four heritabilities less the quantities that are free at the fitted point: the level of the thirds, s and h2, of which
    # an edge of the allowed range takes one
    df = 1 + int(at_hazards) + int(at_liability)
    room = least + CHI2_95 - Q                                  # what the interval leaves for the distance of h at each s
    reach = np.sqrt(np.maximum(room, 0.0) * variance)
    low, high = A * (h - reach), np.minimum(A * (h + reach), FINE)
    inside, kept = FINE[J <= least + CHI2_95], (room >= 0) & (low <= high)
    return {"risk_share": float(FINE[j]), "risk_share_low": float(inside.min()), "risk_share_high": float(inside.max()),
            "h2_fitted": float(min(h2[j], FINE[j])), "h2_fitted_low": float(low[kept].min()), "h2_fitted_high": float(high[kept].max()),
            "test_hazards": hazards, "p_hazards": boundary_p(hazards), "test_liability": liability, "p_liability": boundary_p(liability),
            "test_fit": least, "p_fit": float(chi2.sf(least, df)), "fit_df": df,
            "informative": bool(Q.max() - Q[j] > CHI2_95)}


# ------------------------------------------------------------------------------------------------------- the fits
def chosen(bundle, traits=None) -> dict:
    """The residual traits of each event-time trait of a summit sumstats survival output: {trait: [trait, its thirds]}."""
    from ..core.cli import CommandError

    made = (bundle.manifest.get("survival") or {}).get("traits")
    if not made:
        raise CommandError(f"{bundle.path} holds no event-time trait; make it with summit sumstats survival")
    absent = [t for t in traits or () if t not in made]
    if absent:
        raise CommandError(f"{bundle.path} has no event-time trait {', '.join(absent)}; it has {', '.join(made)}")
    return {t: [t] + [third["name"] for third in made[t]["thirds"]] for t in traits or made}


def _row(trait: str, name: str, estimate: float, se: float = float("nan"), low: float | None = None, high: float | None = None,
         p: float = float("nan"), note: str = "") -> dict:
    if low is None and np.isfinite(se):
        low, high = estimate - 1.959963984540054 * se, estimate + 1.959963984540054 * se
    return {"trait": trait, "name": name, "estimate": estimate, "se": se, "ci_low": float("nan") if low is None else low,
            "ci_high": float("nan") if high is None else high, "p": p, "note": note}


def trait_results(trait: str, names: Sequence[str], record: dict, variances: dict, G: np.ndarray, reps: np.ndarray,
                  weights: np.ndarray) -> tuple[list[dict], dict]:
    """Rows of the results table and the record of one event-time trait. G: the genetic covariance matrix of its residual
    traits (the trait, then its thirds), each standardized; reps: the same without each jackknife block (B x k x k)."""
    from scipy.stats import norm

    from ..core.jackknife import delete_one

    def jack(full, values):
        return delete_one(np.atleast_1d(full), np.asarray(values).reshape(len(weights), -1), weights)

    records = [record] + list(record["thirds"])
    A = np.array([conversion(r["event_sums"], record["people"], variances[n]) for r, n in zip(records, names)])
    h, h_reps = np.diag(G).copy(), np.einsum("bkk->bk", reps)
    labels = ["", *(f"_{n[len(trait) + 1:]}" for n in names[1:])]
    rows, residual_rows = [], []
    for k, label in enumerate(labels):
        se = float(jack(h[k], h_reps[:, k]).se[0])
        residual_rows.append(_row(trait, "h2_residual" + label, h[k], se, p=float(2 * norm.sf(abs(h[k] / se))) if se > 0 else float("nan"),
                                  note="heritability of the residual of the Cox model, which depends on the number of events" if k == 0 else ""))
    recorded, implied, warning = earlier_events(record)
    few = f"{record['events']} events; with fewer than about 5,000 the estimates are imprecise" if record["events"] < 5000 else ""
    out = {"events": record["events"], "people": record["people"], "events_before_entry": record["events_before_entry"],
           "thirds": {t["name"]: {"events": t["events"]} for t in record["thirds"]},
           "earlier_events": {"recorded": recorded, "implied_by_hazards": implied, "note": warning}}
    for k, label in enumerate(labels):
        liability, liability_reps = h[k] * A[k, -1], h_reps[:, k] * A[k, -1]
        rows.append(_row(trait, "h2_liability" + label, liability, float(jack(liability, liability_reps).se[0]),
                         note=". ".join(x for x in (few, warning) if x) if k == 0 else ""))
        point = hazards_point(h[k], A[k])
        point_reps = np.array([hazards_point(x, A[k]) for x in h_reps[:, k]])
        if abs(point) < 1.0:
            rows.append(_row(trait, "h2_hazards" + label, point, float(jack(point, point_reps).se[0])))
        else:                                        # no hazard ratios are large enough; an estimate held at its limit has no standard error
            rows.append(_row(trait, "h2_hazards" + label, point, note="at the limit of 1: proportional hazards cannot give a heritability this large"))
        vg = np.sign(point) * variance_of(abs(point))
        vg_reps = np.sign(point_reps) * np.array([variance_of(abs(x)) for x in point_reps])
        rows.append(_row(trait, "log_hazard_variance" + label, vg, float(jack(vg, vg_reps).se[0])))
        if k == 0:
            out.update(h2_residual=float(h[0]), h2_liability=float(liability), h2_hazards=float(point), log_hazard_variance=float(vg))
    if len(names) == 1 + len(BANDS):
        jackknife = jack(h, h_reps)
        V, blocks = jackknife.covariance, jackknife.n_eff
        fit = fit_share(h[0], float(V[0, 0]), A[0], h[1:], V[1:, 1:], A[1:], blocks) if blocks >= MIN_BLOCKS else None
        if fit is None:
            fit, note = {}, ("not fitted: the trait or its thirds show no positive heritability" if blocks >= MIN_BLOCKS else
                             f"not fitted: {blocks:.0f} jackknife blocks are too few; use --njack 200")
            out["note"] = note
        else:
            note = "" if fit["informative"] else "the thirds of the event times do not distinguish the risk shares"
        got = lambda key: fit.get(key, float("nan"))
        rows.append(_row(trait, "risk_share", got("risk_share"), low=got("risk_share_low"), high=got("risk_share_high"), note=note))
        rows.append(_row(trait, "h2_fitted", got("h2_fitted"), low=got("h2_fitted_low"), high=got("h2_fitted_high"),
                         note="heritability at the fitted risk share; the interval includes the uncertainty of the risk share"))
        rows.append(_row(trait, "test_hazards", got("test_hazards"), p=got("p_hazards"),
                         note="proportional hazards with no other difference in risk, against the fitted risk share"))
        rows.append(_row(trait, "test_liability", got("test_liability"), p=got("p_liability"),
                         note="the liability-threshold model (risk share 1), against the fitted risk share"))
        rows.append(_row(trait, "test_fit", got("test_fit"), p=got("p_fit"),
                         note="whether the thirds agree at the fitted risk share" + (f" (chi-square, {fit['fit_df']} df)" if fit else "")))
        for i in range(1, len(names)):
            for j in range(i + 1, len(names)):
                def rg(M, i=i, j=j):
                    with np.errstate(invalid="ignore", divide="ignore"):
                        return M[..., i, j] / np.sqrt(M[..., i, i] * M[..., j, j])
                value = float(rg(G))
                se = float(jack(value, rg(reps)).se[0]) if np.isfinite(value) else float("nan")
                rows.append(_row(trait, f"rg{labels[i]}{labels[j]}", value, se,
                                 p=float(2 * norm.sf(abs((value - 1.0) / se))) if se > 0 else float("nan"),
                                 note="genetic correlation of two thirds; P against 1"))
        out.update(fit)
    else:
        out["note"] = "not fitted: the trait has no thirds (too few events, or too many tied times)"
    return rows + residual_rows, out


def run(*, model: str, sumstats: str, traits=None, out: str, argv=(), quiet: bool = False) -> None:
    from ..commands.registry import route_status
    from ..core import io as core_io
    from ..core.log import RunLog
    from ..core.model import read_model
    from ..core.tables import TableError
    from .bundle import Bundle, parse_trait_spec

    spec = parse_trait_spec(sumstats)
    if spec is None:
        raise TableError(f"--sumstats takes the output of summit sumstats survival (PREFIX.sumstats), not {sumstats}")
    bundle = Bundle(spec[0])
    names = chosen(bundle, traits)
    made = bundle.manifest["survival"]["traits"]
    fitted = read_model(model)
    group = fitted.groups["G"]
    G_all, reps_all = group.values(fitted.estimate), group.values(fitted.replicates)
    weights = np.asarray(fitted.block_weights, dtype=float)
    rows, records = [], {}
    log = RunLog(out + ".survival", command="survival", argv=argv, quiet=quiet)
    for trait, own in names.items():
        absent = [n for n in own if n not in group.axes[0]]
        if absent:
            from ..core.cli import CommandError
            raise CommandError(f"{model} has no fit of {', '.join(absent)}")
        ix = [group.axes[0].index(n) for n in own]
        variances = {n: float(bundle.trait_info(n)["residual_variance"]) for n in own}
        found, record = trait_results(trait, own, made[trait], variances, G_all[np.ix_(ix, ix)],
                                      reps_all[:, ix][:, :, ix], weights)
        rows += found
        records[trait] = record
        log.info(describe(trait, record, {r["name"]: r for r in found}))
    table = out + TABLE
    lines = ["\t".join(("trait", "name", "estimate", "se", "ci_low", "ci_high", "p", "note"))]
    for r in rows:
        lines.append("\t".join([r["trait"], r["name"], *(_text(r[k]) for k in ("estimate", "se", "ci_low", "ci_high", "p")), r["note"]]))
    core_io.atomic_write_text(table, "\n".join(lines) + "\n")
    header = core_io.make_header(KIND, SCHEMA, command="summit fit survival", content=core_io.SHAREABLE,
                                 status=route_status("fit", ("survival",)))
    core_io.write_json(out + RECORD, {**header, "made_from": f"{model}, traits of {sumstats}",
                                      "scales": SCALES, "traits": records})
    log.info(f"wrote {table} and {out + RECORD}")
    log.close()


SCALES = {
    "h2_residual": "heritability of the residual of the null Cox model (the trait of the linear model); it has no meaning "
                   "of its own and grows with the number of events",
    "h2_liability": "heritability if the lasting differences in risk between people decide the event time (risk share 1): "
                    "the liability-scale heritability, with censoring and late entry accounted for",
    "h2_hazards": "heritability if the hazards are proportional and people differ in risk only through the SNPs: "
                  "log_hazard_variance / (log_hazard_variance + pi^2/6)",
    "log_hazard_variance": "variance of the log hazard ratio that the SNPs explain, under the same model as h2_hazards",
    "risk_share": "share of the variance of the log cumulative baseline hazard at the event time that comes from lasting "
                  "differences in risk between people, genetic or not; fitted from the thirds of the event times",
    "h2_fitted": "heritability at the fitted risk share: the share of that variance that the SNPs explain",
}


def _text(x) -> str:
    return "NA" if x is None or not np.isfinite(x) else f"{x:.6g}"


def describe(trait: str, record: dict, rows: dict) -> str:
    def shown(name, digits=3):
        r = rows[name]
        value = f"{r['estimate']:.{digits}f}"
        return f"{value} (SE {r['se']:.{digits}f})" if np.isfinite(r["se"]) else value

    text = (f"{trait}: {record['events']} events among {record['people']} people. Heritability {shown('h2_liability')} on the "
            f"liability scale, {shown('h2_hazards')} under proportional hazards (variance of the log hazard ratio "
            f"{shown('log_hazard_variance')})")
    if "risk_share" in record:
        text += (f". Risk share fitted from the thirds of the event times {record['risk_share']:.2f} (95% interval "
                 f"{record['risk_share_low']:.2f} to {record['risk_share_high']:.2f}), and heritability at the fitted risk share "
                 f"{record['h2_fitted']:.3f} ({record['h2_fitted_low']:.3f} to {record['h2_fitted_high']:.3f}). P values: "
                 f"proportional hazards {record['p_hazards']:.2g}, liability model {record['p_liability']:.2g}, agreement of the "
                 f"thirds {record['p_fit']:.2g}")
    else:
        text += f". Risk share: {record['note']}"
    if record["earlier_events"]["note"]:
        text += ". " + record["earlier_events"]["note"][0].upper() + record["earlier_events"]["note"][1:]
    return text + "."


# -------------------------------------------------------------------------------------------------- command line
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="summit survival", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    fit = steps.add_parser("results", help="heritability of event times, from the fits of their residual traits")
    fit.add_argument("--model", required=True, help="the model file of the pairs (summit fit survival writes OUT.pairs.model.npz)")
    fit.add_argument("--sumstats", required=True, help="the output of summit sumstats survival")
    fit.add_argument("--trait", action="append", metavar="NAME", help="event-time trait(s) (default: every one)")
    fit.add_argument("--out", required=True, help="output prefix")
    fit.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from ..core import cli as core_cli
    from ..core.model import ModelError
    from ..core.tables import TableError

    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    try:
        run(model=args.model, sumstats=args.sumstats, traits=core_cli.split_list(args.trait), out=args.out,
            argv=["survival", *argv], quiet=args.quiet)
    except (core_cli.CommandError, ModelError, TableError, FileNotFoundError) as error:
        print(f"summit survival: {error}", file=sys.stderr)
        return 2
    return 0
