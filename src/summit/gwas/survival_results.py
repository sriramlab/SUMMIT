"""Heritability of an event time on stated scales, from the residual traits of ``summit sumstats survival``.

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

The thirds of the event times give three estimates of h2 that agree at the true s. The fit is generalized least squares on the
three h_r with their jackknife covariance, h2 profiled out and held between 0 and s; Q(s) is its criterion. The tests compare
Q at the proportional-hazards point (the smallest s with h2 = s) and at s = 1 with its minimum (1 degree of freedom each),
and the minimum itself tells whether the thirds fit at any s. Its degrees of freedom are the number of thirds less the
quantities free at the fitted point: two inside the allowed range, one on an edge of it (h2 = s, or s = 1), none when the
thirds show no positive heritability.
"""
from __future__ import annotations

import argparse
import sys
from typing import Sequence

import numpy as np

from .survival import BANDS, EULER, GRID

KIND = "survival"
SCHEMA = 1
RECORD, TABLE = ".survival.json", ".results.tsv"
_VU = np.asarray(GRID, dtype=float)
KNOTS = np.r_[_VU / (_VU + EULER), 1.0]                    # the risk share at each tabulated variance, and its limit
FINE = np.unique(np.r_[np.linspace(0.0, 1.0, 2001), KNOTS])
CHI2_95 = 3.841458820694124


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


def at(curve: np.ndarray, s: float) -> float:
    return float(np.interp(s, FINE, curve))


def variance_of(s: float) -> float:
    """vg + vf at risk share s."""
    return float(EULER * s / (1.0 - s)) if s < 1.0 else float("inf")


def profile(h: np.ndarray, Vinv: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each s of FINE: the h2 that fits the thirds best, held between 0 and s, and the criterion Q."""
    c = 1.0 / A                                                 # thirds x FINE: the expected h_r is h2 c(s)
    h2 = np.einsum("kf,kl,l->f", c, Vinv, h) / np.einsum("kf,kl,lf->f", c, Vinv, c)
    h2 = np.clip(h2, 0.0, FINE)
    res = h[:, None] - h2[None] * c
    return h2, np.einsum("kf,kl,lf->f", res, Vinv, res)


def fit_thirds(h: np.ndarray, V: np.ndarray, A: np.ndarray, replicates: np.ndarray | None = None) -> dict:
    """The risk share that makes the thirds agree. h: their residual heritabilities; V: its covariance; A: thirds x FINE.
    ``replicates`` (B x thirds): the same without each jackknife block, for the fit in every replicate."""
    from scipy.stats import chi2

    Vinv = np.linalg.inv(V)
    h2, Q = profile(h, Vinv, A)
    j = int(np.argmin(Q))
    inside = FINE[Q <= Q[j] + CHI2_95]
    free = np.einsum("kf,kl,l->f", 1.0 / A, Vinv, h) / np.einsum("kf,kl,lf->f", 1.0 / A, Vinv, 1.0 / A)
    below = np.flatnonzero(free <= FINE)
    j_ph = int(below[0]) if below.size else FINE.size - 1
    # The fitted point has two free quantities inside the allowed range, one on an edge of it (proportional hazards with no
    # other difference in risk, or risk share 1) and none at the corner where both hold (a heritability of 1) or when the
    # thirds show no positive heritability, where every risk share gives the same fit. The criterion is referred to
    # chi-square with the number of thirds minus that many, and never with fewer than 1.
    edges = int(h2[j] >= FINE[j]) + int(j == FINE.size - 1)
    place = "none" if h2[j] <= 0.0 else ("inside", "edge", "corner")[edges]
    df = max(len(h) - {"inside": 2, "edge": 1, "corner": 0, "none": 0}[place], 1)
    out = {"risk_share": float(FINE[j]), "risk_share_low": float(inside.min()), "risk_share_high": float(inside.max()),
           "h2_thirds": float(h2[j]), "criterion": float(Q[j]), "p_fit": float(chi2.sf(Q[j], df)), "fit_df": int(df), "fit_point": place,
           "risk_share_hazards": float(FINE[j_ph]),
           "p_hazards": float(chi2.sf(max(Q[j_ph] - Q[j], 0.0), 1)), "p_liability": float(chi2.sf(max(Q[-1] - Q[j], 0.0), 1)),
           "criterion_hazards": float(Q[j_ph]), "criterion_liability": float(Q[-1]),
           "informative": bool(Q.max() - Q[j] > CHI2_95)}
    if replicates is not None:
        out["replicate_shares"] = np.array([FINE[int(np.argmin(profile(row, Vinv, A)[1]))] for row in replicates])
    return out


def admissible_share(s: float, h: float, A: np.ndarray) -> float:
    """The risk share s, or the next larger one of FINE at which the heritability h A(s) of the whole trait does not exceed
    it: the SNPs cannot explain more than all lasting differences in risk do."""
    if not h > 0 or h * at(A, s) <= s:
        return float(s)
    ok = np.flatnonzero((FINE >= s) & (h * A <= FINE))
    return float(FINE[ok[0]]) if ok.size else 1.0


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


UNDER_RECORDED = 0.9          # a recorded share of earlier events below this multiple of the implied one is reported


def earlier_events(record: dict) -> tuple[float, float, str]:
    """The share of people with the event before entry as recorded, as the hazards during follow-up imply it, and a note when
    the recorded share is the smaller by more than a tenth."""
    recorded = float(record.get("share_with_event_before_entry_mean", 0.0))
    implied = float(record.get("share_with_event_before_entry_from_hazards_mean", 0.0))
    note = ""
    if recorded < UNDER_RECORDED * implied:
        note = (f"{100 * recorded:.1f}% of people have the event recorded before entry, and the hazards during follow-up imply "
                f"{100 * implied:.1f}% or more: earlier events may be missing, which makes the figures on every scale too small "
                "(a rate of diagnosis that rose over the years gives the same pattern)")
    return recorded, implied, note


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
    rows, note = [], ""
    if record["events"] < 5000:
        note = f"{record['events']} events: the scale figures of a trait with fewer than about 5,000 events are imprecise"
    for k, label in enumerate(labels):
        se = float(jack(h[k], h_reps[:, k]).se[0])
        rows.append(_row(trait, "h2_residual" + label, h[k], se, p=float(2 * norm.sf(abs(h[k] / se))) if se > 0 else float("nan"),
                         note=note if k == 0 else ""))
    recorded, implied, warning = earlier_events(record)
    out = {"events": record["events"], "people": record["people"], "thirds": [n for n in names[1:]],
           "earlier_events": {"recorded": recorded, "implied_by_hazards": implied, "note": warning}}
    for k, label in enumerate(labels):
        liability, liability_reps = h[k] * A[k, -1], h_reps[:, k] * A[k, -1]
        rows.append(_row(trait, "h2_liability" + label, liability, float(jack(liability, liability_reps).se[0]),
                         note=warning if k == 0 else ""))
        point = hazards_point(h[k], A[k])
        point_reps = np.array([hazards_point(x, A[k]) for x in h_reps[:, k]])
        rows.append(_row(trait, "h2_hazards" + label, point, float(jack(point, point_reps).se[0])))
        vg = np.sign(point) * variance_of(abs(point))
        vg_reps = np.sign(point_reps) * np.array([variance_of(abs(x)) for x in point_reps])
        rows.append(_row(trait, "log_hazard_variance" + label, vg, float(jack(vg, vg_reps).se[0])))
        if k == 0:
            out.update(h2_residual=float(h[0]), h2_liability=float(liability), h2_hazards=float(point), log_hazard_variance=float(vg))
    if len(names) == 1 + len(BANDS):
        V = jack(h[1:], h_reps[:, 1:]).covariance
        fit = fit_thirds(h[1:], V, A[1:], h_reps[:, 1:])
        shares = fit.pop("replicate_shares")
        share = admissible_share(fit["risk_share"], h[0], A[0])
        if share > fit["risk_share"]:
            fit.update(risk_share_of_thirds=fit["risk_share"], risk_share=share, risk_share_high=max(fit["risk_share_high"], share))
        fitted = h[0] * at(A[0], share)
        fitted_reps = np.array([h_reps[b, 0] * at(A[0], admissible_share(shares[b], h_reps[b, 0], A[0])) for b in range(len(weights))])
        word = "" if fit["informative"] else "the thirds do not tell the risk shares apart: every value fits"
        if "risk_share_of_thirds" in fit:
            word = (word + "; " if word else "") + ("raised from the value that fits the thirds best to the heritability that it "
                                                     "gives the whole trait, which a risk share cannot be below")
        rows.append(_row(trait, "risk_share", fit["risk_share"], low=fit["risk_share_low"], high=fit["risk_share_high"], note=word))
        rows.append(_row(trait, "h2_fitted", fitted, float(jack(fitted, fitted_reps).se[0]),
                         note="at the fitted risk share; the SE includes the fit of the risk share"))
        rows.append(_row(trait, "test_hazards", fit["criterion_hazards"] - fit["criterion"], p=fit["p_hazards"],
                         note="proportional hazards with no other difference in risk, against the fitted risk share (chi-square, 1 df)"))
        rows.append(_row(trait, "test_liability", fit["criterion_liability"] - fit["criterion"], p=fit["p_liability"],
                         note="the liability-threshold model (risk share 1), against the fitted risk share (chi-square, 1 df)"))
        reason = {"inside": "", "edge": ": the fitted point is on an edge of the allowed range",
                  "corner": ": the fitted point is at the corner of the allowed range, a heritability of 1",
                  "none": ": the thirds show no positive heritability, so that no risk share is fitted to them"}[fit["fit_point"]]
        rows.append(_row(trait, "test_fit", fit["criterion"], p=fit["p_fit"],
                         note=f"whether the thirds agree at the fitted risk share (chi-square, {fit['fit_df']} df{reason})"))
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
        out.update(fit, h2_fitted=float(fitted))
    else:
        out["note"] = f"fewer than {3 * 30} events: no thirds, so the risk share is not fitted"
    return rows, out


def run(*, model: str, sumstats: str, traits=None, out: str, argv=(), quiet: bool = False) -> None:
    from ..commands.registry import route_status
    from ..core import io as core_io
    from ..core.log import RunLog
    from ..core.model import read_model
    from ..core.tables import TableError
    from .bundle import Bundle, parse_trait_spec

    log = RunLog(None, command="survival", argv=argv, quiet=quiet)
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
        return f"{r['estimate']:.{digits}f} (SE {r['se']:.{digits}f})"

    text = (f"{trait}: {record['events']} events among {record['people']} people. Heritability {shown('h2_liability')} on the "
            f"liability scale, {shown('h2_hazards')} under proportional hazards (variance of the log hazard ratio "
            f"{shown('log_hazard_variance')})")
    if "risk_share" in record:
        r = rows["risk_share"]
        text += (f". From the thirds of the event times: risk share {r['estimate']:.2f} ({r['ci_low']:.2f} to {r['ci_high']:.2f}), "
                 f"heritability {shown('h2_fitted')} there; proportional hazards P = {record['p_hazards']:.2g}, liability model "
                 f"P = {record['p_liability']:.2g}, fit of the thirds P = {record['p_fit']:.2g}")
    if record["earlier_events"]["note"]:
        text += ". " + record["earlier_events"]["note"][0].upper() + record["earlier_events"]["note"][1:]
    return text + "."


# -------------------------------------------------------------------------------------------------- command line
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="summit survival", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    fit = steps.add_parser("results", help="heritability of event times on stated scales, from the fits of their residual traits")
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
