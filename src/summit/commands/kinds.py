"""The kinds of SUMMIT files that ``summit report`` reads, registered in ``summit.core.artifacts`` in the order they are
tried: summary statistics, run records, model files, the hand-offs to other commands (polygenic-score weights, G×E
references), the fits that read as models (fit.npz, cross-quantile matrices, h2 and rg replicate dumps, G×E fits), and
files that hold data on people, which are named only to refuse them.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

from ..core.artifacts import Count, Kind, register
from ..core.io import PARTICIPANT_LEVEL, SHAREABLE


# ------------------------------------------------------------------------------------------------ summary statistics
def describe_sumstats(path: Path) -> dict:
    from ..gwas.bundle import Bundle

    bundle = Bundle(path)
    manifest = bundle.manifest
    n_variants = bundle.n_variants
    P = len(bundle.traits)
    checks, problems = [], []
    expected = {name: (P, n_variants) for name in ("beta", "se", "af", "n")}
    for family, members in bundle.families.items():
        expected.update({f"{family}_{role}": (len(members), n_variants) for role in ("z", "p", "u", "info")})
    if manifest.get("overlap"):
        expected.update({name: (P, P) for name in manifest["overlap"]["arrays"]})
    if "overlap_left" in expected:
        expected["overlap_left"] = (len(manifest["predictor"]["chromosomes"]) + 1, P, P)
    if manifest.get("relatives") and not manifest.get("predictor"):
        expected["related_c"] = (P, P)
    for name, shape in expected.items():
        file = path / f"{name}.npy"
        if not file.exists():
            problems.append(f"{name}.npy is missing")
            continue
        found = tuple(np.load(file, mmap_mode="r").shape)
        if found != shape:
            problems.append(f"{name}.npy has shape {found}, expected {shape}")
    rows = sum(1 for _ in open(path / "variants.tsv")) - 1 if (path / "variants.tsv").exists() else -1
    if rows != n_variants:
        problems.append(f"variants.tsv has {rows} rows, expected {n_variants}")
    if not problems:
        checks.append(f"{len(expected)} arrays and variants.tsv present with the expected shapes")
    traits = []
    beta = bundle.array("beta") if not problems else None
    for t, info in enumerate(manifest["traits"]):
        entry = dict(info)
        if beta is not None:
            entry["variants_with_statistics"] = int(np.isfinite(np.asarray(beta[t])).sum())
        traits.append(entry)
    firth = bundle.firth()
    names = [t["name"] for t in manifest["traits"]]
    overlaps = []
    if not problems and len(names) > 1 and bundle.overlap(names[0], names[1]) is not None:
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                c, n = bundle.overlap(names[i], names[j])
                overlaps.append({"a": names[i], "b": names[j], "c": c, "n": n})
    text_dir = path / "text"
    return {
        "path": str(path),
        "kind": "summary statistics",
        "header": {k: manifest.get(k) for k in ("summit_file", "schema", "content", "summit_version", "command",
                                                 "keywords", "status", "created")},
        "genotypes": manifest.get("genotypes"),
        "part": {k: v for k, v in bundle.part.items() if k in ("k", "n", "first_variant", "last_variant",
                                                               "variants_total")} if bundle.part else None,
        "merged_from": (manifest.get("merged_from") or {}).get("n"),
        "people_analysed": manifest.get("people_analysed"),
        "covariates": manifest.get("covariates"),
        "traits": traits,
        "made_by": manifest.get("made_by"),
        "predictor": bundle.predictor,
        "relatives": bundle.relatives,
        "factor": manifest.get("factor"),
        "linear": manifest.get("linear"),
        "logistic": manifest.get("logistic"),
        "families": {family: len(members) for family, members in bundle.families.items() if family != "logistic"},
        **({"survival": manifest["survival"]["traits"]} if (manifest.get("survival") or {}).get("traits") else {}),
        "firth_rows": int(len(firth)),
        "overlaps": overlaps,
        "text_tables": sorted(p.name for p in text_dir.iterdir()) if text_dir.is_dir() else [],
        "checks": checks,
        "problems": problems,
    }


_OVERLAPS_SHOWN = 20


def _print_sumstats(d: dict, out) -> None:
    h = d["header"]
    content = "aggregate statistics only" if h["content"] == "aggregate" else h["content"]
    words = " ".join(h.get("keywords") or [])
    print(f"{d['path']}: summary statistics (schema {h['schema']}), {content}", file=out)
    print(f"made by summit {h['summit_version']}: summit {h['command']}{' ' + words if words else ''}, {h['created']}",
          file=out)
    if h.get("status"):
        print(f"status: {h['status']}", file=out)
    g = d["genotypes"] or {}
    kind = f" ({g['format']})" if g.get("format") else ""
    if d.get("factor"):
        print(f"{g.get('variants')} variants, {d['people_analysed']} people; formed from the statistics of other traits, not from genotypes", file=out)
        for name, weights in d["factor"]["weights"].items():
            print(f"  {name} = " + " + ".join(f"{w:.3g} x {t}" for t, w in weights.items()).replace("+ -", "- "), file=out)
    else:
        print(f"genotypes{kind}: {g.get('variants')} variants; {g.get('samples_in_files')} samples in the files, "
              f"{d['people_analysed']} analyzed", file=out)
    if d.get("part"):
        p = d["part"]
        print(f"part {p['k']} of {p['n']}: variants {p['first_variant'] + 1} to {p['last_variant'] + 1} of "
              f"{p['variants_total']}; join the parts with summit sumstats --merge", file=out)
    if d.get("merged_from"):
        print(f"merged from {d['merged_from']} parts", file=out)
    covs = d["covariates"] or []
    if not d.get("factor"):
        print(f"covariates: {', '.join(covs) if covs else 'none (intercept only)'}", file=out)
    if d.get("predictor"):
        shares = [np.mean(entry["variance_explained"]) for entry in d["predictor"]["traits"].values()]
        print(f"whole-genome predictor {d['predictor']['directory']}: each chromosome is tested on the traits less what the "
              f"others predict, {100 * min(shares):.1f}% to {100 * max(shares):.1f}% of a trait's variance after covariates", file=out)
    if d.get("relatives"):
        r = d["relatives"]
        factors = (list(r["inflation"].values()) if "inflation" in r else
                   [part["inflation"] for t in d["predictor"]["traits"].values() for part in t.get("related", {}).values()])
        print(f"related people: {r['pairs']} pair(s) among {r['people']} people; the statistics are corrected for them"
              + (f" (the squares divided by {min(factors):.3f} to {max(factors):.3f})" if factors else ""), file=out)
    print("traits:", file=out)
    header = f"  {'name':<20} {'model':<9} {'N':>9} {'cases':>8} {'controls':>9} {'variants':>9}  covariates left out"
    print(header, file=out)
    for t in d["traits"]:
        cases = "" if t.get("n_cases") is None else str(t["n_cases"])
        controls = "" if t.get("n_controls") is None else str(t["n_controls"])
        left = ", ".join(t.get("dropped") or []) or "-"
        print(f"  {t['name']:<20} {t['model']:<9} {t['n']:>9} {cases:>8} {controls:>9} "
              f"{t.get('variants_with_statistics', ''):>9}  {left}", file=out)
    if (d.get("made_by") or {}).get("summit_file") == "longitudinal":
        _print_longitudinal(d["made_by"], out)
    if d["logistic"]:
        lg = d["logistic"]
        print(f"binary traits: score test; {lg['spa']}; Firth below P {lg['firth_threshold']:g} ({lg['firth']}); "
              f"{d['firth_rows']} Firth fit(s)", file=out)
    for family, count in (d.get("families") or {}).items():
        print(f"{family} model: score test for {count} trait(s)", file=out)
    if d.get("survival"):
        _print_survival(d["survival"], out)
    if d.get("overlaps"):
        shown = d["overlaps"][:_OVERLAPS_SHOWN]
        print(f"overlapping covariance of each trait pair, which summit fit uses for genetic correlation "
              f"({len(d['overlaps'])} pair(s)):", file=out)
        print(f"  {'trait 1':<20} {'trait 2':<20} {'c':>9} {'N both':>9}", file=out)
        for r in shown:
            print(f"  {r['a']:<20} {r['b']:<20} {r['c']:>9.4f} {r['n']:>9}", file=out)
        if len(d["overlaps"]) > len(shown):
            print(f"  ... {len(d['overlaps']) - len(shown)} more; --json lists every pair", file=out)
    if d["text_tables"]:
        print(f"text tables: {len(d['text_tables'])} in {d['path']}/text", file=out)
    for line in d["checks"]:
        print(f"check: {line}", file=out)
    for line in d["problems"]:
        print(f"problem: {line}", file=out)


def _print_survival(traits: dict, out) -> None:
    """The null model of each event-time trait: who was at risk, the events, and how common the event was at the events."""
    from ..gwas.survival import earlier_events

    print("event times (the linear statistics of each trait and of the thirds of its event times are those of the residual of "
          "its null Cox model; summit fit survival converts their heritability):", file=out)
    print(f"  {'trait':<20} {'at risk':>9} {'events':>8} {'earlier events':>15} {'recorded':>9} {'expected':>9} {'by the event':>13} "
          f"{'hazards':>8}  thirds of the event times", file=out)
    notes = []
    for name, t in traits.items():
        cuts = [x["window"][1] for x in t["thirds"][:-1] if x.get("window")]
        thirds = ("cut at " + " and ".join(f"{c:.4g}" for c in cuts) if cuts else "three") if t["thirds"] else "none"
        recorded, implied, note = earlier_events(t)
        if note:
            notes.append(f"{name}: {note}")
        print(f"  {name:<20} {t['people_at_risk']:>9} {t['events']:>8} {t['events_before_entry']:>15} {100 * recorded:>8.1f}% "
              f"{100 * implied:>8.1f}% {100 * t['share_with_event_at_events_mean']:>12.1f}% "
              f"{t['strata'] * t.get('risk_groups', 1):>8}  {thirds}", file=out)
    print("recorded: share of people with the event before entry. expected: the smallest such share that agrees with the hazards "
          "during follow-up. by the event: share of people with the same covariates who have the event by the time of a person's "
          "event, on average. hazards: number of baseline hazards of the null model", file=out)
    for note in notes:
        print(f"check: {note}", file=out)


def _survival_counts(traits: dict) -> list[Count]:
    rows = []
    for name, t in (traits or {}).items():
        rows += [Count(f"{name}: events", int(t["events"])), Count(f"{name}: people at risk", int(t["people_at_risk"]))]
        if t["events_before_entry"]:
            rows.append(Count(f"{name}: events before entry", int(t["events_before_entry"])))
        if t.get("never_at_risk_without_event"):
            rows.append(Count(f"{name}: people never at risk without an event", int(t["never_at_risk_without_event"])))
        rows += [Count(f"{x['name']}: events", int(x["events"])) for x in t["thirds"]]
    return rows


def _fitted_survival_counts(d: dict) -> list[Count]:
    rows = []
    for name, t in d["traits"].items():
        rows += [Count(f"{name}: events", int(t["events"])), Count(f"{name}: people", int(t["people"]))]
        if t["events_before_entry"]:
            rows.append(Count(f"{name}: events before entry", int(t["events_before_entry"])))
        rows += [Count(f"{third}: events", int(x["events"])) for third, x in t["thirds"].items()]
    return rows


def _describe_survival(path: Path) -> dict:
    return {"path": str(path), "kind": "event-time heritability", **json.loads(path.read_text())}


def _show_survival(d: dict, out) -> int:
    print(f"{d['path']}: heritability of event times, made by summit {d['summit_version']}, {d['created']}", file=out)
    if d.get("status"):
        print(f"status: {d['status']}", file=out)
    print(f"made from {d['made_from']}", file=out)
    print(f"  {'trait':<20} {'events':>8} {'liability':>10} {'hazards':>9} {'log HR var':>11} {'risk share':>22} "
          f"{'h2 at the risk share':>26} {'P hazards':>10} {'P liability':>12}", file=out)
    for name, t in d["traits"].items():
        line = f"  {name:<20} {t['events']:>8} {t['h2_liability']:>10.4f} {t['h2_hazards']:>9.4f} {t['log_hazard_variance']:>11.4f} "
        if "risk_share" in t:
            share = f"{t['risk_share']:.2f} ({t['risk_share_low']:.2f} to {t['risk_share_high']:.2f})"
            there = f"{t['h2_fitted']:.4f} ({t['h2_fitted_low']:.4f} to {t['h2_fitted_high']:.4f})"
            line += f"{share:>22} {there:>26} {t['p_hazards']:>10.2g} {t['p_liability']:>12.2g}"
        else:
            line += f"{'not fitted':>22}"
        print(line, file=out)
    print("liability: heritability if lasting differences in risk decide the event time (risk share 1). hazards: if hazards are "
          "proportional and people differ in risk only through the SNPs. risk share: fitted from the thirds of the event times, "
          "with 95% intervals. The table OUT.results.tsv has every estimate with its uncertainty.", file=out)
    return 0


def _print_longitudinal(record: dict, out) -> None:
    """What summit longitudinal phenotypes estimated from the readings of each trait."""
    print(f"readings over {record['time']} (SD between people at one time, and in the change per unit of {record['time']} over "
          "the mean follow-up, without the noise of a reading):", file=out)
    print(f"  {'trait':<20} {'people':>9} {'2+ times':>9} {'readings':>10} {'follow-up':>10} {'SD level':>10} "
          f"{'SD change':>10}", file=out)
    for name, t in record["traits"].items():
        print(f"  {name:<20} {t['people']:>9} {t['people_with_change']:>9} {t['readings']:>10} {t['follow_up_mean']:>10.4g} "
              f"{t['true_variance']['level'] ** 0.5:>10.4g} {t['true_variance']['change'] ** 0.5:>10.4g}", file=out)


def _show_longitudinal(d: dict, out) -> int:
    print(f"{d['path']}: phenotypes of level and change from repeated readings, made by summit {d['summit_version']}, "
          f"{d['created']}", file=out)
    _print_longitudinal(d, out)
    unsettled = [name for name, t in d["traits"].items() if not t["converged"]]
    if unsettled:
        print(f"problem: the covariance of the readings had not converged for {', '.join(unsettled)}", file=out)
    return 1 if unsettled else 0


def _show_sumstats(d: dict, out) -> int:
    _print_sumstats(d, out)
    return 1 if d["problems"] else 0


def _sumstats_counts(d: dict) -> list[Count]:
    rows = []
    if isinstance(d.get("people_analysed"), int):
        rows.append(Count("people analyzed", d["people_analysed"]))
    for t in d["traits"]:
        for key, label in (("n", "people"), ("n_cases", "cases"), ("n_controls", "controls")):
            if isinstance(t.get(key), int):
                rows.append(Count(f"{t['name']}: {label}", t[key]))
    for r in d.get("overlaps") or []:
        if r.get("n") is not None:
            rows.append(Count(f"{r['a']} and {r['b']}: people in both", int(r["n"])))
    return rows + _record_counts(d.get("made_by") or {}) + _survival_counts(d.get("survival"))


def _record_counts(record: dict) -> list[Count]:
    """The counts of people that a step's record names (its header's ``counts``)."""
    return [Count(label, int(n)) for label, n in (record.get("counts") or {}).items()]


def _sumstats_rare(path: Path, minimum: int) -> list[Count]:
    """Per trait, the number of variants whose minor-allele count 2 N min(af, 1 - af) is from 1 to below minimum."""
    from ..gwas.bundle import Bundle

    bundle = Bundle(path)
    af = np.load(path / "af.npy", mmap_mode="r")
    n = np.load(path / "n.npy", mmap_mode="r")
    rows = []
    for t, name in enumerate(bundle.traits):
        count = 0
        for start in range(0, af.shape[1], 1 << 20):
            a = np.asarray(af[t, start:start + (1 << 20)], dtype=np.float64)
            m = np.asarray(n[t, start:start + (1 << 20)], dtype=np.float64)
            with np.errstate(invalid="ignore"):
                mac = np.rint(2.0 * m * np.minimum(a, 1.0 - a))
                count += int(np.sum((mac >= 1) & (mac < minimum)))
        rows.append(Count(f"{name}: variants with a minor-allele count from 1 to below {minimum}", count,
                          flag=count > 0))
    return rows


def _sumstats_content(d: dict) -> str:
    return d["header"].get("content") or "undeclared"


def _is_bundle(path: Path) -> bool:
    from ..gwas.bundle import is_bundle

    return is_bundle(path)


# ------------------------------------------------------------------------------------------------ genes
def _is_genes(path: Path) -> bool:
    from ..genes.store import KIND

    try:
        return path.is_dir() and json.loads((path / "manifest.json").read_text()).get("summit_file") == KIND
    except (OSError, ValueError):
        return False


def _is_loco(path: Path) -> bool:
    from ..core.loco import KIND

    try:
        return path.is_dir() and json.loads((path / "manifest.json").read_text()).get("summit_file") == KIND
    except (OSError, ValueError):
        return False


def _describe_loco(path: Path) -> dict:
    from ..core.loco import LocoStore

    m = LocoStore(path).manifest
    return {"path": str(path), "kind": "predictors by chromosome", "header": {
        k: m.get(k) for k in ("content", "summit_version", "command", "created")},
        **{k: m.get(k) for k in ("people", "variants", "covariates", "chromosomes", "traits", "passes", "method", "relatives")}}


def _show_loco(d: dict, out) -> int:
    h = d["header"]
    print(f"{d['path']}: predictors by chromosome, {h['content']} (keep it with the data)", file=out)
    print(f"made by summit {h['summit_version']}: summit {h['command']}, {h['created']}", file=out)
    print(f"{d['people']} people, {d['variants']} variants of {len(d['chromosomes'])} chromosome(s), {d['passes']} pass(es)", file=out)
    if d.get("relatives"):
        print(f"no one's values use the traits of the person's relatives: {d['relatives']['pairs']} pair(s) among "
              f"{d['relatives']['people']} people", file=out)
    print(f"  {'trait':<24} {'people':>9} {'heritability':>13} {'predicted':>10}", file=out)
    for t in d["traits"]:
        print(f"  {t['name']:<24} {t['people']:>9} {t['heritability']:>13.3f} {100 * t['explained']:>9.2f}%", file=out)
    print("  predicted: share of the trait's variance after its covariates that the variants predict without the person's own value",
          file=out)
    return 0


_GENES_SHOWN = 10


def _describe_genes(path: Path) -> dict:
    from ..genes.store import GeneStore

    store = GeneStore(path)
    m, sets = store.manifest, store.sets
    problems = []
    for name in ("beta", "se", "pair_products", "burden_p", "skat_p", "variants_p"):
        found = tuple(store.array(name).shape) if (path / f"{name}.npy").exists() else None
        if found != (len(store.traits), len(sets)):
            problems.append(f"{name}.npy has shape {found}, expected {(len(store.traits), len(sets))}")
    top = {}
    for trait in store.traits if not problems else ():
        frame = store.frame(trait).dropna(subset=["P_BURDEN"])
        best = frame.loc[frame.groupby(["GENE", "CHR"], sort=False)["P_BURDEN"].idxmin()]
        best = best.sort_values("P_GENE", kind="stable").head(_GENES_SHOWN)
        top[trait] = json.loads(best.to_json(orient="records", double_precision=15))
    summary = [dict(mask=mask, max_af=limit, sets=int(len(g)), variants=int(g["VARIANTS"].sum()), alleles=int(g["ALLELES"].sum()))
               for (mask, limit), g in sets.groupby(["MASK", "MAX_AF"], sort=False)]
    return {"path": str(path), "kind": "rare variants by gene",
            "header": {k: m.get(k) for k in ("content", "summit_version", "command", "keywords", "status", "created")},
            "people_analysed": m["people_analysed"], "covariates": m["covariates"], "masks": m["masks"], "genes": m["genes"],
            "sets": summary, "traits": m["traits"], "top": top, "problems": problems}


def _show_genes(d: dict, out) -> int:
    h = d["header"]
    print(f"{d['path']}: rare variants by gene, {'aggregate statistics only' if h['content'] == 'aggregate' else h['content']}",
          file=out)
    print(f"made by summit {h['summit_version']}: summit {h['command']} {' '.join(h['keywords'])}, {h['created']}", file=out)
    print(f"{d['people_analysed']} people, {d['genes']} genes, {len(d['traits'])} trait(s)", file=out)
    print(f"  {'mask':<20} {'max AF':>8} {'genes':>7} {'variants':>9} {'minor alleles':>14}  classes", file=out)
    for r in d["sets"]:
        print(f"  {r['mask']:<20} {r['max_af']:>8g} {r['sets']:>7} {r['variants']:>9} {r['alleles']:>14}  "
              f"{', '.join(d['masks'][r['mask']])}", file=out)
    number = lambda x, form: "NA" if x is None else format(x, form)
    for trait, rows in d["top"].items():
        print(f"{trait}: genes with the smallest P over all tests, each with its set of the smallest burden P", file=out)
        print(f"  {'gene':<18} {'P gene':>9} {'mask':<16} {'max AF':>7} {'alleles':>8} {'BETA':>9} {'SE':>8} {'P burden':>9} "
              f"{'P SKAT':>9} {'BETA2_PAIRS':>12} {'SE':>8}", file=out)
        for r in rows:
            print(f"  {r['GENE']:<18} {number(r['P_GENE'], '.2g'):>9} {r['MASK']:<16} {r['MAX_AF']:>7g} {r['ALLELES']:>8} "
                  f"{number(r['BETA'], '.4g'):>9} {number(r['SE'], '.3g'):>8} {number(r['P_BURDEN'], '.2g'):>9} "
                  f"{number(r['P_SKAT'], '.2g'):>9} {number(r['BETA2_PAIRS'], '.4g'):>12} {number(r['SE_PAIRS'], '.3g'):>8}",
                  file=out)
    for line in d["problems"]:
        print(f"problem: {line}", file=out)
    return 1 if d["problems"] else 0


def _genes_counts(d: dict) -> list[Count]:
    return _sumstats_counts({**d, "overlaps": []})


def _genes_rare(path: Path, minimum: int) -> list[Count]:
    """The sets with fewer than `minimum` minor alleles, or carriers, among the people analysed."""
    from ..genes.store import GeneStore

    sets = GeneStore(path).sets
    return [Count(f"sets of variants with fewer than {minimum} {name}", int((sets[column] < minimum).sum()),
                  flag=bool((sets[column] < minimum).any()))
            for name, column in (("minor alleles", "ALLELES"), ("carriers", "CARRIERS"))]


# ------------------------------------------------------------------------------------------------ run records
def _describe_run_record(path: Path) -> dict:
    record = json.loads(path.read_text())
    return {"path": str(path), "kind": "run record", "record": record}


def _show_run_record(d: dict, out) -> int:
    record = d["record"]
    keys = ("command", "keywords", "step", "status", "status_note", "summit_version", "created", "seconds",
            "output_content", "units", "index")
    for key in keys:
        if record.get(key) not in (None, [], ""):
            print(f"{key:<15} {record[key]}", file=out)
    for i, line in enumerate(record.get("engine", []), 1):
        print(f"engine {i:<8} {line}", file=out)
    return 0


# ------------------------------------------------------------------------------------------------ GWAS parts
def _is_gwas_parts(path: Path) -> bool:
    """A prefix whose GWAS ran in parts (summit sumstats --part K/N --out PREFIX) and has no merged output yet."""
    from ..gwas import parts
    from ..gwas.bundle import is_bundle

    if path.exists() or is_bundle(Path(str(path) + ".sumstats")):
        return False
    return bool(parts.find_parts(path))


def _describe_gwas_parts(path: Path) -> dict:
    from ..gwas import parts

    return {"path": str(path), "kind": "GWAS parts", "splits": parts.completeness(path)}


def _show_gwas_parts(d: dict, out) -> int:
    complete = True
    for n, state in d["splits"].items():
        print(f"{d['path']}: parts of summit sumstats --part K/{n}", file=out)
        for word in ["done"] + sorted(w for w in state if w not in ("done", "missing")) + ["missing"]:
            ks = state.get(word, [])
            shown = ", ".join(str(k) for k in ks[:20]) + (" ..." if len(ks) > 20 else "")
            print(f"  {word:<14} {len(ks):>5}{'  K = ' + shown if ks else ''}", file=out)
        complete = complete and len(state.get("done", [])) == n
    if complete and len(d["splits"]) == 1:
        print(f"every part is done; join them with summit sumstats --merge --out {d['path']}", file=out)
        return 0
    return 1


# ------------------------------------------------------------------------------------------------ units
def _units_dir(path: Path) -> Path | None:
    from .units import INDEX_NAME

    if path.is_dir():
        return path
    if path.is_file() and INDEX_NAME.fullmatch(path.name):
        return path.parent
    return None


def _units_indices(directory: Path) -> list[tuple[Path, dict]]:
    from .units import index_files

    found = []
    for name in index_files(str(directory)):
        try:
            index = json.loads(Path(name).read_text())
        except (OSError, ValueError):
            continue
        if isinstance(index, dict) and index.get("summit_file") == "units":
            found.append((Path(name), index))
    return found


def _is_units(path: Path) -> bool:
    directory = _units_dir(path)
    return directory is not None and bool(_units_indices(directory))


def _table_units(data: bytes) -> list[str] | None:
    import csv

    lines = [line for line in data.decode("utf-8", errors="replace").splitlines() if line.strip()]
    rows = list(csv.reader(lines, delimiter="\t"))
    if not rows or "unit" not in [h.strip() for h in rows[0]]:
        return None
    column = [h.strip() for h in rows[0]].index("unit")
    return [r[column].strip() for r in rows[1:] if len(r) > column]


def _describe_units(path: Path) -> dict:
    import hashlib

    from .units import latest_entries, unit_state

    directory = _units_dir(path)
    indices = _units_indices(directory)
    last = indices[-1][1]
    table, note, names = last.get("table"), None, None
    try:
        data = Path(table).read_bytes()
    except (OSError, TypeError):
        note = "the units table is no longer where it was run from; units are those the indices list"
    else:
        if hashlib.sha256(data).hexdigest() == last.get("table_sha256"):
            names = _table_units(data)
        else:
            note = "the units table has changed since the units ran; units are those the indices list"
    latest = latest_entries(index for _, index in indices)
    if names is None:
        names = list(latest)
    entries = [unit_state(str(directory), unit, latest.get(unit)) for unit in names]
    states: dict[str, list] = {}
    for e in entries:
        states.setdefault(e["status"], []).append({"unit": e["unit"], "message": e["message"]})
    collected = [str(directory) + pattern.replace("{out}", "") for pattern in last.get("results") or []]
    return {"path": str(directory), "kind": "units", "command": last.get("command"),
            "keywords": last.get("keywords") or [], "step": last.get("step"), "table": table, "note": note,
            "indices": [p.name for p, _ in indices], "units": len(entries), "states": states,
            "results": [r for r in collected if Path(r).is_file()]}


def _show_units(d: dict, out) -> int:
    words = " ".join(["summit", d["command"] or "?", *d["keywords"]]) + (f" --step {d['step']}" if d["step"] else "")
    print(f"{d['path']}: {d['units']} unit(s) of {words} (--each {d['table']})", file=out)
    print(f"indices: {', '.join(d['indices'])}", file=out)
    if d["note"]:
        print(f"note: {d['note']}", file=out)
    for word in ("done", "failed", "missing"):
        rows = d["states"].get(word, [])
        print(f"  {word:<8} {len(rows):>6}", file=out)
    for word in ("failed", "missing"):
        rows = d["states"].get(word, [])
        for r in rows[:20]:
            print(f"  {word} {r['unit']}: {r['message']}", file=out)
        if len(rows) > 20:
            print(f"  ... {len(rows) - 20} more {word}; --json lists every unit", file=out)
    for r in d["results"]:
        print(f"results: {r}", file=out)
    complete = len(d["states"].get("done", [])) == d["units"]
    if not complete:
        print("run the same command again to run the units not done (with --part K/N, the parts holding them), "
              "then --merge", file=out)
    return 0 if complete else 1


# ------------------------------------------------------------------------------------------------ models
def _model_kind(name: str, label: str, detect, load, *, resolve=None, read_as: str | None = None) -> Kind:
    from ..core import model as core_model

    def describe(path: Path) -> dict:
        return core_model.describe(load(path), path=str(path), read_as=read_as)

    def counts(d: dict) -> list[Count]:
        return [Count(k, int(v)) for k, v in (d.get("counts") or {}).items()]

    return Kind(name=name, label=label, detect=detect, describe=describe, show=core_model.show, counts=counts,
                model=load, resolve=resolve)


def _first_line(path: Path) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.readline(4096)
    except (OSError, UnicodeDecodeError):
        return ""


def _npz_keys(path: Path) -> set:
    if not (path.is_file() and path.suffix == ".npz"):
        return set()
    try:
        with np.load(path, allow_pickle=False) as archive:
            return set(archive.files)
    except Exception:
        return set()


def _is_h2_dump(path: Path) -> bool:
    return path.is_file() and path.name.endswith(".jack") and _first_line(path).startswith("# replicate\tsigma_g_")


def _is_rg_dump(path: Path) -> bool:
    return path.is_file() and path.name.endswith(".jack") and _first_line(path).startswith("# replicate\tintercept_c")


def _is_matrix_file(path: Path) -> bool:
    keys = _npz_keys(path)
    return {"names", "comps", "G", "Gr", "cov", "se_summit", "n_snps"} <= keys and "header" not in keys


def _is_gxe_fit_json(path: Path) -> bool:
    if not (path.is_file() and path.name.endswith(".gxe.fit.json")):
        return False
    try:
        return json.loads(path.read_text()).get("kind") == "summit.gxe.fit"
    except (OSError, ValueError, AttributeError):
        return False


def _load_fit_file(path: Path):
    from ..context.model import model_from_fit_file

    return model_from_fit_file(path)


def _load_matrix(path: Path):
    from ..quantile.matrix import model_from_matrix_file

    return model_from_matrix_file(path)


def _load_h2(path: Path):
    from ..inference.model_file import h2_model

    return h2_model(path)


def _load_rg(path: Path):
    from ..inference.model_file import rg_model

    return rg_model(path)


def _load_gxe_fit(path: Path):
    from ..inference.model_file import model_from_gxe_fit_json

    return model_from_gxe_fit_json(path)


def _is_fit_file(path: Path) -> bool:
    from ..context.model import is_fit_file

    return is_fit_file(path)


def _load_model(path: Path):
    from ..core.model import read_model

    return read_model(path)


def _is_model(path: Path) -> bool:
    from ..core.model import is_model

    return is_model(path)


# ------------------------------------------------------------------------------------------------ hand-offs
def _pgs_manifest(path: Path) -> dict:
    try:
        complete = json.loads((path / "COMPLETE.json").read_text())
    except (OSError, ValueError):
        return {}
    return complete if isinstance(complete, dict) else {}


def _is_pgs(path: Path) -> bool:
    return path.is_dir() and (path / "COMPLETE.json").is_file() and \
        _pgs_manifest(path).get("kind") == "summit.prediction.models"


def _describe_pgs(path: Path) -> dict:
    """The number of people and traits of polygenic-score weights, from their manifest (for a release check)."""
    try:
        manifest = json.loads((path / "manifest.json").read_text())
    except (OSError, ValueError):
        manifest = None
    if not isinstance(manifest, dict):
        manifest = {}
    plan = (manifest.get("run_report") or {}).get("plan") or {}
    return {"path": str(path), "kind": "polygenic-score weights", "union_samples": plan.get("union_samples"),
            "traits": len(manifest.get("traits") or []), "engine": ["pgs", "inspect", str(path)]}


def _pgs_counts(d: dict) -> list[Count]:
    n = d.get("union_samples")
    return [Count("people in the fit (all traits)", int(n))] if isinstance(n, int) else []


def _is_gxe_reference(path: Path) -> bool:
    return "generalized-gxe-variant-ldscore" in path.name and (path.is_file() or not path.exists())


def _describe_gxe_reference(path: Path) -> dict:
    """The manifest of a G×E reference: its publication mode and number of people (never its arrays)."""
    with np.load(path, allow_pickle=False) as archive:
        manifest = json.loads(str(archive["manifest_json"].item()))
    build = manifest.get("reference_build") or {}
    return {"path": str(path), "kind": "G×E reference", "publication_mode": manifest.get("publication_mode"),
            "samples": ((manifest.get("axes") or {}).get("samples") or {}).get("count"),
            "probes": (manifest.get("randomization") or {}).get("probe_count"),
            "target_precision": build.get("target_precision", "fp64"),
            "engine": ["reference", "inspect", str(path)]}


def _gxe_reference_content(d: dict) -> str:
    return PARTICIPANT_LEVEL if d.get("publication_mode") == "composable" else SHAREABLE


def _gxe_reference_counts(d: dict) -> list[Count]:
    n = d.get("samples")
    return [Count("people in the reference", int(n))] if isinstance(n, int) else []


def _gxe_reference_rare(path: Path, minimum: int) -> list[Count]:
    """The variants whose minor-allele count is from 1 to below minimum. The reference stores each variant's mean allele
    count, so a variant with missing calls has at most the count found here."""
    with np.load(path, allow_pickle=False) as archive:
        if "affine_mean" not in archive:                        # an older file, or one without values for single variants
            held = [name for name in ("directional_ldscores", "variant_layer_ldscores") if name in archive]
            return [Count("variants whose allele counts the file does not hold", len(archive[held[0]]), flag=True)] if held else []
        mean = archive["affine_mean"].astype(np.float64)
        people = json.loads(str(archive["manifest_json"].item()))["axes"]["samples"]["count"]
    mac = np.rint(people * np.minimum(mean, 2.0 - mean))
    count = int(np.sum((mac >= 1) & (mac < minimum)))
    return [Count(f"variants with a minor-allele count from 1 to below {minimum}", count, flag=count > 0)]


def _show_by_engine(d: dict, out) -> int:
    from .translate import run_engine

    return run_engine(d["engine"])


# ------------------------------------------------------------------------------------------------ epistasis directions
FROZEN_DIRECTION = "summit.epistasis.frozen_direction"
# Fields that list people one by one; a direction file holding any of them is participant-level (version 1 files
# list a hash of each training person).
DIRECTION_PER_PERSON_FIELDS = ("training_samples",)


def _is_direction(path: Path) -> bool:
    """A frozen interaction direction of summit epistasis train-direction (direction.json), by its kind near the
    start of the file."""
    if not (path.is_file() and path.name.endswith(".json")):
        return False
    with open(path, "rb") as handle:
        return FROZEN_DIRECTION.encode() in handle.read(4096)


def _describe_direction(path: Path) -> dict:
    record = json.loads(path.read_text())
    if not isinstance(record, dict) or record.get("kind") != FROZEN_DIRECTION:
        raise ValueError("not a frozen interaction direction")
    per_person = [k for k in DIRECTION_PER_PERSON_FIELDS if k in record]
    n = record.get("training_sample_count")
    if n is None and isinstance(record.get("training_samples"), list):
        n = len(record["training_samples"])
    models = path.parent / str(record.get("models", "models"))
    return {"path": str(path), "kind": "frozen interaction direction", "schema_version": record.get("schema_version"),
            "declared_content": record.get("content"), "per_person_fields": per_person, "training_people": n,
            "training_target": record.get("training_target"), "phenotype_column": record.get("phenotype_column"),
            "models": str(models), "training_samples_file": record.get("training_samples_file")}


def _direction_content(d: dict) -> str:
    if d["per_person_fields"]:
        return PARTICIPANT_LEVEL
    return SHAREABLE if d["declared_content"] == SHAREABLE else "undeclared"


def _direction_counts(d: dict) -> list[Count]:
    n = d.get("training_people")
    return [Count("people in the training set", int(n))] if isinstance(n, int) else []


def _show_direction(d: dict, out) -> int:
    print(f"{d['path']}: frozen interaction direction (summit epistasis train-direction), "
          f"version {d['schema_version']}", file=out)
    for key, label in (("training_target", "target"), ("phenotype_column", "phenotype"),
                       ("training_people", "training people")):
        if d.get(key) is not None:
            print(f"  {label:<17} {d[key]}", file=out)
    if d["per_person_fields"]:
        print(f"  it lists people one by one ({', '.join(d['per_person_fields'])}): participant-level; train again "
              "to write a shareable direction", file=out)
    else:
        print(f"  weights           {d['models']} (check it too before sharing)", file=out)
        if d.get("training_samples_file"):
            print(f"  list of people    {d['training_samples_file']}, participant-level: it stays with the data",
                  file=out)
    return 0


# ------------------------------------------------------------------------------------------------ people
# Files with one row per person: named only so that a release check refuses them; never opened. The first is written by
# summit sumstats quantile and summit sumstats longitudinal. The last three are summit epistasis outputs: the training
# people of a direction (plain IDs) and per-person arrays of cohort references and of the conditional training covariance.
PARTICIPANT_SUFFIXES = (".pheno.tsv", ".fam", ".psam", ".sample", ".bed", ".pgen", ".bgen", ".sscore", ".profile",
                        ".eigenvec", ".king.cutoff.in.id", ".king.cutoff.out.id", "training_samples.tsv",
                        "cohort-reference.npz", "training-covariance.npz")


def _is_participant_file(path: Path) -> bool:
    name = path.name
    for suffix in (".gz", ".zst"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    if not (path.is_file() and name.endswith(PARTICIPANT_SUFFIXES)):
        return False
    if name.endswith(".bed"):                       # PLINK genotypes, not a BED file of genomic regions
        with open(path, "rb") as handle:
            return handle.read(3) == b"\x6c\x1b\x01"
    return True


def _describe_participant_file(path: Path) -> dict:
    return {"path": str(path), "kind": "participant-level file"}


def _show_participant_file(d: dict, out) -> int:
    print(f"summit report: error: {d['path']} holds data on people (by its name); summit report reads SUMMIT outputs "
          "and does not open it", file=sys.stderr)
    return 2


def _participant(d: dict) -> str:
    return PARTICIPANT_LEVEL


# ------------------------------------------------------------------------------------------------ regions
def _is_json_file(suffix: str, kind: str):
    def detect(path: Path) -> bool:
        if not (path.name.endswith(suffix) and path.is_file()):
            return False
        try:
            return json.loads(path.read_text()).get("summit_file") == kind
        except (ValueError, AttributeError):
            return False
    return detect


def _describe_region_file(path: Path) -> dict:
    return {"path": str(path), "kind": "region", **json.loads(path.read_text())}


def _describe_longitudinal(path: Path) -> dict:
    return {"path": str(path), "kind": "longitudinal phenotypes", **json.loads(path.read_text())}


def _show_ldmatrix(d: dict, out) -> int:
    print(f"{d['path']}: LD matrix of {d['region']}, {d['n_snps']} variants, {d['people']} people", file=out)
    print(f"made by summit {d['summit_version']}, {d['created']}; {d['covariate_columns']} covariate columns including the "
          "intercept", file=out)
    print(f"traits: {', '.join(d['traits']) or 'none'}", file=out)
    for why, count in d["variants_left_out"].items():
        print(f"left out: {count} variant(s), {why}", file=out)
    return 0


def _show_finemap(d: dict, out) -> int:
    print(f"{d['path']}: fine-mapping of {d['ld']}, made by summit {d['summit_version']}, {d['created']}", file=out)
    for t in d["traits"]:
        print(f"{t['trait']}: {t['variants']} variants, {t['people']} people, {t['model']}; {t['effects']} effect(s) with "
              f"evidence, residual variance {t['residual_variance']:.3f}", file=out)
        if "background_scale" in t:
            print(f"  background {t['background_scale']:.2f} times the genome-wide prediction; {t['sets_without_background']} "
                  "credible set(s) without it", file=out)
        if "why_one_effect" in t:
            print(f"  one effect only, because {t['why_one_effect']}", file=out)
    return 0 if all(t["converged"] for t in d["traits"]) else 1


def _describe_ldregions(path: Path) -> dict:
    d = {"path": str(path), "kind": "region", **json.loads((path / "manifest.json").read_text())}
    d["written"] = sum(1 for _ in path.glob("region-*.npz"))
    return d


def _show_ldregions(d: dict, out) -> int:
    print(f"{d['path']}: LD of {len(d['regions'])} regions, {d['people']} people", file=out)
    print(f"made by summit {d['summit_version']}, {d['created']}; {d['covariate_columns']} covariate columns including the "
          "intercept", file=out)
    if d["written"] < len(d["regions"]):
        print(f"{len(d['regions']) - d['written']} region(s) are not written yet", file=out)
        return 1
    return 0


def _ldregions_rare(path: Path, minimum: int) -> list[Count]:
    """The variants of all regions with a minor-allele count from 1 to below the minimum."""
    import numpy as np

    count = 0
    for file in path.glob("region-*.npz"):
        with np.load(file) as stored:
            count += int(((stored["mac"] >= 1) & (stored["mac"] < minimum)).sum())
    return [Count(f"variants with a minor-allele count from 1 to below {minimum}", count, flag=count > 0)]


def _show_local(d: dict, out) -> int:
    print(f"{d['path']}: local heritability and genetic correlation in {d['regions']} regions, made by summit {d['summit_version']}, "
          f"{d['created']}", file=out)
    print(f"LD of {d['people']} people{' (not those of the statistics)' if d['reference_ld'] else ''}: {d['ld']}", file=out)
    for t, (name, total) in enumerate(d["total_h2"].items()):
        print(f"{name}: {d['traits'][t]['people']} people, heritability of all regions {total:.3f}, noise {d['noise'][t][t]:.3f}", file=out)
    for pair in d["totals"]:
        if pair["correlation"] is not None:
            print(f"{pair['traits'][0]}, {pair['traits'][1]}: genetic correlation over all regions {pair['correlation']:.3f}", file=out)
    return 0


def _ldmatrix_counts(d: dict) -> list[Count]:
    counts = [Count("people", d["people"])]
    for trait, cases in d.get("cases", {}).items():
        counts += [Count(f"{trait} cases", cases), Count(f"{trait} controls", d["people"] - cases)]
    return counts


def _region_rare(suffix: str):
    """The variants with a minor-allele count from 1 to below the minimum in the table PREFIX + suffix beside a file."""
    def rare(path: Path, minimum: int) -> list[Count]:
        import pandas as pd

        table = str(path).rsplit(".", 2)[0] + suffix
        mac = pd.read_csv(table, sep="\t", usecols=["SNP", "MAC"]).drop_duplicates("SNP").MAC
        count = int(((mac >= 1) & (mac < minimum)).sum())
        return [Count(f"variants with a minor-allele count from 1 to below {minimum}", count, flag=count > 0)]
    return rare


# ------------------------------------------------------------------------------------------------ registry
def _after(suffix: str):
    """The output of a command from its --out: the prefix with the suffix."""
    return lambda prefix: Path(str(prefix) + suffix)


def _register() -> None:
    register(Kind("sumstats", "summit sumstats output (PREFIX.sumstats)", _is_bundle, describe_sumstats,
                  _show_sumstats, content=_sumstats_content, counts=_sumstats_counts, rare=_sumstats_rare,
                  resolve=_after(".sumstats")))
    register(Kind("genes", "summit sumstats genes output (PREFIX.genes)", _is_genes, _describe_genes, _show_genes,
                  content=_sumstats_content, counts=_genes_counts, rare=_genes_rare, resolve=_after(".genes")))
    register(Kind("loco", "predictors by chromosome (PREFIX.loco)", _is_loco, _describe_loco, _show_loco,
                  content=_participant, resolve=_after(".loco")))
    register(Kind("gwas-parts", "the PREFIX of a GWAS run in parts (summit sumstats --part K/N)", _is_gwas_parts,
                  _describe_gwas_parts, _show_gwas_parts))
    register(Kind("run", "run record (OUT.run.json)", lambda p: p.name.endswith(".run.json") and p.is_file(),
                  _describe_run_record, _show_run_record))
    register(_model_kind("model", "model file (OUT.model.npz)", _is_model, _load_model, resolve=_after(".model.npz")))
    register(Kind("units", "a directory of units (summit COMMAND --each TABLE --out DIR)", _is_units, _describe_units,
                  _show_units))
    register(Kind("pgs", "polygenic-score weights", _is_pgs, _describe_pgs, _show_by_engine, counts=_pgs_counts,
                  engine=lambda p: ["pgs", "inspect", str(p)]))
    register(Kind("gxe-reference", "G×E reference", _is_gxe_reference, _describe_gxe_reference, _show_by_engine,
                  content=_gxe_reference_content, counts=_gxe_reference_counts, rare=_gxe_reference_rare,
                  engine=lambda p: ["reference", "inspect", str(p)]))
    register(_model_kind("gxe-fit-npz", "SUMMIT-GxE fit.npz", _is_fit_file, _load_fit_file,
                         read_as="a SUMMIT-GxE fit.npz"))
    register(_model_kind("quantile-matrix", "cross-quantile matrix (OUT.gmat.npz)", _is_matrix_file, _load_matrix,
                         read_as="a cross-quantile matrix", resolve=_after(".gmat.npz")))
    register(_model_kind("h2-dump", "h2 replicate dump (OUT.TRAIT.jack)", _is_h2_dump, _load_h2,
                         read_as="an h2 replicate dump"))
    register(_model_kind("rg-dump", "rg replicate dump (OUT.rg.jack)", _is_rg_dump, _load_rg,
                         read_as="an rg replicate dump", resolve=_after(".rg.jack")))
    register(_model_kind("gxe-fit", "G×E fit (OUT.gxe.fit.json)", _is_gxe_fit_json, _load_gxe_fit,
                         read_as="a G×E fit", resolve=_after(".gxe.fit.json")))
    register(Kind("ldmatrix", "LD matrix of a region (OUT.matrix.json)", _is_json_file(".matrix.json", "ldmatrix"),
                  _describe_region_file, _show_ldmatrix, counts=_ldmatrix_counts, rare=_region_rare(".snps.tsv"), resolve=_after(".matrix.json")))
    register(Kind("finemap", "fine-mapping of a region (OUT.finemap.json)", _is_json_file(".finemap.json", "finemap"),
                  _describe_region_file, _show_finemap, rare=_region_rare(".pip.tsv"), resolve=_after(".finemap.json")))
    register(Kind("ldregions", "LD of the regions of a genome (OUT.ldregions)",
                  lambda p: p.is_dir() and _is_json_file("manifest.json", "ldregions")(p / "manifest.json"), _describe_ldregions,
                  _show_ldregions, counts=lambda d: [Count("people", d["people"])], rare=_ldregions_rare,
                  resolve=_after(".ldregions")))
    register(Kind("local", "local heritability and genetic correlation (OUT.local.json)", _is_json_file(".local.json", "local"),
                  _describe_region_file, _show_local, counts=lambda d: [Count(f"{t['trait']} people", t["people"]) for t in d["traits"]],
                  resolve=_after(".local.json")))
    register(Kind("longitudinal", "record of longitudinal phenotypes (OUT.longitudinal.json)",
                  _is_json_file(".longitudinal.json", "longitudinal"), _describe_longitudinal, _show_longitudinal,
                  counts=_record_counts, resolve=_after(".longitudinal.json")))
    register(Kind("survival", "heritability of event times (OUT.survival.json)", _is_json_file(".survival.json", "survival"),
                  _describe_survival, _show_survival, resolve=_after(".survival.json"),
                  counts=_fitted_survival_counts))
    register(Kind("epistasis-direction", "frozen interaction direction (summit epistasis train-direction, "
                  "direction.json)", _is_direction, _describe_direction, _show_direction, content=_direction_content,
                  counts=_direction_counts))
    register(Kind("participant", "a file with one row per person, by its name", _is_participant_file,
                  _describe_participant_file, _show_participant_file, content=_participant))


_register()
