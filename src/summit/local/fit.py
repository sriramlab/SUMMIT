"""summit fit local: local heritability and genetic covariance of every region and pair of traits."""
from __future__ import annotations

from dataclasses import dataclass
import os

import numpy as np
import pandas as pd
from scipy import stats

from ..core import cli as core_cli
from ..core import io as core_io
from ..core.log import RunLog
from ..finemap.run import SAME_SAMPLE, correlation_scale
from ..finemap.statistics import align_statistics, trait_sources
from ..gwas.bundle import Bundle, parse_trait_spec
from . import estimates, signals
from .genome import Genome
from .reference import Reference, ReferenceError

OUTPUTS = (".local_rg.tsv", ".local_h2.tsv", ".local.json")
H2_COLUMNS = ["REGION", "CHR", "START", "END", "TRAIT", "VARIANTS", "DIRECTIONS", "H2", "SE", "P", "H2_MODEL", "SE_MODEL", "STRONG", "SIGNALS"]
RG_COLUMNS = ["REGION", "CHR", "START", "END", "TRAIT1", "TRAIT2", "COV", "SE", "P", "RG", "RG_LOW", "RG_HIGH", "COV_MODEL",
              "SE_MODEL"]
FEW_PEOPLE = 5000                                    # whose LD is a poor guide to that of others
LEVEL = 0.05                                         # of the test of a heritability over all regions, for a correlation to be reported
MOST_NOISE = 1.2                                     # of statistics that fit their LD: about 1, slightly more with uncorrected structure


@dataclass
class Statistics:
    """The statistics of the traits for the variants of a reference."""
    traits: list
    z: np.ndarray                                    # variants x traits; NaN where a trait has none
    people: np.ndarray                               # largest N of each trait
    power: np.ndarray                                # regions x traits: statistic squared per unit of variance explained
    records: list


def read_statistics(reference: Reference, sources: dict, *, other_people: bool, keep_ambiguous: bool, log) -> Statistics:
    variants = reference.all_variants()
    first, c = reference.first_variants(), float(reference.manifest["covariate_columns"])
    z = np.full((len(variants), len(sources)), np.nan, dtype=np.float32)
    people, power, records = np.zeros(len(sources)), np.ones((len(reference), len(sources))), []
    matched: dict = {}
    for t, (name, source) in enumerate(sources.items()):
        table, counts = align_statistics(source, variants, keep_ambiguous=keep_ambiguous, matched=matched)
        table = table[np.isfinite(table.Z) & np.isfinite(table.N) & (table.N > c + 1)]
        if not len(table):
            raise ReferenceError(f"{name}: no variant of the reference has a statistic in {source}")
        rows, n = table.ROW.to_numpy(np.int64), table.N.to_numpy(np.float64)
        noise, share = (table[key].to_numpy(np.float64) if key in table else np.ones(len(table)) for key in ("NOISE", "SHARE"))
        z[rows, t] = correlation_scale(table.Z.to_numpy(np.float64), (n - c) / noise)
        people[t] = n.max()
        region = np.searchsorted(first, rows, side="right") - 1
        at, place = np.unique(region, return_index=True)
        power[at, t] = ((people[t] - c) / (noise * share))[place]
        few = float((n < SAME_SAMPLE * people[t]).mean())
        records.append(dict(trait=name, source=source, people=int(people[t]), variants=len(table),
                            without_statistics=len(variants) - len(table), other_allele=counts["n_turned"],
                            allele_mismatch=counts["n_allele_mismatch"], ambiguous_left_out=counts["n_ambiguous_dropped"], measured_in_fewer=few))
        log.info(f"{name}: {len(table)} of the {len(variants)} variants in {source}, N {people[t]:.0f}"
                 + (f"; {counts['n_ambiguous_dropped']} A/T and C/G variants left out" if counts["n_ambiguous_dropped"] else ""))
        if few > 0.01:
            log.warn(f"{name}: {few:.1%} of the variants have less than {SAME_SAMPLE:.0%} of the largest N; the noise of variants "
                     "measured in different people is less correlated than the LD says")
        if not other_people and people[t] > 1.001 * reference.people:
            raise ReferenceError(f"{name}: the statistics have N = {people[t]:.0f} and the LD {reference.people} people; make the "
                                 "reference from the people of the GWAS, or say --reference-ld if they are other people")
    return Statistics(list(sources), z, people, power, records)


def same_covariates(reference: Reference, sources: dict, log) -> None:
    """Warn when a GWAS by summit sumstats and the LD name different covariates. The model holds for statistics and LD of the same adjusted
    genotypes: where covariates explain genotypes, as principal components do in some regions, the two differ. Names are compared
    without case and punctuation; a table of statistics does not say what its GWAS was adjusted for."""
    plain = lambda names: {"".join(c for c in str(name).lower() if c.isalnum()) for name in names}
    here, told = plain(reference.manifest.get("covariates") or []), set()
    for source in sources.values():
        spec = parse_trait_spec(source)
        if spec is None or spec[0] in told:
            continue
        told.add(spec[0])
        made = Bundle(spec[0]).manifest
        there = None if "factor" in (made.get("keywords") or []) else made.get("covariates")       # a factor GWAS has those of its traits
        if there is not None and plain(there) != here:
            only = [f"{len(names)} only in {where}" for names, where in ((plain(there) - here, "the GWAS"), (here - plain(there), "the LD")) if names]
            log.warn(f"{spec[0]} was adjusted for {len(there)} covariate(s) and the LD for {len(here)}, by name {' and '.join(only)}; give both "
                     "the same covariates, because the two disagree in regions where covariates explain genotypes")


def run_fit(args) -> dict:
    names = [args.out + suffix for suffix in OUTPUTS]
    if not args.overwrite:
        for name in names:
            if os.path.exists(name):
                raise FileExistsError(f"{name} already exists; pass --overwrite to replace it")
    sources: dict = {}
    wanted = core_cli.split_list(args.trait)
    for given in args.sumstats:
        found = trait_sources(given, wanted if len(args.sumstats) == 1 else None)
        twice = sorted(set(found) & set(sources))
        if twice:
            raise core_cli.CommandError(f"--sumstats gives {', '.join(twice)} twice")
        sources.update(found)
    if wanted:
        absent = [name for name in wanted if name not in sources]
        if absent:
            raise core_cli.CommandError(f"--sumstats has no trait {', '.join(absent)}; it has {', '.join(sources)}")
        sources = {name: sources[name] for name in wanted}
    if args.dry_run:
        core_cli.print_plan([f"summit fit local: {len(sources)} trait(s) with the regions of {args.ld}", f"  writes {', '.join(names)}"])
        return {}
    with RunLog(args.out + ".local", command="fit", argv=args.argv, quiet=args.quiet) as log:
        reference = Reference(args.ld, of_others=args.reference_ld)
        log.info(f"{len(reference)} regions, LD of {reference.people} people")
        if args.reference_ld and reference.people < FEW_PEOPLE:
            log.warn(f"{reference.people} people show the LD of others roughly, and the standard errors here are too small; use the LD of "
                     "several thousand people")
        if not args.reference_ld:
            same_covariates(reference, sources, log)
        found = read_statistics(reference, sources, other_people=args.reference_ld, log=log,
                                keep_ambiguous=args.keep_ambiguous or not args.reference_ld)
        genome = Genome(reference, found.z, ld_error=ld_error(found.people, reference.people, args.reference_ld), threads=_threads(),
                        xp=_arrays(args.device), folder=os.path.dirname(os.path.abspath(args.out)), log=log,
                        fitted_noise=args.reference_ld or args.fitted_noise)
        local = list(genome.fit())
        local.sort(key=lambda item: item[0])
        h2, rg = tables(reference, found, genome, local)
        statistics_that_do_not_fit(found, genome.parameters, h2, [item[0] for item in local], log)
        for name, table in zip(names, (rg, h2)):
            core_io.atomic_write_text(name, table.to_csv(sep="\t", index=False, na_rep="NA", float_format="%.6g"))
        header = core_io.make_header("local", 1, command="fit", content=core_io.SHAREABLE, ld=args.ld, people=reference.people,
                                     regions=len(reference), reference_ld=bool(args.reference_ld), traits=found.records,
                                     **parameters(genome, found, h2, rg))
        core_io.write_json(names[2], header)
        for name in names:
            log.info(f"wrote {name}")
    return header


def statistics_that_do_not_fit(found: Statistics, parameters, h2: pd.DataFrame, numbers: list, log) -> None:
    """Warn of traits whose statistics vary more than their N and the LD allow, or whose heritability is below zero by more than its error:
    that of the regions, and where a noise variance learned from the genome was used its error, which all regions share. numbers: the
    regions of the rows."""
    for t, name in enumerate(found.traits):
        own, noise = h2[h2.TRAIT == name], parameters.noise[t, t]
        directions = (own.DIRECTIONS.to_numpy() / found.power[numbers, t])[np.isfinite(own.H2)].sum()
        shared = directions ** 2 * parameters.noise_variance[t, t] if parameters.assumed[t] > 1.0 else 0.0
        total, error = own.H2.sum(), np.sqrt((own.SE ** 2).sum() + shared)
        said = ([f"a noise variance of {noise:.2f} in place of 1"] if noise > MOST_NOISE else []) + (
            [f"a total heritability of {total:.2g} (s.e. {error:.2g})"] if total < -3.0 * error else [])
        if said:
            log.warn(f"{name} has {' and '.join(said)}. Its statistics do not fit the LD. Look for effects given for the other allele at some of "
                     "the variants, LD of other people, or an N that is not that of the statistics (mixed models can have a larger effective N)")


def ld_error(people: np.ndarray, reference: int, other_people: bool) -> np.ndarray | None:
    """The noise that differences between the LD of the reference and that of a trait's own people add, per unit of the variance of
    the strong effects of a region (squared statistic). A trait that is known for n of the reference's N people has 1 / n - 1 / N;
    with other people it is 1 / n + 1 / N. The errors of two traits are as related as when one trait's people include the other's."""
    if not other_people and people.min() > 0.999 * reference:
        return None
    shared = 1.0 / np.maximum(people[:, None], people[None])
    return shared + 1.0 / reference if other_people else np.maximum(shared - 1.0 / reference, 0.0)


def tables(reference: Reference, found: Statistics, genome: Genome, local: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The local heritabilities, and the local covariances and correlations."""
    P, R = len(found.traits), len(local)
    at = np.array([item[0] for item in local])
    every = {name: np.array([getattr(item[1], name) for item in local]) for name in estimates.Estimates.__dataclass_fields__}
    known = genome.known[at]
    unit = np.sqrt(found.power[at])
    regions = reference.regions.iloc[at].reset_index(drop=True)
    where = lambda count: regions[["REGION", "CHR", "START", "END"]].loc[np.repeat(np.arange(R), count)].reset_index(drop=True)
    of = lambda name: np.einsum("rii->ri", every[name])
    blank = lambda values, ok: np.where(ok, values, np.nan).ravel()
    variants = np.diff(reference.first_variants())[at]
    h2 = where(P).assign(
        TRAIT=np.tile(found.traits, R), VARIANTS=np.repeat(variants, P), DIRECTIONS=np.repeat([item[3] for item in local], P),
        H2=blank(of("value") / unit ** 2, known), SE=blank(np.sqrt(of("variance")) / unit ** 2, known), P=blank(every["chance"], known),
        H2_MODEL=blank(of("model") / unit ** 2, known), SE_MODEL=blank(np.sqrt(of("model_variance")) / unit ** 2, known),
        STRONG=blank(of("strong") / unit ** 2, known), SIGNALS=blank(np.array([item[2] for item in local]), known))
    i, j = np.triu_indices(P, 1)
    if not i.size:
        return h2[H2_COLUMNS], pd.DataFrame(columns=RG_COLUMNS)
    pick = lambda name: every[name][:, i, j]
    scale, ok = unit[:, i] * unit[:, j], known[:, i] & known[:, j]
    # a correlation is a ratio, and is given where both heritabilities are above zero by a test over all regions
    there = every["chance"] < LEVEL / len(reference)
    a, k = np.nonzero(there[:, i] & there[:, j] & ok)
    at_i, at_j, V = i[k], j[k], np.empty((a.size, 3, 3))
    V[:, 0, 0], V[:, 1, 1], V[:, 2, 2] = (every["variance"][a, x, y] for x, y in ((at_i, at_i), (at_j, at_j), (at_i, at_j)))
    V[:, 0, 1] = V[:, 1, 0] = every["variances_together"][a, at_i, at_j]
    V[:, 0, 2] = V[:, 2, 0] = every["with_first"][a, at_i, at_j]
    V[:, 1, 2] = V[:, 2, 1] = every["with_first"][a, at_j, at_i]
    value, ratio = every["value"], np.full((3, R, i.size), np.nan)
    ratio[:, a, k] = estimates.correlation(value[a, at_i, at_i], value[a, at_j, at_j], value[a, at_i, at_j], V)
    r, low, high = ratio.reshape(3, -1)
    names = np.array(found.traits, dtype=object)
    rg = where(i.size).assign(
        TRAIT1=np.tile(names[i], R), TRAIT2=np.tile(names[j], R), COV=blank(pick("value") / scale, ok),
        SE=blank(np.sqrt(pick("variance")) / scale, ok), P=blank(2.0 * stats.norm.sf(np.abs(pick("score"))), ok), RG=r, RG_LOW=low, RG_HIGH=high,
        COV_MODEL=blank(pick("model") / scale, ok), SE_MODEL=blank(np.sqrt(pick("model_variance")) / scale, ok))
    return h2[H2_COLUMNS], rg[RG_COLUMNS]


def parameters(genome: Genome, found: Statistics, h2: pd.DataFrame, rg: pd.DataFrame) -> dict:
    """What was learned from the whole genome, for the JSON file."""
    p, names = genome.parameters, found.traits
    total = h2.groupby("TRAIT", sort=False).H2.sum()
    effects = {name: dict(per_region=p.effects.exists[:, t].tolist(),
                          sizes={f"{v:.3g}": float(w) for v, w in zip(signals.SIZES, p.effects.sizes[:, t]) if w > 1e-4})
               for t, name in enumerate(names)}
    pairs = []
    if len(rg):
        for (one, two), part in rg.groupby(["TRAIT1", "TRAIT2"], sort=False):
            both = float(np.sqrt(max(total[one], 0.0) * max(total[two], 0.0)))
            pairs.append(dict(traits=[one, two], covariance=float(part.COV.sum()), correlation=float(part.COV.sum() / both) if both else None))
    return dict(noise=p.noise.tolist(), noise_variance_used=p.assumed.tolist(), small_effects=p.small.tolist(),
                strong_effects=effects, total_h2={name: float(total[name]) for name in names}, totals=pairs)


def _threads() -> int:
    from ..core.runtime import allowed_cpus
    return min(len(allowed_cpus()), int(os.environ.get("OMP_NUM_THREADS") or 1))


def _arrays(device: str):
    from ..core.devices import resolve_devices
    found = resolve_devices(device)[:1]
    if not found:
        return np
    import cupy
    cupy.cuda.Device(int(found[0].partition(":")[2])).use()
    return cupy
