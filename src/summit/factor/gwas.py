"""summit sumstats factor: the association statistics of the factors of a model file, from those of the traits.

The output is one more summit sumstats directory with the factors as its traits, so that every later command reads it. The effect of a
factor is per allele, in units in which the factor has the genetic variance 1. A factor also stands for an index of the traits, the
one whose GWAS gives the same statistics when all traits were measured in the same people; its variance and number of people are those
in the output. The genotypes are not read.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..core import cli as core_cli
from ..core import io as core_io
from ..core import variants as core_variants
from ..core.genotype import canonical_chromosome, chromosome_group
from ..core.jackknife import delete_one_se
from ..core.log import RunLog
from ..core.model import Model, given_model, read_model
from ..finemap import statistics as sources_mod
from ..gwas import bundle as bundle_mod
from ..gwas.bundle import Bundle, parse_trait_spec
from ..gwas.setup import TraitDesign
from . import statistics
from .model import FactorError

CHUNK = 1 << 15                                      # variants at a time
SIGNIFICANT, WINDOW = 5e-8, 500_000
DISTINCT = 1e-4                                      # smallest eigenvalue of the overlapping covariance
IMPRECISE_NOISE = 0.03                               # standard error of an estimated overlapping covariance; 0.03 changes the SD of z by 1 to 2%


# ------------------------------------------------------------------------------------------------------- the model
@dataclass
class Factors:
    names: list
    traits: list
    loadings: np.ndarray                             # traits x factors, on the scale of standardized traits
    loading_variance: np.ndarray                     # covariance of the loadings, traits and factors flattened
    specific: np.ndarray                             # traits x traits, without negative variances
    h2: np.ndarray
    together: list                                   # pairs of traits that share more than the factors
    noise: np.ndarray | None
    noise_se: np.ndarray | None = None
    shown: tuple = ()                                # the factors to write, by default all

    def __post_init__(self) -> None:
        self.shown = self.shown or tuple(range(len(self.names)))

    @property
    def tested(self) -> bool:
        """Whether more traits than factors are there, so that a trait can be left out and the model compared with a variant's effects."""
        return len(self.traits) > len(self.names)

    @property
    def groups(self) -> list:
        """The traits that are left out together: every trait, with those that measure the same thing."""
        groups = [{a} for a in range(len(self.traits))]
        for a, b in self.together:
            joined = groups[a] | groups[b]
            for t in joined:
                groups[t] = joined
        return [sorted(g) for g in {tuple(sorted(g)): g for g in groups}.values()]

    def without(self, names: list) -> "Factors":
        keep = np.array([k for k, t in enumerate(self.traits) if t not in names], dtype=int)
        K, F = self.loadings.shape
        flat = (keep[:, None] * F + np.arange(F)).ravel()
        new = {old: k for k, old in enumerate(keep)}
        return Factors(self.names, [self.traits[k] for k in keep], self.loadings[keep], self.loading_variance[np.ix_(flat, flat)],
                       self.specific[np.ix_(keep, keep)], self.h2[keep],
                       [(new[a], new[b]) for a, b in self.together if a in new and b in new],
                       *(None if x is None else x[np.ix_(keep, keep)] for x in (self.noise, self.noise_se)), self.shown)


def _variance(L: np.ndarray, each: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """The jackknife covariance of the loadings, flattened, from those without each block."""
    from ..core.jackknife import block_contributions
    parts = block_contributions(L.ravel(), each.reshape(len(each), -1), sizes)[1]
    return parts.T @ parts


def adjusted(path: str, text: str, log=None) -> Factors:
    """NAME=TRAIT,OTHER,...: the genetic values of TRAIT that a regression on those of the others leaves, as a factor of its own beside
    one factor for each other trait. The matrix then holds exactly, without specific variance."""
    from .fit import check_heritability, read_matrix
    name, sep, listed = text.partition("=")
    traits = core_cli.split_list([listed]) or []
    if not (sep and name.strip()) or len(traits) < 2 or len(set(traits)) < len(traits) or name.strip() in traits:
        raise FactorError(f"--adjust {text!r}: write NAME=TRAIT,OTHER,... for TRAIT given the other traits, with a new NAME")
    m = read_matrix(path, traits, least=2)
    if log is not None:
        check_heritability(m, log, tested=False)

    def split(G: np.ndarray) -> tuple[np.ndarray, float]:
        slopes = np.linalg.solve(G[1:, 1:], G[1:, 0])
        return slopes, float(G[0, 0] - slopes @ G[1:, 0])

    def loadings(G: np.ndarray, left: float) -> np.ndarray:
        L, size = np.zeros_like(G), np.sqrt(np.diag(G)[1:])
        L[1:, 1:], L[0, 1:], L[0, 0] = np.diag(size), split(G)[0] * size, np.sqrt(left)
        return L
    slopes, left = split(m.G)
    each = [split(G) for G in m.replicates]
    se = delete_one_se(np.append(slopes, left), np.array([np.append(*e) for e in each]), m.sizes)
    if np.linalg.eigvalsh(m.G[1:, 1:])[0] <= 0 or not left > 2.0 * se[-1]:
        raise FactorError(f"--adjust {text!r}: the heritability of {traits[0]} given the others, {left:.3g} (SE {se[-1]:.2g}), is not clearly above 0")
    if log is not None:
        log.info(f"{name.strip()} = {traits[0]}" + "".join(f" {'-' if b > 0 else '+'} {abs(b):.3f} (SE {e:.3f}) x {t}" for t, b, e in zip(traits[1:], slopes, se)) +
                 f", genetic values of standardized traits; {left / m.G[0, 0]:.0%} of the heritability of {traits[0]} remains")
    L = loadings(m.G, left)
    return Factors([name.strip(), *traits[1:]], traits, L, _variance(L, np.stack([loadings(G, max(v, 0.0)) for G, (_, v) in zip(m.replicates, each)]), m.sizes),
                   np.zeros_like(m.G), np.diag(m.G).copy(), [], m.noise, m.noise_se, shown=(0,))


def read_factors(path: str) -> Factors:
    m: Model = read_model(given_model(path))
    if m.keywords != ["factor"] or "loading" not in m.groups:
        raise FactorError(f"{path} is not a model of summit fit factor; a genetic covariance matrix goes with --adjust")
    def array(name, theta, fill=np.nan):
        values = m.groups[name].values(theta)
        return np.where(np.isfinite(values), values, fill)
    traits, names = m.groups["loading"].axes
    size = np.sqrt(array("h2", m.estimate))
    whole = lambda theta: array("loading", theta, 0.0) * np.sqrt(array("h2", theta))[:, None]
    L = whole(m.estimate)
    each = np.stack([whole(r) for r in m.replicates])
    specific = array("specific", m.estimate, 0.0) * np.outer(size, size)
    values, vectors = np.linalg.eigh(specific)       # block diagonal: single traits and the pairs of --same
    specific = (vectors * np.maximum(values, 0.0)) @ vectors.T
    return Factors(list(names), list(traits), L, _variance(L, each, m.block_weights), specific, size ** 2, [tuple(p) for p in m.extra["together"].tolist()],
                   m.extra.get("overlap_covariance"), m.extra.get("overlap_covariance_se"))


# ------------------------------------------------------------------------------------------------------- the statistics of the traits
class Sources:
    """The statistics of the traits of a model on one list of variants, that of the first input.

    With ``--sumstats`` as one summit sumstats output nothing is matched. Otherwise the others are matched by name and alleles."""

    def __init__(self, given: list, factors: Factors, keep_ambiguous: bool, log) -> None:
        found = {}
        for item in given:
            name, sep, path = item.partition("=")
            named = bool(sep) and name in factors.traits
            offered = sources_mod.trait_sources(path if named else item, [name] if named and parse_trait_spec(path) is None else None)
            used = {name if named else trait: source for trait, source in offered.items() if named or trait in factors.traits}
            if not used:
                raise FactorError(f"--sumstats {item} has none of the traits of the model ({', '.join(factors.traits)}); write TRAIT=FILE for a text table "
                                  "with another name, or leave it out")
            for trait, source in used.items():
                if trait in found:
                    raise FactorError(f"--sumstats has {trait} twice")
                found[trait] = source
        absent = [t for t in factors.traits if t not in found]
        if absent:
            raise FactorError(f"--sumstats has no trait {', '.join(absent)} of the model (name a text table as {absent[0]}=FILE, or fit the model without it)")
        self.traits, self.specs = factors.traits, [parse_trait_spec(found[t]) for t in factors.traits]
        self.bundles = {str(s[0]): Bundle(s[0]) for s in self.specs if s is not None}
        for path, b in self.bundles.items():
            if b.part:
                raise FactorError(f"{path} holds one part of the variants; join the parts first (summit sumstats --merge)")
        lead = parse_trait_spec(next(iter(found.values())))                     # the first input that has a trait of the model
        first = None if lead is None else self.bundles[str(lead[0])]
        self.first, self.log, self.from_model = first, log, set()                # from_model: pairs whose noise is that of the model file
        self.variants = first.variants if first is not None else self._table(next(iter(found.values())))
        M, K = len(self.variants), len(self.traits)
        self.effect, self.se = np.full((K, M), np.nan, np.float32), np.full((K, M), np.nan, np.float32)
        self.n, self.share = np.zeros((K, M), np.float32), np.ones((K, M), np.float32)
        self.af, self.rank = np.full(M, np.nan, np.float32), np.ones(K, dtype=int)
        axis = pd.DataFrame({"SNP": self.variants.SNP, "COUNTED": self.variants.A1, "OTHER": self.variants.A2})
        matched: dict = {}
        same = int(axis.SNP.duplicated(keep=False).sum())
        if same and len({str(s and s[0]) for s in self.specs} | {found[t] for t, s in zip(self.traits, self.specs) if s is None}) > 1:
            log.warn(f"{same} variants share their name with another one, and their statistics in the other files are not used; give every variant a name of its own")
        for k, trait in enumerate(self.traits):
            self._read(k, trait, found[trait], axis, keep_ambiguous, matched)
        self._one_scale()

    @staticmethod
    def _table(path: str) -> pd.DataFrame:
        table = pd.read_csv(path, sep=r"\s+", usecols=lambda c: c in ("CHR", "POS", "BP", "SNP", "A1", "A2"), dtype=str).rename(columns={"BP": "POS"})
        absent = [c for c in core_variants.COLUMNS if c not in table]
        if absent:
            raise FactorError(f"{path} lacks {', '.join(absent)}; the first of --sumstats gives the variants of the output")
        return table[list(core_variants.COLUMNS)].astype({"POS": np.int64})

    def _read(self, k: int, trait: str, source: str, axis, keep_ambiguous: bool, matched: dict) -> None:
        spec = self.specs[k]
        if spec is not None and self.bundles[str(spec[0])] is self.first:
            b = self.first
            t, info = b.traits.index(trait if spec[1] is None else spec[1]), b.trait_info(spec[1] or trait)
            at, sign = slice(None), 1.0
            effect, se, n = (np.asarray(b.array(name)[t], dtype=np.float64) for name in ("beta", "se", "n"))
            factor = self._share(b, b.traits[t])
            if np.isnan(self.af).all():
                self.af[:] = b.array("af")[t]
        else:
            table, counts = sources_mod.align_statistics(source, axis, keep_ambiguous=keep_ambiguous, matched=matched)
            unclear = counts.get("n_ambiguous_dropped", 0)
            self.log.info(f"{trait}: {len(table)} of {len(axis)} variants in {source} ({counts['n_turned']} on the other allele, "
                          f"{counts['n_allele_mismatch']} with other alleles left out"
                          + (f", {unclear} A/T and C/G variants left out, which --keep-ambiguous would use" if unclear else "") + ")")
            at, effect, se, n = table.ROW.to_numpy(), table.BETA.to_numpy(), table.SE.to_numpy(), table.N.to_numpy()
            if spec is None:                         # the scale of the trait is not known: use that of z
                effect, se, info, factor = effect / (se * np.sqrt(n)), 1.0 / np.sqrt(n), None, 1.0
            else:
                info, factor = self.bundles[str(spec[0])].trait_info(spec[1]), (table.NOISE * table.SHARE).to_numpy()
        if info is not None:
            if not info.get("residual_variance"):
                raise FactorError(f"{source} does not record the variance of {trait}; make it again with this version of summit sumstats")
            unit = np.sqrt(info["residual_variance"])
            effect, se = effect / unit, se / unit
            self.rank[k] = info["design_rank"]
        good = np.isfinite(effect) & np.isfinite(se) & (se > 0) & (n > 0)
        self.effect[k, at], self.se[k, at] = np.where(good, effect, np.nan), np.where(good, se, np.nan)
        self.n[k, at], self.share[k, at] = np.where(good, n, 0), factor

    def _one_scale(self) -> None:
        """The outputs of summit sumstats have effects per allele, text tables effects per SD of the genotype. With both, those of the tables
        are divided by the SD of the genotype, which the squared standard errors of the outputs contain."""
        table = np.array([spec is None for spec in self.specs])
        self.per_allele = not table.all()
        if table.all() or not table.any():
            return
        with np.errstate(invalid="ignore", divide="ignore", all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)                     # variants of the tables only
            per_sd = np.nanmedian(self.se[~table] * np.sqrt(self.n[~table] / self.share[~table]), axis=0)
        lost = int((~np.isfinite(per_sd) & np.isfinite(self.effect[table]).any(axis=0)).sum())
        if lost:
            self.log.info(f"{lost} variants have statistics in text tables only and are left out, because their scale is not known")
        per_sd = np.where(np.isfinite(per_sd), per_sd, np.nan)
        self.effect[table] *= per_sd
        self.se[table] *= per_sd
        self.n[table] = np.where(np.isfinite(per_sd), self.n[table], 0)

    @staticmethod
    def _share(b: Bundle, trait: str) -> np.ndarray:
        """The squared standard errors over those of least squares, by variant."""
        noise, left, _ = b.scale(trait, b.variants.CHR.to_numpy())
        return noise * left

    # --------------------------------------------------------------------------------------- covariance of the noise
    def chromosomes(self) -> list:
        """(name, rows) of the chromosomes, or everything at once when the noise is the same everywhere."""
        if not any(b.predictor for b in self.bundles.values()):
            return [(None, np.arange(len(self.variants)))]
        chromosome = self.variants.CHR.to_numpy()
        return [(name, np.flatnonzero(chromosome == name)) for name in pd.unique(chromosome)]

    def least_squares(self, factors: Factors) -> np.ndarray:
        """The overlapping covariance of the traits without related people and predictors."""
        return self._matrix(factors, lambda b, s, t: b.overlap(s, t)[0] if b.overlap(s, t) else None)

    def related(self) -> np.ndarray:
        """What the listed pairs of related people add to the products of the statistics of two traits, for traits of one output."""
        out = np.zeros((len(self.traits),) * 2)
        for i, a in enumerate(self.specs):
            for j, b in enumerate(self.specs):
                if a is not None and b is not None and str(a[0]) == str(b[0]):
                    out[i, j] = self.bundles[str(a[0])].related_term(a[1], b[1]) or 0.0
        return out

    def noise(self, factors: Factors, chromosome: str | None) -> np.ndarray:
        """The correlation of the errors of the statistics for the variants of a chromosome."""
        def value(b: Bundle, s: str, t: str):
            if b.predictor:
                left = np.load(b.path / "overlap_left.npy", mmap_mode="r")
                groups = [chromosome_group(c) for c in b.predictor["chromosomes"]]
                group = chromosome_group(canonical_chromosome([chromosome])[0])
                return float(left[groups.index(group) if group in groups else -1, b.traits.index(s), b.traits.index(t)])
            c = b.overlap(s, t)
            return None if c is None else c[0] + (b.related_term(s, t) or 0.0)
        C = self._matrix(factors, value)
        size = np.sqrt(np.diag(C))
        C = C / np.outer(size, size)
        smallest = np.linalg.eigvalsh(C)[0]
        if smallest < DISTINCT:
            raise FactorError(f"the errors of the traits' statistics are not distinct (smallest eigenvalue {smallest:.1g} of their correlations). This happens when one "
                              "trait is computed from others, which has to be left out of the model, and when the overlapping covariance of different "
                              "GWAS is estimated imprecisely (--no-overlap in the fit of the matrix if they have no people in common)")
        return C

    def describe_noise(self, factors: Factors) -> None:
        """Whether the noise that the statistics of different GWAS share is known well enough."""
        if factors.noise_se is None or not self.from_model:
            return
        se, (i, j) = max((factors.noise_se[pair], pair) for pair in self.from_model)
        if se > IMPRECISE_NOISE:
            self.log.warn(f"the overlapping covariance of {self.traits[i]} and {self.traits[j]} was estimated with a standard error of {se:.2g}, and the "
                          "P values are approximate. If the GWAS have no people in common, fit the matrix with --no-overlap; if they do, put the "
                          "traits into one run of summit sumstats, or fit the matrix from more SNPs")

    def _matrix(self, factors: Factors, value) -> np.ndarray:
        K = len(self.traits)
        C = np.eye(K)
        for i in range(K):
            for j in range(i, K):
                a, b = self.specs[i], self.specs[j]
                found = None
                if a is not None and b is not None and str(a[0]) == str(b[0]):
                    found = value(self.bundles[str(a[0])], a[1], b[1])
                elif i == j:
                    found = 1.0
                if found is None and factors.noise is not None:
                    found = factors.noise[i, j]
                    self.from_model.add((i, j))
                if found is None or not np.isfinite(found):
                    raise FactorError(f"the overlapping covariance of {self.traits[i]} and {self.traits[j]} is not in --sumstats or the model file")
                C[i, j] = C[j, i] = found
        return C


# ------------------------------------------------------------------------------------------------------- the run
def run_gwas(args) -> None:
    factors = adjusted(args.model, args.adjust) if args.adjust else read_factors(args.model)
    leave = core_cli.split_list(args.leave_out) or []
    absent = [t for t in leave if t not in factors.traits]
    if absent:
        raise FactorError(f"--leave-out: no trait {', '.join(absent)}; the model has {', '.join(factors.traits)}")
    if leave:
        factors = factors.without(leave)
        empty = [name for name, on in zip(factors.names, np.any(factors.loadings != 0, axis=0)) if not on]
        if empty:
            raise FactorError(f"--leave-out {', '.join(leave)}: no trait of {', '.join(empty)} is left")
    final, hits = bundle_mod.bundle_path(args.out), args.out.removesuffix(".sumstats") + ".hits.tsv"
    inputs = {os.path.realpath(found[0]) for item in args.sumstats for found in map(parse_trait_spec, {item, item.partition("=")[2]} - {""}) if found}
    if os.path.realpath(final) in inputs:
        raise FactorError(f"--out {args.out} would replace {final}, an input of this command; choose another --out")
    for path in (str(final), hits):
        if os.path.exists(path) and not args.overwrite:
            raise FileExistsError(f"{path} already exists; pass --overwrite to replace it")
    if args.dry_run:
        core_cli.print_plan([f"summit sumstats factor: {', '.join(factors.names[f] for f in factors.shown)} from {len(factors.traits)} traits ({', '.join(factors.traits)})",
                             f"  writes {final} and {hits}"])
        return
    from ..commands.registry import route_status
    with RunLog(args.out, command="factor", argv=args.argv, quiet=args.quiet) as log:
        if args.adjust:
            adjusted(args.model, args.adjust, log)
        s = Sources(args.sumstats, factors, args.keep_ambiguous, log)
        M, F, K = len(s.variants), len(factors.names), len(factors.traits)
        present = np.isfinite(s.effect)
        chromosomes = s.chromosomes()
        plain = s.least_squares(factors)
        noises = {name: s.noise(factors, name) for name, _ in chromosomes}
        s.describe_noise(factors)
        # The weights are those of a variant seen in the usual number of people, the same for the whole genome.
        typical = np.array([np.sqrt(np.median(s.share[k, present[k]] / s.n[k, present[k]])) for k in range(K)])
        mean_noise = sum(C * len(rows) for (_, rows), C in zip(chromosomes, noises.values())) / M
        excess = np.array([np.mean(np.square(s.effect[k, present[k]].astype(float) / s.se[k, present[k]]) - 1.0) for k in range(K)])
        k_variant = max(float(excess.sum() / (factors.h2 / typical ** 2).sum()), 1.0 / M)
        log.info(f"{M} variants, {K} traits; the weights assume that one variant accounts for 1/{1.0 / k_variant:.0f} of the genetic variance, the mean over the variants")
        patterns, which = np.unique(present.T, axis=0, return_inverse=True)
        which = which.ravel()
        if len(patterns) > 1:
            log.info(f"{int((~present).any(axis=0).sum())} variants lack some of the traits and use the others")
        out = {name: np.full((F, M), np.nan) for name in ("beta", "se", "z1", "n")}
        left_out, heterogeneity = np.full((F, M), -1, np.int16), np.full(M, np.nan)
        full = None
        for p, on in enumerate(patterns):
            keep = np.flatnonzero(on)
            if not len(keep):
                continue
            part = factors if on.all() else factors.without([t for t, here in zip(factors.traits, on) if not here])
            D = typical[keep]
            w = statistics.weights(part.loadings, part.specific, mean_noise[np.ix_(keep, keep)] * np.outer(D, D), k_variant, part.groups)
            if on.all():
                full = w.all
                if factors.tested:
                    _describe(factors, w, log)
            covariance = plain[np.ix_(keep, keep)]
            size = np.einsum("af,ab,bf->f", w.all, covariance, w.all)
            for name, rows in chromosomes:
                rows = rows[which[rows] == p]
                C = noises[name][np.ix_(keep, keep)]
                for start in range(0, len(rows), CHUNK):
                    at = rows[start: start + CHUNK]
                    b, se, n = (np.ascontiguousarray(x[np.ix_(keep, at)].T, dtype=np.float64) for x in (s.effect, s.se, s.n))
                    found = statistics.combine(b, se, C, w, part.loadings, part.loading_variance)
                    out["beta"][:, at], out["se"][:, at], out["z1"][:, at] = found.effect.T, found.se.T, found.without.T
                    out["n"][:, at] = (size / statistics.noise_variance(1.0 / np.sqrt(n), covariance, w.all)).T
                    first = np.array([keep[g[0]] for g in part.groups])
                    left_out[:, at], heterogeneity[at] = np.where(found.left_out < 0, -1, first[found.left_out]).T, found.heterogeneity
        if full is None:
            raise FactorError("no variant has the statistics of every trait")
        shown = list(factors.shown)
        names, full = [factors.names[f] for f in shown], full[:, shown]
        out, left_out, F = {name: values[shown] for name, values in out.items()}, left_out[shown], len(shown)
        entry = _arrays(s, names, full, plain, noises)
        further = (("p_without_one", 2.0 * norm.sf(np.abs(out["z1"])), np.float64), ("without", left_out, np.int16),
                   ("p_heterogeneity", heterogeneity[None], np.float64)) if factors.tested else ()
        with core_io.staged_directory(final, overwrite=args.overwrite) as stage:
            for name, values, kind in (("beta", out["beta"], np.float32), ("se", out["se"], np.float32), ("af", np.broadcast_to(s.af, (F, M)), np.float32),
                                       ("n", np.rint(np.nan_to_num(out["n"])), np.int32), *further):
                np.save(stage / f"{name}.npy", np.asarray(values, dtype=kind))
            for name, values in entry["arrays"].items():
                np.save(stage / f"{name}.npy", values)
            variants = s.variants[list(core_variants.COLUMNS)]
            variants.to_csv(stage / "variants.tsv", sep="\t", index=False)
            core_io.write_json(stage / "manifest.json", core_io.make_header(
                bundle_mod.KIND, bundle_mod.SCHEMA, command="sumstats", content=core_io.SHAREABLE, keywords=["factor"], status=route_status("sumstats", ("factor",)),
                genotypes={"variants": M}, variants_sha256=core_variants.fingerprint(variants), people_analysed=int(s.n.max()),
                effect_allele="A1 of variants.tsv", covariates=[], logistic=None, **entry["fields"],
                columns={"P_WITHOUT_ONE": {"array": "p_without_one"}, "WITHOUT": {"array": "without", "labels": factors.traits},
                         "P_HETEROGENEITY": {"array": "p_heterogeneity"}} if factors.tested else {},
                factor={"model": os.path.basename(args.model), "traits": factors.traits, "left_out": leave, "adjust": args.adjust,
                        "effects": "per copy of A1" if s.per_allele else "per standard deviation of the genotype",
                        "weights": {name: dict(zip(factors.traits, map(float, full[:, f]))) for f, name in enumerate(names)}}))
        b = Bundle(final)
        table = hit_table(b, s)
        core_io.atomic_write_text(hits, table.to_csv(sep="\t", index=False, na_rep="NA", float_format="%.6g"))
        for name in names:
            mine = table[table.FACTOR == name]
            log.info(f"{name}: {len(mine)} region(s) with P < {SIGNIFICANT:g}" +
                     (f", {int((mine.P_WITHOUT_ONE < SIGNIFICANT).sum())} of them also without any one trait" if factors.tested else ""))
        if args.text:
            for name in b.traits:
                bundle_mod.write_text(b, name, final / "text")
        log.info(f"wrote {final} and {hits}")


def _describe(factors: Factors, w: statistics.Weights, log) -> None:
    for f, name in enumerate(factors.names):
        lost = [factors.traits[g[0]] for g, W in zip(factors.groups, w.without) if np.isnan(W[:, f]).any()]
        if lost:
            log.warn(f"{name} cannot be told apart from the other factors without {', '.join(lost)}, so that P_WITHOUT_ONE of {name} is 1 for every variant")


def _arrays(s: Sources, names: list, W: np.ndarray, plain: np.ndarray, noises: dict) -> dict:
    """What the output says about the factors as traits: the variance and people of the index of each, their overlapping covariances, and
    what related people and predictors do to them, as in a run of summit sumstats on the indices."""
    n = np.array([np.median(row[row > 0]) for row in s.n])
    base = W.T @ (plain / np.sqrt(np.outer(n, n))) @ W
    size = np.sqrt(np.diag(base))
    variance = np.einsum("af,ab,bf->f", W, plain, W)
    overlap = base / np.outer(size, size)
    people = np.minimum(np.rint(variance / size ** 2), s.n.max())
    arrays = {"overlap_c": overlap, "overlap_n": np.minimum.outer(people, people).astype(np.int64)}
    left = {}
    for name, rows in s.chromosomes():
        spread = np.array([np.sqrt(np.median(s.share[k, rows])) for k in range(len(W))]) / np.sqrt(n)
        left[name] = W.T @ (noises[name] * np.outer(spread, spread)) @ W / np.outer(size, size)
    fields = {"overlap": {"arrays": ["overlap_c", "overlap_n"], "definition": "the overlapping covariance of the statistics of two factors"},
              "traits": [asdict(TraitDesign(name, "linear", int(people[f]), int(s.rank.max()), (), residual_variance=float(variance[f])))
                         for f, name in enumerate(names)]}
    if None not in left:
        fields["overlap"]["arrays"].append("overlap_left")
        whole = np.mean([left[c] for c in left], axis=0)
        arrays["overlap_left"] = np.stack([*left.values(), whole])
        related = _related_after_predictor(s, W, n, left)
        fields["predictor"] = {"directory": next(b for b in s.bundles.values() if b.predictor).predictor["directory"], "chromosomes": list(left),
                               "traits": {name: {"variance_explained": [float(1.0 - x[f, f]) for x in left.values()], "variance_explained_by_all": float(1.0 - whole[f, f]),
                                          **({"related": {c: {key: float(value[f]) for key, value in entry.items()} for c, entry in related.items()}} if related else {})}
                                          for f, name in enumerate(names)}}
    elif any(b.relatives for b in s.bundles.values()):
        arrays["related_c"] = W.T @ (s.related() / np.sqrt(np.outer(n, n))) @ W / np.outer(size, size)
        relatives = next(b for b in s.bundles.values() if b.relatives).relatives
        fields["relatives"] = {**{k: relatives[k] for k in ("pairs", "people", "pairs_sha256", "weight", "genotype_relatedness")},
                               "inflation": {name: float(left[None][f, f]) for f, name in enumerate(names)}, "score_inflation": {}}
    return {"arrays": arrays, "fields": fields}


def _related_after_predictor(s: Sources, W: np.ndarray, n: np.ndarray, left: dict) -> dict:
    """The entry of summit sumstats --loco --pairs about related people, by chromosome: the factor of the squared statistics, and the share
    of the variance that the predictors leave. Their product is exact. The factor is that of the traits, averaged by what each adds to the
    variance of the statistic."""
    if not any(b.predictor and entry.get("related") for b in s.bundles.values() for entry in ((b.predictor or {}).get("traits") or {}).values()):
        return {}
    out = {}
    for name, rows in s.chromosomes():
        inflation, deviation, weight = np.ones(len(W)), np.zeros(len(W)), np.zeros(W.shape)
        for k, spec in enumerate(s.specs):
            found = s.bundles[str(spec[0])].after_predictor(spec[1] or s.traits[k], name)[1] if spec is not None and s.bundles[str(spec[0])].predictor else None
            if found:
                inflation[k], deviation[k] = found["inflation"], found["deviation"]
            weight[k] = np.square(W[k]) * np.median(s.share[k, rows]) / n[k]
        factor = weight.sum(axis=0) / (weight / inflation[:, None]).sum(axis=0)
        out[name] = {"inflation": factor, "variance_left": np.diag(left[name]) / factor, "deviation": np.where(W != 0, deviation[:, None], 0.0).max(axis=0)}
    out["all"] = {key: np.mean([entry[key] for entry in out.values()], axis=0) for key in ("inflation", "variance_left", "deviation")}
    return out


def hit_table(b: Bundle, s: Sources) -> pd.DataFrame:
    """For each factor its regions: the variant with the smallest P value, then the next one more than WINDOW away, and so on. For every
    trait the statistic of that variant and the largest within WINDOW of it."""
    chromosome, position = pd.factorize(s.variants.CHR)[0], s.variants.POS.to_numpy()
    order = np.lexsort((position, chromosome))
    start = np.searchsorted(chromosome[order], np.arange(chromosome.max() + 2))
    rows = []
    for name in b.traits:
        table = b.frame(name)
        for lead in leads(chromosome, position, table.P.to_numpy()):
            on = order[start[chromosome[lead]]: start[chromosome[lead] + 1]]
            near = on[slice(*np.searchsorted(position[on], [position[lead] - WINDOW, position[lead] + WINDOW + 1]))]
            row = {"FACTOR": name, **table.iloc[lead].drop(["Z", "COV_RANK"])}
            for trait, z in zip(s.traits, s.effect[:, near] / s.se[:, near]):
                row[f"Z_{trait}"] = z[near == lead][0]
                row[f"MAX_Z_{trait}"] = np.nanmax(np.abs(z)) if np.isfinite(z).any() else np.nan
            rows.append(row)
    columns = ["FACTOR", "CHR", "POS", "SNP", "A1", "A2", "AF1", "N", "BETA", "SE", "P", *b.manifest["columns"],
               *(f"{c}_{t}" for t in s.traits for c in ("Z", "MAX_Z"))]
    return pd.DataFrame(rows, columns=columns)


def leads(chromosome: np.ndarray, position: np.ndarray, P: np.ndarray) -> list:
    """The variants with P below SIGNIFICANT, from the smallest, each farther than WINDOW from those before it; in genome order."""
    at, found = np.flatnonzero(P < SIGNIFICANT), []
    at = at[np.argsort(P[at], kind="stable")]
    while at.size:
        found.append(int(at[0]))
        at = at[(chromosome[at] != chromosome[at[0]]) | (np.abs(position[at] - position[at[0]]) > WINDOW)]
    return sorted(found, key=lambda v: (chromosome[v], position[v]))
