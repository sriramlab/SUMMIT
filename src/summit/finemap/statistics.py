"""The region that `summit finemap` fits: a matrix written by `summit ldmatrix`, and the statistics of its variants."""
from __future__ import annotations

from dataclasses import dataclass
import os

import numpy as np
import pandas as pd

from ..core import io as core_io
from ..core.variants import match_variants


class RegionError(ValueError):
    """The files of a region are missing or do not fit together."""


@dataclass
class Region:
    """R is the LD of `variants`. in_sample: it was computed from the people of the GWAS. error: the predicted variance
    of each entry of a matrix that was not (None: not predicted)."""
    prefix: str
    variants: pd.DataFrame
    R: np.ndarray
    info: dict
    in_sample: bool
    error: np.ndarray | None

    @property
    def people(self) -> int | None:
        return self.info.get("people")


def read_region(prefix: str) -> Region:
    paths = {name: prefix + suffix for name, suffix in (("matrix", ".ld.npz"), ("variants", ".snps.tsv"),
                                                        ("info", ".matrix.json"))}
    for path in paths.values():
        if not os.path.isfile(path):
            raise RegionError(f"{path} is missing; --ld takes the --out of summit ldmatrix")
    variants = pd.read_csv(paths["variants"], sep="\t", dtype={"SNP": str, "CHR": str, "COUNTED": str, "OTHER": str},
                           keep_default_na=False, na_values=[""])
    with np.load(paths["matrix"]) as stored:
        R = stored["R"].astype(np.float32, copy=False)
        try:
            names = stored["snps"].astype(str)
        except ValueError:                           # admixed matrices of 1.1.0 and before hold the names as objects
            names = variants.SNP.to_numpy()
    if R.shape != (len(variants), len(variants)) or not np.array_equal(names, variants.SNP.to_numpy()):
        raise RegionError(f"{paths['matrix']} and {paths['variants']} do not list the same variants")
    error = None
    if os.path.isfile(prefix + ".ld_var.npz"):
        with np.load(prefix + ".ld_var.npz") as stored:
            error = stored["V"]
    info = core_io.read_json(paths["info"])
    return Region(prefix, variants, R, info, bool(info.get("in_sample")), error)


def align_statistics(path: str, variants: pd.DataFrame, *, keep_ambiguous: bool = True, matched: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """The statistics in `path` of the variants (columns SNP, COUNTED, OTHER), for the counted allele: matched by name and
    alleles, the sign turned where the GWAS counts the other allele. Returns a table with ROW (of `variants`), BETA, SE,
    Z = BETA / SE and N in the order of `variants`, and the counts of the matching. The statistics of a summit sumstats output
    are those that it reports, with the columns of summit.gwas.bundle.Bundle.scale: NOISE, SHARE (see
    summit.finemap.run.finemap_trait) and DEVIATION.

    `matched` (a dictionary, empty at first) keeps the matching of a summit sumstats output for its other traits."""
    from ..gwas.bundle import Bundle, parse_trait_spec
    from ..sumstats.sumstats import Sumstats
    spec = parse_trait_spec(path)
    if spec is not None and spec[1] is not None:
        matched = {} if matched is None else matched
        key = str(spec[0])
        if key not in matched:
            b = Bundle(spec[0])
            v = b.variants
            matched[key] = b, *_match(variants, v.SNP.to_numpy(), v.A1, v.A2, keep_ambiguous)
        b, rows, found, sign, counts = matched[key]
        t = b.traits.index(spec[1])
        beta, se, n = (np.asarray(b.array(name)[t], dtype=np.float64)[found] for name in ("beta", "se", "n"))
        table = pd.DataFrame({"ROW": rows, "BETA": sign * beta, "SE": se, "Z": sign * beta / se, "N": n})
        for name, values in zip(("NOISE", "SHARE", "DEVIATION"), b.scale(spec[1], b.variants.CHR.to_numpy()[found])):
            table[name] = values
        table = table[np.isfinite(table.BETA) & np.isfinite(table.SE)].reset_index(drop=True)
    else:
        stats = Sumstats.from_file(path, name=str(path), compute_diagnostics=False)
        rows, found, sign, counts = _match(variants, stats.snps, stats.a1, stats.a2, keep_ambiguous)
        beta, se = sign * stats.beta[found], stats.se[found]
        table = pd.DataFrame({"ROW": rows, "BETA": beta, "SE": se, "Z": beta / se, "N": stats.n[found]})
    if len(table) < 2:
        raise RegionError(f"fewer than two of the region's variants are in {path} with matching alleles")
    return table, dict(counts)


def _match(variants: pd.DataFrame, names, first, second, keep_ambiguous: bool):
    """(rows of `variants`, rows of the statistics, sign for the counted allele, counts of the matching)."""
    axis, report = dict(CHR="0", BP=0), {}
    theirs = pd.DataFrame({"SNP": names, "COUNTED": pd.Series(first).str.upper().to_numpy(),
                           "OTHER": pd.Series(second).str.upper().to_numpy(), **axis})
    ours = pd.DataFrame({"SNP": variants.SNP.astype(str).to_numpy(), "COUNTED": variants.COUNTED.str.upper().to_numpy(),
                         "OTHER": variants.OTHER.str.upper().to_numpy(), **axis})
    rows, found, flip = match_variants(ours, theirs, how="id", drop_ambiguous=not keep_ambiguous, report=report)
    report["n_turned"] = int(flip.sum())
    return rows, found, np.where(flip, -1.0, 1.0), report


def trait_tables(region: Region, sumstats: str | None = None, traits=None, *, reference: bool = False,
                 log=None) -> tuple[dict, bool]:
    """({trait: table for finemap_trait}, whether the matrix comes from the people of these statistics).

    Without `sumstats` the statistics are those `summit ldmatrix` wrote beside the matrix. `reference` says that the
    people of `sumstats` are not those of the matrix."""
    own = _own_statistics(region)
    if sumstats is None:
        if reference:
            raise RegionError("--reference-ld goes with --sumstats; the statistics beside the matrix are of the same people")
        if not own:
            raise RegionError(f"{region.prefix}.z.tsv is missing; give --sumstats, or make the matrix with --pheno")
        absent = [name for name in traits or () if name not in own]
        if absent:
            raise RegionError(f"{region.prefix}.z.tsv has no trait {', '.join(absent)}; it has {', '.join(own)}")
        return {name: table for name, table in own.items() if not traits or name in traits}, region.in_sample

    sources = trait_sources(sumstats, traits)
    in_sample = region.in_sample and not reference
    tables = {}
    for name, source in sources.items():
        table, counts = align_statistics(source, region.variants)
        if log:
            log.info(f"{name}: {len(table)} of the region's {len(region.variants)} variants in {source} "
                     f"({counts['n_turned']} on the other allele, {counts['n_allele_mismatch']} with other alleles left out)")
        if in_sample:
            _same_people(region, name, table, own.get(name), log)
        error = float((np.abs(table.Z) * table.DEVIATION).max()) if "DEVIATION" in table else 0.0
        if error > 0.2 and log:
            log.warn(f"{name}: the weights for relatives in these statistics move them by up to {error:.1f} standard errors from what "
                     "the LD gives; the least-squares statistics of the same run have no such error")
        tables[name] = table
    return tables, in_sample


def trait_sources(sumstats: str, traits=None) -> dict:
    """{trait: what align_statistics reads} for a text table (one trait) or a summit sumstats output PREFIX.sumstats[:TRAIT]."""
    from ..gwas.bundle import Bundle, parse_trait_spec
    spec = parse_trait_spec(sumstats)
    if spec is not None and spec[1] is None:                             # every trait of a summit sumstats output
        names = [name for name in Bundle(spec[0]).traits if not traits or name in traits]
        if not names:
            raise RegionError(f"{sumstats} has none of the traits {', '.join(traits)}")
        return {name: f"{spec[0]}:{name}" for name in names}
    if traits and len(traits) > 1:
        raise RegionError(f"{sumstats} holds one trait; give one name with --trait")
    from .. import utils
    return {traits[0] if traits else spec[1] if spec is not None else utils._phen_name_from_path(sumstats): sumstats}


def _own_statistics(region: Region) -> dict:
    path = region.prefix + ".z.tsv"
    if not os.path.isfile(path):
        return {}
    table = pd.read_csv(path, sep="\t", dtype={"SNP": str, "TRAIT": str}, keep_default_na=False, na_values=["", "NA"])
    if "TRAIT" not in table:                         # summit ldmatrix admixed: one trait
        table["TRAIT"] = "trait"
    table["ROW"] = pd.Index(region.variants.SNP).get_indexer(table.SNP)
    if (table.ROW < 0).any() or not region.variants.SNP.is_unique:
        raise RegionError(f"{path} and {region.prefix}.snps.tsv do not list the same variants")
    table["NOISE"] = table.TRAIT.map((region.info.get("relatives") or {}).get("inflation", {})).fillna(1.0)
    return {name: part.reset_index(drop=True) for name, part in table.groupby("TRAIT", sort=False)}


def _same_people(region: Region, name: str, table: pd.DataFrame, own: pd.DataFrame | None, log) -> None:
    """Stop when statistics given for in-sample LD cannot be of the people behind it."""
    largest = float(np.nanmax(table.N))
    if abs(largest / region.people - 1.0) > 0.01:
        raise RegionError(f"{name}: the statistics have N = {largest:.0f} and the LD matrix {region.people} people; make the "
                          "matrix from the people of the GWAS, or say --reference-ld if they are other people")
    if own is not None and not ("SHARE" in table and (table.SHARE != 1.0).any()):       # not after a whole-genome predictor
        both = (own.Z * np.sqrt(own.NOISE)).set_axis(own.ROW).reindex(table.ROW).to_numpy()
        given = (table.Z * np.sqrt(table.NOISE) if "NOISE" in table else table.Z).to_numpy()
        slope = float(both @ given) / float(both @ both)
        if np.corrcoef(both, given)[0, 1] < 0.999 or abs(slope - 1.0) > 0.01:
            raise RegionError(f"{name}: the statistics given differ from those of the matrix's own people (slope "
                              f"{slope:.3f}); the people, the covariates or the scale of the trait are not the same")
    if "CALLED" in region.variants and log:
        gap = 1.0 - float(region.variants.CALLED.to_numpy()[table.ROW].min()) / region.people
        if float(np.nanmax(np.abs(table.Z))) * gap > 0.2:
            log.warn(f"{name}: a variant lacks up to {gap:.1%} of its calls; statistics that leave those people out differ "
                     "from the LD matrix by up to that share of the strongest signal (the statistics that summit ldmatrix "
                     "--pheno writes do not)")
