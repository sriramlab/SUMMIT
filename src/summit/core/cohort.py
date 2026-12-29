"""The people of a genotype file with their traits and covariates."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from . import genotype, tables


@dataclass
class Cohort:
    """The people of a genotype file with their traits and covariates (one row per person of the file)."""
    files: genotype.BedFiles | genotype.PgenFiles
    bim: object
    n_fam: int
    table: tables.ParticipantTable | None
    traits: list
    covariates: tuple
    Y: np.ndarray                  # n_fam x P, NaN where missing
    C: np.ndarray                  # n_fam x k, NaN where missing
    rows: np.ndarray               # people kept: every covariate, and at least one trait when there are traits


@dataclass
class People:
    """The people of a genotype file with their covariates (one row per person of the file)."""
    fid: np.ndarray
    iid: np.ndarray
    covariates: tuple
    C: np.ndarray                  # people of the file x k, NaN where missing
    use: np.ndarray                # every covariate present, and in --keep


def read_people(files, covar: str | None = None, covariates: Sequence[str] | None = None,
                categorical: Sequence[str] = (), keep: str | None = None,
                missing: Sequence[str] = tables.DEFAULT_MISSING, log=None) -> People:
    """Read the sample list of the genotype files `files`, and align the covariate table and --keep to it."""
    fid, iid = genotype.read_samples(files)
    names, C = (), np.empty((fid.size, 0))
    if covar is not None:
        table = tables.read_table(covar, columns=covariates, categorical=categorical, missing=missing, label="--covar")
        C, counts = table.align(fid, iid)
        names = table.columns
        if log:
            log.info(f"covariates: {len(names)} column(s); {counts['matched']} of {table.n_rows} people are in the "
                     f"genotype files")
    use = np.all(np.isfinite(C), axis=1)
    if keep is not None:
        use &= tables.keep_mask(tables.read_keep(keep), fid, iid)
    return People(fid, iid, names, C, use)


def nobody(geno: str) -> tables.TableError:
    return tables.TableError(f"no one in {geno} has all of the data asked for; the tables are matched to the genotypes by "
                             "family and individual ID")


def read_cohort(geno: str, pheno: str | None, traits: Sequence[str] | None = None, covar: str | None = None,
                covariates: Sequence[str] | None = None, categorical: Sequence[str] = (), keep: str | None = None,
                missing: Sequence[str] = tables.DEFAULT_MISSING, log=None, what: str = "This step") -> Cohort:
    """Read the variant and sample lists of `geno`, and align the trait and covariate tables to its people."""
    files = genotype.resolve_genotypes(geno, what)
    bim = genotype.read_variants(files)
    people = read_people(files, covar, covariates, categorical, keep, missing, log)
    n_fam = people.fid.size
    ph, trait_names, Y_all, use = None, [], np.empty((n_fam, 0)), people.use
    if pheno is not None:
        ph = tables.read_table(pheno, columns=traits, missing=missing, label="--pheno")
        trait_names = list(ph.columns)
        if not trait_names:
            raise tables.TableError(f"{ph.source} has no trait columns")
        Y_all, counts = ph.align(people.fid, people.iid)
        if log:
            log.info(f"phenotypes: {len(trait_names)} column(s); {counts['matched']} of {ph.n_rows} people are in the "
                     f"genotype files")
        use = use & np.any(np.isfinite(Y_all), axis=1)
    if not use.any():
        raise nobody(geno)
    return Cohort(files, bim, n_fam, ph, trait_names, people.covariates, Y_all, people.C, np.flatnonzero(use))


def use_people_with_every_trait(cohort: Cohort, log=None) -> None:
    """Restrict cohort.rows to the people who have all of its traits, for analyses that need one set of people."""
    seen = np.isfinite(cohort.Y[cohort.rows])
    whole = seen.all(axis=1)
    if whole.all():
        return
    counts = seen.sum(axis=0)
    cohort.rows = cohort.rows[whole]
    if log is None or len(cohort.traits) < 2:
        return
    log.info(f"{cohort.rows.size} people have all {len(cohort.traits)} traits")
    fewer = [name for name, count in zip(cohort.traits, counts) if cohort.rows.size < 0.95 * count]
    if fewer:
        log.warn(f"more than 5% of the people with {', '.join(fewer[:5])}{' ...' if len(fewer) > 5 else ''} lack another "
                 "trait and are left out; run the traits separately to keep them")
