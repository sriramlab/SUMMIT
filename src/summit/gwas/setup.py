"""Everything the genotype pass needs that does not depend on genotypes: the people analysed and their order, the
trait-missingness atoms and anchor groups, per-trait covariate designs and residualized traits, and the null models of
the traits with a score test (the logistic model of binary traits, or another family of summit.gwas.families).

People are analysed when they have every covariate and at least one trait. Traits keep their own missing values.
People are ordered by anchor group, then atom (people with the same pattern of missing traits), then .fam order, so that
each atom and each group is a contiguous range. A group's products are shared by every trait its anchor pattern
observes; people whose pattern differs from their anchor's are corrected individually (section 9.6 of the design notes).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ..core import design as core_design
from ..core import genotype as core_genotype
from ..core import tables as core_tables
from ..core.cohort import read_cohort
from . import families as families_mod


@dataclass
class TraitDesign:
    name: str
    model: str                     # "linear", or the score-test family of the trait ("logistic")
    n: int
    design_rank: int               # covariate columns kept, including the intercept (SUMMIT's COV_RANK is this minus 1)
    dropped: tuple[str, ...]
    n_cases: int | None = None
    n_controls: int | None = None
    residual_variance: float | None = None      # of the trait after its covariates: the unit of its h2 and covariances


@dataclass
class Setup:
    files: core_genotype.BedFiles | core_genotype.PgenFiles
    bim: object
    n_fam: int
    rows: np.ndarray               # .fam row of each analysis position
    row_byte: np.ndarray
    row_shift: np.ndarray
    traits: list
    designs: list
    Y: np.ndarray                  # n x P values (binary traits coded 0/1), NaN where missing
    obs: np.ndarray                # n x P bool
    atom_start: np.ndarray         # A + 1
    O: np.ndarray                  # A x P uint8: atom observes trait
    group_start: np.ndarray        # G + 1
    OG: np.ndarray                 # G x P uint8: anchor pattern of group
    corr_ptr: np.ndarray           # n + 1
    corr_trait: np.ndarray
    corr_sign: np.ndarray
    corr_rows: list                # per trait: (positions, signs) where the person differs from the anchor
    cov_names: tuple
    Cc: np.ndarray                 # n x k standardized covariates (no intercept), float64
    Z: np.ndarray                  # n x K = [1, Cc]
    colmask: np.ndarray            # P x K uint8 columns kept per trait
    H: np.ndarray                  # P x K x K masked (identity on dropped columns)
    Hinv: np.ndarray
    Ytilde: np.ndarray             # n x P residuals within each trait's people, 0 elsewhere
    yPy: np.ndarray
    n_trait: np.ndarray
    logistic: np.ndarray           # P bool
    log_index: np.ndarray          # indices of logistic traits
    score: list = field(default_factory=list)  # families_mod.ScoreModels of each family with traits, in registry order
    derived: dict = field(default_factory=dict)        # trait -> what its family made of it (Family.derive), if anything
    digest_inputs: list = field(default_factory=list)  # arrays that identify the inputs of the derived traits

    @property
    def n(self) -> int:
        return int(self.rows.size)

    @property
    def P(self) -> int:
        return len(self.traits)


def prepare(geno: str, pheno: str, traits: Sequence[str] | None, covar: str | None,
            covariates: Sequence[str] | None = None, categorical: Sequence[str] = (), keep: str | None = None,
            binary: bool | Sequence[str] | None = False, missing: Sequence[str] = core_tables.DEFAULT_MISSING,
            anchor_min: int = 512, log=None, families: dict | None = None, family_options: dict | None = None,
            threads: int = 1) -> Setup:
    """binary: False (linear model only), True (the logistic model too for every trait coded 0/1 or 1/2), or the
    names of the traits that get it; None is False for a command without tests. families: {family name: trait names} for other registered score-test families
    (every trait keeps its linear model too). A family whose traits have companion columns (NAME_time for an event time) takes
    True for every trait of the table that has them. family_options: {family name: {option: value}}."""
    families, family_options = dict(families or {}), family_options or {}
    read, companion_of = companion_columns(pheno, traits, families)
    cohort = read_cohort(geno, pheno, read, covar, covariates, categorical, keep, missing, log, "summit sumstats")
    files, bim, n_fam, trait_names, cov_names = (cohort.files, cohort.bim, cohort.n_fam, cohort.traits,
                                                 cohort.covariates)
    ph, Y_all, C_all, rows0 = cohort.table, cohort.Y, cohort.C, cohort.rows
    companions, extra_of = {}, {}
    if companion_of:
        trait_names, Y_all, rows0, companions, extra_of = with_companions(trait_names, Y_all, rows0, companion_of, families, log)
        _refuse_code_among_times(pheno, missing, ph, list(companion_of))
        ph = ph.select([name for name in ph.columns if name in trait_names and name not in companions])
    if rows0.size < 10:
        raise core_tables.TableError(f"only {rows0.size} people have every covariate and at least one trait")
    if log and binary is not None and not families:
        _name_event_times(trait_names, log)
    model_of = {}
    chosen = [("logistic", select_binary(ph, binary, log, others=any(bool(v) for v in families.values())))]
    chosen += [(f, list(v)) for f, v in families.items()]
    for family_name, names_f in chosen:
        family = families_mod.get(family_name)
        for name in names_f:
            if name not in trait_names:
                kind = "binary trait" if family_name == "logistic" else f"{family_name} trait"
                raise core_tables.TableError(f"{kind} {name!r} is not among the traits analyzed")
            if model_of.get(name, family_name) != family_name:
                raise core_tables.TableError(f"trait {name!r} is given to the {model_of[name]} and {family_name} "
                                             "models; give it one")
            model_of[name] = family_name
    logistic = np.array([model_of.get(name) == "logistic" for name in trait_names], dtype=bool)
    Yr = Y_all[rows0]
    for t, name in enumerate(trait_names):
        if name in model_of:
            Yr[:, t] = families_mod.get(model_of[name]).code(Yr[:, t], name)
    obs_r = np.isfinite(Yr)

    # atoms (identical missingness patterns), numbered by decreasing size; anchors are the atoms of at least
    # anchor_min people (at least one), and every atom joins the anchor nearest in Hamming distance
    key = np.packbits(obs_r, axis=1)
    _, atom, asize = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    atom = atom.ravel()
    order_size = np.argsort(-asize, kind="stable")
    rank_of = np.empty_like(order_size)
    rank_of[order_size] = np.arange(order_size.size)
    atom = rank_of[atom]
    asize = asize[order_size]
    first = np.zeros(asize.size, np.int64)
    first[atom[::-1]] = np.arange(atom.size)[::-1]
    usig = obs_r[first]
    nbig = max(1, int((asize >= anchor_min).sum()))
    dist = (usig[:, None, :] != usig[None, :nbig, :]).sum(2)
    anchor_of = np.argmin(dist, axis=1)
    anchor_of[:nbig] = np.arange(nbig)
    order = np.lexsort((rows0, atom, anchor_of[atom]))
    rows = rows0[order]
    atom_s = atom[order]
    change = np.r_[0, np.flatnonzero(np.diff(atom_s)) + 1, atom_s.size]
    atom_start = change.astype(np.int32)
    O = usig[atom_s[atom_start[:-1]]].astype(np.uint8)
    obs = obs_r[order]
    Y = Yr[order]
    group_s = anchor_of[atom_s]
    gchange = np.r_[0, np.flatnonzero(np.diff(group_s)) + 1, group_s.size]
    group_start = gchange.astype(np.int32)
    gids = group_s[gchange[:-1]]
    OG = usig[gids].astype(np.uint8)
    group_of_row = np.repeat(np.arange(gids.size), np.diff(gchange))
    differs = obs != OG[group_of_row].astype(bool)
    corr_rows = []
    for t in range(len(trait_names)):
        ix = np.flatnonzero(differs[:, t]).astype(np.int64)
        corr_rows.append((ix, np.where(obs[ix, t], 1, -1).astype(np.int8)))
    per_row = differs.sum(1)
    corr_ptr = np.r_[0, np.cumsum(per_row)].astype(np.int64)
    r_idx, t_idx = np.nonzero(differs)
    corr_trait = t_idx.astype(np.int32)
    corr_sign = np.where(obs[r_idx, t_idx], 1, -1).astype(np.int8)
    n = rows.size
    if log:
        log.info(f"{n} people analyzed; {atom_start.size - 1} pattern(s) of missing traits in "
                 f"{group_start.size - 1} group(s) of people with the same covariate design; "
                 f"{int(per_row.sum())} individual corrections")

    # covariates standardized over the analysed people; the intercept is column 0
    C = C_all[rows]
    k = C.shape[1]
    mean = C.mean(0) if k else np.empty(0)
    sd = C.std(0) if k else np.empty(0)
    sd_safe = np.where(sd > 0, sd, 1.0)
    Cc = (C - mean) / sd_safe if k else np.empty((n, 0))
    Z = np.column_stack([np.ones(n), Cc])
    K = Z.shape[1]
    names = ("intercept",) + tuple(cov_names)
    P = len(trait_names)
    colmask = np.zeros((P, K), np.uint8)
    H = np.zeros((P, K, K))
    Hinv = np.zeros((P, K, K))
    Ytilde = np.zeros((n, P))
    yPy = np.zeros(P)
    n_trait = obs.sum(0).astype(np.int64)
    for t, name in enumerate(trait_names):
        if n_trait[t] < K + 2:
            raise core_tables.TableError(f"trait {name!r} has {int(n_trait[t])} people, too few for {K} covariate columns")
    designs = [None] * P
    first_of, pattern = missing_patterns(obs)
    derived, digest_inputs = {}, []
    strata = strata_codes(C, cov_names, {key for options in family_options.values() for key in options.get("strata") or ()})
    given = lambda t, s: {key: values[rows][s] for key, values in companions[trait_names[t]].items()}

    def make(first: int, t: int) -> tuple:                     # a trait whose linear model reads what its family makes of it
        s, family = obs[:, first], families_mod.get(model_of[trait_names[t]])
        Zs = Z[s]
        kept = core_design.independent_columns(Zs, first=0)
        return kept, family.derive(trait_names[t], Zs[:, kept[1:]], [names[c] for c in kept[1:]], Y[s, t], given(t, s), extra_of[trait_names[t]],
                                   None if strata is None else np.unique(strata[s], return_inverse=True)[1],
                                   family_options.get(family.name, {}))
    made_of = _in_parallel(make, [(first, t) for d, first in enumerate(first_of) for t in np.flatnonzero(pattern == d)
                                  if trait_names[t] in companions], threads, 40 * n * K,
                           {families_mod.get(model_of[name]) for name in companions})
    for d, first in enumerate(first_of):                       # the traits of one pattern share the design
        s, sharing = obs[:, first], np.flatnonzero(pattern == d)
        Zs = Z[s]
        kept = next((made_of[first, t][0] for t in sharing if (first, t) in made_of), None)
        if kept is None:
            kept = core_design.independent_columns(Zs, first=0)
        Zk = Zs if kept.size == K else Zs[:, kept]
        for t in sharing:
            name = trait_names[t]
            if name not in companions:
                continue
            family, made = families_mod.get(model_of[name]), made_of.pop((first, t))[1]
            digest_inputs += family.digest(Y[s, t], given(t, s)) + [_options_array(family_options.get(family.name, {}))]
            if made is None:
                continue
            derived[name] = made
            for q, suffix in enumerate([None, *extra_of[name]]):
                Y[s, t if suffix is None else trait_names.index(f"{name}_{suffix}")] = made.residuals[:, q]
            if log:
                log.info(family.derived_message(name, made))
        gram = Zk.T @ Zk
        Ht = np.eye(K)
        Ht[np.ix_(kept, kept)] = gram
        inverse = np.linalg.inv(Ht)
        residual = core_design.residuals(Zk, Y[np.ix_(s, sharing)], gram)
        dropped = tuple(names[j] for j in range(1, K) if j not in kept)
        for t, res in zip(sharing, residual.T):
            name = trait_names[t]
            colmask[t, kept] = 1
            H[t], Hinv[t] = Ht, inverse
            Ytilde[s, t] = res
            yPy[t] = float(res @ res)
            designs[t] = TraitDesign(name, model_of.get(name, "linear"), int(n_trait[t]), int(kept.size), dropped,
                                     residual_variance=float(yPy[t] / (n_trait[t] - kept.size)))
            if name in model_of:
                families_mod.get(model_of[name]).annotate(designs[t], Y[s, t])
    for design in designs:
        if log and design.dropped:
            log.info(f"trait {design.name!r}: covariate(s) {', '.join(design.dropped)} constant or collinear among its "
                     "people; left out")

    setup = Setup(files, bim, n_fam, rows, (rows >> 2).astype(np.uint32), ((rows & 3) << 1).astype(np.uint8),
                  trait_names, designs, Y, obs, atom_start, O, group_start, OG, corr_ptr, corr_trait, corr_sign,
                  corr_rows, tuple(cov_names), Cc, np.ascontiguousarray(Z), colmask, H, Hinv, Ytilde, yPy, n_trait,
                  logistic, np.flatnonzero(logistic), derived=derived, digest_inputs=digest_inputs)
    for family in families_mod.registered():
        index = np.array([t for t, name in enumerate(trait_names) if model_of.get(name) == family.name], dtype=np.int64)
        if index.size:
            setup.score.append(families_mod.prepare_models(setup, family, index, names, log))
    return setup


def _name_event_times(traits: Sequence[str], log) -> None:
    """Say when traits have the companion columns of a family that was not asked for (NAME and NAME_time)."""
    for family in families_mod.registered():
        needed = [suffix for suffix, required in family.companions if required]
        like = [name for name in traits if needed and all(f"{name}_{suffix}" in traits for suffix in needed)]
        if like:
            log.info(f"{', '.join(like[:5])}{', ...' if len(like) > 5 else ''}: columns NAME_{needed[0]} are there too; the keyword {family.name} "
                     "analyzes them as event times, and without it every column is a trait of its own")


def _in_parallel(make, jobs: list, threads: int, bytes_each: int, families: set) -> dict:
    """{job: make(*job)}, several at a time within the threads and a quarter of the free memory. BLAS uses one thread in each, so
    the results do not depend on the number of threads."""
    if not jobs:
        return {}
    from concurrent.futures import ThreadPoolExecutor

    from threadpoolctl import threadpool_limits

    from ..core.runtime import memory_budget

    workers = max(1, min(int(threads), len(jobs), int(0.25 * memory_budget(None) // max(bytes_each, 1))))
    with threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(max(1, int(threads))) as pool:
        for family in families:
            family.warm_up(pool)
    with threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(workers) as pool:
        return dict(zip(jobs, pool.map(lambda job: make(*job), jobs)))


def companion_columns(pheno: str, traits: Sequence[str] | None, families: dict) -> tuple:
    """For families whose traits have companion columns: the columns to read (None for all), and {companion column: (trait,
    suffix)}. `families` is changed in place: True becomes the list of the traits that have the family's required columns."""
    with_columns = {name: families_mod.get(name) for name in families if families_mod.get(name).companions}
    if not with_columns:
        return traits, {}
    header = core_tables._header(pheno, f"table {pheno}")[0]              # as the table reader takes it
    companion_of = {}
    for name_f, family in with_columns.items():
        required = [suffix for suffix, needed in family.companions if needed]
        if families[name_f] is True:
            families[name_f] = [c for c in header if all(f"{c}_{suffix}" in header for suffix in required)
                                and (traits is None or c in traits)]
            if not families[name_f]:
                wanted = " and ".join(f"NAME_{suffix}" for suffix in required)
                unknown = [name for name in traits or () if name not in header]
                raise core_tables.TableError(
                    f"{pheno} has no column {', '.join(unknown)}" if unknown else
                    f"{family.name} traits were asked for, but no trait NAME of {pheno} has a column {wanted}")
        families[name_f] = list(families[name_f])
        for name in families[name_f]:
            for suffix, needed in family.companions:
                column = f"{name}_{suffix}"
                if column in header:
                    companion_of[column] = (name, suffix)
                elif needed:
                    raise core_tables.TableError(f"{family.name} trait {name!r} needs the column {column} in {pheno}")
    for names_f in (families[name] for name in with_columns):
        for column in set(names_f) & set(companion_of):
            raise core_tables.TableError(f"the columns {companion_of[column][0]}, {column} and those of {column} overlap: {column} belongs to "
                                         f"{companion_of[column][0]} and is a trait with columns of its own; rename one")
    read = traits if traits is None else [*traits, *(c for c in companion_of if c not in traits)]
    return read, companion_of


def _refuse_code_among_times(pheno: str, missing: Sequence[str], table, columns: list) -> None:
    """-9 means a missing value unless the user chose the list of such values. A column with other values below 0, such as times
    counted from enrollment, may hold it as a value: stop, and let the user say which it is."""
    if tuple(missing) != core_tables.DEFAULT_MISSING:
        return
    below = [name for name in columns if (table.values[:, table.columns.index(name)] < 0).any()]
    if not below:
        return
    read = core_tables.read_table(pheno, columns=below, missing=[m for m in missing if m != "-9"], label="--pheno")
    for name, count in zip(below, (read.values == -9).sum(axis=0)):
        if count:
            raise core_tables.TableError(f"{name} has values below 0, and {int(count)} of its entries are -9, which counts as missing unless "
                                         "--missing-values is given. Add --missing-values NA if -9 is a time in this column, or "
                                         "--missing-values NA,-9 if it is missing")


def with_companions(trait_names: list, Y_all: np.ndarray, rows0: np.ndarray, companion_of: dict, families: dict, log=None) -> tuple:
    """Take the companion columns out of the traits, make a person lack a trait whose companions they lack, and add the
    traits that a family makes beside a trait (for the same people; filled in later). Returns the trait names, their values,
    the people analysed, {trait: {suffix: values}} and {trait: suffixes of the traits added beside it}."""
    position = {name: i for i, name in enumerate(trait_names)}
    companions: dict = {}
    for column, (name, suffix) in companion_of.items():
        companions.setdefault(name, {})[suffix] = Y_all[:, position[column]]
    family_of = {name: families_mod.get(f) for f, names_f in families.items() for name in names_f if name in companions}
    absent = [name for name in companions if name not in position]
    if absent:
        raise core_tables.TableError(f"trait {absent[0]!r} is not among the traits analyzed")
    kept = [name for name in trait_names if name not in companion_of]
    values = {name: Y_all[:, position[name]] for name in kept}
    for name, family in family_of.items():
        coded = family.code(values[name], name)
        for sentence in family.examine(name, coded[rows0], {key: v[rows0] for key, v in companions[name].items()}):
            if log:
                log.warn(f"trait {name!r}: {sentence}")
        values[name] = family.with_companions(coded, name, companions[name])
    rows0 = rows0[np.isfinite(np.column_stack([values[name] for name in kept])[rows0]).any(axis=1)]
    names, columns, extra_of = [], [], {}
    for name in kept:
        names.append(name)
        columns.append(values[name])
        if name in family_of:
            extra_of[name] = family_of[name].extra_traits(name, values[name][rows0], {k: v[rows0] for k, v in companions[name].items()})
            for suffix in extra_of[name]:
                if f"{name}_{suffix}" in kept:
                    raise core_tables.TableError(f"the table has a column {name}_{suffix}, the name of a trait that is made from {name!r}")
                names.append(f"{name}_{suffix}")
                columns.append(np.where(np.isfinite(values[name]), 0.0, np.nan))
    return names, np.column_stack(columns), rows0, companions, extra_of


def _options_array(options: dict) -> np.ndarray:
    """The options of a family as numbers, so that parts made with other options do not merge."""
    import hashlib
    import json

    return np.frombuffer(hashlib.sha256(json.dumps(options, sort_keys=True, default=str).encode()).digest(), dtype=np.uint8).astype(float)


def strata_codes(C: np.ndarray, cov_names: Sequence[str], wanted) -> np.ndarray | None:
    """One code per person for the levels of the covariates named in `wanted` (a column NAME, or the columns NAME[level] of a
    categorical covariate); None when no covariate is named."""
    if not wanted:
        return None
    columns = []
    for name in sorted(wanted):
        found = [j for j, c in enumerate(cov_names) if c == name or c.startswith(f"{name}[")]
        if not found:
            raise core_tables.TableError(f"--strata {name}: not among the covariates ({', '.join(cov_names[:8])}"
                                         f"{' ...' if len(cov_names) > 8 else ''})")
        columns += found
    levels, codes = np.unique(C[:, columns], axis=0, return_inverse=True)
    if len(levels) > 50:
        raise core_tables.TableError(f"--strata gives {len(levels)} groups of people; name covariates with a few levels")
    return codes.ravel()


def missing_patterns(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The distinct columns of `obs` (people x traits, True where the trait is observed): the first trait of each, and
    which of them each trait has."""
    _, first, of = np.unique(np.packbits(obs, axis=0), axis=1, return_index=True, return_inverse=True)
    return first, of.ravel()


def select_binary(table: core_tables.ParticipantTable, binary: bool | Sequence[str], log=None, others: bool = False) -> list:
    """Traits that get the logistic model (see prepare). `others`: another family has traits, so none here is no error."""
    if binary is not True and binary:
        return list(binary)
    coded = []
    for name in table.columns:
        values = table.column(name)
        observed = set(np.unique(values[np.isfinite(values)]).tolist())
        if len(observed) == 2 and (observed <= {0.0, 1.0} or observed <= {1.0, 2.0}):
            coded.append(name)
    if not binary:
        if coded and log and binary is not None:
            log.info(f"{len(coded)} trait(s) coded as case/control ({', '.join(coded[:5])}"
                     f"{', ...' if len(coded) > 5 else ''}) get the linear-probability model only; add the keyword "
                     "binary for logistic tests")
        return []
    if not coded and others:
        return []
    if not coded:
        raise core_tables.TableError("binary was asked for, but no trait is coded 0/1 (or PLINK's 1/2)")
    others = len(table.columns) - len(coded)
    if others and log:
        log.info(f"{others} trait(s) are not coded 0/1 or 1/2 and get the linear model only")
    return coded
