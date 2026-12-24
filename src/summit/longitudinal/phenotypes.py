"""From repeated readings of a trait to three phenotypes per person whose GWAS effects are effects on its level and change.

Reading t of person i, taken at time a (usually age), has s, the time since the person's first reading, and b, the time of
the first reading less its mean over people. The trait is

    y = mean + (g_level + r_level) + s (g_change + r_change) + b g_start + serial correlation + noise,

with g the genetic values of three functions of time (1, s, b), r a person's own level and change that genotypes do not
explain, and the mean a linear model of the covariates (each with an effect on level, change and start), a smooth curve of
time and the source of the reading. ``covariance`` gives V, the covariance of a person's readings, estimated once by
maximum likelihood without genotypes. With F the three functions at a person's readings,

    t = F'V^-1 (y - mean),   M = F'V^-1 F,   p = (mean of M over people)^-1 t.

t is the score of the person's genetic values and M its information, so a variant with effects beta = (level, change,
start) and genotype x changes E[p] by (mean M)^-1 M beta x, whose mean over people is beta x. An ordinary GWAS of the three
columns of p estimates beta in the trait's units, and their ordinary genetic covariance matrix is that of level, change and
start. People with one reading take part: they inform the level, and through D the change.

Times are counted from a person's first reading, not from their mean time: when what happened at one reading decides
whether there is another (a treated person leaves), s stays independent of the noise already recorded, and the likelihood
stays valid.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.design import covariate_design
from ..core.tables import TableError
from . import covariance as cov

FUNCTIONS = ("level", "change", "start")
SPLINE_COLUMNS = 3              # of the curve of time, beside its linear part
FIRST_PEOPLE = 20_000           # the first estimate of the covariance uses this many people, evenly spread
ROUNDS = 10                     # of the mean given the covariance and the covariance given the mean
SMALL_CHANGE = 0.01             # of -2 log likelihood between rounds: far below what one more parameter would explain
MIN_PEOPLE = 100


def names(trait: str) -> list[str]:
    return [f"{trait}_{function}" for function in FUNCTIONS]


@dataclass
class Phenotypes:
    """The phenotypes of one trait (one row per person analysed) and what was estimated from its readings, in the trait's
    units and the units of time of the table."""
    rows: np.ndarray             # which of the people given each row is
    values: np.ndarray           # people x functions
    functions: tuple             # ("level", "change", "start"), or without "start" when everyone starts at one time
    summary: dict = field(default_factory=dict)      # aggregates only


def curve(time: np.ndarray) -> np.ndarray:
    """The nonlinear part of a natural cubic spline of time, with knots at evenly spaced quantiles."""
    knots = np.unique(np.quantile(time, np.linspace(0.02, 0.98, SPLINE_COLUMNS + 2)))
    if knots.size < 3:
        return np.empty((time.size, 0))
    width = knots[-1] - knots[0]
    cube = [np.maximum(time - k, 0.0) ** 3 / width ** 2 for k in knots]
    d = [(c - cube[-1]) / (knots[-1] - k) for c, k in zip(cube, knots[:-1])]
    return np.column_stack([a - d[-1] for a in d[:-1]])


def _standardized(columns: np.ndarray) -> np.ndarray:
    sd = columns.std(axis=0)
    keep = sd > 1e-10 * np.maximum(np.abs(columns).max(axis=0, initial=0.0), 1e-300)
    return (columns[:, keep] - columns[:, keep].mean(axis=0)) / sd[keep]


class Mean:
    """The mean of the readings: person-level covariates C (people x r, the intercept first), each times every function of
    time, and columns Z that vary between readings. The person-level part is never expanded to readings."""

    def __init__(self, schedule: cov.Schedule, C: np.ndarray, Z: np.ndarray, b: np.ndarray, functions: int):
        self.schedule, self.C, self.Z, self.b, self.functions = schedule, C, Z, b, functions
        self.blocks = schedule.blocks()

    def take(self, people: np.ndarray) -> tuple["Mean", np.ndarray]:
        """The mean of some people (ascending positions), and the rows of their readings."""
        schedule, rows = self.schedule.take(people)
        return Mean(schedule, self.C[people], np.asfortranarray(self.Z[rows]), self.b[people], self.functions), rows

    def _three(self, t: np.ndarray, b: np.ndarray) -> np.ndarray:
        """F'x from [1, s]'x (first axis after people), adding the row of `start`, b times that of the level."""
        if self.functions == 2:
            return t
        return np.concatenate([t, (b[:, None] * t[:, 0].reshape(b.size, -1)).reshape(-1, 1, *t.shape[2:])], axis=1)

    def _information(self, V: cov.Covariance, b: np.ndarray) -> np.ndarray:
        """M = F'V^-1 F, people x functions x functions."""
        return self._three(self._three(V.M, b).transpose(0, 2, 1), b)

    def scores(self, parameters: cov.Parameters, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """F'V^-1 x of a vector of readings (people x functions), and M summed over people."""
        def one(block):
            V, b = cov.Covariance(block.schedule, parameters), self.b[block.people]
            return self._three(V.scores(x[block.readings]), b)[..., 0], self._information(V, b).sum(axis=0)

        t, M = zip(*map(one, self.blocks))
        return np.concatenate(t), sum(M)

    def fit(self, parameters: cov.Parameters, y: np.ndarray) -> np.ndarray:
        """Residuals of the generalized least squares fit of y."""
        Q, r, z = self.functions, self.C.shape[1], self.Z.shape[1]

        def equations(block):
            V = cov.Covariance(block.schedule, parameters)
            C, b, here = self.C[block.people], self.b[block.people], block.readings
            inner, t = V.products(np.column_stack([self.Z[here], y[here]]))
            t, M = self._three(t, b), self._information(V, b)
            A = np.zeros((Q * r + z, Q * r + z + 1))
            for q in range(Q):
                own = slice(q * r, (q + 1) * r)
                for k in range(q, Q):
                    A[own, k * r:(k + 1) * r] = C.T @ (C * M[:, q, k, None])
                A[own, Q * r:] = C.T @ t[:, q]
            A[Q * r:, Q * r:] = inner[:z]
            return A

        A = sum(map(equations, self.blocks))
        A, rhs = np.triu(A[:, :-1]) + np.triu(A[:, :-1], 1).T, A[:, -1]
        # columns may be collinear (a covariate that repeats the time): the fitted values do not depend on the solution
        scale = 1.0 / np.sqrt(np.maximum(np.diag(A), 1e-300))
        values, vectors = np.linalg.eigh(A * scale * scale[:, None])
        keep = values > 1e-9 * values[-1]
        solution = scale * (vectors[:, keep] @ ((vectors[:, keep].T @ (scale * rhs)) / values[keep]))
        effects = solution[:Q * r].reshape(Q, r).T

        def residuals(block):
            s, person = block.schedule, self.C[block.people] @ effects       # each person's level, change and start
            level = person[:, 0] + (self.b[block.people] * person[:, 2] if Q == 3 else 0.0)
            here = block.readings
            return y[here] - self.Z[here] @ solution[Q * r:] - level[s.person] - s.since * person[s.person, 1]

        return np.concatenate(list(map(residuals, self.blocks)))


def _covariance(mean: Mean, y: np.ndarray, serial: bool) -> tuple[cov.Parameters, int, bool]:
    """Maximum likelihood estimates of the covariance of the readings: the mean given the covariance and the covariance
    given the mean, in turn. A search among some of the people gives a start; everybody then takes Newton steps from
    there, with the curvature of the likelihood of those same people."""
    some, y_some = mean, y
    if mean.schedule.people > 1.5 * FIRST_PEOPLE:
        some, rows = mean.take(np.linspace(0, mean.schedule.people - 1, FIRST_PEOPLE).astype(np.int64))
        y_some = y[rows]
    guess = cov.Parameters(np.diag([0.6, 0.05]), np.full(mean.schedule.sources, 0.3), 0.1 if serial else 0.0, 0.5)
    r = some.fit(guess, y_some)
    variance = float(r @ r) / r.size
    guess = cov.Parameters(guess.D * variance, guess.noise * variance, guess.serial * variance, guess.tau)
    first = cov.Likelihood(some.blocks, r, serial)
    guess = first.maximize(guess).parameters
    evaluations = 0
    for _ in range(ROUNDS):
        likelihood = cov.Likelihood(mean.blocks, mean.fit(guess, y), serial)
        found = likelihood.refine(guess, first.curvature(guess), SMALL_CHANGE)
        guess, evaluations = found.parameters, evaluations + found.evaluations
        if found.steps == 0:
            break
    return guess, evaluations, found.converged and found.steps == 0


def phenotypes(trait: str, y: np.ndarray, time: np.ndarray, person: np.ndarray, covariates: np.ndarray,
               source: np.ndarray | None = None, sources: tuple = (), extra: np.ndarray | None = None,
               serial: bool = True, log=None) -> Phenotypes:
    """The phenotypes of a trait from readings ``y`` at ``time`` of ``person`` (a row of ``covariates``, which has one row
    per person and no missing value). ``source`` codes the source of each reading, named in ``sources``; ``extra`` holds
    covariates of the readings. All values are finite."""
    order = np.lexsort((time, person))
    y, time, person = y[order], time[order], person[order]
    begins = np.flatnonzero(np.diff(person, prepend=-1))
    rows = person[begins]
    start = np.r_[begins, person.size]
    first = time[begins]
    since = time - np.repeat(first, np.diff(start))
    several = np.add.reduceat(since > 0, begins) > 0
    if rows.size < MIN_PEOPLE or several.sum() < MIN_PEOPLE:
        raise TableError(f"trait {trait!r}: {rows.size} people have readings, {int(several.sum())} of them at two or more "
                         f"times; its change over time needs at least {MIN_PEOPLE} such people")
    b = first - first.mean()
    unit_y, unit_s, unit_b = float(y.std()), float(np.sqrt(np.mean(since[since > 0] ** 2))), float(b.std())
    if unit_y == 0:
        raise TableError(f"trait {trait!r} has the same value at every reading")
    functions = 3 if unit_b > 1e-6 * unit_s else 2
    code = np.zeros(y.size, dtype=np.int64)
    if source is not None:
        present, code = np.unique(source[order], return_inverse=True)
        sources = tuple(sources[k] for k in present)
    schedule = cov.Schedule(start, since / unit_s, code, max(len(sources), 1))
    b = b / unit_b if functions == 3 else b
    began = b[schedule.person]
    columns = [curve(time), schedule.since ** 2, (code[:, None] == np.arange(1, schedule.sources)).astype(float)]
    if functions == 3:
        columns += [began ** 2, began * schedule.since]
    if extra is not None:
        columns.append(extra[order])
    Z = np.asfortranarray(_standardized(np.column_stack(columns)))
    design = covariate_design(covariates[rows])
    if log and design.dropped:
        log.info(f"{trait}: {len(design.dropped)} covariate(s) constant or collinear among its people; left out")
    mean = Mean(schedule, design.design, Z, b, functions)
    y = (y - y.mean()) / unit_y

    guess, evaluations, converged = _covariance(mean, y, serial)
    t, information = mean.scores(guess, mean.fit(guess, y))
    unit = unit_y / np.array([1.0, unit_s, unit_b][:functions])
    values = rows.size * np.linalg.solve(information, t.T).T * unit
    used = FUNCTIONS[:functions]

    # what the readings say, in the units of the table (aggregates only)
    D = guess.D * np.outer(unit[:2], unit[:2])
    kappa, tau = guess.serial * unit_y ** 2, guess.tau * unit_s
    follow_up = float((time[start[1:] - 1] - first)[several].mean())
    drift = -2.0 * kappa * np.expm1(-follow_up / tau) / follow_up ** 2       # of the serial process, per unit of time
    spread = values.var(axis=0)
    summary = {
        "people": int(rows.size), "people_with_change": int(several.sum()), "readings": int(y.size),
        "functions": list(used),
        "start_mean": float(first.mean()), "start_sd": unit_b,
        "follow_up_mean": follow_up,
        "person_covariance": {"level": float(D[0, 0]), "level_change": float(D[0, 1]), "change": float(D[1, 1])},
        "noise_variance": {name: float(v * unit_y ** 2) for name, v in zip(sources or ("readings",), guess.noise)},
        "serial_variance": float(kappa),
        "serial_time": float(tau) if serial else None,
        # between people, without the noise of a reading: of the trait at one time, and of its change per unit of time over the
        # mean follow-up. The readings settle these better than how much of them is serial correlation.
        "true_variance": {"level": float(D[0, 0] + kappa), "change": float(D[1, 1] + drift)},
        "phenotype_variance": {name: float(v) for name, v in zip(used, spread)},
        "excess_kurtosis": {name: float(v) for name, v in zip(used, _kurtosis(values))},
        "converged": converged, "evaluations": evaluations,
    }
    return Phenotypes(rows, values, used, summary)


def _kurtosis(values: np.ndarray) -> np.ndarray:
    z = values - values.mean(axis=0)
    return (z ** 4).mean(axis=0) / (z ** 2).mean(axis=0) ** 2 - 3.0


# ----------------------------------------------------------------------------------------------------------- the step
def _source_codes(table, column: str) -> tuple[np.ndarray, tuple]:
    """The source of each reading as a code (-1 when missing) and the sources, from the indicators of the table."""
    levels = table.categorical[column]
    held = {name: table.values[:, k] for k, name in enumerate(table.columns)}
    code, reference = None, None
    for k, _ in enumerate(levels):
        indicator = held.get(f"{column}[{k}]")
        if indicator is None:
            reference = k
        elif code is None:
            code = np.where(np.isnan(indicator), -1, np.where(indicator == 1, k, -2))
        else:
            code[indicator == 1] = k
    if code is None:
        return np.zeros(table.n_readings, dtype=np.int64), tuple(levels)
    return np.where(code == -2, reference, code).astype(np.int64), tuple(levels)


def run(*, geno: str, readings: str, time: str, out: str, source: str | None = None, traits=None, reading_covariates=(),
        covar: str | None = None, covariates=None, categorical=(), keep: str | None = None, missing=None,
        serial: bool = True, argv=(), quiet: bool = False) -> None:
    """Read the tables, make the phenotypes of every trait, and write OUT.pheno.tsv (participant-level) and
    OUT.longitudinal.json (aggregates)."""
    from ..core import genotype, io as core_io, tables
    from ..core.cohort import nobody, read_people
    from ..core.log import RunLog
    from .cli import KIND, PHENOTYPES, RECORD, SCHEMA

    missing = tables.DEFAULT_MISSING if missing is None else missing
    log = RunLog(out, command="longitudinal", argv=argv, quiet=quiet)
    try:
        people = read_people(genotype.resolve_genotypes(geno, "summit longitudinal"), covar, covariates, categorical, keep,
                             missing, log)
        named = [time, *([source] if source else []), *reading_covariates]
        columns = None if traits is None else [*named, *(t for t in traits if t not in named)]
        table = tables.read_repeated(readings, columns=columns, categorical=[source] if source else (), missing=missing,
                                     label="--readings")
        absent = [name for name in (time, *reading_covariates) if name not in table.columns]
        if absent:
            raise TableError(f"{table.source}: no column named {', '.join(map(repr, absent))}")
        own = {name for name in table.columns if source and name.startswith(f"{source}[")}
        traits = [name for name in table.columns if name not in {*named, *own}]
        if not traits:
            raise TableError(f"{table.source} has no trait columns")
        person, counts = table.align(people.fid, people.iid)
        log.info(f"readings: {table.n_readings} rows of {table.n_rows} people, {len(traits)} trait(s); {counts['matched']} "
                 "people are in the genotype files")
        code, sources = _source_codes(table, source) if source else (None, ())
        when = table.column(time)
        extra = np.column_stack([table.column(n) for n in reading_covariates]) if reading_covariates else None
        use = (person >= 0) & np.isfinite(when)
        use[use] = people.use[person[use]]
        if code is not None:
            use &= code >= 0
        if extra is not None:
            use &= np.isfinite(extra).all(axis=1)
        if not use.any():
            raise nobody(geno)

        columns, record = {}, {}
        for name in traits:
            y = table.column(name)
            rows = np.flatnonzero(use & np.isfinite(y))
            result = phenotypes(name, y[rows], when[rows], person[rows], people.C, None if code is None else code[rows],
                                sources, None if extra is None else extra[rows], serial, log)
            record[name] = summary = result.summary
            for q, function in enumerate(result.functions):
                values = np.full(people.fid.size, np.nan)
                values[result.rows] = result.values[:, q]
                columns[f"{name}_{function}"] = values
            log.info(f"{name}: {summary['people']} people, {summary['readings']} readings, "
                     f"{summary['people_with_change']} people read at two or more times")
            log.info(f"{name}: SD between people {np.sqrt(summary['true_variance']['level']):.4g} at one time and "
                     f"{np.sqrt(summary['true_variance']['change']):.4g} in the change per unit of {time} over a follow-up of "
                     f"{summary['follow_up_mean']:.3g}, without the noise of a reading")
            if not summary["converged"]:
                log.warn(f"{name}: the covariance of the readings had not converged; its estimates are approximate")
        _write_table(out + PHENOTYPES, people, columns)
        header = core_io.make_header(
            KIND, SCHEMA, command="longitudinal", content=core_io.SHAREABLE, time=time, covariates=list(people.covariates),
            serial=serial, traits=record,
            counts={f"{name}: {label}": s[key] for name, s in record.items()
                    for key, label in (("people", "people with readings"),
                                       ("people_with_change", "people with readings at two or more times"))})
        core_io.write_json(out + RECORD, header)
        log.info(f"wrote {out + PHENOTYPES} (participant-level: keep it with the data) and {out + RECORD} (aggregates)")
        log.close("done")
    except BaseException as error:
        log.close("failed", error=f"{type(error).__name__}: {error}")
        raise


def _write_table(path: str, people, columns: dict) -> None:
    import pandas as pd

    from ..core.io import atomic_path

    table = pd.DataFrame({"FID": people.fid, "IID": people.iid, **columns})
    rows = np.isfinite(np.column_stack(list(columns.values()))).any(axis=1)
    with atomic_path(path) as tmp:
        table[rows].to_csv(tmp, sep="\t", index=False, na_rep="NA", float_format="%.9g")
