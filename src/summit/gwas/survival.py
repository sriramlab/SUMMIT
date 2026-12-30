"""Event times: the null Cox model with late entry, its residuals, and what converts their heritability.

A person has a status d (1 an event, 0 none), an exit time T (the event, or the end of follow-up) and an entry time e, and
is at risk on (e, T]. With covariates z, a_i = exp(z_i'c) and S0(t) the sum of a over the people at risk at t, the null
model has the baseline increments d_k / S0(t_k) at the distinct event times t_k (Breslow's form; Efron's spreads the
people tied at t_k over the d_k steps), the cumulative hazard H_i that person i accrues while at risk, and the residual

    r_i = d_i - H_i,     sum_i r_i = 0,     Z'r = 0.

r is the score of the partial likelihood for a term added to a person's linear predictor, so U = x'r is the score of a
variant x. Its information in the engine's form is x'Wx - |C'x|^2 with W = diag(H) and C = W Z L^-T over an intercept and
the covariates (summit.gwas.families): never below the exact information of the partial likelihood, and equal to it when
the frequency of the allele does not drift along the time axis in a way that the covariates leave unexplained.

The linear model of a survival trait is fitted to r, and `summit fit` then estimates h2_r, the share of the variance of r
that the variants explain. That share depends on follow-up. Under the model

    hazard of person i at t = lambda0(t) exp(z_i'c + g_i + f_i),

with g the genetic value (variance vg) and f what else makes people differ in risk without being in the model (normal,
variance vf; vu = vg + vf),

    vg = h2_r n sum_i r_i^2 / (sum over events of B(S; vu))^2,      B(S; vu) = 1 - a Var(e^u) / E(e^u),

mean and variance over the people still free of the event, a the person's cumulative baseline hazard and S the share of
people with the person's covariates who are free of the event at that time. B is a function of S and vu alone
(`Profile`). vf = 0 is proportional hazards, where B = 1 while events are rare. As vu grows, sqrt(vu) B tends to
tau + phi(tau) / Phi(tau), tau = Phi^-1(S), and the model to the normal liability model with heritability vg / vu. The
share of the variance of the transformed event time log Lambda0(T) that g explains, vg / (vu + pi^2 / 6), is defined
along the whole family (`summit.gwas.survival_results`).

Nothing here reads a file.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from math import comb, factorial

import numpy as np
from scipy.stats import norm

from ..core.tables import TableError

EULER = np.pi ** 2 / 6                  # variance of the log of a unit exponential time
# variances vu at which the sums over events are stored; the liability limit is stored beside them
GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 64.0, 128.0, 256.0)
BANDS = ("early", "middle", "late")     # thirds of the event times
MIN_BAND_EVENTS = 30                    # per third, for the thirds to be made
RISK_GROUPS = 10                        # baselines of the null model by the covariates' fitted log hazard
EVENTS_PER_GROUP = 300                  # events that a risk group of a stratum should hold (about 100 in each third)
FEW_AT_RISK = 100                       # people at risk that an event time needs, to say what the hazards imply for earlier ages
UNDER_RECORDED = 0.9                    # a recorded share of earlier events below this multiple of the implied one is reported
STRATUM_GAP = 4.0                       # strata are put this many time ranges apart on one axis
NO_HAZARD = 15.0                        # a log hazard this far below that of every event is the hazard of people without events
WIDE_SPREAD = 10.0                      # log hazards further apart than this within a stratum: sums over people at risk without subtraction
LARGEST_STEP = 6.0                      # change of a log hazard in one step of the fit
LOST_INFORMATION = 1e-6                 # a covariate whose information fell to this share of its first value has no events to fit


def earlier_events(record: dict) -> tuple[float, float, str]:
    """The share of people with the event before entry as recorded, the same as the hazards during follow-up imply it, and a note
    when the recorded share is smaller by more than a tenth and by more than two standard errors. `record` is that of a trait
    (`survival_trait`); the hazards rest on its events."""
    recorded = float(record.get("share_with_event_before_entry_mean", 0.0))
    implied = float(record.get("share_with_event_before_entry_from_hazards_mean", 0.0))
    error = np.sqrt(recorded * (1.0 - recorded) / max(record["people"], 1) + implied ** 2 / max(record["events"], 1))
    note = ""
    if recorded < UNDER_RECORDED * implied and implied - recorded > 2.0 * error:
        note = (f"{100 * recorded:.1f}% of people have the event recorded before entry, and the hazards during follow-up imply "
                f"{100 * implied:.1f}% or more. Earlier events may be missing, which makes the heritability on every scale too small "
                "(a rate of diagnosis that rose over the years gives the same pattern)")
    return recorded, implied, note


class RiskSets:
    """Sums over the people at risk at each distinct event time. Everyone given must be at risk at some time (entry < exit), and
    the people are in the order of their exit times. The people at risk at t are those with exit >= t less those with entry >= t,
    and both sums add up what lies between two event times, from the last one back. The difference has few correct digits when the
    people at risk at t have hazards many orders of magnitude below those of others in the stratum. With `exact`, the sums over
    people and the hazard that a person accrues add up positive terms only (Spans), at several times the cost.

    `strata`: the stratum of each person, for times that `on_one_axis` put apart (the people are then also in the order of
    their strata). Every sum stays within a stratum, because the hazards of two strata can differ by many orders of magnitude."""

    def __init__(self, entry: np.ndarray, exit_: np.ndarray, status: np.ndarray, strata: np.ndarray | None = None) -> None:
        self.entry, self.exit, self.status = entry, exit_, status
        self.strata = np.zeros(exit_.size, dtype=np.int64) if strata is None else np.asarray(strata, dtype=np.int64)
        self.events = np.flatnonzero(status)
        self.times, self.of, self.deaths = np.unique(exit_[self.events], return_inverse=True, return_counts=True)
        self.by_entry = np.argsort(entry, kind="stable")
        self.at_exit = np.searchsorted(exit_, self.times, side="left")
        self.at_entry = np.searchsorted(entry, self.times, side="left", sorter=self.by_entry)
        self.up_to_exit, self.up_to_entry = (np.searchsorted(self.times, t, side="right") for t in (exit_, entry))
        # one term per event, in the order of time: its event time and how many of the people tied with it come before
        first = np.r_[0, np.cumsum(self.deaths)[:-1]]
        self.term = np.repeat(np.arange(self.times.size), self.deaths)
        self.before = (np.arange(self.term.size) - first[self.term]) / self.deaths[self.term]
        # the event times and the people of each stratum: from start[s] to start[s + 1], and from people[s] to people[s + 1]
        labels = np.arange((int(self.strata[-1]) if self.strata.size else 0) + 2)
        self.people = np.searchsorted(self.strata, labels)
        self.start = np.searchsorted(self.strata[self.at_exit], labels)
        self.late = bool((self.up_to_entry > self.start[self.strata]).any())
        self.spans = None

    def exact(self, eta: np.ndarray) -> bool:
        """Whether the sums at the linear predictor `eta` need Spans, which are then in place: people enter after the first event
        of their stratum, and the hazards within a stratum are far apart."""
        needed = self.late and bool(eta.size) and float(np.max((self.top(eta)[self.strata] - eta))) > WIDE_SPREAD
        if needed and self.spans is None:
            self.spans = Spans(self.up_to_entry, self.up_to_exit, self.times.size)
        return needed

    def at_risk(self, values: np.ndarray, exact: bool = False) -> np.ndarray:
        """Sum of `values` (people, or people x columns) over the people at risk at each event time."""
        if exact:
            return self.spans.over_people(values)
        out = np.zeros((self.times.size, *values.shape[1:]))
        for t0, t1, p0, p1 in zip(self.start[:-1], self.start[1:], self.people[:-1], self.people[1:]):
            if t0 == t1:
                continue
            out[t0:t1] = self._from(values[p0:p1], self.at_exit[t0:t1] - p0)
            first = int(self.at_entry[t0])
            if first < p1:                                                 # someone enters after the first event
                out[t0:t1] -= self._from(np.take(values, self.by_entry[first:p1], axis=0), self.at_entry[t0:t1] - first)
        return out

    @staticmethod
    def _from(values: np.ndarray, start: np.ndarray) -> np.ndarray:
        """The sum of `values` from each row of `start` (increasing) to the last."""
        out = np.zeros((start.size, *values.shape[1:]))
        inside = start[:np.searchsorted(start, values.shape[0])]            # nobody is left from the other rows on
        if inside.size:
            between = np.add.reduceat(values, inside, axis=0)
            between[:-1][inside[1:] == inside[:-1]] = 0.0                   # nobody is between these two
            out[:inside.size] = np.cumsum(between[::-1], axis=0)[::-1]
        return out

    def tied(self, values: np.ndarray) -> np.ndarray:
        """Sum of `values` over the people with an event at each event time."""
        v = values if values.ndim == 2 else values[:, None]
        out = np.zeros((self.times.size, v.shape[1]))
        np.add.at(out, self.of, v[self.events])
        return out if values.ndim == 2 else out[:, 0]

    def running(self, increments: np.ndarray) -> np.ndarray:
        """The sum of `increments` over the event times of a stratum up to each of them."""
        out = np.empty(self.times.size)
        for t0, t1 in zip(self.start[:-1], self.start[1:]):
            np.cumsum(increments[t0:t1], out=out[t0:t1])
        return out

    def accrued(self, step: np.ndarray, exact: bool = False) -> np.ndarray:
        """The sum of `step` (event times) over the event times at which each person is at risk."""
        if exact:
            return self.spans.over_times(step)
        total = self.running(step)
        return self.reached(total, self.up_to_exit, self.strata) - self.reached(total, self.up_to_entry, self.strata)

    def reached(self, total: np.ndarray, count: np.ndarray, strata: np.ndarray) -> np.ndarray:
        """The entry of `total` (see running) after `count` event times of the axis, for people of `strata`; 0 before the first
        event time of the stratum."""
        strata = np.minimum(strata, self.start.size - 1)
        return np.where(count > self.start[strata], total[count - 1], 0.0)

    def top(self, values: np.ndarray) -> np.ndarray:
        """The largest of `values` (people) in each stratum; -inf in one without people at risk."""
        out = np.full(self.people.size - 1, -np.inf)
        held = np.flatnonzero(np.diff(self.people))
        out[held] = np.maximum.reduceat(values, self.people[held])
        return out


class Spans:
    """Sums over people who are each at risk at the event times first <= j < last, without a subtraction. Each span is cut into
    blocks of 1, 2, 4, ... event times that start at a multiple of their length, at most two of each length. A sum over people
    adds a person's value to the person's blocks, and an event time gets the sum of the blocks that hold it. A sum over
    event times adds up the person's blocks."""

    def __init__(self, first: np.ndarray, last: np.ndarray, times: int) -> None:
        self.spans, self.times, self.cuts = first.size, times, []       # cuts: for each length, the spans that use it and their blocks
        low, high = np.array(first, dtype=np.int64), np.array(last, dtype=np.int64)
        while (low < high).any():
            left = np.flatnonzero((low < high) & (low % 2 == 1))
            at_left = low[left]
            low[left] += 1
            right = np.flatnonzero((low < high) & (high % 2 == 1))
            high[right] -= 1
            self.cuts.append((np.r_[left, right], np.r_[at_left, high[right]]))
            low, high = low // 2, high // 2

    def _blocks(self, level: int) -> int:
        return (self.times >> level) + 1

    def over_people(self, values: np.ndarray) -> np.ndarray:
        columns = values.reshape(values.shape[0], -1)
        total = np.zeros((self._blocks(len(self.cuts)), columns.shape[1]))
        for level in range(len(self.cuts) - 1, -1, -1):
            who, block = self.cuts[level]
            blocks = self._blocks(level)
            total = total[np.arange(blocks) // 2]                       # each block belongs to one of twice its length
            for c in range(columns.shape[1]):
                total[:, c] += np.bincount(block, columns[who, c], minlength=blocks)
        return total[:self.times].reshape((self.times, *values.shape[1:]))

    def over_times(self, step: np.ndarray) -> np.ndarray:
        out, block = np.zeros(self.spans), np.r_[step, 0.0]
        for level, (who, at) in enumerate(self.cuts):
            out += np.bincount(who, block[at], minlength=self.spans)
            pairs = np.zeros(2 * self._blocks(level + 1))
            pairs[:block.size] = block
            block = pairs.reshape(-1, 2).sum(axis=1)
        return out


@dataclass
class Hazards:
    denominators: np.ndarray            # one per event term
    step: np.ndarray                    # per event time: the baseline increment for a person at risk without an event then
    step_tied: np.ndarray               # and for a person with an event then (the same in Breslow's form)
    H: np.ndarray                       # per person
    loglik: float


@np.errstate(all="ignore")                  # a step of the fit that goes too far gives infinite values, and is halved
def hazards(risk: RiskSets, eta: np.ndarray, efron: bool) -> Hazards:
    a = np.exp(eta)
    exact = risk.exact(eta)
    s0 = risk.at_risk(a, exact)
    if efron:
        own = risk.tied(a)
        den = s0[risk.term] - risk.before * own[risk.term]
        step = np.bincount(risk.term, 1.0 / den, minlength=risk.times.size)
        step_tied = np.bincount(risk.term, (1.0 - risk.before) / den, minlength=risk.times.size)
    else:
        den = s0[risk.term]
        step = step_tied = risk.deaths / s0
    H = a * risk.accrued(step, exact)
    if efron:
        H[risk.events] -= a[risk.events] * (step - step_tied)[risk.of]
    return Hazards(den, step, step_tied, H, float(eta[risk.events].sum() - np.log(den).sum()))


def information(risk: RiskSets, eta: np.ndarray, hz: Hazards, Z: np.ndarray, efron: bool) -> np.ndarray:
    """The information of the partial likelihood for the columns of Z."""
    weighted = Z * np.exp(eta)[:, None]
    mean = risk.at_risk(weighted, risk.exact(eta))[risk.term]
    if efron:
        mean = mean - risk.before[:, None] * risk.tied(weighted)[risk.term]
    mean /= hz.denominators[:, None]
    return (Z * hz.H[:, None]).T @ Z - mean.T @ mean


@dataclass
class CoxFit:
    coefficients: np.ndarray            # on the columns of Z given
    H: np.ndarray                       # cumulative hazard accrued while at risk; 0 for the people never at risk
    residual: np.ndarray                # status - H; 0 for the people never at risk
    status: np.ndarray                  # 1 for an event while at risk
    multiplier: np.ndarray              # exp(z'c), relative to its largest value among the people at risk of the stratum
    at_risk: np.ndarray                 # people with entry < exit
    risk: RiskSets                      # of the people at risk
    step: np.ndarray
    loglik: float
    iterations: int
    ties: str
    lost: tuple = ()                    # columns whose information the fit lost (they set apart people without events)
    estimable: int = 0                  # rank of the information at the start: the columns that neither the strata nor the
                                        # other columns determine
    entry: np.ndarray | None = None     # the times of everyone on the axis of the fit (on_one_axis), and their strata
    exit: np.ndarray | None = None
    strata: np.ndarray | None = None
    accrued: np.ndarray | None = None   # the baseline hazard over the event times at which a person is at risk, up to the exit
    own: np.ndarray | None = None       # the step of it at the person's own event; 0 without an event

    def baseline(self, t: np.ndarray, rows=slice(None), least: int = 0) -> np.ndarray:
        """The cumulative baseline hazard, in the stratum of each person of `rows`, up to the time t on the axis of the fit.
        `least`: without the event times at which fewer people are at risk."""
        step = self.step if not least else np.where(self.risk.at_risk(np.ones(self.risk.exit.size)) >= least, self.step, 0.0)
        count = np.searchsorted(self.risk.times, t, side="right")
        return self.risk.reached(self.risk.running(step), count, self.strata[rows])


def fit_cox(Z: np.ndarray, entry: np.ndarray, exit_: np.ndarray, status: np.ndarray, strata: np.ndarray | None = None, *,
            ties: str = "efron", trait: str = "", names=(), tol: float = 1e-9, max_iter: int = 100) -> CoxFit:
    """Maximum partial likelihood on the columns of Z (people x k, no intercept, any scale), by Newton steps that change no
    linear predictor by more than LARGEST_STEP and are halved where they would lower the likelihood. Columns that the others or
    the strata determine keep a coefficient of 0. People with exit <= entry are never at risk: they take no part, and H and the
    residual are 0 for them. Each stratum has its own baseline hazard. The times may be on any scale, also below 0.

    A covariate that sets apart people without events has no finite estimate. Its coefficient grows by about 1 per step until
    the information on it is gone, near 23, when the hazard of these people is 0 for all purposes. The fit is then that of
    the other people. Someone can be in several such groups, and the linear predictor is therefore kept relative to its largest
    value in the stratum, where it may be far below 0."""
    efron = ties == "efron"
    strata = np.zeros(Z.shape[0], dtype=np.int64) if strata is None else np.asarray(strata, dtype=np.int64)
    entry, exit_ = on_one_axis(entry, exit_, strata)
    at_risk = exit_ > entry
    use = np.flatnonzero(at_risk)
    use = use[np.argsort(exit_[use], kind="stable")]
    d = (status > 0) & at_risk
    if int(d.sum()) < 1:
        late = int(((status > 0) & ~at_risk).sum())
        raise TableError(f"trait {trait!r} has no event among the people at risk" +
                         (f"; the {late} event(s) are at the entry time or before it, so the two times may be on different scales" if late else ""))
    risk = RiskSets(entry[use], exit_[use], d[use], strata[use])
    X = Z[use]
    k = X.shape[1]
    beta = np.zeros(k)
    eta = np.zeros(use.size)
    hz = hazards(risk, eta, efron)
    iteration = 0
    first = last = np.zeros(k)                  # the information on each column at the start and at the last step
    scale, estimable = np.ones(k), 0
    for iteration in range(1, max_iter + 1):
        if not k:
            break
        score = X.T @ (risk.status - hz.H)
        held = information(risk, eta, hz, X, efron)
        last = np.diag(held).copy()
        if iteration == 1:
            # a column that the strata determine has no information apart from rounding: the rank is that of the information
            # with each column on the scale of its sum of squares
            scale = np.sqrt(np.maximum(np.einsum("ij,ij,i->j", X, X, hz.H), 1e-300))
            first, estimable = last, int(np.linalg.matrix_rank(held / np.outer(scale, scale), tol=1e-8))
        if not np.all(np.isfinite(held)):
            raise TableError(_no_convergence(trait, names, beta))
        step = _newton_step(held / np.outer(scale, scale), score / scale) / scale
        reach = float(np.max(np.abs(X @ step), initial=0.0))
        whole = reach <= LARGEST_STEP
        if not whole:
            step *= LARGEST_STEP / reach
        for _ in range(40):
            moved = X @ (beta + step)
            moved -= risk.top(moved)[risk.strata]
            now = hazards(risk, moved, efron)
            if np.isfinite(now.loglik) and now.loglik >= hz.loglik - 1e-10 * (1.0 + abs(hz.loglik)):
                break
            step, whole = 0.5 * step, False
        beta, eta, hz = beta + step, moved, now
        if whole and np.max(np.abs(step)) <= tol * (1.0 + np.max(np.abs(beta))):
            break
    else:
        raise TableError(_no_convergence(trait, names, beta))
    n = Z.shape[0]
    H = np.zeros(n)
    H[use] = hz.H
    # covariates that tell who has the event and when leave residuals of 0, and nothing to test
    if not (np.isfinite(hz.loglik) and float(np.sum((d - H) ** 2)) > 1e-6 * d.sum()):
        raise TableError(_no_convergence(trait, names, beta))
    top = np.full(int(strata.max()) + 1, -np.inf)
    top[:risk.people.size - 1] = risk.top(X @ beta)
    top[~np.isfinite(top)] = 0.0                                          # nobody of this stratum is at risk
    multiplier = np.exp(np.minimum(Z @ beta - top[strata], 600.0))
    # a covariate that sets apart people without events: its coefficient runs away until the information on it is gone. A
    # column that the strata determine had none at the start apart from rounding, of either sign, and is not such a column
    gone = 1e-9 * k * scale ** 2                                          # below this the steps above leave a direction out
    lost = tuple(int(c) for c in np.flatnonzero((first > 10.0 * gone) & (last < np.maximum(LOST_INFORMATION * first, gone))))
    accrued, own = np.zeros(n), np.zeros(n)
    accrued[use] = risk.accrued(hz.step, risk.exact(eta))
    own[use[risk.events]] = hz.step[risk.of]
    return CoxFit(beta, H, d.astype(float) - H, d.astype(float), multiplier, at_risk, risk, hz.step, hz.loglik, iteration, ties,
                  lost, estimable, entry, exit_, strata, accrued, own)


def _newton_step(information_: np.ndarray, score: np.ndarray) -> np.ndarray:
    """The Newton step for columns scaled to a sum of squares of 1. A direction without information is left out if its score is 0: the strata
    or the other columns determine it, or the fit is done with it. If its score is not 0, an earlier step went too far, and the
    step back is long and will be shortened."""
    value, Q = np.linalg.eigh(information_)
    along = Q.T @ score
    least = 1e-10 * max(float(value[-1]), 1.0)
    taken = (value > least) | (np.abs(along) > 1e-6)
    return Q[:, taken] @ (along[taken] / np.maximum(value[taken], 1e-3 * least))


def _no_convergence(trait: str, names, beta: np.ndarray) -> str:
    large = [name for name, b in zip(names, beta) if not np.isfinite(b) or abs(b) > 10]
    hint = f" The covariate(s) {', '.join(map(repr, large))} have very large effects." if large else ""
    return (f"the null Cox model of trait {trait!r} does not converge: a covariate may separate the people with an event "
            f"from the others.{hint} Restrict the sample or leave that covariate out.")


def on_one_axis(entry: np.ndarray, exit_: np.ndarray, strata: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Entry and exit times with the strata put apart on one time axis, so that risk sets never join people of two strata
    and each stratum has its own baseline hazard."""
    if strata is None or not strata.size or strata.max() == 0:
        return entry, exit_
    low = min(float(entry.min()), float(exit_.min()))
    gap = STRATUM_GAP * (max(float(entry.max()), float(exit_.max())) - low + 1.0)
    shift = strata * gap - low
    return entry + shift, exit_ + shift


# ------------------------------------------------------------------------------------------------- hazard-ratio profile
_NODES = np.linspace(-10.0, 10.0, 6001)
_WEIGHTS = norm.pdf(_NODES) * (_NODES[1] - _NODES[0])


def liability_profile(S: np.ndarray) -> np.ndarray:
    """tau + phi(tau) / Phi(tau), tau = Phi^-1(S): the limit of sqrt(vu) B(S; vu)."""
    S = np.clip(np.asarray(S, dtype=float), 1e-300, 1.0)
    tau = norm.ppf(S)
    return tau + norm.pdf(tau) / S


@lru_cache(maxsize=None)
def profile_table(vu: float, points: int = 1200) -> tuple[np.ndarray, np.ndarray]:
    """B(S; vu) on the probit of S. L(a) = E exp(-a e^u) is the share free of the event at cumulative baseline hazard a."""
    sd = np.sqrt(vu)
    u = sd * _NODES
    log_a = np.linspace(-12.0 * sd - 25.0, 12.0 * sd + 6.0, points)
    tau, b = np.empty(points), np.ones(points)
    for k in range(0, points, 100):
        a = np.exp(log_a[k:k + 100])[:, None]
        kept = np.exp(-a * np.exp(u)[None, :])
        L = kept @ _WEIGHTS
        L1 = (kept * np.exp(u)[None, :]) @ _WEIGHTS
        L2 = (kept * np.exp(2.0 * u)[None, :]) @ _WEIGHTS
        ok = L1 > 0
        b[k:k + 100][ok] = 1.0 - a[ok, 0] * L2[ok] / L1[ok] + a[ok, 0] * L1[ok] / L[ok]
        tau[k:k + 100] = norm.ppf(np.clip(L, 1e-300, 1.0 - 1e-16))
    good = np.isfinite(tau) & np.isfinite(b) & (tau > -8.0) & (tau < 8.2)
    order = np.argsort(tau[good])
    return tau[good][order], b[good][order]


def profile(S: np.ndarray, vu: float) -> np.ndarray:
    """B(S; vu): the log hazard ratio per unit of the genetic value among the people free of the event when a share S of
    the people with their covariates is free of it."""
    S = np.asarray(S, dtype=float)
    if vu <= 0:
        return np.ones_like(S)
    tau, b = profile_table(float(vu))
    return np.interp(norm.ppf(np.clip(S, 1e-300, 1.0 - 1e-16)), tau, b)


def event_sums(S: np.ndarray) -> dict:
    """The sum over events of B(S; vu) at each vu of GRID, and of the liability profile."""
    return {"profile": [float(profile(S, vu).sum()) for vu in GRID], "liability": float(liability_profile(S).sum())}


# ------------------------------------------------------------------------------------------------- incidence before entry
def spline_columns(x: np.ndarray, knots: int = 5) -> np.ndarray:
    """x and the nonlinear part of a natural cubic spline of x with knots at evenly spaced quantiles (standardized columns)."""
    at = np.unique(np.quantile(x, np.linspace(0.02, 0.98, knots)))
    columns = [x]
    if at.size >= 3:
        width = at[-1] - at[0]
        cube = [np.maximum(x - k, 0.0) ** 3 / width ** 2 for k in at]
        d = [(c - cube[-1]) / (at[-1] - k) for c, k in zip(cube, at[:-1])]
        columns += [a - d[-1] for a in d[:-1]]
    out = np.column_stack(columns)
    sd = out.std(axis=0)
    keep = sd > 1e-10 * np.maximum(np.abs(out).max(axis=0), 1e-300)
    return (out[:, keep] - out[:, keep].mean(axis=0)) / sd[keep]


def before_entry(earlier: np.ndarray, entry: np.ndarray, Z: np.ndarray, predictor: np.ndarray, able: np.ndarray) -> tuple[np.ndarray, str]:
    """The probability that a person had the event before entry, from a logistic regression of `earlier` (who had) on a
    curve of the entry time and the covariates Z. Returns it per person, and how it was obtained.

    The regression is that of the people of `able`: the null model gives the others, such as those of the other sex, a hazard
    of 0. Where a covariate sets apart people without earlier events, the covariates enter through `predictor`, their fitted
    log hazard."""
    from .null import SeparationError, fit_logistic_null

    if not able.all():
        out = np.full(entry.size, earlier[~able].mean())
        out[able], how = before_entry(earlier[able], entry[able], Z[able], predictor[able], np.ones(int(able.sum()), dtype=bool))
        return out, how
    cases = int(earlier.sum())
    if cases == 0:
        return np.zeros(entry.size), "none"
    y = earlier.astype(float)
    curve = spline_columns(entry) if np.ptp(entry) > 0 else np.empty((entry.size, 0))
    level = (predictor - predictor.mean()) / max(float(predictor.std()), 1e-300)
    for design, how in ((np.column_stack([np.ones(entry.size), curve, Z]), "entry time and covariates"),
                        (np.column_stack([np.ones(entry.size), curve, level]), "entry time and the fitted log hazard of the covariates"),
                        (np.column_stack([np.ones(entry.size), curve]), "entry time"),
                        (np.ones((entry.size, 1)), "one share for everyone")):
        from scipy import linalg
        _, pivot_r, pivot = linalg.qr(design, mode="economic", pivoting=True)
        diagonal = np.abs(np.diag(pivot_r))
        kept = np.sort(pivot[diagonal > 1e-9 * diagonal[0]])
        if 0 not in kept:
            kept = np.r_[0, kept]
        try:
            fit = fit_logistic_null(design[:, kept], y, [f"column {j}" for j in kept], trait="the event before entry")
        except (SeparationError, TableError, np.linalg.LinAlgError):
            continue
        return fit.mu, how
    return np.full(entry.size, cases / entry.size), "one share for everyone"


def implied_before_entry(fit: CoxFit) -> np.ndarray:
    """The share with the event before entry that the null model's hazards imply for each person: one minus the exponential of
    minus the cumulative hazard of the person's stratum up to the person's entry. Event times with fewer than FEW_AT_RISK
    people at risk are left out: their steps are large and uncertain, and everyone who enters later would accrue them."""
    return 1.0 - np.exp(-fit.multiplier * fit.baseline(fit.entry, least=FEW_AT_RISK))


# ------------------------------------------------------------------------------------------------- one trait
def window_text(window) -> str:
    """The window of a third in words: the cut points between the thirds, which are quantiles of the event times."""
    lower, upper = window
    if lower is None:
        return f"up to {upper:.4g}"
    return f"after {lower:.4g}" if upper is None else f"after {lower:.4g}, up to {upper:.4g}"


def thirds_of(exit_: np.ndarray, event: np.ndarray) -> list:
    """(label, lower, upper) of the thirds of the event times, each holding the events with lower < time <= upper; an empty
    list when the events are too few or their times too tied for three parts of MIN_BAND_EVENTS events."""
    if int(event.sum()) < 3 * MIN_BAND_EVENTS:
        return []
    edges = np.r_[-np.inf, np.quantile(exit_[event], [1 / 3, 2 / 3]), np.inf]
    parts = [(label, float(edges[j]), float(edges[j + 1])) for j, label in enumerate(BANDS)]
    if any(int((event & (exit_ > lower) & (exit_ <= upper)).sum()) < MIN_BAND_EVENTS for _, lower, upper in parts):
        return []
    return parts


@dataclass
class SurvivalTrait:
    """The null model of an event-time trait over its people, and the traits that the linear model gets."""
    fit: CoxFit
    residuals: np.ndarray               # people x (1 + thirds): the residual of the whole trait, then of each third
    names: tuple                        # suffixes of the thirds made ("" when none)
    record: dict = field(default_factory=dict)      # aggregates only
    tail: np.ndarray | None = None      # the variance of each person's residual given the covariates (tail_variances)


def tail_variances(fit: CoxFit) -> tuple[np.ndarray, dict]:
    """The variance of each person's residual given the covariates, and how it was made (aggregates).

    It is the person's hazard multiplier exp(z'c), raised to a power between 0 and 1, times the sum of the squared residuals
    over the sum of such terms in the person's stratum of the null model; 0 for people never at risk. A person's own
    cumulative hazard would also estimate it, but it depends on when the person's event came, as the residual does. This
    value depends on the person's covariates and stratum alone, and the values sum to the squared residuals.

    The power is 1 - k / chi-square, with chi-square the likelihood-ratio statistic of the k covariates in the null model:
    the share of the fitted covariate effects that is expected to hold in new data. With few events the fitted multipliers
    follow the events themselves; the power is then near 0 and everyone in a stratum has the same variance."""
    g = fit.strata
    # the covariates that the model fitted, which are the ones behind the likelihood ratio: not those that the strata or the
    # other covariates determine. A covariate whose information the fit lost is among them
    k = fit.estimable
    gained = 2.0 * (fit.loglik - hazards(fit.risk, np.zeros(fit.risk.exit.size), fit.ties == "efron").loglik) if k else 0.0
    power = max(0.0, 1.0 - k / gained) if gained > 0 else 0.0
    multiplier = np.where(fit.at_risk, fit.multiplier ** power, 0.0)
    squares = np.bincount(g, weights=fit.residual ** 2)
    total = np.bincount(g, weights=multiplier, minlength=squares.size)
    made = {"covariates": k, "likelihood_ratio": float(gained), "power_of_the_hazard_multiplier": float(power)}
    return multiplier * np.divide(squares, total, out=np.zeros_like(squares), where=total > 0)[g], made


def risk_groups_of(predictor: np.ndarray, at_risk: np.ndarray, events: int, strata: int, wanted: int) -> np.ndarray | None:
    """Groups of people by the covariates' fitted log hazard, cut at its quantiles among the people at risk: at most
    `wanted`, and few enough that a group of a stratum has about EVENTS_PER_GROUP events or more. None when one group is
    left (few events, or covariates without effect)."""
    count = min(int(wanted), events // (EVENTS_PER_GROUP * max(strata, 1)))
    if count < 2 or not predictor.size or float(np.ptp(predictor[at_risk])) <= 1e-8:
        return None
    cuts = np.unique(np.quantile(predictor[at_risk], np.linspace(0.0, 1.0, count + 1)[1:-1]))
    groups = np.searchsorted(cuts, predictor, side="left")
    return groups if int(groups[at_risk].max()) > 0 else None


def survival_trait(name: str, Z: np.ndarray, entry: np.ndarray | None, exit_: np.ndarray, status: np.ndarray, *,
                   columns=(), strata: np.ndarray | None = None, ties: str = "efron", thirds: bool = True,
                   risk_groups: int = RISK_GROUPS) -> SurvivalTrait:
    """Fit the null model of one trait and of the thirds of its event times, and the sums that convert h2_r.

    Z: people x k covariates without the intercept. entry None: everyone is followed from the time origin. People with a
    status of 1 and exit <= entry had the event before entry: they are never at risk, have a residual of 0, and tell how
    common the event is before entry.

    The null model has its own baseline hazard for each of `risk_groups` groups of people by the covariates' fitted log
    hazard (within each stratum). The conversions of h2_r need a null model that describes how the hazard depends on the
    covariates at every time; proportional effects of strong covariates do not when the hazards of people are not
    proportional, and the groups take up the difference."""
    n = exit_.size
    origin = entry is None
    if origin:
        entry = np.full(n, min(0.0, float(exit_.min())) - 1.0)
    earlier = (status > 0) & (exit_ <= entry)
    fit = fit_cox(Z, entry, exit_, status, strata, ties=ties, trait=name, names=columns)
    given = 1 if strata is None else int(strata.max()) + 1
    predictor = Z @ fit.coefficients
    # the groups are cut among the people whose hazard is not 0 beside that of the events (see fit_cox)
    able = predictor > predictor[fit.status > 0].min() - NO_HAZARD
    groups = risk_groups_of(predictor, able & fit.at_risk, int(fit.status.sum()), given, risk_groups)
    made_groups = 1
    if groups is not None:
        made_groups = int(groups.max()) + 1
        strata = groups if strata is None else strata * made_groups + groups
        fit = fit_cox(Z, entry, exit_, status, strata, ties=ties, trait=name, names=columns)
    event = fit.status > 0
    people_at_risk = int(fit.at_risk.sum())
    # the share free of the event among people with a person's covariates, at the person's event: free at entry, and then
    # through the hazard accrued up to the event, halfway through the step of the event time itself
    prior, how = (np.zeros(n), "none: everyone is followed from the time origin") if origin else before_entry(earlier, entry, Z, predictor, able)
    ev = np.flatnonzero(event)
    full = fit.multiplier[ev] * fit.accrued[ev]
    after = 0.5 * (np.exp(fit.multiplier[ev] * fit.own[ev] - full) + np.exp(-full))
    S = (1.0 - prior[ev]) * after
    # what the hazards during follow-up imply for the share before entry: the cumulative hazard of the null model from the first
    # entry time of the person's group to the person's entry, with no event before that time. Without changes of the hazards
    # over calendar time it is at most the true share, so a smaller recorded share points to earlier events that are missing
    implied = np.zeros(n) if origin else implied_before_entry(fit)
    record = {"people": int(n), "people_at_risk": people_at_risk, "events": int(event.sum()),
              "events_before_entry": int(earlier.sum()), "never_at_risk_without_event": int((~fit.at_risk & ~earlier).sum()),
              "entry": "the time origin" if origin else "the entry column",
              "ties": ties, "tied_event_times": int((fit.risk.deaths > 1).sum()), "strata": given, "risk_groups": made_groups,
              "iterations": fit.iterations, "sum_residual_squares": float(fit.residual @ fit.residual),
              "event_time_mean": float(exit_[ev].mean()),
              "event_time_quantiles_5_50_95": [float(q) for q in np.quantile(exit_[ev], [0.05, 0.5, 0.95])],
              "covariates_without_information": [str(columns[c]) if len(columns) else f"column {c + 1}" for c in fit.lost],
              "person_time": float((exit_ - entry)[fit.at_risk].sum()) if not origin else float(exit_.sum()),
              "before_entry": how, "share_with_event_before_entry_mean": float(prior.mean()),
              "share_with_event_before_entry_from_hazards_mean": float(implied.mean()),
              "share_with_event_at_events_mean": float(1.0 - S.mean()),
              "share_with_event_at_events_quantiles_5_25_50_75_95": [float(q) for q in np.quantile(1.0 - S, [0.05, 0.25, 0.5, 0.75, 0.95])],
              "event_sums": event_sums(S), "thirds": []}
    residuals, names = [fit.residual], []
    for label, lower, upper in (thirds_of(exit_, event) if thirds else []):
        inside = event & (exit_ > lower) & (exit_ <= upper)
        part = fit_cox(Z, np.maximum(entry, lower), np.minimum(exit_, upper), inside, strata, ties=ties,
                       trait=f"{name} ({label} third)", names=columns)
        residuals.append(part.residual)
        names.append(label)
        record["thirds"].append({
            "name": f"{name}_{label}", "window": [float(v) if np.isfinite(v) else None for v in (lower, upper)],
            "events": int(inside.sum()), "people_at_risk": int(part.at_risk.sum()), "iterations": part.iterations,
            "sum_residual_squares": float(part.residual @ part.residual),
            "share_with_event_at_events_mean": float(1.0 - S[inside[ev]].mean()), "event_sums": event_sums(S[inside[ev]])})
    tail, record["tail_variances"] = tail_variances(fit)
    return SurvivalTrait(fit, np.column_stack(residuals), tuple(names), record, tail)


# ------------------------------------------------------------------------------------------------- tails
class ResidualLaw:
    """The cumulant generating function of one residual drawn at random, K0(z) = log mean exp(z r), from cells of residuals.

    The score of a variant whose alleles fall on people at random is a sum of such draws, weighted by the centered allele
    counts: with n0, n1 and n2 people carrying 0, 1 and 2 minor alleles and m the mean count,
    K(s) = n0 K0(-m s) + n1 K0((1 - m) s) + n2 K0((2 - m) s). This is the form of SPACox without covariates."""
    CELLS, EXACT = 2048, 128
    WIDTH = 1.0 / 128.0                 # a cell wider than this share of the range of the residuals is divided
    SERIES = 6                          # cumulants kept in the series of K0 about 0
    SERIES_REACH = 0.05                 # the series is used where |z| times the largest |residual| is at most this

    def __init__(self, residuals: np.ndarray) -> None:
        r = np.sort(np.asarray(residuals, dtype=float))
        n = r.size
        if n > self.CELLS + 2 * self.EXACT:
            low, high, middle = r[: self.EXACT], r[n - self.EXACT:], r[self.EXACT: n - self.EXACT]
            groups, wide = [], list(reversed(np.array_split(middle, self.CELLS)))
            limit = self.WIDTH * (r[-1] - r[0])
            while wide:                                                # in order; the events of a rare trait stand apart
                g = wide.pop()
                if g.size > 1 and g[-1] - g[0] > limit:
                    wide += [g[g.size // 2:], g[: g.size // 2]]
                else:
                    groups.append(g)
            values = np.r_[low, [g.mean() for g in groups], high]
            counts = np.r_[np.ones(self.EXACT), [g.size for g in groups], np.ones(self.EXACT)]
            spread = np.r_[np.zeros(self.EXACT), [g.var() for g in groups], np.zeros(self.EXACT)]
        else:
            values, counts, spread = r, np.ones(n), np.zeros(n)
        self.values, self.share, self.n = values, counts / n, n
        self.spread = spread                                           # variance within each cell, added back to second order
        self.basis = np.ascontiguousarray(np.stack([np.ones_like(values), values, values ** 2, spread, values * spread,
                                                    values ** 2 * spread], axis=1))        # cells x 6
        self.variance = float(self.share @ (values ** 2 + spread) - (self.share @ values) ** 2)
        self.mean = float(self.share @ values)
        self.reach = float(np.abs(values).max(initial=0.0))
        # the cumulants of the same function (each cell with its spread to second order), for its series about 0
        moments = [1.0] + [float(self.share @ (values ** k + 0.5 * k * (k - 1) * values ** max(k - 2, 0) * spread))
                           for k in range(1, self.SERIES + 1)]
        kappa = [0.0]
        for k in range(1, self.SERIES + 1):
            kappa.append(moments[k] - sum(comb(k - 1, j - 1) * kappa[j] * moments[k - j] for j in range(1, k)))
        self.kappa = np.array(kappa)                                   # kappa[k], k = 1..SERIES (kappa[0] unused)

    def cumulants(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """K0, K0' and K0'' at each z, where exp(K0) = sum over the cells of share exp(z v) (1 + z^2 spread / 2): the mean
        of exp(z r) with the spread of each cell about its mean v to second order."""
        z = np.asarray(z, dtype=float)
        zr = z[..., None] * self.values
        peak = zr.max(axis=-1, keepdims=True)
        np.subtract(zr, peak, out=zr)
        np.exp(zr, out=zr)
        zr *= self.share
        e = zr @ self.basis                                            # sums of 1, v, v^2, s, v s, v^2 s over the cells
        half = 0.5 * z ** 2
        m0 = e[..., 0] + half * e[..., 3]
        m1 = (e[..., 1] + half * e[..., 4] + z * e[..., 3]) / m0
        m2 = (e[..., 2] + half * e[..., 5] + 2.0 * z * e[..., 4] + e[..., 3]) / m0
        return np.log(m0) + peak[..., 0], m1, m2 - m1 ** 2

    def series(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """K0, K0' and K0'' from the series about 0, for |z| reach <= SERIES_REACH."""
        z = np.asarray(z, dtype=float)
        k0, k1, k2 = np.zeros_like(z), np.zeros_like(z), np.zeros_like(z)
        for k in range(self.SERIES, 0, -1):
            k0 = k0 + self.kappa[k] * z ** k / factorial(k)
            k1 = k1 + self.kappa[k] * z ** (k - 1) / factorial(k - 1)
            if k >= 2:
                k2 = k2 + self.kappa[k] * z ** (k - 2) / factorial(k - 2)
        return k0, k1, k2

    def near_zero(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """K0, K0' and K0'' at arguments that are mostly small (those of the people without the allele)."""
        z = np.asarray(z, dtype=float)
        k0, k1, k2 = self.series(z)
        far = np.abs(z) * self.reach > self.SERIES_REACH
        if far.any():
            k0[far], k1[far], k2[far] = self.cumulants(z[far])
        return k0, k1, k2


EDGEWORTH = 0.02                        # the saddlepoint is skipped where the Edgeworth terms change the P value by less


def _allele_weights(n0, n1, n2) -> tuple[np.ndarray, np.ndarray]:
    total = n0 + n1 + n2
    mean = (n1 + 2.0 * n2) / np.maximum(total, 1.0)
    return np.stack([n0, n1, n2], axis=-1), np.stack([-mean, 1.0 - mean, 2.0 - mean], axis=-1)       # pairs x 3 each


def saddlepoint_p(law: ResidualLaw, z: np.ndarray, n0: np.ndarray, n1: np.ndarray, n2: np.ndarray,
                  edgeworth: float = EDGEWORTH) -> np.ndarray:
    """Two-sided P values of scores z, in standard deviations of the score, from the saddlepoint approximation to the law
    that the score has when alleles fall on people at random (Barndorff-Nielsen's formula). The caller chooses the standard
    deviation; this law gives the shape. Where the law is so near the normal one that its third and fourth cumulants change the
    P value by less than `edgeworth` of itself, the value is the normal one with those terms. NaN where the approximation
    fails; the caller keeps a normal P value there."""
    z = np.asarray(z, dtype=float)
    counts, weights = _allele_weights(n0, n1, n2)
    centre = (counts * weights).sum(axis=-1) * law.mean                        # 0 when the residuals sum to 0
    square = (counts * weights ** 2).sum(axis=-1)
    sd = np.sqrt(np.maximum(square * law.variance, 1e-300))

    a = np.abs(z)
    out = np.full(z.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        l3 = law.kappa[3] * (counts * weights ** 3).sum(axis=-1) / sd ** 3
        l4 = law.kappa[4] * (counts * weights ** 4).sum(axis=-1) / sd ** 4
        mills = np.exp(norm.logpdf(a) - norm.logsf(a))
        he3, he5 = a ** 3 - 3.0 * a, a ** 5 - 10.0 * a ** 3 + 15.0 * a
        size = mills * (np.abs(l4 * he3) / 24.0 + l3 ** 2 * np.abs(he5) / 72.0)
        near = np.isfinite(size) & (size < edgeworth)
        out[near] = (2.0 * norm.sf(a) * (1.0 + mills * (l4 * he3 / 24.0 + l3 ** 2 * he5 / 72.0)))[near]
    rest = np.flatnonzero(~near)
    if not rest.size:
        return out
    counts, weights, centre, sd = counts[rest], weights[rest], centre[rest], sd[rest]
    carried = [c for c in (1, 2) if counts[:, c].any()]                         # no column for a count that no pair has

    def score_cumulants(s: np.ndarray, at: np.ndarray):
        """K, K' and K'' of the centred score of the pairs `at`."""
        c, w = counts[at], weights[at]
        k0, k1, k2 = law.near_zero(s * w[:, 0])
        K, first, second = c[:, 0] * k0, c[:, 0] * w[:, 0] * k1, c[:, 0] * w[:, 0] ** 2 * k2
        if carried:
            k0, k1, k2 = law.cumulants(s[:, None] * w[:, carried])
            K = K + (c[:, carried] * k0).sum(axis=-1)
            first = first + (c[:, carried] * w[:, carried] * k1).sum(axis=-1)
            second = second + (c[:, carried] * w[:, carried] ** 2 * k2).sum(axis=-1)
        return K - s * centre[at], first - centre[at], second

    def tail(target: np.ndarray) -> np.ndarray:
        """P(score - its mean >= target) for target > 0, or <= target for target < 0."""
        s = target / sd ** 2                                                    # the normal law's root, to start from
        moving = np.arange(target.size)
        for _ in range(60):
            _, first, second = score_cumulants(s[moving], moving)
            step = (first - target[moving]) / np.maximum(second, 1e-300)
            bound = 0.5 * np.abs(s[moving]) + 1e-3 / sd[moving]
            step = np.clip(step, -bound, bound)
            s[moving] = s[moving] - step
            moving = moving[~(np.abs(step) <= 1e-10 * (np.abs(s[moving]) + 1e-12))]
            if not moving.size:
                break
        everyone = np.arange(target.size)
        K, first, second = score_cumulants(s, everyone)
        ok = np.isfinite(s) & (np.abs(first - target) <= 1e-6 * np.abs(target)) & (second > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            w = np.sign(s) * np.sqrt(np.maximum(2.0 * (s * target - K), 0.0))
            v = s * np.sqrt(second)
            value = norm.sf(np.abs(w + np.log(v / w) / w))
        ok &= np.isfinite(value) & (np.abs(w) > 1e-6)
        return np.where(ok, value, np.nan)

    target = a[rest] * sd
    out[rest] = tail(target) + tail(-target)
    return out
