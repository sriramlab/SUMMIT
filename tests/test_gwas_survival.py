"""Event-time traits in the association engine (synthetic data only): the null Cox model, score and information against
an explicit computation over risk sets, the residual traits of the linear model, the thirds of the event times, the
saddlepoint tail, the manifest record, parts, and the command line."""
from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import stats

from summit.core.tables import TableError
from summit.entrypoint import main
from summit.gwas import bundle as bundle_mod
from summit.gwas import survival
from summit.gwas.engine import Options
from summit.gwas.parts import merge_parts
from summit.gwas.run import run_sumstats

import gwas_helpers as H


def cox_oracle(Z, entry, exit_, status, strata=None, efron=True, X=None):
    """The null Cox model by explicit sums over each risk set: coefficients, H, the residual, and for the columns of X the
    exact efficient information of the partial likelihood."""
    n, k = Z.shape
    groups = np.zeros(n, int) if strata is None else strata
    followed = exit_ > entry
    d = (status > 0) & followed
    beta = np.zeros(k)

    def terms(beta):
        a = np.exp(Z @ beta)
        for g in np.unique(groups):
            for t in np.unique(exit_[d & (groups == g)]):
                risk = followed & (groups == g) & (entry < t) & (exit_ >= t)
                tied = d & (groups == g) & (exit_ == t)
                m = int(tied.sum())
                for j in range(m):
                    w = a * (risk.astype(float) - (j / m if efron else 0.0) * tied)
                    yield w, w.sum()

    for _ in range(60):
        score, info = Z.T @ d.astype(float), np.zeros((k, k))
        for w, s0 in terms(beta):
            s1 = Z.T @ w
            score -= s1 / s0
            info += (Z * w[:, None]).T @ Z / s0 - np.outer(s1, s1) / s0 ** 2
        step = np.linalg.solve(info, score)
        beta += step
        if np.abs(step).max() < 1e-13:
            break
    Hc = np.zeros(n)
    Ixx = Ixz = Izz = None
    if X is not None:
        Ixx, Ixz, Izz = np.zeros(X.shape[1]), np.zeros((X.shape[1], k)), np.zeros((k, k))
    for w, s0 in terms(beta):
        Hc += w / s0
        if X is not None:
            x1, z1 = X.T @ w / s0, Z.T @ w / s0
            Ixx += (X * X).T @ w / s0 - x1 ** 2
            Ixz += X.T @ (Z * w[:, None]) / s0 - np.outer(x1, z1)
            Izz += (Z * w[:, None]).T @ Z / s0 - np.outer(z1, z1)
    exact = None if X is None else Ixx - np.einsum("jk,jk->j", Ixz, np.linalg.solve(Izz, Ixz.T).T)
    return beta, Hc, d.astype(float) - Hc, exact


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("survival")
    d = H.synthetic(tmp, n=900, m=240, seed=11)
    rng = np.random.default_rng(31)
    n = d["X"].shape[0]
    age, sex, pc1 = d["covar"][:, 0], d["covar"][:, 1], d["covar"][:, 2]
    g = np.nan_to_num(d["X"][:, :20] - np.nanmean(d["X"][:, :20], 0)) @ rng.normal(0, 0.25, 20)
    # e1: age is the time axis; people enter at their age and are followed for 5 to 15 years; ages to one decimal, so some tie
    onset = 20 + 60 * (-np.log(rng.uniform(size=n)) * np.exp(-(g + 0.5 * sex + 0.2 * pc1))) ** (1 / 3.0)
    entry = np.round(age, 1)
    end = np.round(entry + rng.uniform(5, 15, n), 1)           # rounded after the sum: the table holds these very numbers
    e1 = (onset <= end).astype(float)
    e1_time = np.where(e1 > 0, np.round(onset, 1), end)
    e1[rng.random(n) < 0.05] = np.nan
    # e2: followed from the time origin, whole years: many ties
    onset2 = 10 * (-np.log(rng.uniform(size=n)) * np.exp(-(0.8 * g - 0.4 * sex))) ** 0.7
    end2 = rng.integers(4, 15, n).astype(float)
    e2 = (onset2 <= end2).astype(float)
    e2_time = np.where(e2 > 0, np.maximum(np.ceil(onset2), 1.0), end2)
    e2_time[rng.random(n) < 0.03] = np.nan
    q = 0.02 * age + g + rng.normal(size=n)
    table = {"e1": e1, "e1_time": e1_time, "e1_entry": entry, "e2": e2, "e2_time": e2_time, "q": q}
    table = {k: np.array([float(f"{x:.10g}") for x in v]) for k, v in table.items()}       # as the file gives them
    d.update(table=table, tmp=tmp, strata=sex.astype(int))
    _write(tmp / "events.tsv", table, n)
    return d


def _write(path, columns: dict, n: int) -> None:
    with open(path, "w") as fh:
        fh.write("FID IID " + " ".join(columns) + "\n")
        for i in range(n):
            fh.write(f"fp{i} p{i} " + " ".join("NA" if not np.isfinite(v[i]) else f"{v[i]:.10g}" for v in columns.values()) + "\n")


def _run(data, out, pheno="events.tsv", **kw):
    t = data["tmp"]
    kw.setdefault("families", {"survival": True})
    return bundle_mod.Bundle(run_sumstats(geno=str(data["prefix"]), pheno=str(t / pheno), covar=str(t / "covar.tsv"),
                                          out=str(t / out), quiet=True, **kw))


def _people(data, name):
    """The people analysed, those of them with the trait, and its columns."""
    table, covar = data["table"], data["covar"]
    status, time = table[name], table[f"{name}_time"]
    entry = table.get(f"{name}_entry")
    has = {"e1": np.isfinite(table["e1"]) & np.isfinite(table["e1_time"]) & np.isfinite(table["e1_entry"]),
           "e2": np.isfinite(table["e2"]) & np.isfinite(table["e2_time"])}
    use = np.isfinite(covar).all(1) & (has["e1"] | has["e2"] | np.isfinite(table["q"]))
    use[3] = False                                          # this person's covariate row has a missing age
    s = use & has[name]
    return use, s, status[s], time[s], (np.full(int(s.sum()), -1.0) if entry is None else entry[s])


def cox_loglik(Z, entry, exit_, status, beta, strata=None, efron=True):
    """The partial log likelihood at beta, by explicit sums over each risk set."""
    groups = np.zeros(len(exit_), int) if strata is None else strata
    followed = exit_ > entry
    d = (status > 0) & followed
    a = np.exp(Z @ beta)
    total = float((Z[d] @ beta).sum())
    for g in np.unique(groups):
        for t in np.unique(exit_[d & (groups == g)]):
            risk = followed & (groups == g) & (entry < t) & (exit_ >= t)
            tied = d & (groups == g) & (exit_ == t)
            m = int(tied.sum())
            for j in range(m):
                total -= np.log((a * (risk.astype(float) - (j / m if efron else 0.0) * tied)).sum())
    return total


def tail_power(Z, entry, exit_, status, beta, strata=None, efron=True):
    """1 - k / chi-square of the covariates in the null model, not below 0."""
    gained = 2.0 * (cox_loglik(Z, entry, exit_, status, beta, strata, efron) - cox_loglik(Z, entry, exit_, status, 0 * beta, strata, efron))
    return max(0.0, 1.0 - Z.shape[1] / gained)


def score_oracle(data, name, strata=False, efron=True):
    X, covar = data["X"], data["covar"]
    use, s, status, time, entry = _people(data, name)
    Xa = np.where(np.isfinite(X), X, np.nanmean(X[use], 0))
    C = covar[s]
    Zc = (C - covar[use].mean(0)) / covar[use].std(0)
    groups = data["strata"][s] if strata else None
    x = Xa[s]
    beta, Hc, r, exact = cox_oracle(Zc[:, [0, 2, 3]] if strata else Zc, entry, time, status, groups, efron, X=x)
    Z1 = np.column_stack([np.ones(len(Zc)), Zc])
    U = x.T @ r
    B = (Z1 * Hc[:, None]).T @ x
    info = (x * x * Hc[:, None]).sum(0) - (B * np.linalg.solve((Z1 * Hc[:, None]).T @ Z1, B)).sum(0)
    xo = X[s]
    nobs, cnt = np.isfinite(xo).sum(0), np.nansum(xo, 0)
    mac = np.minimum(cnt, 2 * nobs - cnt)
    centered = np.nansum(xo * xo, 0) - cnt ** 2 / np.maximum(nobs, 1)
    Vw = (x * x * Hc[:, None]).sum(0) - (Hc @ x) ** 2 / Hc.sum()
    valid = (mac >= 5) & (centered > 1e-8) & (info > 0) & (Vw <= 50 * info)
    # the variance of the score for the tail: each person's variance given the covariates is a power of the hazard multiplier
    # times the squared residuals per unit of it in the stratum; of the spread of the allele count under these weights, the
    # share that the covariates leave among the people called, over the share that unrelated covariates would leave
    Zfit = Zc[:, [0, 2, 3]] if strata else Zc
    power = tail_power(Zfit, entry, time, status, beta, groups, efron)
    multiplier = np.where(time > entry, np.exp(power * (Zfit @ beta)), 0.0)
    g = np.zeros(len(r), int) if groups is None else groups
    given = multiplier * (np.bincount(g, weights=r * r) / np.bincount(g, weights=multiplier))[g]
    Vg = (x * x * given[:, None]).sum(0) - (given @ x) ** 2 / given.sum()
    left = np.ones(x.shape[1])
    for v in np.flatnonzero(valid):
        c = np.isfinite(xo[:, v])
        xc = xo[c, v] - xo[c, v].mean()
        rest = xc - Z1[c] @ np.linalg.lstsq(Z1[c], xc, rcond=None)[0]
        left[v] = (rest @ rest) / (xc @ xc) * (c.sum() - 1.0) / (c.sum() - Z1.shape[1])
    counts = [(xo == v).sum(0).astype(float) for v in (0, 1, 2)]
    tail_variance = np.where(valid, Vg * left, np.nan)
    return {"U": U, "I": info, "valid": valid, "exact": exact, "r": r, "H": Hc, "s": s, "status": status, "time": time, "entry": entry,
            "Z": Zc, "groups": groups, "tail_variance": tail_variance, "counts": counts, "power": power}


def tail_oracle(o, p):
    """The P values of the pairs well beyond the trigger against the saddlepoint at the score over its tail variance."""
    far = o["valid"] & np.isfinite(p)
    far[far] = np.abs(o["U"][far] / np.sqrt(o["I"][far])) > 2.0
    want = survival.saddlepoint_p(survival.ResidualLaw(o["r"]), (o["U"] / np.sqrt(o["tail_variance"]))[far], *(c[far] for c in o["counts"]))
    assert far.sum() >= 5 and np.isfinite(want).all()
    np.testing.assert_allclose(p[far], want, rtol=1e-6)
    return int(far.sum())


@pytest.mark.parametrize("precision, tol", [("double", 3e-6), ("single", 2e-4)])
def test_cox_score_matches_risk_sets(data, precision, tol):
    b = _run(data, f"cox_{precision}", options=Options(precision=precision, block=64))
    assert b.families == {"survival": ["e1", "e2"]} and b.logistic == []
    assert b.traits == ["e1", "e1_early", "e1_middle", "e1_late", "e2", "e2_early", "e2_middle", "e2_late", "q"]
    assert [b.trait_info(t)["model"] for t in b.traits] == ["survival", "linear", "linear", "linear"] * 2 + ["linear"]
    for j, name in enumerate(("e1", "e2")):
        o = score_oracle(data, name)
        u, info = (np.asarray(b.array(f"survival_{role}")[j], float) for role in ("u", "info"))
        valid = o["valid"]
        assert np.array_equal(np.isfinite(u), valid) and valid.sum() > 150
        np.testing.assert_allclose(u[valid], o["U"][valid], rtol=tol, atol=tol * np.abs(o["U"]).max())
        np.testing.assert_allclose(info[valid], o["I"][valid], rtol=tol)
        z = np.asarray(b.array("survival_z")[j], float)
        np.testing.assert_allclose(z[valid], o["U"][valid] / np.sqrt(o["I"][valid]), rtol=tol, atol=tol)
        if precision == "double":
            tail_oracle(o, np.asarray(b.array("survival_p")[j], float))
        # the engine's information is never below the exact one of the partial likelihood, and close to it
        excess = o["I"][valid] / o["exact"][valid] - 1.0
        assert excess.min() > -1e-9 and np.median(excess) < 0.02
        record = b.manifest["survival"]["traits"][name]
        assert record["events"] == int((o["status"] > 0).sum() - ((o["status"] > 0) & (o["time"] <= o["entry"])).sum())
        assert abs(record["sum_residual_squares"] - float(o["r"] @ o["r"])) < 1e-6 * float(o["r"] @ o["r"])
        assert len(record["event_sums"]["profile"]) == len(survival.GRID) and record["event_sums"]["profile"][0] == record["events"]
        assert sum(t["events"] for t in record["thirds"]) == record["events"]
    assert b.manifest["survival"]["traits"]["e1"]["events_before_entry"] > 0
    assert b.manifest["survival"]["traits"]["e2"]["tied_event_times"] > 5
    frame = b.frame("e1")
    assert list(frame.columns)[:11] == ["CHR", "POS", "SNP", "A1", "A2", "AF1", "N", "BETA", "SE", "Z", "P"]


def test_linear_model_reads_the_residuals(data):
    """The linear statistics of an event-time trait and of its thirds are those of the residuals given as quantitative traits."""
    b = _run(data, "cox_lin", options=Options(precision="double", block=64))
    columns = dict(data["table"])
    n = data["X"].shape[0]
    for name in ("e1", "e2"):
        o = score_oracle(data, name)
        made = np.full(n, np.nan)
        made[o["s"]] = o["r"]
        columns[f"r_{name}"] = made
        event = (o["status"] > 0) & (o["time"] > o["entry"])
        edges = np.r_[-np.inf, np.quantile(o["time"][event], [1 / 3, 2 / 3]), np.inf]
        for k, label in enumerate(survival.BANDS):
            inside = event & (o["time"] > edges[k]) & (o["time"] <= edges[k + 1])
            _, _, r, _ = cox_oracle(o["Z"], np.maximum(o["entry"], edges[k]), np.minimum(o["time"], edges[k + 1]), inside)
            made = np.full(n, np.nan)
            made[o["s"]] = r
            columns[f"r_{name}_{label}"] = made
    plain = {k: v for k, v in columns.items() if k.startswith("r_") or k == "q"}
    _write(data["tmp"] / "residuals.tsv", plain, n)
    r = _run(data, "cox_res", pheno="residuals.tsv", families={}, options=Options(precision="double", block=64))
    for name in b.traits:
        if name == "q":
            continue
        i, j = b.traits.index(name), r.traits.index("r_" + name)
        for array in ("beta", "se"):
            x, y = np.asarray(b.array(array)[i], float), np.asarray(r.array(array)[j], float)
            assert np.array_equal(np.isfinite(x), np.isfinite(y))
            np.testing.assert_allclose(x[np.isfinite(x)], y[np.isfinite(y)], rtol=2e-5, atol=1e-9)
        np.testing.assert_array_equal(b.array("n")[i], r.array("n")[j])
        assert abs(b.trait_info(name)["residual_variance"] / r.trait_info("r_" + name)["residual_variance"] - 1) < 1e-7
    np.testing.assert_array_equal(b.array("beta")[b.traits.index("q")], r.array("beta")[r.traits.index("q")])
    c = np.load(b.path / "overlap_c.npy")
    assert 0.5 < c[b.traits.index("e1"), b.traits.index("e1_late")] < 1 and abs(c[0, 0] - 1) < 1e-12


def test_strata_and_breslow(data):
    b = _run(data, "cox_strata", family_options={"survival": {"strata": ["sex"], "ties": "breslow"}},
             options=Options(precision="double", block=64))
    for j, name in enumerate(("e1", "e2")):
        o = score_oracle(data, name, strata=True, efron=False)
        u, info = (np.asarray(b.array(f"survival_{role}")[j], float) for role in ("u", "info"))
        valid = np.isfinite(u)
        assert valid.sum() > 150
        np.testing.assert_allclose(u[valid], o["U"][valid], rtol=3e-6, atol=3e-6 * np.abs(o["U"]).max())
        np.testing.assert_allclose(info[valid], o["I"][valid], rtol=3e-6)
        tail_oracle(o, np.asarray(b.array("survival_p")[j], float))
        assert b.manifest["survival"]["traits"][name]["strata"] == 2 and b.manifest["survival"]["traits"][name]["ties"] == "breslow"
    with pytest.raises(TableError, match="--strata batch: not among the covariates"):
        _run(data, "cox_bad", family_options={"survival": {"strata": ["batch"]}})


def test_parts_merge_bitwise(data):
    kw = dict(options=Options(block=32))
    whole = _run(data, "sw", **kw)
    for k in (1, 2, 3):
        _run(data, "sp", part=(k, 3), **kw)
    merged = bundle_mod.Bundle(merge_parts(data["tmp"] / "sp", quiet=True))
    for name in sorted(p.name for p in whole.path.iterdir() if p.suffix in (".npy", ".tsv")):
        assert (whole.path / name).read_bytes() == (merged.path / name).read_bytes(), name
    assert merged.manifest["summary"] == whole.manifest["summary"]
    assert merged.manifest["survival"]["traits"] == whole.manifest["survival"]["traits"]


def test_command_line_and_refusals(data, capsys):
    t = data["tmp"]
    common = ["--geno", str(data["prefix"]), "--pheno", str(t / "events.tsv"), "--covar", str(t / "covar.tsv"), "--quiet"]
    assert main(["sumstats", "survival", *common, "--out", str(t / "cli"), "--strata", "sex"]) == 0
    b = bundle_mod.Bundle(t / "cli.sumstats")
    assert b.manifest["keywords"] == ["survival"] and b.manifest["survival"]["traits"]["e1"]["strata"] == 2
    assert main(["report", str(b.path)]) == 0
    assert "survival model: score test for 2 trait(s)" in capsys.readouterr().out
    assert main(["sumstats", *common, "--out", str(t / "cli2"), "--strata", "sex"]) == 2
    assert "--strata belongs to the keyword survival" in capsys.readouterr().err
    with pytest.raises(TableError, match="not available yet for event-time traits"):
        _run(data, "pairs", pairs=str(t / "none.tsv"))              # the function refuses too, for callers other than the command
    columns = dict(data["table"])
    columns["e1"] = np.where(np.isfinite(columns["e1"]), columns["e1"] + 1, np.nan)
    _write(t / "coded.tsv", columns, data["X"].shape[0])
    with pytest.raises(TableError, match="must be 1 .an event. or 0"):
        _run(data, "coded", pheno="coded.tsv")
    _write(t / "plain.tsv", {"q": data["table"]["q"]}, data["X"].shape[0])
    with pytest.raises(TableError, match="no trait NAME of .* has a column NAME_time"):
        _run(data, "plain", pheno="plain.tsv")


def test_risk_groups_enter_the_null_model(data):
    """With enough events the null model has a baseline for each group of the covariates' fitted log hazard."""
    rng = np.random.default_rng(8)
    n = 6000
    Z = np.column_stack([rng.normal(size=n), (rng.random(n) < 0.5).astype(float)])
    entry = np.round(rng.uniform(40, 60, n), 1)
    onset = 75 * (rng.exponential(size=n) * np.exp(-(1.2 * Z[:, 0] + 0.5 * Z[:, 1]))) ** 0.2
    end = np.round(entry + 12, 1)
    status = (onset <= end).astype(float)
    time = np.where(status > 0, np.round(onset, 1), end)
    made = survival.survival_trait("d", Z, entry, time, status)
    events = made.record["events"]
    assert events > 1200 and made.record["risk_groups"] == min(10, events // 300) and made.record["strata"] == 1
    plain = survival.fit_cox(Z, entry, time, status)
    groups = survival.risk_groups_of(Z @ plain.coefficients, plain.at_risk, events, 1, 10)
    counts = np.bincount(groups[plain.at_risk])
    assert counts.size == made.record["risk_groups"] and counts.min() > 0.8 * counts.max()
    beta, _, r, _ = cox_oracle(Z, entry, time, status, strata=groups)
    np.testing.assert_allclose(made.residuals[:, 0], r, atol=2e-7)
    assert np.abs(np.bincount(groups, made.residuals[:, 0])).max() < 1e-7            # the residuals sum to 0 in each group
    # the variance of a residual given the covariates, for the tail P values: the squared residuals of each group, shared
    # among its people in proportion to their hazard multipliers, which are raised to a power that is near 1 here because
    # the covariates explain far more than their number
    power = tail_power(Z, entry, time, status, beta, groups)
    made_power = made.record["tail_variances"]
    assert 0.9 < power < 1.0 and abs(made_power["power_of_the_hazard_multiplier"] - power) < 1e-6 and made_power["covariates"] == 2
    multiplier = np.where(time > entry, np.exp(power * (Z @ beta)), 0.0)
    want = multiplier * (np.bincount(groups, weights=r * r) / np.bincount(groups, weights=multiplier))[groups]
    np.testing.assert_allclose(made.tail, want, rtol=1e-5, atol=1e-9)
    np.testing.assert_allclose(np.bincount(groups, made.tail), np.bincount(groups, r * r), rtol=1e-6)
    assert made.tail[time <= entry].max(initial=0.0) == 0.0 and made.tail.min() >= 0.0
    one = survival.survival_trait("d", Z, entry, time, status, risk_groups=1)
    np.testing.assert_allclose(one.residuals[:, 0], plain.residual, atol=1e-12)
    lone = np.where(plain.at_risk, plain.multiplier ** one.record["tail_variances"]["power_of_the_hazard_multiplier"], 0.0)
    np.testing.assert_allclose(one.tail, lone * (plain.residual @ plain.residual) / lone.sum(), rtol=1e-12)
    # covariates without effect: the chi-square is near their number, the power near 0, and everyone has the same variance
    noise = survival.survival_trait("d", rng.normal(size=(n, 12)), entry, time, status, risk_groups=1)
    assert noise.record["tail_variances"]["power_of_the_hazard_multiplier"] < 0.5
    bare = survival.fit_cox(np.zeros((n, 0)), entry, time, status)
    flat = survival.tail_variances(bare)[0]
    assert np.ptp(flat[time > entry]) < 1e-15 and abs(flat.sum() - bare.residual @ bare.residual) < 1e-9 * flat.sum()
    assert one.record["risk_groups"] == 1 and survival.risk_groups_of(np.zeros(n), plain.at_risk, events, 1, 10) is None
    assert survival.risk_groups_of(Z @ plain.coefficients, plain.at_risk, 500, 1, 10) is None


def _direct(truth, n, vg, vf=0.0, effect=1.5, seed=3, missing=0.0):
    """Event times with covariates that act on them and a drawn genetic value g; the heritability of each residual trait is
    its squared correlation with g. Returns the rows and record of trait_results, and the conversion curves."""
    from summit.gwas import survival_results as results

    rng = np.random.default_rng(seed)
    Z = np.column_stack([(rng.random(n) < 0.5).astype(float), rng.normal(size=n)])
    lin = effect * (0.6 * (Z[:, 0] - 0.5) + 0.4 * Z[:, 1])
    g = rng.normal(0.0, np.sqrt(vg), n)
    scale = 80.0 / (-np.log(0.7)) ** 0.2
    if truth == "liability":
        onset = scale * (-np.log(stats.norm.cdf(lin + g + rng.normal(0.0, np.sqrt(1.0 - vg), n)))) ** 0.2
    else:
        onset = scale * (rng.exponential(size=n) * np.exp(-(lin + g + rng.normal(0.0, np.sqrt(vf), n)))) ** 0.2
    entry = np.round(rng.uniform(40, 70, n), 2)
    end = np.round(entry + rng.uniform(10, 15, n), 2)
    status = (onset <= end).astype(float)
    time = np.where(status > 0, np.round(onset, 2), end)
    lost = (onset <= entry) & (rng.random(n) < missing)        # earlier events without a record: the person looks free of the event
    status[lost], time[lost] = 0.0, end[lost]
    made = survival.survival_trait("d", Z, entry, time, status)
    r = made.residuals
    names = ["d"] + [t["name"] for t in made.record["thirds"]]
    blocks = 40
    label = rng.integers(0, blocks, n)

    def share(keep):
        c = np.corrcoef(np.column_stack([r[keep], g[keep]]), rowvar=False)[-1, :-1]
        return c * c

    h = share(np.ones(n, bool))
    reps = np.array([np.diag(share(label != b)) for b in range(blocks)])
    variances = {name: float(r[:, k] @ r[:, k]) / n for k, name in enumerate(names)}
    rows, record = results.trait_results("d", names, made.record, variances, np.diag(h), reps, np.bincount(label) / n)
    return {x["name"]: x for x in rows}, record, made.record


def test_conversions_recover_the_models():
    """Direct calculation with covariates of strong effect: each truth is recovered on its own scale, and told from the other."""
    rows, record, made = _direct("liability", 80000, 0.4)
    assert made["risk_groups"] == 10 and made["events"] > 5000 and made["events_before_entry"] > 2000
    assert rows["h2_liability"]["estimate"] == pytest.approx(0.4, rel=0.08)
    assert record["risk_share"] > 0.6 and record["risk_share_high"] == 1.0 and record["p_liability"] > 0.01
    assert record["p_hazards"] < 1e-3 and rows["h2_fitted"]["estimate"] == pytest.approx(0.4, rel=0.12)
    rows, record, made = _direct("hazards", 80000, 0.6)
    target = 0.6 / (0.6 + survival.EULER)
    assert rows["h2_hazards"]["estimate"] == pytest.approx(target, rel=0.08)
    assert rows["log_hazard_variance"]["estimate"] == pytest.approx(0.6, rel=0.12)
    assert record["p_liability"] < 1e-3 and record["p_hazards"] > 0.01
    assert rows["h2_fitted"]["estimate"] == pytest.approx(target, rel=0.12) and record["risk_share_low"] < target * 1.1
    assert rows["h2_liability"]["estimate"] > 1.08 * target                # the liability figure is not the answer here
    for name in ("h2_residual", "h2_liability", "h2_hazards", "log_hazard_variance"):
        assert 0 < rows[name]["se"] < 0.2 * abs(rows[name]["estimate"])
    fitted = rows["h2_fitted"]                                            # an interval and no standard error
    assert np.isnan(fitted["se"]) and fitted["ci_low"] < 1.05 * target and fitted["ci_high"] > 0.95 * target
    assert 0.02 < fitted["ci_high"] - fitted["ci_low"] < 0.06


def test_missing_earlier_events_are_reported():
    """The recorded share of people with the event before entry beside the share that the hazards during follow-up imply."""
    rows, record, made = _direct("liability", 60000, 0.4)
    found = record["earlier_events"]
    assert found["recorded"] == pytest.approx(made["events_before_entry"] / made["people"], rel=1e-6)
    assert 0.6 * found["recorded"] < found["implied_by_hazards"] < found["recorded"] and found["note"] == ""
    assert rows["h2_liability"]["note"] == ""
    rows, record, made = _direct("liability", 60000, 0.4, missing=0.6)
    found = record["earlier_events"]
    assert found["recorded"] < 0.9 * found["implied_by_hazards"] and "Earlier events may be missing" in found["note"]
    assert rows["h2_liability"]["note"] == found["note"] and rows["h2_liability"]["estimate"] < 0.3      # far below 0.4
    # with few events the same shares are within the sampling error, and are not reported
    few = {"people": 400, "events": 40, "share_with_event_before_entry_mean": 0.0442, "share_with_event_before_entry_from_hazards_mean": 0.0742}
    assert survival.earlier_events({**few, "people": 60000, "events": 8000})[2] and survival.earlier_events(few)[2] == ""
    # without entry times nobody has the event before entry
    rng = np.random.default_rng(1)
    time = np.round(rng.exponential(10, 3000), 2) + 0.01
    status = (time < 8).astype(float)
    origin = survival.survival_trait("d", rng.normal(size=(3000, 1)), None, np.minimum(time, 8.0), status).record
    assert origin["share_with_event_before_entry_mean"] == 0.0 and origin["share_with_event_before_entry_from_hazards_mean"] == 0.0


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    """2,500 people and 1,200 variants; two event-time traits that share half of their genetic value, and a quantitative one."""
    t = tmp_path_factory.mktemp("survival_fit")
    rng = np.random.default_rng(12)
    n, m = 2500, 1200
    X = rng.binomial(2, rng.uniform(0.1, 0.5, m), size=(n, m)).astype(float)
    H.write_bed(t / "g", X)
    Zx = (X - X.mean(0)) / X.std(0)
    shared, own1, own2 = (Zx @ rng.normal(size=m) / np.sqrt(m) for _ in range(3))
    sex = (rng.random(n) < 0.5).astype(float)
    age = np.round(rng.uniform(40, 65, n), 1)
    columns = {}
    for name, g, rate in (("d1", shared + own1, 0.5), ("d2", shared + own2, 0.25)):
        onset = 80 * (rng.exponential(size=n) * np.exp(-(0.9 * g + 0.5 * sex)) / rate) ** 0.25
        end = np.round(age + 12, 1)
        status = (onset <= end).astype(float)
        columns.update({name: status, f"{name}_time": np.where(status > 0, np.round(onset, 1), end), f"{name}_entry": age})
    columns["q"] = shared + rng.normal(size=n)
    _write(t / "pheno.tsv", columns, n)
    with open(t / "covar.tsv", "w") as fh:
        fh.write("FID IID sex pc\n" + "".join(f"fp{i} p{i} {sex[i]:g} {v:.6g}\n" for i, v in enumerate(rng.normal(size=n))))
    run = lambda tokens: main([str(x) for x in tokens])
    assert run(["ldscore", "--geno", t / "g", "--out", t / "ld", "--nvecs", 50, "--seed", 1, "--quiet"]) == 0
    assert run(["sumstats", "survival", "--geno", t / "g", "--pheno", t / "pheno.tsv", "--covar", t / "covar.tsv", "--out",
                t / "gw", "--quiet"]) == 0
    assert run(["fit", "survival", "--sumstats", t / "gw.sumstats", "--ldscores", t / "ld", "--njack", 20, "--out", t / "fit",
                "--quiet"]) == 0
    return t


def test_fit_survival_writes_the_scales(cohort, capsys):
    import pandas as pd

    from summit.gwas import survival_results as results

    b = bundle_mod.Bundle(cohort / "gw.sumstats")
    made = b.manifest["survival"]["traits"]
    assert list(made) == ["d1", "d2"] and b.traits[-1] == "q" and made["d1"]["events_before_entry"] > 0
    table = pd.read_csv(cohort / "fit.results.tsv", sep="\t")
    assert (cohort / "fit.survival.log").is_file() and list(table.name[table.trait == "d1"])[-1].startswith("h2_residual")
    assert main(["report", str(cohort / "fit")]) == 0                   # the --out of the fit names its record
    assert "heritability of event times" in capsys.readouterr().out
    record = json.loads((cohort / "fit.survival.json").read_text())
    assert main(["report", str(cohort / "fit.survival.json"), "--release-check", "--min-count", "100000"]) == 1
    said = capsys.readouterr().out                                      # every count of the record, small ones among them
    assert f"d1: events before entry: {made['d1']['events_before_entry']}" in said and "d1_early: events: " in said
    assert record["summit_file"] == "survival" and record["content"] == "aggregate" and list(record["traits"]) == ["d1", "d2"]
    for trait in ("d1", "d2"):
        rows = table[table.trait == trait].set_index("name")
        assert {"h2_residual", "h2_liability", "h2_hazards", "log_hazard_variance", "risk_share", "h2_fitted", "test_hazards",
                "test_liability", "test_fit", "rg_early_late", "h2_liability_early", "h2_residual_late"} <= set(rows.index)
        A = results.conversion(made[trait]["event_sums"], made[trait]["people"], b.trait_info(trait)["residual_variance"])
        h = rows.loc["h2_residual", "estimate"]
        assert rows.loc["h2_liability", "estimate"] == pytest.approx(h * A[-1], rel=1e-5)
        point = rows.loc["h2_hazards", "estimate"]
        assert h * np.interp(point, results.FINE, A) == pytest.approx(point, rel=1e-3)       # h2 = risk share there
        assert rows.loc["log_hazard_variance", "estimate"] == pytest.approx(survival.EULER * point / (1 - point), rel=1e-5)
        assert 0 <= rows.loc["risk_share", "ci_low"] <= rows.loc["risk_share", "estimate"] <= rows.loc["risk_share", "ci_high"] <= 1
        assert rows.loc["h2_residual", "se"] > 0 and 0 <= rows.loc["test_fit", "p"] <= 1
        assert record["traits"][trait]["events"] == made[trait]["events"]
    pairs = pd.read_csv(cohort / "fit.pairs" / "manifest.results.tsv", sep="\t")
    assert {("d1", "d2"), ("d1", "d1_early"), ("d2_middle", "d2_late")} <= set(zip(pairs.phen1, pairs.phen2))
    assert main(["fit", "survival", "--sumstats", str(cohort / "gw.sumstats"), "--trait", "q", "--ldscores", str(cohort / "ld"),
                 "--out", str(cohort / "no")]) == 2
    assert "no event-time trait q" in capsys.readouterr().err


def test_plain_fits_of_event_times(cohort, capsys):
    """summit fit says that the heritability of an event-time trait is that of the residual; a part of a GWAS is refused."""
    ld, out = ["--ldscores", str(cohort / "ld"), "--njack", "20"], str(cohort / "plain")
    assert main(["fit", "--sumstats", str(cohort / "gw.sumstats:d1"), *ld, "--out", out]) == 0
    assert "d1: event time. The heritability in this fit is that of the residual" in capsys.readouterr().out
    assert main(["fit", "--sumstats", str(cohort / "gw.sumstats:d1"), str(cohort / "gw.sumstats:q"), *ld, "--out", out + "2"]) == 0
    assert "d1: event time." in capsys.readouterr().out
    assert main(["sumstats", "--geno", str(cohort / "g"), "--pheno", str(cohort / "pheno.tsv"), "--trait", "q", "--out", str(cohort / "half"),
                 "--part", "1/2", "--quiet"]) == 0
    capsys.readouterr()
    assert main(["fit", "--sumstats", str(cohort / "half.part-1-of-2.sumstats:q"), *ld, "--out", out + "3"]) == 2
    captured = capsys.readouterr()
    assert "holds one part of the variants" in captured.out + captured.err


def test_selected_traits_and_binary_traits_beside_event_times(data):
    """--trait picks event-time traits with their time and entry columns; with binary, a 0/1 column without a time is binary."""
    one = _run(data, "pick", traits=["e2", "q"], options=Options(precision="double", block=64))
    assert one.traits == ["e2", "e2_early", "e2_middle", "e2_late", "q"] and one.families == {"survival": ["e2"]}
    whole = _run(data, "pick_all", options=Options(precision="double", block=64))
    np.testing.assert_array_equal(one.array("survival_u")[0], whole.array("survival_u")[1])
    np.testing.assert_array_equal(one.array("beta")[one.traits.index("e2_late")], whole.array("beta")[whole.traits.index("e2_late")])
    columns = dict(data["table"])
    rng = np.random.default_rng(4)
    columns["b"] = (rng.random(data["X"].shape[0]) < 0.3).astype(float)
    _write(data["tmp"] / "mixed.tsv", columns, data["X"].shape[0])
    both = _run(data, "mixed", pheno="mixed.tsv", binary=True, options=Options(precision="double", block=64))
    assert both.families == {"survival": ["e1", "e2"], "logistic": ["b"]} or both.families == {"logistic": ["b"], "survival": ["e1", "e2"]}
    assert both.logistic == ["b"] and both.trait_info("e1")["model"] == "survival"
    np.testing.assert_array_equal(both.array("survival_u"), whole.array("survival_u"))
    with pytest.raises(TableError, match="NAME_time"):
        _run(data, "none", traits=["q"])


def test_a_stratum_without_events_and_a_covariate_without_events(data):
    """A stratum without events leaves its covariate constant among the people with weight: the test is the one of the
    other stratum alone. A covariate that sets apart people without events is named in the record."""
    t, n = data["tmp"], data["X"].shape[0]
    sex, table = data["strata"], data["table"]
    one = {"e2": np.where(sex == 0, 0.0 * table["e2"], table["e2"]), "e2_time": table["e2_time"]}
    only = {"e2": np.where(sex == 0, np.nan, table["e2"]), "e2_time": table["e2_time"], "q": table["q"]}
    _write(t / "onesex.tsv", one, n)
    _write(t / "onlysex.tsv", only, n)
    common = ["--geno", str(data["prefix"]), "--covar", str(t / "covar.tsv"), "--quiet", "--precision", "double"]
    assert main(["sumstats", "survival", *common, "--pheno", str(t / "onesex.tsv"), "--out", str(t / "onesex"), "--strata", "sex"]) == 0
    assert main(["sumstats", "survival", *common, "--pheno", str(t / "onlysex.tsv"), "--out", str(t / "onlysex"), "--trait", "e2"]) == 0
    both, alone = bundle_mod.Bundle(t / "onesex.sumstats"), bundle_mod.Bundle(t / "onlysex.sumstats")
    assert both.manifest["survival"]["traits"]["e2"]["events"] == alone.manifest["survival"]["traits"]["e2"]["events"]
    complete = np.isfinite(data["X"]).all(0)                    # a missing call is set to the mean of the trait's people
    z1, z2 = both.array("survival_z")[0][complete], alone.array("survival_z")[0][complete]
    tested = np.isfinite(z1) & np.isfinite(z2)
    assert tested.sum() > 10
    np.testing.assert_allclose(z1[tested], z2[tested], rtol=1e-6, atol=1e-8)

    rng = np.random.default_rng(12)
    m = 3000
    x, batch = rng.normal(size=m), (rng.random(m) < 0.03).astype(float)
    onset = rng.exponential(size=m) * np.exp(-0.5 * x) * 8
    onset[batch > 0] = 1e9                                       # nobody of the batch has the event
    end = rng.uniform(2, 6, m)
    status = (onset <= end).astype(float)
    made = survival.survival_trait("d", np.column_stack([x, batch]), None, np.where(status > 0, onset, end), status,
                                   columns=["x", "batch"], thirds=False)
    assert made.record["covariates_without_information"] == ["batch"]
    assert made.record["tail_variances"]["covariates"] == 2         # the batch is behind the likelihood ratio, as x is
    assert np.abs(made.residuals[batch > 0, 0]).max() < 1e-6
    plain = survival.survival_trait("d", x[:, None], None, np.where(status > 0, onset, end), status, columns=["x"], thirds=False)
    assert plain.record["covariates_without_information"] == []
    # a covariate that the strata determine has no information from the start, apart from rounding of either sign: it is
    # neither counted among the fitted covariates nor named as one that lost its information, in every data set
    for seed in range(40):
        draw = np.random.default_rng(100 + seed)
        m = 400
        z, group = draw.normal(size=(m, 2)), (draw.random(m) < 0.45).astype(float)
        onset = draw.exponential(size=m) * np.exp(-0.4 * z[:, 0] - 0.5 * group) * 6
        end = draw.uniform(2, 6, m)
        status = (onset <= end).astype(float)
        columns = np.column_stack([z[:, 0], group, z[:, 1]])
        columns = (columns - columns.mean(0)) / columns.std(0)
        made = survival.survival_trait("d", columns, None, np.where(status > 0, onset, end), status, columns=["a", "sex", "b"],
                                       strata=group.astype(int), thirds=False, risk_groups=1)
        assert made.record["covariates_without_information"] == [] and made.record["tail_variances"]["covariates"] == 2, seed


def test_runs_without_the_keyword_and_the_record(data, capsys):
    """A run without event-time traits has no key of the family; the record holds no single person's time; the table can
    be compressed; a trait whose name starts with an event-time trait's name counts in the digest of the inputs."""
    import gzip
    from summit.gwas.parts import inputs_digest
    from summit.gwas.setup import prepare

    t, n = data["tmp"], data["X"].shape[0]
    _write(t / "quant.tsv", {"q": data["table"]["q"]}, n)
    plain = _run(data, "quant", pheno="quant.tsv", families=None)
    assert not [key for key in plain.manifest["summary"] if "survival" in key]
    assert not [key for key in json.loads((t / "quant.run.json").read_text())["timings"] if "survival" in key]
    assert main(["report", str(plain.path), "--json"]) == 0
    assert "survival" not in json.loads(capsys.readouterr().out)

    whole = _run(data, "record")
    record = whole.manifest["survival"]["traits"]["e1"]
    assert "event_time_range" not in record and len(record["event_time_quantiles_5_50_95"]) == 3
    windows = [x["window"] for x in record["thirds"]]
    assert windows[0][0] is None and windows[2][1] is None and windows[0][1] == windows[1][0] and windows[1][1] == windows[2][0]
    assert not [x for x in record["thirds"] if "event_times" in x]
    assert [key for key in whole.manifest["summary"] if "survival" in key] == ["survival_spa", "survival_spa_failed"]

    (t / "events.tsv.gz").write_bytes(gzip.compress((t / "events.tsv").read_bytes()))
    packed = _run(data, "packed", pheno="events.tsv.gz")
    np.testing.assert_array_equal(packed.array("survival_u"), whole.array("survival_u"))

    digests = []
    for k, shift in enumerate((0.0, 1.0)):
        columns = dict(data["table"])
        columns["e1_score"] = columns["q"] + shift
        _write(t / f"named{k}.tsv", columns, n)
        setup = prepare(str(data["prefix"]), str(t / f"named{k}.tsv"), None, str(t / "covar.tsv"), families={"survival": True})
        digests.append(inputs_digest(setup))
    assert digests[0] != digests[1]


def test_refusals_before_any_work(data, capsys):
    t, n = data["tmp"], data["X"].shape[0]
    common = ["--geno", str(data["prefix"]), "--covar", str(t / "covar.tsv"), "--quiet"]
    assert main(["sumstats", *common, "--pheno", str(t / "events.tsv"), "--out", str(t / "r1"), "--ties", "breslow"]) == 2
    assert "--ties belongs to the keyword survival" in capsys.readouterr().err
    for option in ("--loco", "--pairs"):
        assert main(["sumstats", "survival", *common, "--pheno", str(t / "events.tsv"), "--out", str(t / "r2"), option, str(t / "x")]) == 2
        assert f"{option} is not available yet for event-time traits" in capsys.readouterr().err
    _write(t / "eventsonly.tsv", {k: data["table"][k] for k in ("e2", "e2_time")}, n)
    assert main(["sumstats", "binary", "survival", *common, "--pheno", str(t / "eventsonly.tsv"), "--out", str(t / "r3")]) == 0
    capsys.readouterr()
    assert main(["survival", "results", "--model", str(t / "none.npz"), "--sumstats", str(t / "events.tsv"), "--out", str(t / "r4")]) == 2
    assert "takes the output of summit sumstats survival" in capsys.readouterr().err


def test_times_that_cannot_be_right(data, capsys):
    """Columns NAME_time and NAME_entry that miss values or contradict each other are reported or refused."""
    t, n, table = data["tmp"], data["X"].shape[0], data["table"]
    common = ["sumstats", "survival", "--geno", str(data["prefix"]), "--covar", str(t / "covar.tsv")]

    def run(name, status=0, **changed):
        columns = {k: table[k] for k in ("e1", "e1_time", "e1_entry")}
        columns.update(changed)
        _write(t / f"{name}.tsv", {k: v for k, v in columns.items() if v is not None}, n)
        assert main([*common, "--pheno", str(t / f"{name}.tsv"), "--out", str(t / name)]) == status
        return capsys.readouterr().err

    event, coded = table["e1"] == 1, np.isfinite(table["e1"])
    assert "no e1_time" not in run("times")
    said = run("times_missing", e1_time=np.where(np.arange(n) % 10 == 0, np.nan, table["e1_time"]),
               e1_entry=np.where(np.arange(n) % 10 == 1, np.nan, table["e1_entry"]))
    for k, column in ((0, "e1_time"), (1, "e1_entry")):
        these = coded & (np.arange(n) % 10 == k)
        assert f"{these.sum()} people have no {column} ({(these & event).sum()} of them with the event) and are left out" in said
    early = coded & ~event & (np.arange(n) % 7 == 0)
    said = run("times_before", e1_time=np.where(early, table["e1_entry"] - 1.0, table["e1_time"]))
    assert f"{early.sum()} people without the event have e1_time before e1_entry, and are never at risk" in said
    assert "e1_time is missing for everyone without the event" in run("times_cases", 2, e1_time=np.where(event, table["e1_time"], np.nan))
    since = np.round(table["e1_time"] - table["e1_entry"], 1)                 # years since entry, below 0 for earlier events
    assert "e1_time has values below 0 and there is no column e1_entry" in run("times_since", 2, e1_time=since, e1_entry=None)
    assert (since == -9.0).any()                                              # a time here, and a missing value elsewhere
    assert "entries are -9, which counts as missing" in run("times_since", 2, e1_time=since, e1_entry=np.zeros(n))
    common += ["--missing-values", "NA,nan"]
    run("times_since", e1_time=since, e1_entry=np.zeros(n))                    # time since entry, with 0 for everyone
    made = bundle_mod.Bundle(t / "times_since.sumstats").manifest["survival"]["traits"]["e1"]
    first = bundle_mod.Bundle(t / "times.sumstats").manifest["survival"]["traits"]["e1"]
    assert (made["events"], made["events_before_entry"]) == (first["events"], first["events_before_entry"]) and made["events_before_entry"] > 0
    assert made["share_with_event_before_entry_mean"] == pytest.approx(first["share_with_event_before_entry_mean"], abs=0.01)
    assert made["share_with_event_before_entry_from_hazards_mean"] == 0.0
    assert "event(s) are at the entry time or before it, so the two times may be on different scales" in run("times_scales", 2, e1_time=since)
    assert "has no column cadd" in _error(main([*common, "--pheno", str(t / "times.tsv"), "--out", str(t / "x"), "--trait", "cadd"]), capsys)


def test_columns_that_look_like_event_times(data, capsys):
    """The order of the keywords has no meaning; a run without the keyword names the columns; a time column with a time column
    of its own is refused; the log says when everyone is followed from time 0."""
    t, n, table = data["tmp"], data["X"].shape[0], data["table"]
    common = ["--geno", str(data["prefix"]), "--covar", str(t / "covar.tsv"), "--pheno", str(t / "events.tsv")]
    assert main(["sumstats", *common, "--out", str(t / "unasked")]) == 0
    assert "e1, e2: columns NAME_time are there too; the keyword survival analyzes them" in capsys.readouterr().err
    _write(t / "both.tsv", {**{k: table[k] for k in ("e2", "e2_time")}, "b": (table["q"] > 1).astype(float)}, n)
    both = [*common[:-1], str(t / "both.tsv"), "--out", str(t / "swap")]
    assert main(["sumstats", "survival", "binary", *both, "--part", "1/2"]) == 0
    assert "followed from time 0 (there is no column e2_entry)" in capsys.readouterr().err
    assert main(["sumstats", "binary", "survival", *both, "--part", "2/2"]) == 0
    assert main(["sumstats", "--merge", "--out", str(t / "swap")]) == 0
    _write(t / "twice.tsv", {"e2": table["e2"], "e2_time": (table["e2_time"] > 5).astype(float), "e2_time_time": table["e2_time"]}, n)
    capsys.readouterr()
    assert "rename one" in _error(main(["sumstats", "survival", *common[:-1], str(t / "twice.tsv"), "--out", str(t / "x")]), capsys)
    assert "belongs to the keyword survival" in _error(main(["sumstats", *common, "--out", str(t / "x"), "--strata", "sex", "--dry-run"]), capsys)


def test_traits_fitted_together_and_one_by_one(data):
    """The null models of several traits at a time give the results of one at a time; coefficients without information are 0."""
    one, four = (_run(data, f"threads{k}", options=Options(precision="double", block=64, threads=k)) for k in (1, 4))
    for name in ("beta", "se", "survival_u", "survival_z"):
        np.testing.assert_array_equal(one.array(name), four.array(name))
    assert one.manifest["survival"] == four.manifest["survival"]
    rng = np.random.default_rng(3)
    values = {k: rng.normal(size=(1000,) + extra) for k, extra in (("one", ()), ("two", (3,)))}
    entry = np.round(rng.uniform(0, 5, 1000), 1)
    exit_ = np.sort(entry + np.round(rng.uniform(0.1, 4, 1000), 1))
    entry = np.minimum(entry, exit_ - 0.1)
    status = (rng.random(1000) < 0.2).astype(float)
    strata = np.sort(rng.integers(0, 4, 1000)) + (np.arange(1000) > 500)                 # the last of them after a gap
    for codes in (None, strata):
        e, x = survival.on_one_axis(entry, exit_, codes)
        order = np.argsort(x, kind="stable")
        e, x, d = e[order], x[order], status[order]
        risk = survival.RiskSets(e, x, d, None if codes is None else codes[order])
        for v in values.values():
            direct = np.array([v[(e < t) & (x >= t)].sum(axis=0) for t in risk.times])
            np.testing.assert_allclose(risk.at_risk(v), direct, atol=1e-10)
        step = rng.random(risk.times.size)
        of_time = risk.strata[risk.at_exit]
        direct = np.array([step[(of_time == g) & (risk.times <= t)].sum() for g, t in zip(risk.strata, x)])
        np.testing.assert_allclose(risk.reached(risk.running(step), risk.up_to_exit, risk.strata), direct, atol=1e-10)


def _standardized(columns):
    Z = np.column_stack(columns)
    return (Z - Z.mean(0)) / Z.std(0)


def _follow_up(rng, n, log_hazard, rate):
    """Entry at ages 40 to 70 and 8 to 15 years of follow-up, with a constant hazard from age 40."""
    entry = np.round(rng.uniform(40, 70, n), 2)
    onset, end = 40 + rng.exponential(size=n) * np.exp(-log_hazard) / rate, entry + rng.uniform(8, 15, n)
    status = (onset <= end).astype(float)
    return entry, np.round(np.where(status > 0, onset, end), 2), status


def test_people_in_several_groups_without_events():
    """Someone can be in several groups without events: a sex, a center, a batch. Their coefficients run away together, and the
    fit is that of the other people."""
    rng = np.random.default_rng(5)
    n = 6000
    sex, score, center = (rng.random(n) < 0.5).astype(float), rng.normal(size=n), rng.integers(0, 6, n)
    entry, time, status = _follow_up(rng, n, 0.3 * score, 0.004)
    none = (sex == 0) | (center == 5)
    entry, time, status = entry, np.where(none & (status > 0), entry + 9.0, time), np.where(none, 0.0, status)
    Z = _standardized([sex, score] + [(center == j).astype(float) for j in range(1, 6)] + [((center == 5) & (sex == 0)).astype(float)])
    made = survival.survival_trait("d", Z, entry, time, status, columns=["sex", "score", *"12345", "both"], risk_groups=1)
    assert made.record["events"] > 100 and set(made.record["covariates_without_information"]) >= {"sex", "5"}
    some = ~none
    alone = survival.survival_trait("d", _standardized([score[some]] + [(center[some] == j).astype(float) for j in range(1, 5)]),
                                    entry[some], time[some], status[some], risk_groups=1)
    np.testing.assert_allclose(made.residuals[some], alone.residuals, atol=1e-6)
    assert np.abs(made.residuals[none]).max() < 1e-6
    for key in ("sum_residual_squares", "share_with_event_at_events_mean"):
        assert made.record[key] == pytest.approx(alone.record[key], rel=1e-5)
    # the risk groups are cut among the people whose hazard is not 0
    entry, time, status = _follow_up(rng, 20000, 1.2 * rng.normal(size=20000), 0.01)
    half = np.arange(20000) % 2 == 0
    status[half] = 0.0
    split = survival.survival_trait("d", _standardized([half.astype(float), rng.normal(size=20000)]), entry, time, status)
    whole = split.record["risk_groups"]
    assert whole > 2 and np.unique(split.fit.strata[~half]).size >= whole - 1
    # a covariate that is the time of the event leaves nothing to test
    with pytest.raises(TableError, match="does not converge"):
        survival.fit_cox(_standardized([-np.where(status > 0, time, 200.0)]) * 1e6, entry, time, status)


@pytest.mark.parametrize("seed", [4018, 4021])
def test_a_covariate_nearly_constant_in_every_group(seed):
    """Groups cut by the fitted hazard can hold one sex but for a few people. The coefficient of sex may then run away in a third
    of the events, and the hazards of the groups differ by many orders of magnitude."""
    rng = np.random.default_rng(seed)
    n = 20000
    entry = rng.uniform(40, 70, n)
    sex, score = (rng.random(n) < 0.5).astype(float), rng.normal(size=(n, 1))
    onset = 40 + rng.exponential(size=n) * np.exp(-(0.3 * sex + 0.05 * score[:, 0])) / 0.005
    end = entry + rng.uniform(8, 15, n)
    status = (onset <= end).astype(float)
    Z = _standardized([sex, score])
    made = survival.survival_trait("d", Z, np.round(entry, 2), np.round(np.where(status > 0, onset, end), 2), status)
    assert len(made.names) == 3
    np.testing.assert_allclose(Z.T @ made.residuals, 0.0, atol=1e-5)
    assert np.abs(made.residuals.sum(axis=0)).max() < 1e-6


def test_a_rare_group_with_one_event_beside_a_group_without():
    """The fit gives the rare group a cumulative hazard of 1. A step that sent its hazard to 0, where the information is gone, is
    taken back: directions without information are left out only where the score is 0."""
    back = survival._newton_step(np.diag([1.0, 1e-14]), np.array([0.5, 0.01]))
    assert back[0] == 0.5 and back[1] > 1e6
    np.testing.assert_array_equal(survival._newton_step(np.diag([1.0, 1e-14]), np.array([0.5, 1e-9])), [0.5, 0.0])
    np.testing.assert_array_equal(survival._newton_step(1e-17 * np.eye(2), np.array([1e-12, 0.0])), [0.0, 0.0])
    rng = np.random.default_rng(12)
    n = 12000
    sex, center = (np.arange(n) % 2).astype(float), rng.choice(8, n, p=[0.004] + [0.996 / 7] * 7)
    entry, time, status = _follow_up(rng, n, np.zeros(n), 0.02)
    status[(sex == 0) | (center == 0)] = 0.0
    one = np.flatnonzero((center == 0) & (sex == 1))[0]
    time[one], status[one] = entry[one] + 0.5, 1.0
    strata = np.where(sex == 0, 0, rng.integers(0, 5, n))
    Z = _standardized([sex] + [(center == j).astype(float) for j in range(1, 8)])
    fit = survival.fit_cox(Z, entry, time, status, strata)
    use = time > entry
    np.testing.assert_allclose(Z.T @ fit.residual, 0.0, atol=1e-5)
    assert fit.residual[center == 0].sum() == pytest.approx(0.0, abs=1e-6) and 0.0 < fit.H[center == 0].sum() == pytest.approx(1.0, abs=1e-6)
    beta, _, r, _ = cox_oracle(Z[use & (sex == 1)][:, 1:], entry[use & (sex == 1)], time[use & (sex == 1)], status[use & (sex == 1)],
                               strata=strata[use & (sex == 1)])
    np.testing.assert_allclose(fit.residual[use & (sex == 1)], r, atol=1e-5)


def test_few_jackknife_blocks():
    """The inverse of a covariance from few blocks is scaled down, and the risk share is not fitted with fewer than ten."""
    from summit.gwas import survival_results as results

    s = results.FINE
    A, A_thirds = 9.0 - 3.0 * s, np.array([26.0 - 14.0 * s, 24.0 - 4.0 * s, 20.0 + 10.0 * s])
    V, thirds = 4e-6 * (np.eye(3) + 0.2), np.array([0.0105, 0.0112, 0.0075])
    many, some = (results.fit_share(0.03, 1e-6, A, thirds, V, A_thirds, blocks) for blocks in (float("inf"), 21.0))
    same = results.fit_share(0.03, 1e-6, A, thirds, V / 0.8, A_thirds)
    assert some == pytest.approx(same) and some["test_fit"] < many["test_fit"]


def test_a_few_people_who_enter_early():
    """A few people who enter long before the others do not decide what the hazards imply for earlier ages."""
    rng = np.random.default_rng(9)
    n = 20000
    entry = np.round(np.r_[rng.uniform(20, 30, 20), rng.uniform(40, 70, n - 20)], 1)
    onset, end = 20 + 60 * rng.exponential(size=n) ** 0.25 * 1.6, entry + rng.uniform(8, 15, n)
    onset[:3] = entry[:3] + 1.0
    status = (onset <= end).astype(float)
    made = survival.survival_trait("d", rng.normal(size=(n, 2)), entry, np.round(np.where(status > 0, onset, end), 1), status, thirds=False)
    recorded, implied, note = survival.earlier_events(made.record)
    assert 0 < implied < 1.1 * recorded and not note


def _error(status, capsys) -> str:
    assert status == 2
    return capsys.readouterr().err


def test_dry_run_names_the_event_times(data, capsys):
    t = data["tmp"]
    assert main(["sumstats", "survival", "--geno", str(data["prefix"]), "--pheno", str(t / "events.tsv"), "--covar", str(t / "covar.tsv"),
                 "--out", str(t / "dry"), "--dry-run"]) == 0
    said = capsys.readouterr().out
    assert "3 trait(s): e1, e2, q" in said and "e1 (e1_time,e1_entry), e2 (e2_time)" in said and "score tests of the Cox model" in said


def test_pgen_input_gives_the_same_scores(data):
    pytest.importorskip("pgenlib")
    from test_gwas_pgen import write_pgen

    t, n = data["tmp"], data["X"].shape[0]
    write_pgen(t / "written", data["X"], [f"p{i}" for i in range(n)])
    options = Options(precision="double", block=64)
    bed = _run(data, "frombed", options=options)
    pgen = bundle_mod.Bundle(run_sumstats(geno=str(t / "written.pgen"), pheno=str(t / "events.tsv"), covar=str(t / "covar.tsv"),
                                          out=str(t / "frompgen"), quiet=True, families={"survival": True}, options=options))
    for name in ("survival_u", "survival_z", "survival_p", "beta", "se"):
        np.testing.assert_array_equal(bed.array(name), pgen.array(name))


def test_device_pass_gives_the_same_scores(data, monkeypatch):
    """The pass that runs on a GPU, here on the host: the same scores and the same variance of the tail law, with a covariate
    that the genotypes of some variants predict."""
    from summit.gwas import families as families_mod
    from summit.gwas import run as gwas_run

    t, n, X = data["tmp"], data["X"].shape[0], data["X"]
    rng = np.random.default_rng(5)
    load = np.nan_to_num(X[:, :6] - np.nanmean(X[:, :6], 0)).sum(1)
    with open(t / "covar_geno.tsv", "w") as fh:
        fh.write("FID IID age sex pc1 pc2 load\n")
        for i in range(n):
            row = "NA 1 0 0 0" if i == 3 else " ".join(f"{v:.10g}" for v in [*data["covar"][i], load[i] / load.std() + rng.normal()])
            fh.write(f"fp{i} p{i} {row}\n")
    seen = {}
    calibrate = families_mod.Survival.calibrate

    def recording(self, block):
        vv, jj = np.nonzero(self._triggered(block.valid, block.z, block.opts) & ~block.calibrated)
        for v, j in zip(vv, jj):
            if block.inside[v]:
                moments = self._moments(block, np.array([v]), block.models.extra["tail"][j])
                seen[current[0]][int(block.output[v]), int(j)] = (float(block.unexplained[v, j]), *np.concatenate(moments, axis=1)[0])
        return calibrate(self, block)

    monkeypatch.setattr(families_mod.Survival, "calibrate", recording)
    current = ["host"]
    runs = {}
    for current[0] in ("host", "device"):
        seen[current[0]] = {}
        if current[0] == "device":
            monkeypatch.setattr(gwas_run, "choose_devices", lambda name, unsupported, log: ("cpu",))
        options = Options(precision="double", block=64, **({"device": "cuda"} if current[0] == "device" else {}))
        runs[current[0]] = bundle_mod.Bundle(run_sumstats(
            geno=str(data["prefix"]), pheno=str(t / "events.tsv"), covar=str(t / "covar_geno.tsv"), out=str(t / f"dev_{current[0]}"),
            quiet=True, families={"survival": True}, options=options))
    cpu, got = runs["host"], runs["device"]
    for role in ("u", "info", "z"):
        a, b = (np.asarray(run.array(f"survival_{role}"), float) for run in (got, cpu))
        assert np.array_equal(np.isnan(a), np.isnan(b)), role
        np.testing.assert_allclose(a[np.isfinite(b)], b[np.isfinite(b)], rtol=1e-6, atol=1e-6 * np.nanmax(np.abs(b)))
    # the two factors of the variance of the tail law, pair by pair: the share that the covariates leave of the allele count
    # (well below 1 for the variants behind the covariate, and different between the two traits, whose people differ) and
    # the sums over the people under the weights of the trait
    assert seen["host"].keys() == seen["device"].keys() and len(seen["host"]) > 20
    keys = sorted(seen["host"])
    host, device = (np.array([seen[which][key] for key in keys]) for which in ("host", "device"))
    np.testing.assert_allclose(device, host, rtol=1e-9)
    assert host[:, 0].min() < 0.95 and host[:, 0].max() > 0.99
    both = [v for v, j in keys if j == 0 and (v, 1) in seen["host"]]
    assert both and max(abs(seen["host"][v, 0][0] - seen["host"][v, 1][0]) for v in both) > 1e-4
    a, b = (np.asarray(run.array("survival_p"), float) for run in (got, cpu))
    z = np.abs(np.asarray(cpu.array("survival_z"), float))
    assert (z > 2.0).sum() > 20 and got.manifest["summary"]["survival_spa"] == cpu.manifest["summary"]["survival_spa"] == len(keys)
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_risk_share_fit_against_a_direct_search():
    """The estimates, the statistics and the intervals of fit_share against a search over a grid of both quantities."""
    from summit.gwas import survival_results as results

    s = results.FINE
    A, A_thirds = 9.0 - 3.0 * s, np.array([26.0 - 14.0 * s, 24.0 - 4.0 * s, 20.0 + 10.0 * s])
    V = 4e-6 * (np.eye(3) + 0.2)
    rng = np.random.default_rng(3)
    grid = np.linspace(-0.05, 1.0, 4201)
    points = set()
    for share, h2 in ((0.2, 0.2), (0.6, 0.15), (1.0, 0.3), (0.3, 0.25), (1.0, 0.1), (0.25, 0.25)):
        thirds = rng.multivariate_normal([h2 / np.interp(share, s, a) for a in A_thirds], V)
        h = h2 / np.interp(share, s, A) + 1e-3 * rng.normal()
        got = results.fit_share(h, 1e-6, A, thirds, V, A_thirds)
        c = 1.0 / A_thirds
        W = np.linalg.inv(V)
        level = np.array([np.linalg.lstsq(np.linalg.cholesky(W).T @ c[:, [f]], np.linalg.cholesky(W).T @ thirds, rcond=None)[0][0]
                          for f in range(s.size)])
        level = np.maximum(level, 0.0)
        r = thirds[:, None] - level * c
        J = np.einsum("kf,kl,lf->f", r, W, r)[None] + (h - grid[:, None] / A) ** 2 / 1e-6
        J = np.where(grid[:, None] <= s, J, np.inf)
        least = J.min()
        assert got["test_fit"] <= least + 1e-9 and got["test_fit"] == pytest.approx(least, abs=0.05)
        inside = J <= got["test_fit"] + results.CHI2_95
        shares, values = s[inside.any(axis=0)], grid[inside.any(axis=1)]
        assert got["risk_share_low"] == pytest.approx(shares.min(), abs=0.002) and got["risk_share_high"] == pytest.approx(shares.max(), abs=0.002)
        assert got["h2_fitted_low"] == pytest.approx(values.min(), abs=0.001) and got["h2_fitted_high"] == pytest.approx(values.max(), abs=0.001)
        assert got["h2_fitted_low"] <= got["h2_fitted"] <= got["h2_fitted_high"] and got["h2_fitted"] <= got["risk_share"]
        assert got["test_liability"] == pytest.approx(J[:, -1].min() - least, abs=0.05)
        on_edge = [J[int(np.argmin(np.abs(grid - x))), f] for f, x in enumerate(s) if J[int(np.argmin(np.abs(grid - x))), f] < np.inf]
        assert got["test_hazards"] == pytest.approx(min(on_edge) - least, abs=0.35)
        for name in ("hazards", "liability"):
            t = got[f"test_{name}"]
            assert got[f"p_{name}"] == pytest.approx(0.5 * stats.chi2.sf(t, 1) if t > 0 else 1.0)
        points.add(got["fit_df"])
    assert points == {1, 2}


def test_fit_test_counts_what_is_free_at_the_fitted_point():
    """Four heritabilities less the free quantities: chi-square with 1 degree of freedom inside the allowed range, 2 on an
    edge of it (proportional hazards, or risk share 1), 3 at the corner of both."""
    from summit.gwas import survival_results as results

    s = results.FINE
    A, A_thirds = 6.0 - 2.0 * s, np.array([6.0 - 2.0 * s, 5.0 + 0.0 * s, 4.0 + 3.0 * s])
    c, V = 1.0 / A_thirds, np.eye(3) * 1e-6

    def fit(share, h2, thirds=None):
        f = int(np.searchsorted(s, share))
        return results.fit_share(h2 / A[f], 1e-6, A, h2 * c[:, f] if thirds is None else thirds, V, A_thirds)

    inside = fit(0.6, 0.2)
    assert inside["fit_df"] == 1 and abs(inside["risk_share"] - 0.6) < 0.01 and inside["test_fit"] < 1e-4
    assert inside["h2_fitted"] == pytest.approx(0.2, abs=1e-3) and inside["informative"]
    # thirds that go on changing as they do towards s = 1: the fit stops at the liability model
    edge = fit(1.0, 0.2, 0.2 * (c[:, -1] + 0.5 * (c[:, -1] - c[:, int(np.searchsorted(s, 0.8))])))
    assert edge["fit_df"] == 2 and edge["risk_share"] == 1.0 and edge["test_liability"] == 0.0 and edge["p_liability"] == 1.0
    np.testing.assert_allclose(edge["p_fit"], stats.chi2.sf(edge["test_fit"], 2))
    # thirds that favor a risk share below the heritability of the trait: the fit stops near where the two are equal
    over = fit(0.2, 0.3)
    assert over["fit_df"] == 2 and over["h2_fitted"] == pytest.approx(over["risk_share"], abs=1e-3) and 0.2 < over["risk_share"] < 0.31
    assert over["test_hazards"] == 0.0 and over["p_hazards"] == 1.0 and over["test_fit"] > 0
    # a heritability above 1 at every risk share: the corner of the range
    corner = fit(1.0, 1.2)
    assert corner["fit_df"] == 3 and corner["risk_share"] == corner["h2_fitted"] == 1.0
    # no positive heritability: every risk share fits alike, and none is reported
    assert fit(0.5, 0.2, np.array([-2e-3, -1e-3, -3e-3])) is None and fit(0.5, -0.1, np.full(3, 0.01)) is None


def test_model_tests_and_intervals_hold_their_level():
    """Draws at proportional hazards, at the liability model and between them: the tests reject a true model about 1 time in 20
    or less, the fit test about 1 time in 20, and the intervals hold the truth."""
    from summit.gwas import survival_results as results

    s = results.FINE
    A, A_thirds = 9.0 - 3.0 * s, np.array([26.0 - 14.0 * s, 24.0 - 4.0 * s, 20.0 + 10.0 * s])
    V = 2.5e-6 * (np.eye(3) + 0.1)
    rng = np.random.default_rng(8)
    for share, h2 in ((0.25, 0.25), (0.55, 0.25), (1.0, 0.25)):
        f = int(np.searchsorted(s, share))
        fits = [results.fit_share(h2 / A[f] + 2e-3 * rng.normal(), 4e-6, A, rng.multivariate_normal(h2 / A_thirds[:, f], V), V, A_thirds)
                for _ in range(600)]
        rate = lambda key: np.mean([x[key] < 0.05 for x in fits])
        assert 0.02 < rate("p_fit") < 0.085
        assert np.mean([x["risk_share_low"] - 1e-9 <= s[f] <= x["risk_share_high"] + 1e-9 for x in fits]) > 0.92
        assert np.mean([x["h2_fitted_low"] <= h2 <= x["h2_fitted_high"] for x in fits]) > 0.92
        if share == h2:
            assert rate("p_hazards") < 0.085 and rate("p_liability") > 0.5
        if share == 1.0:
            assert rate("p_liability") < 0.085 and rate("p_hazards") > 0.5


def test_profile_limits():
    S = np.array([0.999, 0.95, 0.8, 0.5])
    np.testing.assert_allclose(survival.profile(S, 0.0), 1.0)
    np.testing.assert_allclose(np.sqrt(256.0) * survival.profile(S, 256.0), survival.liability_profile(S), rtol=0.012)
    # a small variance takes the hazard ratio down by about the variance times the cumulative hazard
    np.testing.assert_allclose(1 - survival.profile(S, 0.05), 0.05 * -np.log(S), rtol=0.12)
    assert np.all(np.diff([survival.profile(np.array([0.7]), v)[0] for v in survival.GRID]) < 0)


def _draws(rng, r, n, n1, count=2_000_000, batch=200_000):
    """The score of a variant with n1 heterozygous carriers among n people when everyone draws a residual from r."""
    m = n1 / n
    parts = [(1 - m) * rng.choice(r, size=(batch, int(n1))).sum(axis=1) +
             rng.normal(0.0, np.sqrt(m * m * (n - n1) * r.var()), batch) for _ in range(count // batch)]     # many small terms
    return np.concatenate(parts), np.sqrt(((n - n1) * m * m + n1 * (1 - m) ** 2) * r.var())


def _saddle(law, z, n, n1):
    return survival.saddlepoint_p(law, np.atleast_1d(float(z)), np.array([n - n1]), np.array([n1]), np.array([0.0]))[0]


def test_saddlepoint_tail_against_draws():
    """The tail of the score of a rare variant, where the normal law is far off, against direct draws of the same model."""
    rng = np.random.default_rng(5)
    n, n1 = 4000, 12.0
    # a skewed continuous law: the saddlepoint tail is that of the draws
    r = rng.exponential(1.0, n)
    r -= r.mean()
    law = survival.ResidualLaw(r)
    assert abs(law.variance - r.var()) < 1e-9 * r.var() and abs(law.mean) < 1e-12
    score, sd = _draws(rng, r, n, n1)
    for z in (3.0, 4.0):
        exact = (np.abs(score) >= z * sd).mean()
        assert abs(np.log(_saddle(law, z, n, n1) / exact)) < 0.06 and abs(np.log(2 * stats.norm.sf(z) / exact)) > 0.7
    # the residuals of a rare event: the score of 12 carriers takes one value per number of them with the event, and the
    # saddlepoint P value lies between the probability of more events and that of as many or more
    events = 60
    hazard = rng.gamma(2.0, 0.0075, n)
    r = -hazard
    r[:events] += 1.0
    r -= r.mean()
    law = survival.ResidualLaw(r)
    score, sd = _draws(rng, r, n, n1)
    m = n1 / n
    for k in (2, 3):
        at = (1 - m) * (k - n1 * events / n)                    # k carriers with the event, the others' hazards at the mean
        more, as_many = (score >= at + 0.4).mean(), (score >= at - 0.4).mean()
        found = _saddle(law, at / sd, n, n1)
        assert more < found < as_many and 2 * stats.norm.sf(at / sd) < 0.05 * more
    # many carriers and a symmetric residual: the normal law
    sym = np.r_[np.ones(2000), -np.ones(2000)] * 0.3
    found = survival.saddlepoint_p(survival.ResidualLaw(sym), np.array([2.5, 4.0]), np.full(2, 1000.0), np.full(2, 2000.0), np.full(2, 1000.0))
    np.testing.assert_allclose(found, 2 * stats.norm.sf([2.5, 4.0]), rtol=0.02)


def test_report_reads_both_outputs(cohort, capsys):
    assert main(["report", str(cohort / "gw.sumstats")]) == 0
    text = capsys.readouterr().out
    assert "event times (the linear statistics" in text and "survival model: score test for 2 trait(s)" in text
    assert main(["report", str(cohort / "fit.survival.json")]) == 0
    text = capsys.readouterr().out
    assert "heritability of event times" in text and "risk share" in text and "d2" in text
    assert main(["report", str(cohort / "gw.sumstats"), "--release-check", "--min-count", "100000"]) != 0
    assert "d1: events" in capsys.readouterr().out


def test_spans_add_up_what_direct_sums_do():
    """Sums over people at risk and over the event times of a person, for values that differ by many orders of magnitude."""
    rng = np.random.default_rng(5)
    for _ in range(50):
        people, times = int(rng.integers(1, 60)), int(rng.integers(1, 40))
        first = rng.integers(0, times + 1, people)
        last = np.maximum(first, rng.integers(0, times + 1, people))
        value, step = np.exp(rng.uniform(-40, 0, (people, 2))), np.exp(rng.uniform(0, 40, times))
        spans = survival.Spans(first, last, times)
        at = (np.arange(times)[:, None] >= first) & (np.arange(times)[:, None] < last)
        np.testing.assert_allclose(spans.over_people(value), at.astype(float) @ value, rtol=1e-13)
        np.testing.assert_allclose(spans.over_people(value[:, 0]), at.astype(float) @ value[:, 0], rtol=1e-13)
        np.testing.assert_allclose(spans.over_times(step), at.T.astype(float) @ step, rtol=1e-13)


def test_people_who_are_hardly_at_risk_together():
    """Young women and older men with a brief overlap, in which only men have the event: the estimate of the sex effect has no
    bound, and the women's hazard ends far below the men's although most events of the women come when no man is at risk."""
    rng = np.random.default_rng(11)
    n = 1500
    men = np.arange(2 * n) >= n
    entry = np.where(men, rng.uniform(55, 65, 2 * n), rng.uniform(40, 45, 2 * n))
    end = entry + rng.uniform(8, 12, 2 * n)
    onset = entry + rng.exponential(30.0, 2 * n)
    onset = np.where(~men & (onset > 55.0), 1e3, onset)
    status = (onset <= end).astype(float)
    time = np.minimum(onset, end)
    fit = survival.fit_cox(men[:, None].astype(float) - 0.5, entry, time, status)
    assert fit.coefficients[0] > 12.0                                            # as far as the information goes
    # each sex alone gives the same residuals: the few men who enter while women are at risk apart, nobody's hazard is shared
    for own in (men, ~men):
        alone = survival.fit_cox(np.empty((int(own.sum()), 0)), entry[own], time[own], status[own])
        np.testing.assert_allclose(fit.residual[own], alone.residual, atol=2e-2)
    np.testing.assert_allclose(fit.residual.sum(), 0.0, atol=1e-6)
    np.testing.assert_allclose(fit.residual[men].sum(), 0.0, atol=1e-4)
