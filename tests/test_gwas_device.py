"""`summit sumstats --device` against least squares and the CPU engine. The device pass runs with NumPy here; set
SUMMIT_TEST_DEVICE=cuda to run it on a GPU as well. Synthetic data only."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from summit.core.products import ProductError
from summit.entrypoint import main
from summit.gwas import bundle as bundle_mod
from summit.gwas import device as device_pass
from summit.gwas import engine, families, parts
from summit.gwas import run as gwas_run
from summit.gwas.engine import Options
from summit.gwas.setup import prepare

import gwas_helpers as H
from test_gwas_pgen import write_pgen

DEVICES = [("cpu",), ("cpu", "cpu", "cpu")] + [tuple(d.split("+")) for d in os.environ.get("SUMMIT_TEST_DEVICE", "").split(",") if d]
ARRAYS = ("beta", "se", "af", "n")
TESTS = ("logistic_z", "logistic_p", "logistic_u", "logistic_info")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("gwas_device")
    d = H.synthetic(tmp)
    d["tmp"] = tmp
    return d


@pytest.fixture(params=DEVICES, ids="+".join)
def devices(request, monkeypatch):
    """The runs of the test that ask for cuda use these devices."""
    chosen = request.param
    choose = lambda name, unsupported, log: chosen if name != "cpu" else ()
    monkeypatch.setattr(gwas_run, "choose_devices", choose)
    monkeypatch.setattr("summit.commands.sumstats.resolve_devices", lambda name: choose(name, (), None))
    return chosen


def _run(data, out, geno=None, pheno="pheno.tsv", **kw):
    t = data["tmp"]
    options = Options(**{"block": 64, **kw.pop("options", {})})
    return bundle_mod.Bundle(gwas_run.run_sumstats(
        geno=str(geno or data["prefix"]), pheno=str(t / pheno), covar=str(t / "covar.tsv"), out=str(out), options=options,
        quiet=True, **kw))


def _written(folder, X, Y, C):
    """Files of genotypes, traits and covariates (arrays with a row per person)."""
    H.write_bed(folder / "geno", X)
    for name, table in (("pheno", Y), ("covar", C)):
        frame = pd.DataFrame(table, columns=[f"{name}{k}" for k in range(table.shape[1])])
        frame.insert(0, "IID", [f"p{i}" for i in range(len(X))])
        frame.insert(0, "FID", [f"fp{i}" for i in range(len(X))])
        frame.to_csv(folder / f"{name}.tsv", sep="\t", index=False, na_rep="NA")
    return {"tmp": folder, "prefix": folder / "geno"}


def _same(a, b, names, rtol, atol=0.0):
    for name in names:
        x, y = np.asarray(a.array(name), float), np.asarray(b.array(name), float)
        scale = np.nanmax(np.abs(y), axis=1, keepdims=True) if name in ("beta", "logistic_z", "logistic_u") else 0.0
        assert np.array_equal(np.isnan(x), np.isnan(y)), name
        assert np.nanmax(np.abs(x - y) / (np.abs(y) + scale + (np.abs(y) == 0))) <= rtol, name


@pytest.mark.parametrize("precision", ["single", "double"])
def test_least_squares(data, devices, tmp_path, precision):
    """Traits with their own missing values and covariates, missing calls, monomorphic and all-heterozygous variants."""
    got = _run(data, tmp_path / "x", options=dict(device="cuda", precision=precision))
    beta, se, n = H.oracle_linear(data)
    tolerance = 3e-6 if precision == "single" else 2e-7
    for name, expected in (("beta", beta), ("se", se)):
        value = np.asarray(got.array(name), float)
        assert np.array_equal(np.isnan(value), np.isnan(expected))
        np.testing.assert_allclose(value, expected, rtol=tolerance, atol=tolerance * np.nanmax(np.abs(expected)))
    np.testing.assert_array_equal(got.array("n"), n)
    _same(got, _run(data, tmp_path / "cpu", options=dict(precision="double")), ("af",), 0.0)


@pytest.mark.parametrize("firth", ["exact", "approx"])
def test_binary_traits(data, devices, tmp_path, firth):
    """Score tests, saddlepoint P values and Firth fits, which run on the host for the pairs that need them."""
    options = dict(precision="double", firth=firth, firth_threshold=0.01)
    got = _run(data, tmp_path / "x", binary=True, options=dict(options, device="cuda"))
    cpu = _run(data, tmp_path / "cpu", binary=True, options=options)
    _same(got, cpu, ARRAYS, 3e-7)
    _same(got, cpu, TESTS, 1e-6)
    a, b = (pd.read_csv(run.path / "firth.tsv", sep="\t").sort_values(["VARIANT_INDEX", "TRAIT"]) for run in (got, cpu))
    assert len(b) > 5
    assert a[["VARIANT_INDEX", "SNP", "TRAIT", "CONVERGED"]].to_numpy().tolist() \
        == b[["VARIANT_INDEX", "SNP", "TRAIT", "CONVERGED"]].to_numpy().tolist()
    np.testing.assert_allclose(a[["BETA", "SE", "P"]], b[["BETA", "SE", "P"]], rtol=1e-5)
    counts = [{key: run.manifest["summary"][key] for key in ("variants", "downdates", *families.LOGISTIC.counts)} for run in (got, cpu)]
    assert counts[0] == counts[1] and counts[0]["spa"] > 5
    assert list(got.manifest["summary"]) == list(cpu.manifest["summary"])


def test_normal_p_values_without_candidates(data, devices, tmp_path):
    """Without saddlepoint and Firth steps no variant comes back to the host."""
    options = dict(precision="double", spa=False, firth_threshold=0.0)
    got = _run(data, tmp_path / "x", binary=True, options=dict(options, device="cuda"))
    _same(got, _run(data, tmp_path / "cpu", binary=True, options=options), ARRAYS + TESTS, 1e-6)
    assert got.manifest["summary"]["spa"] == got.manifest["summary"]["firth"] == 0


def test_a_covariate_category_without_any_call(devices, tmp_path):
    """Every call of one category is missing at each variant, so its indicator leaves the model there. Many covariates and
    few patterns, so that the products of two covariates are held per pattern."""
    rng = np.random.default_rng(3)
    n, m = 900, 60
    X = rng.binomial(2, rng.uniform(0.05, 0.95, m), size=(n, m)).astype(float)
    batch = rng.integers(0, 7, n)
    for j in range(m):
        X[(batch == 1 + j % 6) | (rng.random(n) < 0.01 * (j % 3)), j] = np.nan
    C = np.column_stack([rng.normal(size=(n, 2)), batch[:, None] == np.arange(1, 7)]).astype(float)
    Y = np.column_stack([C @ rng.normal(size=8) + rng.normal(size=n) for _ in range(3)])
    Y[rng.random(n) < 0.2, 1] = np.nan
    data = _written(tmp_path, X, Y, C)
    got, cpu = (_run(data, tmp_path / out, options=dict(precision="double", **more))
                for out, more in (("x", dict(device="cuda")), ("cpu", {})))
    assert np.isfinite(got.array("beta")).all()
    _same(got, cpu, ARRAYS, 3e-7)


@pytest.mark.parametrize("precision", ["single", "double"])
def test_traits_measured_in_few_and_in_most_people(devices, tmp_path, precision, monkeypatch):
    """Sums over missing calls start from everyone for the one kind and from the trait's own people for the other."""
    rng = np.random.default_rng(12)
    n, m = 900, 90
    X = rng.binomial(2, rng.uniform(0.05, 0.5, m), (n, m)).astype(float)
    X[rng.random((n, m)) < rng.choice([0.0, 0.02, 0.2], m)] = np.nan
    C = np.column_stack([rng.normal(size=(n, 2)), np.eye(4)[rng.integers(0, 4, n)][:, 1:]])
    Y = 0.2 * np.nan_to_num(X[:, :6], nan=1.0) + C[:, :1] + rng.normal(size=(n, 6))
    for share, traits in ((0.25, [0, 3]), (0.95, [1]), (0.4, [2]), (0.8, [4])):      # 5: everyone; 0 and 3: the same people
        Y[np.ix_(rng.random(n) > share, traits)] = np.nan
    data, seen = _written(tmp_path, X, Y, C), []
    make = device_pass._Worker.__init__
    monkeypatch.setattr(device_pass._Worker, "__init__", lambda self, *a: (make(self, *a), seen.append(self.fewer)) and None)
    got, cpu = (_run(data, tmp_path / out, options=dict(precision=precision, **more))
                for out, more in (("x", dict(device="cuda")), ("cpu", {})))
    assert np.asarray(seen[0].tolist()).sum() == 2 and len(seen[0]) == 5
    _same(got, cpu, ("beta", "se", "n", "af"), 3e-5 if precision == "single" else 1e-7)


@pytest.mark.parametrize("precision", ["single", "double"])
def test_person_with_an_extreme_trait_value(devices, tmp_path, precision):
    """A code left in the data, far from every other value: where its person has no call, the regression is one without it."""
    rng = np.random.default_rng(2)
    n, m = 1500, 24
    X = rng.binomial(2, rng.uniform(0.2, 0.8, m), size=(n, m)).astype(float)
    X[rng.random((n, m)) < 0.05] = np.nan
    X[17, ::2] = np.nan
    C = rng.normal(size=(n, 3))
    Y = np.column_stack([C @ rng.normal(size=3) + rng.normal(size=n) for _ in range(2)])
    Y[17, 0] = 1e4 if precision == "single" else 1e6
    data = _written(tmp_path, X, Y, C)
    got, cpu = (_run(data, tmp_path / out, options=dict(precision=precision, **more))
                for out, more in (("x", dict(device="cuda")), ("cpu", {})))
    se = cpu.array("se")
    assert (np.abs(got.array("beta") - cpu.array("beta")) / se).max() < 0.03
    np.testing.assert_allclose(got.array("se"), se, rtol=1e-3 if precision == "single" else 1e-5)


@pytest.mark.parametrize("precision", ["single", "double"])
def test_tiles_of_missing_calls(data, monkeypatch, tmp_path, precision):
    """Little working memory: a few variants at a time, and then one."""
    monkeypatch.setattr(gwas_run, "choose_devices", lambda name, unsupported, log: ("cpu",))
    options = dict(device="cuda", precision=precision)
    whole = _run(data, tmp_path / "whole", options=options)
    make, widths = device_pass._Worker.__init__, []
    over = device_pass._Worker._over_missing

    def counted(self, block, at):
        widths.append(len(at))
        return over(self, block, at)
    monkeypatch.setattr(device_pass._Worker, "_over_missing", counted)
    for memory in (1 << 20, 1 << 12):
        def small(self, *args):
            make(self, *args)
            self.p.scratch_bytes = memory
        monkeypatch.setattr(device_pass._Worker, "__init__", small)
        widths.clear()
        _same(_run(data, tmp_path / f"tiles{memory}", options=options), whole, ARRAYS, 1e-6)
        assert (max(widths) == 1) == (memory == 1 << 12) and max(widths) < 64, widths


def test_wrong_sums_over_missing_calls_stop_the_run(data, monkeypatch, tmp_path):
    monkeypatch.setattr(gwas_run, "choose_devices", lambda name, unsupported, log: ("cpu",))
    make = device_pass._Worker.__init__
    for column in range(3):
        def off(self, *args):
            make(self, *args)
            self.expected[:, column] *= 1.01
        monkeypatch.setattr(device_pass._Worker, "__init__", off)
        with pytest.raises(ProductError, match="missing calls"):
            _run(data, tmp_path / "wrong", options=dict(device="cuda"))


def test_parts_and_devices_give_one_result(data, devices, tmp_path):
    """The parts of a run join to its bits, on any number of devices."""
    options = dict(device="cuda", firth_threshold=0.01)
    whole = _run(data, tmp_path / "whole", binary=True, options=options)
    for k in (1, 2, 3):
        _run(data, tmp_path / "split", binary=True, options=options, part=(k, 3))
    joined = bundle_mod.Bundle(parts.merge_parts(str(tmp_path / "split"), quiet=True))
    for name in ARRAYS + TESTS:
        assert np.asarray(joined.array(name)).tobytes() == np.asarray(whole.array(name)).tobytes(), name
    assert (joined.path / "firth.tsv").read_text() == (whole.path / "firth.tsv").read_text()
    assert joined.manifest["summary"] == whole.manifest["summary"]


def test_plink2_files(data, devices, tmp_path):
    write_pgen(tmp_path / "written", data["X"], [f"p{i}" for i in range(len(data["X"]))])
    options = dict(device="cuda", firth_threshold=0.01)
    bed, pgen = (_run(data, tmp_path / out, geno=geno, binary=True, options=options)
                 for out, geno in (("bed", None), ("pgen", str(tmp_path / "written.pgen"))))
    for name in ARRAYS + TESTS:
        assert np.asarray(pgen.array(name)).tobytes() == np.asarray(bed.array(name)).tobytes(), name


def test_command(data, devices, tmp_path, capsys):
    t = data["tmp"]
    argv = ["sumstats", "binary", "--geno", str(data["prefix"]), "--pheno", str(t / "pheno.tsv"), "--covar", str(t / "covar.tsv"),
            "--trait", "b1,b2", "--device", "cuda", "--block", "100", "--out", str(tmp_path / "x")]
    assert main(argv + ["--dry-run"]) == 0
    assert f"on {', '.join(devices)}" in capsys.readouterr().out
    assert main(argv) == 0
    log = (tmp_path / "x.log").read_text()
    assert "240 variants in blocks of 100" in log and "passed their integrity check" in log
    manifest = bundle_mod.Bundle(tmp_path / "x.sumstats").manifest
    assert manifest["options"]["device"] == "cuda" and manifest["options"]["block"] == 100


def test_too_many_traits_for_the_memory(data, monkeypatch):
    setup = prepare(str(data["prefix"]), str(data["tmp"] / "pheno.tsv"), None, str(data["tmp"] / "covar.tsv"), None, (), None, False)
    monkeypatch.setattr(device_pass, "free_device_memory", lambda devices: 24 << 30)
    assert device_pass.Inputs(setup, Options(), ("cuda:0",)).opts.block == device_pass.WIDEST_BLOCK
    monkeypatch.setattr(device_pass, "free_device_memory", lambda devices: 2 << 30)
    with pytest.raises(MemoryError, match="Give fewer traits at a time"):
        device_pass.Inputs(setup, Options(), ("cuda:0",))
