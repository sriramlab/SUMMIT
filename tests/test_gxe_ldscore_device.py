"""One-context G×E LD scores on devices (summit.ldscore.gwe_ldscore_device) against the Python engine with the same
random vectors. The device engine runs with NumPy here; set SUMMIT_TEST_DEVICE=cuda to run it on a GPU as well.
Synthetic data only."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pgenlib")

from summit.ldscore import gw_ldscore_device, gwe_ldscore
from summit.ldscore.gwe_ldscore import GenomewideEnvLDScore, generate_references_on_devices
from summit.ldscore.gxe_multi import generate_multi_environment_references
from test_pgen_gwld import _Log, _write_hardcall_pgen, _write_matching_bed

DEVICES = [("cpu",), ("cpu", "cpu", "cpu")] + [tuple(d.split("+")) for d in os.environ.get("SUMMIT_TEST_DEVICE", "").split(",") if d]
PEOPLE, VARIANTS = 211, 43
FEATURES = ("inv_sqrt_resvar_x_all", "inv_sqrt_resvar_w_all", "norm_x_all", "norm_w_all", "diag_nxe_x_all",
            "diag_nxe_w_all", "corr_xw_all", "score_x_all", "score_w_all", "genotype_missing_call_count",
            "genotype_missing_environment_correlation", "genotype_missing_phenotype_correlation")
SCORES = ("gxx_ldscore", "gxe_ldscore", "exg_ldscore", "gee_ldscore", "population_same_individual_products")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    folder, rng = tmp_path_factory.mktemp("gxe"), np.random.default_rng(11)
    calls = rng.binomial(2, rng.uniform(0.04, 0.96, VARIANTS)[:, None], (VARIANTS, PEOPLE)).astype(np.int8)
    calls[1:] = np.where(rng.random((VARIANTS - 1, PEOPLE)) < 0.3, calls[:-1], calls[1:])
    calls[rng.random(calls.shape) < rng.choice([0, 0.03], (VARIANTS, 1))] = -9
    calls[9, : PEOPLE // 4] = -9
    _write_matching_bed(folder / "g", calls)
    _write_hardcall_pgen(folder / "h", calls)
    ids = pd.DataFrame({"FID": [f"f{i}" for i in range(PEOPLE)], "IID": [f"i{i}" for i in range(PEOPLE)]})
    ids.assign(E=rng.gamma(2.0, size=PEOPLE), age=rng.normal(size=PEOPLE)).to_csv(folder / "e.env", sep="\t", index=False)
    ids.assign(c1=rng.normal(size=PEOPLE), c2=rng.random(PEOPLE) < 0.4).astype({"c2": float}).to_csv(
        folder / "c.cov", sep="\t", index=False)
    trait = rng.normal(size=PEOPLE) + 0.3 * np.maximum(calls[4], 0)
    trait[:5] = np.nan                                                          # these people are left out
    ids.assign(Y=trait).to_csv(folder / "y.pheno", sep="\t", index=False, na_rep="NA")
    pd.DataFrame({"base": 1.0, "some": (rng.random(VARIANTS) < 0.4) * 1.0, "weight": rng.random(VARIANTS)}).to_csv(
        folder / "a.annot", sep="\t", index=False)
    return folder


def _threads():
    """The native module keeps the thread count of its first use in the process, which may be another test's."""
    try:
        from summit import gxeldcore
    except ImportError:
        return 2
    return int(gxeldcore.configured_blas_threads()) or 2


def _engine(folder, out, *, genotypes="g.bed", **options):
    settings = dict(annot_path=str(folder / "a.annot"), covar_path=str(folder / "c.cov"), rand_dist="rademacher",
                    num_vecs=30, step_size=5, seed=3, dtype="float64", num_threads=_threads(), env_col="E", target_xz_mem=0.05,
                    pheno_path=str(folder / "y.pheno"), pheno_col="Y")
    settings.update(options)
    return GenomewideEnvLDScore(bed_path=str(folder / genotypes), env_path=str(folder / "e.env"), out_path=str(out),
                                log=_Log(), low_level=None, **settings)


def _run(folder, out, devices=None, *, monkeypatch=None, **options):
    engine = _engine(folder, out, **options)
    if devices:
        engine.devices = devices
        monkeypatch.setattr(gwe_ldscore, "free_device_memory", lambda devices: 1 << 30)
    try:
        engine._compute_ldscore()
    finally:
        engine.close()
    return engine


def _compare(expected, found, tolerance, features=1e-8):
    for name in FEATURES + SCORES:
        a, b = getattr(expected, name), getattr(found, name)
        assert (a is None) == (b is None), name
        if a is not None:
            np.testing.assert_allclose(b, a, rtol=0, err_msg=name,
                                       atol=(tolerance if name in SCORES else features) * max(1e-300, np.abs(a).max()))


@pytest.mark.parametrize("options", [
    dict(), dict(kernel_mode="raw_projected"), dict(genotype_scale="hwe", ddof=0), dict(annot_path=None, covar_path=None),
    dict(pheno_path=None, pheno_col=None, rand_dist="spherical", step_size=100), dict(probe_offset=7, rand_dist="normal")])
def test_devices_repeat_the_python_engine(data, tmp_path, monkeypatch, options):
    expected = _run(data, tmp_path / "python", **options)
    for index, devices in enumerate(DEVICES):
        found = _run(data, tmp_path / f"device{index}", devices, monkeypatch=monkeypatch, **options)
        _compare(expected, found, 1e-8)
        for suffix in (".gxe.ref.json", ".gxx.ldscore.gz", ".gee.ldscore.gz", ".gxe.diag.tsv.gz"):
            assert (tmp_path / f"device{index}{suffix}").exists()
        short = _run(data, tmp_path / f"short{index}", devices, monkeypatch=monkeypatch, **{**options, "dtype": "float32"})
        _compare(expected, short, 1e-5)


@pytest.mark.parametrize("devices", DEVICES)
def test_rounds_blocks_and_tiles_do_not_matter(data, tmp_path, monkeypatch, devices):
    expected = _run(data, tmp_path / "a", devices, monkeypatch=monkeypatch)
    monkeypatch.setattr(gw_ldscore_device, "WIDEST_BLOCK", 16)
    monkeypatch.setattr(gw_ldscore_device, "TILE", 9)
    monkeypatch.setattr(gw_ldscore_device, "plan", lambda free, studies, count, step, n: (3 * step, 7))
    found = _run(data, tmp_path / "b", devices, monkeypatch=monkeypatch)
    assert any("rounds of two passes" in line for line in found.log.messages) or len(devices) > 4
    _compare(expected, found, 1e-10, 1e-12)


@pytest.mark.parametrize("devices", DEVICES)
def test_pgen_hard_calls(data, tmp_path, monkeypatch, devices):
    """A1 of the .bed is ALT and A1 of a .pgen run is REF, so the scores of the phenotype change sign."""
    expected = _run(data, tmp_path / "bed", devices, monkeypatch=monkeypatch)
    found = _run(data, tmp_path / "pgen", devices, genotypes="h.pgen", monkeypatch=monkeypatch)
    python = _run(data, tmp_path / "python", genotypes="h.pgen")
    np.testing.assert_allclose(found.score_x_all, python.score_x_all, atol=1e-8)
    np.testing.assert_allclose(found.score_w_all, python.score_w_all, atol=1e-8)
    found.score_x_all, found.score_w_all = -found.score_x_all, -found.score_w_all
    _compare(expected, found, 1e-12, 1e-12)


@pytest.mark.parametrize("devices", DEVICES)
def test_environments_of_one_run_match_their_own_runs(data, tmp_path, monkeypatch, devices):
    monkeypatch.setattr(gwe_ldscore, "free_device_memory", lambda devices: 1 << 30)
    engines = [_engine(data, tmp_path / f"both.{name}", env_col=name) for name in ("E", "age")]
    for engine in engines:
        engine.devices = devices
    record = json.loads(generate_references_on_devices(engines, tmp_path / "both.gxe.multi.json").read_text())
    assert [entry["environment"] for entry in record["references"]] == ["E", "age"]
    for engine in engines:
        assert (tmp_path / f"both.{engine.env_name}.gxe.ref.json").exists()
        alone = _run(data, tmp_path / f"alone.{engine.env_name}", devices, env_col=engine.env_name, monkeypatch=monkeypatch)
        _compare(alone, engine, 1e-12, 1e-12)
        engine.close()
    with pytest.raises(FileExistsError):
        generate_references_on_devices(engines, tmp_path / "both.gxe.multi.json")


@pytest.mark.parametrize("devices", DEVICES)
def test_rare_variants_and_a_context_with_an_outlier(data, tmp_path, monkeypatch, devices):
    """The fourth power of the outlier is 1e8 times that of a usual carrier, whose own value decides the diagonal of W."""
    n, copies, rng = 6000, np.r_[[1] * 25, [4] * 10, [900] * 5], np.random.default_rng(2)
    calls = np.zeros((40, n), np.int8)
    for row, count in zip(calls, copies):
        row[rng.permutation(n)[:count]] = 1
    _write_matching_bed(tmp_path / "g", calls)
    context = rng.standard_normal(n)
    context[11] = 500.0
    ids = pd.DataFrame({"FID": [f"f{i}" for i in range(n)], "IID": [f"i{i}" for i in range(n)]})
    ids.assign(E=context).to_csv(tmp_path / "e.env", sep="\t", index=False)
    ids.assign(c1=rng.normal(size=n)).to_csv(tmp_path / "c.cov", sep="\t", index=False)
    options = dict(annot_path=None, pheno_path=None, pheno_col=None, step_size=16)
    expected = _run(tmp_path, tmp_path / "python", **options)
    found = _run(tmp_path, tmp_path / "device", devices, monkeypatch=monkeypatch, **options)
    for name in ("inv_sqrt_resvar_w_all", "diag_nxe_w_all"):
        error = np.abs(getattr(found, name) / getattr(expected, name) - 1.0)
        assert np.median(error) < 1e-7 and np.quantile(error, 0.9) < 1e-3, name
        assert (error[25:] < 1e-3).all(), name


FLAT = [5, 8, 9, 17]


def test_a_block_with_as_many_variants_as_people(tmp_path):
    """Its genotypes must not be taken for a transposed matrix."""
    from bed_reader import open_bed
    from summit.ldscore.gxe_score import _read_genotype_block
    people = 40
    calls = np.random.default_rng(3).binomial(2, 0.4, (people + 9, people)).astype(np.int8)
    _write_matching_bed(tmp_path / "g", calls)
    ids = pd.DataFrame({"FID": [f"f{i}" for i in range(people)], "IID": [f"i{i}" for i in range(people)]})
    ids.assign(E=np.random.default_rng(5).normal(size=people)).to_csv(tmp_path / "e.env", sep="\t", index=False)
    options = dict(annot_path=None, covar_path=None, pheno_path=None, pheno_col=None)
    square = _run(tmp_path, tmp_path / "square", step_size=people, **options)
    other = _run(tmp_path, tmp_path / "other", step_size=17, **options)
    for name in ("inv_sqrt_resvar_x_all", "inv_sqrt_resvar_w_all", "corr_xw_all"):
        np.testing.assert_allclose(getattr(square, name), getattr(other, name), rtol=1e-10, err_msg=name)
    with open_bed(tmp_path / "g.bed") as bed:
        block = _read_genotype_block(bed, np.arange(people), 0, people, genotype_scale="empirical", ddof=1, eps_var=1e-10,
                                     num_threads=1)
    x = calls[:people].T - calls[:people].mean(axis=1)
    np.testing.assert_allclose(block, x / x.std(axis=0, ddof=1), atol=1e-12)


@pytest.fixture(scope="module")
def with_flat(data, tmp_path_factory):
    """Genotypes in which nobody, everybody or no called person carries a few variants, and one variant that a covariate
    explains, with the tables of `data` and annotations that give these variants weight."""
    folder, rng = tmp_path_factory.mktemp("flat"), np.random.default_rng(1)
    calls = rng.binomial(2, 0.3, (23, PEOPLE)).astype(np.int8)
    group = pd.read_csv(data / "c.cov", sep="\t").c2.to_numpy()
    calls[5], calls[8], calls[9], calls[17] = 0, 1, -9, group
    calls[2, 7:] = 0                                                            # a rare variant stays
    calls[2, 6] = 1
    for name in ("e.env", "c.cov", "y.pheno"):
        (folder / name).write_bytes((data / name).read_bytes())
    _write_matching_bed(folder / "g", calls)
    pd.DataFrame({"base": 1.0, "some": (np.arange(23) % 2) * 1.0}).to_csv(folder / "a.annot", sep="\t", index=False)
    return folder


@pytest.mark.parametrize("options", [dict(), dict(kernel_mode="raw_projected"), dict(genotype_scale="hwe")])
def test_variants_without_variation_have_no_weight(with_flat, tmp_path, monkeypatch, options):
    """They stay in the reference as zeros, on every route, and the masses count the others."""
    expected = _run(with_flat, tmp_path / "python", **options)
    kept = np.setdiff1d(np.arange(23), FLAT)
    np.testing.assert_array_equal(expected.nsnps_bin, [kept.size, (kept % 2).sum()])
    assert any("4 of 23 variants do not vary" in line for line in expected.log.messages)
    for name in ("inv_sqrt_resvar_x_all", "inv_sqrt_resvar_w_all", "norm_x_all", "diag_nxe_w_all", "corr_xw_all"):
        assert not getattr(expected, name)[FLAT].any() and getattr(expected, name)[kept].all(), name
    for name in SCORES[:4]:
        assert np.abs(getattr(expected, name)[FLAT]).max() < 1e-25, name
    table = pd.read_csv(tmp_path / "python.gxe.diag.tsv.gz", sep="\t")
    assert len(table) == 23 and not table.iloc[FLAT, 5:].any(axis=None)
    for index, devices in enumerate(DEVICES):
        found = _run(with_flat, tmp_path / f"device{index}", devices, monkeypatch=monkeypatch, **options)
        _compare(expected, found, 1e-8)
        np.testing.assert_array_equal(found.annot, expected.annot)


@pytest.mark.parametrize("memory", [0.05, 40_000 / 1024 ** 3])
@pytest.mark.parametrize("backend", ["direct", "python"])
def test_native_routes_agree_on_flat_variants(with_flat, tmp_path, backend, memory):
    """The native context of one environment, and the shared run of two with room for both or for one at a time."""
    gxeldcore = pytest.importorskip("summit.gxeldcore")
    try:
        gwe_ldscore._validate_native_blas_runtime(dict(gxeldcore.build_info()))
    except RuntimeError as reason:                                              # NumPy from PyPI carries its own BLAS
        pytest.skip(str(reason))
    options = dict(annot_path=None, pheno_path=None, pheno_col=None, target_xz_mem=memory)
    engines = [_engine(with_flat, tmp_path / f"both.{name}", env_col=name, **options) for name in ("E", "age")]
    generate_multi_environment_references(engines, batch_manifest=tmp_path / "both.gxe.multi.json", requested_backend=backend)
    for engine in engines:
        expected = _run(with_flat, tmp_path / f"alone.{engine.env_name}", env_col=engine.env_name, **options)
        native = _run(with_flat, tmp_path / f"native.{engine.env_name}", env_col=engine.env_name, native_backend="direct", **options)
        assert expected.nsnps_bin == 23 - len(FLAT)
        for found in (native, engine):
            _compare(expected, found, 1e-10)
            np.testing.assert_array_equal(found.annot, expected.annot)
        engine.close()


def test_flat_variants_change_nothing_else(data, tmp_path):
    """The commands give the same fit with and without variants that nobody carries, for one context and for a table. In
    the larger file they are a chromosome of their own, which the jackknife over chromosomes leaves out."""
    from summit.entrypoint import main
    calls = np.random.default_rng(4).binomial(2, 0.3, (60, PEOPLE)).astype(np.int8)
    pd.read_csv(data / "e.env", sep="\t").drop(columns=["E", "age"]).assign(
        Y=calls[:12].sum(axis=0) * 0.2 + np.random.default_rng(6).normal(size=PEOPLE)).to_csv(tmp_path / "y.pheno", sep="\t", index=False)
    _write_matching_bed(tmp_path / "all", calls)
    _write_matching_bed(tmp_path / "more", np.vstack([calls, np.zeros((9, PEOPLE), np.int8), np.full((3, PEOPLE), 2, np.int8)]))
    for name in ("all", "more"):
        bim = pd.read_csv(tmp_path / f"{name}.bim", sep=r"\s+", header=None)
        bim[0] = np.minimum(np.arange(len(bim)) // 20 + 1, 4)
        bim.to_csv(tmp_path / f"{name}.bim", sep="\t", index=False, header=False)
    fits = {}
    for name in ("all", "more"):
        for columns in (["--context", "E"], []):
            out = tmp_path / f"{name}{len(columns)}"
            data_options = ["--geno", tmp_path / name, "--covar", data / "c.cov", "--contexts", data / "e.env"]
            for command, suffix in (
                    (["ldscore", "gxe", *data_options, *columns, "--seed", 5, "--block-size", 30, "--nvecs", 20], ""),
                    (["sumstats", "gxe", *data_options, "--context", "E", "--ldscores", out, "--pheno", tmp_path / "y.pheno"], ".s"),
                    (["fit", "gxe", "--context", "E", "--ldscores", out, "--sumstats", f"{out}.s.Y", "--njack", 5], ".f"),
                    (["fit", "gxe", "--context", "E", "--ldscores", out, "--sumstats", f"{out}.s.Y", "--njack", "chr"], ".chr")):
                assert main([*map(str, command), "--out", f"{out}{suffix}", "--quiet"]) in (0, None), command[:2]
            for suffix in ("f", "chr"):
                fits[name, len(columns), suffix] = pd.read_csv(f"{out}.{suffix}.gxe.results.tsv", sep="\t")
    for columns, suffix in ((0, "f"), (2, "f"), (0, "chr"), (2, "chr")):
        a, b = fits["all", columns, suffix], fits["more", columns, suffix]
        numbers = a.select_dtypes("number").columns
        np.testing.assert_allclose(b[numbers], a[numbers], rtol=1e-5, atol=1e-8)


def test_unsupported_work_stops_or_stays_on_the_cpu(data, tmp_path, monkeypatch):
    monkeypatch.setattr("summit.core.devices.resolve_devices", lambda request: () if request == "cpu" else ("cpu",))
    with pytest.raises(ValueError, match="native_backend='direct'.*--device cpu"):
        _engine(data, tmp_path / "a", native_backend="direct", device="cuda")
    engine = _engine(data, tmp_path / "b", device="auto")
    assert engine.devices == ("cpu",) and any("genotype products on" in line for line in engine.log.messages)
    engine.close()


def test_commands_pass_the_device_on(data, tmp_path, monkeypatch):
    """summit ldscore gxe --device for one and for several contexts of a wide table."""
    from summit import cli
    from summit.entrypoint import main
    monkeypatch.setattr("summit.core.devices.resolve_devices", lambda request: () if request == "cpu" else ("cpu", "cpu"))
    monkeypatch.setattr(cli, "resolve_devices", lambda request: () if request == "cpu" else ("cpu", "cpu"))
    monkeypatch.setattr(gwe_ldscore, "free_device_memory", lambda devices: 1 << 30)

    def ldscore(out, *more):
        main(["ldscore", "gxe", "--geno", str(data / "g"), "--contexts", str(data / "e.env"), "--covar", str(data / "c.cov"),
              "--seed", "5", "--block-size", "7", "--nvecs", "20", "--quiet", "--out", str(tmp_path / out), *more])
        return tmp_path / out

    for more in ((), ("--context", "age")):
        host, card = ldscore(f"host{len(more)}", *more), ldscore(f"card{len(more)}", "--device", "cuda", *more)
        names = [".gxe.ref.json"] if more else [".E.gxe.ref.json", ".age.gxe.ref.json"]
        for name in names:
            for column in (".gxx.ldscore.gz", ".gxe.ldscore.gz", ".exg.ldscore.gz", ".gee.ldscore.gz", ".gxe.diag.tsv.gz"):
                a, b = (pd.read_csv(str(prefix) + name.replace(".gxe.ref.json", column), sep=r"\s+") for prefix in (host, card))
                numbers = a.select_dtypes("number").columns
                assert list(a) == list(b)
                np.testing.assert_allclose(b[numbers], a[numbers], rtol=2e-4, atol=1e-6)
    assert json.loads((tmp_path / "card0.gxe.multi.json").read_text())["execution"] == "devices"
