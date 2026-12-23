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


def _engine(folder, out, *, genotypes="g.bed", **options):
    settings = dict(annot_path=str(folder / "a.annot"), covar_path=str(folder / "c.cov"), rand_dist="rademacher",
                    num_vecs=30, step_size=5, seed=3, dtype="float64", num_threads=2, env_col="E", target_xz_mem=0.05,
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


def test_a_variant_without_variation_stops_the_run(data, tmp_path, monkeypatch):
    calls = np.random.default_rng(1).binomial(2, 0.3, (12, PEOPLE)).astype(np.int8)
    calls[8] = 1
    for name in ("e.env", "c.cov", "y.pheno"):
        (tmp_path / name).write_bytes((data / name).read_bytes())
    _write_matching_bed(tmp_path / "g", calls)
    messages = []
    for devices in (None, *DEVICES):
        with pytest.raises(ValueError, match=r"1 variant feature\(s\) in block .*additive\+interaction") as error:
            _run(tmp_path, tmp_path / "out", devices, annot_path=None, monkeypatch=monkeypatch)
        messages.append(str(error.value).partition("Examples")[2])
    assert len(set(messages)) == 1 and not list(tmp_path.glob("out*"))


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
