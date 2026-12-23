"""Genome-wide LD scores on devices (summit.ldscore.gw_ldscore_device) against the CPU run with the same random vectors,
the .pgen reader of the block pipeline, and --device. The engine runs with NumPy here; set SUMMIT_TEST_DEVICE=cuda to
run it on a GPU as well. Synthetic data only."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

pgenlib = pytest.importorskip("pgenlib")

from summit import gwldcore
from summit.core.genotype import BedFile, GenotypeError, PgenFile, pgen_has_dosages
from summit.core.devices import DeviceError, resolve_devices
from summit.ldscore import gw_ldscore, gw_ldscore_device
from test_pgen_gwld import _Log, _write_dosage_pgen, _write_hardcall_pgen, _write_matching_bed

DEVICES = [("cpu",), ("cpu", "cpu", "cpu")] + [tuple(d.split("+")) for d in os.environ.get("SUMMIT_TEST_DEVICE", "").split(",") if d]
PEOPLE, VARIANTS = 213, 57


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    folder, rng = tmp_path_factory.mktemp("ld"), np.random.default_rng(4)
    calls = rng.binomial(2, rng.uniform(0.02, 0.5, VARIANTS)[:, None], (VARIANTS, PEOPLE)).astype(np.int8)
    calls[1:] = np.where(rng.random((VARIANTS - 1, PEOPLE)) < 0.4, calls[:-1], calls[1:])
    calls[rng.random(calls.shape) < 0.02] = -9
    calls[7], calls[11, : PEOPLE // 3] = 1, -9                               # no variation; many missing calls
    _write_matching_bed(folder / "g", calls)
    _write_hardcall_pgen(folder / "h", calls)
    annotations = pd.DataFrame({"base": 1.0, "some": (rng.random(VARIANTS) < 0.3) * 1.0,
                                "weight": rng.random(VARIANTS) * (rng.random(VARIANTS) < 0.6)})
    annotations.to_csv(folder / "a.annot", sep="\t", index=False)
    covariates = pd.DataFrame(rng.standard_normal((PEOPLE, 3)), columns=["c1", "c2", "c3"])
    covariates["c1"] += np.where(calls[20] < 0, 0, calls[20])
    covariates.insert(0, "IID", [f"i{i}" for i in range(PEOPLE)])
    covariates.insert(0, "FID", [f"f{i}" for i in range(PEOPLE)])
    covariates.loc[rng.choice(PEOPLE, 6, replace=False), "c2"] = np.nan        # these people are left out
    covariates.to_csv(folder / "c.cov", sep="\t", index=False, na_rep="NA")
    return folder, calls


def _run(data, out, devices=None, *, genotypes="g.bed", free=1 << 30, monkeypatch=None, **options):
    folder, _ = data
    settings = dict(annot_path=str(folder / "a.annot"), covar_path=str(folder / "c.cov"), rand_dist="normal", num_vecs=70,
                    step_size=5, seed=3, dtype="float64", num_threads=2, write_ld_mc_var=True)
    settings.update(options)
    run = gw_ldscore.GenomewideLDScore(bed_path=str(folder / genotypes), out_path=str(out), log=_Log(),
                                       low_level={"numa_mode": None}, **settings)
    if devices:
        run.devices = devices
        monkeypatch.setattr(gw_ldscore, "free_device_memory", lambda devices: free)
    run._compute_ldscore()
    return run


def _compare(expected, found, tolerance):
    for name in ("gwldscore", "snp_var", "nsnps_bin", "_ld_mc_integrated_variance", "ld_mc_variance"):
        a, b = getattr(expected, name), getattr(found, name)
        assert (a is None) == (b is None), name
        if a is not None:
            np.testing.assert_allclose(b, a, rtol=0, atol=tolerance * np.abs(a).max(), err_msg=name)


@pytest.mark.parametrize("options", [
    dict(), dict(snp_var_weights=False), dict(covar_path=None, rand_dist="rademacher"),
    dict(annot_path=None, rand_dist="spherical", rand_samp=150), dict(covar_path=None, rand_samp=0.6, step_size=100)])
def test_devices_repeat_the_cpu_run(data, tmp_path, monkeypatch, options):
    expected = _run(data, tmp_path / "cpu", **options)
    for devices in DEVICES:
        found = _run(data, tmp_path / "device", devices, monkeypatch=monkeypatch, **options)
        _compare(expected, found, 1e-9)
        short = _run(data, tmp_path / "short", devices, monkeypatch=monkeypatch, **{**options, "dtype": "float32"})
        _compare(expected, short, 5e-6)
    assert (tmp_path / "device.gw.ldscore.gz").exists() and (tmp_path / "device.gw.mc.tsv").exists()


@pytest.mark.parametrize("devices", DEVICES)
def test_rounds_blocks_and_tiles_do_not_matter(data, tmp_path, monkeypatch, devices):
    expected = _run(data, tmp_path / "a", devices, monkeypatch=monkeypatch)
    monkeypatch.setattr(gw_ldscore_device, "WIDEST_BLOCK", 16)
    monkeypatch.setattr(gw_ldscore_device, "TILE", 9)
    monkeypatch.setattr(gw_ldscore_device, "plan", lambda free, studies, count, step, n: (3 * step, 11))
    found = _run(data, tmp_path / "b", devices, monkeypatch=monkeypatch)
    assert any("rounds of two passes" in line for line in found.log.messages)
    _compare(expected, found, 1e-10)


@pytest.mark.parametrize("devices", [None] + DEVICES)
@pytest.mark.parametrize("genotypes", ["bed", "pgen"])
@pytest.mark.parametrize("options", [dict(covar_path=None), dict(covar_path=None, dtype="float32"),
                                     dict(snp_var_weights=False), dict()])
def test_variants_without_variation_count_in_no_ld_score(data, tmp_path, monkeypatch, devices, genotypes, options):
    """Variants that nobody, everybody, or no call carries, added to the file, change nothing for the others."""
    _, calls = data
    calls = np.delete(calls, [7, 55], axis=0)                               # 55, so that no block of 5 is cut short
    added = np.repeat(np.array([0, 2, 1, -9], np.int8), 10)[:, None] * np.ones((1, PEOPLE), np.int8)
    runs = []
    for name, rows in (("whole", np.vstack([calls, added])), ("fewer", calls)):
        (_write_matching_bed if genotypes == "bed" else _write_hardcall_pgen)(tmp_path / name, rows)
        runs.append(_run(data, tmp_path / name, devices, genotypes=tmp_path / f"{name}.{genotypes}", annot_path=None,
                         monkeypatch=monkeypatch, **options))
    whole, fewer = runs
    np.testing.assert_allclose(whole.gwldscore[: len(calls)], fewer.gwldscore, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(whole.nsnps_bin, fewer.nsnps_bin, rtol=1e-12)
    written = pd.read_csv(tmp_path / "whole.gw.ldscore.gz", sep=r"\s+")
    assert len(written) == len(calls) + len(added)                              # every variant keeps its row
    if "V" in written:
        assert np.all(written["V"][len(calls):] == 0) and np.all(written["V"][: len(calls)] > 0)
    else:
        assert np.array_equal(written["L2_0"].isna(), np.arange(len(written)) >= len(calls))


def test_a_file_that_changes_during_the_run_is_refused(data, tmp_path, monkeypatch):
    whole = BedFile.read_into

    def read_into(self, out, start, part=0):
        whole(self, out, start, part)
        monkeypatch.setattr(self, "_state", None)
    monkeypatch.setattr(BedFile, "read_into", read_into)
    with pytest.raises(GenotypeError, match="changed while it was being read"):
        _run(data, tmp_path / "a", ("cpu",), monkeypatch=monkeypatch)


def test_the_plan_fits_the_memory(data):
    inputs = gw_ldscore_device.LDScoreInputs(None, 490_000, 1, np.empty((490_000, 0)), np.empty((10, 97)), True, 1e-10, 100, 3)
    width, vectors = gw_ldscore_device.plan(44 << 30, [inputs], 1, 1000, 490_000)
    assert width == 8000 and 60 <= vectors <= 100
    assert gw_ldscore_device.plan(44 << 30, [inputs], 4, 1000, 490_000) == (8000, 25)
    assert 1 <= gw_ldscore_device.plan(10 << 30, [inputs], 1, 1000, 490_000)[1] < vectors
    with pytest.raises(MemoryError, match="GiB of free GPU memory"):
        gw_ldscore_device.plan(1 << 30, [inputs], 1, 1000, 490_000)


@pytest.mark.parametrize("devices", DEVICES)
def test_pgen_hard_calls(data, tmp_path, monkeypatch, devices):
    expected = _run(data, tmp_path / "bed", devices, monkeypatch=monkeypatch)
    found = _run(data, tmp_path / "pgen", devices, genotypes="h.pgen", monkeypatch=monkeypatch)
    _compare(expected, found, 0)


def test_pgen_bytes_and_dosages(data, tmp_path):
    folder, calls = data
    assert not pgen_has_dosages(str(folder / "h.pgen"))
    packed = np.fromfile(folder / "g.bed", dtype=np.uint8)[3:].reshape(VARIANTS, -1)
    genotypes = PgenFile(folder / "h.pgen", PEOPLE, chunk=4)
    out = np.empty((9, packed.shape[1]), np.uint8)
    genotypes.read_into(out, 7, part=1)
    genotypes.close()
    np.testing.assert_array_equal(out, packed[7:16])
    dosages = np.where(calls < 0, -9, calls).astype(np.float32)
    dosages[3, 5] = 0.4
    _write_dosage_pgen(tmp_path / "d", dosages)
    assert pgen_has_dosages(str(tmp_path / "d.pgen"))


def test_pack_calls():
    for people in range(1, 21):
        calls = np.random.default_rng(people).choice(np.array([0, 1, 2, -9], np.int8), (3, people))
        out = np.full((3, (people + 3) // 4), 255, np.uint8)
        gwldcore.pack_calls(calls, out)
        code = np.zeros((3, 4 * out.shape[1]), np.uint8)
        code[:, :people] = np.select([calls == 0, calls == 1, calls == 2], [3, 2, 0], 1)
        np.testing.assert_array_equal(out, (code.reshape(3, -1, 4) << np.array([0, 2, 4, 6])).sum(axis=2))


def test_unsupported_work_stops_or_stays_on_the_cpu(data, tmp_path, monkeypatch):
    monkeypatch.setattr("summit.core.devices.resolve_devices", lambda request: () if request == "cpu" else ("cpu",))
    with pytest.raises(ValueError, match="--correct-skew.*--device cpu"):
        _run(data, tmp_path / "a", correct_skew=True, snp_var_weights=False, device="cuda")
    run = _run(data, tmp_path / "b", correct_skew=True, snp_var_weights=False, device="auto")
    assert run.devices == () and any("runs on the CPU" in line for line in run.log.messages)


def test_resolving_devices(monkeypatch):
    from summit.core import products_cuda
    monkeypatch.setattr(products_cuda, "gpu_count", lambda required=False: 2)
    assert resolve_devices("cpu") == () and resolve_devices("cuda") == resolve_devices("auto") == ("cuda:0", "cuda:1")
    assert resolve_devices("cuda:1") == ("cuda:1",) and resolve_devices("cuda:1,0") == ("cuda:1", "cuda:0")
    with pytest.raises(DeviceError, match="sees 2 GPUs"):
        resolve_devices("cuda:2")
    monkeypatch.setattr(products_cuda, "gpu_count", lambda required=False: 0)
    assert resolve_devices("auto") == ()


@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("covariates", [False, True])
def test_heritability_does_not_change_with_variants_that_do_not_vary(tmp_path, monkeypatch, window, covariates):
    """`summit ldscore`, `summit sumstats` and `summit fit` on a file, and on the same file with as many variants again
    that nobody, everybody, or no call carries, for which every person is heterozygous, or which a covariate determines."""
    from summit.entrypoint import main
    rng, people, variants = np.random.default_rng(6), 900, 400
    calls = rng.binomial(2, rng.uniform(0.05, 0.5, variants)[:, None], (variants, people)).astype(np.int8)
    calls[1:] = np.where(rng.random((variants - 1, people)) < 0.4, calls[:-1], calls[1:])
    group = (rng.random(people) < 0.4).astype(np.int8)
    added = np.repeat(np.array([0, 2, -9, 1], np.int8), variants // 4)[:, None] * np.ones((1, people), np.int8)
    if covariates:
        added[-30:] = group
    x = calls.T - calls.mean(axis=1)
    y = (x / x.std(axis=0)) @ rng.normal(size=variants) * np.sqrt(0.5 / variants) + rng.normal(size=people) * np.sqrt(0.5)
    ids = pd.DataFrame({"FID": [f"f{i}" for i in range(people)], "IID": [f"i{i}" for i in range(people)]})
    ids.assign(y=y).to_csv(tmp_path / "y.pheno", sep="\t", index=False)
    ids.assign(c=rng.normal(size=people), group=group).to_csv(tmp_path / "c.cov", sep="\t", index=False)
    monkeypatch.setenv("SUMMIT_NUMACTL_WRAPPED", "1")

    def run(*arguments):
        monkeypatch.setattr("sys.argv", ["summit", *map(str, arguments), "--threads", "2"])
        assert not main()
    found = []
    for name, rows in (("whole", np.vstack([calls, added])), ("fewer", calls)):
        base = tmp_path / name
        _write_matching_bed(base, rows)
        covar = ["--covar", tmp_path / "c.cov"] if covariates else []
        run("ldscore", "--geno", base, "--out", f"{base}_ld", "--seed", 3, *covar,
            *(["--ld-wind-kb", 1] if window else ["--nvecs", 50, "--block-size", 100]))   # equal blocks, so equal random vectors
        run("sumstats", "--geno", base, "--pheno", tmp_path / "y.pheno", "--out", f"{base}_ss", *covar)
        run("fit", "--sumstats", f"{base}_ss.sumstats", "--ldscores", f"{base}_ld.{'win' if window else 'gw'}.ldscore.gz",
            "--njack", 20, "--out", f"{base}_h2")
        found.append(pd.read_csv(f"{base}_h2.results.tsv", sep="\t"))
    # LD scores and z are kept in single precision, and some processors round a block's products by its width.
    pd.testing.assert_frame_equal(*(table.select_dtypes("number") for table in found), rtol=1e-6)
