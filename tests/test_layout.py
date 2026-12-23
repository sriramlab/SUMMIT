"""The commands ldscore, fit, ldmatrix, propagate, pgs, epistasis and report against the older commands they replace:
the same engine runs, so the outputs must be the same. Synthetic data only."""
from __future__ import annotations

import gzip
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from summit.core import cli as core_cli
from summit.commands import registry, translate
from summit.entrypoint import main
from summit.gwas.bundle import Bundle

import gwas_helpers as H

ROOT = Path(__file__).resolve().parents[1]


def _ok(argv):
    status = main(list(argv))
    assert status in (0, None), argv


def _text(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as handle:
        return handle.read()


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("layout")
    d = H.synthetic(tmp, n=1200, m=300, seed=13)     # quantile phenotypes need 1,000 people per stratum
    d["tmp"] = tmp
    return d


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    spec = spec_from_file_location("example_generator", ROOT / "example/prepare_example_inputs.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path_factory.mktemp("example") / "syn"
    module.generate(out)
    return out


def test_ldscore_and_fit_match_the_older_commands(data):
    t, geno = data["tmp"], str(data["prefix"])
    _ok(["--geno", geno, "--out", str(t / "old_ld"), "--nvecs", "10", "--seed", "3", "--suppress"])
    _ok(["ldscore", "--geno", geno, "--out", str(t / "new_ld"), "--nvecs", "10", "--seed", "3", "--quiet"])
    assert _text(t / "old_ld.gw.ldscore.gz") == _text(t / "new_ld.gw.ldscore.gz")
    record = json.loads((t / "new_ld.run.json").read_text())
    assert record["command"] == "ldscore" and record["status"] == "validated"
    assert record["engine"][0].startswith("summit --geno")

    _ok(["sumstats", "--geno", geno, "--pheno", str(t / "pheno.tsv"), "--covar", str(t / "covar.tsv"),
         "--out", str(t / "gw"), "--quiet"])
    bundle = t / "gw.sumstats"
    _ok(["--h2", f"{bundle}:q1", "--ldscores", str(t / "old_ld.gw.ldscore.gz"), "--out", str(t / "old_h2"),
         "--suppress"])
    _ok(["fit", "--sumstats", f"{bundle}:q1", "--ldscores", str(t / "new_ld"), "--out", str(t / "new_h2"), "--quiet"])
    pd.testing.assert_frame_equal(pd.read_csv(t / "old_h2.results.tsv", sep="\t"),
                                  pd.read_csv(t / "new_h2.results.tsv", sep="\t"))
    _ok(["--rg", f"{bundle}:q1,{bundle}:q2", "--ldscores", str(t / "old_ld.gw.ldscore.gz"), "--out",
         str(t / "old_rg"), "--suppress"])
    _ok(["fit", "--sumstats", f"{bundle}:q1", f"{bundle}:q2", "--ldscores", str(t / "new_ld"), "--out",
         str(t / "new_rg"), "--quiet"])
    line = lambda p: [x for x in p.read_text().splitlines() if "Total genetic correlation" in x][-1]
    assert line(t / "old_rg.log") == line(t / "new_rg.log")


def test_fit_from_genotypes_runs_the_three_steps(data):
    t, geno = data["tmp"], str(data["prefix"])
    common = ["--geno", geno, "--pheno", str(t / "pheno.tsv"), "--covar", str(t / "covar.tsv"), "--trait", "q1,q3",
              "--seed", "7"]
    _ok(["fit", *common, "--out", str(t / "raw"), "--threads", "2", "--quiet"])
    _ok(["--geno", geno, "--covar", str(t / "covar.tsv"), "--out", str(t / "raw_ld"), "--num-threads", "2",
         "--seed", "7", "--suppress"])
    assert _text(t / "raw.ld.gw.ldscore.gz") == _text(t / "raw_ld.gw.ldscore.gz")
    assert Bundle(t / "raw.gwas.sumstats").traits == ["q1", "q3"]
    results = pd.read_csv(t / "raw.results.tsv", sep="\t")
    assert results["phen"].tolist() == ["q1", "q3"]
    # the same run again stops rather than reusing or replacing the files
    assert main(["fit", *common, "--out", str(t / "raw"), "--quiet"]) == 2


def test_sumstats_quantile_and_the_plan(data):
    t, geno = data["tmp"], str(data["prefix"])
    _ok(["sumstats", "quantile", "--geno", geno, "--pheno", str(t / "pheno.tsv"), "--trait", "q1",
         "--covar", str(t / "covar.tsv"), "--out", str(t / "qt"), "--quiet"])
    b = Bundle(t / "qt.sumstats")
    assert len(b.traits) == 11 and b.traits[0] == "q1_z"
    assert b.manifest["keywords"] == ["quantile"]
    # the same summary statistics as running the steps by hand
    _ok(["quantile", "phenotypes", "--pheno", str(t / "pheno.tsv"), "--trait", "q1", "--covar", str(t / "covar.tsv"),
         "--out", str(t / "byhand")])
    _ok(["sumstats", "--geno", geno, "--pheno", str(t / "byhand.pheno.tsv"), "--covar", str(t / "covar.tsv"),
         "--out", str(t / "byhand"), "--quiet"])
    ref = Bundle(t / "byhand.sumstats")
    for name in ("beta", "se", "n"):
        np.testing.assert_array_equal(b.array(name)[:], ref.array(name)[:])
    record = json.loads((t / "qt.run.json").read_text())
    assert record["output_content"] == "participant-level" and record["engine_record"]["command"] == "sumstats"

    _ok(["ldscore", "--geno", geno, "--out", str(t / "qld"), "--nvecs", "10", "--seed", "1", "--quiet"])
    _ok(["fit", "quantile", "--sumstats", str(t / "qt.sumstats"), "--pheno", str(t / "qt.phenotypes"),
         "--covar", str(t / "covar.tsv"), "--ldscores", str(t / "qld"), "--out", str(t / "plan")])
    commands = (t / "plan" / "commands.sh").read_text().splitlines()
    assert len(commands) == 66 and all(c.startswith("summit --rg ") for c in commands)


def test_gxe_pipeline_matches_the_older_commands(example, tmp_path):
    syn, old, new = example, tmp_path / "old", tmp_path / "new"
    shared = ["--geno", str(syn / "small.bed"), "--covar", str(syn / "small.cov")]
    probes = ["--nvecs", "50", "--block-size", "256", "--seed", "1"]
    _ok([*shared, "--env", str(syn / "small.env"), "--out", str(old / "ref"), *probes, "--suppress"])
    _ok(["ldscore", "gxe", *shared, "--contexts", str(syn / "small.env"), "--out", str(new / "ref"), *probes,
         "--quiet"])
    for suffix in ("gxe.ldscore.gz", "gee.ldscore.gz", "gxx.ldscore.gz"):
        assert _text(old / f"ref.{suffix}") == _text(new / f"ref.{suffix}")
    _ok(["--gxe-score-reference", str(old / "ref.gxe.ref.json"), *shared, "--env", str(syn / "small.env"),
         "--gxe-pheno", str(syn / "traits.tsv"), "--out", str(old / "scores"), "--suppress"])
    _ok(["sumstats", "gxe", "--ldscores", str(new / "ref"), *shared, "--contexts", str(syn / "small.env"),
         "--pheno", str(syn / "traits.tsv"), "--out", str(new / "scores"), "--quiet"])
    for suffix in ("gxe.gwas.tsv.gz", "gxe.gwis.tsv.gz"):
        assert _text(old / f"scores.trait_a.{suffix}") == _text(new / f"scores.trait_a.{suffix}")
    _ok(["--gxe-fit", str(old / "ref.gxe.ref.json"), "--gxe-gwas", str(old / "scores.trait_a.gxe.gwas.tsv.gz"),
         "--gwis", str(old / "scores.trait_a.gxe.gwis.tsv.gz"), "--gxe-moments",
         str(old / "scores.trait_a.gxe.moments.json"), "--njack", "10", "--out", str(old / "fit"), "--suppress"])
    _ok(["fit", "gxe", "--ldscores", str(new / "ref"), "--sumstats", str(new / "scores.trait_a"), "--njack", "10",
         "--out", str(new / "fit"), "--quiet"])
    assert (old / "fit.gxe.results.tsv").read_text() == (new / "fit.gxe.results.tsv").read_text()
    # a prefix that does not name one trait lists the ones it found
    assert main(["fit", "gxe", "--ldscores", str(new / "ref"), "--sumstats", str(new / "scores"),
                 "--out", str(new / "x")]) == 2


def _dry(argv, capsys):
    assert main([*argv, "--dry-run"]) == 0
    return capsys.readouterr().out


def test_steps_map_to_the_older_commands(tmp_path, capsys):
    out = str(tmp_path / "o")
    text = _dry(["propagate", "--step", "predict", "--out", out, "--loadings", "L.npz", "--source", "S"], capsys)
    assert f"summit propagate predict --out {out} --loadings L.npz --source S" in text
    text = _dry(["pgs", "--config", "spec.json", "--out", out], capsys)
    assert f"summit pgs fit --spec spec.json --out {out}" in text
    text = _dry(["pgs", "--config", "spec.json", "--weights", "w", "--out", out], capsys)
    assert f"summit pgs score --spec spec.json --models w --out {out}" in text
    text = _dry(["epistasis", "--step", "fit", "--out", out, "--moments", "m.json"], capsys)
    assert f"summit epistasis fit --out {out} --moments m.json" in text
    text = _dry(["ldscore", "admixed", "--step", "curve", "--geno", "g", "--block-size", "512", "--threads", "3",
                 "--out", out], capsys)
    assert "summit admixed-ld curve --geno g --block-size" not in text and "summit admixed-ld curve --geno g" in text
    assert "--step 512" in text and "--threads 3" in text
    text = _dry(["ldmatrix", "admixed", "--step", "variance", "--out", out, "--matrix", "m"], capsys)
    assert "summit admixed-ld finemap-variance --out" in text
    text = _dry(["fit", "binary", "--sumstats", "t.binary.sumstats.npz", "--ldscores", "t.binary.ldscores.npz",
                 "--out", out], capsys)
    assert "summit --binary-method pcgc --h2 t.binary.sumstats.npz --ldscores t.binary.ldscores.npz" in text
    text = _dry(["fit", "direct", "--geno", "g", "--pheno", "p", "--trait", "a,b", "--out", out,
                 "--sibships", "s"], capsys)
    assert "summit relatives direct --geno g --pheno p --pheno-cols a,b --out" in text and "--sibships s" in text
    text = _dry(["sumstats", "relatives", "--geno", "g", "--pheno", "p", "--pairs", "r", "--out", out], capsys)
    assert "summit relatives moments" in text and "--pairs r" in text


def test_status_refusals_and_option_errors(tmp_path, capsys):
    out = str(tmp_path / "o")
    assert main(["fit", "quantile", "binary", "--out", out]) == 2
    assert "ranks of a 0/1 trait are not defined" in capsys.readouterr().err
    assert main(["ldmatrix", "--out", out]) == 2
    assert "summit ldmatrix needs --geno, --region" in capsys.readouterr().err
    assert main(["propagate", "--out", out]) == 2
    assert "needs --step" in capsys.readouterr().err
    assert main(["fit", "gxe", "--ldscores", "r", "--sumstats", "s", "--geno", "g", "--out", out]) == 2
    assert "--geno not used by this step" in capsys.readouterr().err
    assert main(["fit", "--sumstats", "a", "--ldscores", "b", "--trait", "x", "--out", out]) == 2
    assert "used only when summit fit starts from --geno" in capsys.readouterr().err
    assert registry.status("ldscore", ("admixed",))[0] == core_cli.EXPERIMENTAL
    for (command, keywords), steps in translate.ROUTES.items():
        assert registry.status(command, keywords)[0] != core_cli.REFUSED, (command, keywords)
        for step in steps.values():
            assert step.makes


def test_older_command_lines_still_route_to_the_older_commands(capsys):
    for argv in (["propagate", "loadings", "--help"], ["pgs", "fit", "--help"], ["epistasis", "fit", "--help"]):
        with pytest.raises(SystemExit) as stop:
            main(argv)
        assert stop.value.code == 0
        assert "--step" not in capsys.readouterr().out.split("options:")[0]


def test_spec_round_trip_keeps_engine_options(tmp_path, capsys):
    spec = tmp_path / "s.toml"
    out = str(tmp_path / "o")
    first = _dry(["ldscore", "--geno", "g", "--out", out, "--nvecs", "50", "--dump-spec", str(spec)], capsys)
    second = _dry(["ldscore", "--spec", str(spec)], capsys)
    assert first.split("steps")[1] == second.split("steps")[1]
    assert "--nvecs 50" in second


def test_report_reads_run_records(data, capsys):
    t = data["tmp"]
    assert main(["report", str(t / "new_ld.run.json")]) == 0
    text = capsys.readouterr().out
    assert "ldscore" in text and "validated" in text and "summit --geno" in text


def test_fit_matrix_uses_the_stored_overlaps(data):
    t = data["tmp"]
    _ok(["fit", "--sumstats", str(t / "gw.sumstats"), "--trait", "q1,q2,b1", "--matrix", "--ldscores",
         str(t / "new_ld"), "--out", str(t / "mx"), "--quiet"])
    table = pd.read_csv(t / "mx" / "manifest.results.tsv", sep="\t")
    assert [tuple(x) for x in table[["phen1", "phen2"]].to_numpy()] == [("q1", "q2"), ("q1", "b1"), ("q2", "b1")]
    for a, b in (("q1", "q2"), ("q1", "b1"), ("q2", "b1")):
        assert "(source=sumstats); summary-only estimation skipped" in (t / "mx" / f"{a}.{b}.log").read_text()
    # one pair by itself gives the same estimate
    _ok(["fit", "--sumstats", f"{t / 'gw.sumstats'}:q1", f"{t / 'gw.sumstats'}:b1", "--ldscores", str(t / "new_ld"),
         "--out", str(t / "mx_one"), "--quiet"])
    row = table[(table.phen1 == "q1") & (table.phen2 == "b1")].iloc[0]
    line = [x for x in (t / "mx_one.log").read_text().splitlines() if "Total genetic correlation" in x][-1]
    assert f"{row.rg_total:.6g}" in line
    # the single pair writes the matrix's row as OUT.results.tsv; the pairs of --matrix share manifest.results.tsv
    one = pd.read_csv(t / "mx_one.results.tsv", sep="\t")
    assert len(one) == 1 and list(one.columns) == list(table.columns)
    paths = {"sumstats1", "sumstats2", "out_prefix"}
    for column in table.columns:
        if column not in paths:
            assert str(one[column].iloc[0]) == str(row[column]), column
    assert [p.name for p in (t / "mx").glob("*.results.tsv")] == ["manifest.results.tsv"]
