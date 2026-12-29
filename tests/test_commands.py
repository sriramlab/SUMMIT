"""The commands `summit sumstats` and `summit report` through the entry point, on synthetic data."""
from __future__ import annotations

import json
import re

import numpy as np
import pytest

from summit.entrypoint import main
from summit.gwas.bundle import Bundle

import gwas_helpers as H


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("commands")
    d = H.synthetic(tmp, n=400, m=96)
    d["tmp"] = tmp
    return d


def _args(data, out, *extra):
    t = data["tmp"]
    return ["--geno", str(data["prefix"]), "--pheno", str(t / "pheno.tsv"), "--covar", str(t / "covar.tsv"),
            "--out", str(t / out), "--threads", "2", "--quiet", *extra]


def test_dry_run_lists_the_plan_and_writes_nothing(data, capsys):
    assert main(["sumstats", "binary", *_args(data, "dry", "--dry-run")]) == 0
    text = capsys.readouterr().out
    assert "summit sumstats binary: experimental" in text
    assert "400 samples, 96 variants" in text
    assert "6 trait(s): q1, q2, q3, b1, b2, b3" in text
    assert "nothing was run (--dry-run)" in text
    assert not re.search(r"\bf?p\d+\b", text)          # no identifiers
    assert not list(data["tmp"].glob("dry*"))


def test_run_matches_the_engine_and_report_describes_it(data, capsys):
    assert main(["sumstats", "binary", *_args(data, "cli", "--text")]) == 0
    b = Bundle(data["tmp"] / "cli.sumstats")
    assert b.manifest["keywords"] == ["binary"] and b.manifest["status"] == "experimental"
    assert b.logistic == ["b1", "b2", "b3"]
    from summit.gwas.engine import Options
    from summit.gwas.run import run_sumstats
    t = data["tmp"]
    ref = Bundle(run_sumstats(geno=str(data["prefix"]), pheno=str(t / "pheno.tsv"), covar=str(t / "covar.tsv"),
                              out=str(t / "direct"), binary=True, options=Options(threads=2), quiet=True))
    for name in ("beta", "se", "n", "logistic_p"):
        np.testing.assert_allclose(b.array(name), ref.array(name), rtol=1e-6, equal_nan=True)
    log = (t / "cli.log").read_text()
    assert "experimental" in log
    capsys.readouterr()
    assert main(["report", str(t / "cli.sumstats")]) == 0
    text = capsys.readouterr().out
    assert "summary statistics (schema 1), aggregate statistics only" in text
    assert "status: experimental" in text
    assert re.search(r"b3\s+logistic", text) and "check: 10 arrays and variants.tsv present" in text
    assert "text tables: 6" in text
    assert main(["report", str(t / "cli"), "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert [x["name"] for x in d["traits"]] == data["names"] and d["problems"] == []
    # every pair's stored overlapping covariance, as the fit reads it
    k = len(data["names"])
    assert len(d["overlaps"]) == k * (k - 1) // 2
    for r in d["overlaps"]:
        assert (r["c"], r["n"]) == b.overlap(r["a"], r["b"])
    assert "overlapping covariance of each trait pair" in text


def test_report_finds_a_missing_array(data, capsys, tmp_path):
    import shutil
    src = data["tmp"] / "cli.sumstats"
    if not src.exists():
        assert main(["sumstats", "binary", *_args(data, "cli")]) == 0
    copy = tmp_path / "broken.sumstats"
    shutil.copytree(src, copy)
    (copy / "se.npy").unlink()
    assert main(["report", str(copy)]) == 1
    assert "problem: se.npy is missing" in capsys.readouterr().out


def test_spec_round_trip_and_command_line_wins(data, capsys):
    spec = data["tmp"] / "run.toml"
    assert main(["sumstats", *_args(data, "spec_a", "--dump-spec", str(spec), "--dry-run")]) == 0
    text = spec.read_text()
    assert 'command = "sumstats"' in text and "[options]" in text and "firth_threshold = 0.0001" in text
    capsys.readouterr()
    assert main(["sumstats", "--spec", str(spec), "--out", str(data["tmp"] / "spec_b"), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "spec_b.sumstats" in out and "spec_a" not in out
    assert "summit sumstats (no keyword): validated" in out


def test_linear_only_run_suggests_binary_for_case_control_traits(data):
    assert main(["sumstats", *_args(data, "lin", "--trait", "q1,b2")]) == 0
    b = Bundle(data["tmp"] / "lin.sumstats")
    assert b.traits == ["q1", "b2"] and b.logistic == []
    assert "add the keyword binary" in (data["tmp"] / "lin.log").read_text()


def test_errors_name_the_problem(data, capsys):
    assert main(["sumstats", "gxe", *_args(data, "x")]) == 2
    assert "summit sumstats gxe needs --ldscores" in capsys.readouterr().err
    assert main(["sumstats", "nxe", *_args(data, "x")]) == 2
    assert "use summit sumstats gxe" in capsys.readouterr().err
    assert main(["sumstats", "binary", "quantile", *_args(data, "x")]) == 2
    assert "ranks of a 0/1 trait are not defined" in capsys.readouterr().err
    assert main(["sumstats", "bogus", *_args(data, "x")]) == 2
    assert "unknown keyword 'bogus'" in capsys.readouterr().err
    assert main(["sumstats", "--pheno", "p.tsv", "--out", "x"]) == 2
    assert "needs --geno" in capsys.readouterr().err
    assert main(["sumstats", *_args(data, "lin")]) == 2
    assert "already exists" in capsys.readouterr().err
    assert main(["report", str(data["tmp"] / "nothing_here")]) == 2


def test_help_shows_common_options_and_help_all_the_rest(capsys):
    with pytest.raises(SystemExit):
        main(["sumstats", "--help"])
    short = capsys.readouterr().out
    assert "--geno" in short and "--block" not in short and "--help-all" in short
    assert main(["sumstats", "--help-all"]) == 0
    assert "--block" in capsys.readouterr().out


@pytest.mark.parametrize("argv, shown", [
    (["fit", "factor"], ["--factor NAME=TRAIT,...", "--factors N", "--same", "--sumstats"]),
    (["sumstats", "factor"], ["--model PREFIX", "--adjust", "--leave-out", "--text"]),
    (["sumstats", "survival"], ["NAME_time", "NAME_entry", "--strata", "--risk-groups"]),
    (["fit", "survival"], ["--sumstats", "--ldscores", "experimental"]),
    (["fit", "local"], ["--ld PREFIX", "--reference-ld"]), (["sumstats", "longitudinal"], ["--readings", "--time"])])
def test_help_of_a_keyword_lists_the_options_of_its_analysis(argv, shown, capsys):
    try:
        assert main([*argv, "--help"]) == 0
    except SystemExit as end:                 # argparse leaves this way
        assert end.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert [option for option in shown if option not in text] == []


@pytest.mark.parametrize("argv, section, option", [
    (["fit", "gxe"], "GxE preparation and fitting:", "--gxe-max-condition"),
    (["fit"], "Genetic correlation and overlap:", "--pheno-rg-cov"),
    (["ldscore"], "LD reference estimation:", "--ld-wind-kb"),
    (["fit", "binary"], "Binary liability regression:", "--binary-prevalence"),
])
def test_help_all_lists_the_options_of_flag_form_steps(argv, section, option, capsys):
    assert main([*argv, "--help-all"]) == 0
    text = capsys.readouterr().out
    further = text.split("--- further options of the default step", 1)[1]
    assert section in further and option in further
    assert "commands:" not in further          # not the overview of summit --help
    assert "summit --help-flags lists every option" in further
