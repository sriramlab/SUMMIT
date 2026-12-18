"""Context tables with several columns in the G×E commands, and how options of the new commands reach the engines.
Synthetic data only."""
from __future__ import annotations

import gzip
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from summit.entrypoint import main

ROOT = Path(__file__).resolve().parents[1]
PROBES = ["--nvecs", "50", "--block-size", "256", "--seed", "1", "--threads", "2"]


def _ok(argv):
    assert main(list(argv)) in (0, None), argv


def _text(path):
    with gzip.open(path, "rt") as handle:
        return handle.read()


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    spec = spec_from_file_location("example_generator", ROOT / "example/prepare_example_inputs.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path_factory.mktemp("example") / "syn"
    module.generate(out)
    env = pd.read_csv(out / "small.env", sep="\t", dtype={"FID": str, "IID": str})
    rng = np.random.default_rng(5)
    env["second"] = rng.normal(size=len(env))
    env.to_csv(out / "two.env", sep="\t", index=False)
    return out


def test_several_contexts_one_run_each_reference_scored_and_fitted(example, tmp_path):
    syn = example
    shared = ["--geno", str(syn / "small.bed"), "--covar", str(syn / "small.cov")]
    # every column, with no --context, --memory-gib or --dtype
    _ok(["ldscore", "gxe", *shared, "--contexts", str(syn / "two.env"), "--out", str(tmp_path / "two"), *PROBES,
         "--quiet"])
    assert (tmp_path / "two.environment.gxe.ref.json").exists() and (tmp_path / "two.second.gxe.ref.json").exists()
    # one named column of the wide table gives the reference of a one-column table
    _ok(["ldscore", "gxe", *shared, "--contexts", str(syn / "two.env"), "--context", "environment",
         "--out", str(tmp_path / "wide"), *PROBES, "--quiet"])
    _ok(["ldscore", "gxe", *shared, "--contexts", str(syn / "small.env"), "--out", str(tmp_path / "narrow"),
         *PROBES, "--quiet"])
    for part in ("gxe", "gee", "gxx", "exg"):
        assert _text(tmp_path / f"wide.{part}.ldscore.gz") == _text(tmp_path / f"narrow.{part}.ldscore.gz")
    # scoring with the wide table uses the reference's column
    pheno = ["--pheno", str(syn / "traits.tsv"), "--trait", "trait_a"]
    _ok(["sumstats", "gxe", "--ldscores", str(tmp_path / "wide"), *shared, "--contexts", str(syn / "two.env"),
         *pheno, "--out", str(tmp_path / "s_wide"), "--quiet"])
    _ok(["sumstats", "gxe", "--ldscores", str(tmp_path / "narrow"), *shared, "--contexts", str(syn / "small.env"),
         *pheno, "--out", str(tmp_path / "s_narrow"), "--quiet"])
    for part in ("gwas", "gwis"):
        assert _text(tmp_path / f"s_wide.trait_a.gxe.{part}.tsv.gz") == \
            _text(tmp_path / f"s_narrow.trait_a.gxe.{part}.tsv.gz")
    # a run with several contexts: statistics for each, and the fit picks one with --context
    _ok(["sumstats", "gxe", "--ldscores", str(tmp_path / "two"), *shared, "--contexts", str(syn / "two.env"),
         *pheno, "--out", str(tmp_path / "s_two"), "--quiet"])
    for context in ("environment", "second"):
        assert (tmp_path / f"s_two.{context}.trait_a.gxe.moments.json").exists()
    _ok(["fit", "gxe", "nxe", "--ldscores", str(tmp_path / "two"), "--context", "second",
         "--sumstats", str(tmp_path / "s_two.second.trait_a"), "--njack", "10", "--out", str(tmp_path / "f"),
         "--quiet"])
    assert (tmp_path / "f.gxe.results.tsv").exists()
    assert main(["fit", "gxe", "--ldscores", str(tmp_path / "two"), "--sumstats", str(tmp_path / "s_two.second.trait_a"),
                 "--out", str(tmp_path / "g")]) == 2
    assert main(["ldscore", "gxe", *shared, "--contexts", str(syn / "two.env"), "--context", "third",
                 "--out", str(tmp_path / "h"), "--dry-run"]) == 2


def _dry(argv, capsys):
    assert main([*argv, "--dry-run"]) == 0
    return capsys.readouterr().out


def test_options_reach_the_step_that_uses_them(tmp_path, capsys):
    out = str(tmp_path / "o")
    text = _dry(["report", "quantile", "--matrix", "m.gmat.npz", "--out", out], capsys)
    assert "--matrix m.gmat.npz" in text and "--matrix True" not in text
    text = _dry(["fit", "binary", "--geno", "g", "--pheno", "p.tsv", "--memory-gib", "2", "--out", out], capsys)
    prepare, fit = [line for line in text.splitlines() if line.lstrip().startswith(("1.", "2."))]
    assert "--memory-gib" in prepare and "--memory-gib" not in fit
    text = _dry(["pgs", "--step", "scale", "--geno", "g", "--keep", "d.keep", "--out", out], capsys)
    assert "summit pgs scale --geno g --samples d.keep" in text
    text = _dry(["epistasis", "--step", "prepare", "--threads", "2", "--memory-gib", "3", "--out", out], capsys)
    assert "--num-threads 2" in text and "--memory-gib 3" in text
    text = _dry(["propagate", "--step", "predict", "--threads", "2", "--out", out], capsys)
    assert "summit propagate predict --out" in text and "--threads 2" in text
    text = _dry(["sumstats", "gxe", "--ldscores", "r.gxe.ref.json", "--geno", "g", "--contexts", "c", "--pheno", "p",
                 "--trait", "t", "--out", out, "--gxe-population-reference"], capsys)
    assert "--gxe-pheno-col t" in text


def test_misplaced_options_are_named(tmp_path, capsys):
    out = str(tmp_path / "o")
    assert main(["epistasis", "--step", "fit", "--memory-gib", "3", "--out", out]) == 2
    assert "--memory-gib not used by this step" in capsys.readouterr().err
    assert main(["sumstats", "quantile", "--geno", "g", "--pheno", "p", "--trait", "t", "--keep", "k",
                 "--out", out]) == 2
    assert "would restrict the GWAS but not the ranks" in capsys.readouterr().err
    assert main(["fit", "nxe", "--out", out]) == 2
    assert "use summit fit gxe" in capsys.readouterr().err
    assert main(["report", "gxe", str(tmp_path / "x.gxe.ref.json")]) == 2
    assert "multi-context variant reference" in capsys.readouterr().err
