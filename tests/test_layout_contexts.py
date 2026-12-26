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
    # genotype files reached through symbolic links give the same reference and statistics
    (tmp_path / "links").mkdir()
    for suffix in (".bed", ".bim", ".fam"):
        (tmp_path / "links" / f"small{suffix}").symlink_to(syn / f"small{suffix}")
    linked = ["--geno", str(tmp_path / "links" / "small"), "--covar", str(syn / "small.cov")]
    _ok(["ldscore", "gxe", *linked, "--contexts", str(syn / "small.env"), "--out", str(tmp_path / "linked"),
         *PROBES, "--quiet"])
    for part in ("gxe", "gee", "gxx", "exg"):
        assert _text(tmp_path / f"linked.{part}.ldscore.gz") == _text(tmp_path / f"narrow.{part}.ldscore.gz")
    _ok(["sumstats", "gxe", "--ldscores", str(tmp_path / "narrow"), *linked, "--contexts", str(syn / "small.env"),
         *pheno, "--out", str(tmp_path / "s_linked"), "--quiet"])
    for part in ("gwas", "gwis"):
        assert _text(tmp_path / f"s_linked.trait_a.gxe.{part}.tsv.gz") == \
            _text(tmp_path / f"s_narrow.trait_a.gxe.{part}.tsv.gz")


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
    assert main(["report", "gxe", str(tmp_path / "f.gxe.results.tsv")]) == 2
    assert "plain table to open directly" in capsys.readouterr().err
    assert main(["sumstats", "gxe", "--ldscores", str(tmp_path / "r"), "--geno", "g", "--pheno", "p",
                 "--contexts", "e", "--overwrite", "--out", out]) == 2
    assert "never replaces existing files" in capsys.readouterr().err


def test_cross_trait_pcgc_prefix_and_participant_labels(tmp_path, capsys):
    from summit.commands.translate import ROUTES
    prefix = tmp_path / "pair"
    for part in ("sumstats", "ldscores"):
        (tmp_path / f"pair.cross.{part}.npz").write_bytes(b"")
    text = _dry(["fit", "binary", "--step", "cross", "--sumstats", str(prefix), "--out", str(tmp_path / "f")], capsys)
    assert f"--sumstats {prefix}.cross.sumstats.npz --ldscores {prefix}.cross.ldscores.npz" in text
    assert main(["fit", "binary", "--step", "cross", "--sumstats", str(tmp_path / "x.npz"),
                 "--out", str(tmp_path / "g"), "--dry-run"]) == 2
    assert "needs --ldscores" in capsys.readouterr().err
    steps = ROUTES[("epistasis", ())]
    assert {n for n, s in steps.items() if s.content == "participant-level"} == {"make-inputs", "prepare",
                                                                               "train-direction"}
    text = _dry(["epistasis", "--step", "prepare", "--config", str(tmp_path / "c.json"), "--out",
                 str(tmp_path / "e")], capsys)
    assert "participant-level (keep it with the data)" in text


def test_steps_that_never_replace_files_say_so(tmp_path, capsys):
    out = tmp_path / "b"
    (tmp_path / "b.binary.json").write_text("{}")
    argv = ["fit", "binary", "--sumstats", str(tmp_path / "m"), "--out", str(out)]
    assert main(argv) == 2
    assert "never replaces existing files" in capsys.readouterr().err
    assert main([*argv, "--overwrite"]) == 2
    assert "never replaces existing files" in capsys.readouterr().err
    (tmp_path / "l.gw.ldscore.gz").write_text("")
    assert main(["ldscore", "--geno", "g", "--out", str(tmp_path / "l")]) == 2
    assert "add --overwrite" in capsys.readouterr().err


def test_the_compiled_code_makes_references_by_default_and_numpy_gives_the_same_ones(example, tmp_path, capsys, monkeypatch):
    shared = ["--geno", str(example / "small"), "--covar", str(example / "small.cov"), "--annot", str(example / "small.annot")]
    parts = ("gxx", "gxe", "exg", "gee")

    def reference(out, contexts, *more):
        _ok(["ldscore", "gxe", *shared, "--contexts", str(example / contexts), "--out", str(tmp_path / out), *PROBES, *more])
        return "NumPy computes" not in capsys.readouterr().out

    def scores(out):
        tables = [pd.read_csv(tmp_path / f"{out}.{part}.ldscore.gz", sep=r"\s+") for part in parts]
        return np.column_stack([table.select_dtypes("float").to_numpy() for table in tables])

    assert reference("auto", "small.env")
    reference("numpy", "small.env", "--gxe-native-backend", "python")
    np.testing.assert_allclose(scores("auto"), scores("numpy"), rtol=1e-5, atol=1e-7)
    names = lambda out: sorted(path.name.removeprefix(out) for path in tmp_path.glob(out + ".*"))
    assert names("auto") == names("numpy")
    assert reference("two", "two.env")
    np.testing.assert_array_equal(scores("two.environment"), scores("auto"))
    # what the compiled code does not do goes to NumPy: other vectors, and files that exist already
    assert not reference("sphere", "small.env", "--rand-dist", "spherical")
    assert np.abs(scores("sphere") / scores("auto") - 1).max() > 1e-3
    before = scores("auto")
    assert not reference("auto", "small.env", "--overwrite")
    np.testing.assert_allclose(scores("auto"), before, rtol=1e-5, atol=1e-7)
    assert reference("fresh", "small.env", "--overwrite")
    # and so does a build without the shared BLAS library
    monkeypatch.setattr("summit.ldscore.gxe_multi._validate_native_blas_runtime",
                        lambda info: (_ for _ in ()).throw(RuntimeError("two BLAS libraries")))
    assert not reference("pip", "small.env")
    np.testing.assert_allclose(scores("pip"), before, rtol=1e-5, atol=1e-7)


def test_contexts_may_be_covariates_of_one_another(example, tmp_path, capsys):
    """One covariate table with both contexts for the models of both: each model has the other context as a covariate and its own once,
    as with a table made for that model alone."""
    syn = example
    ids = {"FID": str, "IID": str}
    cov, env = pd.read_csv(syn / "small.cov", sep=r"\s+", dtype=ids), pd.read_csv(syn / "two.env", sep="\t", dtype=ids)
    env = env.rename(columns={"environment": "first"})
    env.to_csv(tmp_path / "contexts.tsv", sep="\t", index=False)
    both = cov.merge(env, on=["FID", "IID"])
    both.to_csv(tmp_path / "both.tsv", sep="\t", index=False)
    run = lambda table, out, *more: [
        "--geno", str(syn / "small.bed"), "--contexts", str(tmp_path / "contexts.tsv"), "--covar", str(tmp_path / table), "--out",
        str(tmp_path / out), "--quiet", *more]
    _ok(["ldscore", "gxe", *run("both.tsv", "ref", *PROBES)])
    pheno = ["--pheno", str(syn / "traits.tsv"), "--trait", "trait_a"]
    _ok(["sumstats", "gxe", "--ldscores", str(tmp_path / "ref"), *run("both.tsv", "s_both"), *pheno])
    for context, other in (("first", "second"), ("second", "first")):
        both.drop(columns=context).to_csv(tmp_path / "alone.tsv", sep="\t", index=False)
        _ok(["ldscore", "gxe", *run("alone.tsv", f"a_{context}", "--context", context, *PROBES)])
        _ok(["sumstats", "gxe", "--ldscores", str(tmp_path / f"a_{context}"), *run("alone.tsv", f"s_{context}"), *pheno])
        for part in ("gwas", "gwis"):
            one, two = (pd.read_csv(tmp_path / f"{name}.trait_a.gxe.{part}.tsv.gz", sep="\t") for name in (f"s_both.{context}", f"s_{context}"))
            pd.testing.assert_frame_equal(one, two, rtol=1e-10)
        one, two = (np.loadtxt(tmp_path / f"{name}.gxe.ldscore.gz", skiprows=1, usecols=3) for name in (f"ref.{context}", f"a_{context}"))
        np.testing.assert_allclose(one, two, rtol=1e-6)
    # another variable with the name of a context is refused
    both.assign(first=both["first"] + 1.0).to_csv(tmp_path / "other.tsv", sep="\t", index=False)
    capsys.readouterr()
    assert main(["ldscore", "gxe", *run("other.tsv", "refused", *PROBES)]) == 2
    assert "differ from those of the context 'first'" in capsys.readouterr().err
