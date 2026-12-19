"""`summit sumstats --part K/N` and `--merge`: the merged output equals one run over every variant, bit for bit, and
the merge refuses parts that are missing or do not belong together (synthetic data only)."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

from summit.core import variants as core_variants
from summit.entrypoint import main
from summit.gwas import bundle as bundle_mod
from summit.gwas import parts as parts_mod
from summit.gwas.engine import Options
from summit.gwas.parts import PartError, merge_parts
from summit.gwas.run import run_sumstats

import gwas_helpers as H


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("parts")
    d = H.synthetic(tmp)
    d["tmp"] = tmp
    return d


def _run(data, out, **kw):
    t = data["tmp"]
    return run_sumstats(geno=str(data["prefix"]), pheno=kw.pop("pheno", str(t / "pheno.tsv")),
                        covar=str(t / "covar.tsv"), out=str(out), quiet=True, **kw)


def _files(path):
    return sorted(str(p.relative_to(path)) for p in path.rglob("*") if p.is_file())


def _content(path):
    if path.suffix == ".zst":
        import zstandard
        with open(path, "rb") as handle:
            return zstandard.ZstdDecompressor().stream_reader(handle).read()
    if path.suffix == ".gz":
        import gzip
        return gzip.decompress(path.read_bytes())
    return path.read_bytes()


def _assert_same_bundle(a, b):
    assert _files(a) == _files(b)
    for rel in _files(a):
        if rel == "manifest.json":
            continue
        assert _content(a / rel) == _content(b / rel), rel
    ma, mb = (json.loads((p / "manifest.json").read_text()) for p in (a, b))
    for m in (ma, mb):
        m.pop("created")
        m.pop("merged_from", None)
    assert ma == mb


CASES = {
    # blocks of 32 put the part boundaries (80 and 160) inside blocks
    "logistic_exact": dict(binary=True, options=Options(block=32, firth_threshold=0.05)),
    "logistic_approx_carriers": dict(binary=True, options=Options(block=17, sparse_maf=0.6, firth="approx",
                                                                  firth_threshold=0.05, spa_fast_maf=0.05)),
    "logistic_one_block_text": dict(binary=["b1", "b3"], text=True, options=Options(firth_threshold=0.05)),
    "linear_threads": dict(options=Options(block=50, threads=3)),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_merged_parts_equal_one_run(data, tmp_path, case):
    kw = CASES[case]
    whole = _run(data, tmp_path / "whole", **kw)
    summary = json.loads((whole / "manifest.json").read_text())["summary"]
    if "binary" in kw:
        assert summary["spa"] > 0 and summary["spa_fast"] > 0 and summary["firth"] > 0
    assert summary["downdates"] > 0                     # missing calls
    for k in (2, 3, 1):
        path = _run(data, tmp_path / "split", part=(k, 3), **kw)
        assert path.name == f"split.part-{k}-of-3.sumstats"
    if "binary" in kw:
        firth_parts = [bundle_mod.Bundle(p).firth() for p in sorted(tmp_path.glob("split.part-*.sumstats"))]
        assert sum(len(f) > 0 for f in firth_parts) >= 2       # Firth rows in more than one part: indices shift
    merged = merge_parts(tmp_path / "split", quiet=True)
    assert merged == tmp_path / "split.sumstats"
    _assert_same_bundle(whole, merged)
    m = bundle_mod.Bundle(merged).manifest
    assert m["merged_from"]["n"] == 3 and [p["k"] for p in m["merged_from"]["parts"]] == [1, 2, 3]
    assert "part" not in m and m["summary"] == summary
    record = json.loads((tmp_path / "split.run.json").read_text())
    assert record["status"] == "done" and record["variants_sha256"] == m["variants_sha256"]


def test_straddling_block_calibrates_every_pair(tmp_path):
    """Saddlepoint and Firth pairs on both sides of a part boundary inside one block: each part calibrates and refits
    all of them together, as the unsplit run does (the bits of the batched triangular solves depend on the pairs)."""
    d = H.synthetic(tmp_path, n=601, m=150)
    d["tmp"] = tmp_path
    kw = dict(binary=True, options=Options(block=32, firth_threshold=0.05))
    whole = _run(d, tmp_path / "whole", **kw)
    for k in (1, 2):
        _run(d, tmp_path / "split", part=(k, 2), **kw)
    _assert_same_bundle(whole, merge_parts(tmp_path / "split", quiet=True))


def test_part_names_manifest_and_report(data, tmp_path, capsys):
    path = _run(data, tmp_path / "g", part=(3, 10), binary=True, options=Options(firth_threshold=0))
    assert path.name == "g.part-03-of-10.sumstats"
    assert (tmp_path / "g.part-03-of-10.run.json").is_file() and (tmp_path / "g.part-03-of-10.log").is_file()
    b = bundle_mod.Bundle(path)
    part = b.part
    assert (part["k"], part["n"], part["first_variant"], part["last_variant"], part["variants_total"]) == (3, 10, 48, 71, 240)
    assert b.n_variants == 24 and len(b.variants) == 24 and b.array("beta").shape == (6, 24)
    assert b.fingerprint == core_variants.fingerprint(b.variants)
    from summit.core.genotype import read_bim
    assert part["all_variants_sha256"] == core_variants.fingerprint(read_bim(str(data["prefix"]) + ".bim"))
    assert [m["trait"] for m in part["null_models"]] == ["b1", "b2", "b3"]
    assert len(part["inputs_sha256"]) == 64
    assert main(["report", str(path)]) == 0
    text = capsys.readouterr().out
    assert "part 3 of 10: variants 49 to 72 of 240" in text and "problem" not in text
    assert parts_mod.part_prefix("x/out.sumstats", 7, 120) == "x/out.part-007-of-120"
    assert [parts_mod.part_range(10, k, 3) for k in (1, 2, 3)] == [(0, 3), (3, 6), (6, 10)]
    with pytest.raises(PartError, match="at most 240 parts"):
        _run(data, tmp_path / "many", part=(1, 241))
    for text in ("3", "0/4", "5/4", "a/b"):
        with pytest.raises(PartError, match="--part"):
            parts_mod.parse_part(text)


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("parts_small")
    d = H.synthetic(tmp, n=400, m=96)
    d["tmp"] = tmp
    for k in (1, 2, 3):
        _run(d, tmp / "base" / "s", part=(k, 3), binary=True)
    return d


def _copy_parts(small, target):
    target.mkdir()
    for path in (small["tmp"] / "base").iterdir():
        if path.is_dir():
            shutil.copytree(path, target / path.name)
        else:
            shutil.copy(path, target / path.name)
    return target / "s"


def test_merge_refuses_missing_and_inconsistent_parts(small, tmp_path):
    out = _copy_parts(small, tmp_path / "a")
    with pytest.raises(PartError, match="no parts"):
        merge_parts(tmp_path / "a" / "other", quiet=True)
    shutil.rmtree(tmp_path / "a" / "s.part-2-of-3.sumstats")
    with pytest.raises(PartError, match=r"1 of 3 parts of s are missing \(K = 2\)"):
        merge_parts(out, quiet=True)
    record = tmp_path / "a" / "s.part-2-of-3.run.json"
    record.write_text(json.dumps({**json.loads(record.read_text()), "status": "failed"}))
    assert parts_mod.completeness(out) == {3: {"done": [1, 3], "failed": [2]}}
    # a part with other options
    _run(small, out, part=(2, 3), binary=True, options=Options(firth_threshold=1e-3))
    with pytest.raises(PartError, match="differ in logistic.firth_threshold"):
        merge_parts(out, quiet=True)
    # a part with other trait values
    t = small["tmp"]
    rows = (t / "pheno.tsv").read_text().splitlines()
    fields = rows[1].split()
    fields[2] = str(float(fields[2]) + 1.0) if fields[2] != "NA" else "1.0"
    rows[1] = " ".join(fields)
    (tmp_path / "pheno2.tsv").write_text("\n".join(rows) + "\n")
    _run(small, out, part=(2, 3), binary=True, overwrite=True, pheno=str(tmp_path / "pheno2.tsv"))
    with pytest.raises(PartError, match="different people, trait values or covariates"):
        merge_parts(out, quiet=True)
    # parts of two splits, then a failed run record
    _run(small, out, part=(2, 3), binary=True, overwrite=True)
    _run(small, out, part=(1, 2), binary=True)
    with pytest.raises(PartError, match="splits into 2 and 3 parts"):
        merge_parts(out, quiet=True)
    shutil.rmtree(tmp_path / "a" / "s.part-1-of-2.sumstats")
    record = tmp_path / "a" / "s.part-3-of-3.run.json"
    saved = record.read_text()
    record.write_text(json.dumps({**json.loads(saved), "status": "failed"}))
    with pytest.raises(PartError, match="s.part-3-of-3.sumstats: its run record says failed"):
        merge_parts(out, quiet=True)
    record.write_text(saved)
    with pytest.raises(PartError, match=r"made by summit sumstats \(no keyword\)"):
        merge_parts(out, keywords=["binary"], quiet=True)
    assert merge_parts(out, quiet=True).is_dir()
    with pytest.raises(FileExistsError):
        merge_parts(out, quiet=True)
    assert merge_parts(out, overwrite=True, quiet=True).is_dir()


def test_merge_refuses_a_damaged_part(small, tmp_path):
    out = _copy_parts(small, tmp_path / "b")
    part = tmp_path / "b" / "s.part-2-of-3.sumstats"
    lines = (part / "variants.tsv").read_text().splitlines()
    lines[1] = lines[1].replace("\tA\t", "\tC\t")
    (part / "variants.tsv").write_text("\n".join(lines) + "\n")
    with pytest.raises(PartError, match="differ from those of the genotype files"):
        merge_parts(out, quiet=True)
    assert not (tmp_path / "b" / "s.sumstats").exists()
    out = _copy_parts(small, tmp_path / "c")
    np.save(tmp_path / "c" / "s.part-3-of-3.sumstats" / "beta.npy", np.zeros((6, 5), np.float32))
    with pytest.raises(PartError, match="beta.npy has shape"):
        merge_parts(out, quiet=True)


def test_command_part_and_merge(small, tmp_path, capsys):
    t = small["tmp"]
    args = ["--geno", str(small["prefix"]), "--pheno", str(t / "pheno.tsv"), "--covar", str(t / "covar.tsv"),
            "--out", str(tmp_path / "c"), "--quiet", "--threads", "2"]
    assert main(["sumstats", "binary", *args, "--part", "2/3", "--dry-run"]) == 0
    text = capsys.readouterr().out
    assert "part        2 of 3: variants 33 to 64 of 96" in text and "c.part-2-of-3.sumstats/" in text
    for k in (1, 3):
        assert main(["sumstats", "binary", *args, "--part", f"{k}/3"]) == 0
    capsys.readouterr()
    assert main(["report", str(tmp_path / "c")]) == 1
    text = capsys.readouterr().out
    assert "parts of summit sumstats --part K/3" in text and "K = 1, 3" in text and "missing" in text
    assert main(["sumstats", "binary", *args, "--part", "2/3"]) == 0
    capsys.readouterr()
    assert main(["report", str(tmp_path / "c")]) == 0
    assert "every part is done; join them with summit sumstats --merge" in capsys.readouterr().out
    assert not (tmp_path / "c.part-1-of-3.sumstats" / "text").exists()     # text tables only with --text
    assert main(["sumstats", "--merge", "--out", str(tmp_path / "c"), "--dry-run"]) == 0
    assert "split into 3: 3 part(s) present" in capsys.readouterr().out
    assert main(["sumstats", "--merge", "--geno", str(small["prefix"]), "--out", str(tmp_path / "c")]) == 2
    assert "--merge reads the parts of --out only; leave out --geno" in capsys.readouterr().err
    assert main(["sumstats", "binary", *args, "--part", "4/3"]) == 2
    assert "K must be between 1 and N" in capsys.readouterr().err
    assert main(["sumstats", "binary", "--merge", "--out", str(tmp_path / "c"), "--quiet"]) == 0
    merged = bundle_mod.Bundle(tmp_path / "c.sumstats")
    assert merged.manifest["keywords"] == ["binary"] and merged.n_variants == 96
    assert main(["sumstats", "--merge", "--out", str(tmp_path / "c")]) == 2
    assert "already exists" in capsys.readouterr().err
    capsys.readouterr()
    assert main(["report", str(tmp_path / "c.sumstats")]) == 0
    assert "merged from 3 parts" in capsys.readouterr().out
