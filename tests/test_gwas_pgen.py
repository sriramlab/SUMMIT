"""PLINK 2 input to `summit sumstats`: the hard calls of a .pgen, repacked as PLINK 1 bytes, give the same output as
the .bed they were made from (synthetic data only)."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from summit.core import genotype
from summit.entrypoint import main
from summit.gwas import bundle as bundle_mod
from summit.gwas.engine import Options
from summit.gwas.parts import merge_parts
from summit.gwas.run import run_sumstats

import gwas_helpers as H

PLINK2 = os.path.expanduser("~/bin/plink2")


def write_pgen(prefix: Path, X: np.ndarray, ids, fid: bool = True) -> None:
    """X: people x variants counts of A1 (NaN missing), written with A1 as ALT and A2 (G) as REF."""
    import pgenlib

    n, m = X.shape
    calls = np.where(np.isfinite(X), X, -9).T.astype(np.int8)
    with pgenlib.PgenWriter(bytes(prefix.with_suffix(".pgen")), sample_ct=n, variant_ct=m,
                            nonref_flags=False) as writer:
        writer.append_biallelic_batch(np.ascontiguousarray(calls))
    with open(prefix.with_suffix(".pvar"), "w") as fh:
        fh.write("##fileformat=PVARv1.0\n#CHROM\tPOS\tID\tREF\tALT\n")
        for j in range(m):
            fh.write(f"1\t{(j + 1) * 100}\tv{j}\tG\tA\n")
    with open(prefix.with_suffix(".psam"), "w") as fh:
        fh.write("#FID\tIID\tSEX\n" if fid else "#IID\tSEX\n")
        for i in ids:
            fh.write(f"f{i}\t{i}\tNA\n" if fid else f"{i}\tNA\n")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pgen")
    d = H.synthetic(tmp, n=601, m=150)                    # 601 people: the last byte of each variant is padded
    write_pgen(tmp / "written", d["X"], [f"p{i}" for i in range(601)])
    d["tmp"] = tmp
    return d


def _run(data, geno, out, **kw):
    t = data["tmp"]
    return run_sumstats(geno=str(geno), pheno=str(t / "pheno.tsv"), covar=str(t / "covar.tsv"), out=str(t / out),
                        quiet=True, **kw)


def _same_outputs(a: Path, b: Path) -> None:
    names = sorted(p.name for p in a.iterdir() if p.suffix in (".npy", ".tsv"))
    assert names == sorted(p.name for p in b.iterdir() if p.suffix in (".npy", ".tsv")) and "firth.tsv" in names
    for name in names:
        assert (a / name).read_bytes() == (b / name).read_bytes(), name


def test_pgen_bytes_equal_the_bed(data):
    bed = genotype.resolve_genotypes(data["prefix"])
    pgen = genotype.resolve_genotypes(str(data["tmp"] / "written") + ".pgen")
    assert isinstance(pgen, genotype.PgenFiles) and genotype.dimensions(pgen) == (601, 150)
    assert genotype.read_variants(pgen).equals(genotype.read_variants(bed))
    assert all((a == b).all() for a, b in zip(genotype.read_samples(pgen), genotype.read_samples(bed)))
    reader = genotype.open_genotypes(pgen, 601, 150)
    expected = genotype.BedFile(bed.bed, 601, 150)
    for start, stop in ((0, 150), (7, 101), (149, 150)):
        got, want = reader.variant_bytes(start, stop), expected.variant_bytes(start, stop)
        assert np.array_equal(got[:, :-1], want[:, :-1])
        assert np.array_equal(got[:, -1] & 0b11, want[:, -1] & 0b11)     # the last byte holds one person


def test_compressed_list_of_variants(data, tmp_path, capsys):
    """A .pvar.zst (plink2 --make-pgen vzs) reads as the .pvar, also one written in several frames."""
    zstandard = pytest.importorskip("zstandard")
    from summit.commands.translate import _describe_genotypes
    from summit.ldscore import genotype_source

    for end in (".pgen", ".psam"):
        shutil.copy(str(data["tmp"] / "written") + end, str(tmp_path / "z") + end)
    plain = str(data["tmp"] / "written") + ".pvar"
    text, press = Path(plain).read_bytes(), zstandard.ZstdCompressor()
    (tmp_path / "z.pvar.zst").write_bytes(press.compress(text[:700]) + press.compress(text[700:]))
    for given in (tmp_path / "z", tmp_path / "z.pgen", tmp_path / "z.pvar.zst"):
        files = genotype.resolve_genotypes(str(given))
        assert files.pvar.endswith(".pvar.zst") and genotype.dimensions(files) == (601, 150)
        assert genotype.read_variants(files).equals(genotype.read_pvar(plain))
        other = genotype_source.resolve_genotype_input(str(given))
        assert genotype_source.read_pvar_variants(other.variant_path).equals(genotype_source.read_pvar_variants(plain))
        assert _describe_genotypes(str(given)) == "PLINK 2, 601 samples, 150 variants"
    shutil.copy(plain, tmp_path / "z.pvar")                                       # the plain file is preferred
    assert genotype.resolve_genotypes(str(tmp_path / "z")).pvar.endswith(".pvar")


def test_dosages_are_announced(tmp_path):
    import pgenlib
    import warnings

    dosages = np.array([[0.0, 1.2, 2.0, 0.4], [0.9, 0.0, 1.0, 1.6]], dtype=np.float32)
    with pgenlib.PgenWriter(bytes(tmp_path / "soft.pgen"), sample_ct=4, variant_ct=2, nonref_flags=False,
                            dosage_present=True) as writer:
        writer.append_dosages_batch(dosages)
    with pytest.warns(UserWarning, match="nearest genotype"):
        genotype.PgenFile(tmp_path / "soft.pgen", 4, 2)
    write_pgen(tmp_path / "hard", np.array([[0.0, 1.0], [2.0, 1.0], [1.0, 0.0]]), ["a", "b", "c"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        genotype.PgenFile(tmp_path / "hard.pgen", 3, 2)


def test_sumstats_from_pgen_equal_the_bed(data):
    kw = dict(binary=True, options=Options(block=32, firth_threshold=0.05))
    from_bed = _run(data, data["prefix"], "from_bed", **kw)
    from_pgen = _run(data, str(data["tmp"] / "written") + ".pgen", "from_pgen", **kw)
    _same_outputs(from_bed, from_pgen)
    a, b = bundle_mod.Bundle(from_bed).manifest, bundle_mod.Bundle(from_pgen).manifest
    assert b["genotypes"]["format"] == "PLINK 2 hard calls" and "pvar_sha256" in b["genotypes"]
    assert a["variants_sha256"] == b["variants_sha256"] and b["effect_allele"] == "A1 (.pvar ALT)"
    assert a["summary"] == b["summary"] and a["summary"]["spa"] > 0 and a["summary"]["firth"] > 0
    for k in (1, 2):
        _run(data, str(data["tmp"] / "written") + ".pgen", "pgen_parts", part=(k, 2), **kw)
    _same_outputs(from_pgen, merge_parts(data["tmp"] / "pgen_parts", quiet=True))


@pytest.mark.skipif(not os.access(PLINK2, os.X_OK), reason="plink2 is not installed")
def test_pgen_made_by_plink2(data, capsys):
    t = data["tmp"]
    subprocess.run([PLINK2, "--bfile", str(data["prefix"]), "--make-pgen", "--out", str(t / "converted"),
                    "--threads", "1", "--memory", "1000"], check=True, capture_output=True)
    args = ["--pheno", str(t / "pheno.tsv"), "--covar", str(t / "covar.tsv"), "--quiet", "--threads", "1",
            "--firth-threshold", "0.05"]
    assert main(["sumstats", "binary", "--geno", str(t / "converted"), "--out", str(t / "cli_pgen"), *args,
                 "--dry-run"]) == 0
    assert "converted.pgen: 601 samples, 150 variants" in capsys.readouterr().out
    assert main(["sumstats", "binary", "--geno", str(t / "converted"), "--out", str(t / "cli_pgen"), *args]) == 0
    assert main(["sumstats", "binary", "--geno", str(data["prefix"]), "--out", str(t / "cli_bed"), *args]) == 0
    _same_outputs(t / "cli_bed.sumstats", t / "cli_pgen.sumstats")
    capsys.readouterr()
    assert main(["report", str(t / "cli_pgen.sumstats")]) == 0
    assert "genotypes (PLINK 2 hard calls): 150 variants; 601 samples in the files" in capsys.readouterr().out


def test_pvar_and_psam_rules(data, tmp_path):
    X = data["X"][:20, :6]
    write_pgen(tmp_path / "nofid", X, [f"q{i}" for i in range(20)], fid=False)
    fid, iid = genotype.read_psam(tmp_path / "nofid.psam")
    assert set(fid) == {"0"} and len(iid) == 20
    lines = (tmp_path / "nofid.pvar").read_text().splitlines()
    lines[3] = lines[3].replace("\tA", "\tA,C")
    (tmp_path / "multi.pvar").write_text("\n".join(lines) + "\n")
    with pytest.raises(genotype.GenotypeError, match="1 variant.* more than one ALT allele.*--max-alleles 2"):
        genotype.read_pvar(tmp_path / "multi.pvar")
    shutil.copy(tmp_path / "nofid.pgen", tmp_path / "short.pgen")
    shutil.copy(tmp_path / "nofid.psam", tmp_path / "short.psam")
    (tmp_path / "short.pvar").write_text("\n".join(lines[:5]) + "\n")
    files = genotype.resolve_genotypes(tmp_path / "short.pgen")
    with pytest.raises(genotype.GenotypeError, match="do not belong together"):
        genotype.open_genotypes(files, 20, 3)
    with pytest.raises(genotype.GenotypeError, match="cannot be read as a .pgen of 21 samples"):
        genotype.open_genotypes(files, 21, 6)
    with pytest.raises(genotype.GenotypeError, match="summit sumstats relatives reads PLINK 1"):
        genotype.resolve_bed(tmp_path / "short.pgen", "summit sumstats relatives")   # other readers still refuse
