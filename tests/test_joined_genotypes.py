"""Genotype files split by chromosome ("chr@") read as one file. Synthetic data only."""
from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pytest

from summit.core import genotype as G
from summit.entrypoint import main
from summit.gwas.bundle import Bundle

import gwas_helpers as H
from test_gwas_pgen import write_pgen

SIZES = {1: 70, 2: 1, 3: 64, 22: 15}


def _split(tmp: Path, X: np.ndarray, ids, kinds=("bed",) * 4) -> Path:
    """The columns of X as one file, tmp/whole, and as one file per chromosome, tmp/chr1, chr2, chr3 and chr22."""
    chrom = np.repeat(list(SIZES), list(SIZES.values()))
    H.write_bed(tmp / "whole", X, chrom=chrom, ids=ids)
    lines = (tmp / "whole.bim").read_text().splitlines(keepends=True)
    for (c, size), kind in zip(SIZES.items(), kinds):
        here = chrom == c
        prefix = tmp / f"chr{c}"
        if kind == "bed":
            H.write_bed(prefix, X[:, here], ids=ids)
            prefix.with_suffix(".bim").write_text("".join(np.array(lines, dtype=object)[here]))
        else:
            write_pgen(prefix, X[:, here], ids)
            rows = [line.split() for line in np.array(lines, dtype=object)[here]]
            prefix.with_suffix(".pvar").write_text(
                "#CHROM\tPOS\tID\tREF\tALT\n" + "".join(f"{r[0]}\t{r[3]}\t{r[1]}\t{r[5]}\t{r[4]}\n" for r in rows))
    return tmp / "chr@"


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("joined")
    d = H.synthetic(tmp, n=301, m=sum(SIZES.values()))
    d["tmp"], d["split"] = tmp, _split(tmp, d["X"], [f"p{i}" for i in range(301)])
    return d


def _resolve(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return G.resolve_genotypes(path)


@pytest.mark.parametrize("kinds", [("bed",) * 4, ("pgen",) * 4, ("bed", "pgen", "bed", "pgen")])
def test_joined_files_give_the_bytes_of_one_file(tmp_path, kinds):
    X = np.random.default_rng(2).binomial(2, 0.3, size=(75, 150)).astype(float)
    X[np.random.default_rng(3).random(X.shape) < 0.05] = np.nan
    files = _resolve(_split(tmp_path, X, range(75), kinds))
    whole = G.resolve_bed(tmp_path / "whole")
    assert len(files.parts) == 4 and G.dimensions(files) == (75, 150)
    pd.testing.assert_frame_equal(G.read_variants(files), G.read_variants(whole))
    if len(set(kinds)) == 1:
        assert np.array_equal(G.read_samples(files)[1], G.read_samples(whole)[1])
    one, joined = G.open_genotypes(whole, 75, 150), G.open_genotypes(files, 75, 150)
    parallel = G.ParallelReader(joined, 3)
    try:
        for start, stop in ((0, 150), (0, 70), (69, 72), (70, 71), (134, 150), (149, 150), (3, 9)):
            expected = np.asarray(one.variant_bytes(start, stop))
            np.testing.assert_array_equal(joined.variant_bytes(start, stop), expected)
            out = np.zeros_like(expected)
            parallel.read_into(out, start)
            np.testing.assert_array_equal(out, expected)
        # Each thread holds the decoder of one file at a time.
        assert sum(len(getattr(file, "_parts", ())) for file in joined._files) <= 3 + kinds.count("pgen")
        parallel.require_unchanged()
    finally:
        parallel.close()
        joined.close()
        one.close()


def test_rules_of_split_files(tmp_path):
    X = np.random.default_rng(2).binomial(2, 0.3, size=(40, 150)).astype(float)
    split = _split(tmp_path, X, range(40))
    with pytest.warns(UserWarning, match=r"no files for chromosome 4, 5, .*21; the run uses the other 4"):
        files = G.resolve_genotypes(split)
    assert [Path(part.prefix).name for part in files.parts] == ["chr1", "chr2", "chr3", "chr22"]
    assert _resolve(str(split) + ".bed") == G.JoinedFiles(files.prefix + ".bed", files.parts)
    with pytest.raises(G.GenotypeError, match="1 to 22"):
        G.resolve_genotypes(tmp_path / "none@")
    with pytest.raises(G.GenotypeError, match="150 variants, and 149"):
        G.open_genotypes(files, 40, 149)
    # A .bim that lists another number of variants than its .bed holds is caught in its own file.
    bim = tmp_path / "chr3.bim"
    bim.write_text("".join(bim.read_text().splitlines(keepends=True)[:-1]))
    with pytest.raises(G.GenotypeError, match="chr3.bed has"):
        G.open_genotypes(files, 40, 149)
    fam = (tmp_path / "chr2.fam").read_text().splitlines(keepends=True)
    (tmp_path / "chr2.fam").write_text("".join([fam[1], fam[0], *fam[2:]]))
    with pytest.raises(G.GenotypeError, match="same order"):
        G.read_samples(files)
    (tmp_path / "chr2.fam").unlink()
    with pytest.raises(G.GenotypeError, match="missing .*chr2.fam"):
        _resolve(split)
    from summit.ldscore.genotype_source import resolve_genotype_input
    with pytest.raises(ValueError, match="pmerge-list"):
        resolve_genotype_input(str(split))


@pytest.mark.filterwarnings("ignore:.*no files for chromosome")
def test_commands_read_split_files(data, capsys):
    tmp = data["tmp"]
    common = ["--pheno", str(tmp / "pheno.tsv"), "--covar", str(tmp / "covar.tsv"), "--trait", "q1,q2", "--threads", "2",
              "--block", "32", "--quiet"]
    for name, geno in (("one", tmp / "whole"), ("many", data["split"])):
        assert main(["sumstats", "--geno", str(geno), *common, "--out", str(tmp / name)]) == 0
        assert main(["ldmatrix", "--geno", str(geno), "--region", "3:1-100000", "--out", str(tmp / f"{name}_ld"),
                     "--threads", "2", "--quiet"]) == 0
    a, b = (next(tmp.glob(f"{name}*/manifest.json")).parent for name in ("one", "many"))
    names = sorted(path.name for path in a.iterdir() if path.suffix in (".npy", ".tsv"))
    assert len(names) > 5 and names == sorted(path.name for path in b.iterdir() if path.suffix in (".npy", ".tsv"))
    assert all((a / name).read_bytes() == (b / name).read_bytes() for name in names)
    assert Bundle(b).manifest["genotypes"]["files"] == 4
    assert Bundle(a).manifest["variants_sha256"] == Bundle(b).manifest["variants_sha256"]
    with np.load(tmp / "one_ld.ld.npz") as x, np.load(tmp / "many_ld.ld.npz") as y:
        assert set(x.files) == set(y.files)
        for key in x.files:
            np.testing.assert_array_equal(x[key], y[key])
    capsys.readouterr()
    assert main(["sumstats", "--geno", str(data["split"]), *common, "--out", str(tmp / "plan"), "--dry-run"]) == 0
    assert "301 samples, 150 variants" in capsys.readouterr().out


@pytest.mark.filterwarnings("ignore")
def test_reference_and_traits_from_split_files(data):
    """The several-context reference and its trait pass give the same arrays from one file and from one per chromosome."""
    from test_generalized_gxe_aggregate_reference import _reference, _threads, _workflow
    from summit import gxeldcore
    if not hasattr(gxeldcore.GeneralizedGxELDScoreDirectContext, "configure_variant_layer"):
        pytest.skip("needs the current native module")
    wf, rng = _workflow(), np.random.default_rng(8)
    n = 301
    varies = np.nanstd(data["X"], axis=0) > 0
    e = rng.normal(size=(n, 2))
    e = (e - e.mean(axis=0)) / e.std(axis=0)
    basis = np.asfortranarray(np.column_stack([np.ones(n), e]))
    fixed = np.asfortranarray(np.linalg.qr(np.column_stack([basis, e**2]))[0])
    annotations = np.column_stack([varies, varies & (np.arange(150) % 3 == 0)]).astype(float)
    phenotypes = np.asfortranarray(rng.normal(size=(n, 2)))
    runs, traits = [], []
    for prefix in (data["tmp"] / "whole", data["split"]):
        run, (ids, labels, residual, residual_names, names) = _reference(
            wf, (prefix, np.empty((n, 150)), basis, fixed, annotations, phenotypes), blocks=5)
        summary, _, _ = wf.run_trait_batch(
            axes=wf.read_plink_axes(prefix), reference_run=run, basis=basis, fixed=fixed, annotations=annotations,
            annotation_names=names, inference_block_ids=ids, inference_block_labels=labels, phenotypes=phenotypes,
            trait_names=("a", "b"), residual_basis=residual, residual_names=residual_names)
        runs.append(run.artifact)
        traits.append(summary)
    for name in ("block_directed_numerator", "same_person", "variant_layer_ldscores", "affine_mean", "variant_layer_ids"):
        np.testing.assert_array_equal(getattr(runs[0], name), getattr(runs[1], name), err_msg=name)
    for name in ("genetic_rhs", "genetic_residual", "group_rhs_unnormalized_num"):
        np.testing.assert_array_equal(getattr(traits[0], name), getattr(traits[1], name), err_msg=name)
