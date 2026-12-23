"""LD scores of the binary G by E fit kept as sums over blocks of SNPs."""
import dataclasses

import numpy as np
import pytest

from summit.ldscore.generalized_gxe_pass1 import ArraySequentialGenotypeOperator as Operator
from summit.pcgc.crossblock import contiguous_blocks
from summit.pcgc.gxe import (
    EXTERNAL_CONTRACT, fit_gxe, plan_gxe_reference, prepare_gxe_external, prepare_gxe_moments,
)
from summit.pcgc.gxe_io import load_gxe_artifact, make_gxe_artifact, write_gxe_artifact
from summit.pcgc.split_io import load_split_artifact, write_split_artifact
from test_pcgc_gxe import fixture


def prepare(method, **options):
    x, a, risk, phi, sd = fixture(n=61, m=47)
    common = dict(liability_sd=sd, probes=16, seed=3, block_size=7, native=False, **options)
    if method == "pcgc-ld":
        external = np.random.default_rng(5).normal(size=(53, x.shape[1]))
        moments, _ = prepare_gxe_external(Operator(x), Operator(external), a, risk, phi,
                                          factorization_contract=EXTERNAL_CONTRACT, **common)
    else:
        moments, _ = prepare_gxe_moments(Operator(x), a, risk, phi, method, **common)
    return moments


def same_fit(left, right):
    for name in ("components", "standard_errors", "jackknife_replicates", "population_heritability_se"):
        np.testing.assert_allclose(left[name], right[name], rtol=1e-9, atol=1e-11, err_msg=name)


@pytest.mark.parametrize("method", ["pcgc", "pcgc-inverse", "pcgc-ld"])
@pytest.mark.parametrize("crossblock", [None, 12])
def test_block_sums_give_the_fit_of_the_rows(method, crossblock):
    rows = prepare(method, crossblock_blocks=crossblock)
    sums = prepare(method, crossblock_blocks=crossblock, ld_blocks=12)
    assert sums.ldscores is None and sums.block_ldscores.shape == (12, 12, 12)
    np.testing.assert_array_equal(sums.rhs_rows, rows.rhs_rows)
    ids = contiguous_blocks(47, 12)
    expected = np.array([np.einsum("mk,mpc->kpc", rows.annotations[ids == j], rows.ldscores[ids == j]).reshape(12, 12)
                         for j in range(12)])
    np.testing.assert_allclose(sums.block_ldscores, expected, rtol=1e-12, atol=1e-13)
    same_fit(fit_gxe(sums, block_ids=ids, native=False), fit_gxe(rows, block_ids=ids, native=False))
    # Whole blocks can be left out or joined; the point estimate needs no blocks.
    np.testing.assert_allclose(sums.equations(ids != 3)[0], rows.equations(ids != 3)[0], rtol=1e-12)
    grouped = sums.jackknife_blocks(5)
    assert len(np.unique(grouped)) == 5 and np.all(np.diff(grouped) >= 0)
    same_fit(fit_gxe(sums, block_ids=grouped, native=False), fit_gxe(rows, block_ids=grouped, native=False))
    np.testing.assert_allclose(fit_gxe(sums)["components"], fit_gxe(rows)["components"], rtol=1e-10)


def test_blocks_that_were_not_summed_are_refused():
    sums = prepare("pcgc", ld_blocks=12)
    with pytest.raises(ValueError, match="summed in 12 SNP blocks"):
        sums.jackknife_blocks(13)
    with pytest.raises(ValueError, match="whole blocks"):
        fit_gxe(sums, block_ids=np.arange(47) % 4)
    with pytest.raises(ValueError, match="whole blocks"):
        sums.equations(np.arange(47) != 0)
    with pytest.raises(ValueError, match="same SNP blocks"):
        prepare("pcgc", ld_blocks=12, crossblock_blocks=11)
    with pytest.raises(ValueError, match="by SNP, or their block sums"):
        dataclasses.replace(sums, block_ldscores=None)
    with pytest.raises(ValueError, match="in order of appearance"):
        dataclasses.replace(sums, ld_blocks=sums.ld_blocks[::-1])


def test_files_hold_the_block_sums(tmp_path):
    from summit.prediction.spec import VariantAxis
    x, a, risk, phi, sd = fixture(n=61, m=47)
    moments, diagnostics = prepare_gxe_moments(Operator(x), a, risk, phi, liability_sd=sd, probes=8, native=False, ld_blocks=9)
    axis = VariantAxis(ids=tuple(f"rs{j}" for j in range(47)), chromosome=("1",)*47, position=tuple(range(1, 48)),
                       counted=("A",)*47, other=("G",)*47, genome_build="GRCh38")
    artifact = make_gxe_artifact(moments, variant_axis=axis, annotation_names=["a", "b"], context_names=["1", "e", "f"],
                                 sample_identity="a"*64, genotype_scale_identity="b"*64, risk=risk, contexts=phi,
                                 liability_sd=sd, diagnostics=diagnostics)
    combined = load_gxe_artifact(write_gxe_artifact(artifact, tmp_path/"one.binary.npz")).moments
    split = load_split_artifact(*write_split_artifact(artifact, tmp_path/"s.npz", tmp_path/"r.npz")).moments
    for loaded in (combined, split):
        assert loaded.ldscores is None
        np.testing.assert_array_equal(loaded.ld_blocks, moments.ld_blocks)
        np.testing.assert_array_equal(loaded.block_ldscores, moments.block_ldscores)
    with np.load(tmp_path/"r.npz") as reference, np.load(tmp_path/"s.npz") as summary:
        assert {"ld_blocks", "block_ldscores"} <= set(reference.files) and "ldscores" not in reference.files
        assert not {"ld_blocks", "block_ldscores"} & set(summary.files)


def test_memory_does_not_grow_with_the_panel():
    # Ten million SNPs, five contexts and 25 annotations: the rows alone would take 450 GB.
    size = dict(num_samples=50_000, num_variants=10**7, num_contexts=5, num_annotations=25, probes=64)
    with pytest.raises(MemoryError):
        plan_gxe_reference(**size, memory_bytes=400*2**30)
    plan = plan_gxe_reference(**size, ld_blocks=200, memory_bytes=100*2**30)
    assert plan["resident_directional_output_bytes"] == 0


def test_command_sums_in_the_blocks_of_the_requested_jackknife(tmp_path):
    """summit fit binary gxe --geno ... --njack N prepares N blocks, and refuses more than the moments will hold."""
    from summit.entrypoint import main
    import json
    import pandas as pd
    from prediction_helpers import prediction_threads
    from test_pcgc_gxe_io import write_bed
    from test_pcgc_io import fixture as genotypes
    raw, _, axis, risk, scale = genotypes(144, 128)
    write_bed(tmp_path/"study.bed", raw, axis)
    people = dict(FID=["study"]*len(raw), IID=[f"i{i}" for i in range(len(raw))], Y=(risk.z > 0).astype(int),
                  E=np.random.default_rng(4).uniform(-1, 1, len(raw)), AGE=np.cos(np.arange(len(raw))))
    pd.DataFrame(people).to_csv(tmp_path/"people.tsv", sep="\t", index=False)
    pd.DataFrame(dict(SNP=axis.ids, A1=axis.counted, A2=axis.other, MEAN=scale.mean, INV_SD=scale.inverse_scale)).to_csv(
        tmp_path/"scale.tsv", sep="\t", index=False)
    command = ["fit", "binary", "gxe", "--geno", str(tmp_path/"study.bed"), "--pheno", str(tmp_path/"people.tsv"),
               "--binary-scale", str(tmp_path/"scale.tsv"), "--binary-prevalence", ".1", "--binary-context-columns", "E",
               "--binary-covariates", "AGE", "--binary-unit-liability", "--nvecs", "16",
               "--threads", str(prediction_threads())]
    assert main([*command, "--njack", "16", "--out", str(tmp_path/"a")]) == 0
    with np.load(tmp_path/"a.moments.binary.ldscores.npz") as reference:
        assert reference["block_ldscores"].shape == (16, 3, 3)
    assert json.loads((tmp_path/"a.binary.json").read_text())["jackknife_blocks"] == 16
    assert main([*command, "--njack", "16", "--binary-ld-blocks", "8", "--out", str(tmp_path/"b")]) != 0
    assert not list(tmp_path.glob("b.*"))
