"""PLINK 2 input given to readers of PLINK 1 files, the genotype sizes in --dry-run, and the output format of the
PCGC preparation step in summit fit binary --geno. Synthetic data only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from summit.core.genotype import GenotypeError, pgen_prefix, require_plink1, resolve_bed
from summit.entrypoint import main


def _touch(prefix: Path, suffixes, text=""):
    for suffix in suffixes:
        Path(str(prefix) + suffix).write_text(text)


def test_plink2_input_is_refused_with_the_conversion_command(tmp_path):
    prefix = tmp_path / "geno"
    _touch(prefix, (".pgen", ".pvar", ".psam"))
    for given in (prefix, str(prefix) + ".pgen", str(prefix) + ".psam"):
        assert pgen_prefix(given) == str(prefix)
        with pytest.raises(GenotypeError, match=r"summit sumstats reads PLINK 1 .*plink2 --pfile .* --make-bed"):
            resolve_bed(given, "summit sumstats")
    # A prefix with both formats is PLINK 1 to these readers, and a missing PLINK 1 file is still named.
    _touch(prefix, (".bed",))
    assert pgen_prefix(prefix) is None
    with pytest.raises(GenotypeError, match=r"missing .*geno\.bim"):
        resolve_bed(prefix)
    require_plink1(tmp_path / "absent")


def test_the_relatives_and_gxe_readers_name_their_step(tmp_path):
    from summit.relatives.moments import _read_inputs
    from summit.relatives.traces import _TRACES_STEP
    prefix = tmp_path / "geno"
    _touch(prefix, (".pgen", ".pvar", ".psam"))
    with pytest.raises(GenotypeError, match="summit sumstats relatives reads PLINK 1"):
        _read_inputs(str(prefix), "p.tsv", None, None)
    assert "ldscore relatives" in _TRACES_STEP
    import inspect
    from summit.ldscore import gxe_score
    assert inspect.getsource(gxe_score).count('require_plink1(bed_path, "summit sumstats gxe")') == 2


def test_dry_run_counts_samples_and_variants_of_both_formats(tmp_path, capsys):
    from summit.commands.translate import _describe_genotypes
    prefix = tmp_path / "geno"
    Path(str(prefix) + ".pgen").write_bytes(b"")
    Path(str(prefix) + ".psam").write_text("#FID\tIID\n" + "".join(f"f{i}\ti{i}\n" for i in range(3)))
    Path(str(prefix) + ".pvar").write_text("##fileformat=PVCFv1.0\n#CHROM\tPOS\tID\tREF\tALT\n"
                                           + "".join(f"1\t{i + 1}\trs{i}\tA\tG\n" for i in range(5)))
    for given in (str(prefix), str(prefix) + ".pgen"):
        assert _describe_genotypes(given) == "PLINK 2, 3 samples, 5 variants"
    assert _describe_genotypes(str(tmp_path / "none")).startswith("no PLINK 1")


@pytest.mark.parametrize("output_format", ["separate", "combined"])
def test_fit_binary_from_genotypes_follows_the_preparation_format(tmp_path, output_format):
    native = pytest.importorskip("summit.gxeldcore")
    if getattr(native, "prediction_execution_version", 0) < 2:
        pytest.skip("native build lacks shared genotype source")
    from bed_reader import to_bed
    from summit.prediction.artifacts import write_genotype_scale
    from test_pcgc_io import fixture
    raw, _, axis, risk, scale = fixture(128, 256)
    fid, iid = [f"f{i}" for i in range(len(raw))], [f"i{i}" for i in range(len(raw))]
    to_bed(tmp_path / "test.bed", raw, count_A1=True, num_threads=1, properties={
        "fid": fid, "iid": iid, "sid": list(axis.ids), "chromosome": list(axis.chromosome),
        "bp_position": list(axis.position), "allele_1": list(axis.counted), "allele_2": list(axis.other)})
    pd.DataFrame(dict(FID=fid, IID=iid, Y=(risk.z > 0).astype(int), RISK=risk.population_risk)).to_csv(
        tmp_path / "people.tsv", sep="\t", index=False)
    write_genotype_scale(tmp_path / "scale", scale)
    out = str(tmp_path / "fit")
    argv = ["fit", "binary", "--geno", str(tmp_path / "test"), "--pheno", str(tmp_path / "people.tsv"),
            "--binary-scale", str(tmp_path / "scale"), "--binary-prevalence", ".1", "--binary-risk-column", "RISK",
            "--genome-build", "test", "--seed", "81", "--threads", "1", "--out", out]
    if output_format == "combined":
        argv += ["--binary-output-format", "combined"]
    assert main(argv) in (0, None)
    made = [out + ".moments.binary.npz"] if output_format == "combined" else \
        [out + ".moments.binary.sumstats.npz", out + ".moments.binary.ldscores.npz"]
    assert all(Path(p).exists() for p in made)
    first = json.loads(Path(out + ".binary.json").read_text())
    assert np.isfinite(first["marginal_total_standard_error"])
    # A fit of the saved moments, given by their prefix, finds either format and repeats the estimate.
    again = str(tmp_path / "again")
    assert main(["fit", "binary", "--sumstats", out + ".moments", "--out", again]) in (0, None)
    second = json.loads(Path(again + ".binary.json").read_text())
    assert second["marginal_total_standard_error"] == first["marginal_total_standard_error"]
