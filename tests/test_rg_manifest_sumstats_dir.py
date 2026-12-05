"""Which file of a --sum-dir directory is a trait's summary statistics."""
from pathlib import Path

import pytest

from summit.manifest.rg_manifest_builder import _SumstatsSource


def _source(tmp_path: Path, names, traits=()):
    for name in names:
        (tmp_path / name).write_text("SNP\tA1\tA2\tN\tZ\n")
    source = _SumstatsSource(str(tmp_path))
    source.traits = tuple(traits)
    return source


@pytest.mark.parametrize("name", ["albumin", "albumin.sumstats.gz", "albumin_cov.insample10.sumstat",
                                  "albumin-v2.tsv", "albumin.txt"])
def test_a_trait_file_is_the_name_then_a_separator(tmp_path, name):
    source = _source(tmp_path, [name, "xalbumin.sumstat", "albumin.csv"])
    assert Path(source.resolve("albumin")).name == name


@pytest.mark.parametrize("name", ["albumin2.sumstat", "albuminx.sumstats.gz", "xalbumin.sumstat", "albumin.csv"])
def test_a_longer_name_or_another_suffix_is_not_the_trait_file(tmp_path, name):
    source = _source(tmp_path, [name])
    with pytest.raises(ValueError, match="Could not find a sumstats file for phenotype 'albumin'"):
        source.resolve("albumin")


def test_a_file_that_fits_a_longer_requested_trait_belongs_to_it(tmp_path):
    names = ["height_cov.sumstat", "height_raw_cov.sumstat", "bmi.sumstats"]
    source = _source(tmp_path, names, traits=("height", "height_raw", "bmi"))
    assert Path(source.resolve("height")).name == "height_cov.sumstat"
    assert Path(source.resolve("height_raw")).name == "height_raw_cov.sumstat"
    assert Path(source.resolve("bmi")).name == "bmi.sumstats"


def test_a_trait_without_its_own_file_stops(tmp_path):
    source = _source(tmp_path, ["height_raw_cov.sumstat"], traits=("height", "height_raw"))
    with pytest.raises(ValueError, match="Could not find a sumstats file for phenotype 'height'"):
        source.resolve("height")


def test_two_files_for_one_trait_stop(tmp_path):
    source = _source(tmp_path, ["bmi.sumstats", "bmi_irnt.sumstats"], traits=("bmi",))
    with pytest.raises(ValueError, match="Multiple sumstats files matched phenotype 'bmi'"):
        source.resolve("bmi")
