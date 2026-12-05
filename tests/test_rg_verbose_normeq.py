"""The SCORE normal-equation dump.

--verbose 2 adds the dump only where it is available, so it no longer stops an LDSC-weighted rg run; an explicit
--write-normeq still stops there."""
import numpy as np
import pandas as pd
import pytest

from summit.logger import Logger
from test_rg_manifest_cov_rank import _files, _manifest


def _run(tmp_path, s, man, extra, tag):
    from summit.cli import _dispatch_rg_manifest, build_parser
    out = tmp_path / tag
    out.mkdir()
    argv = ["--rg", man, "--ldscores", s.ld, "--njack", "chr", "--out", str(out)] + extra
    _dispatch_rg_manifest(build_parser().parse_args(argv), Logger(suppress=True))
    return pd.read_csv(out / "manifest.results.tsv", sep="\t"), out


def test_verbose_2_fits_ldsc_weighting_without_the_dump(tmp_path):
    s, paths = _files(tmp_path)
    man = _manifest(tmp_path, paths, [("a", "b", None, None)])
    quiet, _ = _run(tmp_path, s, man, ["--weight-mode", "ldsc"], "quiet")
    loud, out = _run(tmp_path, s, man, ["--weight-mode", "ldsc", "--verbose", "2"], "loud")
    estimates = [c for c in quiet.columns if c.split("_")[0] in {"rg", "gcov", "h2"}]
    assert estimates
    np.testing.assert_array_equal(loud[estimates].to_numpy(float), quiet[estimates].to_numpy(float))
    assert list(out.rglob("*.rg.jack"))                           # the jackknife dump of --verbose 2 is written
    assert not list(out.rglob("*.scoreeq.json"))


def test_explicit_write_normeq_with_ldsc_weighting_stops(tmp_path):
    s, paths = _files(tmp_path)
    man = _manifest(tmp_path, paths, [("a", "b", None, None)])
    with pytest.raises(ValueError, match="--write-normeq is unavailable for --weight-mode ldsc"):
        _run(tmp_path, s, man, ["--weight-mode", "ldsc", "--write-normeq"], "explicit")
