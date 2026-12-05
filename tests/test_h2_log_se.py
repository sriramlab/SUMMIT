"""With --long-range-se or --jk-traces, the log's total-h2 SE is the SE of results.tsv."""
import re

import pandas as pd
import pytest

bed_reader = pytest.importorskip("bed_reader")

from summit.relatives.traces import compute_jackknife_traces, compute_long_range_sums
from test_relatives_traces import _setup


@pytest.mark.parametrize("option", ["long_range", "jk_traces"])
def test_h2_log_reports_the_corrected_total_se(tmp_path, option):
    """With --long-range-se or --jk-traces, the final total-h2 log line gives h2_se of results.tsv (corrected), and
    the jackknife SE h2_se_jk is logged next to it."""
    from summit.inference.sumrhe import Sumrhe
    from summit.logger import Logger
    from test_relatives_moments import _write_fit_inputs
    prefix, G, y, covs, iid, cov_path, annot, Acls = _setup(tmp_path, False, pairs=True)
    kw = dict(covar=cov_path, pairs=str(tmp_path / "pairs.txt"), nblocks=10, seed=1)
    if option == "long_range":
        compute_long_range_sums(prefix, str(tmp_path / "c"), probes=100, **kw)
    else:
        compute_jackknife_traces(prefix, str(tmp_path / "c"), probes=20, **kw)
    ss, ld, _ = _write_fit_inputs(tmp_path, G, y, covs, iid)
    log = Logger(suppress=True)
    s = Sumrhe(h2_path=ss, ldscores=ld, njack="10", chisq_threshold=None, out=str(tmp_path / "h2"), log=log,
               **{option: str(tmp_path / "c")})
    s._run()
    s._logoff()
    r = pd.read_csv(tmp_path / "h2.results.tsv", sep="\t").iloc[0]
    assert format(r.h2_se, ".5f") != format(r.h2_se_jk, ".5f")           # the correction is visible at 5 decimals
    text = "".join(log.msgs)
    total = re.findall(r"\^\^\^ Phenotype 0 Total SNP heritability \(h\^2\): (\S+) SE: (\S+)", text)
    assert total == [(format(r.h2, ".5f"), format(r.h2_se, ".5f"))]
    jk = re.findall(r"\^\^\^ Phenotype 0 Total SNP heritability jackknife SE before the (\S+) correction: (\S+)", text)
    assert jk == [("--long-range-se" if option == "long_range" else "--jk-traces", format(r.h2_se_jk, ".5f"))]


def test_h2_log_without_correction_is_unchanged(tmp_path):
    """Without the options the total-h2 line is the jackknife SE of results.tsv and no extra line is written."""
    from summit.inference.sumrhe import Sumrhe
    from summit.logger import Logger
    from test_relatives_moments import _write_fit_inputs
    prefix, G, y, covs, iid, cov_path, annot, Acls = _setup(tmp_path, False, pairs=True)
    ss, ld, _ = _write_fit_inputs(tmp_path, G, y, covs, iid)
    log = Logger(suppress=True)
    s = Sumrhe(h2_path=ss, ldscores=ld, njack="10", chisq_threshold=None, out=str(tmp_path / "h2"), log=log)
    s._run()
    s._logoff()
    r = pd.read_csv(tmp_path / "h2.results.tsv", sep="\t").iloc[0]
    text = "".join(log.msgs)
    assert re.findall(r"Total SNP heritability \(h\^2\): (\S+) SE: (\S+)", text) == [
        (format(r.h2, ".5f"), format(r.h2_se, ".5f"))]
    assert "jackknife SE before" not in text
