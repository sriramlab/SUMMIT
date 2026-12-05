"""Manifest cov_rank1/cov_rank2 cells.

A sumstats file is fitted with one covariate rank in every row (the trait cache holds one Sumstats per path): a value
given in any row applies to the file, a file without one uses its COV_RANK column (or 0), and different values for one
file are refused. The results table reports the rank the fit used."""
import pandas as pd
import pytest

from summit.logger import Logger
from test_h2_cov_rank import _setting

H = ["phen1", "phen2", "sumstats1", "sumstats2", "overlap_covariance", "cov_rank1", "cov_rank2"]


def _files(tmp_path, folder="plain"):
    s = _setting(tmp_path)
    plain = s.dir / folder                                        # "ranked" files have a COV_RANK column of s.p
    paths = {"a": str(plain / "t0.tsv"), "b": str(plain / "t1.tsv")}
    c = pd.read_csv(plain / "t1.tsv", sep="\t")
    c["BETA"] = c["BETA"].to_numpy()[::-1]                       # a third trait
    c.to_csv(plain / "t2.tsv", sep="\t", index=False, float_format="%.15g")
    paths["c"] = str(plain / "t2.tsv")
    return s, paths


def _manifest(tmp_path, paths, rows, name="manifest.tsv"):
    df = pd.DataFrame([[p1, p2, paths[p1], paths[p2], 0.1, r1, r2] for p1, p2, r1, r2 in rows], columns=H)
    df.to_csv(tmp_path / name, sep="\t", index=False, na_rep="")
    return str(tmp_path / name)


def _run(tmp_path, s, man, fast, tag):
    from summit.cli import _dispatch_rg_manifest, build_parser
    out = tmp_path / tag
    out.mkdir()
    argv = ["--rg", man, "--ldscores", s.ld, "--njack", "chr", "--out", str(out)] + (["--rg-manifest-fast"] if fast else [])
    _dispatch_rg_manifest(build_parser().parse_args(argv), Logger(suppress=True))
    return pd.read_csv(out / "manifest.results.tsv", sep="\t", dtype={"cov_rank1": "Int64", "cov_rank2": "Int64"})


def _h2(s, path, cov_rank):
    from summit.inference.sumrhe import Sumrhe
    fit = Sumrhe(h2_path=path, ldscores=s.ld, chisq_threshold=None, njack="chr", cov_rank=cov_rank)
    fit._run()
    return float(fit.results[0].h2[-1, 0])


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("layout", ["same_column", "other_column", "partial_column", "file_column"])
def test_manifest_reports_the_cov_rank_of_the_fit(tmp_path, fast, layout):
    s, paths = _files(tmp_path, "ranked" if layout == "file_column" else "plain")
    rows = {
        "same_column": [("a", "b", None, None), ("a", "c", s.p, None)],          # a: blank, then p (cov_rank1)
        "other_column": [("a", "b", None, 0), ("c", "a", None, s.p)],            # a: blank (cov_rank1), p (cov_rank2)
        "partial_column": [("a", "b", None, None), ("a", "c", None, s.p)],       # b: blank in a column with values
        "file_column": [("a", "b", None, None), ("a", "c", None, 2)],            # blank: the files' COV_RANK
    }[layout]
    given = {"same_column": {"a": s.p, "b": None, "c": None},                    # manifest value per file, if any
             "other_column": {"a": s.p, "b": 0, "c": None},
             "partial_column": {"a": None, "b": None, "c": s.p},
             "file_column": {"a": None, "b": None, "c": 2}}[layout]
    # the rank each fit used: the manifest value, else the file's COV_RANK (s.p in "ranked", none in "plain"), else 0
    want = {k: (v if v is not None else (s.p if layout == "file_column" else 0)) for k, v in given.items()}
    res = _run(tmp_path, s, _manifest(tmp_path, paths, rows), fast, "out")
    h2 = {k: _h2(s, paths[k], None if v is None else str(v)) for k, v in given.items()}
    for row in res.itertuples(index=False):
        for t, phen in ((1, row.phen1), (2, row.phen2)):
            got = getattr(row, f"cov_rank{t}")
            assert not pd.isna(got) and int(got) == want[phen]
            assert getattr(row, f"h2_trait{t}") == pytest.approx(h2[phen], rel=1e-9)


def test_manifest_cov_rank_conflict_is_refused(tmp_path):
    from summit.cli import _normalize_rg_manifest
    s, paths = _files(tmp_path)
    man = _manifest(tmp_path, paths, [("a", "b", 2, None), ("a", "c", 3, None)])
    with pytest.raises(ValueError, match="conflicting cov_rank values 2 and 3"):
        _normalize_rg_manifest(man, require_intercept=False)
