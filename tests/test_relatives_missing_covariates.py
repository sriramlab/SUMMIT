"""Genotyped individuals absent from the covariate file are
left out of `summit relatives moments`, `traces` and `longrange` exactly as those with a missing covariate value (and,
for `moments`, as those with missing phenotypes)."""
import json

import numpy as np
import pandas as pd
import pytest

bed_reader = pytest.importorskip("bed_reader")

from summit.relatives.moments import compute_relative_pair_moments, compute_relative_pair_totals
from summit.relatives.traces import compute_jackknife_traces, compute_long_range_sums
from test_relatives_moments import _annot, _simulate

DROP = "s3"                                                       # in a family (s1-s3 chain), so pairs change too


def _inputs(tmp_path):
    """Phenotypes y, z (z missing for ten people), and variants of the covariate file written as text, so that every
    other value is the same bytes: DROP's row absent, or its c0 missing."""
    prefix, G, y, covs, iid, cov_path = _simulate(tmp_path, N=200, M=240, npairs=40, ncov=2)
    rng = np.random.default_rng(4)
    z = rng.standard_normal(iid.size) + 0.5 * y
    z[10:20] = np.nan                                             # a second complete-case sample
    for name, drop in (("pheno.txt", False), ("pheno_drop.txt", True)):
        yy, zz = y.copy(), z.copy()
        if drop:
            yy[iid == DROP] = zz[iid == DROP] = np.nan
        pd.DataFrame({"FID": iid, "IID": iid, "y": yy, "z": zz}).to_csv(tmp_path / name, sep=" ", index=False,
                                                                         na_rep="NA")
    lines = open(cov_path).read().splitlines()
    is_drop = [ln.split()[1] == DROP for ln in lines]
    with open(tmp_path / "cov_absent.txt", "w") as fh:
        fh.write("\n".join(ln for ln, d in zip(lines, is_drop) if not d) + "\n")
    with open(tmp_path / "cov_na.txt", "w") as fh:
        fh.write("\n".join((" ".join(ln.split()[:2] + ["NA"] + ln.split()[3:]) if d else ln)
                           for ln, d in zip(lines, is_drop)) + "\n")
    pd.DataFrame({"FID": iid, "IID": iid})[iid != DROP].to_csv(tmp_path / "keep.txt", sep=" ", index=False, header=False)
    annot, _ = _annot(tmp_path, G.shape[1])
    return prefix, cov_path, annot


def _outputs(tmp_path, prefix, annot, cov, tag, pheno="pheno.txt", keep=None):
    out = str(tmp_path / tag)
    kw = dict(pairs=str(tmp_path / "pairs.txt"), covar=str(tmp_path / cov) if cov else None)
    compute_relative_pair_totals(prefix, str(tmp_path / pheno), out + "_tot", cross=True, inbreeding=True,
                                 annot=annot, step_size=97, **kw)
    compute_relative_pair_moments(prefix, str(tmp_path / pheno), out + "_snp", cross=True, step_size=97, **kw)
    compute_jackknife_traces(prefix, out + "_tr", inbreeding=True, annot=annot, nblocks=6, probes=3, keep=keep, **kw)
    compute_long_range_sums(prefix, out + "_lr", annot=annot, nblocks=6, probes=3, keep=keep, **kw)
    res = {"rel_m": pd.read_csv(out + "_tot.rel_m.tsv", sep="\t"), "rel_m12": pd.read_csv(out + "_tot.rel_m12.tsv", sep="\t"),
           "per_snp": pd.read_csv(out + "_snp.tsv.gz", sep="\t"), "per_snp_tot": pd.read_csv(out + "_snp.rel_m.tsv", sep="\t")}
    with np.load(out + "_tr.jktraces.npz", allow_pickle=False) as z:
        res["traces"] = {k: z[k] for k in z.files}
    with open(out + "_lr.longrange.json") as fh:
        res["longrange"] = json.load(fh)
    return res


def _assert_same(a, b, parts):
    for k in parts:
        if isinstance(a[k], pd.DataFrame):
            pd.testing.assert_frame_equal(a[k], b[k], check_exact=True)
        elif isinstance(a[k], dict) and k == "traces":
            assert a[k].keys() == b[k].keys()
            for f in a[k]:
                np.testing.assert_array_equal(a[k][f], b[k][f])
        else:
            assert a[k] == b[k]


def test_relatives_leave_out_individuals_absent_from_the_covariate_file(tmp_path):
    prefix, cov_path, annot = _inputs(tmp_path)
    absent = _outputs(tmp_path, prefix, annot, "cov_absent.txt", "absent")
    na = _outputs(tmp_path, prefix, annot, "cov_na.txt", "na")
    _assert_same(absent, na, ["rel_m", "rel_m12", "per_snp", "per_snp_tot", "traces", "longrange"])
    full = _outputs(tmp_path, prefix, annot, "covar.txt", "full")
    assert (absent["rel_m"]["N"] == full["rel_m"]["N"] - 1).all()
    assert absent["longrange"]["n"] == full["longrange"]["n"] - 1
    # moments: as an individual with missing phenotypes; traces and longrange: as one left out by --keep
    nopheno = _outputs(tmp_path, prefix, annot, "covar.txt", "nopheno", pheno="pheno_drop.txt",
                       keep=str(tmp_path / "keep.txt"))
    _assert_same(absent, nopheno, ["rel_m", "rel_m12", "per_snp", "per_snp_tot", "traces", "longrange"])


def test_traces_keep_does_not_need_covariates_of_left_out_individuals(tmp_path):
    prefix, cov_path, annot = _inputs(tmp_path)
    kw = dict(pairs=str(tmp_path / "pairs.txt"), annot=annot, nblocks=6, probes=3, keep=str(tmp_path / "keep.txt"))
    compute_long_range_sums(prefix, str(tmp_path / "a"), covar=str(tmp_path / "cov_absent.txt"), **kw)
    compute_long_range_sums(prefix, str(tmp_path / "b"), covar=cov_path, **kw)
    with open(tmp_path / "a.longrange.json") as fa, open(tmp_path / "b.longrange.json") as fb:
        assert json.load(fa) == json.load(fb)


def test_relatives_refuse_duplicate_covariate_rows(tmp_path):
    prefix, cov_path, annot = _inputs(tmp_path)
    lines = open(cov_path).read().splitlines()
    with open(tmp_path / "cov_dup.txt", "w") as fh:
        fh.write("\n".join(lines + [lines[3]]) + "\n")
    kw = dict(pairs=str(tmp_path / "pairs.txt"), covar=str(tmp_path / "cov_dup.txt"))
    with pytest.raises(ValueError, match="duplicate FID/IID"):
        compute_relative_pair_totals(prefix, str(tmp_path / "pheno.txt"), str(tmp_path / "t"), annot=annot, **kw)
    with pytest.raises(ValueError, match="duplicate FID/IID"):
        compute_long_range_sums(prefix, str(tmp_path / "lr"), annot=annot, nblocks=6, probes=3, **kw)
