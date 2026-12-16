"""summit.quantile.phenotypes and `summit quantile phenotypes`: the 11 rank functions, the scale-free and residual definitions,
the year-of-age strata, tie-breaking and the files written for the GWAS (synthetic people only)."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from summit.quantile.cli import main as quantile_main
from summit.quantile.phenotypes import (INDICATORS, SUFFIXES, group_codes, phenotype_names, rank_phenotypes,
                                        residual_phenotypes, scale_free_phenotypes, tie_broken_ranks, write_phenotypes,
                                        year_of_age_bins)


def test_rank_functions_of_one_stratum():
    n = 2000
    rng = np.random.default_rng(0)
    v = rng.permutation(n).astype(float)                 # value = rank - 1
    ph = rank_phenotypes(v)
    assert list(ph) == list(SUFFIXES)
    np.testing.assert_array_equal(ph["z"], norm.ppf((v + 0.5) / n))
    counts = {k: int(ph[k].sum()) for k in INDICATORS}
    assert counts == dict(lo01=20, lo05=100, lo20=400, hi50=1000, hi20=400, hi05=100, hi01=20)
    assert ph["lo01"][v < 20].all() and ph["hi01"][v >= n - 20].all() and ph["hi50"][v >= 1000].all()
    z = ph["z"]
    np.testing.assert_allclose(ph["hz2"], (z ** 2 - 1) / np.sqrt(2), rtol=0, atol=1e-15)
    np.testing.assert_allclose(ph["hz3"], (z ** 3 - 3 * z) / np.sqrt(6), rtol=0, atol=1e-14)
    np.testing.assert_array_equal(ph["expz"], np.exp(z))
    assert names_ok(phenotype_names("bmi"))


def names_ok(names):
    return names == ["bmi_z", "bmi_lo01", "bmi_lo05", "bmi_lo20", "bmi_hi50", "bmi_hi20", "bmi_hi05", "bmi_hi01", "bmi_hz2",
                     "bmi_hz3", "bmi_expz"]


def test_ranks_within_strata_ignore_each_stratum_scale():
    rng = np.random.default_rng(1)
    v = rng.normal(size=3000)
    s = np.repeat([0, 1, 2], 1000)
    w = np.where(s == 1, np.exp(3 * v + 5), np.where(s == 2, 10 * v - 2, v))   # a different monotone map in each stratum
    a, b = rank_phenotypes(v, s), rank_phenotypes(w, s)
    for k in SUFFIXES:
        np.testing.assert_array_equal(a[k], b[k])
    for k in INDICATORS:                                 # each stratum holds its own fraction
        assert all(a[k][s == g].sum() == a[k][s == 0].sum() for g in (1, 2))


def test_input_checks():
    with pytest.raises(ValueError, match="at least 1000"):
        rank_phenotypes(np.arange(1999.0), np.repeat([0, 1], [1000, 999]))
    with pytest.raises(ValueError, match="finite"):
        rank_phenotypes(np.r_[np.arange(1999.0), np.nan])
    with pytest.raises(ValueError, match="too far"):                       # average ranks of many ties at a cut-off
        rank_phenotypes(np.r_[np.zeros(1500), np.arange(500.0)])


def _ages(c0, c1, y0=40):
    age = np.concatenate([np.full(c, y0 + i + 0.5) for i, c in enumerate(c0)] +
                         [np.full(c, y0 + i + 0.25) for i, c in enumerate(c1)])
    return age, np.repeat([0, 1], [sum(c0), sum(c1)])


@pytest.mark.parametrize("c0,c1,lo,hi,merged,expected", [
    # end years pooled until each sex has 2,000 people there; no year-by-sex cell below 1,000 afterwards
    ([500, 900, 1500, 1500, 1500, 1500, 1500, 1200, 900, 500], [700] + [1500] * 7 + [900, 700], 42, 47, False,
     {40: 42, 41: 42, 42: 42, 43: 43, 44: 44, 45: 45, 46: 46, 47: 47, 48: 47, 49: 47}),
    # a sparse middle year: single years merged from the youngest until each bin holds 2,000 of each sex
    ([1200, 300, 1500, 800, 1500, 1500, 400, 1500, 1500, 1000], [1500] * 10, 42, 48, True,
     {40: 0, 41: 0, 42: 0, 43: 1, 44: 1, 45: 2, 46: 2, 47: 2, 48: 3, 49: 3}),
    # as above, and a short last bin joins the one before
    ([1200, 300, 1500, 800, 1500, 1500, 400, 1500, 1500, 300], [1500] * 10, 42, 47, True,
     {40: 0, 41: 0, 42: 0, 43: 1, 44: 1, 45: 2, 46: 2, 47: 2, 48: 2, 49: 2}),
])
def test_year_of_age_bins(c0, c1, lo, hi, merged, expected):
    # expected values computed with the reference implementation of the scale-free definition
    age, sex = _ages(c0, c1)
    bins, info = year_of_age_bins(age, sex)
    assert (info["lo"], info["hi"], info["merged"]) == (lo, hi, merged)
    assert {int(y): int(b) for y, b in set(zip(np.floor(age).astype(int), bins))} == expected
    with pytest.raises(ValueError):
        year_of_age_bins(age[sex == 0][:1500])


def test_tie_broken_ranks():
    y = np.array([3.0, 1.0, 3.0, 2.0, 3.0, 1.0])
    assert tie_broken_ranks(y, "bmi").tolist() == [5.0, 0.0, 4.0, 2.0, 3.0, 1.0]   # as the reference implementation
    ties = np.zeros(200)
    a, b = tie_broken_ranks(ties, "a"), tie_broken_ranks(ties, "b")
    assert sorted(a) == list(range(200)) and not np.array_equal(a, b)
    np.testing.assert_array_equal(a, tie_broken_ranks(ties, "a"))
    assert not np.array_equal(a, tie_broken_ranks(ties, "a", seed=1))


def test_scale_free_phenotypes_are_invariant_and_exact():
    rng = np.random.default_rng(2)
    n = 20000
    y = np.round(rng.lognormal(size=n), 1)                # many ties
    sex = (rng.random(n) < 0.5).astype(int)
    age = rng.uniform(40, 44, n)                          # about 2,500 people of each sex in each year
    ph, strata, info = scale_free_phenotypes(y, name="t", age=age, groups=sex)
    ph2, strata2, _ = scale_free_phenotypes(np.log(y + 1) * 7 - 3, name="t", age=age, groups=sex)
    for k in SUFFIXES:
        np.testing.assert_array_equal(ph[k], ph2[k])
    assert len(np.unique(strata)) == 2 * info["n_bins"]
    for g in np.unique(strata):                           # exact fraction above every cut-off in every stratum
        m = strata == g
        for k in INDICATORS:
            frac = dict(lo01=0.01, lo05=0.05, lo20=0.2, hi50=0.5, hi20=0.2, hi05=0.05, hi01=0.01)[k]
            assert abs(ph[k][m].sum() - frac * m.sum()) < 1
    one, s1, _ = scale_free_phenotypes(y, name="t")      # no strata
    assert s1 is None and int(one["hi01"].sum()) == 200


def test_residual_phenotypes():
    rng = np.random.default_rng(3)
    n = 4000
    cov = rng.normal(size=(n, 2))
    y = cov @ [1.0, -0.5] + rng.normal(size=n)
    age = rng.uniform(40, 70, n)
    ph, strata, info = residual_phenotypes(y, cov, age=age, age_edges=(55,))
    X = np.column_stack([np.ones(n), cov])
    res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    np.testing.assert_array_equal(ph["z"], rank_phenotypes(res, (age >= 55).astype(int))["z"])
    assert 0.4 < info["r2_covariates"] < 0.7 and len(np.unique(strata)) == 2
    with pytest.raises(ValueError, match="full rank"):
        residual_phenotypes(y, np.column_stack([cov, cov[:, 0]]))


def test_group_codes():
    a = np.array(["F", "M", "F", "M"])
    b = np.array([1, 1, 2, 2])
    assert group_codes(a, b).tolist() == [0, 2, 1, 3] and group_codes(a).tolist() == [0, 1, 0, 1]
    assert group_codes() is None


def test_files_for_the_gwas(tmp_path):
    rng = np.random.default_rng(4)
    ph = rank_phenotypes(rng.normal(size=1000))
    ids = [f"p{i}" for i in range(1000)]
    paths = write_phenotypes(str(tmp_path / "t"), ids, ids, "t", ph)
    assert len(paths) == 12
    plink = pd.read_csv(tmp_path / "t.pheno.tsv", sep="\t")
    assert list(plink.columns) == ["FID", "IID"] + phenotype_names("t")
    assert set(plink["t_lo05"]) == {0.25, 1.25} and set(plink["t_hi50"]) == {0.25, 1.25}
    assert np.abs(plink["t_z"] - ph["z"]).max() < 1e-6
    one = pd.read_csv(tmp_path / "t.t_hi01.pheno.tsv", sep="\t")
    assert list(one.columns) == ["FID", "IID", "PHENO"] and set(one.PHENO) == {0, 1} and one.PHENO.sum() == 10


def test_command(tmp_path):
    rng = np.random.default_rng(5)
    n = 20000
    tab = pd.DataFrame({"FID": [f"f{i}" for i in range(n)], "IID": [f"i{i}" for i in range(n)],
                        "bmi": np.round(rng.lognormal(3, 0.2, n), 1), "sex": rng.choice(["F", "M"], n),
                        "age": rng.uniform(40, 44, n)})
    tab.loc[:9, "bmi"] = np.nan
    tab.to_csv(tmp_path / "table.tsv", sep="\t", index=False, na_rep="NA")
    cov = tab[["FID", "IID"]].assign(pc1=rng.normal(size=n))
    cov.loc[10:14, "pc1"] = np.nan
    cov.to_csv(tmp_path / "covar.tsv", sep="\t", index=False, na_rep="NA")
    out = tmp_path / "o" / "bmi"
    assert quantile_main(["phenotypes", "--pheno", str(tmp_path / "table.tsv"), "--trait", "bmi", "--age", "age", "--group",
                          "sex", "--covar", str(tmp_path / "covar.tsv"), "--out", str(out)]) == 0
    summary = pd.read_csv(str(out) + ".summary.tsv", sep="\t").iloc[0]
    assert summary["n"] == n - 15 and summary["n_input"] == n and summary["definition"] == "scale-free"
    plink = pd.read_csv(str(out) + ".pheno.tsv", sep="\t", dtype={"FID": str, "IID": str})
    assert len(plink) == n - 15 and list(plink.IID) == list(tab.IID[15:])
    sel = (tab.index >= 15)
    ph, _, _ = scale_free_phenotypes(tab.bmi[sel].to_numpy(), name="bmi", age=tab.age[sel].to_numpy(),
                                     groups=group_codes(tab.sex[sel].to_numpy()))
    np.testing.assert_array_equal(plink["bmi_hi05"].to_numpy() - 0.25, ph["hi05"])
    assert quantile_main(["phenotypes", "--pheno", str(tmp_path / "table.tsv"), "--trait", "bmi", "--definition",
                          "residual", "--age", "age", "--covar", str(tmp_path / "covar.tsv"), "--out", str(out) + "r"]) == 0
    with pytest.raises(ValueError, match="needs --covar"):
        quantile_main(["phenotypes", "--pheno", str(tmp_path / "table.tsv"), "--trait", "bmi", "--definition", "residual",
                       "--out", str(out) + "x"])
