"""summit fit local from genotypes to tables."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from gwas_helpers import write_bed
from summit.local import estimates, reference
from summit.local.estimates import BOUNDS

REGIONS, SIZE, PEOPLE = 16, 50, 4000
SHARED, APART, BORDER = 3, 6, 10                     # regions with a shared variant, with two variants, and before a border signal


def summit(*tokens) -> int:
    from summit.entrypoint import main
    return main([str(token) for token in tokens])


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    path = tmp_path_factory.mktemp("fit")
    rng = np.random.default_rng(5)
    G = np.zeros((PEOPLE, REGIONS * SIZE))
    for _ in range(2):
        x = rng.standard_normal(PEOPLE)
        for j in range(G.shape[1]):                  # the LD goes on across the borders of the regions
            x = 0.9 * x + np.sqrt(1 - 0.81) * rng.standard_normal(PEOPLE)
            G[:, j] += x > 0.3
    X = (G - G.mean(0)) / G.std(0)
    effects = np.zeros((G.shape[1], 3))
    effects[SHARED * SIZE + 25, :2] = 0.25, 0.22
    effects[APART * SIZE + 10, 0], effects[APART * SIZE + 40, 1] = 0.22, 0.25
    effects[(BORDER + 1) * SIZE - 1, 0] = 0.3        # the last variant of the region
    noise = rng.standard_normal((PEOPLE, 3)) @ np.linalg.cholesky(np.array([[1, 0.4, 0], [0.4, 1, 0], [0, 0, 1]])).T
    Y = X @ effects + noise
    write_bed(path / "g", G, chrom=np.ones(G.shape[1], int), pos=1000 * (1 + np.arange(G.shape[1])))
    ids = {"FID": [f"fp{i}" for i in range(PEOPLE)], "IID": [f"p{i}" for i in range(PEOPLE)]}
    pd.DataFrame({**ids, "a": Y[:, 0], "b": Y[:, 1], "c": Y[:, 2]}).to_csv(path / "pheno.tsv", sep="\t", index=False)
    pd.DataFrame({"CHR": 1, "START": 1000 * (SIZE * np.arange(REGIONS) + 1), "END": 1000 * SIZE * np.arange(1, REGIONS + 1)}).to_csv(
        path / "regions.txt", sep="\t", index=False)
    assert summit("sumstats", "--geno", path / "g", "--pheno", path / "pheno.tsv", "--out", path / "gwas", "--quiet") == 0
    assert summit("ldmatrix", "local", "--geno", path / "g", "--regions", path / "regions.txt", "--out", path / "ld", "--quiet") == 0
    variance = Y.var(axis=0)
    parts = [X[:, r * SIZE: (r + 1) * SIZE] @ effects[r * SIZE: (r + 1) * SIZE] for r in range(REGIONS)]
    truth = np.array([(q - q.mean(0)).T @ (q - q.mean(0)) / PEOPLE / np.sqrt(np.outer(variance, variance)) for q in parts])
    return path, truth


def fit(path, out, *more, sumstats="gwas.sumstats"):
    assert summit("fit", "local", "--ld", path / "ld", "--sumstats", path / sumstats, "--out", out, "--quiet", *more) == 0
    rg, h2 = (pd.read_csv(f"{out}{name}", sep="\t") for name in (".local_rg.tsv", ".local_h2.tsv"))
    return rg, h2, json.loads(open(f"{out}.local.json").read())


@pytest.fixture(scope="module")
def result(study, tmp_path_factory):
    return fit(study[0], tmp_path_factory.mktemp("out") / "x")


def test_local_variances_and_covariances(study, result):
    truth, (rg, h2, record) = study[1], result
    assert len(h2) == 3 * REGIONS and len(rg) == 3 * REGIONS and record["regions"] == REGIONS
    got = h2.pivot(index="REGION", columns="TRAIT", values="H2")[["a", "b", "c"]].to_numpy()
    se = h2.pivot(index="REGION", columns="TRAIT", values="SE")[["a", "b", "c"]].to_numpy()
    away = got - truth[:, range(3), range(3)]
    assert (np.abs(away) < 4 * se + 2e-3).all()
    ab = rg[(rg.TRAIT1 == "a") & (rg.TRAIT2 == "b")].set_index("REGION")
    assert ab.P[SHARED + 1] < 1e-8 and abs(ab.COV[SHARED + 1] - truth[SHARED, 0, 1]) < 4 * ab.SE[SHARED + 1]
    assert ab.RG_LOW[SHARED + 1] > 0.8 and ab.RG_HIGH[SHARED + 1] > 0.98
    assert ab.P[APART + 1] > 1e-3 and ab.RG_LOW[APART + 1] < 0.1 < 0.5 > ab.RG_HIGH[APART + 1] > 0.0
    others = ab.drop([SHARED + 1, APART + 1])
    assert others.RG.isna().all() and (others.P > 1e-3).all()
    # a correlation where both heritabilities pass the test over all regions, and there only
    passed = h2.assign(there=h2.P < 0.05 / REGIONS).pivot(index="REGION", columns="TRAIT", values="there")
    for one, two in (("a", "b"), ("a", "c"), ("b", "c")):
        rows = rg[(rg.TRAIT1 == one) & (rg.TRAIT2 == two)].set_index("REGION")
        assert (rows.RG.notna() == (passed[one] & passed[two])).all()
        given = rows[rows.RG.notna()]
        assert (given.RG_LOW <= given.RG_HIGH).all() and (given[["RG_LOW", "RG_HIGH"]].abs() <= 1.0).all().all()
    assert passed.loc[[SHARED + 1, APART + 1], ["a", "b"]].all().all() and not passed.c.any() and record["noise_variance_used"] == [1.0] * 3
    # the model has smaller errors where one variant explains the heritability, and both agree
    assert ab.SE_MODEL[SHARED + 1] < ab.SE[SHARED + 1] and abs(ab.COV_MODEL[SHARED + 1] - ab.COV[SHARED + 1]) < 4 * ab.SE[SHARED + 1]
    noise = np.array(record["noise"])
    np.testing.assert_allclose(noise, [[1, noise[0, 1], noise[0, 2]], [noise[0, 1], 1, noise[1, 2]], [noise[0, 2], noise[1, 2], 1]], atol=0.25)


def test_a_signal_at_a_border_counts_once(study, result):
    truth, h2 = study[1], result[1]
    a = h2[h2.TRAIT == "a"].set_index("REGION")
    both = a.H2[BORDER + 1] + a.H2[BORDER + 2]
    assert abs(both - truth[BORDER, 0, 0]) < 4 * a.SE[BORDER + 1] + 2e-3
    assert a.H2[BORDER + 2] < 0.1 * a.H2[BORDER + 1]


def test_the_work_does_not_depend_on_threads_or_on_the_order_of_traits(study, result, tmp_path):
    one = result[1].set_index(["TRAIT", "REGION"])
    _, h2, _ = fit(study[0], tmp_path / "t", "--threads", "3", "--trait", "c,b,a")
    two = h2.set_index(["TRAIT", "REGION"])
    np.testing.assert_allclose(one.H2.loc[two.index], two.H2, atol=1e-7)
    rg, h2, _ = fit(study[0], tmp_path / "s", "--trait", "b,a")       # without c the rounds can stop at another place
    some = h2.set_index(["TRAIT", "REGION"])
    assert (np.abs(one.H2.loc[some.index] - some.H2) < 0.5 * some.SE).all()
    ab = result[0][(result[0].TRAIT1 == "a") & (result[0].TRAIT2 == "b")]
    assert (np.abs(ab.COV.to_numpy() - rg.COV.to_numpy()) < 0.5 * rg.SE.to_numpy()).all()


def test_variants_without_statistics_are_filled_in(study, result, tmp_path):
    from summit.gwas.bundle import Bundle
    frame = Bundle(study[0] / "gwas.sumstats").linear_frame("a").rename(columns={"POS": "BP"})
    rng = np.random.default_rng(1)
    causal = np.array([SHARED * SIZE + 25, APART * SIZE + 10, (BORDER + 1) * SIZE - 1])
    free = np.setdiff1d(np.arange(len(frame)), causal)
    frame.drop(index=rng.choice(free, 60, replace=False)).to_csv(study[0] / "a.txt", sep="\t", index=False)
    _, h2, record = fit(study[0], tmp_path / "m", sumstats="a.txt")
    assert record["traits"][0]["without_statistics"] == 60
    whole = result[1][result[1].TRAIT == "a"]
    assert np.corrcoef(whole.H2, h2.H2)[0, 1] > 0.98
    assert (np.abs(whole.H2.to_numpy() - h2.H2) < 2.5 * h2.SE + 2e-3).all()


def test_filled_in_statistics_have_the_noise_of_all_directions(study):
    """Noise alone in 400 pairs of traits with the correlation 0.6, of which a third of the variants lose their statistics."""
    from summit.local.genome import Work
    ld, rng = reference.Reference(study[0] / "ld"), np.random.default_rng(31)
    first, region = ld.first_variants(), ld.region(2)
    noise = np.kron(np.eye(400), [[1.0, 0.6], [0.6, 1.0]])
    z = np.zeros((first[-1], 800), dtype=np.float32)
    w, v = np.linalg.eigh(region.matrix().astype(float))
    z[first[2]: first[3]] = (v * np.sqrt(np.maximum(w, 0.0))) @ rng.standard_normal((w.size, 800)) @ np.linalg.cholesky(noise).T
    z[first[2]: first[3]][::3] = np.nan
    z[first[2]: first[3], 7] = np.nan
    given = z[first[2]: first[3]].copy()
    work = Work(ld, z, first, None)
    known = np.arange(800) != 7
    _, (missing,) = work.first_look([2])
    assert missing[7] == 1.0 and missing[known] == pytest.approx(1 / 3, abs=0.02)
    first_time, which, shares, _ = work._filled(2, region)       # the expectation has less noise, mostly where the eigenvalues are small
    variance, place = np.square(work._directions(region, first_time)[:, known]).mean(axis=1), np.digitize(region.values + region.outside, BOUNDS)
    said = shares.among(which).noise[place, 0, 0]
    np.testing.assert_allclose(variance, said, atol=0.3)
    assert variance.mean() == pytest.approx(said.mean(), abs=0.02) and variance[-20:].mean() < 0.85
    (_, which, shares), = work.fill_in(noise, [2])
    np.testing.assert_array_equal(shares.noise[:, which[0], which[0]], 1.0)
    after = work._statistics(2)
    stay = np.isfinite(given)
    assert np.isfinite(after).all() and np.array_equal(after[stay], given[stay])
    u = work._directions(region, after)
    assert not u[:, 7].any()
    np.testing.assert_allclose(np.square(u[:, known]).mean(axis=1), 1.0, atol=0.25)
    assert np.square(u[-20:, known]).mean() == pytest.approx(1.0, abs=0.03)
    assert (u[:, 8::2] * u[:, 9::2]).mean() == pytest.approx(0.6, abs=0.03)


def test_traits_that_miss_different_variants_share_what_is_said(study):
    """400 pairs of traits, each trait without the statistics of another third or tenth of the variants: noise with the correlation 0.6
    (region 2), and the same small effects for both without noise (region 5)."""
    from summit.local.genome import Work
    ld, rng = reference.Reference(study[0] / "ld"), np.random.default_rng(32)
    first, pair = ld.first_variants(), np.linalg.cholesky([[1.0, 0.6], [0.6, 1.0]])
    z = np.zeros((first[-1], 800), dtype=np.float32)
    for r in (2, 5):
        w, v = np.linalg.eigh(ld.region(r).matrix().astype(float))
        both = rng.standard_normal((2, w.size, 400))
        root = v * np.sqrt(np.maximum(w, 0.0))
        z[first[r]: first[r + 1], ::2] = root @ both[0] if r == 2 else root @ (root.T @ both[0])
        z[first[r]: first[r + 1], 1::2] = root @ (pair[1, 0] * both[0] + pair[1, 1] * both[1]) if r == 2 else z[first[r]: first[r + 1], ::2]
        z[first[r]: first[r + 1]][1::3, ::2] = np.nan
        z[first[r]: first[r + 1]][5::10, 1::2] = np.nan
    work = Work(ld, z, first, None)
    for r, shared, of in ((2, 0.6, "noise"), (5, 1.0, "small")):
        # the draw belongs to the noise: small effects are seen without it
        z[first[r]: first[r + 1]], which, shares, _ = work._filled(r, ld.region(r), None if of == "small" else np.kron(np.eye(400), pair @ pair.T))
        region = ld.region(r)
        u, said = work._directions(region, work._statistics(r)), getattr(shares.among(which), of)
        place, scale = np.digitize(region.values + region.outside, BOUNDS), 1.0 if of == "noise" else region.values
        for i, j in ((0, 1), (0, 0), (1, 1)):
            found = (u[:, i::2] * u[:, j::2]).mean(axis=1) / scale / (shared if i != j else 1.0)
            count = np.bincount(place)
            assert np.abs(np.bincount(place, found - said[place, i, j])[count > 3] / count[count > 3]).max() < 0.15
            assert found.mean() == pytest.approx(said[place, i, j].mean(), abs=0.03)
            if i != j:
                assert found[-20:].mean() < 0.8


@pytest.mark.parametrize("pattern", ["different thirds", "one the odd and one the even variants"])
def test_the_noise_that_two_traits_share_does_not_depend_on_what_they_miss(study, pattern):
    """Noise alone in 200 pairs of traits with the correlation 0.6. In the second pattern the filled-in noise of the two has the opposite
    sign in the directions with small eigenvalues."""
    from summit.local.genome import Work
    ld, rng = reference.Reference(study[0] / "ld"), np.random.default_rng(34)
    first, pair = ld.first_variants(), np.linalg.cholesky([[1.0, 0.6], [0.6, 1.0]])
    z, n = np.zeros((first[-1], 400), dtype=np.float32), np.arange(first[-1])
    for r in range(REGIONS):
        w, v = np.linalg.eigh(ld.region(r).matrix().astype(float))
        z[first[r]: first[r + 1]] = (v * np.sqrt(np.maximum(w, 0.0))) @ rng.standard_normal((w.size, 400)) @ np.kron(np.eye(200), pair.T)
    for t in range(2):
        z[(rng.random(n.size) < 1 / 3) if pattern == "different thirds" else n % 2 == t, t::2] = np.nan
    work, of_pairs = Work(ld, z, first, None), lambda moments: moments.line()[0][np.arange(0, 400, 2), np.arange(1, 400, 2)].mean()
    look, _ = work.first_look(list(range(REGIONS)))
    with_, without = estimates.Moments(400), estimates.Moments(400)
    for r, which, shares in work.fill_in(look.line()[0], list(range(REGIONS))):
        region = ld.region(r)
        u = work._directions(region, work._statistics(r))
        with_.add(u, None, region.values, region.outside, shares=shares.among(which))
        without.add(u, None, region.values, region.outside)
    assert of_pairs(look) == pytest.approx(0.6, abs=0.03) and of_pairs(with_) == pytest.approx(0.6, abs=0.04)
    assert of_pairs(without) < 0.45


def test_small_effects_count_for_all_variants_of_a_region(study, monkeypatch):
    """Also for what the directions with small eigenvalues have, which are left out."""
    from dataclasses import replace
    from summit.local.genome import Parameters, Work
    from summit.local.signals import Prior
    whole = reference.Reference.region
    monkeypatch.setattr(reference.Reference, "region", lambda self, r: replace(
        whole(self, r), values=whole(self, r).values[:30], vectors=whole(self, r).vectors[:, :30], outside=whole(self, r).outside[:30]))
    for of_others in (False, True):
        ld = reference.Reference(study[0] / "ld", of_others=of_others)
        z = np.random.default_rng(33).standard_normal((ld.first_variants()[-1], 2)).astype(np.float32)
        ones, small = np.ones((2, 2)), np.array([[0.02, 0.01], [0.01, 0.03]])
        p = Parameters(np.eye(2), small, 0.0 * small, Prior.start(2))
        (_, _, e, _, directions), = Work(ld, z, ld.first_variants(), None).estimate(
            p, [(3, small, 0.0 * ones, np.diag(small), np.array([True, True]), None, None, [])])
        assert directions == 30 and len(ld.region(3)) == 50
        np.testing.assert_allclose(np.diag(e.model - e.strong), np.diag(small) * len(ld.region(3)), rtol=1e-6)


def test_the_outputs_can_be_described_and_checked(study, tmp_path, capsys):
    fit(study[0], tmp_path / "d")
    assert summit("report", tmp_path / "d.local.json") == 0
    text = capsys.readouterr().out
    assert "in 16 regions" in text and "a, b: genetic correlation over all regions" in text
    assert summit("report", study[0] / "ld") == 0 and "LD of 16 regions, 4000 people" in capsys.readouterr().out
    assert summit("report", study[0] / "ld", "--release-check") == 0 and summit("report", tmp_path / "d.local.json", "--release-check") == 0


def test_ld_of_other_people(study, tmp_path, capsys):
    """It needs a word, and A/T variants, here one with a strong effect, are left out unless they are said to be on the same strand."""
    from summit.gwas.bundle import Bundle
    causal = SHARED * SIZE + 25
    for name in ("g.bed", "g.fam"):
        (tmp_path / name).write_bytes((study[0] / name).read_bytes())
    lines = (study[0] / "g.bim").read_text().splitlines()
    lines[causal] = lines[causal].replace("\tA\tG", "\tA\tT")
    (tmp_path / "g.bim").write_text("\n".join(lines) + "\n")
    frame = Bundle(study[0] / "gwas.sumstats").linear_frame("a").rename(columns={"POS": "BP"})
    frame.loc[causal, ["A1", "A2"]] = frame.loc[causal, ["A1", "A2"]].replace("G", "T")
    frame.to_csv(tmp_path / "a.txt", sep="\t", index=False)
    (tmp_path / "keep.txt").write_text("".join(f"fp{i} p{i}\n" for i in range(3000)))
    assert summit("local", "matrix", "--geno", tmp_path / "g", "--regions", study[0] / "regions.txt", "--keep", tmp_path / "keep.txt",
                  "--out", tmp_path / "other", "--quiet") == 0
    tokens = ("local", "fit", "--ld", tmp_path / "other", "--sumstats", tmp_path / "a.txt", "--quiet", "--out")
    assert summit(*tokens, tmp_path / "o") == 2
    assert "--reference-ld" in capsys.readouterr().err
    found = {}
    for out, more in (("left", ()), ("kept", ("--keep-ambiguous",))):
        assert summit(*tokens, tmp_path / out, "--reference-ld", *more) == 0
        found[out] = pd.read_csv(tmp_path / f"{out}.local_h2.tsv", sep="\t").H2[SHARED]
        assert json.loads((tmp_path / f"{out}.local.json").read_text())["traits"][0]["ambiguous_left_out"] == (out == "left")
    truth = study[1][SHARED, 0, 0]
    assert found["left"] < 0.9 * found["kept"] and found["kept"] == pytest.approx(truth, rel=0.2)


def test_a_trait_with_missing_values_uses_the_same_reference(study, result, tmp_path):
    pheno = pd.read_csv(study[0] / "pheno.tsv", sep="\t")
    pheno.loc[np.random.default_rng(4).random(len(pheno)) < 0.1, "a"] = np.nan
    pheno.to_csv(tmp_path / "pheno.tsv", sep="\t", index=False)
    assert summit("sumstats", "--geno", study[0] / "g", "--pheno", tmp_path / "pheno.tsv", "--out", tmp_path / "gwas", "--quiet") == 0
    assert summit("fit", "local", "--ld", study[0] / "ld", "--sumstats", tmp_path / "gwas.sumstats", "--out", tmp_path / "x", "--quiet") == 0
    h2 = pd.read_csv(tmp_path / "x.local_h2.tsv", sep="\t")
    a, whole = h2[h2.TRAIT == "a"], result[1][result[1].TRAIT == "a"]
    assert (np.abs(a.H2.to_numpy() - whole.H2.to_numpy()) < 2.0 * a.SE.to_numpy() + 2e-3).all()


def test_correlation_intervals_cover():
    rng = np.random.default_rng(3)
    V = np.array([[100.0, 5.0, 30.0], [5.0, 80.0, 25.0], [30.0, 25.0, 40.0]])
    truth = np.array([60.0, 50.0, 0.6 * np.sqrt(3000.0)])
    draws = truth + rng.standard_normal((400, 3)) @ np.linalg.cholesky(V).T
    estimate, low, high = estimates.correlation(*draws.T, np.repeat(V[None], 400, 0))
    covered = np.isnan(estimate) | ((low <= 0.6) & (high >= 0.6))
    assert 0.90 < covered.mean() < 0.99
    assert np.nanmax(np.abs(np.r_[low, high])) <= 1.0
    nothing = estimates.correlation(np.array([5.0]), np.array([4.0]), np.array([3.0]), V[None])
    assert np.isnan(nothing).all()


def test_a_signal_in_ld_with_several_regions_counts_once(tmp_path):
    """Cuts inside a block of strong LD: every region of it sees the signal, and the rounds must not build it up."""
    rng = np.random.default_rng(8)
    sizes = [50] * 8 + [12, 12, 12, 12] + [50] * 8
    G = np.zeros((PEOPLE, sum(sizes)))
    for _ in range(2):
        x = rng.standard_normal(PEOPLE)
        for j in range(G.shape[1]):
            r = 0.998 if 400 <= j < 448 else 0.9
            x = r * x + np.sqrt(1 - r * r) * rng.standard_normal(PEOPLE)
            G[:, j] += x > 0.3
    effect = 0.35 * (G[:, 424] - G[:, 424].mean()) / G[:, 424].std()
    y = effect + rng.standard_normal(PEOPLE)
    write_bed(tmp_path / "g", G, chrom=np.ones(G.shape[1], int), pos=1000 * (1 + np.arange(G.shape[1])))
    pd.DataFrame({"FID": [f"fp{i}" for i in range(PEOPLE)], "IID": [f"p{i}" for i in range(PEOPLE)], "a": y,
                  "b": rng.standard_normal(PEOPLE)}).to_csv(tmp_path / "pheno.tsv", sep="\t", index=False)
    stop = 1000 * np.cumsum(sizes)
    pd.DataFrame({"CHR": 1, "START": np.r_[0, stop[:-1]] + 1, "END": stop}).to_csv(tmp_path / "regions.txt", sep="\t", index=False)
    assert summit("sumstats", "--geno", tmp_path / "g", "--pheno", tmp_path / "pheno.tsv", "--out", tmp_path / "gwas", "--quiet") == 0
    assert summit("ldmatrix", "local", "--geno", tmp_path / "g", "--regions", tmp_path / "regions.txt", "--out", tmp_path / "ld", "--quiet") == 0
    assert len(reference.Reference(tmp_path / "ld").after(8)) >= 3
    _, h2, _ = fit(tmp_path, tmp_path / "x")
    block = h2[(h2.TRAIT == "a") & h2.REGION.isin([9, 10, 11, 12])]
    assert abs(block.STRONG.sum() - effect.var() / y.var()) < 0.03 and block.SIGNALS.sum() < 2.5

    # LD that cannot be that of one set of people: the regions next to each other share the signal, and the others do not
    for k in range(8, 11):
        file = reference.region_file(reference.directory(tmp_path / "ld"), k)
        with np.load(file) as stored:
            kept = {name: stored[name] for name in stored.files if name in ("after-1",) or "-" not in name}
        np.savez(file, **kept)
    _, wrong, _ = fit(tmp_path, tmp_path / "wrong")
    far = ~wrong.REGION.isin(range(8, 14))
    assert wrong.H2.max() < 1.5 * h2.H2.max() and np.allclose(wrong.H2[far], h2.H2[far], atol=0.003)
    assert "does not fit the LD within them" in open(tmp_path / "wrong.local.log").read()


@pytest.mark.skipif("cuda" not in os.environ.get("SUMMIT_TEST_DEVICE", ""), reason="needs SUMMIT_TEST_DEVICE=cuda")
def test_a_gpu_gives_the_same_tables(study, result, tmp_path):
    path = study[0]
    device = os.environ["SUMMIT_TEST_DEVICE"].split("+")[0]
    assert summit("ldmatrix", "local", "--geno", path / "g", "--regions", path / "regions.txt", "--out", tmp_path / "ld", "--device", device,
                  "--quiet") == 0
    one, two = reference.Reference(path / "ld"), reference.Reference(tmp_path / "ld")
    for k in range(REGIONS):
        a, b = one.region(k), two.region(k)
        np.testing.assert_allclose(a.values, b.values, rtol=1e-4)
        np.testing.assert_allclose((a.vectors * a.values) @ a.vectors.T, (b.vectors * b.values) @ b.vectors.T, atol=1e-4)
    rg, h2, _ = fit(path, tmp_path / "x", "--device", device)
    np.testing.assert_allclose(rg.COV, result[0].COV, atol=1e-5)
    np.testing.assert_allclose(h2.H2, result[1].H2, atol=1e-5)
    np.testing.assert_allclose(rg.P, result[0].P, rtol=0.02, atol=1e-6)


def test_covariates_that_explain_genotypes(tmp_path, capsys):
    """People of varying ancestry and traits that follow it. The estimates are those of the genotypes and traits less the covariates, and
    statistics and LD with different covariates give a warning."""
    rng, n, regions, size = np.random.default_rng(8), 4000, 24, 40
    ancestry, G = rng.beta(1.2, 1.2, n), np.zeros((n, regions * size))
    apart = rng.normal(0, 1.0, G.shape[1])
    for _ in range(2):
        x = np.zeros(n)
        for j in range(G.shape[1]):
            if j % size == 0:                        # the ancestry of a haplotype changes between regions, as the covariates cannot tell
                side = np.where(rng.random(n) < ancestry, 0.5, -0.5)
            x = (0.85 * x if j % size else 0.0 * x) + (0.527 if j % size else 1.0) * rng.standard_normal(n)
            G[:, j] += x > 0.4 + apart[j] * side
    X = (G - G.mean(0)) / G.std(0)
    effects = np.zeros((G.shape[1], 2))
    for r in range(regions):
        effects[r * size + rng.integers(size)] = np.array([0.16, 0.13]) * rng.choice([-1, 1])
    noise = rng.standard_normal((n, 2)) @ np.linalg.cholesky(np.array([[1, 0.4], [0.4, 1]])).T
    Y = X @ effects + noise + np.outer(ancestry, [2.0, -2.0])
    design = np.column_stack([np.ones(n), ancestry])
    less = lambda a: a - design @ np.linalg.lstsq(design, a, rcond=None)[0]
    sd = less(Y).std(0)
    parts = [less(X[:, r * size: (r + 1) * size] @ effects[r * size: (r + 1) * size]) / sd for r in range(regions)]
    truth = np.array([q.T @ q / n for q in parts])
    assert 1 - (less(X) ** 2).mean() > 0.03          # of the variance of the genotypes, more than PCs explain in one population
    write_bed(tmp_path / "g", G, chrom=np.ones(G.shape[1], int), pos=1000 * (1 + np.arange(G.shape[1])))
    ids = {"FID": [f"fp{i}" for i in range(n)], "IID": [f"p{i}" for i in range(n)]}
    pd.DataFrame({**ids, "a": Y[:, 0], "b": Y[:, 1]}).to_csv(tmp_path / "pheno.tsv", sep="\t", index=False)
    pd.DataFrame({**ids, "ancestry": ancestry}).to_csv(tmp_path / "covar.tsv", sep="\t", index=False)
    pd.DataFrame({"CHR": 1, "START": 1000 * (size * np.arange(regions) + 1), "END": 1000 * size * np.arange(1, regions + 1)}).to_csv(
        tmp_path / "regions.txt", sep="\t", index=False)
    assert summit("sumstats", "--geno", tmp_path / "g", "--pheno", tmp_path / "pheno.tsv", "--covar", tmp_path / "covar.tsv", "--out",
                  tmp_path / "gwas", "--quiet") == 0
    for name, more in (("ld", ("--covar", tmp_path / "covar.tsv")), ("bare", ())):
        assert summit("ldmatrix", "local", "--geno", tmp_path / "g", "--regions", tmp_path / "regions.txt", "--out", tmp_path / name,
                      "--quiet", *more) == 0
    rg, h2, _ = fit(tmp_path, tmp_path / "x")
    assert "adjusted for" not in capsys.readouterr().err
    # the association statistics by hand: those of the partial correlations, with the covariate and the intercept taken off the sample size
    gwas = {k: np.load(tmp_path / "gwas.sumstats" / f"{k}.npy").astype(float) for k in ("beta", "se")}
    r = (less(X) / less(X).std(0)).T @ (less(Y) / sd) / n
    t_of = np.sqrt(n - 3) * r / np.sqrt(1 - r ** 2)
    given = (gwas["beta"] / gwas["se"]).T
    assert np.allclose(given * np.sign((given * t_of).sum(1, keepdims=True)), t_of, rtol=1e-3, atol=1e-3)
    # and the estimates within their errors, over all regions and one by one
    for value, error, true in [(rg.COV, rg.SE, truth[:, 0, 1])] + [(h2[h2.TRAIT == name].H2, h2[h2.TRAIT == name].SE, truth[:, t, t])
                                                                   for t, name in enumerate("ab")]:
        z = (value.to_numpy() - true) / error.to_numpy()
        assert abs(value.sum() - true.sum()) < 3 * np.sqrt((error ** 2).sum()) and z.std() < 1.5
    assert summit("fit", "local", "--ld", tmp_path / "bare", "--sumstats", tmp_path / "gwas.sumstats", "--out", tmp_path / "y") == 0
    text = "".join(capsys.readouterr())
    assert "adjusted for 1 covariate(s) and the LD for 0" in text


@pytest.mark.parametrize("option", [(), ("--fitted-noise",), ("--reference-ld",)])
def test_the_noise_variance_of_the_estimates(study, tmp_path, option):
    """Statistics with a noise variance of 1.3: the estimates use 1, or what was learned. Only the latter gives a trait without heritability none."""
    from summit.gwas.bundle import Bundle
    frame = Bundle(study[0] / "gwas.sumstats").linear_frame("c").rename(columns={"POS": "BP"})
    frame[["BETA", "Z"]] *= 1.3 ** 0.5
    frame.to_csv(tmp_path / "c.txt", sep="\t", index=False)
    assert summit("fit", "local", "--ld", study[0] / "ld", "--sumstats", tmp_path / "c.txt", "--out", tmp_path / "x", "--quiet", *option) == 0
    h2, record = pd.read_csv(tmp_path / "x.local_h2.tsv", sep="\t"), json.loads((tmp_path / "x.local.json").read_text())
    directions, used, learned = h2.DIRECTIONS.sum(), record["noise_variance_used"][0], record["noise"][0][0]
    assert used == (max(learned, 1.0) if option else 1.0) and learned > 1.1
    at_one = h2.H2.sum() + directions * (used - 1.0) / (PEOPLE - 1)
    assert at_one == pytest.approx(0.3 * directions / PEOPLE, abs=5 * np.sqrt(2 * directions) / PEOPLE)


def test_effects_given_for_the_other_allele_are_noticed(study, tmp_path, capsys):
    """A table with the wrong sign at 7% of the variants. Without a word in the log its estimates would look like results."""
    from summit.gwas.bundle import Bundle
    frame = Bundle(study[0] / "gwas.sumstats").linear_frame("c").rename(columns={"POS": "BP"})
    for name in ("right", "wrong"):
        if name == "wrong":
            turned = np.random.default_rng(2).choice(len(frame), round(0.07 * len(frame)), replace=False)
            frame.loc[frame.index[turned], ["BETA", "Z"]] *= -1
        frame.to_csv(tmp_path / f"{name}.txt", sep="\t", index=False)
        capsys.readouterr()
        assert summit("fit", "local", "--ld", study[0] / "ld", "--sumstats", tmp_path / f"{name}.txt", "--out", tmp_path / f"of_{name}") == 0
        text = "".join(capsys.readouterr())
        assert ("do not fit the LD" in text) == (name == "wrong") and ("a noise variance of" in text) == (name == "wrong")


def test_no_warning_for_a_trait_without_heritability_or_for_a_factor_gwas(monkeypatch):
    """The total of a trait without heritability is below zero half of the time, by more than the errors of its regions say, because all
    regions share the noise variance that was learned."""
    from types import SimpleNamespace as Of

    from summit.local import fit as local_fit
    said, log = [], Of(warn=lambda text: said.append(text))
    h2 = pd.DataFrame(dict(TRAIT="t", DIRECTIONS=100, H2=-1e-5, SE=2e-5), index=range(100))
    found = Of(traits=["t"], power=np.full((100, 1), 1e4))
    # the error of the total: 5e-4 or 1e-5 times the directions / power where the noise was learned, and nothing where it is 1
    for shared, assumed, warned in ((5e-4 ** 2, 1.01, False), (1e-5 ** 2, 1.01, True), (5e-4 ** 2, 1.0, True)):
        said.clear()
        local_fit.statistics_that_do_not_fit(found, Of(noise=np.full((1, 1), assumed), noise_variance=np.full((1, 1), shared), assumed=np.array([assumed])),
                                             h2, list(range(100)), log)
        assert bool(said) == warned
    said.clear()
    reference = Of(manifest=dict(covariates=["AGE", "PC1"]))
    for made, warned in ((dict(covariates=["pc_1", "age"]), False), (dict(covariates=[]), True), (dict(covariates=[], keywords=["factor"]), False)):
        said.clear()
        monkeypatch.setattr(local_fit, "Bundle", lambda prefix: Of(manifest=made))
        monkeypatch.setattr(local_fit, "parse_trait_spec", lambda source: (source, "t"))
        local_fit.same_covariates(reference, {"t": "x.sumstats"}, log)
        assert bool(said) == warned
