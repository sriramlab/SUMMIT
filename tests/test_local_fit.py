"""summit fit local from genotypes to tables."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from gwas_helpers import write_bed
from summit.local import estimates, reference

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
    first_time, there, _ = work._filled(2, region)               # the expectation has less noise, mostly where the eigenvalues are small
    variance = np.square(work._directions(region, first_time)[:, known]).mean(axis=1)
    np.testing.assert_allclose(variance, there[:, 0], atol=0.25)
    assert variance[-20:].mean() < 0.85
    work.fill_in(noise, [2])
    after = work._statistics(2)
    stay = np.isfinite(given)
    assert np.isfinite(after).all() and np.array_equal(after[stay], given[stay])
    u = work._directions(region, after)
    assert not u[:, 7].any()
    np.testing.assert_allclose(np.square(u[:, known]).mean(axis=1), 1.0, atol=0.25)
    assert np.square(u[-20:, known]).mean() == pytest.approx(1.0, abs=0.03)
    assert (u[:, 8::2] * u[:, 9::2]).mean() == pytest.approx(0.6, abs=0.03)


def test_the_outputs_can_be_described_and_checked(study, tmp_path, capsys):
    fit(study[0], tmp_path / "d")
    assert summit("report", tmp_path / "d.local.json") == 0
    text = capsys.readouterr().out
    assert "in 16 regions" in text and "a, b: genetic correlation over all regions" in text
    assert summit("report", study[0] / "ld") == 0 and "LD of 16 regions, 4000 people" in capsys.readouterr().out
    assert summit("report", study[0] / "ld", "--release-check") == 0 and summit("report", tmp_path / "d.local.json", "--release-check") == 0


def test_ld_of_other_people_needs_a_word(study, tmp_path, capsys):
    (tmp_path / "keep.txt").write_text("".join(f"fp{i} p{i}\n" for i in range(3000)))
    assert summit("local", "matrix", "--geno", study[0] / "g", "--regions", study[0] / "regions.txt", "--keep", tmp_path / "keep.txt",
                  "--out", tmp_path / "other", "--quiet") == 0
    tokens = ("local", "fit", "--ld", tmp_path / "other", "--sumstats", study[0] / "gwas.sumstats", "--out", tmp_path / "o", "--quiet")
    assert summit(*tokens) == 2
    assert "--reference-ld" in capsys.readouterr().err
    assert summit(*tokens, "--reference-ld") == 0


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
    assert np.nanmax(np.abs(np.r_[low, high, estimate])) <= 1.0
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
