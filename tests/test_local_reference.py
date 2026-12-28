"""The regional LD reference (summit ldmatrix local) against dense arithmetic."""
import os

import numpy as np
import pandas as pd
import pytest

from gwas_helpers import write_bed
from summit.local import partition, reference


def genotypes(seed=1, n=700, p=400, link=100, chromosomes=(260, 140), missing=0.01):
    """Counts with LD that is weak every `link` variants, and a second chromosome without LD to the first."""
    rng = np.random.default_rng(seed)
    G = np.zeros((n, p))
    for _ in range(2):
        x, start = rng.standard_normal(n), chromosomes[0]
        for j in range(p):
            r = 0.0 if j == start else 0.1 if j % link == 0 else 0.93
            x = r * x + np.sqrt(1.0 - r * r) * rng.standard_normal(n)
            G[:, j] += x > rng.normal(0.0, 0.5)
    G[rng.random(G.shape) < missing] = np.nan
    chromosome = np.repeat([1, 2], chromosomes)
    position = np.concatenate([1000 + 5000 * np.arange(k) for k in chromosomes])
    return G, chromosome, position


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    path = tmp_path_factory.mktemp("local")
    G, chromosome, position = genotypes()
    write_bed(path / "g", G, chrom=chromosome, pos=position)
    rng = np.random.default_rng(2)
    covar = rng.standard_normal((len(G), 2)) + 0.3 * np.nan_to_num(G[:, :2])
    pd.DataFrame({"FID": [f"fp{i}" for i in range(len(G))], "IID": [f"p{i}" for i in range(len(G))], "a": covar[:, 0],
                  "b": covar[:, 1]}).to_csv(path / "covar.tsv", sep="\t", index=False)
    pd.DataFrame({"CHR": [1, 1, 1, 2], "START": [1, 400_001, 900_001, 1], "END": [400_000, 900_000, 2_000_000, 2_000_000]}).to_csv(
        path / "regions.txt", sep="\t", index=False)
    X = np.where(np.isfinite(G), G, np.nanmean(G, axis=0))
    design = np.column_stack([np.ones(len(G)), covar])
    X = X - design @ np.linalg.lstsq(design, X, rcond=None)[0]
    X /= np.linalg.norm(X, axis=0)
    return path, X, chromosome, position


def summit(*tokens) -> int:
    from summit.entrypoint import main
    return main([str(token) for token in tokens])


def build(path, out, *more) -> int:
    return summit("local", "matrix", "--geno", path / "g", "--covar", path / "covar.tsv", "--out", out, "--quiet", *more)


def test_the_reference_is_the_dense_one(cohort, tmp_path):
    path, X, chromosome, position = cohort
    assert build(path, tmp_path / "r", "--regions", path / "regions.txt") == 0
    found = reference.Reference(tmp_path / "r")
    assert len(found) == 4 and found.people == len(X)
    members = [np.flatnonzero((chromosome == 1) & (position <= 400_000)),
               np.flatnonzero((chromosome == 1) & (position > 400_000) & (position <= 900_000)),
               np.flatnonzero((chromosome == 1) & (position > 900_000)), np.flatnonzero(chromosome == 2)]
    R = X.T @ X
    for k, here in enumerate(members):
        region, own = found.region(k), R[np.ix_(here, here)]
        assert found.variants(k).SNP.tolist() == [f"v{j}" for j in here]
        np.testing.assert_allclose(region.matrix(), own, atol=2e-5)
        values, vectors = np.linalg.eigh(own)
        kept = values >= reference.MIN_VALUE
        np.testing.assert_allclose(region.values, values[kept][::-1], rtol=1e-5)
        np.testing.assert_allclose((region.vectors * region.values) @ region.vectors.T, (vectors[:, kept] * values[kept]) @ vectors[:, kept].T,
                                   atol=1e-5)
        near = np.concatenate([members[j] for j in (k - 1, k + 1) if 0 <= j < 3 and k < 3] or [np.empty(0, int)])
        np.testing.assert_allclose(region.outside, np.square(R[np.ix_(near, here)] @ region.vectors).sum(axis=0) / region.values, atol=1e-4)
        assert list(found.after(k)) == ([] if k in (2, 3) else [k + 1])
        for n in found.after(k):
            np.testing.assert_allclose(found.across(k, n), R[np.ix_(here, members[n])], atol=2e-5)


def test_parts_and_a_stopped_run_give_the_same_files(cohort, tmp_path):
    path = cohort[0]
    assert build(path, tmp_path / "whole", "--regions", path / "regions.txt") == 0
    for k in (2, 1, 3):
        assert build(path, tmp_path / "parts", "--regions", path / "regions.txt", "--part", f"{k}/3") == 0
    missing = reference.region_file(reference.directory(tmp_path / "parts"), 1)
    os.remove(missing)
    with pytest.raises(reference.ReferenceError, match="1 of 4 regions are missing"):
        reference.Reference(tmp_path / "parts")
    assert build(path, tmp_path / "parts", "--regions", path / "regions.txt") == 0
    for k in range(4):
        with np.load(reference.region_file(reference.directory(tmp_path / "whole"), k)) as a, \
                np.load(reference.region_file(reference.directory(tmp_path / "parts"), k)) as b:
            assert a.files == b.files
            for name in a.files:
                if name != "vectors":                        # whose signs are free
                    np.testing.assert_allclose(a[name], b[name], rtol=1e-6) if a[name].dtype.kind == "f" else np.testing.assert_array_equal(a[name], b[name])


def test_parts_through_the_command(cohort, tmp_path, capsys):
    path = cohort[0]
    tokens = ("ldmatrix", "local", "--geno", path / "g", "--covar", path / "covar.tsv", "--regions", path / "regions.txt", "--out",
              tmp_path / "r", "--quiet")
    assert summit(*tokens, "--part", "1/2") == 0 and summit(*tokens, "--merge") != 0
    assert summit(*tokens, "--part", "2/2") == 0 and summit(*tokens, "--merge") == 0
    assert "is complete: 4 regions" in capsys.readouterr().out


def test_other_data_do_not_go_into_the_same_reference(cohort, tmp_path, capsys):
    path = cohort[0]
    assert build(path, tmp_path / "r", "--regions", path / "regions.txt") == 0
    (tmp_path / "keep.txt").write_text("".join(f"fp{i} p{i}\n" for i in range(500)))
    assert build(path, tmp_path / "r", "--regions", path / "regions.txt", "--keep", tmp_path / "keep.txt") == 2
    assert "made with other people" in capsys.readouterr().err
    assert build(path, tmp_path / "s", "--part", "1/2") == 2
    assert "--regions-only" in capsys.readouterr().err


def test_cuts_fall_where_the_ld_is_weak(cohort, tmp_path):
    path, X, chromosome, position = cohort
    assert build(path, tmp_path / "cut", "--regions-only", "--region-size", "0.5") == 0
    table = pd.read_csv(reference.directory(tmp_path / "cut") / "regions.tsv", sep="\t")
    first = table[table.CHR == 1].START.tolist()
    assert first == [1000, 1000 + 5000 * 100, 1000 + 5000 * 200]     # the weak links of the first chromosome
    assert build(path, tmp_path / "cut", "--regions", reference.directory(tmp_path / "cut") / "regions.tsv") == 0
    assert len(reference.Reference(tmp_path / "cut")) == len(table)


def test_ld_across_a_cut_is_the_sum_of_squares(cohort):
    path, X, chromosome, position = cohort
    from summit.core.cohort import read_cohort
    from summit.finemap.matrix import RegionReader
    data = read_cohort(str(path / "g"), None, covar=str(path / "covar.tsv"))
    here = np.flatnonzero(chromosome == 1)
    with RegionReader(data) as reader:
        crossing = partition.across(reader, here, position[here], width=64, span=300_000)
        found = reader.load(here)
    R = X[:, here].T @ X[:, here]
    square = np.square(R)
    far = (np.abs(position[here][:, None] - position[here]) > 300_000) & ~partition.linked(R, found, found, len(X))
    square -= (1.0 - square) / (len(X) - 4)
    square[far] = 0.0
    dense = np.array([square[:s, s:].sum() for s in range(here.size)])
    np.testing.assert_allclose(crossing, np.maximum(dense, 0.0), atol=1e-3)


def test_every_variant_has_one_region():
    bim = pd.DataFrame({"CHR": ["1"] * 6 + ["3"], "POS": [5, 10, 14, 17, 20, 99, 7]})
    table = pd.DataFrame({"CHR": ["1", "1"], "START": [8, 20], "END": [12, 30], "REGION": ["a", "b"]})
    assert reference.assign(bim, table).tolist() == [0, 0, 0, 1, 1, 1, -1]


def test_a_region_goes_across_a_gap_without_variants():
    bp = np.r_[np.arange(300), 5000 + np.arange(300)] * 10_000        # 3 Mb of variants, 47 Mb without, 3 Mb of variants
    crossing = np.full(600, 1.0)
    crossing[250:351] = 40.0                                          # LD that reaches over the gap
    first = partition.cut(bp, crossing, 1_000_000)
    assert not ((first >= 250) & (first <= 350)).any() and first.size >= 4


def test_ld_that_reaches_further_than_the_next_region_is_kept(tmp_path):
    rng = np.random.default_rng(4)
    n, shared = 600, rng.standard_normal((600, 2))
    G = np.zeros((n, 160))
    for j in range(160):
        load = 0.9 if 30 <= j < 110 else 0.0         # regions of 40 variants; the second lies inside this block
        G[:, j] = (load * shared + np.sqrt(1 - load ** 2) * rng.standard_normal((n, 2)) > 0).sum(axis=1)
    write_bed(tmp_path / "g", G, chrom=np.ones(160, int), pos=1000 * np.arange(1, 161))
    pd.DataFrame({"CHR": 1, "START": 1000 * (40 * np.arange(4) + 1), "END": 40_000 * np.arange(1, 5)}).to_csv(
        tmp_path / "regions.txt", sep="\t", index=False)
    assert summit("local", "matrix", "--geno", tmp_path / "g", "--regions", tmp_path / "regions.txt", "--out", tmp_path / "r", "--quiet") == 0
    found = reference.Reference(tmp_path / "r")
    assert [list(found.after(k)) for k in range(4)] == [[1, 2], [2], [3], []]
    R = np.corrcoef(G, rowvar=False)
    across = np.zeros((40, 40))
    across[30:, :30] = R[30:40, 80:110]              # beyond the next region, only the variants that have LD there
    np.testing.assert_allclose(found.across(0, 2), across, atol=2e-5)
    region = found.region(2)
    near = np.vstack([across, R[40:80, 80:120], R[120:160, 80:120]])
    np.testing.assert_allclose(region.outside, np.square(near @ region.vectors).sum(axis=0) / region.values, rtol=1e-4)


def test_rare_variants_that_share_a_few_people_by_chance_do_not_link_regions(tmp_path):
    rng = np.random.default_rng(6)
    n, G = 4000, np.zeros((4000, 900))
    for j in range(900):                             # three regions of 300 independent variants with about 20 carriers
        G[rng.choice(n, 20, replace=False), j] = 1
    R = np.corrcoef(G, rowvar=False)
    assert np.square(R[:300, 600:]).max() > 0.01
    regions = pd.DataFrame({"CHR": 1, "START": 1000 * (300 * np.arange(3) + 1), "END": 300_000 * np.arange(1, 4)})
    regions.to_csv(tmp_path / "regions.txt", sep="\t", index=False)

    def after(name):
        write_bed(tmp_path / name, G, chrom=np.ones(900, int), pos=1000 * np.arange(1, 901))
        assert summit("local", "matrix", "--geno", tmp_path / name, "--regions", tmp_path / "regions.txt", "--out", tmp_path / name, "--quiet") == 0
        return reference.Reference(tmp_path / name)
    assert [list(after("a").after(k)) for k in range(3)] == [[1], [2], []]
    G[:, 700] = G[:, 100]                            # a haplotype that most of the carriers of both share
    G[np.flatnonzero(G[:, 700])[:5], 700] = 0
    found = after("b")
    assert [list(found.after(k)) for k in range(3)] == [[1, 2], [2], []]
    across = found.across(0, 2)
    assert (across != 0).sum() == 1 and across[100, 100] == pytest.approx(np.corrcoef(G[:, 100], G[:, 700])[0, 1], abs=1e-4)


def test_ld_that_skips_a_region_is_kept(tmp_path):
    rng = np.random.default_rng(7)
    G = rng.binomial(2, 0.4, (800, 250)).astype(float)
    for region in (1, 4):                            # copies of a variant of the first of six regions, and one far away
        G[:, 40 * region + 20] = G[:, 10]
    G[:, 245] = G[:, 10]
    pos = 1000 * np.arange(1, 251) + np.where(np.arange(250) < 240, 0, reference.REACH)
    write_bed(tmp_path / "g", G, chrom=np.ones(250, int), pos=pos)
    first = np.append(40 * np.arange(6), 240)
    pd.DataFrame({"CHR": 1, "START": pos[first], "END": pos[np.append(first[1:], 250) - 1]}).to_csv(tmp_path / "regions.txt", sep="\t", index=False)
    common = ("--geno", tmp_path / "g", "--regions", tmp_path / "regions.txt", "--quiet", "--out")
    assert summit("local", "matrix", *common, tmp_path / "r") == 0
    found = reference.Reference(tmp_path / "r")
    assert [found.after(k) for k in range(7)] == [[1, 4], [2, 4], [3], [4], [5, 6], [6], []]
    across = np.zeros((40, 40))
    across[10, 20] = 1.0
    np.testing.assert_allclose(found.across(0, 4), across, atol=1e-6)
    for part in (3, 1, 2):                           # what is written of a region does not depend on where a run starts
        assert summit("local", "matrix", *common, tmp_path / "p", "--part", f"{part}/3") == 0
    for k in range(7):
        one, two = (np.load(reference.region_file(reference.directory(tmp_path / name), k)) for name in "rp")
        assert set(one.files) == set(two.files) and all(np.array_equal(one[name], two[name]) for name in one.files)


@pytest.mark.parametrize("people", [2000, 500])
def test_the_ld_of_the_population_in_the_directions_of_a_panel(people):
    """150 variants with 300 around them, in panels drawn from a known population."""
    rng = np.random.default_rng(8)
    place = np.cumsum(np.where(rng.random(450) < 0.4, 3.0, 0.02))            # many small groups of variants in strong LD
    R = np.exp(-np.abs(place[:, None] - place[None]))
    root, here, there = np.linalg.cholesky(R), np.arange(150, 300), np.r_[:150, 300:450]
    rows = []
    for _ in range(20):
        X = rng.standard_normal((people, 450)) @ root.T
        X = (X - X.mean(axis=0)) / X.std(axis=0)
        values, vectors, small = reference.decompose(X[:, here].T @ X[:, here] / people)
        assert values.sum() + small.sum() == pytest.approx(150.0)
        outside = np.square(X[:, there].T @ (X[:, here] @ vectors) / people).sum(axis=0) / values
        got, around = reference.population(values, small, outside, 300, people)
        inside = R[np.ix_(here, here)] @ vectors
        true = (vectors * inside).sum(axis=0)
        beyond = np.square(R[np.ix_(there, here)] @ vectors).sum(axis=0) / true + np.square(inside).sum(axis=0) / true - true
        rows.append(np.c_[values, true / values, got / values, outside, beyond, around])
    rows = np.concatenate(rows)
    kind, off = np.digitize(rows[:, 0], [0.3, 1.0, 4.0]), 0.0
    for k in range(4):
        _, true, got, panel, beyond, around = rows[kind == k].mean(axis=0)
        off += abs(true - 1.0)
        assert got == pytest.approx(true, abs=0.03) and around == pytest.approx(beyond, abs=0.05 + 0.1 * (panel - beyond))
    assert off > 150.0 / people                                               # what the panel says by itself is not right,
    assert (rows[:, 3] - rows[:, 4]).mean() > 0.5 * 150 / people              # and too much here
    many = reference.population(values, small, outside, 300, 10 ** 9)
    np.testing.assert_allclose(many, (values, outside), rtol=1e-4, atol=1e-4)
