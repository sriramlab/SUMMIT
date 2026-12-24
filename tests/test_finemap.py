"""Fine-mapping: the LD matrix and statistics of a region, the fit, the genome-wide prior and the commands."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from gwas_helpers import write_bed
from summit.core.cohort import read_cohort
from summit.finemap import background, effects, matrix, prior, run, statistics

DEVICES = ["cpu"] + [d for d in os.environ.get("SUMMIT_TEST_DEVICE", "").split("+") if d]


def region_files(path, seed=3, n=900, p=60, causal=((7, 0.35), (41, -0.3)), missing=0.01):
    """Genotypes in LD, two traits and covariates; returns (prefix, dense genotype counts, traits, covariates)."""
    rng = np.random.default_rng(seed)
    haplotypes = np.zeros((2 * n, p))
    base = rng.standard_normal((2 * n, p))
    for j in range(p):                                          # an AR(1) Gaussian copula in blocks of 20
        rho = 0.0 if j % 20 == 0 else 0.9
        haplotypes[:, j] = rho * haplotypes[:, j - 1] + np.sqrt(1 - rho ** 2) * base[:, j] if j else base[:, j]
    frequency = np.where(rng.random(p) < 0.3, rng.uniform(0.02, 0.05, p), rng.uniform(0.1, 0.5, p))
    from scipy.stats import norm
    alleles = haplotypes < norm.ppf(frequency)
    X = (alleles[:n].astype(float) + alleles[n:])
    X[rng.random((n, p)) < np.where(rng.random(p) < 0.5, missing, 0.0)] = np.nan
    covariates = np.column_stack([rng.normal(50, 8, n), rng.random(n) < 0.5]).astype(float)
    filled = np.where(np.isfinite(X), X, np.nanmean(X, axis=0))
    y = filled[:, [j for j, _ in causal]] @ np.array([b for _, b in causal]) + 0.03 * covariates[:, 0] + rng.normal(size=n)
    Y = np.column_stack([y, rng.normal(size=n)])
    prefix = path / "region"
    write_bed(prefix, X, chrom=np.full(p, 6), pos=1000 * np.arange(1, p + 1))
    ids = [f"p{i}" for i in range(n)]
    people = pd.DataFrame({"FID": ["f" + i for i in ids], "IID": ids})
    people.assign(y=Y[:, 0], null=Y[:, 1]).to_csv(path / "pheno.tsv", sep="\t", index=False, float_format="%.17g")
    people.assign(age=covariates[:, 0], sex=covariates[:, 1]).to_csv(path / "covar.tsv", sep="\t", index=False,
                                                                     float_format="%.17g")
    return prefix, X, Y, covariates


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("width", [None, 17])
def test_region_matches_dense_arithmetic(tmp_path, device, width):
    prefix, X, Y, C = region_files(tmp_path)
    cohort = read_cohort(str(prefix), str(tmp_path / "pheno.tsv"), covar=str(tmp_path / "covar.tsv"))
    positions = np.r_[2:30, 35:60]
    ld = matrix.region_ld(cohort, positions, device=device, min_mac=40, width=width)
    X, n = X[:, positions], len(X)
    called = np.isfinite(X)
    counts = np.nansum(X, axis=0)
    mac = np.minimum(counts, 2 * called.sum(0) - counts)
    kept = mac >= 40
    assert 5 < kept.sum() < positions.size and ld.left_out[f"minor-allele count below 40"] == (~kept).sum()
    assert ld.variants.SNP.tolist() == [f"v{j}" for j in positions[kept]]
    G = np.where(called, X, np.nanmean(X, axis=0))[:, kept]
    Q = np.linalg.qr(np.column_stack([np.ones(n), C]))[0]
    G0, Y0 = G - Q @ (Q.T @ G), Y - Q @ (Q.T @ Y)
    np.testing.assert_allclose(ld.R, np.corrcoef(G0.T), atol=2e-6)
    assert np.array_equal(ld.R, ld.R.T) and np.all(np.diag(ld.R) == 1)
    np.testing.assert_allclose(ld.variants.LEFT, (G0 ** 2).sum(0) / ((G - G.mean(0)) ** 2).sum(0), rtol=1e-6)
    assert np.array_equal(ld.variants.MAC, mac[kept]) and np.array_equal(ld.variants.CALLED, called.sum(0)[kept])
    norm = (G0 ** 2).sum(0)
    for k, name in enumerate(("y", "null")):
        beta = G0.T @ Y0[:, k] / norm
        rss = (Y0[:, k] ** 2).sum() - beta ** 2 * norm
        se = np.sqrt(rss / (n - 4) / norm)
        table = ld.statistics[ld.statistics.TRAIT == name]
        np.testing.assert_allclose(table.BETA, beta, rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(table.SE, se, rtol=1e-7)
        np.testing.assert_allclose(table.Z, beta / se, rtol=1e-7, atol=1e-7)
    assert ld.people == n and ld.covariate_columns == 3


def genome(path, seed=11, n=3000, per_chromosome=700):
    """Three chromosomes in LD, an annotation with one enriched class, and a trait with many small effects and two large
    ones; returns the names of the two."""
    from scipy.stats import norm
    rng = np.random.default_rng(seed)
    p = 3 * per_chromosome
    normal = rng.standard_normal((2 * n, p))
    for j in range(1, p):
        if j % 25:
            normal[:, j] = 0.8 * normal[:, j - 1] + 0.6 * normal[:, j]
    frequency = rng.uniform(0.05, 0.5, p)
    alleles = normal < norm.ppf(frequency)
    X = alleles[:n].astype(float) + alleles[n:]
    chromosome = np.repeat([1, 2, 3], per_chromosome)
    position = np.tile(np.arange(1, per_chromosome + 1) * 2000, 3)
    write_bed(path / "all", X, chrom=chromosome, pos=position)
    special = rng.random(p) < 0.2
    G = (X - X.mean(0)) / X.std(0)
    effects = rng.normal(size=p) * np.sqrt(np.where(special, 0.3 / special.sum(), 0.1 / (~special).sum()))
    large = [per_chromosome + 212, per_chromosome + 437]
    effects[large] = [0.22, -0.2]
    y = G @ effects
    y = y + rng.normal(size=n) * np.sqrt(max(1.0 - y.var(), 0.2))
    ids = [f"p{i}" for i in range(n)]
    people = pd.DataFrame({"FID": ["f" + i for i in ids], "IID": ids})
    people.assign(y=y).to_csv(path / "pheno.tsv", sep="\t", index=False, float_format="%.17g")
    people.assign(age=rng.normal(size=n)).to_csv(path / "covar.tsv", sep="\t", index=False, float_format="%.17g")
    pd.DataFrame({"CHR": chromosome, "BP": position, "SNP": [f"v{j}" for j in range(p)], "CM": 0.0, "rest": 1 - special,
                  "special": special.astype(int)}).to_csv(path / "classes.annot", sep="\t", index=False)
    return [f"v{j}" for j in large]


def summit(*tokens):
    from summit.entrypoint import main
    assert main([str(token) for token in tokens]) in (0, None), tokens


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    path = tmp_path_factory.mktemp("genome")
    large = genome(path)
    data = ("--geno", path / "all", "--pheno", path / "pheno.tsv", "--covar", path / "covar.tsv", "--quiet")
    summit("sumstats", *data, "--out", path / "gwas")
    summit("ldscore", "--geno", path / "all", "--annot", path / "classes.annot", "--covar", path / "covar.tsv", "--out",
           path / "ld", "--quiet")
    summit("fit", "--sumstats", f"{path / 'gwas.sumstats'}:y", "--ldscores", path / "ld", "--annot", path / "classes.annot",
           "--njack", 30, "--write-jack", "--out", path / "h2", "--quiet")
    summit("ldmatrix", *data, "--region", "2:200000-1200000", "--out", path / "region")
    return path, large


# ----------------------------------------------------------------------------------------------------- the fit
def small_region(seed, n=4000, p=60, spread=6.0, causal=2, background=0.0):
    """(R, z): in-sample correlations of an AR(1) region and a trait with a few effects of size `spread` on the z scale."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    for j in range(1, p):
        X[:, j] = 0.85 * X[:, j - 1] + np.sqrt(1 - 0.85 ** 2) * X[:, j]
    X -= X.mean(0)
    X /= np.sqrt(np.square(X).mean(0))
    theta = rng.normal(size=p) * np.sqrt(background)
    theta[rng.choice(p, causal, replace=False)] = rng.normal(size=causal) * spread
    y = X @ (theta / np.sqrt(n))
    y = y + rng.normal(size=n) * np.sqrt(1.0 - np.mean(y * y))
    y -= y.mean()
    y /= np.sqrt(np.mean(y * y))
    return X.T @ X / n, X.T @ y / np.sqrt(n), n


def test_one_effect_is_the_exact_posterior():
    """Against the densities of z under each single variant, with the prior variance that maximizes their sum."""
    from scipy.optimize import minimize_scalar
    from scipy.stats import multivariate_normal as normal
    R, z, _ = small_region(1, causal=1)
    prior = np.random.default_rng(0).random(len(z))
    prior /= prior.sum()

    def log_terms(log_scale):
        return np.array([normal(np.zeros(len(z)), R + np.exp(log_scale) * np.outer(r, r)).logpdf(z) for r in R]) + np.log(prior)

    best = minimize_scalar(lambda v: -np.logaddexp.reduce(log_terms(v)), bounds=(0, 8), method="bounded",
                           options=dict(xatol=1e-4))
    found = effects.fit(R, z, prior * 7, effects=1)
    terms = log_terms(best.x)
    np.testing.assert_allclose(found.probability[0], np.exp(terms - np.logaddexp.reduce(terms)), atol=2e-4)
    assert found.log_bf[0] == pytest.approx(-best.fun - normal(np.zeros(len(z)), R).logpdf(z), abs=1e-4)
    assert abs(np.log(found.scale[0]) - best.x) < 0.05


def test_background_statistics_are_those_of_the_dense_model():
    from scipy.stats import multivariate_normal as normal
    R, z, n = small_region(2, p=40)
    shape, scale, noise = np.random.default_rng(3).random(40) + 0.1, 1.7, 0.9
    point = background._Point(R, z, shape, scale, noise, n, np)
    cover = noise * R + R @ np.diag(scale * shape) @ R
    theta = np.random.default_rng(4).normal(size=40)
    gain = normal(R @ theta, cover, allow_singular=True).logpdf(z) - normal(np.zeros(40), cover, allow_singular=True).logpdf(z)
    assert gain == pytest.approx(point.u @ theta - 0.5 * theta @ point.H @ theta, rel=1e-6)
    inverse = np.linalg.pinv(cover, rcond=1e-14)
    np.testing.assert_allclose(point.H, R @ inverse @ R, atol=1e-6)
    np.testing.assert_allclose(point.weighted, scale * shape @ point.H ** 2, rtol=1e-9)


def test_scale_and_noise_steps_follow_the_objective():
    R, z, n = small_region(5, background=0.2)
    shape, flat = np.full(len(z), 0.2), np.ones(len(z))

    def value(scale, noise):
        point = background._Point(R, z, shape, scale, noise, n, np)
        found = effects.fit(point.H, point.u, flat, tolerance=1e-9, max_sweeps=5000)
        return found.objective + point.constant, point, found

    _, point, found = value(1.3, 0.95)
    step, noise = point.search(z, found)
    h = 1e-3
    slope = (value(1.3 * np.exp(h), 0.95)[0] - value(1.3 * np.exp(-h), 0.95)[0]) / (2 * h)
    information = 0.5 * point.D @ point.weighted + 1 / background.LOG_SD ** 2
    assert step * information == pytest.approx(slope, abs=2e-3)
    slope = (value(1.3, 0.95 * np.exp(h))[0] - value(1.3, 0.95 * np.exp(-h))[0]) / (2 * h)
    assert 0.5 * n * (noise / 0.95 - 1) == pytest.approx(slope, abs=5e-2)


@pytest.mark.parametrize("device", DEVICES[1:])
def test_fit_on_the_gpu_is_that_on_the_cpu(device):
    R, z, n = small_region(6, p=300, background=0.1)
    R, shape, weights = R.astype(np.float32), np.full(300, 0.1), np.random.default_rng(1).random(300) + 0.1
    results = []
    for xp in (np, run.arrays(device, 300, True)):
        plain = effects.fit(xp.asarray(R), xp.asarray(z), weights, people=n, xp=xp)
        found = background.region(R, z, shape, weights, plain, people=n, compare=np.ones(300), xp=xp)
        results.append([effects._numbers(plain.inclusion()), effects._numbers(found.fit.inclusion()),
                        effects._numbers(found.other.inclusion()), found.scale, found.noise])
    for one, other in zip(*results):
        np.testing.assert_allclose(one, other, atol=1e-4)


def test_strong_statistics_keep_their_precision():
    """R is stored in single precision; at |z| of hundreds its products still have to be sums in double precision."""
    R, z, n = small_region(8, n=20000, spread=60.0, causal=4)
    stored = R.astype(np.float32)
    columns = np.random.default_rng(0).normal(size=(3, len(z))) * 1e5
    np.testing.assert_allclose(effects.product(stored, columns), columns @ stored.astype(np.float64), rtol=1e-12)
    exact, found = (effects.fit(H, z, np.ones(len(z)), people=n) for H in (stored.astype(np.float64), stored))
    np.testing.assert_allclose(found.inclusion(), exact.inclusion(), atol=1e-9)


def test_contradictions_are_found():
    R, z, _ = small_region(7)
    R = np.block([[R, R[:, :1]], [R[:1], np.ones((1, 1))]]).astype(np.float32)          # the first variant twice
    z = np.append(z, z[0]) + 10 * R[0]
    assert run.contradictions(R, z) == (0, 0.0)
    z[-1] *= -1
    count, largest = run.contradictions(R, z)
    assert count == 1 and largest == pytest.approx(abs(z[0]))


# ----------------------------------------------------------------------------------------- the prior and the commands
def test_prior_leaves_the_region_out_and_adds_up(fitted):
    path, _ = fitted
    table = pd.read_csv(path / "classes.annot", sep="\t")
    names = table.SNP.to_numpy()
    dump, annotation = str(path / "h2.y.jack"), str(path / "classes.annot")
    everything = prior.variant_prior(dump, annotation, names)
    assert everything.blocks == 30 and everything.mean_variance * len(names) == pytest.approx(everything.h2)
    here = prior.variant_prior(dump, annotation, np.append(names[800:810], "unheard"))
    assert here.blocks == 1 and here.unknown == 1 and here.enrichment[-1] == 1.0
    assert here.background[-1] == prior.FLOOR and np.array_equal(here.background[:-1], here.enrichment[:-1])
    from summit.inference.model_file import h2_model
    model = h2_model(dump)
    classes = table[["rest", "special"]].to_numpy(float)
    block = np.repeat(np.arange(30), 70)
    without = model.replicates[800 // 70][[model.index("sigma_g_0"), model.index("sigma_g_1")]]
    predicted = classes[800:810] @ (without / classes[block != 800 // 70].sum(0)) / (everything.h2 / len(names))
    assert np.array_equal(np.argsort(predicted, kind="stable"), np.argsort(here.enrichment[:-1], kind="stable"))
    for value, target in zip(here.enrichment[:-1], predicted):          # shrunk towards 1
        assert min(1, target) - 1e-9 <= value <= max(1, target) + 1e-9
    assert classes[800:810, 1].any() and here.enrichment[:-1].max() > 1.5
    with pytest.raises(prior.PriorError, match="2 SNP classes"):
        prior.variant_prior(dump, None, names)


def test_prior_finds_the_blocks_of_the_fit(fitted, tmp_path):
    """The fit's log lists where its blocks start, so that an annotation with more SNPs than the fit changes nothing."""
    from summit.inference.model_file import h2_block_starts
    path, _ = fitted
    table = pd.read_csv(path / "classes.annot", sep="\t")
    names, dump = table.SNP.to_numpy(), str(path / "h2.y.jack")
    assert h2_block_starts(dump) == list(names[::70])
    region = names[1400:1410]
    expected = prior.variant_prior(dump, str(path / "classes.annot"), region)
    more = pd.concat([table.iloc[:700], table.iloc[700:1400].assign(SNP=[f"extra{i}" for i in range(700)]), table.iloc[700:]])
    more.to_csv(tmp_path / "more.annot", sep="\t", index=False)
    found = prior.variant_prior(dump, str(tmp_path / "more.annot"), region)
    assert found.blocks == expected.blocks == 1 and found.mean_variance == expected.mean_variance
    np.testing.assert_allclose(found.enrichment, expected.enrichment, rtol=0.05)
    assert not np.allclose(found.enrichment, prior.variant_prior(dump, str(path / "classes.annot"), names).enrichment[1400:1410])


def test_a_joint_fit_that_explains_too_much_is_named(fitted):
    """A turned allele without a near-identical partner leaves no contradictory pair, and the effects around it explain
    far more together than any variant does alone."""
    from summit.finemap.statistics import Region
    R, z, n = small_region(9, n=3000, p=100, spread=5.0)
    lines = []
    log = type("Log", (), dict(info=lambda self, text: None, warn=lambda self, text: lines.append(text)))()
    p = len(z)
    variants = pd.DataFrame(dict(SNP=[f"v{i}" for i in range(p)], CHR=1, BP=np.arange(p) * 1000 + 1, COUNTED="A", OTHER="G",
                                 MAC=1000.0, CALLED=float(n)))
    region = Region("r", variants, R.astype(np.float32), dict(covariate_columns=1, people=n), True, None)
    turned = z.copy()
    turned[np.abs(z).argmax()] *= -1
    for statistics, expected in ((z, False), (turned, True)):
        lines.clear()
        run.finemap_trait(region, pd.DataFrame(dict(ROW=np.arange(p), Z=statistics, N=float(n))), "y", in_sample=True, log=log)
        assert any("turned allele" in line for line in lines) == expected


def read(prefix):
    return (pd.read_csv(f"{prefix}.pip.tsv", sep="\t"), pd.read_csv(f"{prefix}.credible_sets.tsv", sep="\t"),
            json.loads(open(f"{prefix}.finemap.json").read())["traits"])


@pytest.mark.parametrize("device", DEVICES)
def test_commands_find_the_planted_variants(fitted, device, tmp_path):
    path, large = fitted
    summit("finemap", "--ld", path / "region", "--prior", path / "h2.y.jack", "--annot", path / "classes.annot", "--device",
           device, "--out", tmp_path / "fm", "--quiet")
    pip, sets, (record,) = read(tmp_path / "fm")
    assert set(sets.LEAD) == set(large) and record["model"] == "several effects and a background"
    assert (pip.set_index("SNP").PIP[large] > 0.95).all() and pip.PIP.drop(pip.index[pip.SNP.isin(large)]).max() < 0.5
    assert record["people"] == 3000 and 0 < record["background_scale"] < 5 and record["prior"]["blocks_left_out"] >= 7
    truth = {"v912": 0.22, "v1137": -0.2}
    for name in large:
        row = pip.set_index("SNP").loc[name]
        assert row.EFFECT == pytest.approx(truth[name], abs=4 * row.EFFECT_SD)
        assert row.BETA / row.EFFECT == pytest.approx(row.BETA_SD / row.EFFECT_SD)


def test_given_statistics_agree_with_the_matrix_own(fitted, tmp_path):
    """The GWAS output, a text table with half of its alleles exchanged, and the statistics beside the matrix."""
    path, _ = fitted
    from summit.gwas.bundle import read_like_csv
    table = read_like_csv(f"{path / 'gwas.sumstats'}:y")
    odd = np.arange(len(table)) % 2 == 1
    table.loc[odd, ["A1", "A2"]] = table.loc[odd, ["A2", "A1"]].to_numpy()
    table.loc[odd, "BETA"] *= -1
    table.to_csv(tmp_path / "turned.tsv", sep="\t", index=False, float_format="%.10g")
    outputs = []
    for name, more in (("own", ()), ("bundle", ("--sumstats", path / "gwas.sumstats")),
                       ("text", ("--sumstats", tmp_path / "turned.tsv", "--trait", "y"))):
        summit("finemap", "--ld", path / "region", *more, "--out", tmp_path / name, "--quiet")
        outputs.append(read(tmp_path / name)[0])
    for other in outputs[1:]:
        np.testing.assert_allclose(other.PIP, outputs[0].PIP, atol=1e-3)
        np.testing.assert_allclose(other.BETA, outputs[0].BETA, atol=1e-4)


def test_other_people_need_to_be_declared(fitted, tmp_path, capsys):
    path, large = fitted
    from summit.entrypoint import main
    from summit.gwas.bundle import read_like_csv
    table = read_like_csv(f"{path / 'gwas.sumstats'}:y")
    table.assign(N=9000).to_csv(tmp_path / "other.tsv", sep="\t", index=False, float_format="%.10g")
    command = ["finemap", "--ld", str(path / "region"), "--sumstats", str(tmp_path / "other.tsv"), "--out",
               str(tmp_path / "x"), "--quiet"]
    assert main(command) == 2 and "--reference-ld" in capsys.readouterr().err
    assert not (tmp_path / "x.pip.tsv").exists()
    summit(*command, "--reference-ld")
    _, sets, (record,) = read(tmp_path / "x")
    assert 1.0 < record["residual_variance"] < 2.0 and set(large) <= set(sets.LEAD) and not record["in_sample"]


def test_a_matrix_too_imprecise_gives_one_effect(fitted, tmp_path):
    path, large = fitted
    region = statistics.read_region(str(path / "region"))
    region.info["people"] = 100                                         # as if from a panel of 100 people
    tables, _ = statistics.trait_tables(region)
    result = run.finemap_trait(region, tables["y"], "y", in_sample=False)
    assert result.record["model"] == "one effect" and "noise" in result.record["why_one_effect"]
    assert result.sets.LEAD.tolist() == [large[0]] and result.record["residual_variance"] == 1.0


def test_ldmatrix_shares_people_and_reports_cases(fitted, tmp_path):
    path, _ = fitted
    table = pd.read_csv(path / "pheno.tsv", sep="\t")
    rng = np.random.default_rng(0)
    table["ill"] = (table.y > table.y.quantile(0.98)).astype(int) + 1
    table["part"] = np.where(rng.random(len(table)) < 0.8, table.y, np.nan)
    table.to_csv(tmp_path / "three.tsv", sep="\t", index=False, na_rep="NA")
    summit("ldmatrix", "--geno", path / "all", "--pheno", tmp_path / "three.tsv", "--region", "2:200000-500000", "--out",
           tmp_path / "r", "--quiet")
    info = json.loads((tmp_path / "r.matrix.json").read_text())
    whole = table.part.notna()
    assert info["people"] == whole.sum() and info["traits"] == ["y", "ill", "part"]
    assert info["cases"] == {"ill": int((table.ill[whole] == 2).sum())} and info["content"] == "aggregate"
    assert "lack another trait" in (tmp_path / "r.log").read_text()
    summit("finemap", "--ld", tmp_path / "r", "--trait", "ill", "--out", tmp_path / "r", "--quiet")
    pip, _, (record,) = read(tmp_path / "r")
    variants = pd.read_csv(tmp_path / "r.snps.tsv", sep="\t")
    few = variants.MAC * info["cases"]["ill"] / info["people"] < 20
    assert pip.SNP.tolist() == variants.SNP.tolist() and pip.MAC.tolist() == variants.MAC.tolist()
    assert 0 < record["few_copies"] == few.sum() < len(variants) == record["variants"]
    for name in ("r.matrix.json", "r.finemap.json"):
        summit("report", tmp_path / name)


def test_every_variant_that_varies_is_kept(tmp_path, capsys):
    """One carrier is enough to stay, in the matrix and in the fit; the release check counts the rows that show few people."""
    from summit.entrypoint import main
    rng = np.random.default_rng(5)
    n = 1200
    X = rng.binomial(2, rng.uniform(0.1, 0.5, 30), (n, 30)).astype(float)
    X[:, 3], X[:, 4], X[:, 5] = 0, 2, 0
    X[0, 3] = X[[1, 2], 5] = 1                                       # one carrier, no variation, two carriers
    X[rng.random(n) < 0.3, 6] = np.nan                               # few calls
    ids = [f"p{i}" for i in range(n)]
    people = pd.DataFrame({"FID": ["f" + i for i in ids], "IID": ids})
    people.assign(y=0.3 * X[:, 10] + rng.normal(size=n)).to_csv(tmp_path / "pheno.tsv", sep="\t", index=False)
    write_bed(tmp_path / "all", X, chrom=np.full(30, 1), pos=1000 * np.arange(1, 31))
    data = ("--geno", tmp_path / "all", "--pheno", tmp_path / "pheno.tsv", "--region", "1:1-40000", "--quiet")
    summit("ldmatrix", *data, "--out", tmp_path / "r")
    info = json.loads((tmp_path / "r.matrix.json").read_text())
    variants = pd.read_csv(tmp_path / "r.snps.tsv", sep="\t")
    assert info["variants_left_out"] == {"no variation among these people": 1}
    assert variants.SNP.tolist() == [f"v{j}" for j in range(30) if j != 4] and variants.MAC[[3, 4]].tolist() == [1, 2]
    dense = np.where(np.isfinite(X), X, np.nanmean(X, axis=0))[:, [j for j in range(30) if j != 4]]
    np.testing.assert_allclose(np.load(tmp_path / "r.ld.npz")["R"], np.corrcoef(dense.T), atol=2e-6)
    summit("sumstats", *data[:4], "--out", tmp_path / "gwas", "--quiet")
    for name, more in (("own", ()), ("gwas", ("--sumstats", tmp_path / "gwas.sumstats"))):
        summit("finemap", "--ld", tmp_path / "r", *more, "--out", tmp_path / name, "--quiet")
        pip, sets, (record,) = read(tmp_path / name)
        assert len(pip) == 29 and sets.LEAD.tolist() == ["v10"] and record["few_copies"] == 2
        assert record["model"] == "several effects" and record["without_statistics"] == 0
    for name in ("r.matrix.json", "own.finemap.json"):
        capsys.readouterr()
        assert main(["report", str(tmp_path / name), "--release-check"]) == 1
        assert "minor-allele count from 1 to below 20: 2" in capsys.readouterr().out
    people.assign(FID="other", y=1.0).to_csv(tmp_path / "others.tsv", sep="\t", index=False)
    command = ["ldmatrix", *map(str, data[:2]), "--pheno", str(tmp_path / "others.tsv"), *map(str, data[4:])]
    assert main([*command, "--out", str(tmp_path / "none")]) == 2 and "by family and individual ID" in capsys.readouterr().err
    summit("ldmatrix", *data, "--min-mac", 20, "--out", tmp_path / "common")
    summit("report", tmp_path / "common.matrix.json", "--release-check")
    assert json.loads((tmp_path / "common.matrix.json").read_text())["variants_left_out"][
        "minor-allele count below 20"] == 2


def test_statistics_of_fewer_people_give_one_effect(fitted):
    """N below what the missing calls explain means other people; a variant without a statistic is reported."""
    path, large = fitted
    region = statistics.read_region(str(path / "region"))
    tables, _ = statistics.trait_tables(region)
    table = tables["y"].copy()
    table.loc[5, "N"] *= 0.7
    result = run.finemap_trait(region, table, "y", in_sample=True)
    assert result.record["model"] == "one effect" and "1 variant(s) were measured" in result.record["why_one_effect"]
    assert len(result.variants) == len(table)
    region.variants.loc[table.ROW[5], "CALLED"] = int(0.7 * region.people)
    assert run.finemap_trait(region, table, "y", in_sample=True).record["model"] == "several effects"
    table.loc[8, "Z"] = np.nan
    result = run.finemap_trait(region, table, "y", in_sample=True)
    assert result.record["without_statistics"] == 1 and len(result.variants) == len(table) - 1


def test_products_of_a_change_match_the_whole_product_in_double_precision():
    """A change is split into entries left out, summed in the matrix's own precision, and summed in double precision."""
    rng = np.random.default_rng(5)
    p = 3000
    x = rng.normal(size=(4000, p)) + rng.normal(size=(4000, 1))
    R = np.corrcoef(x, rowvar=False).astype(np.float32)
    even = np.full(p, 0.3 / p) * rng.normal(size=p)
    peaked = np.where(np.arange(p) < 12, 200.0 * rng.normal(size=p), 0.0)
    for change in (even, peaked, even + peaked, 1e-12 * even, np.zeros(p)):
        found = effects._change(np, R, change)
        np.testing.assert_allclose(found, R.astype(np.float64) @ change, atol=3e-6)


def test_a_long_refinement_reports_its_progress(monkeypatch):
    monkeypatch.setattr(effects, "SAY_EVERY", 0.0)
    R, z = small_region(4)[:2]
    said, w = [], np.ones(len(z))
    first = effects.fit(R, z, w, effects=5)
    sets = [np.array([k]) for k in range(3)]
    effects.refine(R, z, w, first, sets, said.append, effects=5)
    assert len(said) == 3 and said[1] == "1 of 3 credible sets tried without their variants"
