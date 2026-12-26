"""summit sumstats genes --pairs against dense computations. Simulated families only."""
import numpy as np
import pytest

from summit.entrypoint import main
from summit.genes.run import run_genes
from summit.genes.store import GeneStore
from summit.gwas.engine import Options

import gwas_helpers as H

EACH = 12


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = H.families(tmp_path_factory.mktemp("genes_relatives"), m=360, frequency=(0.002, 0.02), missing_rate=0.002, seed=4)
    (d["tmp"] / "anno.txt").write_text("".join(f"v{j}\tG{j // EACH}\t{'LoF' if j % 3 else 'missense'}\n" for j in range(360)))
    return d


def _run(d, name, **kw):
    t = d["tmp"]
    run_genes(geno=str(d["prefix"]), pheno=str(t / "pheno.tsv"), covar=str(t / "covar.tsv"), annotations=str(t / "anno.txt"),
              max_af=(0.05,), out=str(t / name), binary=["b"], options=Options(threads=2), quiet=True, **kw)
    return GeneStore(t / name)


@pytest.fixture(scope="module")
def runs(data):
    return _run(data, "with", relatives=str(data["tmp"] / "pairs.txt")), _run(data, "without")


def test_pairs_of_relatives_are_left_out(data, runs):
    X = data["X"]
    called, count = np.isfinite(X).sum(0), np.nansum(X, 0)
    G = np.nan_to_num(np.where(count > called, 2 - X, X))
    changed = 0
    for t, name in enumerate(data["names"]):
        s = np.isfinite(data["Y"][:, t])
        Z = np.column_stack([np.ones(s.sum()), data["covar"][s]])
        P = np.eye(s.sum()) - Z @ np.linalg.solve(Z.T @ Z, Z.T)
        r = P @ data["Y"][s, t]
        s2, listed = r @ r / (s.sum() - 3), data["S"][np.ix_(s, s)] > 0
        for store, pairs in zip(runs, (True, False)):
            d = store.design(name)[0]
            for k, row in store.sets.iterrows():
                v = [j for j in range(int(row.GENE[1:]) * EACH, (int(row.GENE[1:]) + 1) * EACH) if (row.MASK == "LoF") == bool(j % 3)]
                every = [j for j in range(int(row.GENE[1:]) * EACH, (int(row.GENE[1:]) + 1) * EACH)]
                b, both = G[s][:, v].sum(1), G[s][:, every] > 0
                use = ~(both.astype(int) @ both.T.astype(int) > 0)
                np.fill_diagonal(use, False)
                if pairs:
                    changed += (use & listed & (np.outer(b, b) > 0)).any()
                    use &= ~listed
                own = b * (P @ b)
                expected = ((b * r) @ use @ (b * r) / s2 - b @ (use * P) @ b, own @ use @ own)
                found = store.array("pair_products")[t, k], store.array("pair_coefficient")[d, k]
                np.testing.assert_allclose(found[1], expected[1], rtol=1e-4, atol=1e-4)
                if expected[1] > 0.02 * (b @ P @ b) ** 2:
                    assert abs(found[0] - expected[0]) < 0.15 * np.sqrt(2 * expected[1])      # as in test_genes.py
    assert changed > 20


def test_statistics_have_the_factor_of_the_relatives(data, runs):
    a, b = runs
    for t, name in enumerate(data["names"]):
        factor = a.relatives["inflation"][name]
        assert factor > 1.2
        np.testing.assert_allclose(a.array("se")[t], b.array("se")[t] * np.sqrt(factor), rtol=1e-5)
    assert np.nanmedian(a.array("burden_p") / b.array("burden_p")) > 1.05


def test_command(data):
    t = data["tmp"]
    argv = ["sumstats", "genes", "--geno", str(data["prefix"]), "--pheno", str(t / "pheno.tsv"), "--annotations", str(t / "anno.txt"),
            "--pairs", str(t / "pairs.txt"), "--trait", "q1", "--out", str(t / "cli"), "--quiet"]
    assert main(argv) == 0
    assert GeneStore(t / "cli").relatives["pairs"] == (data["S"] > 0).sum() // 2
    assert main(["fit", "genes", "--sumstats", str(t / "cli"), "--max-af", "0.01", "--out", str(t / "fit"), "--quiet"]) == 0
