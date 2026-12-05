"""Annotation inputs of the LD-score commands: more than 512 columns and negative annotation values."""
import numpy as np
import pandas as pd
import pytest
from bed_reader import to_bed

from summit.ldscore.genotype_source import read_aligned_annotations
from summit.ldscore.gw_ldscore import GenomewideLDScore
from summit.ldscore.win_ldscore import WindowedLDScore


class _Log:
    def __init__(self):
        self.messages = []

    def _log(self, message):
        self.messages.append(str(message))

    def _save_log(self, path):
        self.saved_path = str(path)


def _variants(M):
    return pd.DataFrame({"CHR": ["1"] * M, "SNP": [f"rs{j}" for j in range(M)], "BP": np.arange(1, M + 1) * 1000})


def _write_bed(tmp_path, *, N=40, M=30, seed=0):
    rng = np.random.default_rng(seed)
    G = rng.binomial(2, rng.uniform(0.1, 0.5, M)[None, :], (N, M)).astype(np.float64)
    ids = [f"s{i}" for i in range(N)]
    prefix = str(tmp_path / "g")
    to_bed(prefix + ".bed", G, properties=dict(
        fid=ids, iid=ids, sid=[f"rs{j}" for j in range(M)], chromosome=["1"] * M,
        bp_position=np.arange(1, M + 1) * 1000, allele_1=["A"] * M, allele_2=["G"] * M))
    return prefix


def _write_annot(path, A):
    ann = pd.concat([_variants(A.shape[0]), pd.DataFrame(A, columns=[f"A{k}" for k in range(A.shape[1])])], axis=1)
    ann.to_csv(path, sep=" ", index=False, float_format="%.17g")
    return str(path)


def _gw(prefix, annot, out, **kw):
    opts = dict(use_mailman=False, impute_method="mean")
    opts.update(kw)
    return GenomewideLDScore(
        bed_path=prefix + ".bed", annot_path=annot, out_path=str(out), log=_Log(), rand_dist="rademacher",
        low_level={"numa_mode": None}, num_vecs=4, step_size=10, seed=3, dtype="float64", num_threads=1, ddof=1,
        target_xz_mem=0.05, **opts)


def _gw_scores(prefix, annot, out, **kw):
    est = _gw(prefix, annot, out, **kw)
    try:
        est._compute_ldscore()
    finally:
        est.close()
    return est.gwldscore


def test_dense_phase2_holds_more_than_512_annotations(tmp_path):
    prefix = _write_bed(tmp_path)                                     # no missing calls
    A = np.random.default_rng(2).uniform(0.0, 1.0, (30, 600))
    wide = _gw_scores(prefix, _write_annot(tmp_path / "a600.annot", A), tmp_path / "dense600")
    # Each column depends only on its own annotation values and the shared probes.
    narrow = _gw_scores(prefix, _write_annot(tmp_path / "a512.annot", A[:, :512]), tmp_path / "dense512")
    np.testing.assert_allclose(wide[:, :512], narrow, rtol=1e-12, atol=1e-12)
    # Without missing calls the Mailman kernel sees the same genotypes.
    mailman = _gw_scores(prefix, _write_annot(tmp_path / "a600m.annot", A), tmp_path / "mailman600",
                         use_mailman=True, impute_method="hwe")
    np.testing.assert_allclose(wide, mailman, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("kind", ["genome-wide", "windowed"])
def test_negative_annotation_values_are_refused(tmp_path, kind):
    prefix = _write_bed(tmp_path)
    A = np.random.default_rng(4).uniform(0.0, 1.0, (30, 2))
    A[::3, 1] = -0.5
    annot = _write_annot(tmp_path / "signed.annot", A)
    with pytest.raises(ValueError, match=r"non-negative; column\(s\) \['A1'\]"):
        if kind == "genome-wide":
            _gw(prefix, annot, tmp_path / "gw")
        else:
            WindowedLDScore(bed_path=prefix + ".bed", annot_path=annot, out_path=str(tmp_path / "win"),
                            log=_Log(), ld_wind_kb=10.0, num_threads=1)


def test_nonnegative_annotations_are_read_unchanged(tmp_path):
    A = np.random.default_rng(5).integers(0, 16, (30, 3)) / 8.0     # exact in decimal text
    A[1, 2] = -0.0                                                    # negative zero is not negative
    names, arr, continuous = read_aligned_annotations(_write_annot(tmp_path / "a.annot", A), _variants(30))
    assert names == ["A0", "A1", "A2"]
    np.testing.assert_array_equal(arr, A)
    assert continuous
