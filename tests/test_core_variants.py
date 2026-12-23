"""Variant identity in summit.core.variants: the canonical table, its fingerprint and matching (synthetic tables)."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from summit.core import variants as V
from summit.sumstats import sumstats as sumstats_mod


def _table(rows):
    return pd.DataFrame(rows, columns=list(V.COLUMNS))


def test_fingerprint_is_the_digest_of_the_canonical_text(tmp_path):
    t = _table([["1", 100, "rs1", "A", "G"], ["2", 2500, "rs2", "C", "T"], ["X", 7, "rs3", "G", "A"]])
    path = tmp_path / "variants.tsv"
    t.to_csv(path, sep="\t", index=False)
    assert V.fingerprint(t) == hashlib.sha256(path.read_bytes()).hexdigest()
    same = _table([["chr01", 100.0, "rs1", "a", "g"], ["Chr2", "2500", "rs2", "C", "t"], ["chrX", 7, "rs3", "G", "A"]])
    assert V.fingerprint(same) == V.fingerprint(t)
    assert V.fingerprint(t.assign(extra=1.0)) == V.fingerprint(t)       # other columns are not part of the identity
    for changed in (t.iloc[[1, 0, 2]], t.assign(A1=["G", "C", "G"], A2=["A", "T", "A"]), t.assign(SNP=["rs1", "rs2", "rs9"]),
                    t.assign(POS=[100, 2501, 7]), t.iloc[:2]):
        assert V.fingerprint(changed) != V.fingerprint(t)
    with pytest.raises(ValueError, match="A2 missing"):
        V.fingerprint(t.drop(columns="A2"))
    with pytest.raises(ValueError, match="1 position"):
        V.fingerprint(t.assign(POS=[1, -5, 3]))
    with pytest.raises(ValueError, match="SNP entries are empty or hold white space"):
        V.fingerprint(t.assign(SNP=["rs1", "rs 2", "rs3"]))


def _pairs(rows):
    table = pd.DataFrame(rows, columns=["SNP", "COUNTED", "OTHER"])
    return table.assign(CHR="1", BP=np.arange(len(table)))


def test_matching_resolves_swaps_strands_and_counts_drops():
    target = _pairs([["direct", "A", "C"], ["swapped", "A", "C"], ["strand", "A", "C"], ["swapped_strand", "A", "C"],
                     ["at_direct", "A", "T"], ["at_swapped", "A", "T"], ["indel", "AC", "A"], ["differ", "A", "C"],
                     ["absent", "A", "C"], ["twice", "A", "G"]])
    other = _pairs([["direct", "A", "C"], ["swapped", "C", "A"], ["strand", "T", "G"], ["swapped_strand", "G", "T"],
                    ["at_direct", "A", "T"], ["at_swapped", "T", "A"], ["indel", "A", "AC"], ["differ", "A", "G"],
                    ["twice", "G", "A"], ["twice", "A", "G"]])
    report = {}
    left, right, flip = V.match_variants(target, other, how="id", report=report)
    assert left.tolist() == right.tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert flip.tolist() == [False, True, False, True, False, True, True]
    assert report["n_allele_mismatch"] == 1 and report["n_ambiguous"] == 2 and report["n_ambiguous_dropped"] == 0
    left, _, _ = V.match_variants(target, other, how="id", drop_ambiguous=True, report=report)
    assert left.tolist() == [0, 1, 2, 3, 6] and report["n_ambiguous_dropped"] == 2


def test_matching_follows_the_summary_statistics_rule():
    """Same keep and flip as harmonize_allele_codes, which the h2 and rg fits use, for every pair of single bases."""
    assert sumstats_mod.harmonize_allele_codes is V.harmonize_allele_codes
    bases = [(a, b) for a in "ACGT" for b in "ACGT" if a != b]
    combos = [(*x, *y) for x in bases for y in bases]
    left = _pairs([[f"s{i}", a, b] for i, (a, b, _, _) in enumerate(combos)])
    right = _pairs([[f"s{i}", c, d] for i, (_, _, c, d) in enumerate(combos)])
    codes = [V.encode_alleles(t[c]) for t in (left, right) for c in ("COUNTED", "OTHER")]
    for drop in (True, False):
        keep, flip = V.harmonize_allele_codes(*codes, drop_ambiguous=drop)
        rows, _, turned = V.match_variants(left, right, how="id", drop_ambiguous=drop)
        assert rows.tolist() == np.flatnonzero(keep).tolist()
        assert turned.tolist() == flip[keep].tolist()
