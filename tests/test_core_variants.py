"""Variant identity in summit.core.variants: the canonical table, its fingerprint and harmonize (synthetic tables)."""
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


def test_harmonize_matches_swaps_strands_and_counts_drops():
    left = _table([
        ["1", 1, "direct", "A", "C"],
        ["1", 2, "swapped", "A", "C"],
        ["1", 3, "strand", "A", "C"],
        ["1", 4, "swapped_strand", "A", "C"],
        ["1", 5, "at_direct", "A", "T"],
        ["1", 6, "at_swapped", "A", "T"],
        ["1", 7, "indel", "A", "C"],
        ["1", 8, "differ", "A", "C"],
        ["1", 9, "absent", "A", "C"],
        ["1", 10, "dup", "A", "G"],
        ["1", 11, "direct", "A", "C"],              # a repeated left SNP is matched once per row
    ])
    right = _table([
        ["1", 1, "direct", "A", "C"],
        ["1", 2, "swapped", "C", "A"],
        ["1", 3, "strand", "T", "G"],
        ["1", 4, "swapped_strand", "G", "T"],
        ["1", 5, "at_direct", "A", "T"],
        ["1", 6, "at_swapped", "T", "A"],
        ["1", 7, "indel", "AC", "C"],
        ["1", 8, "differ", "A", "G"],
        ["1", 10, "dup", "G", "A"],
        ["1", 10, "dup", "A", "G"],                 # the first row of a repeated SNP is used
    ])
    h = V.harmonize(left, right)
    assert left["SNP"].to_numpy()[h.left].tolist() == ["direct", "swapped", "strand", "swapped_strand", "at_direct",
                                                       "at_swapped", "dup", "direct"]
    assert h.right.tolist() == [0, 1, 2, 3, 4, 5, 8, 0]
    assert h.flip.tolist() == [False, True, False, True, False, True, True, False]
    assert h.dropped == {"absent": 1, "alleles_invalid": 1, "alleles_differ": 1, "ambiguous": 0}
    assert h.right_duplicates == 1 and h.ambiguous_kept == 2 and h.matched == 8
    d = V.harmonize(left, right, drop_ambiguous=True)
    assert d.matched == 6 and d.dropped["ambiguous"] == 2 and d.ambiguous_kept == 0


def test_harmonize_follows_the_summary_statistics_rule():
    """Same keep and flip as harmonize_allele_codes, which the h2 and rg fits use, on every allele combination."""
    assert sumstats_mod.harmonize_allele_codes is V.harmonize_allele_codes
    labels = ["A", "C", "G", "T", "I"]
    combos = [(a, b, c, d) for a in labels for b in labels for c in labels for d in labels]
    left = _table([["1", i, f"s{i}", a, b] for i, (a, b, _, _) in enumerate(combos)])
    right = _table([["1", i, f"s{i}", c, d] for i, (_, _, c, d) in enumerate(combos)])
    for drop in (True, False):
        keep, flip = V.harmonize_allele_codes(V.encode_alleles(left.A1), V.encode_alleles(left.A2),
                                              V.encode_alleles(right.A1), V.encode_alleles(right.A2),
                                              drop_ambiguous=drop)
        h = V.harmonize(left, right, drop_ambiguous=drop)
        assert h.left.tolist() == np.flatnonzero(keep).tolist()
        assert h.flip.tolist() == flip[keep].tolist()
        assert sum(h.dropped.values()) + h.matched == len(combos)
