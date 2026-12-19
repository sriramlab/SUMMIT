"""Variant identity: the canonical variant table, its fingerprint, and matching the variants of two tables.

The canonical table has the columns CHR, POS, SNP, A1 and A2, one row per variant in file order: chromosome labels as
`genotype.canonical_chromosome` gives them ('chr' dropped, upper case, integers without leading zeros), positions as
integers, alleles in upper case. Its fingerprint is the SHA-256 of its canonical text: the line CHR POS SNP A1 A2, then
one line per variant, fields separated by tabs and every line ending in a newline. Two tables list the same variants in
the same order, with the same alleles in the same columns, exactly when their fingerprints are equal.

Matching follows the rules of SUMMIT's summary-statistics fits: variants are matched by SNP identifier; alleles must be
single bases (A, C, G or T) and differ; the alleles of the other table may be the same, swapped, or the strand
complement of either; literal labels win over strand complements; strand-ambiguous variants (A/T, C/G) are kept or
dropped by an explicit rule.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Iterator

import numpy as np
import pandas as pd

from .genotype import canonical_chromosome

COLUMNS = ("CHR", "POS", "SNP", "A1", "A2")
HEADER = "\t".join(COLUMNS) + "\n"


def variant_table(frame: pd.DataFrame) -> pd.DataFrame:
    """The canonical table of a frame with the columns CHR, POS, SNP, A1 and A2 (other columns are ignored)."""
    absent = [c for c in COLUMNS if c not in frame.columns]
    if absent:
        raise ValueError(f"a variant table needs the columns {', '.join(COLUMNS)}; {', '.join(absent)} missing")
    pos = pd.to_numeric(frame["POS"], errors="coerce")
    bad = pos.isna() | (pos < 0) | (pos % 1 != 0)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} position(s) are not non-negative integers")
    out = pd.DataFrame({
        "CHR": canonical_chromosome(frame["CHR"].to_numpy()),
        "POS": pos.to_numpy().astype(np.int64),
        "SNP": frame["SNP"].astype(str).to_numpy(),
        "A1": frame["A1"].astype(str).str.upper().to_numpy(),
        "A2": frame["A2"].astype(str).str.upper().to_numpy(),
    })
    for name in ("SNP", "A1", "A2"):
        values = out[name]
        bad = (values == "") | values.str.contains(r"\s", regex=True)
        if bad.any():
            raise ValueError(f"{int(bad.sum())} {name} entries are empty or hold white space")
    return out


def canonical_text(frame: pd.DataFrame, chunk: int = 1 << 18) -> Iterator[bytes]:
    """The canonical text of a variant table, in pieces of at most ``chunk`` variants."""
    table = variant_table(frame)
    yield HEADER.encode("utf-8")
    cols = [table[c].astype(str).to_numpy() for c in COLUMNS]
    for a in range(0, len(table), chunk):
        rows = zip(*(c[a:a + chunk] for c in cols))
        yield "".join(f"{c}\t{p}\t{s}\t{x}\t{y}\n" for c, p, s, x, y in rows).encode("utf-8")


def fingerprint(frame: pd.DataFrame) -> str:
    """SHA-256 (hexadecimal) of the canonical text of a variant table."""
    digest = hashlib.sha256()
    for piece in canonical_text(frame):
        digest.update(piece)
    return digest.hexdigest()


# --------------------------------------------------------------------------------------------------- allele rules
def encode_alleles(alleles) -> np.ndarray:
    """Encode A/C/G/T as 0/1/2/3 and all other labels as -1."""
    a = np.asarray(alleles, dtype=str)
    out = np.full(a.shape, -1, dtype=np.int8)
    out[(a == "A") | (a == "a")] = 0
    out[(a == "C") | (a == "c")] = 1
    out[(a == "G") | (a == "g")] = 2
    out[(a == "T") | (a == "t")] = 3
    return out


def _allele_match(ref_a1, ref_a2, other_a1, other_a2):
    """Masks over pairs of encoded alleles: valid (both pairs are two different bases), matched (same, swapped, or a
    strand complement), ambiguous (the reference pair is A/T or C/G) and flip (the other A1 is the reference A2)."""
    a1r = np.asarray(ref_a1, dtype=np.int8)
    a2r = np.asarray(ref_a2, dtype=np.int8)
    a1 = np.asarray(other_a1, dtype=np.int8)
    a2 = np.asarray(other_a2, dtype=np.int8)
    if not (a1r.shape == a2r.shape == a1.shape == a2.shape):
        raise ValueError("Allele-code arrays must have the same shape.")

    valid = (
        (a1r >= 0) & (a2r >= 0) & (a1 >= 0) & (a2 >= 0)
        & (a1r != a2r) & (a1 != a2)
    )
    ambiguous = (
        ((a1r == 0) & (a2r == 3))
        | ((a1r == 3) & (a2r == 0))
        | ((a1r == 1) & (a2r == 2))
        | ((a1r == 2) & (a2r == 1))
    )

    comp_a1 = 3 - a1
    comp_a2 = 3 - a2
    direct = (a1r == a1) & (a2r == a2)
    swapped = (a1r == a2) & (a2r == a1)
    strand = (a1r == comp_a1) & (a2r == comp_a2)
    swapped_strand = (a1r == comp_a2) & (a2r == comp_a1)
    matched = direct | swapped | strand | swapped_strand
    # For retained ambiguous variants, prefer the literal allele labels:
    # direct A1/A2 is unflipped and literal A1/A2 swapping is flipped.
    flip = swapped | (swapped_strand & ~direct)
    return valid, matched, ambiguous, flip


def harmonize_allele_codes(
    ref_a1,
    ref_a2,
    other_a1,
    other_a2,
    *,
    drop_ambiguous: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return compatible and effect-sign-flip masks for encoded alleles.

    Exact label matches take precedence over strand-complement interpretations.
    This only matters when the caller explicitly retains strand-ambiguous A/T or
    C/G SNPs; their strand cannot be inferred from allele labels alone.
    """
    valid, matched, ambiguous, flip = _allele_match(ref_a1, ref_a2, other_a1, other_a2)
    keep = valid & matched
    if drop_ambiguous:
        keep &= ~ambiguous
    return keep, keep & flip


# --------------------------------------------------------------------------------------------------------- matching
@dataclass(frozen=True)
class Harmonized:
    """Variants of ``left`` matched to variants of ``right``.

    left, right: row positions of the matched pairs, in the order of ``left``. flip: True where the A1 of ``right`` is
    the A2 of ``left``, so that an effect of ``right`` changes sign to refer to the A1 of ``left``. dropped: variants of
    ``left`` left out, by reason (absent from ``right``, alleles that are not two different bases, alleles that do not
    match, strand-ambiguous). right_duplicates: rows of ``right`` left out because their SNP repeats an earlier row.
    ambiguous_kept: matched pairs that are strand-ambiguous and kept.
    """
    left: np.ndarray
    right: np.ndarray
    flip: np.ndarray
    dropped: dict = field(default_factory=dict)
    right_duplicates: int = 0
    ambiguous_kept: int = 0

    @property
    def matched(self) -> int:
        return int(self.left.size)


def harmonize(left: pd.DataFrame, right: pd.DataFrame, *, drop_ambiguous: bool = False) -> Harmonized:
    """Match the variants of ``right`` to those of ``left`` by SNP identifier, with SUMMIT's allele rules.

    A SNP that repeats in ``right`` keeps its first row (the summary-statistics reader keeps the row with the largest N,
    then the first). A SNP that repeats in ``left`` is matched once per row. Strand-ambiguous variants are kept unless
    ``drop_ambiguous``; for them the literal labels decide the orientation, since the strand cannot be told from labels.
    """
    L = variant_table(left)
    R = variant_table(right)
    first = ~R["SNP"].duplicated(keep="first").to_numpy()
    r_rows = np.flatnonzero(first)
    position = pd.Index(R["SNP"].to_numpy()[r_rows]).get_indexer(L["SNP"].to_numpy())
    found = position >= 0
    li = np.flatnonzero(found)
    ri = r_rows[position[found]]
    valid, matched, ambiguous, flip = _allele_match(
        encode_alleles(L["A1"].to_numpy()[li]), encode_alleles(L["A2"].to_numpy()[li]),
        encode_alleles(R["A1"].to_numpy()[ri]), encode_alleles(R["A2"].to_numpy()[ri]))
    keep = valid & matched
    ambiguous_kept = keep & ambiguous
    if drop_ambiguous:
        keep &= ~ambiguous
    dropped = {
        "absent": int((~found).sum()),
        "alleles_invalid": int((~valid).sum()),
        "alleles_differ": int((valid & ~matched).sum()),
        "ambiguous": int(ambiguous_kept.sum()) if drop_ambiguous else 0,
    }
    return Harmonized(left=li[keep].astype(np.int64), right=ri[keep].astype(np.int64), flip=flip[keep],
                      dropped=dropped, right_duplicates=int((~first).sum()),
                      ambiguous_kept=0 if drop_ambiguous else int(ambiguous_kept.sum()))
