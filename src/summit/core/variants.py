"""Variant identity: the canonical variant table, its fingerprint, and matching the variants of two tables.

The canonical table has the columns CHR, POS, SNP, A1 and A2, one row per variant in file order: chromosome labels as
`genotype.canonical_chromosome` gives them ('chr' dropped, upper case, integers without leading zeros), positions as
integers, alleles in upper case. Its fingerprint is the SHA-256 of its canonical text: the line CHR POS SNP A1 A2, then
one line per variant, fields separated by tabs and every line ending in a newline. Two tables list the same variants in
the same order, with the same alleles in the same columns, exactly when their fingerprints are equal.

Alleles match when they are the same, swapped, or the strand complement of either; literal labels win over strand
complements; strand-ambiguous variants (A/T, C/G) are kept or dropped by an explicit rule. `harmonize_allele_codes` is
the rule of the summary-statistics fits, for single bases; `match_variants` pairs the rows of two tables by position or
identifier under the same rule, with longer alleles matched as listed.
"""
from __future__ import annotations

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
    keep = valid & matched
    if drop_ambiguous:
        keep &= ~ambiguous
    return keep, keep & flip


# --------------------------------------------------------------------------------------------------------- matching
_COMPLEMENT = {"A": "T", "C": "G", "G": "C", "T": "A"}


def ambiguous_pairs(a, b):
    """Whether each pair of alleles is A/T or C/G."""
    pair = np.char.add(a.astype(str), b.astype(str))
    return np.isin(pair, ["AT", "TA", "CG", "GC"])


def _complement(a):
    s = pd.Series(a.astype(str))
    return s.map(lambda x: _COMPLEMENT.get(x, "?") if len(x) == 1 else "?").to_numpy()


def match_variants(target: pd.DataFrame, ref: pd.DataFrame, how: str = "position", *, drop_ambiguous: bool = False,
                   report: dict | None = None):
    """Indices of variants found in both tables (CHR, BP, SNP, COUNTED, OTHER) and whether the target's counted allele
    is the reference's other allele (flip). `how` is 'position' (CHR:BP plus alleles) or 'id' (SNP plus alleles).
    Keys that occur twice in either table are not used. Strand flips are resolved for non-ambiguous SNPs only; A/T and
    C/G SNPs are matched as listed, or left out with drop_ambiguous. Returns (target_idx, ref_idx, flip) sorted by
    target_idx. `report`, if given, receives the counts that check_match reads: target and reference variants, keys
    found in both, those whose alleles agree (the matches), and strand-ambiguous matches kept or dropped."""
    if how == "position":
        tk = target["CHR"].astype(str) + ":" + target["BP"].astype(np.int64).astype(str)
        rk = ref["CHR"].astype(str) + ":" + ref["BP"].astype(np.int64).astype(str)
    elif how == "id":
        tk, rk = target["SNP"].astype(str), ref["SNP"].astype(str)
    else:
        raise ValueError("how must be 'position' or 'id'.")
    tk, rk = pd.Series(tk.to_numpy()), pd.Series(rk.to_numpy())
    tk = tk[~tk.duplicated(keep=False)]
    rk = rk[~rk.duplicated(keep=False)]
    lookup = pd.Series(rk.index.to_numpy(), index=rk.to_numpy())
    r = lookup.reindex(tk.to_numpy()).to_numpy()
    have = ~pd.isna(r)
    t_idx = tk.index.to_numpy()[have].astype(np.int64)
    r_idx = r[have].astype(np.int64)
    tc, to = target["COUNTED"].to_numpy(str)[t_idx], target["OTHER"].to_numpy(str)[t_idx]
    rc, ro = ref["COUNTED"].to_numpy(str)[r_idx], ref["OTHER"].to_numpy(str)[r_idx]
    same = (tc == rc) & (to == ro)
    swap = (tc == ro) & (to == rc)
    amb = ambiguous_pairs(tc, to)
    ctc, cto = _complement(tc), _complement(to)
    same_c = ~amb & (ctc == rc) & (cto == ro)
    swap_c = ~amb & (ctc == ro) & (cto == rc)
    ok = same | swap | same_c | swap_c
    n_amb_dropped = 0
    if drop_ambiguous:
        n_amb_dropped = int((ok & amb).sum())
        ok &= ~amb
    flip = (swap | swap_c) & ~same
    if report is not None:
        report.update(n_target=int(len(target)), n_reference=int(len(ref)), n_keys=int(t_idx.size),
                      n_matched=int(ok.sum()), n_allele_mismatch=int((~(same | swap | same_c | swap_c)).sum()),
                      n_ambiguous=int((ok & amb).sum()), n_ambiguous_dropped=n_amb_dropped, how=how)
    order = np.argsort(t_idx[ok], kind="stable")
    return t_idx[ok][order], r_idx[ok][order], flip[ok][order]
