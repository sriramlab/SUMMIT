from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from .. import utils

from .moments import resolve_cov_rank, effective_n_scale, derived_wald_z


_CHI2_MEDIAN_1DF = 0.454936423119572


def encode_dna_alleles(alleles) -> np.ndarray:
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
    keep = valid & (direct | swapped | strand | swapped_strand)
    if drop_ambiguous:
        keep &= ~ambiguous

    # For retained ambiguous variants, prefer the literal allele labels:
    # direct A1/A2 is unflipped and literal A1/A2 swapping is flipped.
    flip = keep & (swapped | (swapped_strand & ~direct))
    return keep, flip

def _chisq_summary(chisq: np.ndarray) -> dict:
    chisq = np.asarray(chisq, dtype=np.float64)
    finite = np.isfinite(chisq)
    x = chisq[finite]
    out = {
        "M": int(chisq.size),
        "M_finite": int(x.size),
        "M_nonfinite": int(chisq.size - x.size),
    }
    if x.size == 0:
        return out
    out["mean"] = float(np.mean(x))
    out["median"] = float(np.median(x))
    out["max"] = float(np.max(x))
    out["lambda_gc"] = float(out["median"] / _CHI2_MEDIAN_1DF)
    for q in [90, 95, 99, 99.9, 99.99, 99.999]:
        out[f"p{q}"] = float(np.percentile(x, q))
    return out


def _top_chisq_rows(snps, a1, a2, chisq, topk: int = 10):
    if topk <= 0:
        return []
    chisq = np.asarray(chisq, dtype=np.float64)
    finite = np.isfinite(chisq)
    if not finite.any():
        return []
    idx = np.where(finite)[0]
    x = chisq[finite]
    k = min(topk, x.size)
    part = np.argpartition(-x, kth=k - 1)[:k]
    best = part[np.argsort(-x[part])]
    rows = []
    for t in best:
        j = int(idx[t])
        rows.append((str(snps[j]), str(a1[j]), str(a2[j]), float(chisq[j])))
    return rows

def _maybe_find_column(columns, candidates):
    cols = list(columns)
    lower_to_name = {str(c).lower(): c for c in cols}
    for cand in candidates:
        hit = lower_to_name.get(str(cand).lower())
        if hit is not None:
            return hit
    return None


@dataclass(frozen=True)
class MatchedSumstats:
    snps: np.ndarray
    z: np.ndarray
    chi2: np.ndarray
    beta: np.ndarray
    se: np.ndarray
    n: np.ndarray
    a1: np.ndarray
    a2: np.ndarray
    nsamp: float
    n_scale: float
    cov_rank: int
    cov_rank_source: str
    name: str
    used_summary: dict | None = None
    used_top: list | None = None
    clip_count: int = 0
    clip_threshold: float | None = None
    rel_m: np.ndarray | None = None   # per-SNP related-pair HE moment (subtracted from the h2 response)

    @property
    def nsnps(self) -> int:
        return int(self.snps.size)

    def subset(self, keep_mask) -> "MatchedSumstats":
        keep_mask = np.asarray(keep_mask, dtype=bool)
        if keep_mask.ndim != 1 or keep_mask.size != self.nsnps:
            raise ValueError(
                f"keep_mask must be length {self.nsnps}; got {keep_mask.shape}."
            )
        return MatchedSumstats(
            snps=self.snps[keep_mask],
            z=self.z[keep_mask],
            chi2=self.chi2[keep_mask],
            beta=self.beta[keep_mask],
            se=self.se[keep_mask],
            n=self.n[keep_mask],
            a1=self.a1[keep_mask],
            a2=self.a2[keep_mask],
            nsamp=self.nsamp,
            n_scale=self.n_scale,
            cov_rank=self.cov_rank,
            cov_rank_source=self.cov_rank_source,
            name=self.name,
            used_summary=self.used_summary,
            used_top=self.used_top,
            clip_count=self.clip_count,
            clip_threshold=self.clip_threshold,
            rel_m=None if self.rel_m is None else self.rel_m[keep_mask],
        )


@dataclass(frozen=True)
class AlignedSumstats:
    trace: object
    sumstats: "Sumstats"
    pos_on_trace: np.ndarray    # len(trace.snps), -1 if absent

    def matched_mask(self) -> np.ndarray:
        return self.pos_on_trace >= 0

    def keep_mask(self, *, chisq_threshold=None, chisq_action="drop") -> np.ndarray:
        mask = self.matched_mask()
        action = str(chisq_action).strip().lower()
        if action not in ("drop", "clip", "warn", "none"):
            raise ValueError(f"Invalid chisq_action={chisq_action!r}")

        thr, _ = utils._resolve_chisq_threshold(self.sumstats.n_scale, chisq_threshold)
        if action != "drop" or thr is None or (not np.isfinite(float(thr))) or float(thr) <= 0.0:
            return mask

        thr = float(thr)
        out = mask.copy()
        pos = self.pos_on_trace[mask]
        out[mask] = np.isfinite(self.sumstats.chi2[pos]) & (self.sumstats.chi2[pos] <= thr)
        return out

    def materialize(
        self,
        keep_mask,
        *,
        chisq_threshold=None,
        chisq_action="drop",
        allowed_mask=None,
        compute_diagnostics: bool = True,
        allele_flip_mask=None,
    ) -> MatchedSumstats:
        keep_mask = np.asarray(keep_mask, dtype=bool)
        if keep_mask.ndim != 1 or keep_mask.size != self.trace.nsnps:
            raise ValueError(
                f"keep_mask must be length {self.trace.nsnps}; got {keep_mask.shape}."
            )

        action = str(chisq_action).strip().lower()
        if action not in ("drop", "clip", "warn", "none"):
            raise ValueError(f"Invalid chisq_action={chisq_action!r}")

        if allowed_mask is None:
            allowed = self.keep_mask(chisq_threshold=chisq_threshold, chisq_action=chisq_action)
        else:
            allowed = np.asarray(allowed_mask, dtype=bool)
            if allowed.ndim != 1 or allowed.size != self.trace.nsnps:
                raise ValueError(
                    f"allowed_mask must be length {self.trace.nsnps}; got {allowed.shape}."
                )

        if np.any(keep_mask & ~allowed):
            bad = int(np.sum(keep_mask & ~allowed))
            raise ValueError(
                f"keep_mask contains {bad} SNPs that are unavailable under the requested "
                f"chi^2 policy ({action})."
            )

        pos = self.pos_on_trace[keep_mask]
        snps = self.trace.snps[keep_mask]
        z = self.sumstats.z[pos].astype(np.float64, copy=False)
        chi2 = self.sumstats.chi2[pos].astype(np.float64, copy=True)
        beta = self.sumstats.beta[pos].astype(np.float64, copy=False)
        se = self.sumstats.se[pos].astype(np.float64, copy=False)
        n = self.sumstats.n[pos].astype(np.float64, copy=False)
        a1 = self.sumstats.a1[pos]
        a2 = self.sumstats.a2[pos]
        rel_m = None if self.sumstats.rel_m is None else self.sumstats.rel_m[pos].astype(np.float64, copy=True)

        if allele_flip_mask is not None:
            flip = np.asarray(allele_flip_mask, dtype=bool)
            if flip.ndim != 1 or flip.size != pos.size:
                raise ValueError(
                    f"allele_flip_mask must be length {pos.size}; got {flip.shape}."
                )
            if bool(np.any(flip)):
                # Advanced indexing above already materialized these arrays; orient
                # them in place instead of allocating a second full matched copy.
                z[flip] *= -1.0
                beta[flip] *= -1.0
                tmp = a1[flip].copy()
                a1[flip] = a2[flip]
                a2[flip] = tmp

        thr, _ = utils._resolve_chisq_threshold(self.sumstats.n_scale, chisq_threshold)
        clip_count = 0
        clip_threshold = None
        if action == "clip" and thr is not None and np.isfinite(float(thr)) and float(thr) > 0.0:
            thr = float(thr)
            clip_threshold = thr
            clip_mask = np.isfinite(chi2) & (chi2 > thr)
            clip_count = int(np.sum(clip_mask))
            if clip_count > 0:
                np.minimum(chi2, thr, out=chi2)

        if compute_diagnostics:
            used_summary = _chisq_summary(chi2)
            used_top = _top_chisq_rows(snps, a1, a2, chi2, topk=10)
        else:
            used_summary = None
            used_top = None

        return MatchedSumstats(
            snps=snps,
            z=z,
            chi2=chi2,
            beta=beta,
            se=se,
            n=n,
            a1=a1,
            a2=a2,
            nsamp=float(self.sumstats.nsamp),
            n_scale=float(self.sumstats.n_scale),
            cov_rank=int(self.sumstats.cov_rank),
            cov_rank_source=str(self.sumstats.cov_rank_source),
            name=self.sumstats.name,
            used_summary=used_summary,
            used_top=used_top,
            clip_count=clip_count,
            clip_threshold=clip_threshold,
            rel_m=rel_m,
        )

    def diagnostics_for_keep(
        self,
        keep_mask,
        *,
        chisq_threshold=None,
        chisq_action="drop",
        compute_diagnostics: bool = True,
        topk: int = 10,
    ):
        keep_mask = np.asarray(keep_mask, dtype=bool)
        if keep_mask.ndim != 1 or keep_mask.size != self.trace.nsnps:
            raise ValueError(
                f"keep_mask must be length {self.trace.nsnps}; got {keep_mask.shape}."
            )

        pos = self.pos_on_trace[keep_mask]
        if np.any(pos < 0):
            raise ValueError("keep_mask includes SNPs that are absent from the sumstats.")

        action = str(chisq_action).strip().lower()
        if action not in ("drop", "clip", "warn", "none"):
            raise ValueError(f"Invalid chisq_action={chisq_action!r}")

        chi2 = self.sumstats.chi2[pos].astype(np.float64, copy=True)
        thr, _ = utils._resolve_chisq_threshold(self.sumstats.n_scale, chisq_threshold)
        clip_count = 0
        clip_threshold = None
        if action == "clip" and thr is not None and np.isfinite(float(thr)) and float(thr) > 0.0:
            thr = float(thr)
            clip_threshold = thr
            clip_mask = np.isfinite(chi2) & (chi2 > thr)
            clip_count = int(np.sum(clip_mask))
            if clip_count > 0:
                np.minimum(chi2, thr, out=chi2)

        if not compute_diagnostics:
            return None, None, clip_count, clip_threshold

        used_summary = _chisq_summary(chi2)

        used_top = []
        finite = np.isfinite(chi2)
        if topk > 0 and finite.any():
            idx = np.where(finite)[0]
            x = chi2[finite]
            k = min(int(topk), x.size)
            part = np.argpartition(-x, kth=k - 1)[:k]
            best = part[np.argsort(-x[part])]
            for t in best:
                j = int(idx[t])
                p = int(pos[j])
                used_top.append((
                    str(self.sumstats.snps[p]),
                    str(self.sumstats.a1[p]),
                    str(self.sumstats.a2[p]),
                    float(chi2[j]),
                ))

        return used_summary, used_top, clip_count, clip_threshold


class Sumstats:
    """
    Immutable phenotype-level summary statistics after intrinsic QC.

    Read-time QC only:
      - parse SNP / Z / N / A1 / A2
      - drop non-finite N or Z
      - rescale Z by sqrt(N / Nmax)
      - deduplicate SNP IDs

    No trace-specific matching or chi^2 thresholding happens here.
    """

    def __init__(
        self,
        *,
        snps,
        z,
        beta,
        se,
        n,
        nsamp,
        n_scale,
        cov_rank,
        cov_rank_source,
        a1,
        a2,
        name,
        log=None,
        removed_snps=None,
        read_summary=None,
        read_top=None,
        rel_m=None,
        rel_diag=None,
    ):
        self.snps = np.asarray(snps, dtype=str)
        # Optional per-SNP related-pair HE moment (REL_M column; see summit.relatives).
        # It is invariant to allele orientation, so no flipping is needed on alignment.
        self.rel_m = None if rel_m is None else np.asarray(rel_m, dtype=np.float64)
        # Optional values of `summit relatives moments --inbreeding` (REL_S, REL_LAMBDA, REL_DIAG, REL_DIAG_<class>),
        # constant within classes: the fit then leaves the diagonal terms out of the h2 estimating equations.
        self.rel_diag = None if rel_diag is None else {k: np.asarray(v, dtype=np.float64) for k, v in rel_diag.items()}
        self.z = np.asarray(z, dtype=np.float64)
        self.beta = np.asarray(beta, dtype=np.float64)
        self.se = np.asarray(se, dtype=np.float64)
        self.n = np.asarray(n, dtype=np.float64)
        self.chi2 = self.z * self.z
        self.a1 = np.asarray(a1, dtype=str)
        self.a2 = np.asarray(a2, dtype=str)
        # Cache compact codes once. Batch rg can reuse these across every pair
        # instead of repeatedly uppercasing and comparing Python strings.
        self.a1_code = encode_dna_alleles(self.a1)
        self.a2_code = encode_dna_alleles(self.a2)
        self.nsamp = float(nsamp)
        self.n_scale = float(n_scale)
        self.cov_rank = int(cov_rank)
        self.cov_rank_source = str(cov_rank_source)
        self.name = str(name)
        self.log = log
        self.removed_snps = [] if removed_snps is None else list(removed_snps)
        self.read_summary = read_summary
        self.read_top = read_top

        if not (
            self.snps.shape == self.z.shape == self.beta.shape == self.se.shape
            == self.n.shape == self.a1.shape == self.a2.shape
        ):
            raise RuntimeError("Sumstats arrays do not all have the same length.")
        if self.rel_m is not None and self.rel_m.shape != self.snps.shape:
            raise RuntimeError("REL_M must have one value per SNP.")
        if self.rel_diag is not None:
            if self.rel_m is None:
                raise RuntimeError("REL_S/REL_LAMBDA/REL_DIAG need REL_M (both come from `summit relatives`).")
            if any(v.shape != self.snps.shape for v in self.rel_diag.values()):
                raise RuntimeError("REL_S, REL_LAMBDA and REL_DIAG columns must have one value per SNP.")

        self.index = pd.Index(self.snps)
        if self.index.has_duplicates:
            raise RuntimeError("Sumstats unexpectedly contains duplicate SNP IDs after deduplication.")

    @property
    def nsnps(self) -> int:
        return int(self.snps.size)

    @classmethod
    def from_file(
        cls,
        path,
        *,
        name=None,
        log=None,
        cov_rank=None,
        cov_rank_source=None,
        compute_diagnostics: bool = True,
        require_alleles: bool = False,
    ) -> "Sumstats":
        if log is not None and utils._is_chr_split_spec(path):
            paths = utils._resolve_chr_split_paths(path, require=True)
            log._log(
                f"[sumstats] [{name or path}] reading chromosome-split sumstats from "
                f"{len(paths)} file(s): {utils._normalize_path_spec(path)}"
            )

        hdr = utils._read_csv_maybe_chr_split(
            path, sep=r"\s+", compression="infer", nrows=0
        )
        cols = list(hdr.columns)

        idcol = utils._parse_column_name(hdr, ["ID", "id", "snp", "SNP"], default_pos=0)
        if require_alleles:
            a1col = _maybe_find_column(cols, ["A1", "ALT"])
            a2col = _maybe_find_column(cols, ["A2", "REF"])
            if a1col is None or a2col is None or a1col == a2col:
                raise RuntimeError(
                    f"Phenotype [{name or path}] needs named A1/A2 (or ALT/REF) columns "
                    "for safe allele harmonization. Use the explicit no-harmonization mode "
                    "only when inputs are already oriented identically."
                )
        else:
            a1col = utils._parse_column_name(hdr, ["A1", "ALT"], default_pos=1)
            a2col = utils._parse_column_name(hdr, ["A2", "REF"], default_pos=2)
        # PLINK 2 --glm tables give REF, ALT and the tested allele A1, which can be either of them; the other allele
        # is then the one of REF and ALT that is not A1 (REF alone would equal A1 where the tested allele is REF).
        altcol = None
        if (str(a1col).lower() == "a1" and _maybe_find_column(cols, ["A2"]) is None
                and a2col == _maybe_find_column(cols, ["REF"])):
            altcol = _maybe_find_column(cols, ["ALT"])

        ncol = _maybe_find_column(cols, ["OBS_CT", "obs_ct", "N", "n"])
        if ncol is None:
            raise RuntimeError(
                f"Phenotype [{name or path}] needs a sample-size column named N or OBS_CT."
            )

        betacol = _maybe_find_column(cols, ["BETA", "beta"])
        secol = _maybe_find_column(cols, ["SE", "se", "STDERR", "stderr"])
        if betacol is None or secol is None:
            raise RuntimeError(
                f"Phenotype [{name or path}] must contain BETA and SE columns."
            )

        covrankcol = _maybe_find_column(cols, ["COV_RANK", "cov_rank", "P_EFF", "p_eff"])
        relcol = _maybe_find_column(cols, ["REL_M"])
        diagcols = [c for c in cols if c in ("REL_S", "REL_LAMBDA", "REL_DIAG") or str(c).startswith("REL_DIAG_")]
        if diagcols and not all(c in diagcols for c in ("REL_S", "REL_LAMBDA", "REL_DIAG")):
            raise RuntimeError(f"Phenotype [{name or path}] has some but not all of REL_S, REL_LAMBDA and REL_DIAG; "
                               "write them with `summit relatives append` from `moments --inbreeding`.")

        usecols = [idcol, a1col, a2col, ncol, betacol, secol]
        if altcol is not None:
            usecols.append(altcol)
        if covrankcol is not None:
            usecols.append(covrankcol)
        if relcol is not None:
            usecols.append(relcol)
        usecols.extend(diagcols)
        usecols = list(dict.fromkeys(usecols))

        df = utils._read_csv_maybe_chr_split(
            path,
            sep=r"\s+",
            compression="infer",
            usecols=usecols,
            dtype={idcol: str, a1col: str, a2col: str, **({altcol: str} if altcol is not None else {})},
        )

        rename_map = {
            idcol: "SNP",
            a1col: "A1",
            a2col: "A2",
            ncol: "N",
            betacol: "BETA",
            secol: "SE",
        }
        if covrankcol is not None:
            rename_map[covrankcol] = "COV_RANK"
        if relcol is not None:
            rename_map[relcol] = "REL_M"

        df = df.rename(columns=rename_map)
        df["SNP"] = df["SNP"].astype(str)
        df["A1"] = df["A1"].astype(str).str.upper()
        df["A2"] = df["A2"].astype(str).str.upper()
        if altcol is not None:
            df["A2"] = df["A2"].where(df["A1"] != df["A2"], df[altcol].astype(str).str.upper())
            df = df.drop(columns=[altcol])
        df["N"] = pd.to_numeric(df["N"], errors="coerce")
        df["BETA"] = pd.to_numeric(df["BETA"], errors="coerce")
        df["SE"] = pd.to_numeric(df["SE"], errors="coerce")
        if relcol is not None:
            df["REL_M"] = pd.to_numeric(df["REL_M"], errors="coerce")
        for c in diagcols:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        file_cov_rank = None
        if "COV_RANK" in df.columns:
            cr = pd.to_numeric(df["COV_RANK"], errors="coerce").to_numpy(dtype=np.float64, copy=False)
            cr = cr[np.isfinite(cr)]
            if cr.size > 0:
                rcr = np.rint(cr)
                if np.any(np.abs(cr - rcr) > 1e-8):
                    raise RuntimeError(
                        f"Phenotype [{name or path}] has non-integer COV_RANK / P_EFF values."
                    )
                uniq = np.unique(rcr.astype(np.int64))
                if uniq.size != 1:
                    raise RuntimeError(
                        f"Phenotype [{name or path}] has non-constant COV_RANK / P_EFF values."
                    )
                file_cov_rank = int(uniq[0])
                if file_cov_rank < 0:
                    raise RuntimeError(
                        f"Phenotype [{name or path}] has negative COV_RANK / P_EFF={file_cov_rank}."
                    )

        if (cov_rank is not None) and (file_cov_rank is not None) and (int(cov_rank) != int(file_cov_rank)):
            if log is not None:
                log._log(
                    f"[sumstats] [{name or path}] overriding file cov_rank={int(file_cov_rank)} "
                    f"with explicit cov_rank={int(cov_rank)} "
                    f"(source={cov_rank_source or 'explicit'})."
                )

        n_arr = df["N"].to_numpy(dtype=np.float64, copy=False)
        beta_arr = df["BETA"].to_numpy(dtype=np.float64, copy=False)
        se_arr = df["SE"].to_numpy(dtype=np.float64, copy=False)

        bad = (
            (~np.isfinite(n_arr)) | (n_arr <= 0.0) |
            (~np.isfinite(beta_arr)) |
            (~np.isfinite(se_arr)) | (se_arr <= 0.0)
        )
        if relcol is not None:
            bad_rel = ~np.isfinite(df["REL_M"].to_numpy(dtype=np.float64, copy=False))
            if log is not None:
                nval = int(np.unique(df["REL_M"].to_numpy(dtype=np.float64, copy=False)[~bad_rel]).size)
                log._log(
                    f"[relatives] [{name or path}] REL_M present ({nval} distinct value(s)"
                    f"{': one per trait or annotation class' if nval <= 64 else ''}); dropping "
                    f"{int(np.sum(bad_rel & ~bad))} SNPs with missing REL_M."
                )
            bad = bad | bad_rel
        if diagcols:
            if relcol is None:
                raise RuntimeError(f"Phenotype [{name or path}] has REL_S/REL_LAMBDA/REL_DIAG but no REL_M.")
            bad_diag = ~np.isfinite(df[diagcols].to_numpy(dtype=np.float64)).all(axis=1)
            if log is not None:
                log._log(f"[relatives] [{name or path}] --inbreeding values present (REL_S, REL_LAMBDA, REL_DIAG"
                         f"{', ' + str(len(diagcols) - 3) + ' REL_DIAG_<class> columns' if len(diagcols) > 3 else ''}): "
                         "the h2 fit leaves the diagonal terms out of its estimating equations.")
            bad = bad | bad_diag

        removed = []
        if bad.any():
            removed = df.loc[bad, "SNP"].dropna().astype(str).tolist()
            if log is not None:
                log._log(
                    f"Dropping {len(removed)} SNPs with NA/non-finite N/BETA/SE values [{name or path}]."
                )
            df = df.loc[~bad].copy()
        else:
            if log is not None:
                log._log(f"Dropping 0 SNPs with NA/non-finite N/BETA/SE values [{name or path}].")

        if df.shape[0] == 0:
            raise RuntimeError(f"No valid SNPs remain after basic filtering for phenotype [{name or path}].")

        n_arr = df["N"].to_numpy(dtype=np.float64, copy=False)
        beta_arr = df["BETA"].to_numpy(dtype=np.float64, copy=False)
        se_arr = df["SE"].to_numpy(dtype=np.float64, copy=False)

        nmax = float(np.max(n_arr))
        resolved_cov_rank, resolved_source = resolve_cov_rank(
            explicit=cov_rank,
            explicit_source=cov_rank_source,
            sumstats_value=file_cov_rank,
            sumstats_source="file",
        )
        n_scale = float(effective_n_scale(nmax, resolved_cov_rank))

        if log is not None:
            log._log(
                f"[sumstats] [{name or path}] using cov_rank={resolved_cov_rank} "
                f"(source={resolved_source}), n_scale={n_scale:.6g}."
            )

        z_scaled = derived_wald_z(beta_arr, se_arr, n_arr, n_scale)
        badz = ~np.isfinite(z_scaled)
        if badz.any():
            removed2 = df.loc[badz, "SNP"].astype(str).tolist()
            removed.extend(removed2)
            df = df.loc[~badz].copy()
            z_scaled = z_scaled[~badz]
            if log is not None:
                log._log(
                    f"Dropping {len(removed2)} SNPs with non-finite derived Z values [{name or path}]."
                )

        df["Z"] = z_scaled

        if df["SNP"].duplicated().any():
            df["_row"] = np.arange(df.shape[0], dtype=np.int64)
            df = (
                df.sort_values(["SNP", "N", "_row"], ascending=[True, False, True])
                .drop_duplicates(subset="SNP", keep="first")
                .sort_values("_row")
                .drop(columns=["_row"])
                .reset_index(drop=True)
            )
            if log is not None:
                log._log(
                    f"Detected duplicate SNP IDs; kept 1 row per SNP (remaining={df.shape[0]})."
                )
        else:
            df = df.reset_index(drop=True)

        if compute_diagnostics:
            read_summary = _chisq_summary(df["Z"].to_numpy(dtype=np.float64, copy=False) ** 2)
            read_top = _top_chisq_rows(
                df["SNP"].astype(str).to_numpy(),
                df["A1"].astype(str).to_numpy(),
                df["A2"].astype(str).to_numpy(),
                df["Z"].to_numpy(dtype=np.float64, copy=False) ** 2,
                topk=10,
            )
        else:
            read_summary = None
            read_top = None

        return cls(
            snps=df["SNP"].astype(str).to_numpy(),
            z=df["Z"].to_numpy(dtype=np.float64, copy=False),
            beta=df["BETA"].to_numpy(dtype=np.float64, copy=False),
            se=df["SE"].to_numpy(dtype=np.float64, copy=False),
            n=df["N"].to_numpy(dtype=np.float64, copy=False),
            nsamp=nmax,
            n_scale=n_scale,
            cov_rank=resolved_cov_rank,
            cov_rank_source=resolved_source,
            a1=df["A1"].astype(str).to_numpy(),
            a2=df["A2"].astype(str).to_numpy(),
            name=(name or path),
            log=log,
            removed_snps=removed,
            read_summary=read_summary,
            read_top=read_top,
            rel_m=(df["REL_M"].to_numpy(dtype=np.float64, copy=False) if relcol is not None else None),
            rel_diag=({c: df[c].to_numpy(dtype=np.float64, copy=False) for c in diagcols} if diagcols else None),
        )

    def align_to_trace(self, trace) -> AlignedSumstats:
        pos = self.index.get_indexer(trace.snps)
        return AlignedSumstats(trace=trace, sumstats=self, pos_on_trace=pos)

    def log_chisq_diagnostics(
        self,
        matched: MatchedSumstats | None = None,
        *,
        chisq_threshold=None,
        topk: int = 10,
        warn_min_count: int = 10,
        warn_min_frac: float = 1e-5,
        verbose=False,
    ):
        if self.log is None:
            return

        def _should_expand(summ: dict) -> bool:
            if not summ or ("M_finite" not in summ):
                return False
            nscale = float(self.n_scale)
            thr = max(80.0, 0.001 * nscale)
            n_hi = int(summ.get("n_gt_suggested", 0)) if "n_gt_suggested" in summ else None
            if n_hi is None:
                return float(summ.get("max", 0.0)) > thr
            frac = float(summ.get("frac_gt_suggested", 0.0))
            return (n_hi >= warn_min_count) or (frac >= warn_min_frac)

        def _log_stage(label: str, summ: dict, top_rows: list, expand: bool):
            if not summ:
                return
            if "mean" in summ:
                self.log._log(
                    f"[chisq] [{self.name}] {label}  M={summ['M']} (finite={summ['M_finite']})  "
                    f"lambda_gc={summ['lambda_gc']:.4f}  mean={summ['mean']:.4f}  "
                    f"p99.9={summ.get('p99.9', float('nan')):.2f}  max={summ['max']:.2f}"
                )
            else:
                self.log._log(f"[chisq] [{self.name}] {label}  M={summ.get('M', 0)}")
            if expand and top_rows:
                self.log._log(f"[chisq] [{self.name}] top outliers (SNP A1 A2 chi2):")
                for i, (snp, aa1, aa2, chi2) in enumerate(top_rows[:topk], start=1):
                    self.log._log(f"[chisq] [{self.name}]  {i:2d}. {snp}\t{aa1}\t{aa2}\t{chi2:.3f}")

        thr, mode = utils._resolve_chisq_threshold(self.n_scale, chisq_threshold)
        filter_active = thr is not None and np.isfinite(float(thr)) and float(thr) > 0.0

        if verbose or filter_active:
            if filter_active:
                tag = " (auto)" if mode == "auto" else ""
                self.log._log(
                    f"[chisq] [{self.name}] active chi^2 filter: threshold={float(thr):.3f}{tag}; "
                    f"cov_rank={self.cov_rank} ({self.cov_rank_source}), n_scale={self.n_scale:.6g}"
                )
            _log_stage("read", self.read_summary, self.read_top, expand=True)

        if matched is not None:
            _log_stage(
                "used",
                matched.used_summary,
                matched.used_top,
                expand=(verbose or _should_expand(matched.used_summary)),
            )
