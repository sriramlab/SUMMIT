"""The output of `summit sumstats`: a directory PREFIX.sumstats/ holding aggregate statistics only.

Contents:
- manifest.json: the file header (what made it, the options) and one entry per trait (model, N, cases and controls for
  binary traits, covariate rank and covariates left out, variance after covariates, which is the unit of its
  heritability and genetic covariances), and what the step that made the traits recorded about them (`made_by`);
- variants.tsv: CHR POS SNP A1 A2, one row per variant in .bim order; A1 (the .bim column-5 allele) is the effect allele;
- beta.npy, se.npy, af.npy, n.npy: traits x variants. For a binary trait these are the linear-probability (linear
  regression of the 0/1 trait) estimates, which are the ones SUMMIT's heritability and genetic-correlation fits use;
- logistic_z.npy, logistic_p.npy, logistic_u.npy, logistic_info.npy: binary traits x variants, the logistic score test:
  z = U / sqrt(I), the two-sided P value (saddlepoint-calibrated below 0.05), the score U and its variance I. Another
  score-test family (summit.gwas.families) writes FAMILY_z, FAMILY_p, FAMILY_u and FAMILY_info for its traits, whose
  manifest entries name the family as their model;
- with --loco the run writes PREFIX.loco.sumstats/ too: the same layout for the traits less the whole-genome predictors of the
  other chromosomes (summit.gwas.loco), whose manifest has the entry `predictor`. The score tests are then in that one. It has
  overlap_left.npy (chromosomes and one more x traits x traits), what the predictors leave of the overlapping covariances, with
  the products of related people;
- with the manifest's entry `columns`, further arrays of a trait's table, such as those of summit sumstats factor (Bundle.columns);
- firth.tsv: Firth-penalized estimates for the pairs whose P value fell below the Firth threshold;
- with --pairs, related_c.npy: traits x traits, what the listed pairs of related people add to the mean products of the statistics
  (summit.gwas.related), which the fits take out; the standard errors, and the scores and their variances, are corrected for them;
- optionally text/<trait>.tsv.zst (or .gz): one table per trait.

The manifest's variants_sha256 is the fingerprint of variants.tsv (summit.core.variants; absent in outputs written
before it was added). A part written with --part K/N holds a contiguous range of the variants and a manifest entry
`part`; `summit sumstats --merge` joins the parts (summit.gwas.parts).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ..core import io as core_io
from ..core.genotype import canonical_chromosome, chromosome_group

KIND = "sumstats"
SCHEMA = 1
TEXT_LINEAR = ["CHR", "POS", "SNP", "A1", "A2", "AF1", "N", "BETA", "SE", "Z", "P", "COV_RANK"]


def bundle_path(prefix: str | os.PathLike) -> Path:
    prefix = os.fspath(prefix)
    return Path(prefix if prefix.endswith(".sumstats") else prefix + ".sumstats")


def loco_prefix(prefix: str | os.PathLike) -> str:
    """Where a run with --loco writes the statistics on the residuals of the predictors."""
    prefix = os.fspath(prefix)
    return (prefix[: -len(".sumstats")] if prefix.endswith(".sumstats") else prefix) + ".loco"


def is_bundle(path: str | os.PathLike) -> bool:
    """A directory written by summit sumstats (its manifest.json names the kind; other SUMMIT outputs, such as
    polygenic-score weights, also keep a manifest.json)."""
    p = Path(path)
    if not (p.is_dir() and (p / "manifest.json").is_file()):
        return False
    try:
        return core_io.read_json(p / "manifest.json").get("summit_file") == KIND
    except (OSError, ValueError):
        return False


class Bundle:
    kind, schema = KIND, SCHEMA                  # summit.genes.store reads its output, in the same layout, with this class
    what = "a SUMMIT summary-statistics directory"

    def __init__(self, path: str | os.PathLike) -> None:
        self.path = Path(path)
        self.manifest = core_io.read_json(self.path / "manifest.json") if (self.path / "manifest.json").is_file() else {}
        if self.manifest.get("summit_file") != self.kind:
            raise ValueError(f"{self.path} is not {self.what}")
        if int(self.manifest.get("schema", -1)) != self.schema:
            raise ValueError(f"{self.path}: unsupported schema {self.manifest.get('schema')}")
        self.traits = [t["name"] for t in self.manifest["traits"]]
        self.families: dict[str, list[str]] = {}       # score-test family -> its traits, in trait order
        for t in self.manifest["traits"]:
            if t["model"] != "linear":
                self.families.setdefault(t["model"], []).append(t["name"])
        self.logistic = self.families.get("logistic", [])
        self._variants = None

    @property
    def fingerprint(self) -> str | None:
        """The SHA-256 fingerprint of the variant table (summit.core.variants), or None in an output written before
        it was recorded."""
        return self.manifest.get("variants_sha256")

    @property
    def part(self) -> dict | None:
        """The manifest entry of a part written with --part K/N (None for a whole output)."""
        return self.manifest.get("part")

    @property
    def predictor(self) -> dict | None:
        """The manifest entry of the whole-genome predictors taken out of the traits (None for least squares alone)."""
        return self.manifest.get("predictor")

    @property
    def relatives(self) -> dict | None:
        """The manifest entry of the related people for whom the statistics are corrected (None: without --pairs)."""
        return self.manifest.get("relatives")

    @property
    def n_variants(self) -> int:
        """Variants in this output (a part holds a range of the .bim's variants)."""
        if self.part:
            return int(self.part["last_variant"]) - int(self.part["first_variant"]) + 1
        return int(self.manifest["genotypes"]["variants"])

    @property
    def variants(self) -> pd.DataFrame:
        if self._variants is None:
            self._variants = pd.read_csv(self.path / "variants.tsv", sep="\t", dtype={"CHR": str, "SNP": str,
                                                                                    "A1": str, "A2": str})
        return self._variants

    def array(self, name: str) -> np.ndarray:
        return np.load(self.path / f"{name}.npy", mmap_mode="r")

    def trait_info(self, trait: str) -> dict:
        for t in self.manifest["traits"]:
            if t["name"] == trait:
                return t
        raise KeyError(f"{self.path} has no trait {trait!r}; it has {', '.join(self.traits)}")

    def overlap(self, trait1: str, trait2: str) -> tuple[float, int] | None:
        """The overlapping covariance in HE scale of two traits and the number of people with both (None in an
        output written before these were stored)."""
        if not (self.path / "overlap_c.npy").is_file():
            return None
        i, j = self.traits.index(trait1), self.traits.index(trait2)
        c = float(np.load(self.path / "overlap_c.npy", mmap_mode="r")[i, j])
        n = int(np.load(self.path / "overlap_n.npy", mmap_mode="r")[i, j])
        return c, n

    def _by_chromosome(self, value) -> np.ndarray:
        """value(position in overlap_left) for the chromosome of each variant."""
        chromosome, names = self.variants["CHR"].to_numpy(), [chromosome_group(c) for c in self.predictor["chromosomes"]]
        out = np.empty(len(chromosome))
        for name in np.unique(chromosome):
            group = chromosome_group(canonical_chromosome([name])[0])
            out[chromosome == name] = value(names.index(group) if group in names else len(names))
        return out

    def left_term(self, trait1: str, trait2: str) -> pd.Series:
        """What the predictors add to the overlapping covariance of the statistics of two traits, by variant ID (less than 0 when
        they explain what the traits share)."""
        i, j, left = self.traits.index(trait1), self.traits.index(trait2), np.load(self.path / "overlap_left.npy", mmap_mode="r")
        whole = self.overlap(trait1, trait2)[0]
        out = pd.Series(self._by_chromosome(lambda c: float(left[c, i, j]) - whole), index=self.variants["SNP"].to_numpy())
        return out[~out.index.duplicated()]

    def related_term(self, trait1: str, trait2: str) -> float | None:
        """What the listed pairs of related people add to the mean product of the statistics of two traits (or of one, given twice),
        on the scale of the overlapping covariance; None without --pairs."""
        if not self.relatives:
            return None
        return float(np.load(self.path / "related_c.npy", mmap_mode="r")[self.traits.index(trait1), self.traits.index(trait2)])

    def scale(self, trait: str, chromosome: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """What the linear statistics of a trait are divided by and what is left of the trait, for variants of these chromosomes: the
        factor of the squared statistics for related people, and the share of the variance after the covariates that the predictors
        of the other chromosomes and the weights for relatives do not take out. The third is how far the weights take the mean of a
        statistic from that of least squares, as a share of the largest one nearby (summit.gwas.related.FamilyWeights)."""
        noise, left, deviation = np.ones(len(chromosome)), np.ones(len(chromosome)), np.zeros(len(chromosome))
        if not self.predictor:
            if self.relatives:
                noise[:] = self.relatives["inflation"][trait]
            return noise, left, deviation
        for name in np.unique(chromosome):
            at, (explained, related) = chromosome == name, self.after_predictor(trait, name)
            if explained is None:
                raise ValueError(f"{self.path} does not say how much the predictors explain of a trait for chromosome {name}")
            left[at] = 1.0 - explained
            if related:
                noise[at], left[at], deviation[at] = related["inflation"], related["variance_left"], related["deviation"]
        return noise, left, deviation

    def after_predictor(self, trait: str, chromosome: str) -> tuple[float | None, dict | None]:
        """The share of a trait's variance that the predictors explain for the variants of a chromosome, and what the weights for
        related people did to their linear statistics (None: no weights)."""
        of, group = self.predictor["traits"][trait], chromosome_group(canonical_chromosome([chromosome])[0])
        at = [k for k, name in enumerate(self.predictor["chromosomes"]) if chromosome_group(name) == group]
        if not at:
            return of.get("variance_explained_by_all"), of.get("related", {}).get("all")
        return of["variance_explained"][at[0]], of.get("related", {}).get(self.predictor["chromosomes"][at[0]])

    def linear_frame(self, trait: str) -> pd.DataFrame:
        """The linear-regression statistics of a trait, in SUMMIT's text summary-statistics columns."""
        t = self.traits.index(trait)
        info = self.trait_info(trait)
        v = self.variants
        beta = np.asarray(self.array("beta")[t], dtype=np.float64)
        se = np.asarray(self.array("se")[t], dtype=np.float64)
        n = np.asarray(self.array("n")[t])
        z = beta / se
        df = np.maximum(n - info["design_rank"] - 1, 1)
        frame = pd.DataFrame({"CHR": v["CHR"], "POS": v["POS"], "SNP": v["SNP"], "A1": v["A1"], "A2": v["A2"],
                              "AF1": np.asarray(self.array("af")[t], dtype=np.float64), "N": n, "BETA": beta, "SE": se,
                              "Z": z, "P": 2.0 * stats.t.sf(np.abs(z), df), "COV_RANK": info["design_rank"] - 1})
        return frame

    def family_of(self, trait: str) -> str | None:
        """The score-test family of a trait (None for a trait with the linear model only)."""
        model = self.trait_info(trait)["model"]
        return None if model == "linear" else model

    def score_array(self, trait: str, role: str) -> np.ndarray:
        """The score-test array of a trait: role z, p, u or info (as FAMILY_role.npy)."""
        family = self.family_of(trait)
        if family is None:
            raise KeyError(f"trait {trait!r} of {self.path} has the linear model only")
        return self.array(f"{family}_{role}")[self.families[family].index(trait)]

    def score_frame(self, trait: str) -> pd.DataFrame:
        """The score test of a trait in a score-test family: BETA = U / I, the one-step estimate on the scale of the
        family's linear predictor, with SE 1 / sqrt(I); Z = U / sqrt(I) and P its (calibrated) P value."""
        t = self.traits.index(trait)
        v = self.variants
        u = np.asarray(self.score_array(trait, "u"), dtype=np.float64)
        info = np.asarray(self.score_array(trait, "info"), dtype=np.float64)
        return pd.DataFrame({"CHR": v["CHR"], "POS": v["POS"], "SNP": v["SNP"], "A1": v["A1"], "A2": v["A2"],
                             "AF1": np.asarray(self.array("af")[t], dtype=np.float64),
                             "N": np.asarray(self.array("n")[t]), "BETA": u / info, "SE": 1.0 / np.sqrt(info),
                             "Z": np.asarray(self.score_array(trait, "z"), dtype=np.float64),
                             "P": np.asarray(self.score_array(trait, "p"), dtype=np.float64)})

    def logistic_frame(self, trait: str) -> pd.DataFrame:
        """The logistic results of a binary trait: BETA and SE are on the log odds-ratio scale (Firth where computed,
        else the one-step estimate U / I with SE 1 / sqrt(I)); Z is the score statistic and P its calibrated P value."""
        if trait not in self.logistic:
            raise KeyError(f"trait {trait!r} of {self.path} has no logistic model")
        t = self.traits.index(trait)
        v = self.variants
        u = np.asarray(self.score_array(trait, "u"), dtype=np.float64)
        info = np.asarray(self.score_array(trait, "info"), dtype=np.float64)
        beta = u / info
        se = 1.0 / np.sqrt(info)
        p_firth = np.full(u.size, np.nan)
        firth = np.zeros(u.size, dtype=bool)
        table = self.firth()
        if len(table):
            sel = table[table["TRAIT"] == trait]
            idx = sel["VARIANT_INDEX"].to_numpy()
            beta[idx] = sel["BETA"].to_numpy()
            se[idx] = sel["SE"].to_numpy()
            p_firth[idx] = sel["P"].to_numpy()
            firth[idx] = True
        return pd.DataFrame({"CHR": v["CHR"], "POS": v["POS"], "SNP": v["SNP"], "A1": v["A1"], "A2": v["A2"],
                             "AF1": np.asarray(self.array("af")[t], dtype=np.float64),
                             "N": np.asarray(self.array("n")[t]),
                             "BETA": beta, "SE": se, "Z": np.asarray(self.score_array(trait, "z"), dtype=np.float64),
                             "P": np.asarray(self.score_array(trait, "p"), dtype=np.float64),
                             "FIRTH": np.where(firth, "Y", "N"), "P_FIRTH": p_firth})

    def columns(self, trait: str) -> dict:
        """The further columns that the manifest names under `columns`: arrays of traits x variants (or 1 x variants, for every trait), with
        the labels that an array of numbers stands for."""
        out, t = {}, self.traits.index(trait)
        for name, entry in (self.manifest.get("columns") or {}).items():
            array = self.array(entry["array"])
            values = np.asarray(array[t if len(array) > 1 or len(self.traits) == 1 else 0])
            if entry.get("labels"):
                labels = np.array([*entry["labels"], None], dtype=object)      # -1: none
                values = labels[values]
            out[name] = values
        return out

    def frame(self, trait: str) -> pd.DataFrame:
        """The table of a trait with the model it was tested with."""
        if trait in self.logistic:
            return self.logistic_frame(trait)
        return self.score_frame(trait) if self.family_of(trait) else self.linear_frame(trait).assign(**self.columns(trait))

    def firth(self) -> pd.DataFrame:
        path = self.path / "firth.tsv"
        if not path.exists():
            return pd.DataFrame(columns=["VARIANT_INDEX", "SNP", "TRAIT", "BETA", "SE", "P", "CONVERGED"])
        return pd.read_csv(path, sep="\t", dtype={"SNP": str, "TRAIT": str})


def parse_trait_spec(spec) -> tuple[Path, str | None] | None:
    """PREFIX.sumstats:TRAIT (or PREFIX.sumstats, or PREFIX:TRAIT) as (directory, trait); None for anything else."""
    text = str(spec)
    candidates = []
    if ":" in text:
        head, trait = text.rsplit(":", 1)
        candidates += [(Path(head), trait), (Path(head + ".sumstats"), trait)]
    candidates += [(Path(text), None), (Path(text + ".sumstats"), None)]
    for path, trait in candidates:
        if is_bundle(path):
            return path, (trait or None)
    return None


def one_output(specs) -> bool:
    """Whether all inputs are traits of one summit sumstats output, which lists one pair of alleles for each variant."""
    found = [parse_trait_spec(spec) for spec in dict.fromkeys(str(spec) for spec in specs)]
    return bool(found) and None not in found and len({Path(path).resolve() for path, _ in found}) == 1


def _one_output(spec1, spec2) -> tuple[Path, str, str] | None:
    """The output and the names of two traits given as PREFIX.sumstats:TRAIT; None unless both are in one output."""
    a, b = parse_trait_spec(spec1), parse_trait_spec(spec2)
    if a is None or b is None or a[1] is None or b[1] is None or Path(a[0]).resolve() != Path(b[0]).resolve():
        return None
    return a[0], a[1], b[1]


def stored_overlap(spec1, spec2) -> tuple[float, int, str] | None:
    """The overlapping covariance of two traits of the same summit sumstats output, given as PREFIX.sumstats:TRAIT;
    None when the two inputs are not traits of one such output."""
    found = _one_output(spec1, spec2)
    value = None if found is None else Bundle(found[0]).overlap(*found[1:])
    return None if value is None or not np.isfinite(value[0]) else (value[0], value[1], str(found[0]))


def stored_related(spec1, spec2) -> float | pd.Series | None:
    """What has to be taken out of the products of two traits of one output besides their overlapping covariance: the part of the
    related people listed with --pairs (Bundle.related_term), or that of the predictors, by variant ID (Bundle.left_term)."""
    found = _one_output(spec1, spec2)
    if found is None:
        return None
    b = Bundle(found[0])
    return b.left_term(*found[1:]) if b.predictor else b.related_term(*found[1:])


def frame_for_fit(path: Path, trait: str | None, after_predictor: bool = False) -> pd.DataFrame:
    """The linear-regression table of one trait, for SUMMIT's heritability and genetic-correlation fits. For a binary
    trait these are the linear-probability estimates.

    `after_predictor`: the reader subtracts the column REL_M from the moment 1 + N r^2 - N / n of each variant and can take statistics
    after a whole-genome predictor. The squared correlation r^2 of a variant with what the predictors of the other chromosomes leave,
    times the share v of the variance that is left, has the mean f v / n + l h2 / M, with the h2 and l of the whole trait and the
    factor f for related people (1 without them; Methods.md). The table gives the standard errors with which r^2 becomes v r^2, and
    REL_M = (f v - 1) N / n. The column LOCO marks such statistics, with PAIRS if related people are accounted for and Y if not."""
    b = Bundle(path)
    if b.predictor and not after_predictor:
        raise ValueError(f"{path} holds association statistics after a whole-genome predictor was taken out of the traits, which no "
                         f"longer show the heritability; use the least-squares statistics of the same run, {str(path).replace('.loco.', '.')}")
    if trait is None:
        if len(b.traits) != 1:
            raise ValueError(f"{path} holds {len(b.traits)} traits; name one as {path}:TRAIT "
                             f"(traits: {', '.join(b.traits[:10])}{' ...' if len(b.traits) > 10 else ''})")
        trait = b.traits[0]
    if trait not in b.traits:
        raise ValueError(f"{path} has no trait {trait!r}; it has {', '.join(b.traits[:10])}"
                         f"{' ...' if len(b.traits) > 10 else ''}")
    frame = b.linear_frame(trait)
    factor, frame["REL_M"] = _undo(b, trait, frame)
    if factor is None:
        return frame.drop(columns="REL_M")
    if b.predictor:
        frame["LOCO"], frame["REL_F"] = _mark(b, trait), 1.0            # the factor is in the standard errors below
    root = np.sqrt(factor)
    frame["SE"], frame["Z"] = frame["SE"] / root, frame["Z"] * root
    return frame


def _mark(b: Bundle, trait: str) -> str:
    return "PAIRS" if b.predictor["traits"][trait].get("related") else "Y"


def _undo(b: Bundle, trait: str, frame: pd.DataFrame) -> tuple:
    """For the linear statistics `frame` of a trait: the factor of the squared statistics that a fit takes back, and the part of the
    moments that it subtracts (REL_M), the one of related pairs or of a predictor (None and 0 without either)."""
    if b.predictor:
        noise, left, _ = b.scale(trait, frame["CHR"].to_numpy())
        n = frame["N"] - frame["COV_RANK"] - 1.0
        return left * noise / (1.0 + noise * frame["Z"] ** 2 * (1.0 - left) / (n - 1.0)), (left * noise - 1.0) * n.max() / n
    if b.relatives:                              # the fits leave the related pairs out themselves
        return b.relatives["inflation"][trait], b.related_term(trait, trait)
    return None, 0.0


def read_like_csv(spec, after_predictor: bool = False, **kwargs) -> pd.DataFrame | None:
    """For readers of text summary statistics: the frame of a trait spec, honouring nrows, usecols and dtype."""
    parsed = parse_trait_spec(spec)
    if parsed is None:
        return None
    frame = frame_for_fit(*parsed, after_predictor)
    usecols = kwargs.get("usecols")
    if usecols is not None:
        frame = frame[[c for c in frame.columns if c in set(usecols)]]
    if kwargs.get("nrows") is not None:
        frame = frame.iloc[: int(kwargs["nrows"])]
    dtype = kwargs.get("dtype")
    if isinstance(dtype, dict):
        frame = frame.astype({k: v for k, v in dtype.items() if k in frame.columns})
    return frame.reset_index(drop=True)


def write_text(bundle: Bundle, trait: str, directory: Path) -> Path:
    """The table of a trait. The columns after those of `frame` are for a fit that reads it: with --pairs or after a predictor, REL_F is
    the factor of the squared statistics that a fit takes back and REL_M the part that it subtracts; after a predictor, LOCO is Y, or PAIRS with related people."""
    directory.mkdir(parents=True, exist_ok=True)
    frame, family = bundle.frame(trait), bundle.family_of(trait)
    if bundle.predictor:
        frame["LOCO"] = _mark(bundle, trait)
        if family is None:
            frame["REL_F"], frame["REL_M"] = _undo(bundle, trait, frame)
    elif bundle.relatives:
        frame["REL_M"] = bundle.related_term(trait, trait)
        frame["REL_F"] = (bundle.relatives["inflation"] if family is None else bundle.relatives["score_inflation"][family])[trait]
    try:
        import zstandard  # noqa: F401
        path, compression = directory / f"{trait}.tsv.zst", {"method": "zstd", "level": 3}
    except ImportError:
        path, compression = directory / f"{trait}.tsv.gz", {"method": "gzip", "compresslevel": 1}
    tmp = path.with_name("." + path.name + ".tmp")
    frame.to_csv(tmp, sep="\t", index=False, na_rep="NA", float_format="%.6g", compression=compression)
    os.replace(tmp, path)
    return path
