"""Routes of the ancestry and admixed keywords: local ancestry and the LD of admixed samples."""
from __future__ import annotations

from ..registry import EXPERIMENTAL, keyword, refuse, route
from ..steps import ADMIXED, Step, rel




SIM = "evaluated in simulations only"

keyword("ancestry", "local-ancestry tracks", rank=7)
keyword("admixed", "admixed samples, with LD composed from source panels", rank=8)
refuse("ancestry gxe", "the G×E model does not include local-ancestry tracks", commands=("fit",))

route("ldscore", "ancestry", {
    "markers": Step(("local-ancestry", "markers"), "genotype-like files of local-ancestry markers (each "
                                                   "person's ancestry dosages and global ancestry)",
                    dict(out="--out"), ("out",), content="participant-level"),
    "merge": Step(("local-ancestry", "merge"), "genotypes and local-ancestry markers in one file set",
                  dict(out="--out", geno="--geno", annot="--annot"), ("geno", "out"), content="participant-level")},
      status=EXPERIMENTAL, note="local-ancestry markers; " + SIM)
route("ldscore", "admixed", {
    "panel": Step(("admixed-ld", "reference"), "LD of each source population from its panel", ADMIXED, ("out",)),
    "clean": Step(("admixed-ld", "clean-panels"), "source-population LD with the panels' own admixture removed",
                  dict(out="--out", threads="--threads"), ("out",)),
    "derive": Step(("admixed-ld", "derive"), "LD of a source population without a panel, from anchor members",
                   dict(ADMIXED, geno="--geno", covar="--covar", keep="--keep"), ("geno", "out")),
    "sample-factors": Step(("admixed-ld", "sample-factors"), "the cohort's sample factors (run at the data holder)",
                           dict(out="--out", threads="--threads", geno="--geno", covar="--covar", keep="--keep",
                                seed="--seed"), ("geno", "out")),
    "curve": Step(("admixed-ld", "curve"), "the cohort's LD decay curve (run at the data holder)",
                  dict(ADMIXED, geno="--geno", covar="--covar", keep="--keep", pairs="--relative-pairs"),
                  ("geno", "out")),
    "release": Step(("admixed-ld", "release"), "the cohort's shareable LD summaries (run at the data holder)",
                    dict(out="--out", threads="--threads", geno="--geno", covar="--covar", keep="--keep",
                         pairs="--relative-pairs"), ("geno", "out")),
    "bins": Step(("admixed-ld", "bins"), "SNP classes by frequency and LD for the composed scores",
                 dict(out="--out", threads="--threads", geno="--geno", keep="--keep", sumstats="--sumstats"),
                 ("out",)),
    "compose": Step(("admixed-ld", "compose"), "LD scores of the admixed sample, from the panels and the cohort's "
                                               "summaries (no genotypes)", dict(out="--out", annot="--annot"),
                    ("out",))},
      status=EXPERIMENTAL, note="LD scores of an admixed sample composed from source panels; " + SIM)
route("ldmatrix", "admixed", {
    "": Step(("admixed-ld", "matrix"), "regional LD matrix of the admixed sample, with its predicted error",
             dict(out="--out", sumstats="--sumstats"), ("out",)),
    "variance": Step(("admixed-ld", "finemap-variance"), "residual variance for a second fine-mapping fit",
                     dict(out="--out"), ("out",))},
      status=EXPERIMENTAL, note="regional LD of an admixed sample composed from source panels; " + SIM)
route("sumstats", "ancestry", {
    "": Step(("admixed-ld", "tractor-gwas"), "per-ancestry-track statistics from genotypes and local ancestry",
             dict(ADMIXED, geno="--pgen", pheno="--pheno", covar="--covar", keep="--keep"), ("geno", "pheno", "out")),
    "import": Step(("admixed-ld", "tractor-sumstats"), "per-track statistics from Tractor output",
                   dict(out="--out"), ("out",))},
      status=EXPERIMENTAL, note="statistics per local-ancestry track; " + SIM)
route("fit", "ancestry", {
    "": Step(("admixed-ld", "track-rg"), "genetic correlation between local-ancestry tracks",
             dict(out="--out", annot="--annot", sumstats="--sumstats", njack="--njack"), ("out",)),
    "test": Step(("local-ancestry", "test"), "test of the local-ancestry heritability component, with its "
                                             "interval",
                 rel("out", "geno", "pheno", "trait", "covar", "annot", "pairs"), ("geno", "pheno", "out"))},
      status=EXPERIMENTAL, note="genetic correlation across local-ancestry tracks; " + SIM)
