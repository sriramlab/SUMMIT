"""The output of `summit sumstats genes`: a directory PREFIX.genes/ of aggregate statistics, laid out as PREFIX.sumstats/
(summit.gwas.bundle) with sets of variants in the place of variants.

- manifest.json: the header, the masks and limits, and one entry per trait (its people and covariates are the design number);
- sets.tsv: one row per set of variants (a gene, a mask and a limit of the frequency) that has carriers;
- beta.npy, se.npy, af.npy, n.npy and for 0/1 traits logistic_*.npy and firth.tsv: the burden tests, traits x sets. BETA is
  the effect of one minor allele of the set;
- burden_p.npy, skat_p.npy, variants_p.npy: P values of the burden, SKAT and ACAT-V calibrated to the distribution of the trait
  (summit.genes.variance), traits x sets;
- pair_products.npy (traits x sets), pair_coefficient.npy and variation.npy (designs x sets): the sums over pairs of carriers
  of different variants (summit.genes.pairs);
- explained.npy (masks and limits x blocks of genes x pairs of traits, or traits): the share of the variance or covariance of
  the traits that the burdens of a block explain, from these sums. The manifest names the masks and limits (`kinds`) and gives
  the genes of each block (`block_genes`);
- overlap_c.npy, overlap_n.npy: the correlation of the residuals of two traits in one person, and the people with both."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..gwas.bundle import Bundle
from .pairs import apart
from .variance import combine

KIND = "genes"
SCHEMA = 1
TESTS = ("burden_p", "skat_p", "variants_p")


def genes_path(prefix: str | os.PathLike) -> Path:
    prefix = os.fspath(prefix)
    return Path(prefix if prefix.endswith(".genes") else prefix + ".genes")


def set_names(sets: pd.DataFrame) -> list[str]:
    return [f"{g}:{m}:{f:g}" for g, m, f in zip(sets["GENE"], sets["MASK"], sets["MAX_AF"])]


class GeneStore(Bundle):
    kind, schema = KIND, SCHEMA
    what = "an output of summit sumstats genes"

    def __init__(self, path: str | os.PathLike) -> None:
        super().__init__(genes_path(path))
        self.sets = pd.read_csv(self.path / "sets.tsv", sep="\t", dtype={"GENE": str, "CHR": str, "MASK": str},
                                keep_default_na=False)

    @property
    def n_variants(self) -> int:
        return len(self.sets)

    @property
    def variants(self) -> pd.DataFrame:
        return self.sets.assign(SNP=set_names(self.sets), A1="minor", A2="major")

    def design(self, trait: str) -> tuple[int, int]:
        """The number of the trait's design and the residual degrees of freedom."""
        info = self.trait_info(trait)
        return info["design"], info["n"] - info["design_rank"]

    def pairs(self, trait: str) -> tuple[np.ndarray, np.ndarray]:
        """The square of the effect of a minor allele as the carriers of different variants show it, in the squared units
        of the trait, and its standard error. NaN when one variant has (nearly) all the alleles."""
        design, _ = self.design(trait)
        products = np.asarray(self.array("pair_products")[self.traits.index(trait)], float)
        coefficient, variation = (np.asarray(self.array(name)[design], float) for name in ("pair_coefficient", "variation"))
        c = np.where(apart(coefficient, variation), coefficient, np.nan)
        square = products / c
        unit = self.trait_info(trait)["residual_variance"]
        # the noise of both people, and that of either next to the effect on the other
        return square * unit, np.sqrt(2.0 / c + 4.0 * np.maximum(square, 0.0) / variation) * unit

    def frame(self, trait: str) -> pd.DataFrame:
        table = super().frame(trait).drop(columns=["SNP", "A1", "A2", "AF1", "CHR", "POS", "COV_RANK"], errors="ignore")
        square, error = self.pairs(trait)
        t = self.traits.index(trait)
        burden, skat, variants = (np.asarray(self.array(name)[t]) for name in TESTS)
        table = table.assign(P_BURDEN=burden, P_SKAT=skat, P_ACATV=variants, P_GENE=self.gene_p(trait), BETA2_PAIRS=square,
                             SE_PAIRS=error)
        return pd.concat([self.sets, table], axis=1)

    def gene_p(self, trait: str) -> np.ndarray:
        """One P value per gene from every test of every set, repeated for its sets."""
        t = self.traits.index(trait)
        gene = self.sets.groupby(["GENE", "CHR"], sort=False).ngroup().to_numpy()
        tests = np.stack([self.array(name)[t] for name in TESTS])
        return combine(tests.ravel(), np.tile(gene, len(tests)), int(gene.max()) + 1)[gene]
