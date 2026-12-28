"""In-sample LD of a region, and the association statistics of the same people (summit ldmatrix without a keyword).

Genotypes are those of a linear-regression GWAS: missing calls count as the mean of the called genotypes, and the
covariates are projected out. For variants j and k with projected genotypes x_j and x_k,

    R_jk = x_j'x_k / (|x_j| |x_k|),

and each trait gets the estimates of the regression of its residuals on x_j. The LD matrix and the statistics then share
the people, the covariates, the rule for missing calls and the counted alleles, which is what fine-mapping needs.

With relatives, the matrix is that of everyone, and the statistics allow for the pairs listed as those of summit sumstats
--pairs do.

The products come from exact genotype counts (summit.core.products), on the CPU or on a GPU. Every variant that varies
once the covariates are taken out is kept. The rows of a variant with a few carriers can describe those people, which the
release check (summit report --release-check) looks for before the files are shared.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..core import io as core_io
from ..core.cohort import Cohort
from ..core.design import covariate_design
from ..core.genotype import GenotypeError, canonical_chromosome, open_genotypes
from ..core.products import open_products

FORMAT = "summit-ld-matrix"
STATISTICS = ["TRAIT", "SNP", "CHR", "BP", "COUNTED", "OTHER", "BETA", "SE", "Z", "N"]
SMALLEST_LEFT = 1e-6                                 # share of a variant's variation below which what is left is rounding


@dataclass
class RegionLD:
    variants: pd.DataFrame       # SNP CHR BP CM COUNTED OTHER FREQ MAC CALLED LEFT, one row per variant of R
    R: np.ndarray                # p x p, float32, exactly symmetric with a unit diagonal
    statistics: pd.DataFrame     # STATISTICS, one row per trait and variant; empty without traits
    people: int
    covariate_columns: int       # with the intercept
    left_out: dict               # {why: variants}
    cases: dict                  # {trait: people in the higher group} of the traits coded 0/1 or 1/2
    relatives: dict | None = None        # the pairs listed, and the factor of each trait's squared statistics


def parse_region(text: str) -> tuple[str, int, int]:
    """CHR:START-END in base pairs, both ends included."""
    chromosome, _, span = str(text).replace(",", "").partition(":")
    first, _, last = span.partition("-")
    if not (chromosome and first.isdigit() and last.isdigit() and int(first) <= int(last)):
        raise GenotypeError(f"region {text!r}: give CHR:START-END in base pairs, as in 6:25000000-26000000")
    return str(canonical_chromosome([chromosome])[0]), int(first), int(last)


def _packed(genotypes, positions: np.ndarray, width: int):
    """The PLINK bytes of the variants at `positions` (ascending), `width` at a time."""
    for part in (positions[a: a + width] for a in range(0, positions.size, width)):
        whole = genotypes.variant_bytes(int(part[0]), int(part[-1]) + 1)
        yield whole if len(whole) == part.size else whole[part - part[0]]


@dataclass
class LoadedVariants:
    """Variants read by RegionReader.load."""
    positions: np.ndarray        # rows of the .bim
    variants: pd.DataFrame       # as RegionLD.variants
    packed: np.ndarray           # their PLINK bytes
    covariates: np.ndarray       # products of the standardized genotypes with the covariate basis
    traits: np.ndarray           # and with the residual traits, each of length 1
    inverse_sd: np.ndarray
    norm: np.ndarray             # length of the standardized genotypes once the covariates are taken out
    left_out: dict               # {why: variants}

    def __len__(self) -> int:
        return len(self.positions)


class RegionReader:
    """LD matrices of regions of one cohort. What does not depend on the region (the covariate design, the residual traits and
    their products) is formed once."""

    def __init__(self, cohort: Cohort, *, device: str = "cpu", relatives=None, log=None) -> None:
        self.cohort, self.width = cohort, 4096 if device == "cpu" else 8192
        rows, Y = cohort.rows, cohort.Y[cohort.rows]
        design = covariate_design(cohort.C[rows], cohort.covariates)
        if design.dropped and log:
            log.info(f"covariate(s) {', '.join(design.dropped)} constant or collinear; left out")
        self.c, self.n = c, n = design.rank, rows.size
        if n < c + 10:
            raise GenotypeError(f"{n} people are too few for {c} covariate columns")
        residual = design.residualize(Y)
        self.squares = squares = np.square(residual).sum(axis=0)
        flat = [name for name, value, y in zip(cohort.traits, squares, Y.T) if value <= 1e-10 * max(float(y @ y), 1e-300)]
        if flat:
            raise GenotypeError(f"trait(s) {', '.join(flat)} do not vary once the covariates are taken out")
        self.factor, self.listed = np.ones(len(cohort.traits)), None
        if relatives is not None:
            listed = relatives.among(rows)
            self.factor = listed.inflation(residual, design.basis, np.eye(c))
            self.listed = {"pairs": listed.pairs, "inflation": dict(zip(cohort.traits, self.factor.tolist()))}
        self.cases = _cases(cohort.traits, Y)
        self.genotypes = open_genotypes(cohort.files, cohort.n_fam, len(cohort.bim))
        self.products = open_products(device, cohort.n_fam, rows)
        self.columns = self.products.columns(np.column_stack([design.basis, residual / np.sqrt(squares)]))

    def close(self) -> None:
        self.genotypes.close()
        self.products.finish()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def load(self, positions: np.ndarray, *, min_mac: int = 1, width: int | None = None) -> "LoadedVariants":
        """The variants at `positions` (rows of the .bim, ascending) with their products with the covariates and traits. Variants
        without variation have no correlation and are left out; `min_mac` leaves out more."""
        cohort, p, c, n = self.cohort, self.products, self.c, self.n
        width = width or self.width
        counted, called, products, varies, common, kept, stored = [], [], [], [], [], [], []
        for packed in _packed(self.genotypes, positions, width):
            block = p.block(packed)
            product = p.to_host(next(p.transpose(block, self.columns)))[0]
            copies = block.heterozygous + 2 * block.homozygous
            left = 1.0 - np.square(product[:c]).sum(axis=0) / (n - 1)    # |x_j|^2 / |g_j|^2, g_j the standardized genotype
            counted.append(copies)
            called.append(block.observed)
            products.append(np.vstack([product, left, block.inverse_sd]))
            varies.append(block.varies)
            common.append(block.varies & (np.minimum(copies, 2 * block.observed - copies) >= min_mac))
            kept.append(common[-1] & (left > SMALLEST_LEFT))
            stored.append(packed[kept[-1]])
        self.genotypes.require_unchanged()
        counted, called, kept = (np.concatenate(parts) for parts in (counted, called, kept))
        products, varies, common = np.concatenate(products, axis=1), np.concatenate(varies), np.concatenate(common)
        left_out = {"no variation among these people": int((~varies).sum()),
                    f"minor-allele count below {min_mac}": int((varies & ~common).sum()),
                    "no variation once the covariates are taken out": int((common & ~kept).sum())}
        products, left = products[:, kept], products[-2, kept]
        table = cohort.bim.iloc[positions[kept]].reset_index(drop=True)
        variants = pd.DataFrame({
            "SNP": table.SNP, "CHR": table.CHR, "BP": table.POS, "CM": table.CM, "COUNTED": table.A1, "OTHER": table.A2,
            "FREQ": counted[kept] / (2.0 * called[kept]), "MAC": np.minimum(counted[kept], 2 * called[kept] - counted[kept]),
            "CALLED": called[kept], "LEFT": left})
        return LoadedVariants(positions[kept], variants, np.concatenate(stored), products[:c], products[c:-2], products[-1],
                              np.sqrt((n - 1) * left), {why: count for why, count in left_out.items() if count})

    def correlation(self, first: "LoadedVariants", second: "LoadedVariants | None" = None, *, width: int | None = None) -> np.ndarray:
        """Correlations of the variants of `first` among themselves (exactly symmetric with a unit diagonal) or with those of
        `second`, in single precision."""
        p, same, width = self.products, second is None, width or self.width
        second = first if same else second
        R = np.empty((len(first), len(second)), dtype=np.float32)
        down = [slice(a, min(len(first), a + width)) for a in range(0, len(first), width)]
        over = [slice(a, min(len(second), a + width)) for a in range(0, len(second), width)]
        held, room = {}, second.packed.size < 0.6 * p.free_memory()       # blocks that stay on the GPU
        for i, rows in enumerate(down):
            left = (held.pop(i, None) if same else None) or p.block(first.packed[rows])
            for k in range(i if same else 0, len(over)):
                columns = over[k]
                right = left if same and k == i else held.get(k) or p.block(second.packed[columns])
                if room and not (same and k == i):
                    held[k] = right
                part = p.to_host(p.gram(left, right)) - first.covariates[:, rows].T @ second.covariates[:, columns]
                part /= first.norm[rows][:, None] * second.norm[columns]
                R[rows, columns] = part
                if same and k > i:
                    R[columns, rows] = R[rows, columns].T
            if same:
                block = R[rows, rows]
                R[rows, rows] = np.triu(block, 1) + np.triu(block, 1).T
        if same:
            np.fill_diagonal(R, 1.0)
        return R

    def region(self, positions: np.ndarray, *, min_mac: int = 1, width: int | None = None) -> RegionLD:
        """LD of the variants at `positions` among the people of the cohort, and the statistics of every trait, which all of
        these people must have, corrected for the related pairs."""
        found = self.load(positions, min_mac=min_mac, width=width)
        if len(found) < 2:
            raise GenotypeError(f"{len(found)} of the region's {positions.size} variants can be used "
                                f"({', '.join(f'{count} {why}' for why, count in found.left_out.items())})")
        R, n, c, norm, frames = self.correlation(found, width=width), self.n, self.c, found.norm, []
        for name, products_y, total, f in zip(self.cohort.traits, found.traits, self.squares, np.sqrt(self.factor)):
            r = products_y / norm                                        # partial correlation
            t = r * np.sqrt((n - c - 1) / np.maximum(1.0 - r * r, 1e-300))
            beta = r * np.sqrt(total) * found.inverse_sd / norm          # per copy of the counted allele
            frames.append(found.variants[["SNP", "CHR", "BP", "COUNTED", "OTHER"]].assign(
                TRAIT=name, BETA=beta, SE=f * np.sqrt(total * (1.0 - r * r) / (n - c - 1)) * found.inverse_sd / norm, Z=t / f,
                N=n)[STATISTICS])
        statistics = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=STATISTICS)
        return RegionLD(found.variants, R, statistics, n, c, found.left_out, self.cases, self.listed)


def region_ld(cohort: Cohort, positions: np.ndarray, *, device: str = "cpu", min_mac: int = 1, width: int | None = None,
              relatives=None, log=None) -> RegionLD:
    """RegionReader.region for one region."""
    with RegionReader(cohort, device=device, relatives=relatives, log=log) as reader:
        return reader.region(positions, min_mac=min_mac, width=width)


def _cases(traits, Y) -> dict:
    counts = {}
    for name, y in zip(traits, Y.T):
        values = np.unique(y[:1000])                 # settles most quantitative traits
        if values.size <= 2 and (values := np.unique(y)).size == 2 and values.tolist() in ([0.0, 1.0], [1.0, 2.0]):
            counts[name] = int((y == values[1]).sum())
    return counts


def write_region(out: str, ld: RegionLD, *, header: dict) -> list[str]:
    """OUT.ld.npz (R and the SNP names), OUT.snps.tsv, OUT.z.tsv when there are traits, and OUT.matrix.json."""
    names = [out + suffix for suffix in (".ld.npz", ".snps.tsv", ".matrix.json")]
    with core_io.atomic_path(names[0]) as path:
        with open(path, "wb") as handle:
            np.savez(handle, R=ld.R, snps=ld.variants.SNP.to_numpy().astype(str))
    core_io.atomic_write_text(names[1], ld.variants.to_csv(sep="\t", index=False, float_format="%.8g"))
    if len(ld.statistics):
        names.insert(2, out + ".z.tsv")
        core_io.atomic_write_text(names[2], ld.statistics.to_csv(sep="\t", index=False, float_format="%.10g"))
    core_io.write_json(names[-1], dict(
        header, format=FORMAT, version=1, in_sample=True, n_snps=len(ld.variants), chrom=str(ld.variants.CHR.iloc[0]),
        people=ld.people, covariate_columns=ld.covariate_columns, variants_left_out=ld.left_out,
        traits=list(dict.fromkeys(ld.statistics.TRAIT)), cases=ld.cases, missing_calls="mean of the called genotypes",
        **({} if ld.relatives is None else {"relatives": ld.relatives})))
    return names
