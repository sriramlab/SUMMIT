"""Genes, classes of variants and masks, from the annotation and mask files of regenie."""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Sequence

import numpy as np
import pandas as pd

from ..core.genotype import open_text
from ..core.tables import TableError


@dataclass
class Genes:
    """The annotated variants of each gene, genes in the order of the genome. Gene g has the entries ptr[g] to ptr[g + 1]."""
    name: np.ndarray
    chromosome: np.ndarray
    position: np.ndarray             # of the gene's first annotated variant
    ptr: np.ndarray
    variant: np.ndarray              # row in the list of variants of the genotype files
    label: np.ndarray                # its class, an index of `classes`
    classes: tuple[str, ...]


def read_annotations(path: str | os.PathLike, variants: pd.DataFrame, log=None) -> Genes:
    """A file without header with the columns variant, gene and class (others are ignored). A variant may be in several
    genes, with one class in each."""
    with open_text(path) as handle:
        table = pd.read_csv(handle, sep=r"\s+", header=None, usecols=[0, 1, 2], names=["SNP", "GENE", "CLASS"], dtype=str,
                            keep_default_na=False, na_filter=False)
    if table.empty:
        raise TableError(f"--annotations {path} is empty")
    table = table.drop_duplicates()
    twice = table.duplicated(["SNP", "GENE"], keep=False)
    if twice.any():
        raise TableError(f"--annotations {path}: {int(table[twice].drop_duplicates(['SNP', 'GENE']).shape[0])} variant(s) have two "
                         "classes in one gene; give each its most severe one")
    rows = pd.DataFrame({"SNP": variants["SNP"].astype(str).to_numpy(), "row": np.arange(len(variants))})
    found = table.merge(rows, on="SNP", how="left")
    absent = int(found["row"].isna().sum())
    found = found.dropna(subset=["row"])
    if found.empty:
        raise TableError(f"--annotations {path}: none of its variants is in the genotype files; the first column holds "
                         "the variant IDs of the .bim or .pvar")
    if log:
        log.info(f"annotations: {len(found)} variant-gene pairs of the genotype files" +
                 (f"; {absent} name variants that are not in them" if absent else ""))
        repeated = len(found) + absent - len(table)
        if repeated:
            log.warn(f"{repeated} annotated variant ID(s) stand for more than one variant of the genotype files; all are used")
    chromosome, position = variants["CHR"].to_numpy()[found["row"].astype(int)], variants["POS"].to_numpy()[found["row"].astype(int)]
    found = found.assign(row=found["row"].astype(np.int64), CHR=chromosome, POS=position)
    classes = tuple(dict.fromkeys(table["CLASS"]))
    genes = found.groupby(["GENE", "CHR"], sort=False).agg(first=("row", "min"), pos=("POS", "min")).reset_index()
    genes = genes.sort_values(["first", "GENE"], kind="stable").reset_index(drop=True)
    several = int(genes["GENE"].duplicated().sum())
    if several and log:
        log.warn(f"{several} gene(s) have variants on two chromosomes and are treated as one gene on each")
    number = pd.Series(np.arange(len(genes)), index=pd.MultiIndex.from_frame(genes[["GENE", "CHR"]]))
    gene = number.loc[pd.MultiIndex.from_frame(found[["GENE", "CHR"]])].to_numpy()
    order = np.lexsort((found["row"].to_numpy(), gene))
    label = pd.Categorical(found["CLASS"], categories=classes).codes.astype(np.int32)
    return Genes(genes["GENE"].to_numpy(), genes["CHR"].to_numpy(), genes["pos"].to_numpy(),
                 np.r_[0, np.cumsum(np.bincount(gene, minlength=len(genes)))].astype(np.int64),
                 found["row"].to_numpy()[order], label[order], classes)


def read_masks(path: str | os.PathLike | None, classes: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """{mask: its classes}: the lines "NAME class,class" of a file, or every class by itself."""
    if path is None:
        return {name: (name,) for name in classes}
    masks = {}
    with open(path, "rt", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            words = line.split()
            if not words:
                continue
            if len(words) != 2:
                raise TableError(f"--masks {path}, line {number}: a mask is a name and its classes, separated by commas")
            name, members = words[0], tuple(dict.fromkeys(c for c in words[1].split(",") if c))
            if name in masks:
                raise TableError(f"--masks {path}: mask {name!r} is defined twice")
            unknown = [c for c in members if c not in classes]
            if unknown:
                raise TableError(f"--masks {path}: mask {name!r} has the class {unknown[0]!r}, which is not in --annotations "
                                 f"({', '.join(classes[:10])})")
            masks[name] = members
    if not masks:
        raise TableError(f"--masks {path} defines no mask")
    return masks
