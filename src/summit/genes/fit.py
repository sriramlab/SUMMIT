"""`summit fit genes`: the share of the variance of traits, and of their covariance, that the burdens of rare variants explain, from
pairs of carriers.

For the burden b of a gene with effect m per allele the variance explained is m^2 b'Pb / (n - K) in units of the residual
variance, and the pairs of carriers of different variants give m^2 as products / coefficient (summit.genes.pairs). The sum over
genes is unbiased for any distribution of effects over genes, also when genes with fewer carriers have larger ones. Sets of
which one variant has over 99% of the alleles are left out; WITH_PAIRS is the share of the burdens' variation that the others
hold. Two traits give the covariance of their effects in the same way. Standard errors come from a jackknife over blocks of
neighbouring genes, which summit sumstats genes sums."""
from __future__ import annotations

from dataclasses import dataclass
import glob
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from ..core import jackknife
from ..core.cli import CommandError
from ..core.io import atomic_path
from ..core.log import RunLog
from .cli import MATRIX, RESULTS
from .pairs import apart
from .store import GeneStore, genes_path

HERITABILITY_MAX_AF = 0.001          # more frequent variants tag common ones, and one of them can make up a gene's burden


def open_stores(paths: Sequence[str]) -> list[GeneStore]:
    """The outputs of one analysis, such as one per chromosome: the same traits, people and masks, and different genes."""
    found = []
    for path in paths:
        if "@" in path:
            these = sorted(glob.glob(str(genes_path(path)).replace("@", "*")))
            if not these:
                raise CommandError(f"--sumstats {path}: nothing found")
            found += these
        else:
            found.append(path)
    stores = [GeneStore(path) for path in found]
    first = stores[0]
    for store in stores[1:]:
        if store.traits != first.traits or [t["n"] for t in store.manifest["traits"]] != [t["n"] for t in first.manifest["traits"]]:
            raise CommandError(f"{store.path} and {first.path} have different traits or people")
        if store.manifest["kinds"] != first.manifest["kinds"]:
            raise CommandError(f"{store.path} and {first.path} have different masks or frequency limits")
    genes = pd.concat([store.sets[["GENE", "CHR"]].drop_duplicates() for store in stores])
    if genes.duplicated().any():
        raise CommandError(f"--sumstats: {int(genes.duplicated().sum())} gene(s) are in more than one of the outputs")
    return stores


def _chosen(asked, have: Sequence, what: str) -> list:
    if not asked:
        return list(have)
    absent = [x for x in asked if x not in have]
    if absent:
        raise CommandError(f"{what} {absent[0]} is not in --sumstats, which has {', '.join(map(str, have))}")
    return list(asked)


@dataclass
class Explained:
    """The matrix of variances and covariances explained, by kind of set: the estimate and that without each block of genes."""
    traits: list
    kinds: list                      # (mask, limit of the frequency)
    estimate: np.ndarray             # kinds x traits x traits; NaN off the diagonal where the covariances were not formed
    replicates: np.ndarray           # kinds x blocks x traits x traits
    sizes: np.ndarray                # genes of the blocks


def explained(stores: Sequence[GeneStore], *, masks=None, max_af=None, traits=None) -> Explained:
    first = stores[0]
    kinds = [(mask, limit) for mask, limit in first.manifest["kinds"]]
    masks = _chosen(masks, list(first.manifest["masks"]), "the mask")
    traits, limits = _chosen(traits, first.traits, "the trait"), first.manifest["max_af"]
    max_af = _chosen(max_af, limits, "the limit") if max_af else [max([x for x in limits if x <= HERITABILITY_MAX_AF] or
                                                                      [min(limits)])]
    kept = [(mask, limit) for mask in masks for limit in max_af]
    T, at = len(first.traits), [first.traits.index(t) for t in traits]
    stored = np.concatenate([np.asarray(s.array("explained")) for s in stores], axis=1)[[kinds.index(k) for k in kept]]
    blocks = np.full((*stored.shape[:2], len(at), len(at)), np.nan)
    upper = np.triu_indices(T) if stored.shape[2] != T or T == 1 else (np.arange(T), np.arange(T))
    place = np.full((T, T), -1)
    place[upper] = place[upper[1], upper[0]] = np.arange(stored.shape[2])
    place = place[np.ix_(at, at)]
    blocks[..., place >= 0] = stored[..., place[place >= 0]]
    sizes = np.concatenate([s.manifest["block_genes"] for s in stores]).astype(float)
    if len(sizes) < 2:
        raise CommandError("the jackknife needs two blocks of genes: more than 25 genes with variants")
    total, m = blocks.sum(axis=1), sizes.sum()
    without = (total[:, None] - blocks) * (m / (m - sizes))[None, :, None, None]
    return Explained(traits, kept, total, without, sizes)


def burden_heritability(stores: Sequence[GeneStore], result: Explained) -> pd.DataFrame:
    """One row per mask, limit of the frequency and trait."""
    first, rows = stores[0], []
    h2 = np.einsum("ktt->kt", result.estimate)
    se = jackknife.delete_one_se(h2, np.einsum("kbtt->bkt", result.replicates), result.sizes)
    held = [[np.asarray(s.array(name), float) for name in ("pair_coefficient", "variation")] for s in stores]
    for k, (mask, limit) in enumerate(result.kinds):
        use = [np.flatnonzero((s.sets["MASK"] == mask).to_numpy() & (s.sets["MAX_AF"] == limit).to_numpy()) for s in stores]
        alleles = sum(s.sets["ALLELES"].to_numpy()[u].sum() for s, u in zip(stores, use)) / first.manifest["people_analysed"]
        c, v = (np.concatenate([h[i][:, u] for h, u in zip(held, use)], axis=1) for i in range(2))
        used = apart(c, v)
        for t, trait in enumerate(result.traits):
            d, z = first.design(trait)[0], h2[k, t] / se[k, t]
            rows.append(dict(TRAIT=trait, MASK=mask, MAX_AF=limit, N=first.trait_info(trait)["n"], GENES=int(used[d].sum()),
                             ALLELES=float(alleles), WITH_PAIRS=float(v[d][used[d]].sum() / v[d].sum()), H2=h2[k, t], SE=se[k, t],
                             Z=z, P=2.0 * stats.norm.sf(abs(z))))
    return pd.DataFrame(rows)


def correlations(result: Explained) -> pd.DataFrame:
    """One row per mask, limit of the frequency and pair of traits: the covariance explained and the correlation of the effects
    of the genes on the two traits."""
    i, j = np.triu_indices(len(result.traits), 1)
    rows = []
    for (mask, limit), g, r in zip(result.kinds, result.estimate, result.replicates):
        with np.errstate(invalid="ignore", divide="ignore"):
            rg = g[i, j] / np.sqrt(g[i, i] * g[j, j])
            without = r[:, i, j] / np.sqrt(r[:, i, i] * r[:, j, j])
        se, rg_se = (jackknife.delete_one_se(a, b, result.sizes) for a, b in ((g[i, j], r[:, i, j]), (rg, without)))
        z = g[i, j] / se
        names = np.array(result.traits)
        rows.append(pd.DataFrame(dict(TRAIT1=names[i], TRAIT2=names[j], MASK=mask, MAX_AF=limit, GCOV=g[i, j], SE=se, Z=z,
                                      P=2.0 * stats.norm.sf(np.abs(z)), RG=rg, RG_SE=rg_se)))
    return pd.concat(rows, ignore_index=True)


def model_of(stores: Sequence[GeneStore], result: Explained):
    """The model file: a genetic covariance matrix of the traits for each kind of set."""
    from ..commands.registry import route_status
    from ..core.model import Model, block_definition, genetic_matrix

    limits = {limit for _, limit in result.kinds}
    components = [mask if len(limits) == 1 else f"{mask}_{limit:g}" for mask, limit in result.kinds]
    names, estimate, replicates, groups = genetic_matrix(result.traits, components, result.estimate, result.replicates)
    blocks, weights = block_definition(len(result.sizes), sizes=result.sizes, rule="neighbouring genes", weights_source="genes")
    info = {t: stores[0].trait_info(t)["n"] for t in result.traits}
    return Model(names, estimate, replicates, weights, blocks, groups, keywords=["genes"], status=route_status("fit", ("genes",)),
                 traits=list(result.traits), classes=components, sample={"n": info}, counts={f"{t}: people": n for t, n in info.items()},
                 source={"made_from": ", ".join(str(s.path) for s in stores)},
                 notes=["variances and covariances are those that the burdens of rare variants explain, in units of the variances "
                        "of the traits after their covariates; masks can share variants, so that their sum is not a total"])


def _write(table: pd.DataFrame, path: str, log) -> None:
    with atomic_path(path) as tmp:
        table.to_csv(tmp, sep="\t", index=False, na_rep="NA", float_format="%.6g")
    log.info(f"wrote {path}")


def run_fit(sumstats: Sequence[str], out: str, *, masks=None, max_af=None, traits=None, matrix: bool = False,
            write_model: bool = False, argv=(), quiet: bool = False) -> pd.DataFrame:
    log = RunLog(out, command="genes", argv=argv, quiet=quiet)
    try:
        stores = open_stores(sumstats)
        result = explained(stores, masks=masks, max_af=max_af, traits=traits)
        log.info(f"{result.sizes.sum():.0f} genes in {len(result.sizes)} blocks, {len(result.traits)} trait(s)")
        if matrix and (len(result.traits) < 2 or np.isnan(result.estimate).all(axis=0).any()):
            raise CommandError("--matrix needs two traits or more, and summit sumstats genes sums the covariances of traits when it "
                               "is given at most 100 of them")
        table = burden_heritability(stores, result)
        for row in table.itertuples():
            log.info(f"{row.TRAIT}, {row.MASK} up to {row.MAX_AF:g}: h2 of the burdens {row.H2:.4f} (SE {row.SE:.4f}, P "
                     f"{row.P:.2g}), {row.GENES} genes")
        _write(table, out + RESULTS, log)
        if matrix:
            _write(correlations(result), out + MATRIX, log)
        if write_model:
            from ..core.model import write_model as write

            log.info(f"wrote {write(out, model_of(stores, result), overwrite=True)}")
        log.close("done")
    except BaseException as error:
        log.close("failed", error=f"{type(error).__name__}: {error}")
        raise
    return table
