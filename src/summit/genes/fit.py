"""`summit fit genes`: the share of the variance of traits, and of their covariance, that the burdens of rare variants explain, from
pairs of carriers.

For the burden b of a gene with effect m per allele the variance explained is m^2 b'Pb / (n - K) in units of the residual
variance, and the pairs of carriers of different variants give m^2 as products / coefficient (summit.genes.pairs). The sum over
genes is unbiased for any distribution of effects over genes, also when genes with fewer carriers have larger ones. Sets of
which one variant has over 99% of the alleles are left out; WITH_PAIRS is the share of the burdens' variation that the others
hold. Two traits give the covariance of their effects in the same way.

Standard errors describe other people with the same genes. The sum over pairs of two traits t and u varies from sample to sample
through the noise of both people of a pair and through the noise of one next to the effect on the other. With r the correlation
of the traits in one person, h the matrix of variances and covariances explained, N = sum_g V_g^2 / C_g / (n - K)^2 and C_g the
coefficient,

    cov(h_tu, h_vw) = N (r_tv r_uw + r_tw r_uv) + (h_tv r_uw + h_tw r_uv + h_uv r_tw + h_uw r_tv) / (n - K).

A jackknife over blocks of neighbouring genes, which summit sumstats genes sums, is reported next to it. It treats the genes as
a sample too, so it is much larger when a few genes have most of the variance."""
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
    noise: np.ndarray                # kinds x traits x traits: N of the module's note
    df: np.ndarray                   # n - K of the traits
    genes: np.ndarray                # kinds x traits: genes that enter
    share: np.ndarray                # kinds x traits: the share of the burdens' variation that they hold

    def variance_error(self) -> np.ndarray:
        """Standard errors of the variances explained: kinds x traits."""
        h = np.einsum("ktt->kt", self.estimate)
        return np.sqrt(2.0 * np.einsum("ktt->kt", self.noise) + 4.0 * np.maximum(h, 0.0) / self.df)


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
    design, df = np.array([first.design(t) for t in traits]).T
    noise, genes, share = np.empty(total.shape), np.empty((len(kept), len(at)), int), np.empty((len(kept), len(at)))
    held = [[np.asarray(s.array(name), float) for name in ("pair_coefficient", "variation")] for s in stores]
    for k, (mask, limit) in enumerate(kept):
        use = [((s.sets["MASK"] == mask) & (s.sets["MAX_AF"] == limit)).to_numpy() for s in stores]
        c, v = (np.concatenate([h[i][:, u] for h, u in zip(held, use)], axis=1) for i in range(2))
        used = apart(c, v)
        each = np.where(used, v / np.sqrt(np.where(used, c, 1.0)), 0.0)
        noise[k] = (each @ each.T)[np.ix_(design, design)] / np.outer(df, df)
        genes[k], share[k] = used.sum(axis=1)[design], ((v * used).sum(axis=1) / v.sum(axis=1))[design]
    return Explained(traits, kept, total, without, sizes, noise, df.astype(float), genes, share)


def burden_heritability(stores: Sequence[GeneStore], result: Explained) -> pd.DataFrame:
    """One row per mask, limit of the frequency and trait."""
    first, rows = stores[0], []
    h2, se = np.einsum("ktt->kt", result.estimate), result.variance_error()
    over_genes = jackknife.delete_one_se(h2, np.einsum("kbtt->bkt", result.replicates), result.sizes)
    for k, (mask, limit) in enumerate(result.kinds):
        alleles = sum(s.sets["ALLELES"][(s.sets["MASK"] == mask) & (s.sets["MAX_AF"] == limit)].sum() for s in stores)
        for t, trait in enumerate(result.traits):
            z = h2[k, t] / se[k, t]
            rows.append(dict(TRAIT=trait, MASK=mask, MAX_AF=limit, N=first.trait_info(trait)["n"], GENES=int(result.genes[k, t]),
                             ALLELES=float(alleles / first.manifest["people_analysed"]), WITH_PAIRS=result.share[k, t], H2=h2[k, t],
                             SE=se[k, t], Z=z, P=2.0 * stats.norm.sf(abs(z)), SE_JACKKNIFE=over_genes[k, t]))
    return pd.DataFrame(rows)


def correlations(stores: Sequence[GeneStore], result: Explained) -> pd.DataFrame:
    """One row per mask, limit of the frequency and pair of traits: the covariance explained and the correlation of the effects
    of the genes on the two traits."""
    i, j = np.triu_indices(len(result.traits), 1)
    at = [stores[0].traits.index(t) for t in result.traits]
    r = np.asarray(stores[0].array("overlap_c"), float)[np.ix_(at, at)][i, j]
    names, rows = np.array(result.traits), []
    for (mask, limit), g, without, noise in zip(result.kinds, result.estimate, result.replicates, result.noise):
        hi, hj, c = (np.maximum(g[i, i], 0.0), np.maximum(g[j, j], 0.0), g[i, j])
        n, d = noise[i, j], np.sqrt(result.df[i] * result.df[j])
        held = np.clip(c, -np.sqrt(hi * hj), np.sqrt(hi * hj))                  # a covariance that the two variances allow
        var_c = n * (1.0 + r * r) + (hi + hj + 2.0 * r * held) / d
        with np.errstate(invalid="ignore", divide="ignore"):
            root = np.sqrt(g[i, i] * g[j, j])
            rg = c / root
            var_i, var_j = (2.0 * noise[k, k] + 4.0 * h / result.df[k] for k, h in ((i, hi), (j, hj)))
            ci, cj = (2.0 * n * r + 2.0 * (h * r + held) / d for h in (hi, hj))
            di, dj = -0.5 * rg / g[i, i], -0.5 * rg / g[j, j]
            rg_var = (var_c / root ** 2 + di ** 2 * var_i + dj ** 2 * var_j + 2.0 * (di * ci + dj * cj) / root
                      + 2.0 * di * dj * (2.0 * n * r * r + 4.0 * held * r / d))
            replicates = without[:, i, j] / np.sqrt(without[:, i, i] * without[:, j, j])
        z = c / np.sqrt(var_c)
        rows.append(pd.DataFrame(dict(
            TRAIT1=names[i], TRAIT2=names[j], MASK=mask, MAX_AF=limit, GCOV=c, SE=np.sqrt(var_c), Z=z,
            P=2.0 * stats.norm.sf(np.abs(z)), RG=rg, RG_SE=np.sqrt(np.maximum(rg_var, 0.0)),
            RG_SE_JACKKNIFE=jackknife.delete_one_se(rg, replicates, result.sizes))))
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
            _write(correlations(stores, result), out + MATRIX, log)
        if write_model:
            from ..core.model import write_model as write

            log.info(f"wrote {write(out, model_of(stores, result), overwrite=True)}")
        log.close("done")
    except BaseException as error:
        log.close("failed", error=f"{type(error).__name__}: {error}")
        raise
    return table
